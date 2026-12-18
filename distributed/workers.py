"""Decoupled RabbitMQ + Redis pipeline workers:
  1. ScrapeWorker     (q.scrape.queries    -> q.eval.technical)
  2. TechnicalWorker  (q.eval.technical    -> q.eval.gpu | q.observer.finalize)
  3. GPUWorker        (q.eval.gpu          -> q.observer.finalize)  [warm SigLIP + YOLO-World in VRAM]
  4. FinalizeWorker   (q.observer.finalize -> refills q.scrape.queries OR exports final dataset)

Run any worker process independently:
  python -m distributed.workers scrape
  python -m distributed.workers technical
  python -m distributed.workers gpu
  python -m distributed.workers finalize
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import logging
import math
import sys
import threading
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlparse

import httpx
import numpy as np

import build_dataset
import evaluate
import providers
import scraper
from curator.dashboard import generate_efficiency_dashboard
from curator.detectors import DetectorConfig, DetectorMetrics, YOLOWorldObjectChecker, detect_text_watermark
from curator.observer import DEFAULT_OBSERVER_DIR, QualityObserver
from curator.recipes import apply_recipe_to_config, load_recipe_yaml
from curator.report import generate_html_report
from curator.semantic import (
    DEFAULT_MODEL_ID,
    SemanticConfig,
    SemanticMetrics,
    VisionTextScorer,
    find_near_duplicates_and_outliers,
    project_embeddings_2d,
)
from curator.technical import TechnicalConfig, TechnicalMetrics, analyze_image_technical
from distributed.broker import MessageBroker, RabbitMQBroker
from distributed.config import DistributedConfig, Queues, RoutingKeys
from distributed.state import RedisStateStore, StateStore
from distributed.storage import ObjectStorage, create_storage

logger = logging.getLogger("distributed.workers")


def _make_dead_letter_handler(broker: MessageBroker, state: StateStore):
    """Ensure permanently NACKed messages decrement inflight so jobs never stall on a poison pill."""

    def _on_dlq(payload: dict[str, Any] | None, exc: Exception) -> None:
        if not payload or payload.get("_check_finalize"):
            return
        job_id = payload.get("job_id")
        if not job_id:
            return
        job_id_str = str(job_id)
        state.incr_stat(job_id_str, "dlq_dropped", 1)
        remaining = state.add_inflight(job_id_str, -1)
        logger.warning(
            "Job %s: message dead-lettered (%s); inflight now %d.",
            job_id_str,
            exc,
            remaining,
        )
        if remaining <= 0:
            broker.publish(
                RoutingKeys.FINALIZE,
                {
                    "job_id": job_id_str,
                    "round_idx": int(payload.get("round_idx", 0)),
                    "_check_finalize": True,
                },
            )

    return _on_dlq


def _build_eval_config_from_meta(meta: dict[str, Any]) -> evaluate.EvalConfig:
    """Reconstruct an EvalConfig (with YAML task recipe applied) from Redis job metadata."""
    task = str(meta.get("task", "general"))
    recipe_raw = meta.get("recipe_path")
    recipe_path = Path(recipe_raw) if recipe_raw else build_dataset.TASK_TO_RECIPE.get(task)
    cfg = evaluate.EvalConfig(
        input_dir=Path(meta["raw_dir"]),
        query=str(meta["topic"]),
        output_dir=Path(meta["eval_dir"]),
        use_semantic=bool(meta.get("use_semantic", True)),
        use_observer=bool(meta.get("use_observer", True)),
        observer_dir=Path(meta.get("observer_dir", str(DEFAULT_OBSERVER_DIR))),
    )
    if recipe_path and recipe_path.exists():
        recipe = load_recipe_yaml(recipe_path)
        apply_recipe_to_config(cfg, recipe, cli_overrides={"query", "use_semantic"})
    return cfg


# ==============================================================================
# 1. SCRAPE WORKER (IO-bound)
# ==============================================================================
class ScrapeWorker:
    """Consumes `scrape.query` jobs, downloads verified images, and publishes `eval.technical`."""

    def __init__(
        self,
        broker: MessageBroker,
        state: StateStore,
        config: DistributedConfig | None = None,
        storage: ObjectStorage | None = None,
    ) -> None:
        self.broker = broker
        self.state = state
        self.config = config or DistributedConfig()
        self.storage = storage or create_storage(self.config)

    def handle_message(self, payload: dict[str, Any]) -> None:
        job_id = str(payload["job_id"])
        round_idx = int(payload.get("round_idx", 0))
        if self.state.is_stopped(job_id):
            rem = self.state.add_inflight(job_id, -1)
            if rem <= 0:
                self.broker.publish(RoutingKeys.FINALIZE, {"job_id": job_id, "round_idx": round_idx, "_check_finalize": True})
            return

        saved_items = asyncio.run(self._scrape_query_async(payload))
        for item in saved_items:
            # Increment inflight BEFORE publishing downstream so inflight never hits 0 prematurely!
            self.state.add_inflight(job_id, 1)
            self.state.incr_stat(job_id, "scraped", 1)
            self.broker.publish(RoutingKeys.TECHNICAL, item)

        self.state.incr_stat(job_id, "queries_done", 1)
        remaining = self.state.add_inflight(job_id, -1)
        if remaining <= 0:
            self.broker.publish(
                RoutingKeys.FINALIZE,
                {"job_id": job_id, "round_idx": round_idx, "_check_finalize": True},
            )

    async def _scrape_query_async(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        job_id = str(payload["job_id"])
        round_idx = int(payload.get("round_idx", 0))
        topic = str(payload["topic"])
        query = str(payload["query"])
        target_n = int(payload.get("count", 10))
        raw_dir = Path(payload["raw_dir"])
        raw_dir.mkdir(parents=True, exist_ok=True)
        min_dim = int(payload.get("min_dim", 256))
        convert_to = payload.get("convert_to", "jpg")
        max_resize = tuple(payload["max_resize"]) if payload.get("max_resize") else (1024, 1024)
        source = str(payload.get("source", "auto"))

        prov_list = providers.get_providers(source)
        blocked_domains = self.state.get_blocked_domains()
        preferred = self.state.get_preferred_providers()
        if source.strip().lower() in ("auto", "all") and preferred:
            rank = {name: i for i, name in enumerate(preferred)}
            prov_list.sort(key=lambda p: rank.get(p.name, len(preferred)))

        slug = scraper.sanitize_filename(query, max_length=32, fallback="img")
        saved_messages: list[dict[str, Any]] = []
        max_bytes = 25 * 1024 * 1024

        timeout = httpx.Timeout(connect=10.0, read=15.0, write=10.0, pool=10.0)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, max_redirects=5) as client:
            for prov in prov_list:
                if len(saved_messages) >= target_n or self.state.is_stopped(job_id):
                    break

                # Distributed polite rate limiting across all scraper workers
                while not self.state.acquire_rate_slot(f"provider:{prov.name}", self.config.provider_rps_limit):
                    await asyncio.sleep(0.25)

                async for cand in prov.search(client, query, max_pages=10):
                    if len(saved_messages) >= target_n or self.state.is_stopped(job_id):
                        break

                    host = (urlparse(cand.url).hostname or "").lower().removeprefix("www.")
                    if host and host in blocked_domains:
                        self.state.incr_stat(job_id, "policy_blocked", 1)
                        continue

                    if not self.state.mark_url_seen(job_id, cand.url):
                        self.state.incr_stat(job_id, "dupes", 1)
                        continue

                    raw_bytes = await scraper.fetch_image_bytes(
                        client,
                        cand.url,
                        max_bytes=max_bytes,
                        retries=2,
                        referer=cand.page_url,
                    )
                    if not raw_bytes:
                        self.state.incr_stat(job_id, "failed", 1)
                        continue

                    processed = await asyncio.to_thread(
                        scraper.validate_and_process_image,
                        raw_bytes,
                        allowed_formats=scraper.DEFAULT_ALLOWED_FORMATS,
                        min_width=min_dim,
                        min_height=min_dim,
                        convert_to=convert_to,
                        max_resize=max_resize,
                    )
                    if processed is None:
                        continue

                    out_bytes, ext, width, height = processed
                    out_hash = hashlib.sha256(out_bytes).hexdigest()
                    if not self.state.mark_sha256_seen(job_id, out_hash):
                        self.state.incr_stat(job_id, "dupes", 1)
                        continue

                    filename = f"{slug}_{out_hash[:12]}.{ext}"
                    stored_uri = await asyncio.to_thread(
                        self.storage.put_bytes,
                        f"{job_id}/raw/{filename}",
                        out_bytes,
                        local_root=raw_dir,
                    )

                    saved_messages.append(
                        {
                            "job_id": job_id,
                            "round_idx": round_idx,
                            "topic": topic,
                            "path": stored_uri,
                            "filename": filename,
                            "sha256": out_hash,
                            "meta": {
                                "query": query,
                                "source": cand.source,
                                "url": cand.url,
                                "page_url": cand.page_url,
                                "title": cand.title,
                                "license": cand.license,
                                "creator": cand.creator,
                                "width": width,
                                "height": height,
                            },
                        }
                    )
        return saved_messages

    def run(self, stop_event: threading.Event | None = None) -> None:
        self.broker.consume(
            Queues.SCRAPE,
            self.handle_message,
            prefetch=1,
            max_retries=self.config.max_retries,
            on_dead_letter=_make_dead_letter_handler(self.broker, self.state),
            stop_event=stop_event,
        )


# ==============================================================================
# 2. CPU TECHNICAL HYGIENE WORKER (CPU-bound + early-exit before GPU)
# ==============================================================================
class TechnicalWorker:
    """Consumes `eval.technical`, runs Stage 1 + OpenCV watermark check, early-exits junk."""

    def __init__(
        self,
        broker: MessageBroker,
        state: StateStore,
        config: DistributedConfig | None = None,
        storage: ObjectStorage | None = None,
    ) -> None:
        self.broker = broker
        self.state = state
        self.config = config or DistributedConfig()
        self.storage = storage or create_storage(self.config)

    def handle_message(self, payload: dict[str, Any]) -> None:
        job_id = str(payload["job_id"])
        meta = self.state.get_job_meta(job_id)
        eval_cfg = _build_eval_config_from_meta(meta)
        img_path = self.storage.ensure_local(str(payload["path"]))

        tech = analyze_image_technical(img_path, eval_cfg.technical)
        det = detect_text_watermark(img_path, eval_cfg.detectors) if tech.valid else DetectorMetrics()

        out_msg = {
            **payload,
            "tech": tech.to_dict(),
            "det": asdict(det),
        }

        # CPU Early-Exit: skip GPU queue for corrupt or blank/low-information images!
        early_exit = (not tech.valid) or bool(set(tech.issues) & evaluate.EARLY_EXIT_CPU_ISSUES)
        if early_exit or not eval_cfg.use_semantic:
            if early_exit:
                self.state.incr_stat(job_id, "early_exit", 1)
            out_msg["sem_scores"] = None
            out_msg["emb_b64"] = None
            self.broker.publish(RoutingKeys.FINALIZE, out_msg)
            return

        self.state.incr_stat(job_id, "tech_passed", 1)
        self.broker.publish(RoutingKeys.GPU, out_msg)

    def run(self, stop_event: threading.Event | None = None) -> None:
        self.broker.consume(
            Queues.TECHNICAL,
            self.handle_message,
            prefetch=8,
            max_retries=self.config.max_retries,
            on_dead_letter=_make_dead_letter_handler(self.broker, self.state),
            stop_event=stop_event,
        )


# ==============================================================================
# 3. WARM PERSISTENT GPU WORKER (True CUDA Micro-Batching + Redis Embedding Cache)
# ==============================================================================
class GPUWorker:
    """Keeps SigLIP (and optional YOLO-World) warm in VRAM; processes true GPU micro-batches."""

    def __init__(
        self,
        broker: MessageBroker,
        state: StateStore,
        config: DistributedConfig | None = None,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "auto",
        scorer: VisionTextScorer | None = None,
        storage: ObjectStorage | None = None,
    ) -> None:
        self.broker = broker
        self.state = state
        self.config = config or DistributedConfig()
        self.model_id = model_id
        self.device = device
        self._scorer = scorer
        self.storage = storage or create_storage(self.config)
        self._yolo_cache: dict[tuple[str, tuple[str, ...]], YOLOWorldObjectChecker] = {}

    def _get_scorer(self) -> VisionTextScorer:
        if self._scorer is None:
            self._scorer = VisionTextScorer(model_id=self.model_id, device=self.device)
        return self._scorer

    def handle_message(self, payload: dict[str, Any]) -> None:
        outcomes = self.handle_batch([payload])
        if outcomes[0] is not None:
            raise outcomes[0]

    def handle_batch(self, payloads: Sequence[dict[str, Any]]) -> list[Exception | None]:
        """Score a micro-batch of images in ONE batched CUDA pass (checking Redis cache first)."""
        n = len(payloads)
        outcomes: list[Exception | None] = [None] * n
        if n == 0:
            return outcomes

        scorer = self._get_scorer()
        local_paths: list[Path | None] = [None] * n
        embs: list[np.ndarray | None] = [None] * n
        miss_indices: list[int] = []
        miss_paths: list[Path] = []

        for i, payload in enumerate(payloads):
            try:
                job_id = str(payload["job_id"])
                sha256 = str(payload.get("sha256", ""))
                local_p = self.storage.ensure_local(str(payload["path"]))
                if not local_p.exists():
                    raise FileNotFoundError(f"Image not found: {local_p}")
                local_paths[i] = local_p

                cached = self.state.get_cached_embedding(sha256) if sha256 else None
                if cached is not None:
                    embs[i] = cached
                    self.state.incr_stat(job_id, "gpu_cache_hits", 1)
                else:
                    miss_indices.append(i)
                    miss_paths.append(local_p)
            except Exception as exc:
                outcomes[i] = exc

        if miss_paths:
            batch_embs = scorer.encode_images(
                miss_paths,
                batch_size=len(miss_paths),
                show_progress=False,
            )
            for pos, orig_i in enumerate(miss_indices):
                vec = batch_embs[pos]
                embs[orig_i] = vec
                sha256 = str(payloads[orig_i].get("sha256", ""))
                if sha256:
                    self.state.set_cached_embedding(
                        sha256, vec, ttl_s=self.config.embedding_cache_ttl_s
                    )

        by_topic: dict[str, list[int]] = {}
        for i, payload in enumerate(payloads):
            if outcomes[i] is not None or embs[i] is None:
                continue
            by_topic.setdefault(str(payload["topic"]), []).append(i)

        meta_cache: dict[str, evaluate.EvalConfig] = {}

        for topic, idxs in by_topic.items():
            mat = np.vstack([embs[i] for i in idxs])  # type: ignore[arg-type]
            score_bundle = scorer.score_embeddings(mat, query=topic)

            for pos, i in enumerate(idxs):
                try:
                    payload = payloads[i]
                    job_id = str(payload["job_id"])
                    if job_id not in meta_cache:
                        meta_cache[job_id] = _build_eval_config_from_meta(self.state.get_job_meta(job_id))
                    eval_cfg = meta_cache[job_id]

                    rel = float(score_bundle["relevance_score"][pos])
                    raw_cos = float(score_bundle["raw_query_cosine"][pos])
                    aes = float(score_bundle["aesthetic_score"][pos])
                    junk = float(score_bundle["junk_score"][pos])
                    junk_lbl = str(score_bundle["junk_label"][pos])
                    unsafe_arr = score_bundle.get("unsafe_score")
                    unsafe_lbls = score_bundle.get("unsafe_label")
                    unsafe_score = float(unsafe_arr[pos]) if unsafe_arr is not None else 0.0
                    unsafe_lbl = str(unsafe_lbls[pos]) if unsafe_lbls is not None else ""

                    det_dict = dict(payload.get("det") or {})
                    if eval_cfg.detectors.enable_object_check and local_paths[i] is not None:
                        classes = eval_cfg.detectors.object_classes or (topic,)
                        key = (eval_cfg.detectors.yolo_model, tuple(classes))
                        if key not in self._yolo_cache:
                            self._yolo_cache[key] = YOLOWorldObjectChecker(
                                model_name=eval_cfg.detectors.yolo_model,
                                classes=classes,
                                device=self.device,
                            )
                        obj_m = self._yolo_cache[key].check_images(
                            [local_paths[i]], eval_cfg.detectors, batch_size=1, show_progress=False
                        )[0]
                        det_dict["object_checked"] = True
                        det_dict["object_detected"] = obj_m.object_detected
                        det_dict["object_count"] = obj_m.object_count
                        det_dict["object_max_conf"] = obj_m.object_max_conf
                        det_dict["object_max_area_ratio"] = obj_m.object_max_area_ratio
                        det_dict["object_boxes"] = obj_m.object_boxes
                        existing_issues = list(det_dict.get("issues") or [])
                        for iss in obj_m.issues:
                            if iss not in existing_issues:
                                existing_issues.append(iss)
                        det_dict["issues"] = existing_issues

                    emb_b64 = base64.b64encode(
                        np.asarray(embs[i], dtype=np.float16).tobytes()
                    ).decode("ascii")
                    self.state.incr_stat(job_id, "gpu_scored", 1)

                    out_msg = {
                        **payload,
                        "det": det_dict,
                        "sem_scores": {
                            "relevance_score": None if np.isnan(rel) else round(rel, 4),
                            "raw_query_cosine": None if np.isnan(raw_cos) else round(raw_cos, 4),
                            "aesthetic_score": round(aes, 4),
                            "junk_score": round(junk, 4),
                            "junk_label": junk_lbl,
                            "unsafe_score": round(unsafe_score, 4),
                            "unsafe_label": unsafe_lbl,
                        },
                        "emb_b64": emb_b64,
                    }
                    self.broker.publish(RoutingKeys.FINALIZE, out_msg)
                except Exception as exc:
                    outcomes[i] = exc

        return outcomes

    def run(self, stop_event: threading.Event | None = None) -> None:
        self._get_scorer()
        self.broker.consume_batch(
            Queues.GPU,
            self.handle_batch,
            batch_size=self.config.gpu_batch_size,
            batch_wait_ms=self.config.gpu_batch_wait_ms,
            max_retries=self.config.max_retries,
            on_dead_letter=_make_dead_letter_handler(self.broker, self.state),
            stop_event=stop_event,
        )


# ==============================================================================
# 4. OBSERVER / FINALIZE WORKER (Redis Lock + FAISS Dedupe, Drift, Refill & Export)
# ==============================================================================
class FinalizeWorker:
    """Aggregates scored items with exactly-once Redis lock, refills or exports final dataset."""

    def __init__(
        self,
        broker: MessageBroker,
        state: StateStore,
        config: DistributedConfig | None = None,
        storage: ObjectStorage | None = None,
    ) -> None:
        self.broker = broker
        self.state = state
        self.config = config or DistributedConfig()
        self.storage = storage or create_storage(self.config)

    def handle_message(self, payload: dict[str, Any]) -> None:
        job_id = str(payload["job_id"])
        if not payload.get("_check_finalize"):
            self.state.append_record(job_id, payload)
            remaining = self.state.add_inflight(job_id, -1)
        else:
            remaining = self.state.get_inflight(job_id)

        if remaining > 0:
            return

        meta = self.state.get_job_meta(job_id)
        if not meta or meta.get("status") in ("completed", "failed"):
            return

        round_idx = int(meta.get("round", 0))
        lock_key = f"finalize:{job_id}:r{round_idx}"
        if not self.state.acquire_lock(lock_key, ttl_s=300):
            logger.debug("Finalize lock already held for %s; skipping duplicate trigger.", lock_key)
            return
        try:
            meta_fresh = self.state.get_job_meta(job_id)
            if meta_fresh.get("status") in ("completed", "failed"):
                return
            if self.state.get_inflight(job_id) > 0:
                return
            self._finalize_round(job_id, meta_fresh)
        finally:
            self.state.release_lock(lock_key)

    def _finalize_round(self, job_id: str, meta: dict[str, Any]) -> None:
        eval_cfg = _build_eval_config_from_meta(meta)
        raw_items = self.state.get_records(job_id)
        topic = str(meta["topic"])
        target = int(meta["target"])
        round_idx = int(meta.get("round", 0))
        max_rounds = int(meta.get("max_rounds", 3))
        root_dir = Path(meta["output_dir"])
        eval_dir = Path(meta["eval_dir"])
        dataset_dir = Path(meta["dataset_dir"])
        eval_dir.mkdir(parents=True, exist_ok=True)

        # Deduplicate accumulated list by filename in case of message redelivery
        by_fname: dict[str, dict[str, Any]] = {}
        for item in raw_items:
            by_fname[str(item["filename"])] = item
        items = list(by_fname.values())

        # Reconstruct TechnicalMetrics, embeddings & pre-scores for FAISS dedupe + outliers
        valid_positions: list[int] = []
        valid_filenames: list[str] = []
        valid_dhashes: list[str] = []
        pre_scores: list[float] = []
        emb_list: list[np.ndarray] = []

        for idx, item in enumerate(items):
            t_dict = item["tech"]
            if not t_dict.get("valid", False):
                continue
            if set(t_dict.get("issues") or []) & evaluate.EARLY_EXIT_CPU_ISSUES:
                continue
            valid_positions.append(idx)
            valid_filenames.append(str(item["filename"]))
            valid_dhashes.append(str(t_dict.get("dhash") or ""))

            s = float(t_dict.get("technical_score") or 0.0)
            sem = item.get("sem_scores")
            if sem:
                rel = sem.get("relevance_score")
                aes = float(sem.get("aesthetic_score") or 0.5)
                junk = float(sem.get("junk_score") or 0.0)
                if rel is not None:
                    s = 0.35 * s + 0.35 * float(rel) + 0.15 * aes + 0.15 * (1.0 - junk)
                else:
                    s = 0.50 * s + 0.25 * aes + 0.25 * (1.0 - junk)
            pre_scores.append(s)

            if item.get("emb_b64"):
                vec = np.frombuffer(base64.b64decode(item["emb_b64"]), dtype=np.float16).astype(
                    np.float32
                )
                emb_list.append(vec)

        embeddings = (
            np.vstack(emb_list)
            if (emb_list and len(emb_list) == len(valid_positions))
            else None
        )

        sem_valid_list, dup_clusters = find_near_duplicates_and_outliers(
            valid_filenames,
            valid_dhashes,
            pre_scores,
            embeddings,
            eval_cfg.semantic,
        )
        coords_2d = project_embeddings_2d(embeddings)

        sem_by_idx: dict[int, SemanticMetrics] = {}
        coords_by_idx: dict[int, tuple[float, float]] = {}
        for pos, orig_idx in enumerate(valid_positions):
            sem_m = sem_valid_list[pos]
            sem_scores = items[orig_idx].get("sem_scores")
            if sem_scores:
                sem_m.relevance_score = sem_scores.get("relevance_score")
                sem_m.raw_query_cosine = sem_scores.get("raw_query_cosine")
                sem_m.aesthetic_score = sem_scores.get("aesthetic_score")
                sem_m.junk_score = sem_scores.get("junk_score")
                sem_m.junk_label = str(sem_scores.get("junk_label") or "")
                if (
                    sem_m.relevance_score is not None
                    and sem_m.relevance_score < eval_cfg.semantic.min_relevance
                ):
                    sem_m.issues.append("off_topic")
                if (
                    sem_m.junk_score is not None
                    and sem_m.junk_score >= eval_cfg.semantic.max_junk_prob
                ):
                    sem_m.issues.append("junk_content")
                    sem_m.issues.append(f"junk:{sem_m.junk_label}")
            sem_by_idx[orig_idx] = sem_m
            if pos < len(coords_2d):
                coords_by_idx[orig_idx] = coords_2d[pos]

        # Build unified evaluation records
        records: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            t_dict = item["tech"]
            det_dict = item.get("det") or {}
            src_meta = item.get("meta") or {}
            sem = sem_by_idx.get(idx)
            xy = coords_by_idx.get(idx)

            tech_obj = TechnicalMetrics(**{k: v for k, v in t_dict.items() if k in TechnicalMetrics.__dataclass_fields__})
            q_score = evaluate.compute_quality_score(tech_obj, sem, has_query=True)
            wm_score = float(det_dict.get("watermark_text_score") or 0.0)
            if wm_score >= 0.35:
                q_score = round(max(0.0, q_score - wm_score * 12.0), 2)

            reasons: list[str] = []
            for r in (
                list(t_dict.get("issues") or [])
                + list(det_dict.get("issues") or [])
                + (sem.issues if sem else [])
            ):
                if r not in reasons:
                    reasons.append(r)

            decision = evaluate.classify_decision(q_score, reasons, eval_cfg)
            records.append(
                {
                    **t_dict,
                    "query": topic,
                    "source": src_meta.get("source", ""),
                    "url": src_meta.get("url", ""),
                    "page_url": src_meta.get("page_url", ""),
                    "title": src_meta.get("title", ""),
                    "license": src_meta.get("license", ""),
                    "creator": src_meta.get("creator", ""),
                    "relevance_score": sem.relevance_score if sem else None,
                    "raw_query_cosine": sem.raw_query_cosine if sem else None,
                    "aesthetic_score": sem.aesthetic_score if sem else None,
                    "junk_score": sem.junk_score if sem else None,
                    "junk_label": sem.junk_label if sem else "",
                    "knn_similarity": sem.knn_similarity if sem else None,
                    "uniqueness_score": sem.uniqueness_score if sem else None,
                    "is_semantic_outlier": sem.is_semantic_outlier if sem else False,
                    "is_near_duplicate": sem.is_near_duplicate if sem else False,
                    "duplicate_of": sem.duplicate_of if sem else "",
                    "duplicate_cluster_id": sem.duplicate_cluster_id if sem else None,
                    "duplicate_cluster_size": sem.duplicate_cluster_size if sem else 1,
                    "duplicate_similarity": sem.duplicate_similarity if sem else None,
                    "text_area_ratio": det_dict.get("text_area_ratio", 0.0),
                    "border_watermark_ratio": det_dict.get("border_watermark_ratio", 0.0),
                    "watermark_text_score": wm_score,
                    "object_detected": det_dict.get("object_detected"),
                    "object_count": det_dict.get("object_count", 0),
                    "object_max_conf": det_dict.get("object_max_conf"),
                    "object_max_area_ratio": det_dict.get("object_max_area_ratio"),
                    "object_boxes": det_dict.get("object_boxes") or [],
                    "embed_x": xy[0] if xy else None,
                    "embed_y": xy[1] if xy else None,
                    "visual_cluster_id": None,
                    "quality_score": q_score,
                    "rule_quality_score": q_score,
                    "rule_decision": decision,
                    "learned_keep_prob": None,
                    "uncertainty_score": None,
                    "domain_reputation": None,
                    "observer_model_version": 0,
                    "reasons": reasons,
                    "decision": decision,
                }
            )

        # Apply active QualityObserver model (if promoted)
        observer = QualityObserver(eval_cfg.observer_dir) if eval_cfg.use_observer else None
        if observer is not None:
            preds = observer.predict_batch(records, embeddings=embeddings, valid_indices=valid_positions)
            w = eval_cfg.observer_weight
            for idx, pred in enumerate(preds):
                if pred is None:
                    continue
                rec = records[idx]
                rec["learned_keep_prob"] = pred.learned_keep_prob
                rec["uncertainty_score"] = pred.uncertainty_score
                rec["domain_reputation"] = pred.domain_reputation
                rec["observer_model_version"] = pred.model_version
                rec["quality_score"] = round(
                    (1.0 - w) * rec["rule_quality_score"] + w * (pred.learned_keep_prob * 100.0), 2
                )
                if "corrupt" not in rec["reasons"] and "near_duplicate" not in rec["reasons"]:
                    if pred.disagrees_with_rules:
                        rec["reasons"].append("observer_disagreement")
                        rec["decision"] = "review"

        kept_records = [r for r in records if r["decision"] == "keep"]
        kept_now = len(kept_records)

        # Autonomous Distributed Refill: if short of target and rounds remain, enqueue next round!
        if kept_now < target and (round_idx + 1) < max_rounds and not self.state.is_stopped(job_id):
            next_round = round_idx + 1
            deficit = target - kept_now
            obs_rate = max(0.20, kept_now / max(1, len(records)))
            budget = max(deficit + 4, int(math.ceil((deficit / obs_rate) * 1.25)))
            next_queries = build_dataset.expand_topic_queries(topic, next_round)
            per_q = max(1, math.ceil(budget / max(1, len(next_queries))))

            self.state.update_job_meta(job_id, {"round": next_round})
            self.state.add_inflight(job_id, len(next_queries))
            self.state.incr_stat(job_id, "queries_enqueued", len(next_queries))
            for q in next_queries:
                self.broker.publish(
                    RoutingKeys.SCRAPE,
                    {
                        "job_id": job_id,
                        "round_idx": next_round,
                        "topic": topic,
                        "query": q,
                        "count": per_q,
                        "raw_dir": meta["raw_dir"],
                        "source": meta.get("source", "auto"),
                        "min_dim": eval_cfg.technical.min_dimension,
                        "convert_to": meta.get("convert_to", "jpg"),
                        "max_resize": meta.get("max_resize", [1024, 1024]),
                    },
                )
            logger.info(
                "Job %s: kept=%d/%d after round %d -> dispatched refill round %d (%d queries).",
                job_id,
                kept_now,
                target,
                round_idx + 1,
                next_round + 1,
                len(next_queries),
            )
            return

        # Target achieved (or max rounds reached): finalize, record in Observer, export!
        self.state.request_stop(job_id)
        decision_counts = Counter(r["decision"] for r in records)
        issue_counts = Counter(rs for r in records for rs in r["reasons"])
        avg_q = round(sum(r["quality_score"] for r in records) / len(records), 2) if records else 0.0
        wall_s = round(time.time() - float(meta.get("started_ts", time.time())), 2)
        stats = self.state.get_stats(job_id)

        summary: dict[str, Any] = {
            "input_dir": meta["raw_dir"],
            "output_dir": str(eval_dir),
            "query": topic,
            "semantic_model": eval_cfg.semantic.model_id if eval_cfg.use_semantic else None,
            "total": len(records),
            "keep": decision_counts.get("keep", 0),
            "review": decision_counts.get("review", 0),
            "reject": decision_counts.get("reject", 0),
            "duplicate_clusters": len(dup_clusters),
            "near_duplicates": sum(1 for r in records if r["is_near_duplicate"]),
            "avg_quality_score": avg_q,
            "observer_model_version": observer.active_model_version if observer else 0,
            "drift_alerts": [],
            "issue_counts": dict(issue_counts.most_common()),
            "telemetry": {
                "scrape_candidates": int(stats.get("scraped", len(records))),
                "scrape_blocked_policy": int(stats.get("policy_blocked", 0)),
                "early_exit_skipped": int(stats.get("early_exit", 0)),
                "gpu_cache_hits": int(stats.get("gpu_cache_hits", 0)),
                "total_eval_s": wall_s,
                "effective_yield": round(kept_now / max(1, len(records)), 4),
                "sec_per_clean_img": round(wall_s / kept_now, 3) if kept_now > 0 else None,
            },
        }

        if observer is not None:
            run_id, drift_alerts = observer.record_run(
                records, summary, embeddings=embeddings, valid_indices=valid_positions
            )
            summary["observer_run_id"] = run_id
            summary["drift_alerts"] = [asdict(a) for a in drift_alerts]
            # Sync freshly exported learned_policy.json straight into Redis for live scraper workers!
            self.state.sync_policy_from_file(observer.policy_path)

        # Write eval artifacts
        for rec in records:
            if str(rec.get("path", "")).startswith("s3://"):
                rec["path"] = str(self.storage.ensure_local(str(rec["path"])))
        with (eval_dir / "eval_manifest.jsonl").open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        (eval_dir / "eval_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        report_path = generate_html_report(records, summary, eval_dir / "report.html")

        # Diversity cap & training-ready export
        kept_records.sort(key=lambda r: float(r["quality_score"]), reverse=True)
        final_kept = kept_records[:target]
        export_info = build_dataset.export_training_dataset(
            final_kept,
            dataset_dir=dataset_dir,
            topic=topic,
            task=str(meta.get("task", "general")),
            split_ratios=tuple(meta.get("split_ratios", [0.8, 0.1, 0.1])),
            no_split=bool(meta.get("no_split", False)),
        )

        # Dataset card + Efficiency dashboard
        b_cfg = build_dataset.BuildConfig(
            topic=topic,
            target=target,
            task=str(meta.get("task", "general")),
            output_dir=root_dir,
        )
        card_path = build_dataset.write_dataset_card(
            root_dir / "dataset_card.md",
            config=b_cfg,
            rounds_used=round_idx + 1,
            queries_run=list(meta.get("queries_run") or [topic]),
            raw_downloaded=len(records),
            eval_summary=summary,
            export_info=export_info,
            kept_records=final_kept,
            total_wall_s=wall_s,
        )
        dash_path = None
        if observer is not None:
            dash_path = generate_efficiency_dashboard(
                observer.compute_efficiency_metrics(),
                root_dir / "efficiency_dashboard.html",
            )

        self.state.incr_stat(job_id, "kept", len(final_kept))
        result = {
            "job_id": job_id,
            "topic": topic,
            "task": meta.get("task", "general"),
            "kept": len(final_kept),
            "target": target,
            "raw_evaluated": len(records),
            "rounds_used": round_idx + 1,
            "split_counts": export_info["split_counts"],
            "dataset_dir": export_info["dataset_dir"],
            "data_yaml": export_info["data_yaml"],
            "dataset_card": str(card_path),
            "report_html": str(report_path),
            "efficiency_dashboard": str(dash_path) if dash_path else None,
            "wall_time_s": wall_s,
        }
        self.state.set_job_result(job_id, result)
        self.state.update_job_meta(job_id, {"status": "completed"})

    def run(self, stop_event: threading.Event | None = None) -> None:
        self.broker.consume(
            Queues.FINALIZE,
            self.handle_message,
            prefetch=16,
            max_retries=self.config.max_retries,
            on_dead_letter=_make_dead_letter_handler(self.broker, self.state),
            stop_event=stop_event,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a distributed RabbitMQ + Redis pipeline worker.")
    parser.add_argument("role", choices=("scrape", "technical", "gpu", "finalize"))
    parser.add_argument("--rabbitmq-url", default=DistributedConfig.rabbitmq_url)
    parser.add_argument("--redis-url", default=DistributedConfig.redis_url)
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="SigLIP/CLIP model ID for gpu worker")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s]: %(message)s",
        stream=sys.stderr,
    )
    cfg = DistributedConfig(rabbitmq_url=args.rabbitmq_url, redis_url=args.redis_url)
    broker = RabbitMQBroker(cfg.rabbitmq_url)
    state = RedisStateStore(cfg.redis_url, job_ttl_s=cfg.job_ttl_s)

    try:
        if args.role == "scrape":
            ScrapeWorker(broker, state, cfg).run()
        elif args.role == "technical":
            TechnicalWorker(broker, state, cfg).run()
        elif args.role == "gpu":
            GPUWorker(broker, state, cfg, model_id=args.model, device=args.device).run()
        elif args.role == "finalize":
            FinalizeWorker(broker, state, cfg).run()
    except KeyboardInterrupt:
        logger.info("Worker '%s' shutting down cleanly.", args.role)
    finally:
        broker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
