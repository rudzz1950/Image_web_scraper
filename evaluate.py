"""Multi-stage Image Dataset Quality Evaluation & Curation Pipeline.

Combines the strongest curation patterns from CleanVision (normalized [0,1] technical
hygiene), fastdup (FAISS connected-component deduplication + kNN outlier scoring),
DataComp / Data-Juicer (SigLIP query alignment + negative junk/watermark prompts +
CLIP-IQA aesthetics), Lightly / SemDeDup (cluster-balanced diversity selection),
and standalone interactive HTML reporting.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from tqdm import tqdm

from curator.compliance import (
    DEFAULT_ALLOWED_LICENSES,
    ComplianceConfig,
    blur_faces_and_export,
    is_license_allowed,
)
from curator.detectors import (
    DetectorConfig,
    DetectorMetrics,
    YOLOWorldObjectChecker,
    detect_text_watermark,
)
from curator.observer import DEFAULT_OBSERVER_DIR, QualityObserver
from curator.recipes import apply_recipe_to_config, dump_config_to_yaml, load_recipe_yaml
from curator.report import generate_html_report
from curator.semantic import (
    DEFAULT_MODEL_ID,
    SemanticConfig,
    SemanticMetrics,
    VisionTextScorer,
    find_near_duplicates_and_outliers,
    project_embeddings_2d,
    select_diverse_subset,
)
from curator.technical import TechnicalConfig, TechnicalMetrics, analyze_image_technical

logger = logging.getLogger("image_curator")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".tif"}

HARD_REJECT_ISSUES = {
    "corrupt",
    "near_duplicate",
    "low_information",
    "off_topic",
    "junk_content",
    "object_missing",
    "unsafe_content",
    "license_unverified",
}

# Stage 1 issues that guarantee rejection, allowing CPU early-exit before GPU SigLIP.
EARLY_EXIT_CPU_ISSUES = {"low_information"}


@dataclass
class EvalConfig:
    """End-to-end configuration for dataset quality evaluation."""

    input_dir: Path
    query: str | None = None
    output_dir: Path | None = None
    export_dir: Path | None = None
    export_mode: str = "copy"  # copy | hardlink | symlink
    flat_export: bool = False
    workers: int = 8
    use_semantic: bool = True
    max_keep: int | None = None
    min_quality_keep: float = 55.0
    min_quality_review: float = 38.0
    report_max_images: int = 500
    generate_report: bool = True
    use_observer: bool = True
    observer_dir: Path = DEFAULT_OBSERVER_DIR
    observer_weight: float = 0.40
    verbose: bool = False
    technical: TechnicalConfig = field(default_factory=TechnicalConfig)
    semantic: SemanticConfig = field(default_factory=SemanticConfig)
    detectors: DetectorConfig = field(default_factory=DetectorConfig)
    compliance: ComplianceConfig = field(default_factory=ComplianceConfig)
    recipe_path: Path | None = None
    dump_config_path: Path | None = None


def discover_images(
    input_dir: Path,
    manifest_name: str = "manifest.jsonl",
) -> tuple[list[Path], dict[str, dict[str, Any]], str | None]:
    """Find image files in *input_dir* and load optional metadata from scraper manifest.jsonl."""
    meta_by_name: dict[str, dict[str, Any]] = {}
    inferred_queries: Counter[str] = Counter()

    manifest_path = input_dir / manifest_name
    if manifest_path.exists():
        try:
            with manifest_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    fname = rec.get("filename")
                    if fname:
                        meta_by_name[str(fname)] = rec
                    if q := rec.get("query"):
                        inferred_queries[str(q)] += 1
        except OSError as exc:
            logger.warning("Could not read manifest %s: %s", manifest_path, exc)

    image_paths = sorted(
        p
        for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    inferred_query = inferred_queries.most_common(1)[0][0] if inferred_queries else None
    return image_paths, meta_by_name, inferred_query


def compute_quality_score(
    tech: TechnicalMetrics,
    sem: SemanticMetrics | None,
    *,
    has_query: bool,
) -> float:
    """Compute a transparent [0, 100] composite quality score."""
    if not tech.valid:
        return 0.0

    if sem is None or sem.aesthetic_score is None:
        return round(tech.technical_score * 100.0, 2)

    clean_photo_score = 1.0 - float(sem.junk_score or 0.0)
    aesthetic = float(sem.aesthetic_score)
    uniqueness = float(sem.uniqueness_score) if sem.uniqueness_score is not None else 0.5

    if has_query and sem.relevance_score is not None:
        raw = (
            0.30 * tech.technical_score
            + 0.35 * float(sem.relevance_score)
            + 0.15 * aesthetic
            + 0.15 * clean_photo_score
            + 0.05 * uniqueness
        )
    else:
        raw = (
            0.45 * tech.technical_score
            + 0.25 * aesthetic
            + 0.20 * clean_photo_score
            + 0.10 * uniqueness
        )
    return round(max(0.0, min(100.0, raw * 100.0)), 2)


def classify_decision(
    quality_score: float,
    reasons: Sequence[str],
    config: EvalConfig,
) -> str:
    """Assign 'keep', 'review', or 'reject' from composite score and issue tags."""
    reason_set = set(reasons)
    if reason_set & HARD_REJECT_ISSUES:
        return "reject"
    if quality_score < config.min_quality_review:
        return "reject"
    if len(reason_set) >= 2:
        return "reject"
    if reason_set or quality_score < config.min_quality_keep:
        return "review"
    return "keep"


def _export_file(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            shutil.copy2(src, dst)
    elif mode == "symlink":
        try:
            os.symlink(src.resolve(), dst)
            return
        except OSError:
            shutil.copy2(src, dst)
    else:
        shutil.copy2(src, dst)


def evaluate_dataset(config: EvalConfig) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the full 5-stage quality evaluation pipeline on *config.input_dir*."""
    if not config.input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {config.input_dir}")

    output_dir = config.output_dir or config.input_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths, meta_by_name, inferred_query = discover_images(config.input_dir)
    effective_query = config.query if config.query is not None else inferred_query

    if not image_paths:
        summary = {
            "input_dir": str(config.input_dir),
            "query": effective_query or "",
            "semantic_model": config.semantic.model_id if config.use_semantic else None,
            "total": 0,
            "keep": 0,
            "review": 0,
            "reject": 0,
            "duplicate_clusters": 0,
            "near_duplicates": 0,
            "avg_quality_score": 0.0,
            "telemetry": {},
        }
        return [], summary

    t_total_start = time.perf_counter()
    scrape_telemetry: dict[str, Any] = {}
    scrape_stats_path = config.input_dir / "scrape_stats.json"
    if scrape_stats_path.exists():
        try:
            scrape_telemetry = json.loads(scrape_stats_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            scrape_telemetry = {}

    # ------------------------------------------------------------------
    # Stage 1: Technical Hygiene + Perceptual Hashing + Text/Watermark (CPU)
    # ------------------------------------------------------------------
    t_s1 = time.perf_counter()

    def _stage1_one(p: Path) -> tuple[TechnicalMetrics, DetectorMetrics]:
        tech = analyze_image_technical(p, config.technical)
        det = detect_text_watermark(p, config.detectors) if tech.valid else DetectorMetrics()
        return tech, det

    with ThreadPoolExecutor(max_workers=config.workers) as pool:
        stage1_pairs = list(
            tqdm(
                pool.map(_stage1_one, image_paths),
                total=len(image_paths),
                desc="Stage 1: Technical checks",
                unit="img",
                dynamic_ncols=True,
            )
        )
    tech_results: list[TechnicalMetrics] = [p[0] for p in stage1_pairs]
    det_results: list[DetectorMetrics] = [p[1] for p in stage1_pairs]
    stage1_tech_s = round(time.perf_counter() - t_s1, 4)

    # CPU Early-Exit: skip GPU inference on corrupt or blank/low-information images.
    valid_indices: list[int] = []
    early_exit_skipped = 0
    for i, t in enumerate(tech_results):
        if not t.valid:
            continue
        if set(t.issues) & EARLY_EXIT_CPU_ISSUES:
            early_exit_skipped += 1
            continue
        valid_indices.append(i)

    valid_paths = [Path(tech_results[i].path) for i in valid_indices]
    valid_filenames = [tech_results[i].filename for i in valid_indices]
    valid_dhashes = [tech_results[i].dhash for i in valid_indices]

    # ------------------------------------------------------------------
    # Stage 2 & 3: Semantic Embedding, Query Alignment, Junk & Aesthetics
    # ------------------------------------------------------------------
    embeddings: np.ndarray | None = None
    score_bundle: dict[str, Any] | None = None
    semantic_model_used: str | None = None
    peak_vram_mb = 0.0

    t_s2 = time.perf_counter()
    if config.use_semantic and valid_paths:
        cuda_available = False
        try:
            import torch

            cuda_available = torch.cuda.is_available() and config.semantic.device != "cpu"
            if cuda_available:
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            cuda_available = False

        scorer = VisionTextScorer(
            model_id=config.semantic.model_id,
            device=config.semantic.device,
        )
        semantic_model_used = scorer.model_id
        embeddings = scorer.encode_images(
            valid_paths,
            batch_size=config.semantic.batch_size,
        )
        score_bundle = scorer.score_embeddings(embeddings, query=effective_query)

        if cuda_available:
            try:
                import torch

                peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
            except Exception:
                peak_vram_mb = 0.0
    stage2_semantic_s = round(time.perf_counter() - t_s2, 4)

    # Pre-dedupe priority score so duplicate clusters keep the best image.
    pre_scores: list[float] = []
    for pos, orig_idx in enumerate(valid_indices):
        tech = tech_results[orig_idx]
        s = tech.technical_score
        if score_bundle is not None:
            aes = float(score_bundle["aesthetic_score"][pos])
            junk = float(score_bundle["junk_score"][pos])
            rel = score_bundle["relevance_score"][pos]
            if not np.isnan(rel):
                s = 0.35 * s + 0.35 * float(rel) + 0.15 * aes + 0.15 * (1.0 - junk)
            else:
                s = 0.50 * s + 0.25 * aes + 0.25 * (1.0 - junk)
        pre_scores.append(s)

    # ------------------------------------------------------------------
    # Stage 2b & 4a: FAISS + pHash Connected-Component Dedupe & kNN Outliers
    # ------------------------------------------------------------------
    t_s3 = time.perf_counter()
    sem_valid_list, duplicate_clusters = find_near_duplicates_and_outliers(
        valid_filenames,
        valid_dhashes,
        pre_scores,
        embeddings,
        config.semantic,
    )
    stage3_dedupe_s = round(time.perf_counter() - t_s3, 4)

    # Attach semantic scores and issue flags onto each valid SemanticMetrics object.
    if score_bundle is not None:
        for pos, sem in enumerate(sem_valid_list):
            rel = score_bundle["relevance_score"][pos]
            raw_cos = score_bundle["raw_query_cosine"][pos]
            aes = float(score_bundle["aesthetic_score"][pos])
            junk = float(score_bundle["junk_score"][pos])
            junk_lbl = str(score_bundle["junk_label"][pos])

            sem.aesthetic_score = round(aes, 4)
            sem.junk_score = round(junk, 4)
            sem.junk_label = junk_lbl

            if not np.isnan(rel):
                sem.relevance_score = round(float(rel), 4)
                sem.raw_query_cosine = round(float(raw_cos), 4)
                if sem.relevance_score < config.semantic.min_relevance:
                    sem.issues.append("off_topic")

            if sem.junk_score >= config.semantic.max_junk_prob:
                sem.issues.append("junk_content")
                sem.issues.append(f"junk:{junk_lbl}")

            unsafe_arr = score_bundle.get("unsafe_score")
            unsafe_lbls = score_bundle.get("unsafe_label")
            if unsafe_arr is not None:
                sem.unsafe_score = round(float(unsafe_arr[pos]), 4)
                sem.unsafe_label = str(unsafe_lbls[pos]) if unsafe_lbls else ""
                if (
                    config.compliance.enable_safety_filter
                    and sem.unsafe_score >= config.compliance.max_unsafe_prob
                ):
                    sem.issues.append("unsafe_content")
                    sem.issues.append(f"unsafe:{sem.unsafe_label}")

    sem_by_orig: dict[int, SemanticMetrics] = {
        orig_idx: sem_valid_list[pos] for pos, orig_idx in enumerate(valid_indices)
    }

    # 2D embedding coordinates for interactive FiftyOne-style scatter map in report.html
    embed_coords_2d = project_embeddings_2d(embeddings)
    coords_by_orig: dict[int, tuple[float, float]] = {
        orig_idx: embed_coords_2d[pos]
        for pos, orig_idx in enumerate(valid_indices)
        if pos < len(embed_coords_2d)
    }

    # ------------------------------------------------------------------
    # Stage 4c (Opt-in): YOLO-World Open-Vocabulary Object Presence Check
    # ------------------------------------------------------------------
    if config.detectors.enable_object_check and valid_indices:
        target_classes = config.detectors.object_classes or (
            (effective_query,) if effective_query else ()
        )
        if target_classes:
            # Skip already-rejected near-duplicates to save GPU time.
            obj_indices = [
                orig_idx
                for orig_idx in valid_indices
                if not sem_by_orig[orig_idx].is_near_duplicate
            ]
            if obj_indices:
                obj_paths = [Path(tech_results[i].path) for i in obj_indices]
                checker = YOLOWorldObjectChecker(
                    model_name=config.detectors.yolo_model,
                    classes=target_classes,
                    device=config.semantic.device,
                )
                obj_outputs = checker.check_images(obj_paths, config.detectors)
                for orig_idx, obj_m in zip(obj_indices, obj_outputs):
                    d = det_results[orig_idx]
                    d.object_checked = obj_m.object_checked
                    d.object_detected = obj_m.object_detected
                    d.object_count = obj_m.object_count
                    d.object_max_conf = obj_m.object_max_conf
                    d.object_max_area_ratio = obj_m.object_max_area_ratio
                    d.object_boxes = obj_m.object_boxes
                    for issue in obj_m.issues:
                        if issue not in d.issues:
                            d.issues.append(issue)

    # ------------------------------------------------------------------
    # Combine scores & assign initial keep / review / reject decisions
    # ------------------------------------------------------------------
    has_query = bool(effective_query and effective_query.strip())
    records: list[dict[str, Any]] = []
    valid_quality_scores: list[float] = []

    for orig_idx, tech in enumerate(tech_results):
        sem = sem_by_orig.get(orig_idx)
        det = det_results[orig_idx]
        quality_score = compute_quality_score(tech, sem, has_query=has_query)
        if det.watermark_text_score >= 0.35:
            quality_score = round(max(0.0, quality_score - det.watermark_text_score * 12.0), 2)

        reasons: list[str] = []
        for r in tech.issues + det.issues + (sem.issues if sem else []):
            if r not in reasons:
                reasons.append(r)

        src_meta = meta_by_name.get(tech.filename, {})
        license_val = str(src_meta.get("license", ""))
        if config.compliance.require_allowed_license and not is_license_allowed(
            license_val, config.compliance.allowed_licenses
        ):
            if "license_unverified" not in reasons:
                reasons.append("license_unverified")

        decision = classify_decision(quality_score, reasons, config)

        xy = coords_by_orig.get(orig_idx)
        record: dict[str, Any] = {
            **tech.to_dict(),
            "query": effective_query or src_meta.get("query", ""),
            "source": src_meta.get("source", ""),
            "url": src_meta.get("url", ""),
            "page_url": src_meta.get("page_url", ""),
            "title": src_meta.get("title", ""),
            "license": license_val,
            "creator": src_meta.get("creator", ""),
            "relevance_score": sem.relevance_score if sem else None,
            "raw_query_cosine": sem.raw_query_cosine if sem else None,
            "aesthetic_score": sem.aesthetic_score if sem else None,
            "junk_score": sem.junk_score if sem else None,
            "junk_label": sem.junk_label if sem else "",
            "unsafe_score": sem.unsafe_score if sem else None,
            "unsafe_label": sem.unsafe_label if sem else "",
            "pii_faces_blurred": 0,
            "knn_similarity": sem.knn_similarity if sem else None,
            "uniqueness_score": sem.uniqueness_score if sem else None,
            "is_semantic_outlier": sem.is_semantic_outlier if sem else False,
            "is_near_duplicate": sem.is_near_duplicate if sem else False,
            "duplicate_of": sem.duplicate_of if sem else "",
            "duplicate_cluster_id": sem.duplicate_cluster_id if sem else None,
            "duplicate_cluster_size": sem.duplicate_cluster_size if sem else 1,
            "duplicate_similarity": sem.duplicate_similarity if sem else None,
            "text_area_ratio": det.text_area_ratio,
            "border_watermark_ratio": det.border_watermark_ratio,
            "watermark_text_score": det.watermark_text_score,
            "object_detected": det.object_detected,
            "object_count": det.object_count,
            "object_max_conf": det.object_max_conf,
            "object_max_area_ratio": det.object_max_area_ratio,
            "object_boxes": det.object_boxes,
            "embed_x": xy[0] if xy else None,
            "embed_y": xy[1] if xy else None,
            "visual_cluster_id": None,
            "quality_score": quality_score,
            "rule_quality_score": quality_score,
            "rule_decision": decision,
            "learned_keep_prob": None,
            "uncertainty_score": None,
            "domain_reputation": None,
            "observer_model_version": 0,
            "reasons": reasons,
            "decision": decision,
        }
        records.append(record)
        if orig_idx in sem_by_orig:
            valid_quality_scores.append(quality_score)

    # ------------------------------------------------------------------
    # Stage 4a-bis: Continuous-Learning Observer Scoring & Active Learning
    # ------------------------------------------------------------------
    t_s4 = time.perf_counter()
    observer: QualityObserver | None = None
    if config.use_observer:
        observer = QualityObserver(config.observer_dir)
        obs_preds = observer.predict_batch(
            records,
            embeddings=embeddings,
            valid_indices=valid_indices,
        )
        w = max(0.0, min(0.85, config.observer_weight))
        keep_prob_thresh = observer.recommended_keep_threshold or 0.50

        for idx, pred in enumerate(obs_preds):
            if pred is None:
                continue
            rec = records[idx]
            rec["learned_keep_prob"] = pred.learned_keep_prob
            rec["uncertainty_score"] = pred.uncertainty_score
            rec["domain_reputation"] = pred.domain_reputation
            rec["observer_model_version"] = pred.model_version

            # Blend static rule score with learned probability (never overriding corrupt/duplicate).
            blended = round((1.0 - w) * rec["rule_quality_score"] + w * (pred.learned_keep_prob * 100.0), 2)
            rec["quality_score"] = blended

            if "corrupt" not in rec["reasons"] and "near_duplicate" not in rec["reasons"]:
                if pred.disagrees_with_rules:
                    if "observer_disagreement" not in rec["reasons"]:
                        rec["reasons"].append("observer_disagreement")
                    # Route disagreements to 'review' for fast active-learning feedback.
                    rec["decision"] = "review"
                elif pred.uncertainty_score >= 0.72 and rec["decision"] == "keep":
                    if "high_uncertainty" not in rec["reasons"]:
                        rec["reasons"].append("high_uncertainty")
                    rec["decision"] = "review"
                elif pred.learned_keep_prob < max(0.20, keep_prob_thresh - 0.25):
                    if "observer_low_quality" not in rec["reasons"]:
                        rec["reasons"].append("observer_low_quality")
                    rec["decision"] = "reject"

        # Refresh valid_quality_scores so diversity selection uses the blended scores.
        valid_quality_scores = [records[orig_idx]["quality_score"] for orig_idx in valid_indices]

    # ------------------------------------------------------------------
    # Stage 4b: Diversity-aware Coreset Selection (--max-keep N)
    # ------------------------------------------------------------------
    if config.max_keep is not None and valid_indices:
        keep_valid_positions = [
            pos
            for pos, orig_idx in enumerate(valid_indices)
            if records[orig_idx]["decision"] == "keep"
        ]
        if len(keep_valid_positions) > config.max_keep:
            selected_pos, cluster_map = select_diverse_subset(
                keep_valid_positions,
                valid_quality_scores,
                embeddings,
                config.max_keep,
            )
            for pos in keep_valid_positions:
                orig_idx = valid_indices[pos]
                if pos in cluster_map:
                    records[orig_idx]["visual_cluster_id"] = cluster_map[pos]
                if pos not in selected_pos:
                    records[orig_idx]["decision"] = "review"
                    if "diversity_pruned" not in records[orig_idx]["reasons"]:
                        records[orig_idx]["reasons"].append("diversity_pruned")
    stage4_observer_s = round(time.perf_counter() - t_s4, 4)

    # ------------------------------------------------------------------
    # Stage 5: Write eval_manifest.jsonl, eval_summary.json, report.html, Export
    # ------------------------------------------------------------------
    t_s5 = time.perf_counter()
    decision_counts = Counter(r["decision"] for r in records)
    issue_counts = Counter(reason for r in records for reason in r["reasons"])
    avg_quality = (
        round(sum(r["quality_score"] for r in records) / len(records), 2)
        if records
        else 0.0
    )

    keep_count = decision_counts.get("keep", 0)
    scrape_candidates = int(scrape_telemetry.get("candidates_seen") or 0)
    scrape_time_s = float(scrape_telemetry.get("wall_time_s") or 0.0)
    scrape_blocked_policy = int(scrape_telemetry.get("blocked_by_policy") or 0)

    summary: dict[str, Any] = {
        "input_dir": str(config.input_dir),
        "output_dir": str(output_dir),
        "query": effective_query or "",
        "semantic_model": semantic_model_used,
        "total": len(records),
        "keep": keep_count,
        "review": decision_counts.get("review", 0),
        "reject": decision_counts.get("reject", 0),
        "duplicate_clusters": len(duplicate_clusters),
        "near_duplicates": sum(1 for r in records if r["is_near_duplicate"]),
        "avg_quality_score": avg_quality,
        "observer_model_version": observer.active_model_version if observer else 0,
        "drift_alerts": [],
        "issue_counts": dict(issue_counts.most_common()),
        "telemetry": {
            "scrape_candidates": scrape_candidates,
            "scrape_blocked_policy": scrape_blocked_policy,
            "scrape_time_s": round(scrape_time_s, 3),
            "stage1_tech_s": stage1_tech_s,
            "stage2_semantic_s": stage2_semantic_s,
            "stage3_dedupe_s": stage3_dedupe_s,
            "stage4_observer_s": stage4_observer_s,
            "stage5_report_s": 0.0,
            "total_eval_s": 0.0,
            "early_exit_skipped": early_exit_skipped,
            "peak_vram_mb": peak_vram_mb,
            "effective_yield": round(
                keep_count / max(1, scrape_candidates or len(records)), 4
            ),
            "sec_per_clean_img": None,
        },
        "thresholds": {
            "min_quality_keep": config.min_quality_keep,
            "min_quality_review": config.min_quality_review,
            "max_keep": config.max_keep,
            "recipe": str(config.recipe_path) if config.recipe_path else None,
            "technical": asdict(config.technical),
            "semantic": asdict(config.semantic),
            "detectors": asdict(config.detectors),
        },
    }

    if config.generate_report:
        report_path = output_dir / "report.html"
        generate_html_report(
            records,
            summary,
            report_path,
            max_images=config.report_max_images,
        )
        summary["report_path"] = str(report_path)

    if config.export_dir is not None:
        export_records = (
            [r for r in records if r["decision"] == "keep"]
            if config.flat_export
            else records
        )
        for rec in export_records:
            src = Path(rec["path"])
            if not src.exists():
                continue
            dst = (
                config.export_dir / rec["filename"]
                if config.flat_export
                else config.export_dir / rec["decision"] / rec["filename"]
            )
            if config.compliance.blur_faces and rec["decision"] == "keep":
                rec["pii_faces_blurred"] = blur_faces_and_export(src, dst)
            else:
                _export_file(src, dst, config.export_mode)
        export_manifest = config.export_dir / "eval_manifest.jsonl"
        export_manifest.parent.mkdir(parents=True, exist_ok=True)
        with export_manifest.open("w", encoding="utf-8") as fh:
            for rec in export_records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        summary["export_dir"] = str(config.export_dir)

    stage5_report_s = round(time.perf_counter() - t_s5, 4)
    total_eval_s = round(time.perf_counter() - t_total_start, 4)
    summary["telemetry"]["stage5_report_s"] = stage5_report_s
    summary["telemetry"]["total_eval_s"] = total_eval_s
    if keep_count > 0:
        summary["telemetry"]["sec_per_clean_img"] = round(
            (scrape_time_s + total_eval_s) / keep_count, 3
        )

    if observer is not None:
        run_id, drift_alerts = observer.record_run(
            records,
            summary,
            embeddings=embeddings,
            valid_indices=valid_indices,
        )
        summary["observer_run_id"] = run_id
        summary["drift_alerts"] = [asdict(a) for a in drift_alerts]
        summary["learned_policy_path"] = str(observer.policy_path)
        if drift_alerts and config.generate_report:
            # Refresh report with drift alerts banner if any fired.
            generate_html_report(
                records,
                summary,
                output_dir / "report.html",
                max_images=config.report_max_images,
            )

    eval_manifest_path = output_dir / "eval_manifest.jsonl"
    with eval_manifest_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary_path = output_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return records, summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate, deduplicate, and curate scraped image datasets."
    )
    parser.add_argument(
        "input_dir",
        help="Directory containing scraped images (and optional manifest.jsonl)",
        type=Path,
    )
    parser.add_argument(
        "--config",
        dest="recipe_path",
        help="YAML curation recipe preset (e.g. configs/classification.yaml, configs/object_detection.yaml); explicit CLI flags override it",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--dump-config",
        dest="dump_config_path",
        help="Save effective configuration to a reusable YAML recipe file and continue",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "-q",
        "--query",
        help="Target concept for SigLIP relevance scoring (auto-inferred from manifest.jsonl if omitted)",
        type=str,
        default=None,
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        help="Directory to save eval_manifest.jsonl, eval_summary.json, and report.html (default: input_dir)",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "-e",
        "--export",
        dest="export_dir",
        help="Export curated subsets into <export>/keep, /review, /reject (or flat with --flat-export)",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--export-mode",
        choices=("copy", "hardlink", "symlink"),
        default="copy",
        help="How to place exported files (default: copy)",
    )
    parser.add_argument(
        "--flat-export",
        action="store_true",
        help="Export only 'keep' images directly into --export without subfolders",
    )
    parser.add_argument(
        "--no-semantic",
        action="store_true",
        help="Fast CPU-only mode: skip SigLIP semantic scoring (keeps technical checks + pHash dedupe)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=f"HuggingFace SigLIP/CLIP model ID (default: {DEFAULT_MODEL_ID})",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Compute device for semantic model (default: auto)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for GPU/CPU embedding inference (default: 16)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="CPU threads for Stage 1 technical checks (default: 8)",
    )
    parser.add_argument(
        "--min-dim",
        type=int,
        default=256,
        help="Minimum width/height in pixels before flagging low_resolution (default: 256)",
    )
    parser.add_argument(
        "--max-aspect",
        type=float,
        default=3.0,
        help="Maximum aspect ratio before flagging odd_aspect_ratio (default: 3.0)",
    )
    parser.add_argument(
        "--min-sharpness",
        type=float,
        default=0.18,
        help="Minimum normalized sharpness score [0-1] (default: 0.18)",
    )
    parser.add_argument(
        "--dedupe-threshold",
        type=float,
        default=0.92,
        help="Cosine similarity threshold for near-duplicate clustering (default: 0.92)",
    )
    parser.add_argument(
        "--phash-threshold",
        type=int,
        default=6,
        help="Max 64-bit dHash Hamming distance for near-duplicates (default: 6)",
    )
    parser.add_argument(
        "--min-relevance",
        type=float,
        default=0.35,
        help="Minimum SigLIP query relevance score [0-1] (default: 0.35)",
    )
    parser.add_argument(
        "--max-junk-prob",
        type=float,
        default=0.62,
        help="Reject if text/watermark/cartoon/collage probability exceeds this (default: 0.62)",
    )
    parser.add_argument(
        "--min-quality-keep",
        type=float,
        default=55.0,
        help="Minimum composite quality score [0-100] for 'keep' (default: 55.0)",
    )
    parser.add_argument(
        "--min-quality-review",
        type=float,
        default=38.0,
        help="Minimum composite quality score [0-100] for 'review' (below is 'reject'; default: 38.0)",
    )
    parser.add_argument(
        "--max-keep",
        type=int,
        default=None,
        help="Optional diversity-balanced cap on kept images (Lightly/SemDeDup style)",
    )
    parser.add_argument(
        "--reject-grayscale",
        action="store_true",
        help="Flag grayscale images for review/rejection",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Skip generating interactive report.html",
    )
    parser.add_argument(
        "--report-max-images",
        type=int,
        default=500,
        help="Max image thumbnails embedded in report.html (default: 500)",
    )
    parser.add_argument(
        "--observer-dir",
        type=Path,
        default=DEFAULT_OBSERVER_DIR,
        help=f"Directory storing continuous-learning observer.db (default: {DEFAULT_OBSERVER_DIR})",
    )
    parser.add_argument(
        "--observer-weight",
        type=float,
        default=0.40,
        help="Weight [0-0.85] of learned observer score when a model is promoted (default: 0.40)",
    )
    parser.add_argument(
        "--no-observer",
        action="store_true",
        help="Disable recording to and scoring with the Quality Observer",
    )
    parser.add_argument(
        "--no-text-watermark",
        action="store_true",
        help="Disable OpenCV text-overlay / corner-watermark detector",
    )
    parser.add_argument(
        "--max-watermark-score",
        type=float,
        default=0.55,
        help="Flag text_overlay when OpenCV watermark/text score exceeds this [0-1] (default: 0.55)",
    )
    parser.add_argument(
        "--check-objects",
        action="store_true",
        help="Run YOLO-World open-vocabulary object presence & bounding-box size check",
    )
    parser.add_argument(
        "--yolo-model",
        type=str,
        default="yolov8s-worldv2.pt",
        help="Ultralytics YOLO-World weights for --check-objects (default: yolov8s-worldv2.pt)",
    )
    parser.add_argument(
        "--object-classes",
        type=str,
        default="",
        help="Comma-separated YOLO-World class prompts (default: uses --query)",
    )
    parser.add_argument(
        "--object-conf",
        type=float,
        default=0.20,
        help="Minimum YOLO-World detection confidence (default: 0.20)",
    )
    parser.add_argument(
        "--min-box-area",
        type=float,
        default=0.03,
        help="Minimum target object bounding-box fraction of image area (default: 0.03)",
    )
    parser.add_argument(
        "--max-box-area",
        type=float,
        default=0.96,
        help="Maximum target object bounding-box fraction of image area (default: 0.96)",
    )
    parser.add_argument(
        "--no-safety-filter",
        action="store_true",
        help="Disable SigLIP zero-shot NSFW/violence safety filtering",
    )
    parser.add_argument(
        "--max-unsafe-prob",
        type=float,
        default=0.65,
        help="Reject image if SigLIP NSFW/violence probability exceeds this (default: 0.65)",
    )
    parser.add_argument(
        "--require-license",
        action="store_true",
        help="Reject images without an allowed Creative Commons / open license in manifest.jsonl",
    )
    parser.add_argument(
        "--allowed-licenses",
        type=str,
        default="",
        help="Comma-separated license allowlist (default: CC0, PDM, CC-BY, CC-BY-SA)",
    )
    parser.add_argument(
        "--blur-pii",
        action="store_true",
        help="Blur detected human faces in exported 'keep' images (raw originals stay untouched)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser


def _detect_explicit_cli_dests(parser: argparse.ArgumentParser, argv: Sequence[str]) -> set[str]:
    """Identify which argparse option dests were explicitly provided on the command line."""
    opt_to_dest: dict[str, str] = {}
    for action in parser._actions:
        for opt in action.option_strings:
            opt_to_dest[opt] = action.dest
    explicit: set[str] = set()
    for token in argv:
        if not token.startswith("-"):
            continue
        key = token.split("=", 1)[0]
        if key in opt_to_dest:
            explicit.add(opt_to_dest[key])
    return explicit


def parse_args(argv: Sequence[str] | None = None) -> EvalConfig:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    ns = parser.parse_args(raw_argv)
    explicit = _detect_explicit_cli_dests(parser, raw_argv)

    obj_classes = tuple(
        c.strip() for c in (ns.object_classes or "").split(",") if c.strip()
    )
    cfg = EvalConfig(
        input_dir=ns.input_dir,
        query=ns.query,
        output_dir=ns.output_dir,
        export_dir=ns.export_dir,
        export_mode=ns.export_mode,
        flat_export=ns.flat_export,
        workers=max(1, ns.workers),
        use_semantic=not ns.no_semantic,
        max_keep=ns.max_keep,
        min_quality_keep=ns.min_quality_keep,
        min_quality_review=ns.min_quality_review,
        report_max_images=max(1, ns.report_max_images),
        generate_report=not ns.no_report,
        use_observer=not ns.no_observer,
        observer_dir=ns.observer_dir,
        observer_weight=ns.observer_weight,
        verbose=ns.verbose,
        recipe_path=ns.recipe_path,
        dump_config_path=ns.dump_config_path,
        technical=TechnicalConfig(
            min_dimension=ns.min_dim,
            max_aspect_ratio=ns.max_aspect,
            min_sharpness=ns.min_sharpness,
            reject_grayscale=ns.reject_grayscale,
        ),
        semantic=SemanticConfig(
            model_id=ns.model,
            device=ns.device,
            batch_size=max(1, ns.batch_size),
            dedupe_threshold=ns.dedupe_threshold,
            phash_threshold=max(0, ns.phash_threshold),
            min_relevance=ns.min_relevance,
            max_junk_prob=ns.max_junk_prob,
        ),
        detectors=DetectorConfig(
            enable_text_watermark=not ns.no_text_watermark,
            max_text_watermark_score=ns.max_watermark_score,
            enable_object_check=ns.check_objects,
            yolo_model=ns.yolo_model,
            object_classes=obj_classes,
            object_conf=ns.object_conf,
            min_box_area=ns.min_box_area,
            max_box_area=ns.max_box_area,
        ),
        compliance=ComplianceConfig(
            enable_safety_filter=not ns.no_safety_filter,
            max_unsafe_prob=ns.max_unsafe_prob,
            require_allowed_license=ns.require_license,
            allowed_licenses=(
                tuple(x.strip() for x in ns.allowed_licenses.split(",") if x.strip())
                if ns.allowed_licenses
                else DEFAULT_ALLOWED_LICENSES
            ),
            blur_faces=ns.blur_pii,
        ),
    )

    if ns.recipe_path is not None:
        recipe = load_recipe_yaml(ns.recipe_path)
        apply_recipe_to_config(cfg, recipe, cli_overrides=explicit)

    if ns.dump_config_path is not None:
        dump_config_to_yaml(cfg, ns.dump_config_path)

    return cfg


def main(argv: Sequence[str] | None = None) -> int:
    config = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if config.verbose else logging.WARNING,
        format="%(levelname)s [%(name)s]: %(message)s",
        stream=sys.stderr,
    )

    try:
        _, summary = evaluate_dataset(config)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        return 130

    total = summary["total"]
    print(
        f"Evaluated {total} images | "
        f"keep={summary['keep']} | review={summary['review']} | reject={summary['reject']} | "
        f"dup_clusters={summary['duplicate_clusters']} ({summary['near_duplicates']} dupes) | "
        f"avg_quality={summary['avg_quality_score']:.1f}/100"
    )
    if summary.get("issue_counts"):
        top_issues = ", ".join(
            f"{k}={v}" for k, v in list(summary["issue_counts"].items())[:6]
        )
        print(f"Top issues: {top_issues}")
    if summary.get("observer_model_version", 0) > 0:
        print(f"Observer active model: v{summary['observer_model_version']} (run #{summary.get('observer_run_id')})")
    tel = summary.get("telemetry") or {}
    if tel:
        vram_str = f" | peak_vram={tel['peak_vram_mb']:.0f}MB" if tel.get("peak_vram_mb") else ""
        cost_str = f" | {tel['sec_per_clean_img']:.2f}s/clean_img" if tel.get("sec_per_clean_img") is not None else ""
        skip_str = f" | early_exit={tel['early_exit_skipped']}" if tel.get("early_exit_skipped") else ""
        print(
            f"Efficiency: eval={tel.get('total_eval_s', 0):.2f}s "
            f"(tech={tel.get('stage1_tech_s', 0):.2f}s, gpu={tel.get('stage2_semantic_s', 0):.2f}s, "
            f"faiss={tel.get('stage3_dedupe_s', 0):.2f}s)"
            f"{vram_str}{skip_str}{cost_str}"
        )
    for alert in summary.get("drift_alerts") or []:
        print(f"[DRIFT {alert['severity'].upper()}] {alert['message']}", file=sys.stderr)
    out_dir = Path(summary["output_dir"])
    print(f"Manifest: {out_dir / 'eval_manifest.jsonl'}")
    if report_path := summary.get("report_path"):
        print(f"Interactive report: {report_path}")
    if export_dir := summary.get("export_dir"):
        print(f"Exported dataset: {export_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
