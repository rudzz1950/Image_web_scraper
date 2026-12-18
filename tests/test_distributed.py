"""Tests for the RabbitMQ + Redis distributed worker layer (topology, DLQ, caching, 4-worker flow)."""

from __future__ import annotations

import hashlib
import json
import sys
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from distributed.broker import InMemoryBroker, NonRetryableError
from distributed.config import DistributedConfig, Queues, RoutingKeys
from distributed.dlq import build_parser as build_dlq_parser
from distributed.dlq import run_dlq_command
from distributed.state import InMemoryStateStore
from distributed.submit import submit_job, wait_for_job
from distributed.workers import (
    FinalizeWorker,
    GPUWorker,
    ScrapeWorker,
    TechnicalWorker,
    _make_dead_letter_handler,
)


def _make_photo(path: Path, seed: int, *, solid: bool = False) -> str:
    if solid:
        img = Image.new("RGB", (360, 360), (8, 8, 8))
    else:
        rng = np.random.default_rng(seed)
        arr = rng.integers(30, 220, size=(360, 360, 3), dtype=np.uint8)
        img = Image.fromarray(arr)
        draw = ImageDraw.Draw(img)
        for _ in range(10):
            x0, y0 = int(rng.integers(0, 180)), int(rng.integers(0, 180))
            x1, y1 = int(rng.integers(180, 355)), int(rng.integers(180, 355))
            col = tuple(int(c) for c in rng.integers(0, 255, size=3))
            draw.rectangle([x0, y0, x1, y1], outline=col, width=4)
    img.save(path, format="JPEG", quality=92)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_broker_retries_and_routes_to_dlq():
    broker = InMemoryBroker()
    attempts = {"n": 0}
    stop = threading.Event()

    def failing_handler(payload: dict) -> None:
        del payload
        attempts["n"] += 1
        raise RuntimeError("simulated transient failure")

    broker.publish(RoutingKeys.TECHNICAL, {"job_id": "j1", "filename": "bad.jpg"})
    t = threading.Thread(
        target=broker.consume,
        args=(Queues.TECHNICAL, failing_handler),
        kwargs={"max_retries": 2, "stop_event": stop},
        daemon=True,
    )
    t.start()
    # Wait until DLQ receives the message (1 initial + 2 retries = 3 total attempts)
    deadline = threading.Event()
    for _ in range(40):
        if broker.dlq_messages:
            break
        deadline.wait(0.05)
    stop.set()
    t.join(timeout=2.0)

    assert attempts["n"] == 3
    assert broker.retry_dispatches == 2  # Non-blocking TTL delay queue used for both retries
    assert broker.nack_count == 1
    assert len(broker.dlq_messages) == 1
    assert broker.dlq_messages[0]["last_error"] == "simulated transient failure"


def test_poison_pill_nacks_immediately_and_dlq_replay_and_inflight_cleanup(capsys):
    broker = InMemoryBroker()
    state = InMemoryStateStore()
    state.create_job("job_poison", {"job_id": "job_poison", "status": "running"})
    state.add_inflight("job_poison", 1)

    stop = threading.Event()
    calls = {"n": 0}

    def handler(payload: dict) -> None:
        calls["n"] += 1
        if payload.get("bad_schema"):
            raise NonRetryableError("missing required field")

    # 1. Malformed raw JSON bytes -> must NOT crash consumer, 0 retries, immediate NACK -> DLQ
    broker.publish_raw(RoutingKeys.TECHNICAL, b"{not valid json!!!")
    # 2. Valid JSON with NonRetryableError -> 0 retries, immediate NACK -> DLQ + inflight decremented!
    broker.publish(RoutingKeys.TECHNICAL, {"job_id": "job_poison", "filename": "x.jpg", "bad_schema": True})

    t = threading.Thread(
        target=broker.consume,
        args=(Queues.TECHNICAL, handler),
        kwargs={
            "max_retries": 3,
            "on_dead_letter": _make_dead_letter_handler(broker, state),
            "stop_event": stop,
        },
        daemon=True,
    )
    t.start()
    waiter = threading.Event()
    for _ in range(40):
        if len(broker.dlq_messages) >= 2:
            break
        waiter.wait(0.05)
    stop.set()
    t.join(timeout=2.0)

    # Zero retries wasted on either poison pill!
    assert broker.retry_dispatches == 0
    assert broker.nack_count == 2
    assert calls["n"] == 1  # Malformed JSON never even invoked handler
    # on_dead_letter cleanly decremented inflight so job_poison never hangs!
    assert state.get_inflight("job_poison") == 0
    assert state.get_stats("job_poison").get("dlq_dropped") == 1

    # Verify DLQ CLI list (peeks without deleting), replay (skips raw unparseable bytes, replays valid dict), purge
    dlq_parser = build_dlq_parser()
    assert run_dlq_command(broker, dlq_parser.parse_args(["list"])) == 0
    out_list = capsys.readouterr().out
    assert "Found 2 dead-lettered" in out_list
    assert len(broker.dlq_messages) == 2  # Still in DLQ after peek!

    assert run_dlq_command(broker, dlq_parser.parse_args(["replay", "--routing-key", "eval.technical"])) == 0
    assert "Replayed 1 message(s)" in capsys.readouterr().out
    assert len(broker.dlq_messages) == 1  # Only the unparseable raw JSON remains in DLQ

    assert run_dlq_command(broker, dlq_parser.parse_args(["purge", "--yes"])) == 0
    assert "Purged 1 message(s)" in capsys.readouterr().out
    assert len(broker.dlq_messages) == 0


def test_state_store_dedupe_rate_limit_policy_and_embedding_cache(tmp_path: Path):
    state = InMemoryStateStore()
    assert state.mark_url_seen("j1", "https://a.example/1.jpg") is True
    assert state.mark_url_seen("j1", "https://a.example/1.jpg") is False
    assert state.mark_sha256_seen("j1", "abc123") is True
    assert state.mark_sha256_seen("j1", "abc123") is False

    # Sliding-window rate limiter enforces max_per_sec
    assert state.acquire_rate_slot("provider:bing", max_per_sec=2) is True
    assert state.acquire_rate_slot("provider:bing", max_per_sec=2) is True
    assert state.acquire_rate_slot("provider:bing", max_per_sec=2) is False

    # Policy sync
    pol = tmp_path / "learned_policy.json"
    pol.write_text(
        json.dumps({"blocked_domains": ["www.Spam.biz"], "preferred_providers": ["openverse", "bing"]}),
        encoding="utf-8",
    )
    state.sync_policy_from_file(pol)
    assert "spam.biz" in state.get_blocked_domains()
    assert state.get_preferred_providers() == ["openverse", "bing"]

    # Embedding cache round-trip
    vec = np.linspace(0.0, 1.0, 16, dtype=np.float32)
    state.set_cached_embedding("deadbeef", vec)
    loaded = state.get_cached_embedding("deadbeef")
    assert loaded is not None
    assert np.allclose(loaded, vec, atol=1e-4)


def test_full_4_worker_distributed_pipeline_with_refill_and_cache(tmp_path: Path):
    """Run Scrape -> Technical (early-exit) -> Warm GPU (cache) -> Finalize (refill + export)."""
    broker = InMemoryBroker()
    state = InMemoryStateStore()
    cfg = DistributedConfig()
    stop = threading.Event()

    # Fake deterministic warm GPU scorer (avoids loading 800MB weights in unit tests)
    class FakeWarmScorer:
        def __init__(self) -> None:
            self.encode_calls = 0

        def encode_images(self, image_paths, *, batch_size=1, show_progress=False):
            del batch_size, show_progress
            out = []
            for p in image_paths:
                self.encode_calls += 1
                seed = abs(hash(p.name)) % 10000
                rng = np.random.default_rng(seed)
                v = rng.standard_normal(16).astype(np.float32)
                v /= np.linalg.norm(v)
                out.append(v)
            return np.vstack(out)

        def score_embeddings(self, embeddings, query=None):
            del query
            n = len(embeddings)
            return {
                "relevance_score": np.full(n, 0.88, dtype=np.float32),
                "raw_query_cosine": np.full(n, 0.14, dtype=np.float32),
                "aesthetic_score": np.full(n, 0.85, dtype=np.float32),
                "junk_score": np.full(n, 0.08, dtype=np.float32),
                "junk_label": ["watermark"] * n,
            }

    # Subclass ScrapeWorker to emit synthetic local files (1 solid blank -> early-exit + 1 good per query)
    counter = {"i": 0}

    class LocalFakeScrapeWorker(ScrapeWorker):
        async def _scrape_query_async(self, payload: dict) -> list[dict]:
            raw_dir = Path(payload["raw_dir"])
            raw_dir.mkdir(parents=True, exist_ok=True)
            msgs = []
            # Emit 1 blank image (triggers CPU early-exit!) + 2 distinct crisp photos per query
            for is_blank in (True, False, False):
                idx = counter["i"]
                counter["i"] += 1
                fname = f"item_{idx:03d}.jpg"
                fpath = raw_dir / fname
                digest = _make_photo(fpath, seed=700 + idx, solid=is_blank)
                msgs.append(
                    {
                        "job_id": payload["job_id"],
                        "round_idx": payload["round_idx"],
                        "topic": payload["topic"],
                        "path": str(fpath),
                        "filename": fname,
                        "sha256": digest,
                        "meta": {"query": payload["query"], "source": "openverse", "url": f"https://img.org/{fname}"},
                    }
                )
            return msgs

    fake_scorer = FakeWarmScorer()
    workers = [
        threading.Thread(target=LocalFakeScrapeWorker(broker, state, cfg).run, args=(stop,), daemon=True),
        threading.Thread(target=TechnicalWorker(broker, state, cfg).run, args=(stop,), daemon=True),
        threading.Thread(target=GPUWorker(broker, state, cfg, scorer=fake_scorer).run, args=(stop,), daemon=True),
        threading.Thread(target=FinalizeWorker(broker, state, cfg).run, args=(stop,), daemon=True),
    ]
    for t in workers:
        t.start()

    try:
        # Target = 8 clean images: Round 1 has 3 queries x 2 good = 6 clean (< 8),
        # so FinalizeWorker MUST autonomously trigger Round 2 refill to reach 8/8!
        job_id = submit_job(
            broker,
            state,
            topic="ceramic cup",
            target=8,
            task="classification",
            output_dir=tmp_path / "dist_out",
            max_rounds=3,
            use_semantic=True,
            observer_dir=tmp_path / "obs_state",
        )
        result = wait_for_job(state, job_id, poll_interval_s=0.05, timeout_s=30.0, quiet=True)
    finally:
        stop.set()
        for t in workers:
            t.join(timeout=2.0)

    stats = state.get_stats(job_id)
    assert result["kept"] == 8
    assert result["rounds_used"] >= 2  # Autonomous distributed refill fired!
    assert stats.get("early_exit", 0) >= 3  # Blank images bypassed GPU!
    assert fake_scorer.encode_calls == stats.get("gpu_scored", 0)  # GPU only touched non-blank images
    assert Path(result["dataset_card"]).exists()
    assert Path(result["report_html"]).exists()
    assert Path(result["efficiency_dashboard"]).exists()
    assert sum(result["split_counts"].values()) == 8
