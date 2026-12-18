"""Tests for production hardening: tiered TTL retries, GPU micro-batching, Redis lock, S3 & compliance."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import evaluate
from curator.compliance import ComplianceConfig, blur_faces_and_export, is_license_allowed
from distributed.broker import InMemoryBroker
from distributed.config import DistributedConfig, Queues, RoutingKeys
from distributed.state import InMemoryStateStore
from distributed.storage import S3Storage
from distributed.workers import GPUWorker


def _make_jpg(path: Path, seed: int) -> str:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 220, size=(320, 320, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 260, 260], outline=(200, 50, 50), width=5)
    img.save(path, format="JPEG", quality=92)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_tiered_retry_queues_avoid_hol_blocking_and_redis_lock():
    broker = InMemoryBroker()
    state = InMemoryStateStore()

    # Distributed lock semantics (SET NX EX)
    assert state.acquire_lock("finalize:job1:r0", ttl_s=60) is True
    assert state.acquire_lock("finalize:job1:r0", ttl_s=60) is False
    state.release_lock("finalize:job1:r0")
    assert state.acquire_lock("finalize:job1:r0", ttl_s=60) is True

    # Tiered retry queue escalation: attempt 0 -> q.retry.1s, attempt 1 -> q.retry.5s, attempt 2 -> q.retry.30s
    stop = threading.Event()
    broker.publish(RoutingKeys.TECHNICAL, {"job_id": "j_tier", "x": 1})

    def always_fail(payload: dict) -> None:
        del payload
        raise RuntimeError("transient outage")

    t = threading.Thread(
        target=broker.consume,
        args=(Queues.TECHNICAL, always_fail),
        kwargs={"max_retries": 3, "stop_event": stop},
        daemon=True,
    )
    t.start()
    waiter = threading.Event()
    for _ in range(60):
        if broker.dlq_messages:
            break
        waiter.wait(0.05)
    stop.set()
    t.join(timeout=2.0)

    assert broker.retry_tiers_used == [Queues.RETRY_1S, Queues.RETRY_5S, Queues.RETRY_30S]
    assert len(broker.dlq_messages) == 1


def test_gpu_worker_true_micro_batching_and_redis_cache_hits(tmp_path: Path):
    broker = InMemoryBroker()
    state = InMemoryStateStore()
    cfg = DistributedConfig(gpu_batch_size=8, gpu_batch_wait_ms=80)

    state.create_job(
        "job_batch",
        {
            "job_id": "job_batch",
            "topic": "coffee cup",
            "task": "general",
            "raw_dir": str(tmp_path),
            "eval_dir": str(tmp_path / "eval"),
            "use_semantic": True,
            "use_observer": False,
        },
    )

    encode_batch_sizes: list[int] = []

    class TrackingScorer:
        def encode_images(self, image_paths, *, batch_size=1, show_progress=False):
            del batch_size, show_progress
            encode_batch_sizes.append(len(image_paths))
            out = []
            for idx, _ in enumerate(image_paths):
                v = np.zeros(16, dtype=np.float32)
                v[idx % 16] = 1.0
                out.append(v)
            return np.vstack(out)

        def score_embeddings(self, embeddings, query=None):
            del query
            n = len(embeddings)
            return {
                "relevance_score": np.full(n, 0.85, dtype=np.float32),
                "raw_query_cosine": np.full(n, 0.14, dtype=np.float32),
                "aesthetic_score": np.full(n, 0.80, dtype=np.float32),
                "junk_score": np.full(n, 0.10, dtype=np.float32),
                "junk_label": ["watermark"] * n,
                "unsafe_score": np.full(n, 0.02, dtype=np.float32),
                "unsafe_label": ["nsfw_explicit"] * n,
            }

    # Publish 6 images BEFORE starting GPUWorker so consume_batch drains all 6 in ONE batch!
    published_payloads = []
    for i in range(6):
        p = tmp_path / f"img_{i}.jpg"
        digest = _make_jpg(p, seed=200 + i)
        msg = {
            "job_id": "job_batch",
            "round_idx": 0,
            "topic": "coffee cup",
            "path": str(p),
            "filename": p.name,
            "sha256": digest,
            "tech": {"valid": True, "technical_score": 0.9, "issues": []},
            "det": {"issues": []},
            "meta": {},
        }
        published_payloads.append(msg)
        broker.publish(RoutingKeys.GPU, msg)

    stop = threading.Event()
    worker = GPUWorker(broker, state, cfg, scorer=TrackingScorer())
    t = threading.Thread(target=worker.run, args=(stop,), daemon=True)
    t.start()

    waiter = threading.Event()
    for _ in range(50):
        if state.get_stats("job_batch").get("gpu_scored", 0) >= 6:
            break
        waiter.wait(0.05)

    # First pass must have batched all 6 images in a single GPU encode call!
    assert encode_batch_sizes == [6]
    assert state.get_stats("job_batch").get("gpu_cache_hits", 0) == 0

    # Re-publish 2 of the same SHA-256 images -> must hit Redis embedding cache (0 extra GPU encodes!)
    broker.publish(RoutingKeys.GPU, published_payloads[0])
    broker.publish(RoutingKeys.GPU, published_payloads[1])
    for _ in range(50):
        if state.get_stats("job_batch").get("gpu_scored", 0) >= 8:
            break
        waiter.wait(0.05)

    stop.set()
    t.join(timeout=2.0)

    assert encode_batch_sizes == [6]  # Zero additional GPU forward passes!
    assert state.get_stats("job_batch").get("gpu_cache_hits", 0) == 2


def test_s3_storage_round_trip(tmp_path: Path):
    objects: dict[tuple[str, str], bytes] = {}

    class FakeS3Client:
        def put_object(self, *, Bucket: str, Key: str, Body: bytes):
            objects[(Bucket, Key)] = Body

        def get_object(self, *, Bucket: str, Key: str):
            return {"Body": io.BytesIO(objects[(Bucket, Key)])}

    storage = S3Storage(
        bucket="ml-datasets",
        prefix="curator",
        cache_dir=tmp_path / "cache",
        s3_client=FakeS3Client(),
    )
    uri = storage.put_bytes("job1/raw/a.jpg", b"jpeg-bytes-123")
    assert uri == "s3://ml-datasets/curator/job1/raw/a.jpg"

    local_path = storage.ensure_local(uri)
    assert local_path.exists()
    assert local_path.read_bytes() == b"jpeg-bytes-123"


def test_compliance_license_allowlist_and_pii_blur_and_eval_enforcement(tmp_path: Path):
    # License allowlist matching
    assert is_license_allowed("cc0") is True
    assert is_license_allowed("CC-BY-4.0") is True
    assert is_license_allowed("by-sa") is True
    assert is_license_allowed("Public Domain") is True
    assert is_license_allowed("by-nc") is False
    assert is_license_allowed("by-nd") is False
    assert is_license_allowed("all rights reserved") is False
    assert is_license_allowed("") is False

    # PII blur helper copies cleanly without modifying original
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    img_ok = raw_dir / "licensed.jpg"
    img_no = raw_dir / "unlicensed.jpg"
    _make_jpg(img_ok, seed=11)
    _make_jpg(img_no, seed=22)

    blurred_dst = tmp_path / "blurred.jpg"
    blur_faces_and_export(img_ok, blurred_dst)
    assert blurred_dst.exists()

    # Manifest with one CC-BY image and one unlicensed image -> evaluate with require_allowed_license=True
    manifest = raw_dir / "manifest.jsonl"
    manifest.write_text(
        "\n".join(
            [
                json.dumps({"filename": "licensed.jpg", "license": "cc-by-4.0", "source": "openverse"}),
                json.dumps({"filename": "unlicensed.jpg", "license": "", "source": "bing"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cfg = evaluate.EvalConfig(
        input_dir=raw_dir,
        output_dir=tmp_path / "eval_out",
        export_dir=tmp_path / "exp_out",
        use_semantic=False,
        use_observer=False,
        compliance=ComplianceConfig(require_allowed_license=True, blur_faces=True),
    )
    records, summary = evaluate.evaluate_dataset(cfg)
    by_name = {r["filename"]: r for r in records}
    assert by_name["licensed.jpg"]["decision"] == "keep"
    assert by_name["unlicensed.jpg"]["decision"] == "reject"
    assert "license_unverified" in by_name["unlicensed.jpg"]["reasons"]
    assert summary["keep"] == 1 and summary["reject"] == 1
