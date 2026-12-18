"""Tests for synthetic data generation, 4-pillar real-vs-synthetic auditing, and per-query adapters."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import synthetic as synthetic_cli
from curator.observer import QualityObserver
from curator.synthetic import (
    SyntheticAuditConfig,
    SyntheticGenConfig,
    audit_synthetic_dataset,
    generate_synthetic_dataset,
)


def _make_scene(path: Path, seed: int, *, base_rgb: tuple[int, int, int] = (90, 140, 100)) -> None:
    rng = np.random.default_rng(seed)
    arr = np.zeros((320, 320, 3), dtype=np.uint8)
    for c in range(3):
        arr[:, :, c] = np.clip(
            base_rgb[c] + rng.integers(-45, 45, size=(320, 320)), 0, 255
        ).astype(np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    for _ in range(8):
        x0, y0 = int(rng.integers(20, 160)), int(rng.integers(20, 160))
        x1, y1 = int(rng.integers(165, 300)), int(rng.integers(165, 300))
        col = tuple(int(v) for v in rng.integers(30, 240, size=3))
        draw.rectangle([x0, y0, x1, y1], outline=col, width=4)
    img.save(path, format="JPEG", quality=92)


def test_synthetic_augment_and_copypaste_with_yolo_labels(tmp_path: Path):
    src_dir = tmp_path / "real"
    lbl_dir = tmp_path / "labels"
    src_dir.mkdir()
    lbl_dir.mkdir()

    for i in range(4):
        p = src_dir / f"real_{i:02d}.jpg"
        _make_scene(p, seed=10 + i)
        (lbl_dir / f"real_{i:02d}.txt").write_text("0 0.300000 0.500000 0.400000 0.400000\n", encoding="utf-8")

    # 1. Physics domain randomization mode
    aug_dir = tmp_path / "synth_aug"
    res_aug = generate_synthetic_dataset(
        SyntheticGenConfig(
            source_dir=src_dir,
            output_dir=aug_dir,
            count=8,
            mode="augment",
            labels_dir=lbl_dir,
            seed=7,
        )
    )
    assert res_aug["generated"] == 8
    assert len(list(aug_dir.glob("*.jpg"))) == 8
    assert len(list((aug_dir / "labels").glob("*.txt"))) == 8
    assert (aug_dir / "synthetic_manifest.jsonl").exists()

    # 2. Copy-paste compositor mode (procedural backgrounds + regenerated boxes)
    cp_dir = tmp_path / "synth_cp"
    res_cp = generate_synthetic_dataset(
        SyntheticGenConfig(
            source_dir=src_dir,
            output_dir=cp_dir,
            count=6,
            mode="copypaste",
            labels_dir=lbl_dir,
            seed=9,
        )
    )
    assert res_cp["generated"] == 6
    assert len(list((cp_dir / "labels").glob("*.txt"))) == 6


def test_synthetic_4_pillar_audit_leakage_and_domain_gap(tmp_path: Path):
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    for i in range(10):
        _make_scene(real_dir / f"r_{i:02d}.jpg", seed=100 + i, base_rgb=(70, 160, 80))

    # Case A: Verbatim copies -> must trigger Val-Leakage alerts!
    leak_dir = tmp_path / "synth_leak"
    leak_dir.mkdir()
    for i in range(10):
        (leak_dir / f"s_{i:02d}.jpg").write_bytes((real_dir / f"r_{i:02d}.jpg").read_bytes())

    res_leak = audit_synthetic_dataset(
        SyntheticAuditConfig(
            real_dir=real_dir,
            synthetic_dir=leak_dir,
            output_dir=tmp_path / "audit_leak",
            use_semantic=False,
            leakage_threshold=0.98,
        )
    )
    assert res_leak.leakage_count == 10
    assert res_leak.leakage_rate == 1.0
    assert Path(res_leak.report_path).exists()
    html_text = Path(res_leak.report_path).read_text(encoding="utf-8")
    assert "Joint Real vs. Synthetic 2D Embedding Map" in html_text

    # Case B: Radically different color/domain distribution -> high C2ST AUC & low Realism Precision!
    bad_dir = tmp_path / "synth_bad"
    bad_dir.mkdir()
    for i in range(10):
        _make_scene(bad_dir / f"b_{i:02d}.jpg", seed=500 + i, base_rgb=(230, 40, 220))

    res_bad = audit_synthetic_dataset(
        SyntheticAuditConfig(
            real_dir=real_dir,
            synthetic_dir=bad_dir,
            output_dir=tmp_path / "audit_bad",
            use_semantic=False,
        )
    )
    assert res_bad.c2st_auc >= 0.90
    assert res_bad.verdict in ("WARN", "FAIL")
    assert (tmp_path / "audit_bad" / "synthetic_audit.json").exists()

    # Verify CLI audit JSON mode works end-to-end
    rc = synthetic_cli.main(
        ["audit", str(real_dir), str(bad_dir), "-o", str(tmp_path / "cli_aud"), "--no-semantic", "--json"]
    )
    assert rc == 0


def test_per_query_observer_adapters_and_global_fallback(tmp_path: Path):
    obs = QualityObserver(tmp_path / "obs_multi")

    def _rec(i: int, query: str, good: bool) -> dict:
        return {
            "filename": f"{query.replace(' ', '_')}_{i:03d}.jpg",
            "path": f"/tmp/{i}.jpg",
            "valid": True,
            "query": query,
            "source": "openverse",
            "url": f"https://img.org/{i}.jpg",
            "dhash": f"{i:016x}",
            "file_bytes": 90_000,
            "resolution_score": 0.95 if good else 0.35,
            "aspect_ratio_score": 0.90 if good else 0.30,
            "sharpness_score": 0.88 if good else 0.12,
            "exposure_score": 0.85 if good else 0.40,
            "information_score": 0.88 if good else 0.35,
            "technical_score": 0.90 if good else 0.30,
            "relevance_score": 0.88 if good else 0.20,
            "aesthetic_score": 0.84 if good else 0.25,
            "junk_score": 0.08 if good else 0.80,
            "knn_similarity": 0.78 if good else 0.35,
            "uniqueness_score": 0.50,
            "quality_score": 86.0 if good else 28.0,
            "rule_decision": "keep" if good else "reject",
            "decision": "keep" if good else "reject",
            "reasons": [] if good else ["blurry"],
        }

    # Record 16 samples for "solar panel" and 16 samples for "plant leaf"
    solar_recs = [_rec(i, "solar panel", good=(i < 8)) for i in range(16)]
    leaf_recs = [_rec(100 + i, "plant leaf", good=(i < 8)) for i in range(16)]
    obs.record_run(
        solar_recs,
        {
            "input_dir": str(tmp_path),
            "query": "solar panel",
            "total": 16,
            "keep": 8,
            "review": 0,
            "reject": 8,
            "near_duplicates": 0,
            "avg_quality_score": 57.0,
        },
    )
    obs.record_run(
        leaf_recs,
        {
            "input_dir": str(tmp_path),
            "query": "plant leaf",
            "total": 16,
            "keep": 8,
            "review": 0,
            "reject": 8,
            "near_duplicates": 0,
            "avg_quality_score": 57.0,
        },
    )

    labels = {r["filename"]: (1 if r["decision"] == "keep" else 0) for r in solar_recs + leaf_recs}
    assert obs.ingest_feedback_map(labels) == 32

    all_res = obs.train_all_queries(min_labels=12)
    assert all_res["global"].promoted is True
    assert all_res["query:solar panel"].promoted is True
    assert all_res["query:plant leaf"].promoted is True

    # Reload from disk and verify routing: known queries hit their adapters; unseen hits global!
    obs2 = QualityObserver(tmp_path / "obs_multi")
    status = obs2.get_status()
    assert "solar panel" in status["query_adapters"]
    assert "plant leaf" in status["query_adapters"]

    probe_recs = [
        _rec(200, "solar panel", good=True),
        _rec(201, "plant leaf", good=False),
        _rec(202, "unseen rocket", good=True),
    ]
    preds = obs2.predict_batch(probe_recs)
    assert preds[0] is not None and preds[0].model_scope == "query:solar panel" and preds[0].learned_keep_prob > 0.7
    assert preds[1] is not None and preds[1].model_scope == "query:plant leaf" and preds[1].learned_keep_prob < 0.3
    assert preds[2] is not None and preds[2].model_scope == "global" and preds[2].learned_keep_prob > 0.7
