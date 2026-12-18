"""Tests for upgraded statistical/embedding/concept drift, YAML recipes, detectors, and 2D map."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import evaluate
from curator.detectors import DetectorConfig, detect_text_watermark
from curator.observer import QualityObserver
from curator.recipes import dump_config_to_yaml, load_recipe_yaml
from curator.report import generate_html_report
from curator.semantic import project_embeddings_2d


def _rec(idx: int, *, query: str, q_score: float, rel: float, keep: bool = True) -> dict:
    return {
        "filename": f"{query}_{idx:03d}.jpg",
        "path": f"/tmp/{query}_{idx:03d}.jpg",
        "valid": True,
        "query": query,
        "source": "bing",
        "url": f"https://img.example/{idx}.jpg",
        "dhash": f"{idx:016x}",
        "file_bytes": 80_000,
        "resolution_score": 0.9,
        "aspect_ratio_score": 0.85,
        "sharpness_score": 0.8,
        "exposure_score": 0.85,
        "information_score": 0.85,
        "technical_score": 0.85,
        "relevance_score": rel,
        "aesthetic_score": 0.8,
        "junk_score": 0.1,
        "knn_similarity": 0.78,
        "uniqueness_score": 0.45,
        "quality_score": q_score,
        "rule_decision": "keep" if keep else "reject",
        "decision": "keep" if keep else "reject",
        "reasons": [] if keep else ["off_topic"],
    }


def test_multilayer_drift_query_scoped_ks_psi_centroid_and_concept(tmp_path: Path):
    obs = QualityObserver(tmp_path / "obs_drift")
    rng = np.random.default_rng(7)

    # Record 2 healthy baseline runs for "auto rickshaw" clustered around unit axis 0.
    for run_num in range(2):
        recs = [
            _rec(run_num * 15 + i, query="auto rickshaw", q_score=84.0 + (i % 5), rel=0.86)
            for i in range(15)
        ]
        embs = np.zeros((15, 32), dtype=np.float32)
        embs[:, 0] = 1.0
        embs += 0.05 * rng.standard_normal((15, 32)).astype(np.float32)
        embs /= np.linalg.norm(embs, axis=1, keepdims=True)
        obs.record_run(
            recs,
            {
                "input_dir": str(tmp_path),
                "query": "auto rickshaw",
                "semantic_model": "siglip",
                "total": 15,
                "keep": 14,
                "review": 1,
                "reject": 0,
                "near_duplicates": 0,
                "avg_quality_score": 86.0,
            },
            embeddings=embs,
            valid_indices=list(range(15)),
        )

    # Inject concept drift in human labels: earlier 14 labels agree with model (0% override),
    # latest 8 labels strongly disagree (100% override).
    early_labels = {f"auto rickshaw_{i:03d}.jpg": 1 for i in range(14)}
    obs.ingest_feedback_map(early_labels, label_source="report_ui")
    # Update timestamps slightly later for recent overrides
    recent_labels = {f"auto rickshaw_{15 + i:03d}.jpg": 0 for i in range(8)}
    obs.ingest_feedback_map(recent_labels, label_source="report_ui")

    # Now record a 3rd run for "auto rickshaw" with:
    # - shifted quality & relevance distribution (PSI + KS)
    # - orthogonal SigLIP embedding centroid (axis 5 instead of axis 0 -> centroid shift!)
    cur_recs = [
        _rec(100 + i, query="auto rickshaw", q_score=38.0 + (i % 6), rel=0.30, keep=False)
        for i in range(15)
    ]
    cur_embs = np.zeros((15, 32), dtype=np.float32)
    cur_embs[:, 5] = 1.0
    cur_embs += 0.05 * rng.standard_normal((15, 32)).astype(np.float32)
    cur_embs /= np.linalg.norm(cur_embs, axis=1, keepdims=True)

    _, alerts = obs.record_run(
        cur_recs,
        {
            "input_dir": str(tmp_path),
            "query": "auto rickshaw",
            "semantic_model": "siglip",
            "total": 15,
            "keep": 2,
            "review": 0,
            "reject": 13,
            "near_duplicates": 0,
            "avg_quality_score": 40.5,
        },
        embeddings=cur_embs,
        valid_indices=list(range(15)),
    )
    metrics = {a.metric for a in alerts}
    assert "quality_distribution_shift" in metrics
    assert "relevance_distribution_shift" in metrics
    assert "embedding_centroid_shift" in metrics
    assert "concept_drift_override" in metrics
    assert any("query 'auto rickshaw'" in a.message for a in alerts)


def test_yaml_recipes_loading_cli_precedence_and_dump(tmp_path: Path):
    cls_yaml = PROJECT_DIR / "configs" / "classification.yaml"
    det_yaml = PROJECT_DIR / "configs" / "object_detection.yaml"
    gen_yaml = PROJECT_DIR / "configs" / "general.yaml"
    assert cls_yaml.exists() and det_yaml.exists() and gen_yaml.exists()

    # Load classification.yaml, but override --min-dim explicitly on CLI.
    cfg = evaluate.parse_args(
        [str(tmp_path), "--config", str(cls_yaml), "--min-dim", "400"]
    )
    assert cfg.technical.min_dimension == 400  # CLI override wins
    assert cfg.technical.reject_grayscale is True  # Came from YAML
    assert cfg.semantic.dedupe_threshold == 0.90  # Came from YAML
    assert cfg.min_quality_keep == 60.0

    # Load object_detection.yaml -> enables YOLO-World check!
    cfg_v = evaluate.parse_args([str(tmp_path), "--config", str(det_yaml)])
    assert cfg_v.detectors.enable_object_check is True
    assert cfg_v.detectors.yolo_model == "yolov8s-worldv2.pt"

    # Dump round-trip
    dumped = tmp_path / "custom_recipe.yaml"
    dump_config_to_yaml(cfg_v, dumped)
    loaded = load_recipe_yaml(dumped)
    assert loaded["detectors"]["enable_object_check"] is True
    assert loaded["min_quality_keep"] == 58.0


def test_opencv_text_watermark_detector(tmp_path: Path):
    # Clean smooth natural gradient photo (no crisp text bands)
    clean_path = tmp_path / "clean.jpg"
    x = np.linspace(40, 210, 400, dtype=np.uint8)
    y = np.linspace(30, 190, 300, dtype=np.uint8)
    xv, yv = np.meshgrid(x, y)
    clean_arr = np.stack([xv, yv, ((xv.astype(int) + yv.astype(int)) // 2).astype(np.uint8)], axis=-1)
    Image.fromarray(clean_arr).save(clean_path, quality=92)

    # Synthetic heavy text/watermark overlay banner image
    banner_path = tmp_path / "banner.jpg"
    img = Image.new("RGB", (512, 512), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    # Draw crisp high-contrast simulated text strokes across top, middle, and bottom strips
    for row_y in range(18, 490, 32):
        for col_x in range(20, 480, 9):
            draw.rectangle([col_x, row_y, col_x + 3, row_y + 14], fill=(15, 15, 15))
    img.save(banner_path, quality=92)

    cfg = DetectorConfig(enable_text_watermark=True, max_text_watermark_score=0.50)
    m_clean = detect_text_watermark(clean_path, cfg)
    m_banner = detect_text_watermark(banner_path, cfg)

    assert m_clean.watermark_text_score < 0.25
    assert "text_overlay" not in m_clean.issues
    assert m_banner.watermark_text_score >= 0.50
    assert "text_overlay" in m_banner.issues


def test_2d_embedding_projection_and_report_map_and_bboxes(tmp_path: Path):
    rng = np.random.default_rng(5)
    embs = rng.standard_normal((12, 32)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    coords = project_embeddings_2d(embs)
    assert len(coords) == 12
    assert all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in coords)

    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (300, 300), (60, 130, 200)).save(img_path)

    rec = {
        **_rec(1, query="auto rickshaw", q_score=88.0, rel=0.91),
        "path": str(img_path),
        "filename": "sample.jpg",
        "width": 300,
        "height": 300,
        "format": "JPEG",
        "embed_x": coords[0][0],
        "embed_y": coords[0][1],
        "watermark_text_score": 0.08,
        "object_detected": True,
        "object_max_conf": 0.87,
        "object_max_area_ratio": 0.42,
        "object_boxes": [[0.15, 0.20, 0.80, 0.85, 0.87]],
    }
    report_path = tmp_path / "report.html"
    generate_html_report(
        [rec],
        {
            "input_dir": str(tmp_path),
            "query": "auto rickshaw",
            "semantic_model": "siglip",
            "total": 1,
            "keep": 1,
            "review": 0,
            "reject": 0,
            "duplicate_clusters": 0,
            "near_duplicates": 0,
            "avg_quality_score": 88.0,
        },
        report_path,
    )
    html_text = report_path.read_text(encoding="utf-8")
    assert "2D Embedding Map" in html_text
    assert "renderEmbeddingMap" in html_text
    assert "bbox-rect" in html_text
    assert "0.87" in html_text
