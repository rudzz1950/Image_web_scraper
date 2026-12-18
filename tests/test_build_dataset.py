"""Unit and mocked end-to-end tests for the autonomous build_dataset.py pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import build_dataset
import scraper


def _make_distinct_photo(path: Path, seed: int) -> None:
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


def test_expand_topic_queries_and_split_parser():
    r0 = build_dataset.expand_topic_queries("solar panel", 0, extra_queries=["photovoltaic array"])
    r1 = build_dataset.expand_topic_queries("solar panel", 1)
    assert "photovoltaic array" in r0
    assert "solar panel" in r0
    assert "solar panel outdoor" in r1
    assert set(r0).isdisjoint(set(r1))

    s = build_dataset.parse_split_spec("70/20/10")
    assert abs(s[0] - 0.7) < 1e-6 and abs(s[1] - 0.2) < 1e-6 and abs(s[2] - 0.1) < 1e-6


def test_export_classification_and_object_detection_layouts(tmp_path: Path):
    src_dir = tmp_path / "raw"
    src_dir.mkdir()
    records = []
    for i in range(10):
        p = src_dir / f"sample_{i:02d}.jpg"
        _make_distinct_photo(p, seed=100 + i)
        records.append(
            {
                "filename": p.name,
                "path": str(p),
                "quality_score": 80.0 + i,
                "source": "openverse",
                "license": "by",
                "object_boxes": [[0.10, 0.20, 0.70, 0.80, 0.91]],
            }
        )

    # 1. Classification ImageFolder layout: train/val/test/<class_slug>/...
    cls_dir = tmp_path / "cls_dataset"
    cls_info = build_dataset.export_training_dataset(
        records,
        dataset_dir=cls_dir,
        topic="coffee bean",
        task="classification",
        split_ratios=(0.8, 0.1, 0.1),
    )
    assert cls_info["split_counts"] == {"train": 8, "val": 1, "test": 1}
    assert len(list((cls_dir / "train" / "coffee_bean").glob("*.jpg"))) == 8
    assert len(list((cls_dir / "val" / "coffee_bean").glob("*.jpg"))) == 1
    assert len(list((cls_dir / "test" / "coffee_bean").glob("*.jpg"))) == 1

    # 2. Object Detection YOLO layout: images/{train,val,test} + labels/{train,val,test} + data.yaml
    det_dir = tmp_path / "det_dataset"
    det_info = build_dataset.export_training_dataset(
        records,
        dataset_dir=det_dir,
        topic="coffee mug",
        task="object_detection",
        split_ratios=(0.8, 0.1, 0.1),
    )
    assert det_info["pseudo_labeled_images"] == 10
    data_yaml = Path(det_info["data_yaml"])
    assert data_yaml.exists()
    parsed_yaml = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert parsed_yaml["names"] == {0: "coffee mug"}
    assert parsed_yaml["train"] == "images/train"
    lbl_files = list((det_dir / "labels" / "train").glob("*.txt"))
    assert len(lbl_files) == 8
    first_lbl = lbl_files[0].read_text(encoding="utf-8").strip()
    assert first_lbl.startswith("0 0.400000 0.500000 0.600000 0.600000")


def test_build_dataset_adaptive_refill_end_to_end(tmp_path: Path, monkeypatch):
    """Verify multi-round refill hits exact target, splits train/val/test, and writes all artifacts."""
    counter = {"n": 0}

    async def fake_scrape(cfg: scraper.ScrapeConfig) -> scraper.ScrapeStats:
        cfg.directory.mkdir(parents=True, exist_ok=True)
        # Produce only 2 valid distinct images per query call to force multi-round refill!
        saved = 0
        for _ in range(min(2, cfg.count)):
            idx = counter["n"]
            counter["n"] += 1
            p = cfg.directory / f"img_{idx:03d}.jpg"
            _make_distinct_photo(p, seed=500 + idx)
            saved += 1
        return scraper.ScrapeStats(saved=saved, candidates_seen=saved + 1, wall_time_s=0.1)

    monkeypatch.setattr(scraper, "scrape_images_async", fake_scrape)

    out_dir = tmp_path / "built_topic"
    cfg = build_dataset.BuildConfig(
        topic="red apple",
        target=6,
        task="classification",
        output_dir=out_dir,
        max_rounds=3,
        use_semantic=False,  # fast CPU test
        observer_dir=tmp_path / "obs_state",
    )
    res = build_dataset.build_dataset(cfg)

    assert res["kept"] == 6
    assert sum(res["split_counts"].values()) == 6
    assert Path(res["dataset_card"]).exists()
    assert Path(res["report_html"]).exists()
    assert Path(res["efficiency_dashboard"]).exists()
    assert (out_dir / "dataset" / "dataset_manifest.jsonl").exists()
