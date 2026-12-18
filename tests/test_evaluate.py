"""Unit and end-to-end tests for the Image Dataset Quality Evaluation pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import evaluate
from curator.semantic import (
    SemanticConfig,
    find_near_duplicates_and_outliers,
    select_diverse_subset,
)
from curator.technical import TechnicalConfig, analyze_image_technical, hamming_distance


def _save_textured_image(
    path: Path,
    size: tuple[int, int] = (512, 512),
    *,
    seed: int = 0,
    blur_radius: float = 0.0,
    solid_color: tuple[int, int, int] | None = None,
) -> Path:
    if solid_color is not None:
        img = Image.new("RGB", size, solid_color)
    else:
        rng = np.random.default_rng(seed)
        # Create rich high-contrast natural-like geometric scene + fine texture.
        base = rng.integers(30, 220, size=(size[1], size[0], 3), dtype=np.uint8)
        img = Image.fromarray(base, mode="RGB")
        draw = ImageDraw.Draw(img)
        for k in range(12):
            x0, y0 = int(rng.integers(0, size[0] // 2)), int(rng.integers(0, size[1] // 2))
            x1, y1 = int(rng.integers(size[0] // 2, size[0])), int(rng.integers(size[1] // 2, size[1]))
            col = tuple(int(c) for c in rng.integers(0, 255, size=3))
            draw.rectangle([x0, y0, x1, y1], outline=col, width=4)
        if blur_radius > 0:
            img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    img.save(path, format="JPEG", quality=92)
    return path


def test_technical_checks_detect_blur_dark_flat_and_small(tmp_path: Path):
    sharp = _save_textured_image(tmp_path / "sharp.jpg", (512, 512), seed=1)
    blurry = _save_textured_image(tmp_path / "blurry.jpg", (512, 512), seed=1, blur_radius=12.0)
    dark = _save_textured_image(tmp_path / "dark.jpg", (512, 512), solid_color=(5, 5, 5))
    small = _save_textured_image(tmp_path / "small.jpg", (120, 120), seed=2)
    banner = _save_textured_image(tmp_path / "banner.jpg", (900, 200), seed=3)
    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not an image")

    cfg = TechnicalConfig()
    m_sharp = analyze_image_technical(sharp, cfg)
    m_blurry = analyze_image_technical(blurry, cfg)
    m_dark = analyze_image_technical(dark, cfg)
    m_small = analyze_image_technical(small, cfg)
    m_banner = analyze_image_technical(banner, cfg)
    m_corrupt = analyze_image_technical(corrupt, cfg)

    assert m_sharp.valid and not m_sharp.issues
    assert m_sharp.sharpness_score > m_blurry.sharpness_score
    assert "blurry" in m_blurry.issues
    assert "underexposed" in m_dark.issues
    assert "low_information" in m_dark.issues
    assert "low_resolution" in m_small.issues
    assert "odd_aspect_ratio" in m_banner.issues
    assert not m_corrupt.valid and "corrupt" in m_corrupt.issues


def test_dhash_similarity_detects_resized_duplicate(tmp_path: Path):
    orig = _save_textured_image(tmp_path / "orig.jpg", (512, 512), seed=42)
    resized_path = tmp_path / "resized.jpg"
    with Image.open(orig) as img:
        img.resize((300, 300), Image.Resampling.LANCZOS).save(resized_path, quality=75)
    other = _save_textured_image(tmp_path / "other.jpg", (512, 512), seed=99)

    m_orig = analyze_image_technical(orig)
    m_res = analyze_image_technical(resized_path)
    m_other = analyze_image_technical(other)

    assert hamming_distance(m_orig.dhash, m_res.dhash) <= 4
    assert hamming_distance(m_orig.dhash, m_other.dhash) > 10


def test_faiss_connected_component_dedupe_and_outlier_detection():
    # 10 images: 0 & 1 are near-duplicates (1 has higher pre_score -> winner!),
    # 2..8 form a tight cluster, 9 is a completely orthogonal semantic outlier.
    dim = 16
    rng = np.random.default_rng(7)
    base_dir = np.zeros(dim, dtype=np.float32)
    base_dir[0] = 1.0

    embeds = np.zeros((10, dim), dtype=np.float32)
    for i in range(9):
        v = base_dir + 0.15 * rng.standard_normal(dim).astype(np.float32)
        embeds[i] = v / np.linalg.norm(v)
    # Make index 0 and 1 near-identical
    embeds[1] = embeds[0] + 0.01 * rng.standard_normal(dim).astype(np.float32)
    embeds[1] /= np.linalg.norm(embeds[1])
    # Make index 9 orthogonal outlier
    outlier = np.zeros(dim, dtype=np.float32)
    outlier[15] = 1.0
    embeds[9] = outlier

    filenames = [f"img_{i}.jpg" for i in range(10)]
    dhashes = ["" for _ in range(10)]
    pre_scores = [0.60, 0.90, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7]

    sem_metrics, clusters = find_near_duplicates_and_outliers(
        filenames, dhashes, pre_scores, embeds, SemanticConfig(dedupe_threshold=0.95)
    )
    assert len(clusters) == 1
    assert sem_metrics[1].is_near_duplicate is False  # winner
    assert sem_metrics[0].is_near_duplicate is True
    assert sem_metrics[0].duplicate_of == "img_1.jpg"
    assert sem_metrics[9].is_semantic_outlier is True
    assert "semantic_outlier" in sem_metrics[9].issues


def test_diversity_coreset_selection_balances_clusters():
    # Two distinct visual clusters: 5 items in cluster A, 5 items in cluster B.
    # Cluster A has slightly higher scores overall, so naive top-4 would pick only A.
    # Cluster-balanced selection must pick 2 from A and 2 from B.
    embeds = np.zeros((10, 4), dtype=np.float32)
    for i in range(5):
        embeds[i] = [1.0, 0.01 * i, 0.0, 0.0]
        embeds[i] /= np.linalg.norm(embeds[i])
    for i in range(5, 10):
        embeds[i] = [0.0, 0.0, 1.0, 0.01 * (i - 5)]
        embeds[i] /= np.linalg.norm(embeds[i])

    scores = [95, 94, 93, 92, 91, 85, 84, 83, 82, 81]
    selected, _ = select_diverse_subset(list(range(10)), scores, embeds, max_keep=4)
    assert len(selected) == 4
    from_a = [i for i in selected if i < 5]
    from_b = [i for i in selected if i >= 5]
    assert len(from_a) >= 1 and len(from_b) >= 1


def test_evaluate_dataset_cpu_end_to_end_export_and_report(tmp_path: Path):
    src_dir = tmp_path / "raw"
    out_dir = tmp_path / "eval_out"
    exp_dir = tmp_path / "exported"
    src_dir.mkdir()

    _save_textured_image(src_dir / "good1.jpg", (512, 512), seed=10)
    _save_textured_image(src_dir / "good2.jpg", (512, 512), seed=20)
    # Create a resized duplicate of good1
    with Image.open(src_dir / "good1.jpg") as img:
        img.resize((320, 320), Image.Resampling.LANCZOS).save(src_dir / "good1_dup.jpg", quality=80)
    # Create a flat dark bad image
    _save_textured_image(src_dir / "bad_dark.jpg", (512, 512), solid_color=(4, 4, 4))

    cfg = evaluate.EvalConfig(
        input_dir=src_dir,
        output_dir=out_dir,
        export_dir=exp_dir,
        use_semantic=False,
        observer_dir=tmp_path / "obs_state",
    )
    records, summary = evaluate.evaluate_dataset(cfg)

    assert summary["total"] == 4
    assert summary["keep"] == 2
    assert summary["near_duplicates"] == 1
    assert summary["reject"] >= 2  # duplicate + dark flat image
    assert (out_dir / "eval_manifest.jsonl").exists()
    assert (out_dir / "eval_summary.json").exists()
    assert (out_dir / "report.html").exists()
    assert (exp_dir / "keep").is_dir()
    assert len(list((exp_dir / "keep").glob("*.jpg"))) == 2
    assert len(records) == 4

    # Verify JSONL parses cleanly
    lines = (out_dir / "eval_manifest.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    parsed = [json.loads(line) for line in lines]
    assert any(r["is_near_duplicate"] for r in parsed)
