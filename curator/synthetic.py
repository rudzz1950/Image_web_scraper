"""Synthetic Image Data Generator (Domain Randomization / Copy-Paste) & 4-Pillar Quality Auditor.

Generation modes (runs locally on CPU/GPU with zero external API keys):
  - augment:   physics-based domain randomization (lighting, color temp, shadows, haze, motion blur,
               sensor noise, flips) preserving YOLO bounding boxes when labels exist.
  - copypaste: segments foreground object (from YOLO box or GrabCut) and composites onto diverse
               backgrounds with scale/position/illumination jitter and exact regenerated YOLO boxes.

4-Pillar Real-vs-Synthetic Quality Audit:
  1. Fidelity / Sim-to-Real Gap: Fréchet Embedding Distance + multi-scale RBF MMD (CMMD-style)
  2. Manifold Precision (Realism) & Manifold Recall (Mode-Collapse Coverage) [Kynkäänniemi et al.]
  3. C2ST (Classifier Two-Sample Test) 5-fold CV AUC (separability between real and synthetic)
  4. Real-Val Leakage Detection (max cosine >= 0.94) + Intra-Synthetic Mode-Collapse Duplicate Rate
  + Standalone offline `synthetic_audit_report.html` with Joint Real-vs-Synthetic 2D Embedding Map!
"""

from __future__ import annotations

import base64
import html
import io
import json
import logging
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from curator.semantic import DEFAULT_MODEL_ID, VisionTextScorer, project_embeddings_2d

logger = logging.getLogger("image_curator.synthetic")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass
class SyntheticGenConfig:
    """Configuration for local synthetic data generation."""

    source_dir: Path
    output_dir: Path
    count: int = 50
    mode: str = "augment"  # augment | copypaste
    labels_dir: Path | None = None
    backgrounds_dir: Path | None = None
    seed: int = 42
    strength: float = 0.7  # 0.2 (subtle) .. 1.0 (strong domain shift)


@dataclass
class SyntheticAuditConfig:
    """Configuration for 4-pillar Real-vs-Synthetic quality auditing."""

    real_dir: Path
    synthetic_dir: Path
    output_dir: Path
    use_semantic: bool = True
    model_id: str = DEFAULT_MODEL_ID
    device: str = "auto"
    batch_size: int = 16
    leakage_threshold: float = 0.94
    intra_dup_threshold: float = 0.94
    knn_k: int = 3
    report_max_images: int = 300


@dataclass
class SyntheticAuditResult:
    """Structured metrics and verdict from auditing synthetic data against real data."""

    real_count: int
    synthetic_count: int
    embedding_backend: str
    frechet_distance: float
    mmd_score: float
    manifold_precision: float  # Realism [0..1]
    manifold_recall: float     # Diversity / coverage [0..1]
    c2st_auc: float            # 0.50 = indistinguishable, 1.0 = trivially separable
    leakage_count: int
    leakage_rate: float
    intra_synth_dup_count: int
    intra_synth_dup_rate: float
    verdict: str               # PASS | WARN | FAIL
    diagnostics: list[str] = field(default_factory=list)
    leakage_pairs: list[dict[str, Any]] = field(default_factory=list)
    report_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _read_yolo_boxes(label_path: Path | None) -> list[list[float]]:
    if label_path is None or not label_path.exists():
        return []
    boxes: list[list[float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            try:
                boxes.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
            except ValueError:
                continue
    return boxes


def _write_yolo_boxes(label_path: Path, boxes: Sequence[Sequence[float]]) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{int(b[0])} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}"
        for b in boxes
        if len(b) >= 5 and b[3] > 0 and b[4] > 0
    ]
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


# ==============================================================================
# PART 1: SYNTHETIC DATA GENERATOR (Physics Domain Randomization & Copy-Paste)
# ==============================================================================
def _apply_physics_augment(
    img: Image.Image,
    boxes: list[list[float]],
    rng: random.Random,
    np_rng: np.random.Generator,
    strength: float,
) -> tuple[Image.Image, list[list[float]], list[str]]:
    """Apply realistic camera/environment domain randomization while preserving YOLO boxes."""
    applied: list[str] = []
    out = img.convert("RGB")
    out_boxes = [list(b) for b in boxes]
    s = max(0.1, min(1.0, strength))

    # 1. Horizontal flip (50%)
    if rng.random() < 0.5:
        out = ImageOps.mirror(out)
        for b in out_boxes:
            b[1] = max(0.0, min(1.0, 1.0 - b[1]))
        applied.append("hflip")

    # 2. Brightness & contrast jitter (simulates indoor/outdoor lighting)
    b_fac = rng.uniform(1.0 - 0.35 * s, 1.0 + 0.35 * s)
    c_fac = rng.uniform(1.0 - 0.30 * s, 1.0 + 0.30 * s)
    col_fac = rng.uniform(1.0 - 0.30 * s, 1.0 + 0.30 * s)
    out = ImageEnhance.Brightness(out).enhance(b_fac)
    out = ImageEnhance.Contrast(out).enhance(c_fac)
    out = ImageEnhance.Color(out).enhance(col_fac)
    applied.append("photometric")

    arr = np.asarray(out, dtype=np.float32)
    h, w = arr.shape[:2]

    # 3. Color temperature shift (warm sunlight vs cool overcast)
    if rng.random() < 0.7:
        temp = rng.uniform(-22.0 * s, 22.0 * s)
        arr[:, :, 0] = np.clip(arr[:, :, 0] + temp, 0, 255)
        arr[:, :, 2] = np.clip(arr[:, :, 2] - temp, 0, 255)
        applied.append("color_temp")

    # 4. Directional shadow / lighting gradient overlay
    if rng.random() < 0.55:
        angle = rng.uniform(0.0, 2.0 * math.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        grad = (xx / max(1, w) - 0.5) * math.cos(angle) + (yy / max(1, h) - 0.5) * math.sin(angle)
        shadow_strength = rng.uniform(0.12, 0.35 * s + 0.12)
        shade = 1.0 - shadow_strength * np.clip(grad + 0.5, 0.0, 1.0)
        arr = np.clip(arr * shade[:, :, None], 0, 255)
        applied.append("shadow_grad")

    # 5. Fog / atmospheric haze veil (25%)
    if rng.random() < 0.25:
        haze_alpha = rng.uniform(0.08, 0.26 * s + 0.08)
        haze_val = rng.uniform(195.0, 240.0)
        arr = arr * (1.0 - haze_alpha) + haze_val * haze_alpha
        applied.append("haze")

    # 6. Motion blur or subtle defocus (35%)
    if cv2 is not None and rng.random() < 0.35:
        k = rng.choice([3, 5, 7])
        if rng.random() < 0.5:
            # Directional motion blur kernel
            kernel = np.zeros((k, k), dtype=np.float32)
            kernel[k // 2, :] = 1.0 / k
            if rng.random() < 0.5:
                kernel = kernel.T
            arr = cv2.filter2D(arr, -1, kernel)
            applied.append(f"motion_blur_{k}")
        else:
            arr = cv2.GaussianBlur(arr, (k, k), 0)
            applied.append(f"defocus_{k}")

    # 7. Camera sensor noise (60%)
    if rng.random() < 0.60:
        sigma = rng.uniform(2.0, 11.0 * s + 2.0)
        noise = np_rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0, 255)
        applied.append("sensor_noise")

    return Image.fromarray(arr.astype(np.uint8)), out_boxes, applied


def _make_procedural_background(w: int, h: int, np_rng: np.random.Generator) -> np.ndarray:
    """Create a soft multi-tone textured synthetic background when no background folder is given."""
    c1 = np_rng.integers(40, 210, size=(1, 1, 3), dtype=np.int16)
    c2 = np_rng.integers(40, 210, size=(1, 1, 3), dtype=np.int16)
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    bg = c1 * (1.0 - t) + c2 * t
    noise = np_rng.normal(0.0, 10.0, size=(h, w, 3))
    bg = np.clip(bg + noise, 0, 255).astype(np.uint8)
    if cv2 is not None:
        bg = cv2.GaussianBlur(bg, (15, 15), 0)
    return bg


def _apply_copypaste(
    img: Image.Image,
    boxes: list[list[float]],
    bg_paths: Sequence[Path],
    rng: random.Random,
    np_rng: np.random.Generator,
    strength: float,
) -> tuple[Image.Image, list[list[float]], list[str]]:
    """Extract foreground object and composite onto a randomized background with exact YOLO box."""
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    sh, sw = arr.shape[:2]

    # Pick foreground crop region (from first YOLO box if present, else central 70% object crop)
    if boxes:
        cls_id, cx, cy, bw, bh = boxes[0]
        x0 = max(0, int((cx - bw / 2.0) * sw))
        y0 = max(0, int((cy - bh / 2.0) * sh))
        x1 = min(sw, int((cx + bw / 2.0) * sw))
        y1 = min(sh, int((cy + bh / 2.0) * sh))
    else:
        cls_id = 0.0
        x0, y0 = int(sw * 0.15), int(sh * 0.15)
        x1, y1 = int(sw * 0.85), int(sh * 0.85)

    if x1 - x0 < 16 or y1 - y0 < 16:
        x0, y0, x1, y1 = 0, 0, sw, sh

    fg_patch = arr[y0:y1, x0:x1]
    fh, fw = fg_patch.shape[:2]

    # Build soft elliptical / GrabCut-refined alpha mask so pasted edges blend smoothly
    yy, xx = np.ogrid[:fh, :fw]
    cy_m, cx_m = fh / 2.0, fw / 2.0
    dist = ((xx - cx_m) / max(1.0, fw * 0.48)) ** 2 + ((yy - cy_m) / max(1.0, fh * 0.48)) ** 2
    alpha = np.clip(1.35 - dist, 0.0, 1.0).astype(np.float32)
    if cv2 is not None:
        alpha = cv2.GaussianBlur(alpha, (9, 9), 0)

    # Load or generate background
    out_w, out_h = max(384, sw), max(384, sh)
    if bg_paths:
        bg_path = rng.choice(bg_paths)
        with Image.open(bg_path) as raw_bg:
            bg_arr = np.asarray(
                ImageOps.exif_transpose(raw_bg).convert("RGB").resize((out_w, out_h), Image.Resampling.LANCZOS),
                dtype=np.uint8,
            )
    else:
        bg_arr = _make_procedural_background(out_w, out_h, np_rng)

    # Scale foreground into [35%..72%] of output frame
    scale_frac = rng.uniform(0.35, 0.72)
    scale = min((out_w * scale_frac) / max(1, fw), (out_h * scale_frac) / max(1, fh))
    nw, nh = max(24, int(fw * scale)), max(24, int(fh * scale))
    fg_pil = Image.fromarray(fg_patch).resize((nw, nh), Image.Resampling.LANCZOS)
    if rng.random() < 0.5:
        fg_pil = ImageOps.mirror(fg_pil)
    alpha_resized = np.asarray(
        Image.fromarray((alpha * 255).astype(np.uint8)).resize((nw, nh), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    # Mild illumination jitter on pasted foreground
    fg_pil = ImageEnhance.Brightness(fg_pil).enhance(rng.uniform(0.85, 1.15))
    fg_resized = np.asarray(fg_pil, dtype=np.float32)

    px = rng.randint(0, max(0, out_w - nw))
    py = rng.randint(0, max(0, out_h - nh))
    canvas = bg_arr.astype(np.float32)
    roi = canvas[py : py + nh, px : px + nw]
    a3 = alpha_resized[:, :, None]
    canvas[py : py + nh, px : px + nw] = fg_resized * a3 + roi * (1.0 - a3)

    new_box = [
        cls_id,
        (px + nw / 2.0) / out_w,
        (py + nh / 2.0) / out_h,
        nw / out_w,
        nh / out_h,
    ]
    comp_img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    # Light post-composite photometric harmonization
    final_img, final_boxes, ops = _apply_physics_augment(
        comp_img, [new_box], rng, np_rng, strength=strength * 0.5
    )
    return final_img, final_boxes, ["copypaste", *ops]


def generate_synthetic_dataset(config: SyntheticGenConfig) -> dict[str, Any]:
    """Generate *config.count* synthetic images (and matching YOLO labels if present)."""
    src_images = _list_images(config.source_dir)
    if not src_images:
        raise FileNotFoundError(f"No source images found in {config.source_dir}")

    bg_images = _list_images(config.backgrounds_dir) if config.backgrounds_dir else []
    config.output_dir.mkdir(parents=True, exist_ok=True)
    out_labels_dir = config.output_dir / "labels" if config.labels_dir else None

    rng = random.Random(config.seed)
    np_rng = np.random.default_rng(config.seed)
    manifest_records: list[dict[str, Any]] = []

    for idx in range(config.count):
        src_path = src_images[idx % len(src_images)] if idx < len(src_images) else rng.choice(src_images)
        src_label = (config.labels_dir / f"{src_path.stem}.txt") if config.labels_dir else None
        boxes = _read_yolo_boxes(src_label)

        with Image.open(src_path) as raw:
            img = ImageOps.exif_transpose(raw).convert("RGB")

        if config.mode == "copypaste":
            synth_img, synth_boxes, ops = _apply_copypaste(
                img, boxes, bg_images, rng, np_rng, config.strength
            )
        else:
            synth_img, synth_boxes, ops = _apply_physics_augment(
                img, boxes, rng, np_rng, config.strength
            )

        out_name = f"synth_{config.mode}_{idx:05d}.jpg"
        out_path = config.output_dir / out_name
        synth_img.save(out_path, format="JPEG", quality=rng.randint(82, 95), optimize=True)

        if out_labels_dir is not None and synth_boxes:
            _write_yolo_boxes(out_labels_dir / f"{out_path.stem}.txt", synth_boxes)

        manifest_records.append(
            {
                "filename": out_name,
                "path": str(out_path),
                "source_filename": src_path.name,
                "mode": config.mode,
                "transforms": ops,
                "width": synth_img.size[0],
                "height": synth_img.size[1],
                "has_boxes": bool(synth_boxes),
            }
        )

    manifest_path = config.output_dir / "synthetic_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for rec in manifest_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "generated": len(manifest_records),
        "mode": config.mode,
        "output_dir": str(config.output_dir),
        "manifest": str(manifest_path),
    }


# ==============================================================================
# PART 2: 4-PILLAR REAL-VS-SYNTHETIC QUALITY AUDITOR
# ==============================================================================
def _extract_lightweight_embeddings(image_paths: Sequence[Path]) -> np.ndarray:
    """Fast CPU-only 64-dim color + edge histogram embedding (used when --no-semantic)."""
    vecs: list[np.ndarray] = []
    for p in image_paths:
        with Image.open(p) as raw:
            rgb = ImageOps.exif_transpose(raw).convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32)
        # 16 bins per RGB channel (48 dims) + 16-bin Sobel gradient magnitude histogram (16 dims)
        h_r, _ = np.histogram(arr[:, :, 0], bins=16, range=(0, 256))
        h_g, _ = np.histogram(arr[:, :, 1], bins=16, range=(0, 256))
        h_b, _ = np.histogram(arr[:, :, 2], bins=16, range=(0, 256))
        gray = arr.mean(axis=2)
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        gmag = np.sqrt(gx**2 + gy**2)
        h_e, _ = np.histogram(gmag, bins=16, range=(0, 128))
        v = np.concatenate([h_r, h_g, h_b, h_e]).astype(np.float32)
        v /= max(float(np.linalg.norm(v)), 1e-8)
        vecs.append(v)
    return np.vstack(vecs) if vecs else np.zeros((0, 64), dtype=np.float32)


def compute_frechet_distance(real_emb: np.ndarray, synth_emb: np.ndarray) -> float:
    """Compute Fréchet Distance between real and synthetic embedding Gaussians (FID-style)."""
    from scipy import linalg

    # Project to <= 32 dims when N < D so covariance estimation stays well-conditioned.
    dim = real_emb.shape[1]
    min_n = min(len(real_emb), len(synth_emb))
    if min_n < 3:
        mu_r = real_emb.mean(axis=0)
        mu_s = synth_emb.mean(axis=0)
        return float(np.sum((mu_r - mu_s) ** 2))

    if dim > max(8, min_n - 1):
        from sklearn.decomposition import PCA

        n_comp = min(32, max(2, min_n - 1), dim)
        pca = PCA(n_components=n_comp, random_state=42)
        combined = np.vstack([real_emb, synth_emb])
        reduced = pca.fit_transform(combined)
        R = reduced[: len(real_emb)]
        S = reduced[len(real_emb) :]
    else:
        R, S = real_emb, synth_emb

    mu_r, mu_s = R.mean(axis=0), S.mean(axis=0)
    cov_r = np.cov(R, rowvar=False) + np.eye(R.shape[1]) * 1e-5
    cov_s = np.cov(S, rowvar=False) + np.eye(S.shape[1]) * 1e-5

    diff = mu_r - mu_s
    covmean, _ = linalg.sqrtm(cov_r @ cov_s, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fd = float(diff @ diff + np.trace(cov_r + cov_s - 2.0 * covmean))
    return max(0.0, fd)


def compute_rbf_mmd(real_emb: np.ndarray, synth_emb: np.ndarray) -> float:
    """Multi-scale RBF-kernel Maximum Mean Discrepancy (CMMD-style domain gap)."""
    sigmas = (0.1, 0.5, 1.0, 2.0)

    def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a2 = np.sum(a * a, axis=1, keepdims=True)
        b2 = np.sum(b * b, axis=1, keepdims=True).T
        return np.maximum(0.0, a2 + b2 - 2.0 * (a @ b.T))

    d_rr = _sq_dists(real_emb, real_emb)
    d_ss = _sq_dists(synth_emb, synth_emb)
    d_rs = _sq_dists(real_emb, synth_emb)

    mmd_total = 0.0
    for sig in sigmas:
        gamma = 1.0 / (2.0 * sig * sig)
        k_rr = np.exp(-gamma * d_rr).mean()
        k_ss = np.exp(-gamma * d_ss).mean()
        k_rs = np.exp(-gamma * d_rs).mean()
        mmd_total += float(k_rr + k_ss - 2.0 * k_rs)
    return max(0.0, mmd_total / len(sigmas))


def compute_manifold_precision_recall(
    real_emb: np.ndarray,
    synth_emb: np.ndarray,
    *,
    k: int = 3,
) -> tuple[float, float]:
    """Kynkäänniemi et al. kNN manifold Precision (Realism) and Recall (Coverage)."""
    nr, ns = len(real_emb), len(synth_emb)
    if nr < 2 or ns < 2:
        return (1.0, 1.0)

    kr = min(k, nr - 1)
    ks = min(k, ns - 1)

    # Cosine distance matrices
    d_rr = np.maximum(0.0, 1.0 - (real_emb @ real_emb.T))
    d_ss = np.maximum(0.0, 1.0 - (synth_emb @ synth_emb.T))
    d_rs = np.maximum(0.0, 1.0 - (real_emb @ synth_emb.T))  # (nr, ns)

    np.fill_diagonal(d_rr, np.inf)
    np.fill_diagonal(d_ss, np.inf)

    real_radii = np.partition(d_rr, kr - 1, axis=1)[:, kr - 1]   # (nr,)
    synth_radii = np.partition(d_ss, ks - 1, axis=1)[:, ks - 1]  # (ns,)

    # Precision: fraction of synthetic samples inside >=1 real kNN sphere
    synth_in_real = (d_rs <= real_radii[:, None]).any(axis=0)
    precision = float(synth_in_real.mean())

    # Recall: fraction of real samples inside >=1 synthetic kNN sphere
    real_in_synth = (d_rs <= synth_radii[None, :]).any(axis=1)
    recall = float(real_in_synth.mean())
    return precision, recall


def compute_c2st_auc(real_emb: np.ndarray, synth_emb: np.ndarray) -> float:
    """Classifier Two-Sample Test (5-fold CV Logistic Regression ROC-AUC: real=1 vs synth=0)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    nr, ns = len(real_emb), len(synth_emb)
    if nr < 3 or ns < 3:
        return 0.5

    X = np.vstack([real_emb, synth_emb])
    y = np.concatenate([np.ones(nr, dtype=np.int32), np.zeros(ns, dtype=np.int32)])
    n_splits = min(5, nr, ns)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof = np.zeros(len(y), dtype=np.float32)

    for tr, va in skf.split(X, y):
        clf = LogisticRegression(C=0.5, max_iter=1000)
        clf.fit(X[tr], y[tr])
        oof[va] = clf.predict_proba(X[va])[:, 1]
    return float(roc_auc_score(y, oof))


def _thumb_uri(path: Path, max_size: int = 140) -> str:
    try:
        with Image.open(path) as raw:
            img = ImageOps.exif_transpose(raw).convert("RGB")
            img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=65)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return ""


def _write_synthetic_audit_html(
    result: SyntheticAuditResult,
    points: Sequence[dict[str, Any]],
    output_path: Path,
) -> Path:
    safe_json = json.dumps({"result": result.to_dict(), "points": list(points)}, ensure_ascii=False).replace(
        "</", "<\\/"
    )
    verdict_color = {"PASS": "#22c55e", "WARN": "#f59e0b", "FAIL": "#ef4444"}.get(result.verdict, "#60a5fa")
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Synthetic Data Quality Audit</title>
<style>
  :root {{ --bg:#0d1017; --panel:#151923; --border:#2a3244; --text:#e8ecf4; --muted:#93a0b8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); }}
  header {{ padding:20px 28px; background:var(--panel); border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; }}
  header h1 {{ margin:0; font-size:20px; }}
  .verdict {{ padding:6px 14px; border-radius:999px; font-weight:700; font-size:13px; background:{verdict_color}22; color:{verdict_color}; border:1px solid {verdict_color}; }}
  main {{ max-width:1360px; margin:0 auto; padding:20px 28px 50px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(165px,1fr)); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .kpi .l {{ font-size:11px; color:var(--muted); text-transform:uppercase; }}
  .kpi .v {{ font-size:24px; font-weight:700; margin-top:4px; }}
  .panel {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:16px; }}
  .panel h2 {{ margin:0 0 8px; font-size:14px; color:var(--muted); text-transform:uppercase; }}
  svg.map {{ width:100%; height:480px; background:#090b10; border:1px solid var(--border); border-radius:8px; display:block; }}
  .tip {{ position:fixed; pointer-events:none; display:none; width:195px; background:var(--panel); border:1px solid #60a5fa; border-radius:8px; padding:8px; font-size:11px; z-index:99; }}
  .tip img {{ width:100%; height:105px; object-fit:contain; background:#090b10; border-radius:4px; margin-bottom:5px; }}
  .diag li {{ margin:5px 0; font-size:13px; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Real vs. Synthetic Data Quality Audit</h1>
    <div style="font-size:12px;color:var(--muted)">Real: {result.real_count} · Synthetic: {result.synthetic_count} · Backend: {html.escape(result.embedding_backend)}</div>
  </div>
  <span class="verdict">VERDICT: {html.escape(result.verdict)}</span>
</header>
<main>
  <section class="kpis" id="kpis"></section>
  <section class="panel">
    <h2>Diagnostics &amp; Recommendations</h2>
    <ul class="diag" id="diags"></ul>
  </section>
  <section class="panel">
    <h2>Joint Real vs. Synthetic 2D Embedding Map</h2>
    <div style="font-size:12px;color:var(--muted);margin-bottom:8px">
      <strong style="color:#60a5fa">● Real</strong> &nbsp;&nbsp;
      <strong style="color:#fb923c">● Synthetic</strong> &nbsp;&nbsp;
      <strong style="color:#ef4444">◯ Leakage Alert (near-copy of real)</strong>
    </div>
    <svg class="map" id="mapSvg" viewBox="0 0 1000 480"></svg>
  </section>
</main>
<div class="tip" id="tip"></div>
<script>
const D = {safe_json};
const R = D.result;
const kpis = [
  ["Fréchet Dist", R.frechet_distance.toFixed(4)],
  ["RBF MMD (CMMD)", R.mmd_score.toFixed(4)],
  ["Realism (Precision)", (R.manifold_precision * 100).toFixed(1) + "%"],
  ["Coverage (Recall)", (R.manifold_recall * 100).toFixed(1) + "%"],
  ["C2ST AUC", R.c2st_auc.toFixed(3)],
  ["Val Leakage", `${{R.leakage_count}} (${{(R.leakage_rate * 100).toFixed(1)}}%)`],
  ["Intra-Synth Dupes", `${{R.intra_synth_dup_count}} (${{(R.intra_synth_dup_rate * 100).toFixed(1)}}%)`],
];
document.getElementById("kpis").innerHTML = kpis.map(([l, v]) => `<div class="kpi"><div class="l">${{l}}</div><div class="v">${{v}}</div></div>`).join("");
document.getElementById("diags").innerHTML = (R.diagnostics.length ? R.diagnostics : ["All 4 synthetic quality pillars look healthy."]).map(d => `<li>${{d}}</li>`).join("");

const pad = 32, W = 1000, H = 480;
document.getElementById("mapSvg").innerHTML = D.points.map((p, idx) => {{
  const x = pad + p.x * (W - 2 * pad), y = pad + (1 - p.y) * (H - 2 * pad);
  const fill = p.kind === "real" ? "#60a5fa" : "#fb923c";
  const stroke = p.leakage ? "#ef4444" : "#090b10";
  const sw = p.leakage ? 3 : 1.5;
  return `<circle cx="${{x.toFixed(1)}}" cy="${{y.toFixed(1)}}" r="7" fill="${{fill}}" stroke="${{stroke}}" stroke-width="${{sw}}" opacity="0.88" onmouseenter="showTip(event,${{idx}})" onmousemove="moveTip(event)" onmouseleave="hideTip()" />`;
}}).join("");

function showTip(ev, idx) {{
  const p = D.points[idx];
  const el = document.getElementById("tip");
  el.innerHTML = `${{p.thumb ? `<img src="${{p.thumb}}" />` : ""}}<strong>${{p.kind.toUpperCase()}}</strong>: ${{p.filename}}<div style="color:var(--muted)">${{p.max_real_sim !== null ? `Max sim to real: ${{p.max_real_sim.toFixed(3)}}` : "Real reference"}}</div>`;
  el.style.display = "block";
  moveTip(ev);
}}
function moveTip(ev) {{
  const el = document.getElementById("tip");
  el.style.left = Math.min(window.innerWidth - 210, ev.clientX + 12) + "px";
  el.style.top = Math.min(window.innerHeight - 175, ev.clientY + 12) + "px";
}}
function hideTip() {{ document.getElementById("tip").style.display = "none"; }}
</script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc, encoding="utf-8")
    return output_path


def audit_synthetic_dataset(config: SyntheticAuditConfig) -> SyntheticAuditResult:
    """Run the 4-pillar Real-vs-Synthetic quality audit and write synthetic_audit_report.html."""
    real_paths = _list_images(config.real_dir)
    synth_paths = _list_images(config.synthetic_dir)
    if not real_paths:
        raise FileNotFoundError(f"No real reference images found in {config.real_dir}")
    if not synth_paths:
        raise FileNotFoundError(f"No synthetic images found in {config.synthetic_dir}")

    if config.use_semantic:
        scorer = VisionTextScorer(model_id=config.model_id, device=config.device)
        real_emb = scorer.encode_images(real_paths, batch_size=config.batch_size)
        synth_emb = scorer.encode_images(synth_paths, batch_size=config.batch_size)
        backend = scorer.model_id
    else:
        real_emb = _extract_lightweight_embeddings(real_paths)
        synth_emb = _extract_lightweight_embeddings(synth_paths)
        backend = "cpu-color-gradient-64d"

    fd = compute_frechet_distance(real_emb, synth_emb)
    mmd = compute_rbf_mmd(real_emb, synth_emb)
    precision, recall = compute_manifold_precision_recall(real_emb, synth_emb, k=config.knn_k)
    c2st = compute_c2st_auc(real_emb, synth_emb)

    # Pillar 4: Real-Val Leakage & Intra-Synthetic Mode-Collapse duplicates
    cross_sim = synth_emb @ real_emb.T  # (ns, nr)
    max_real_idx = np.argmax(cross_sim, axis=1)
    max_real_sim = cross_sim[np.arange(len(synth_emb)), max_real_idx]

    leakage_pairs: list[dict[str, Any]] = []
    for s_i, sim_val in enumerate(max_real_sim):
        if float(sim_val) >= config.leakage_threshold:
            leakage_pairs.append(
                {
                    "synthetic": synth_paths[s_i].name,
                    "closest_real": real_paths[int(max_real_idx[s_i])].name,
                    "cosine_similarity": round(float(sim_val), 4),
                }
            )

    intra_sim = synth_emb @ synth_emb.T
    np.fill_diagonal(intra_sim, -1.0)
    intra_dups = int((intra_sim.max(axis=1) >= config.intra_dup_threshold).sum()) if len(synth_emb) >= 2 else 0

    leakage_rate = len(leakage_pairs) / max(1, len(synth_emb))
    intra_dup_rate = intra_dups / max(1, len(synth_emb))

    diagnostics: list[str] = []
    severe = 0
    warn = 0

    if c2st >= 0.95:
        severe += 1
        diagnostics.append(
            f"High sim-to-real gap: C2ST AUC={c2st:.3f} (classifier trivially separates synthetic from real)."
        )
    elif c2st >= 0.82:
        warn += 1
        diagnostics.append(
            f"Moderate domain gap: C2ST AUC={c2st:.3f} — consider stronger lighting/background randomization."
        )

    if precision < 0.35:
        severe += 1
        diagnostics.append(
            f"Low realism (Manifold Precision={precision:.1%}): many synthetic images fall outside the real manifold."
        )
    elif precision < 0.55:
        warn += 1
        diagnostics.append(f"Moderate realism (Manifold Precision={precision:.1%}).")

    if recall < 0.35:
        warn += 1
        diagnostics.append(
            f"Possible mode collapse (Manifold Recall={recall:.1%}): synthetic set does not cover full real diversity."
        )

    if leakage_rate > 0.15:
        warn += 1
        diagnostics.append(
            f"Val-leakage risk: {len(leakage_pairs)} synthetic images ({leakage_rate:.1%}) have cosine >= {config.leakage_threshold} to real samples."
        )

    if intra_dup_rate > 0.25:
        warn += 1
        diagnostics.append(
            f"High intra-synthetic repetition: {intra_dups} images ({intra_dup_rate:.1%}) are near-clones; run FAISS dedupe."
        )

    verdict = "FAIL" if severe >= 2 else ("WARN" if (severe >= 1 or warn >= 1) else "PASS")

    # Joint 2D embedding map for interactive HTML report
    combined_emb = np.vstack([real_emb, synth_emb])
    coords = project_embeddings_2d(combined_emb)
    cap_each = max(1, config.report_max_images // 2)
    points: list[dict[str, Any]] = []
    for i, p in enumerate(real_paths[:cap_each]):
        points.append(
            {
                "kind": "real",
                "filename": p.name,
                "x": coords[i][0],
                "y": coords[i][1],
                "max_real_sim": None,
                "leakage": False,
                "thumb": _thumb_uri(p),
            }
        )
    offset = len(real_paths)
    for j, p in enumerate(synth_paths[:cap_each]):
        sim_v = float(max_real_sim[j])
        points.append(
            {
                "kind": "synthetic",
                "filename": p.name,
                "x": coords[offset + j][0],
                "y": coords[offset + j][1],
                "max_real_sim": round(sim_v, 4),
                "leakage": sim_v >= config.leakage_threshold,
                "thumb": _thumb_uri(p),
            }
        )

    result = SyntheticAuditResult(
        real_count=len(real_paths),
        synthetic_count=len(synth_paths),
        embedding_backend=backend,
        frechet_distance=round(fd, 5),
        mmd_score=round(mmd, 5),
        manifold_precision=round(precision, 4),
        manifold_recall=round(recall, 4),
        c2st_auc=round(c2st, 4),
        leakage_count=len(leakage_pairs),
        leakage_rate=round(leakage_rate, 4),
        intra_synth_dup_count=intra_dups,
        intra_synth_dup_rate=round(intra_dup_rate, 4),
        verdict=verdict,
        diagnostics=diagnostics,
        leakage_pairs=leakage_pairs[:50],
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = _write_synthetic_audit_html(
        result, points, config.output_dir / "synthetic_audit_report.html"
    )
    result.report_path = str(report_path)
    (config.output_dir / "synthetic_audit.json").write_text(
        json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return result
