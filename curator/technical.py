"""Stage 1: CleanVision-inspired technical image hygiene metrics and perceptual hashing."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    import cv2
except ImportError:  # pragma: no cover - optional fallback to pure NumPy
    cv2 = None


@dataclass
class TechnicalConfig:
    """Thresholds for Stage 1 technical quality checks."""

    min_dimension: int = 256
    target_dimension: int = 512
    max_aspect_ratio: float = 3.0
    min_sharpness: float = 0.18
    min_information: float = 0.35
    min_luma: float = 32.0
    max_luma: float = 238.0
    max_dark_clipped: float = 0.60
    max_bright_clipped: float = 0.72
    min_jpeg_bpp: float = 0.12
    reject_grayscale: bool = False


@dataclass
class TechnicalMetrics:
    """Normalized [0, 1] technical scores (higher = better) and detected issues."""

    path: str
    filename: str
    valid: bool = True
    error: str = ""
    width: int = 0
    height: int = 0
    file_bytes: int = 0
    format: str = ""
    aspect_ratio: float = 1.0
    bpp: float = 0.0
    laplacian_var: float = 0.0
    mean_luma: float = 0.0
    entropy: float = 0.0
    is_grayscale: bool = False
    dhash: str = ""

    # Normalized [0, 1] scores (1.0 = best)
    resolution_score: float = 0.0
    aspect_ratio_score: float = 0.0
    sharpness_score: float = 0.0
    exposure_score: float = 0.0
    information_score: float = 0.0
    technical_score: float = 0.0

    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def compute_dhash(gray_img: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) as a 16-character hex string."""
    resized = gray_img.resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(resized, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    hex_len = (hash_size * hash_size) // 4
    return f"{value:0{hex_len}x}"


def hamming_distance(hash_a: str, hash_b: str) -> int:
    """Compute bitwise Hamming distance between two hex perceptual hashes."""
    if not hash_a or not hash_b or len(hash_a) != len(hash_b):
        return 64
    return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()


def _laplacian_variance(gray_u8: np.ndarray) -> float:
    """Compute Laplacian variance on a scale-normalized grayscale image."""
    if cv2 is not None:
        return float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())
    # Pure NumPy 4-neighbor Laplacian fallback.
    arr = gray_u8.astype(np.float64)
    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    return float(lap.var()) if lap.size else 0.0


def _shannon_entropy(gray_u8: np.ndarray) -> float:
    """Compute 8-bit grayscale Shannon entropy in [0, 8]."""
    hist = np.bincount(gray_u8.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.0
    probs = hist[hist > 0] / total
    return float(-np.sum(probs * np.log2(probs)))


def analyze_image_technical(
    image_path: Path,
    config: TechnicalConfig | None = None,
) -> TechnicalMetrics:
    """Run all Stage 1 technical quality checks on a single image file."""
    cfg = config or TechnicalConfig()
    metrics = TechnicalMetrics(path=str(image_path), filename=image_path.name)

    try:
        metrics.file_bytes = image_path.stat().st_size
    except OSError as exc:
        metrics.valid = False
        metrics.error = f"stat_failed: {exc}"
        metrics.issues.append("corrupt")
        return metrics

    if metrics.file_bytes == 0:
        metrics.valid = False
        metrics.error = "empty_file"
        metrics.issues.append("corrupt")
        return metrics

    try:
        with Image.open(image_path) as raw_img:
            img_format = (raw_img.format or image_path.suffix.lstrip(".")).upper()
            img = ImageOps.exif_transpose(raw_img)
            img.load()
            width, height = img.size
            rgb = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        metrics.valid = False
        metrics.error = f"decode_failed: {exc}"
        metrics.issues.append("corrupt")
        return metrics

    if width <= 0 or height <= 0:
        metrics.valid = False
        metrics.error = "zero_dimensions"
        metrics.issues.append("corrupt")
        return metrics

    metrics.width = width
    metrics.height = height
    metrics.format = img_format
    min_dim = min(width, height)
    max_dim = max(width, height)
    metrics.aspect_ratio = round(max_dim / min_dim, 3)
    metrics.bpp = round((metrics.file_bytes * 8.0) / (width * height), 4)

    # Grayscale detection on downsampled RGB copy for speed.
    small_rgb = rgb.copy()
    small_rgb.thumbnail((256, 256), Image.Resampling.BILINEAR)
    rgb_arr = np.asarray(small_rgb, dtype=np.int16)
    rg_diff = np.abs(rgb_arr[:, :, 0] - rgb_arr[:, :, 1]).mean()
    gb_diff = np.abs(rgb_arr[:, :, 1] - rgb_arr[:, :, 2]).mean()
    metrics.is_grayscale = bool(max(rg_diff, gb_diff) < 3.5)

    # Perceptual hash (dHash).
    gray_full = rgb.convert("L")
    metrics.dhash = compute_dhash(gray_full)

    # Scale-normalized grayscale image (long side <= 512px) so blur & exposure
    # thresholds are consistent across varying image resolutions.
    norm_gray = gray_full.copy()
    norm_gray.thumbnail((512, 512), Image.Resampling.LANCZOS)
    gray_arr = np.asarray(norm_gray, dtype=np.uint8)

    # 1. Resolution score [0, 1]
    metrics.resolution_score = round(min(1.0, min_dim / max(1, cfg.target_dimension)), 4)
    if min_dim < cfg.min_dimension:
        metrics.issues.append("low_resolution")

    # 2. Aspect ratio score [0, 1] (1.0 for square, 0.33 for 3:1)
    metrics.aspect_ratio_score = round(min_dim / max_dim, 4)
    if metrics.aspect_ratio > cfg.max_aspect_ratio:
        metrics.issues.append("odd_aspect_ratio")

    # 3. Sharpness / blur score [0, 1] via scale-normalized Laplacian variance
    lap_var = _laplacian_variance(gray_arr)
    metrics.laplacian_var = round(lap_var, 2)
    sharpness = 1.0 - math.exp(-max(0.0, lap_var) / 250.0)
    metrics.sharpness_score = round(sharpness, 4)
    if metrics.sharpness_score < cfg.min_sharpness:
        metrics.issues.append("blurry")

    # 4. Exposure & clipping score [0, 1]
    mean_luma = float(gray_arr.mean())
    dark_clipped = float((gray_arr <= 5).mean())
    bright_clipped = float((gray_arr >= 250).mean())
    metrics.mean_luma = round(mean_luma, 2)

    # Smooth score centered around [50, 210] luminance with clipping penalties.
    luma_penalty = 0.0
    if mean_luma < 50.0:
        luma_penalty = (50.0 - mean_luma) / 50.0
    elif mean_luma > 210.0:
        luma_penalty = (mean_luma - 210.0) / 45.0
    clip_penalty = max(0.0, dark_clipped - 0.25) + max(0.0, bright_clipped - 0.45)
    metrics.exposure_score = round(max(0.0, 1.0 - 0.65 * luma_penalty - 0.5 * clip_penalty), 4)

    if mean_luma < cfg.min_luma or dark_clipped > cfg.max_dark_clipped:
        metrics.issues.append("underexposed")
    if mean_luma > cfg.max_luma or bright_clipped > cfg.max_bright_clipped:
        metrics.issues.append("overexposed")

    # 5. Information / entropy score [0, 1]
    entropy = _shannon_entropy(gray_arr)
    metrics.entropy = round(entropy, 3)
    metrics.information_score = round(min(1.0, entropy / 8.0), 4)
    if metrics.information_score < cfg.min_information:
        metrics.issues.append("low_information")

    # 6. Heavy JPEG/WebP compression check
    if img_format in ("JPEG", "JPG", "WEBP") and metrics.bpp < cfg.min_jpeg_bpp:
        metrics.issues.append("heavy_compression")

    if metrics.is_grayscale and cfg.reject_grayscale:
        metrics.issues.append("grayscale")

    # Weighted aggregate technical score [0, 1]
    metrics.technical_score = round(
        0.25 * metrics.resolution_score
        + 0.30 * metrics.sharpness_score
        + 0.20 * metrics.exposure_score
        + 0.15 * metrics.information_score
        + 0.10 * metrics.aspect_ratio_score,
        4,
    )
    return metrics
