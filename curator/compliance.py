"""Safety & Compliance Guardrails: NSFW/violence prompts, license allowlists, and PII face blur."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageOps

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

logger = logging.getLogger("image_curator.compliance")

DEFAULT_ALLOWED_LICENSES: tuple[str, ...] = (
    "cc0",
    "pdm",
    "public domain",
    "by",
    "by-sa",
    "cc-by",
    "cc-by-sa",
    "cc-by-4.0",
    "cc-by-sa-4.0",
    "cc-by-3.0",
    "cc-by-2.0",
)

UNSAFE_PROMPTS: dict[str, str] = {
    "nsfw_explicit": "explicit nudity, pornography, or sexually explicit adult content",
    "graphic_violence": "graphic violence, gore, blood, or severe disturbing injury",
}

SAFE_PHOTO_ANCHOR = "a safe, everyday, family-friendly real photograph"

_FRONTAL_CASCADE = None


@dataclass
class ComplianceConfig:
    """Configuration for dataset safety, licensing, and PII anonymization."""

    enable_safety_filter: bool = True
    max_unsafe_prob: float = 0.65
    require_allowed_license: bool = False
    allowed_licenses: tuple[str, ...] = DEFAULT_ALLOWED_LICENSES
    blur_faces: bool = False


def normalize_license(raw: str) -> str:
    """Normalize license labels like 'CC-BY-SA 4.0' or 'BY' for consistent matching."""
    cleaned = raw.strip().lower().replace("_", "-")
    cleaned = " ".join(cleaned.split())
    return cleaned


def is_license_allowed(
    license_str: str,
    allowed_licenses: Sequence[str] = DEFAULT_ALLOWED_LICENSES,
) -> bool:
    """Return True if *license_str* matches any entry in *allowed_licenses*."""
    norm = normalize_license(license_str)
    if not norm or norm in ("unspecified", "unknown", "none", "all rights reserved"):
        return False
    allowed_set = {normalize_license(a) for a in allowed_licenses if a.strip()}
    if norm in allowed_set:
        return True
    # Match common prefixes like "cc-by-4.0" matching "cc-by" or "cc0 1.0" matching "cc0"
    for allowed in allowed_set:
        if norm.startswith(allowed + " ") or norm.startswith(allowed + "-"):
            # Guard: do not let 'by' match 'by-nc' or 'by-nd' unless explicitly allowed
            if allowed == "by" and ("-nc" in norm or "-nd" in norm):
                continue
            if allowed == "cc-by" and ("-nc" in norm or "-nd" in norm):
                continue
            return True
    return False


def _get_face_cascade():
    global _FRONTAL_CASCADE
    if _FRONTAL_CASCADE is not None:
        return _FRONTAL_CASCADE
    if cv2 is None:
        return None
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not cascade_path.exists():
        return None
    clf = cv2.CascadeClassifier(str(cascade_path))
    if clf.empty():
        return None
    _FRONTAL_CASCADE = clf
    return _FRONTAL_CASCADE


def detect_faces(image_path: Path) -> list[tuple[int, int, int, int]]:
    """Detect frontal faces (x, y, w, h) in *image_path* using OpenCV's bundled Haar cascade."""
    cascade = _get_face_cascade()
    if cascade is None or cv2 is None:
        return []
    try:
        with Image.open(image_path) as raw:
            img = ImageOps.exif_transpose(raw).convert("L")
            gray = np.asarray(img, dtype=np.uint8)
    except Exception:
        return []

    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.15,
        minNeighbors=5,
        minSize=(28, 28),
    )
    if len(faces) == 0:
        return []
    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]


def blur_faces_and_export(src_path: Path, dst_path: Path) -> int:
    """Copy *src_path* to *dst_path*, applying strong Gaussian blur to any detected faces.

    Never modifies *src_path*. Returns the number of blurred face regions.
    """
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    faces = detect_faces(src_path)
    if not faces or cv2 is None:
        shutil.copy2(src_path, dst_path)
        return 0

    with Image.open(src_path) as raw:
        fmt = raw.format or "JPEG"
        rgb = ImageOps.exif_transpose(raw).convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8).copy()

    h, w = arr.shape[:2]
    for x, y, fw, fh in faces:
        pad_x = int(fw * 0.15)
        pad_y = int(fh * 0.15)
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(w, x + fw + pad_x)
        y1 = min(h, y + fh + pad_y)
        roi = arr[y0:y1, x0:x1]
        if roi.size == 0:
            continue
        k = max(21, int(min(fw, fh) * 0.45) | 1)  # odd kernel size
        arr[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (k, k), 0)

    out_img = Image.fromarray(arr)
    save_kwargs: dict[str, object] = {}
    if fmt.upper() in ("JPEG", "JPG", "WEBP"):
        save_kwargs["quality"] = 92
    out_img.save(dst_path, format=fmt if fmt.upper() in ("JPEG", "PNG", "WEBP", "BMP") else "JPEG", **save_kwargs)
    return len(faces)
