"""Dedicated Detectors: OpenCV text/watermark overlay detector + YOLO-World object presence check."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

logger = logging.getLogger("image_curator.detectors")


@dataclass
class DetectorConfig:
    """Configuration for dedicated text/watermark and open-vocabulary object detectors."""

    enable_text_watermark: bool = True
    max_text_watermark_score: float = 0.55

    enable_object_check: bool = False
    yolo_model: str = "yolov8s-worldv2.pt"
    object_classes: tuple[str, ...] = ()
    object_conf: float = 0.20
    min_box_area: float = 0.03
    max_box_area: float = 0.96


@dataclass
class DetectorMetrics:
    """Outputs from dedicated text/watermark and YOLO-World object detectors."""

    text_area_ratio: float = 0.0
    border_watermark_ratio: float = 0.0
    watermark_text_score: float = 0.0
    object_checked: bool = False
    object_detected: bool | None = None
    object_count: int = 0
    object_max_conf: float | None = None
    object_max_area_ratio: float | None = None
    object_boxes: list[list[float]] = field(default_factory=list)  # [x1, y1, x2, y2, conf] normalized
    issues: list[str] = field(default_factory=list)


def detect_text_watermark(image_path: Path, config: DetectorConfig | None = None) -> DetectorMetrics:
    """Detect crisp text overlays, promo banners, and corner watermark strips via OpenCV.

    Uses horizontal Sobel stroke density + morphological text-line grouping + border-band
    weighting. Fast (~2 ms/image on CPU) and requires zero external model downloads.
    """
    cfg = config or DetectorConfig()
    res = DetectorMetrics()
    if not cfg.enable_text_watermark or cv2 is None:
        return res

    try:
        with Image.open(image_path) as raw:
            img = ImageOps.exif_transpose(raw).convert("L")
            img.thumbnail((512, 512), Image.Resampling.LANCZOS)
            gray = np.asarray(img, dtype=np.uint8)
    except Exception:
        return res

    h, w = gray.shape[:2]
    if h < 48 or w < 48:
        return res
    img_area = float(h * w)

    # Compute horizontal Sobel gradients separately on tophat (light text on dark)
    # and blackhat (dark text on light) so dense strokes never cancel each other out.
    rect_small = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 5))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, rect_small)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_small)
    grad_t = np.abs(cv2.Sobel(tophat, cv2.CV_32F, 1, 0, ksize=3))
    grad_b = np.abs(cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3))
    grad_x = np.maximum(grad_t, grad_b)
    max_g = float(grad_x.max())
    if max_g < 40.0:
        return res

    # Gate against absolute gradient strength so smooth low-contrast photos don't normalize noise up.
    grad_u8 = np.clip((grad_x / max(max_g, 180.0)) * 255.0, 0, 255).astype(np.uint8)
    _, bw = cv2.threshold(grad_u8, 60, 255, cv2.THRESH_BINARY)

    # Connect adjacent characters into horizontal text-line blobs
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    connected = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, close_kernel)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    connected = cv2.morphologyEx(connected, cv2.MORPH_OPEN, open_kernel)

    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    text_area = 0.0
    border_text_area = 0.0
    border_band_y = int(h * 0.18)
    corner_x = int(w * 0.25)

    for cnt in contours:
        x, y, bw_c, bh_c = cv2.boundingRect(cnt)
        if bh_c < 7 or bh_c > int(h * 0.16):
            continue
        aspect = bw_c / max(1.0, float(bh_c))
        if aspect < 2.2 or bw_c < 22:
            continue
        roi = bw[y : y + bh_c, x : x + bw_c]
        stroke_density = float((roi > 0).mean())
        # Crisp text lines have meaningful internal stroke density (not hollow boxes).
        if stroke_density < 0.18:
            continue

        box_area = float(bw_c * bh_c)
        text_area += box_area

        # Check if text sits in top/bottom watermark strips or corner logo zones.
        cy = y + bh_c / 2.0
        cx = x + bw_c / 2.0
        in_v_border = cy <= border_band_y or cy >= (h - border_band_y)
        in_corner = in_v_border and (cx <= corner_x or cx >= (w - corner_x))
        if in_v_border or in_corner:
            border_text_area += box_area

    text_ratio = min(1.0, text_area / img_area)
    border_area = max(1.0, img_area * 0.36)
    border_ratio = min(1.0, border_text_area / border_area)

    # Calibrated score [0, 1]: text covering >16% of image or >22% of border strips scores high.
    score = min(1.0, 0.65 * min(1.0, text_ratio / 0.18) + 0.35 * min(1.0, border_ratio / 0.25))
    res.text_area_ratio = round(text_ratio, 4)
    res.border_watermark_ratio = round(border_ratio, 4)
    res.watermark_text_score = round(score, 4)

    if res.watermark_text_score >= cfg.max_text_watermark_score:
        res.issues.append("text_overlay")
    return res


class YOLOWorldObjectChecker:
    """Open-vocabulary object presence & bounding-box coverage checker via Ultralytics YOLO-World."""

    def __init__(
        self,
        model_name: str = "yolov8s-worldv2.pt",
        classes: Sequence[str] = (),
        device: str = "auto",
    ) -> None:
        import torch
        from ultralytics import YOLOWorld

        self.model_name = model_name
        if device == "auto":
            self.device = "0" if torch.cuda.is_available() else "cpu"
        elif device == "cuda":
            self.device = "0"
        else:
            self.device = "cpu"

        logger.info("Loading YOLO-World '%s' on device=%s for classes=%s", model_name, self.device, list(classes))
        self.model = YOLOWorld(model_name)
        if classes:
            self.model.set_classes(list(classes))

    def check_images(
        self,
        image_paths: Sequence[Path],
        config: DetectorConfig,
        *,
        batch_size: int = 8,
        show_progress: bool = True,
    ) -> list[DetectorMetrics]:
        """Run batched YOLO-World inference and validate target bounding box presence & size."""
        out: list[DetectorMetrics] = []
        iterator = range(0, len(image_paths), batch_size)
        if show_progress:
            iterator = tqdm(
                iterator,
                desc="Stage 4c: YOLO-World object check",
                unit="batch",
                dynamic_ncols=True,
            )

        for start in iterator:
            batch = [str(p) for p in image_paths[start : start + batch_size]]
            results = self.model.predict(
                batch,
                conf=config.object_conf,
                device=self.device,
                verbose=False,
            )
            for r in results:
                m = DetectorMetrics(object_checked=True)
                boxes = r.boxes
                if boxes is None or len(boxes) == 0:
                    m.object_detected = False
                    m.object_count = 0
                    m.object_max_conf = 0.0
                    m.object_max_area_ratio = 0.0
                    m.issues.append("object_missing")
                    out.append(m)
                    continue

                xyxyn = boxes.xyxyn.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                areas = np.clip(xyxyn[:, 2] - xyxyn[:, 0], 0.0, 1.0) * np.clip(
                    xyxyn[:, 3] - xyxyn[:, 1], 0.0, 1.0
                )

                m.object_detected = True
                m.object_count = int(len(confs))
                m.object_max_conf = round(float(confs.max()), 4)
                m.object_max_area_ratio = round(float(areas.max()), 4)
                # Keep top 10 boxes for visual overlay in report.html
                order = np.argsort(-confs)[:10]
                m.object_boxes = [
                    [
                        round(float(xyxyn[i, 0]), 4),
                        round(float(xyxyn[i, 1]), 4),
                        round(float(xyxyn[i, 2]), 4),
                        round(float(xyxyn[i, 3]), 4),
                        round(float(confs[i]), 3),
                    ]
                    for i in order
                ]

                if m.object_max_area_ratio < config.min_box_area:
                    m.issues.append("object_too_small")
                elif m.object_max_area_ratio > config.max_box_area:
                    m.issues.append("object_too_large")
                out.append(m)

        return out
