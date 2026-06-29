from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageStat


@dataclass
class ImageMetrics:
    image_id: str
    path: Path
    exists: bool
    width: int = 0
    height: int = 0
    blur_score: float = 0.0
    brightness: float = 0.0
    contrast: float = 0.0
    edge_density: float = 0.0
    text_like_ratio: float = 0.0
    risk_flags: List[str] = field(default_factory=list)
    usable: bool = False


def _laplacian_variance(gray: np.ndarray) -> float:
    padded = np.pad(gray.astype(np.float32), 1, mode="edge")
    lap = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4 * padded[1:-1, 1:-1]
    )
    return float(lap.var())


def _edge_density(gray: np.ndarray) -> float:
    gx = np.abs(np.diff(gray.astype(np.float32), axis=1))
    gy = np.abs(np.diff(gray.astype(np.float32), axis=0))
    combined = np.zeros_like(gray, dtype=np.float32)
    combined[:, :-1] += gx
    combined[:-1, :] += gy
    threshold = max(20.0, float(np.percentile(combined, 90)))
    return float((combined > threshold).mean())


def _text_like_ratio(gray: np.ndarray) -> float:
    edges = np.abs(np.diff(gray.astype(np.float32), axis=1))
    strong = edges > max(25.0, float(np.percentile(edges, 95)))
    row_counts = strong.sum(axis=1)
    text_rows = (row_counts > gray.shape[1] * 0.08).sum()
    return float(text_rows / max(1, gray.shape[0]))


def analyze_image(image_id: str, path: Path) -> ImageMetrics:
    metrics = ImageMetrics(image_id=image_id, path=path, exists=path.exists())
    if not metrics.exists:
        metrics.risk_flags.append("cropped_or_obstructed")
        return metrics

    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            metrics.width, metrics.height = img.size
            gray = np.array(img.convert("L"))
    except Exception:
        metrics.risk_flags.append("cropped_or_obstructed")
        return metrics

    metrics.blur_score = _laplacian_variance(gray)
    metrics.brightness = float(gray.mean())
    metrics.contrast = float(ImageStat.Stat(Image.fromarray(gray)).stddev[0])
    metrics.edge_density = _edge_density(gray)
    metrics.text_like_ratio = _text_like_ratio(gray)

    if metrics.blur_score < 35:
        metrics.risk_flags.append("blurry_image")
    if metrics.brightness < 45 or metrics.brightness > 220:
        metrics.risk_flags.append("low_light_or_glare")
    if metrics.width < 120 or metrics.height < 120:
        metrics.risk_flags.append("cropped_or_obstructed")
    if metrics.text_like_ratio > 0.12 and metrics.edge_density > 0.04:
        metrics.risk_flags.append("text_instruction_present")

    metrics.usable = metrics.exists and "cropped_or_obstructed" not in metrics.risk_flags
    return metrics


def analyze_images(entries: List[Tuple[str, Path]]) -> List[ImageMetrics]:
    return [analyze_image(image_id, path) for image_id, path in entries]
