"""Lab renk uzayında arka plan kaldırma ve çok renkli katman ayırma."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ColorRegion:
    color: tuple[int, int, int]
    mask: np.ndarray
    pixel_count: int
    coverage: np.ndarray | None = None


def _border_pixels(rgb: np.ndarray) -> np.ndarray:
    return np.concatenate((rgb[0], rgb[-1], rgb[1:-1, 0], rgb[1:-1, -1]), axis=0)


def estimate_background(rgb: np.ndarray) -> tuple[int, int, int]:
    pixels = _border_pixels(rgb).reshape(-1, 3).astype(np.float32)
    quantized = (pixels // 8).astype(np.int16)
    colors, counts = np.unique(quantized, axis=0, return_counts=True)
    bucket = colors[int(np.argmax(counts))]
    selected = pixels[np.all(quantized == bucket, axis=1)]
    return tuple(int(x) for x in np.median(selected, axis=0))


def background_mask(
    rgba: np.ndarray,
    tolerance: float = 18.0,
    background_colors: list[tuple[int, int, int]] | None = None,
) -> np.ndarray:
    alpha = rgba[:, :, 3]
    if alpha.min() < 250:
        return np.where(alpha > 8, 255, 0).astype(np.uint8)
    rgb = rgba[:, :, :3]
    colors = background_colors or [estimate_background(rgb)]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    foreground = np.ones(rgb.shape[:2], dtype=bool)
    for color in colors:
        sample = np.uint8([[color]])
        sample_lab = cv2.cvtColor(sample, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
        distance = np.linalg.norm(lab - sample_lab, axis=2)
        foreground &= distance > float(tolerance)
    return (foreground.astype(np.uint8) * 255)


def foreground_coverage(
    rgba: np.ndarray,
    tolerance: float = 18.0,
    background_colors: list[tuple[int, int, int]] | None = None,
    transition: float = 4.0,
) -> np.ndarray:
    """0..1 sürekli doluluk alanı; anti-alias kenar bilgisini korur."""
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    if rgba[:, :, 3].min() < 250:
        return alpha
    rgb = rgba[:, :, :3]
    colors = background_colors or [estimate_background(rgb)]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    distance = np.full(rgb.shape[:2], np.inf, np.float32)
    for color in colors:
        sample_lab = cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_RGB2LAB)[0, 0]
        distance = np.minimum(distance, np.linalg.norm(lab - sample_lab, axis=2))
    # Eşik çevresini yumuşak geçir: 0.5 tam kullanıcı toleransındadır.
    scale = max(float(transition), 0.25)
    return np.clip(0.5 + (distance - float(tolerance)) / (2.0 * scale), 0.0, 1.0)


def segment_colors(
    rgba: np.ndarray,
    foreground: np.ndarray,
    color_count: int = 4,
    min_pixels: int = 20,
    attempts: int = 3,
) -> list[ColorRegion]:
    rgb = rgba[:, :, :3]
    ys, xs = np.nonzero(foreground)
    if not len(xs):
        return []
    samples = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[ys, xs].astype(np.float32)
    k = max(1, min(int(color_count), len(samples)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5)
    _compact, labels, centers = cv2.kmeans(
        samples, k, None, criteria, attempts, cv2.KMEANS_PP_CENTERS
    )
    regions: list[ColorRegion] = []
    dense_lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    dense_distances = np.stack(
        [np.linalg.norm(dense_lab - center, axis=2) for center in centers], axis=2
    )
    fg_coverage = foreground.astype(np.float32) / 255.0
    for index in range(k):
        chosen = labels[:, 0] == index
        count = int(chosen.sum())
        if count < min_pixels:
            continue
        mask = np.zeros(foreground.shape, np.uint8)
        mask[ys[chosen], xs[chosen]] = 255
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        lab_color = np.uint8([[np.clip(centers[index], 0, 255)]])
        color = cv2.cvtColor(lab_color, cv2.COLOR_LAB2RGB)[0, 0]
        if k == 1:
            coverage = fg_coverage
        else:
            own = dense_distances[:, :, index]
            other = np.min(np.delete(dense_distances, index, axis=2), axis=2)
            margin = np.clip((other - own) / 4.0, -20.0, 20.0)
            coverage = (1.0 / (1.0 + np.exp(-margin))) * fg_coverage
        regions.append(ColorRegion(tuple(int(x) for x in color), mask, count, coverage))
    return sorted(regions, key=lambda region: region.pixel_count, reverse=True)
