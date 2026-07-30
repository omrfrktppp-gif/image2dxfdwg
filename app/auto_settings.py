"""Görsel açıldığında güvenli başlangıç ayarlarını otomatik çıkarır."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import segmentation


@dataclass(frozen=True)
class AutoAnalysis:
    background_tolerance: float
    color_count: int
    denoise: int
    detail_sensitivity: int
    min_area: int
    fit_tol: float
    engine: str
    preset_name: str
    confidence: float
    summary: str


def _sample_pixels(rgb: np.ndarray, mask: np.ndarray, limit: int = 6000) -> np.ndarray:
    values = rgb[mask]
    if not len(values):
        values = rgb.reshape(-1, 3)
    if len(values) > limit:
        indexes = np.linspace(0, len(values)-1, limit).astype(int)
        values = values[indexes]
    return values


def _palette_size(rgb: np.ndarray, foreground: np.ndarray) -> tuple[int, float]:
    """Lab k-means dirseğiyle 1..10 arasında açıklanabilir renk sayısı."""
    # Aynı dosya her açıldığında aynı otomatik ayarı üretmelidir.
    cv2.setRNGSeed(0x1A2B3C)
    pixels = _sample_pixels(rgb, foreground)
    lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB)
    samples = lab.reshape(-1, 3).astype(np.float32)
    if len(samples) < 20:
        return 1, 1.0
    criteria = (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 25, 0.8)
    inertias = []
    max_k = min(10, max(1, len(samples)//20))
    for k in range(1, max_k+1):
        compactness, _labels, _centers = cv2.kmeans(
            samples, k, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
        inertias.append(float(compactness)/len(samples))
    chosen = 1
    for k in range(2, len(inertias)+1):
        improvement = (inertias[k-2]-inertias[k-1])/max(inertias[k-2], 1e-9)
        if improvement >= 0.22:
            chosen = k
        else:
            break
    separation = 1.0-min(inertias[-1]/max(inertias[0], 1e-9), 1.0)
    return chosen, separation


def analyze(rgba: np.ndarray, source_path: str | None = None,
            target_mm: float = 100.0) -> AutoAnalysis:
    height, width = rgba.shape[:2]
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]
    suffix = Path(source_path).suffix.lower() if source_path else ""
    has_alpha = bool(alpha.min() < 250)
    background = segmentation.estimate_background(rgb)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    sample_lab = cv2.cvtColor(np.uint8([[background]]), cv2.COLOR_RGB2LAB)[0, 0]
    distance = np.linalg.norm(lab-sample_lab, axis=2)
    border = np.concatenate(
        [distance[0], distance[-1], distance[1:-1, 0], distance[1:-1, -1]])
    border_median = float(np.median(border))
    border_mad = float(np.median(np.abs(border-border_median)))

    if has_alpha:
        bg_tol = 8.0
        foreground = alpha > 12
    else:
        bg_tol = float(np.clip(12.0+2.5*border_mad, 10.0, 34.0))
        foreground = distance > bg_tol

    palette, separation = _palette_size(rgb, foreground)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    high_frequency = float(np.median(np.abs(laplacian)))
    edges = cv2.Canny(gray, 60, 160)
    edge_density = float(np.count_nonzero(edges))/max(width*height, 1)
    foreground_ratio = float(np.count_nonzero(foreground))/max(width*height, 1)

    lossy = suffix in {".jpg", ".jpeg", ".webp", ".avif"}
    denoise = 0 if has_alpha else (3 if lossy and high_frequency > 4 else 1)
    line_art = palette <= 2 and edge_density < 0.12
    gradient_logo = palette >= 6 or separation > 0.80
    detail = 86 if line_art else (76 if min(width, height) < 500 else 68)
    if gradient_logo:
        detail = max(detail, 74)

    min_area = int(np.clip(round(width*height*0.000025), 2, 30))
    pixel_mm = target_mm/max(width, 1)
    fit_tol = float(np.clip(pixel_mm*0.75, 0.08, 0.35))
    if line_art:
        engine = "technical-cad"
        preset = "Lazer kesim"
        colors = max(1, min(palette, 3))
    elif gradient_logo:
        engine = "smart-logo"
        preset = "Çok renkli logo"
        colors = int(np.clip(palette+2, 4, 10))
    else:
        engine = "smart-logo"
        preset = "JPEG / WebP logo" if lossy else "Beyaz arka plan"
        colors = int(np.clip(palette, 2, 8))

    confidence = float(np.clip(
        0.55+0.25*separation+0.15*(1.0-min(border_mad/20.0, 1.0)), 0, 0.98))
    summary = (
        f"{'şeffaf' if has_alpha else 'arka planlı'}, "
        f"{'çizgi/tek renk' if line_art else ('gradyan/çok renk' if gradient_logo else 'logo')}, "
        f"{colors} renk, motor: "
        f"{'CAD Teknik' if engine == 'technical-cad' else 'Logo Akıllı'}")
    if foreground_ratio < 0.005:
        summary += " — çok zayıf ön plan"
        confidence *= 0.6
    return AutoAnalysis(
        round(bg_tol, 1), colors, denoise, detail, min_area,
        round(fit_tol, 3), engine, preset, round(confidence, 2), summary)
