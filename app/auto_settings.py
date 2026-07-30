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


def _is_lossy_source(source_path: str | None) -> bool:
    if not source_path:
        return False
    path = Path(source_path)
    if path.suffix.lower() in {".jpg", ".jpeg", ".webp", ".avif"}:
        return True
    # Bazı web siteleri JPEG verisini yanıltıcı biçimde .png adıyla sunuyor.
    # Dosya imzası, leke/halo temizliğinin bu durumda da açılmasını sağlar.
    try:
        with path.open("rb") as stream:
            header = stream.read(12)
        return header.startswith(b"\xff\xd8\xff") or (
            header.startswith(b"RIFF") and header[8:12] == b"WEBP")
    except OSError:
        return False


def _sample_pixels(rgb: np.ndarray, mask: np.ndarray, limit: int = 6000) -> np.ndarray:
    values = rgb[mask]
    if not len(values):
        values = rgb.reshape(-1, 3)
    if len(values) > limit:
        indexes = np.linspace(0, len(values)-1, limit).astype(int)
        values = values[indexes]
    return values


def _hue_family_count(hsv_pixels: np.ndarray) -> int:
    """JPEG ara tonlarını değil, tasarımdaki gerçek renk ailelerini sayar.

    K-means gölgeli/anti-alias bir maviyi açık mavi, koyu mavi ve halo olarak
    üç ayrı renk sayıyordu. Burada doygun pikseller dairesel hue tepelerine,
    nötrler ise yalnız gerçekten baskın açık/koyu ailelere ayrılır.
    """
    if not len(hsv_pixels):
        return 1
    saturation = hsv_pixels[:, 1]
    value = hsv_pixels[:, 2]
    # Çok koyu JPEG piksellerinde hue sayısal olarak yüksek doygunluk gösterse
    # bile renk bilgisi güvenilir değildir (siyah üzerinde mavi/mor benek üretir).
    chromatic = (saturation >= 40) & (value >= 55)
    colored = hsv_pixels[chromatic]
    neutral = hsv_pixels[~chromatic]
    hue_families = 0
    if len(colored) >= max(20, round(len(hsv_pixels) * 0.02)):
        histogram = np.bincount(
            colored[:, 0], weights=colored[:, 1] / 255.0, minlength=180
        ).astype(float)
        radius = 6
        x = np.arange(-radius, radius + 1, dtype=float)
        kernel = np.exp(-(x*x) / (2.0 * 2.2**2))
        kernel /= kernel.sum()
        extended = np.r_[histogram[-radius:], histogram, histogram[:radius]]
        smooth = np.convolve(extended, kernel, mode="same")[radius:-radius]
        available = smooth.copy()
        total = max(float(histogram.sum()), 1.0)
        for _ in range(10):
            peak = int(np.argmax(available))
            offsets = (np.arange(-9, 10) + peak) % 180
            family_mass = float(histogram[offsets].sum())
            if family_mass < total * 0.035:
                break
            hue_families += 1
            available[(np.arange(-11, 12) + peak) % 180] = 0.0

    neutral_families = 0
    if len(neutral):
        value = neutral[:, 2]
        total_pixels = max(len(hsv_pixels), 1)
        dark = int(np.count_nonzero(value < 105))
        light = int(np.count_nonzero(value >= 210))
        middle = len(neutral) - dark - light
        minimum = max(20, round(total_pixels * 0.07))
        neutral_families += int(dark >= minimum)
        neutral_families += int(light >= minimum)
        if not neutral_families and middle >= minimum:
            neutral_families = 1
    return int(np.clip(hue_families + neutral_families, 1, 10))


def _palette_size(rgb: np.ndarray, foreground: np.ndarray) -> tuple[int, float]:
    """Algısal ana renk ailesi sayısı ve baskınlık güveni."""
    pixels = _sample_pixels(rgb, foreground)
    if len(pixels) < 20:
        return 1, 1.0
    hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV)
    samples = hsv.reshape(-1, 3)
    count = _hue_family_count(samples)
    # Güven: örneklerin ne kadarının doygun veya belirgin koyu/açık kümelerde
    # olduğu. Bu değer artık "gradyan var" kararı olarak kullanılmaz.
    clear = (
        ((samples[:, 1] >= 40) & (samples[:, 2] >= 55))
        | (samples[:, 2] < 105)
        | (samples[:, 2] >= 210)
    )
    return count, float(np.mean(clear))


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
    edges = cv2.Canny(gray, 60, 160)
    edge_density = float(np.count_nonzero(edges))/max(width*height, 1)
    foreground_ratio = float(np.count_nonzero(foreground))/max(width*height, 1)

    lossy = _is_lossy_source(source_path) or suffix in {
        ".jpg", ".jpeg", ".webp", ".avif"}
    denoise = 0 if has_alpha else (3 if lossy else 1)
    line_art = palette == 1 and edge_density < 0.12
    gradient_logo = palette >= 5
    detail = 74 if line_art and lossy else (
        86 if line_art else (76 if min(width, height) < 500 else 68))
    if gradient_logo:
        detail = max(detail, 74)

    area_ratio = 0.000060 if lossy else 0.000025
    min_area = int(np.clip(round(width*height*area_ratio), 2, 48))
    pixel_mm = target_mm/max(width, 1)
    fit_tol = float(np.clip(pixel_mm*0.75, 0.08, 0.35))
    # Tek renk kayıplı logolarda 0.08 mm gibi aşırı sıkı uydurma, JPEG
    # bloklarını binlerce kontrol noktasıyla kopyalıyordu. Fiziksel hata sınırı
    # korunarak üretim için anlamsız raster titreşimi bastırılır.
    if lossy and line_art:
        fit_tol = max(fit_tol, 0.25)
    if line_art:
        # JPEG/WebP çizgi logolarında piksel sınırını doğrudan izleyen teknik
        # motor yerine VTracer spline başlangıcı merdiveni çok daha iyi bastırır.
        engine = "smart-logo" if lossy else "technical-cad"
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
