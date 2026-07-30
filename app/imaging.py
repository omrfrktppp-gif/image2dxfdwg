"""Raster dosyası/pano alma ve kenar koruyan ön işleme."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageGrab, ImageOps

SUPPORTED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".webp", ".avif", ".bmp", ".tif", ".tiff"}


def load_image(path: str | Path) -> Image.Image:
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Desteklenmeyen görüntü biçimi: {path.suffix}")
    with Image.open(path) as opened:
        return ImageOps.exif_transpose(opened).convert("RGBA").copy()


def load_rgba(path: str | Path) -> np.ndarray:
    return np.asarray(load_image(path), dtype=np.uint8)


def load_clipboard() -> Image.Image:
    item = ImageGrab.grabclipboard()
    if isinstance(item, Image.Image):
        return ImageOps.exif_transpose(item).convert("RGBA")
    if isinstance(item, list) and item:
        return load_image(item[0])
    raise ValueError("Panoda görüntü veya desteklenen görüntü dosyası yok.")


def edge_preserving_cleanup(rgba: np.ndarray, strength: int = 0) -> np.ndarray:
    if strength <= 0:
        return rgba.copy()
    rgb = rgba[:, :, :3]
    sigma = max(10, min(100, int(strength) * 10))
    cleaned = cv2.bilateralFilter(rgb, d=5, sigmaColor=sigma, sigmaSpace=5)
    return np.dstack([cleaned, rgba[:, :, 3]])
