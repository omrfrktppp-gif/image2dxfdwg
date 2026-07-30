"""PNG goruntusunden ikili (siyah/beyaz) maske uretimi.

Iki yol:
- Goruntude anlamli alpha (seffaflik) kanali varsa -> alpha esiklemesi.
- Yoksa -> griye cevir + parlaklik esiklemesi (manuel veya Otsu otomatik).

Cikti her zaman uint8 maske: nesne = 255, arka plan = 0.
"""

from __future__ import annotations

import cv2
import numpy as np

# Hat algilama modlari
MODE_AUTO = "auto"
MODE_ALPHA = "alpha"
MODE_THRESHOLD = "threshold"


def has_meaningful_alpha(rgba: np.ndarray) -> bool:
    """RGBA goruntude gercek seffaflik var mi? (tamamen opak ise alpha anlamsiz)"""
    if rgba.ndim != 3 or rgba.shape[2] < 4:
        return False
    alpha = rgba[:, :, 3]
    return bool(alpha.min() < 250)  # en az bir miktar seffaf piksel


def build_mask(
    rgba: np.ndarray,
    mode: str = MODE_AUTO,
    threshold: int = 128,
    invert: bool = False,
    morph: int = 0,
) -> np.ndarray:
    """Goruntuden ikili maske uret.

    Args:
        rgba: HxWx4 (veya HxWx3) uint8 dizi.
        mode: MODE_AUTO / MODE_ALPHA / MODE_THRESHOLD.
        threshold: 0-255 parlaklik/alpha esigi (Otsu disinda).
        invert: nesne/arka plan rollerini ters cevir.
        morph: >0 ise NxN cekirdek ile open+close (kucuk gurultu temizligi).

    Returns:
        HxW uint8 maske (255 = nesne, 0 = arka plan).
    """
    use_alpha = mode == MODE_ALPHA or (mode == MODE_AUTO and has_meaningful_alpha(rgba))

    if use_alpha and rgba.shape[2] >= 4:
        channel = rgba[:, :, 3]
        _, mask = cv2.threshold(channel, threshold, 255, cv2.THRESH_BINARY)
    else:
        rgb = rgba[:, :, :3]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if threshold <= 0:
            # Otomatik esik (Otsu)
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        # Parlaklik esiginde genelde nesne KOYU, arka plan ACIK olur -> ters cevir
        if not use_alpha and not invert:
            mask = cv2.bitwise_not(mask)

    if invert:
        mask = cv2.bitwise_not(mask)

    if morph and morph > 0:
        kernel = np.ones((morph, morph), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask
