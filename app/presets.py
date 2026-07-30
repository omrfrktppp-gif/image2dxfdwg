"""Kullanıcı dostu görüntü işleme presetleri."""
PRESETS = {
    "Şeffaf logo": dict(background_tolerance=8.0, color_count=1, denoise=0),
    "Beyaz arka plan": dict(background_tolerance=15.0, color_count=2, denoise=1),
    "JPEG / WebP logo": dict(background_tolerance=24.0, color_count=4, denoise=3),
    "Çok renkli logo": dict(background_tolerance=18.0, color_count=8, denoise=1),
    "Posterize": dict(background_tolerance=20.0, color_count=12, denoise=2),
    "Lazer kesim": dict(background_tolerance=18.0, color_count=1, denoise=2),
    "Gravür": dict(background_tolerance=22.0, color_count=4, denoise=2),
}
