"""Windows/Tk dosya bırakma verisini güvenli biçimde ayrıştırır."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

from .imaging import SUPPORTED_EXTENSIONS


def split_drop_data(data: str, splitlist: Callable[[str], Iterable[str]]) -> list[Path]:
    """Tkdnd'nin boşluklu `{C:/.../...}` listesini gerçek Path'lere çevirir."""
    if not data:
        return []
    try:
        values = splitlist(data)
    except (ValueError, TypeError):
        values = [data]
    result: list[Path] = []
    seen: set[str] = set()
    for raw in values:
        value = str(raw).strip().strip('"')
        if value.startswith("{") and value.endswith("}"):
            value = value[1:-1]
        path = Path(value)
        key = str(path).casefold()
        if value and key not in seen:
            seen.add(key)
            result.append(path)
    return result


def supported_files(paths: Iterable[Path]) -> list[Path]:
    """Yalnız var olan, desteklenen raster dosyalarını bırakma sırasıyla döndürür."""
    return [
        path for path in paths
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
