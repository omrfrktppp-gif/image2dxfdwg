"""Eski dosya-tabanlı VTracer API'sini güvenli CLI sürecine yönlendirir."""
from __future__ import annotations

# The executable path is resolved from our own bundle and shell mode is never used.
import subprocess  # nosec B404
from pathlib import Path

from .smart_vectorizer import executable_path


def available() -> bool:
    return executable_path().is_file()

def vectorize(input_path: str, output_path: str, *, color: bool = True,
              color_precision: int = 6, filter_speckle: int = 4) -> Path:
    exe = executable_path()
    if not exe.is_file():
        raise RuntimeError("VTracer çalıştırıcısı bulunamadı.")
    completed = subprocess.run(  # nosec B603
        [
            str(exe), str(input_path), str(output_path),
            "--colormode", "color" if color else "bw",
            "--mode", "spline",
            "--color-precision", str(color_precision),
            "--filter-speckle", str(filter_speckle),
            "--hierarchical", "stacked",
            "--optimize", "1",
        ],
        capture_output=True, text=True, timeout=120,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip() or "VTracer çalışmadı.")
    return Path(output_path)
