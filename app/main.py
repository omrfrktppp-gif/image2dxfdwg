"""Uygulama girisi: arayuzu baslatir.

Calistirma (gelistirme):  python -m app.main
Paketleme hedefi (.exe):  pyinstaller --onefile --windowed app/main.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path


def _self_test(destination: str | None = None) -> int:
    """Paket içindeki native motor ve DXF yazıcısını uçtan uca doğrular."""
    import cv2
    import numpy as np

    from app.document_pipeline import DocumentSettings, process_document
    from app.dxf_writer import inspect_dxf, write_document_dxf

    image = np.full((100, 320, 4), 255, np.uint8)
    cv2.putText(
        image, "CAD", (8, 75), cv2.FONT_HERSHEY_DUPLEX, 2.2,
        (20, 70, 190, 255), 4, cv2.LINE_AA)
    requested_tolerance = 0.25
    document = process_document(
        image, DocumentSettings(
            target_mm=120, color_count=2, min_area=3, fit_tol=requested_tolerance,
            detail_sensitivity=75, engine="smart-logo"))
    with tempfile.TemporaryDirectory(prefix="image2dxf-selftest-") as directory:
        target = Path(directory) / "selftest.dxf"
        write_document_dxf(document, target)
        info = inspect_dxf(target)
    measured_deviation = float(
        document.metadata.get("max_fit_deviation_mm", float("inf")))
    allowed_deviation = max(
        requested_tolerance,
        float(document.metadata.get("raster_resolution_mm", 0.0)) * 0.8,
    ) * 1.09
    tolerance_ok = measured_deviation <= allowed_deviation
    payload = {
        "ok": bool(document.layers and info["entities"] > 0 and tolerance_ok),
        "engine": document.metadata.get("engine"),
        "layers": len(document.layers),
        "entities": info["entities"],
        "max_deviation_mm": measured_deviation,
        "allowed_deviation_mm": allowed_deviation,
        "tolerance_ok": tolerance_ok,
    }
    if destination:
        Path(destination).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if payload["ok"] else 2

if __name__ == "__main__":
    if "--self-test" in sys.argv:
        index = sys.argv.index("--self-test")
        output = sys.argv[index+1] if index+1 < len(sys.argv) else None
        os._exit(_self_test(output))
    from app.ui import main
    main()
