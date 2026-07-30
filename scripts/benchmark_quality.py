"""Örnek rasterları çok çözünürlükte işleyip kararlılık raporu basar."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import document_pipeline as dp
from app import quality


def resize_rgba(image: np.ndarray, longest: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = longest / max(h, w)
    size = (max(2, round(w*scale)), max(2, round(h*scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+")
    parser.add_argument("--sizes", default="128,256,512")
    args = parser.parse_args()
    sizes = [int(value) for value in args.sizes.split(",")]
    settings = dp.DocumentSettings(target_mm=100, color_count=4, fit_tol=0.2)
    for filename in args.images:
        source = np.asarray(Image.open(filename).convert("RGBA"))
        docs = [(size, dp.process_document(resize_rgba(source, size), settings))
                for size in sizes]
        reference_size, reference = docs[-1]
        print(f"\n{Path(filename).name} (referans {reference_size}px)")
        for size, document in docs:
            metrics = quality.compare_documents(document, reference)
            print(f"  {size:4d}px max={metrics.max_deviation_mm:7.3f}mm "
                  f"mean={metrics.mean_deviation_mm:7.3f}mm "
                  f"path={metrics.path_count:3d} segment={metrics.segment_count:4d}")

if __name__ == "__main__":
    main()
