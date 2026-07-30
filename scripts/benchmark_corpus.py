"""Gerçek logo corpus'unu işler; görsel ve CAD round-trip raporu üretir."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict
from html import escape
from pathlib import Path

import cv2
import numpy as np
from defusedxml import ElementTree as SafeET
from PIL import Image
from svgpathtools import parse_path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import (  # noqa: E402
    auto_settings,
    cad_validation,
    document_pipeline,
    dxf_writer,
    imaging,
    svg_writer,
    visual_validation,
)


def _safe_name(path: Path) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", path.stem)[:64]


def _rasterize_svg(path: Path, height: int = 512, supersample: int = 4):
    root = SafeET.parse(path).getroot()
    source_width = float(re.sub(r"[^0-9.]", "", root.attrib.get("width", "512")))
    source_height = float(re.sub(r"[^0-9.]", "", root.attrib.get("height", "512")))
    width = max(1, round(height*source_width/source_height))
    high_w, high_h = width*supersample, height*supersample
    canvas = np.full((high_h, high_w, 4), 255, np.uint8)
    scale_x = high_w/source_width
    scale_y = high_h/source_height
    polygons = []
    for node in root.iter():
        if not node.tag.endswith("path") or not node.attrib.get("d"):
            continue
        parsed = parse_path(node.attrib["d"])
        for subpath in parsed.continuous_subpaths():
            count = max(200, min(12000, int(subpath.length()*2)))
            points = np.asarray([
                (subpath.point(i/(count-1)).real*scale_x,
                 subpath.point(i/(count-1)).imag*scale_y)
                for i in range(count)], np.float32)
            polygons.append(np.round(points).astype(np.int32))
    if polygons:
        cv2.fillPoly(canvas, polygons, (0, 0, 0, 255), lineType=cv2.LINE_AA)
    return cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA)


def _load_source(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".svg":
        return _rasterize_svg(path)
    return imaging.load_rgba(path)


def _settings(analysis: auto_settings.AutoAnalysis):
    return document_pipeline.DocumentSettings(
        target_mm=100.0,
        color_count=analysis.color_count,
        background_tolerance=analysis.background_tolerance,
        denoise=analysis.denoise,
        detail_sensitivity=analysis.detail_sensitivity,
        min_area=analysis.min_area,
        fit_tol=analysis.fit_tol,
        include_holes=True,
        engine=analysis.engine,
    )


def _thumbnail(rgba: np.ndarray, target: Path):
    image = Image.fromarray(rgba, "RGBA")
    image.thumbnail((440, 320), Image.Resampling.LANCZOS)
    background = Image.new("RGB", image.size, "white")
    background.paste(image, mask=image.getchannel("A"))
    background.save(target, quality=90)


def run(corpus: Path, output: Path) -> dict[str, object]:
    output.mkdir(parents=True, exist_ok=True)
    images_dir = output / "images"
    files_dir = output / "files"
    images_dir.mkdir(exist_ok=True)
    files_dir.mkdir(exist_ok=True)
    supported = imaging.SUPPORTED_EXTENSIONS | {".svg"}
    sources = sorted(p for p in corpus.iterdir()
                     if p.is_file() and p.suffix.lower() in supported)
    entries = []
    for index, source in enumerate(sources, 1):
        safe = f"{index:02d}_{_safe_name(source)}"
        started = time.perf_counter()
        record: dict[str, object] = {
            "source": source.name, "format": source.suffix.lower()}
        try:
            rgba = _load_source(source)
            analysis = auto_settings.analyze(
                rgba, None if source.suffix.lower() == ".svg" else str(source),
                target_mm=100.0)
            document = document_pipeline.process_document(
                rgba, _settings(analysis))
            if not document.layers:
                raise RuntimeError("İşlem motoru katman üretmedi")
            edge = visual_validation.validate_document_edges(document)
            source_image = images_dir / f"{safe}_source.jpg"
            overlay_image = images_dir / f"{safe}_overlay.png"
            cad_image = images_dir / f"{safe}_cad.png"
            _thumbnail(rgba, source_image)
            Image.fromarray(
                visual_validation.render_overlay(rgba, document, scale=2),
                "RGBA").save(overlay_image)
            dxf_path = files_dir / f"{safe}.dxf"
            svg_path = files_dir / f"{safe}.svg"
            dxf_writer.write_document_dxf(document, dxf_path)
            svg_writer.write_svg(document, svg_path)
            Image.fromarray(
                cad_validation.render_dxf_preview(dxf_path),
                "RGBA").save(cad_image)
            cad = cad_validation.validate_dxf_roundtrip(
                document, dxf_path, analysis.fit_tol)
            paths = sum(
                len(region.paths) for layer in document.layers
                for region in layer.regions)
            segments = sum(
                len(path.segments) for layer in document.layers
                for region in layer.regions for path in region.paths)
            record.update({
                "status": "ok",
                "analysis": asdict(analysis),
                "width_px": int(rgba.shape[1]),
                "height_px": int(rgba.shape[0]),
                "layers": len(document.layers),
                "paths": paths,
                "segments": segments,
                "engine": document.metadata.get("engine"),
                "fit_strategies": document.metadata.get("fit_strategies", {}),
                "visual": edge.to_dict(),
                "cad_roundtrip": cad.to_dict(),
                "source_preview": str(source_image.relative_to(output)),
                "overlay": str(overlay_image.relative_to(output)),
                "cad_preview": str(cad_image.relative_to(output)),
                "dxf": str(dxf_path.relative_to(output)),
                "svg": str(svg_path.relative_to(output)),
            })
        except Exception as exc:
            record.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        record["seconds"] = round(time.perf_counter()-started, 3)
        entries.append(record)
        print(f"[{index}/{len(sources)}] {source.name}: "
              f"{record['status']} ({record['seconds']} s)", flush=True)

    probe = visual_validation.compare_edge_sets(
        [np.asarray([[0.0, 0.0], [100.0, 0.0]])],
        [np.asarray([[0.0, 0.5], [100.0, 0.5]])],
        sample_step_px=0.05).to_dict()
    result = {
        "schema": 1,
        "corpus": str(corpus),
        "files": len(entries),
        "successful": sum(item["status"] == "ok" for item in entries),
        "half_pixel_probe": probe,
        "entries": entries,
    }
    (output / "report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_html(result, output / "index.html")
    return result


def _write_html(report: dict[str, object], target: Path):
    cards = []
    for item in report["entries"]:
        if item["status"] != "ok":
            cards.append(
                f"<article><h2>{escape(item['source'])}</h2>"
                f"<p class='error'>{escape(item['error'])}</p></article>")
            continue
        visual, cad, analysis = (
            item["visual"], item["cad_roundtrip"], item["analysis"])
        badge = "pass" if cad["passed"] else "fail"
        cards.append(f"""
<article>
  <h2>{escape(item["source"])} <span class="{badge}">{badge.upper()}</span></h2>
  <div class="images">
    <figure><img src="{escape(item["source_preview"])}"><figcaption>Kaynak</figcaption></figure>
    <figure><img src="{escape(item["overlay"])}"><figcaption>Kırmızı: ham sınır · Mavi: CAD</figcaption></figure>
    <figure><img src="{escape(item["cad_preview"])}"><figcaption>Yazılmış DXF yeniden okunarak çizildi</figcaption></figure>
  </div>
  <p>{escape(analysis["summary"])} · {item["width_px"]}×{item["height_px"]} px ·
     {item["layers"]} katman · {item["paths"]} yol · {item["segments"]} segment</p>
  <table><tr><th>Görsel p95</th><th>Görsel maks.</th><th>DXF p95</th>
  <th>DXF maks.</th><th>BBox farkı</th><th>Süre</th></tr>
  <tr><td>{visual["p95_px"]:.3f} px</td><td>{visual["max_px"]:.3f} px</td>
  <td>{cad["p95_deviation_mm"]:.5f} mm</td><td>{cad["max_deviation_mm"]:.5f} mm</td>
  <td>{cad["bbox_delta_mm"]:.5f} mm</td><td>{item["seconds"]:.2f} sn</td></tr></table>
  <p><a href="{escape(item["dxf"])}">DXF</a> ·
     <a href="{escape(item["svg"])}">SVG</a></p>
</article>""")
    probe = report["half_pixel_probe"]
    target.write_text(f"""<!doctype html>
<meta charset="utf-8"><title>Image2DXFDWG Benchy Raporu</title>
<style>
body{{font:15px system-ui;background:#111827;color:#e5e7eb;max-width:1180px;margin:auto;padding:24px}}
article{{background:#1f2937;border:1px solid #374151;border-radius:14px;padding:18px;margin:18px 0}}
.images{{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}} img{{max-width:100%;max-height:380px;background:white}}
figure{{margin:0}} figcaption{{color:#9ca3af}} table{{border-collapse:collapse;width:100%}}
th,td{{padding:7px;border:1px solid #4b5563;text-align:left}} a{{color:#67e8f9}}
.pass{{color:#4ade80}} .fail,.error{{color:#f87171}}
</style>
<h1>Image2DXFDWG gerçek logo kalite raporu</h1>
<p>{report["successful"]}/{report["files"]} örnek işlendi. 0,5 px duyarlılık probu:
p50={probe["p50_px"]:.3f}px, p95={probe["p95_px"]:.3f}px.</p>
{''.join(cards)}""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--corpus", type=Path,
        default=ROOT / "corpus",
        help="Test görsellerinin dizini (varsayılan: repo/corpus).")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "benchmark-results" / "benchy-latest")
    args = parser.parse_args()
    report = run(args.corpus, args.output)
    print(f"Rapor: {args.output / 'index.html'}")
    if report["successful"] != report["files"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
