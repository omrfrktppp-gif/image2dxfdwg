"""Katmanlı üretim belgesini fiziksel ölçülü SVG olarak yazar."""
from __future__ import annotations

from pathlib import Path

# This module uses the stdlib XML API only to construct SVG; parsing uses defusedxml.
from xml.etree import ElementTree as ET  # nosec B405

import numpy as np
from defusedxml import ElementTree as SafeET

from .model import ArcSegment, BezierSegment, Document, Layer, LineSegment

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)

def _path_data(points: np.ndarray, height: float, closed: bool) -> str:
    if not len(points):
        return ""
    pts = [(float(x), height - float(y)) for x, y in points]
    commands = [f"M {pts[0][0]:.5f} {pts[0][1]:.5f}"]
    commands += [f"L {x:.5f} {y:.5f}" for x, y in pts[1:]]
    if closed:
        commands.append("Z")
    return " ".join(commands)

def _segment_path(path, height: float) -> str:
    if not path.segments:
        return _path_data(path.points, height, path.closed)
    first = path.segments[0]
    start = first.start if hasattr(first, "start") else tuple(path.points[0])
    commands = [f"M {start[0]:.5f} {height-start[1]:.5f}"]
    for segment in path.segments:
        if isinstance(segment, LineSegment):
            commands.append(f"L {segment.end[0]:.5f} {height-segment.end[1]:.5f}")
        elif isinstance(segment, BezierSegment):
            commands.append(
                f"C {segment.control1[0]:.5f} {height-segment.control1[1]:.5f} "
                f"{segment.control2[0]:.5f} {height-segment.control2[1]:.5f} "
                f"{segment.end[0]:.5f} {height-segment.end[1]:.5f}")
        elif isinstance(segment, ArcSegment):
            end = segment.end
            raw_span = segment.end_angle-segment.start_angle
            span = abs(raw_span)
            if abs(raw_span) >= 359.999:
                midpoint = (segment.center[0]-segment.radius, segment.center[1])
                commands.append(
                    f"A {segment.radius:.5f} {segment.radius:.5f} 0 1 0 "
                    f"{midpoint[0]:.5f} {height-midpoint[1]:.5f}")
                commands.append(
                    f"A {segment.radius:.5f} {segment.radius:.5f} 0 1 0 "
                    f"{end[0]:.5f} {height-end[1]:.5f}")
                continue
            large = 1 if span > 180 else 0
            sweep = 0 if raw_span >= 0 else 1
            commands.append(
                f"A {segment.radius:.5f} {segment.radius:.5f} 0 {large} {sweep} "
                f"{end[0]:.5f} {height-end[1]:.5f}")
        else:
            return _path_data(path.points, height, path.closed)
    if path.closed:
        commands.append("Z")
    return " ".join(commands)

def _append_layer(root: ET.Element, document: Document, layer: Layer) -> None:
    color = "#{:02x}{:02x}{:02x}".format(*layer.color)
    group = ET.SubElement(root, f"{{{SVG_NS}}}g", {
        "id": layer.name, "data-operation": layer.operation.value,
        "fill": color if layer.operation.value == "cut" else "none",
        "stroke": color, "stroke-width": "0.1", "fill-rule": "evenodd",
    })
    for region in layer.regions:
        data = " ".join(_segment_path(p, document.height_mm)
                        for p in region.paths if len(p.points))
        if data:
            ET.SubElement(group, f"{{{SVG_NS}}}path",
                          {"d": data, "data-region": str(region.id)})

def write_svg(document: Document, path: str | Path, separate: bool = False) -> list[Path]:
    destination = Path(path)
    layers = document.visible_layers()
    batches = [[layer] for layer in layers] if separate else [layers]
    outputs = []
    for selected in batches:
        suffix = ("_" + "".join(c if c.isalnum() or c in "-_" else "_"
                                for c in selected[0].name)) if separate else ""
        target = destination.with_name(destination.stem + suffix).with_suffix(".svg")
        root = ET.Element(f"{{{SVG_NS}}}svg", {
            "width": f"{document.width_mm:.5f}mm",
            "height": f"{document.height_mm:.5f}mm",
            "viewBox": f"0 0 {document.width_mm:.5f} {document.height_mm:.5f}",
            "version": "1.1",
        })
        for layer in selected:
            _append_layer(root, document, layer)
        ET.ElementTree(root).write(target, encoding="utf-8", xml_declaration=True)
        outputs.append(target)
    return outputs

def inspect_svg(path: str | Path) -> dict[str, object]:
    root = SafeET.parse(path).getroot()
    viewbox = [float(v) for v in root.attrib["viewBox"].split()]
    return {"width": viewbox[2], "height": viewbox[3],
            "paths": len(root.findall(f".//{{{SVG_NS}}}path")),
            "layers": len(root.findall(f".//{{{SVG_NS}}}g"))}
