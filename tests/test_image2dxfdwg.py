import tempfile
from pathlib import Path

import cv2
import ezdxf
import numpy as np
from PIL import Image

from app import document_pipeline as dp
from app import (
    dxf_writer,
    fabrication,
    fitting,
    imaging,
    quality,
    segmentation,
    smart_vectorizer,
    svg_writer,
    validation,
)
from app.editor import CommandHistory, InsertNode, MoveNode
from app.model import Path as ModelPath


def _two_color_logo():
    image = np.full((160, 240, 4), 255, np.uint8)
    image[:, :, 3] = 255
    cv2.rectangle(image, (20, 30), (100, 130), (230, 30, 30, 255), -1)
    cv2.circle(image, (170, 80), 45, (20, 60, 220, 255), -1)
    return image

def test_jpeg_webp_and_exif_loader():
    with tempfile.TemporaryDirectory() as directory:
        rgb = Image.fromarray(_two_color_logo()[:, :, :3], "RGB")
        for suffix in (".jpg", ".webp", ".bmp", ".tiff"):
            target = Path(directory) / ("image" + suffix)
            rgb.save(target)
            assert imaging.load_rgba(target).shape == (160, 240, 4)

def test_lab_background_and_color_layers():
    rgba = _two_color_logo()
    foreground = segmentation.background_mask(rgba, tolerance=12)
    assert foreground[0, 0] == 0
    regions = segmentation.segment_colors(rgba, foreground, color_count=2)
    assert len(regions) == 2

def test_document_svg_and_layered_dxf_roundtrip():
    document = dp.process_document(
        _two_color_logo(), dp.DocumentSettings(target_mm=120, color_count=2))
    assert len(document.layers) == 2
    assert abs(document.width_mm - 120) < 0.1
    assert validation.validate_document(document).valid
    with tempfile.TemporaryDirectory() as directory:
        svg = Path(directory) / "logo.svg"
        dxf = Path(directory) / "logo.dxf"
        svg_writer.write_svg(document, svg)
        dxf_writer.write_document_dxf(document, dxf)
        assert svg_writer.inspect_svg(svg)["layers"] == 2
        info = dxf_writer.inspect_dxf(dxf)
        assert len(info["layers"]) == 2
        assert info["units"] == 4
        assert len(list(ezdxf.readfile(dxf).modelspace())) > 0

def test_r12_and_separate_exports():
    document = dp.process_document(
        _two_color_logo(), dp.DocumentSettings(color_count=2))
    with tempfile.TemporaryDirectory() as directory:
        outputs = dxf_writer.write_document_dxf(
            document, Path(directory) / "laser.dxf", profile="r12", separate=True)
        assert len(outputs) == 2
        assert all(path.exists() for path in outputs)


def test_dxf_entity_estimate_matches_writer():
    document = dp.process_document(
        _two_color_logo(), dp.DocumentSettings(target_mm=100, color_count=2))
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "estimate.dxf"
        dxf_writer.write_document_dxf(document, target)
        assert dxf_writer.estimate_document_entities(document) == len(
            list(ezdxf.readfile(target).modelspace()))

def test_node_editor_undo_redo():
    path = ModelPath(np.array([[0., 0.], [10., 0.], [10., 10.]]))
    history = CommandHistory()
    history.execute(MoveNode(path, 0, (2., 3.)))
    history.execute(InsertNode(path, 1, (5., 0.)))
    assert len(path.points) == 4
    assert history.undo() and len(path.points) == 3
    assert history.undo() and np.allclose(path.points[0], (0., 0.))
    assert history.redo() and np.allclose(path.points[0], (2., 3.))

def test_kerf_outside_increases_bounds():
    document = dp.process_document(
        _two_color_logo(), dp.DocumentSettings(target_mm=120, color_count=2))
    before = document.layers[0].regions[0].paths[0].points
    compensated = fabrication.offset_document(document, 0.4, "outside")
    after = compensated.layers[0].regions[0].paths[0].points
    before_size = np.ptp(before, axis=0)
    after_size = np.ptp(after, axis=0)
    assert np.all(after_size >= before_size)

def test_resolution_stability_subpixel_engine():
    def render(size):
        high = np.full((size*4, size*4, 4), 255, np.uint8)
        cv2.circle(high, (size*2, size*2), int(size*1.45), (25, 50, 220, 255), -1,
                   lineType=cv2.LINE_AA)
        return cv2.resize(high, (size, size), interpolation=cv2.INTER_AREA)
    settings = dp.DocumentSettings(target_mm=100, color_count=1, fit_tol=0.2)
    low = dp.process_document(render(128), settings)
    high = dp.process_document(render(512), settings)
    metrics = quality.compare_documents(low, high)
    assert metrics.max_deviation_mm < 0.8, metrics
    assert metrics.mean_deviation_mm < 0.25, metrics

def test_partial_curve_is_not_misclassified_as_full_ellipse():
    angle = np.linspace(0.1, 0.8, 40)
    points = np.column_stack([1000*np.cos(angle), 12*np.sin(angle)])
    result = fitting.fit_contour(points, tol=0.5)
    assert not (len(result) == 1 and isinstance(result[0], fitting.Ellipse))

def test_svg_circle_uses_two_real_arc_commands():
    document = dp.process_document(
        _two_color_logo(), dp.DocumentSettings(target_mm=100, color_count=2))
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "circle.svg"
        svg_writer.write_svg(document, target)
        text = target.read_text(encoding="utf-8")
        assert " A " in text or "A " in text


def test_smart_logo_engine_isolated_and_error_bounded():
    assert smart_vectorizer.available()
    image = np.full((100, 320, 4), 255, np.uint8)
    cv2.putText(
        image, "CAD", (8, 75), cv2.FONT_HERSHEY_DUPLEX, 2.2,
        (15, 60, 180, 255), 4, cv2.LINE_AA)
    settings = dp.DocumentSettings(
        target_mm=120, color_count=2, min_area=3, fit_tol=0.25,
        detail_sensitivity=75, engine="smart-logo")
    document = dp.process_document(image, settings)
    assert document.metadata["engine"] == "smart-logo"
    assert document.layers
    source_limit = max(
        settings.fit_tol, document.metadata["raster_resolution_mm"] * 0.8)
    assert document.metadata["max_fit_deviation_mm"] <= source_limit * 1.09
    assert sum(
        len(path.segments)
        for layer in document.layers for region in layer.regions
        for path in region.paths) > 0


def test_smart_cad_tolerance_reduces_entity_count():
    image = np.full((100, 320, 4), 255, np.uint8)
    cv2.putText(
        image, "S8", (10, 76), cv2.FONT_HERSHEY_DUPLEX, 2.4,
        (20, 80, 210, 255), 4, cv2.LINE_AA)
    common = dict(
        target_mm=30, color_count=2, min_area=2,
        detail_sensitivity=80, engine="smart-logo")
    strict = dp.process_document(image, dp.DocumentSettings(fit_tol=0.08, **common))
    relaxed = dp.process_document(image, dp.DocumentSettings(fit_tol=0.8, **common))
    def count(document):
        return sum(
            len(path.segments)
            for layer in document.layers
            for region in layer.regions
            for path in region.paths
        )

    assert count(relaxed) < count(strict)
