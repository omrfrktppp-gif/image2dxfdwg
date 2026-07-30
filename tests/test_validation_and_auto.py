import tempfile
from pathlib import Path

import cv2
import numpy as np

from app import auto_settings, cad_validation, document_pipeline, dxf_writer
from app.visual_validation import compare_edge_sets


def _logo():
    image = np.full((180, 260, 4), 255, np.uint8)
    cv2.rectangle(image, (20, 25), (110, 155), (20, 20, 20, 255), -1)
    cv2.circle(image, (185, 90), 55, (20, 80, 220, 255), -1,
               lineType=cv2.LINE_AA)
    return image


def test_half_pixel_visual_metric_is_actually_sensitive():
    reference = [np.asarray([[0.0, 0.0], [100.0, 0.0]])]
    shifted = [np.asarray([[0.0, 0.5], [100.0, 0.5]])]
    metrics = compare_edge_sets(reference, shifted, sample_step_px=0.05)
    assert abs(metrics.p50_px-0.5) < 0.015
    assert abs(metrics.p95_px-0.5) < 0.015
    assert metrics.within_half_pixel > 0.99


def test_automatic_analysis_is_deterministic_and_physical():
    first = auto_settings.analyze(_logo(), "logo.jpg", target_mm=120)
    second = auto_settings.analyze(_logo(), "logo.jpg", target_mm=120)
    assert first == second
    assert 0.03 <= first.fit_tol <= 0.35
    assert 1 <= first.color_count <= 10
    assert first.engine in {"technical-cad", "smart-logo"}


def test_jpeg_antialias_shades_do_not_become_extra_logo_colors():
    image = _logo()
    blurred = cv2.GaussianBlur(image[:, :, :3], (3, 3), 0.65)
    ok, encoded = cv2.imencode(
        ".jpg", cv2.cvtColor(blurred, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 78])
    assert ok
    decoded = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR),
                           cv2.COLOR_BGR2RGBA)
    analysis = auto_settings.analyze(decoded, "logo.jpg", target_mm=100)
    assert analysis.color_count == 2
    assert analysis.engine == "smart-logo"
    assert analysis.min_area >= 2


def test_dark_jpeg_chroma_noise_does_not_create_spot_layer():
    image = np.full((220, 320, 3), 255, np.uint8)
    cv2.ellipse(image, (160, 110), (125, 72), 0, 0, 360, (24, 24, 29), 22,
                lineType=cv2.LINE_AA)
    ok, encoded = cv2.imencode(
        ".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 58])
    assert ok
    decoded = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR),
                           cv2.COLOR_BGR2RGBA)
    analysis = auto_settings.analyze(decoded, "black-logo.jpg")
    assert analysis.color_count == 1
    assert analysis.engine == "smart-logo"


def test_written_cad_is_geometrically_verified_after_readback():
    document = document_pipeline.process_document(
        _logo(), document_pipeline.DocumentSettings(
            target_mm=100, color_count=2, fit_tol=0.16,
            engine="technical-cad"))
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "roundtrip.dxf"
        dxf_writer.write_document_dxf(document, target)
        result = cad_validation.validate_dxf_roundtrip(
            document, target, tolerance_mm=0.16)
    assert result.entity_count > 0
    assert result.dangling_endpoints == 0, result
    assert result.p95_deviation_mm <= 0.056, result
    assert result.max_deviation_mm <= 0.16, result
    assert result.bbox_delta_mm <= 0.16, result
    assert result.passed, result


def test_written_dxf_can_be_rendered_as_cad_only_preview():
    document = document_pipeline.process_document(
        _logo(), document_pipeline.DocumentSettings(
            target_mm=100, color_count=2, fit_tol=0.16,
            engine="technical-cad"))
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "preview.dxf"
        dxf_writer.write_document_dxf(document, target)
        preview = cad_validation.render_dxf_preview(target, max_side=600)
    assert preview.ndim == 3 and preview.shape[2] == 4
    assert min(preview.shape[:2]) >= 160
    assert np.count_nonzero(preview[:, :, :3] < 100) > 100
