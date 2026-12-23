"""FR-05 / FR-06: the gates in front of the classifier."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFilter

from api.taxonomy import ErrorCode
from inference.gates import QualityGate, QualityThresholds, laplacian_variance


def checkerboard(size=(640, 480)) -> Image.Image:
    image = Image.new("RGB", size, (128, 128, 128))
    draw = ImageDraw.Draw(image)
    for x in range(0, size[0], 20):
        draw.rectangle([x, 0, x + 10, size[1]], fill=(240, 220, 30))
    return image


def test_blur_score_separates_sharp_from_blurred():
    sharp = checkerboard()
    blurred = sharp.filter(ImageFilter.GaussianBlur(radius=8))
    import numpy as np

    sharp_score = laplacian_variance(np.asarray(sharp.convert("L"), dtype=float))
    blur_score = laplacian_variance(np.asarray(blurred.convert("L"), dtype=float))
    assert blur_score < sharp_score / 5


def test_resolution_always_enforced_even_when_permissive():
    """Below the model's own input size there is nothing to recover."""
    gate = QualityGate(enforce=False)
    result = gate.check(checkerboard((100, 100)))
    assert result.outcome == "REJECT"
    assert result.code is ErrorCode.IMAGE_TOO_SMALL
    assert "px" in result.detail


def test_permissive_mode_records_but_does_not_reject():
    """T-505 / R-11: gates ship permissive and tighten with evidence."""
    gate = QualityGate(enforce=False)
    blurred = checkerboard().filter(ImageFilter.GaussianBlur(radius=12))
    result = gate.check(blurred)
    assert result.outcome == "PASS"
    assert result.enforced is False
    assert result.code is ErrorCode.IMAGE_BLURRY
    assert result.detail.startswith("would reject")
    assert "blur_laplacian_var" in result.scores


def test_enforcing_mode_rejects_blur_with_an_actionable_code():
    gate = QualityGate(enforce=True)
    blurred = checkerboard().filter(ImageFilter.GaussianBlur(radius=12))
    result = gate.check(blurred)
    assert result.outcome == "REJECT"
    assert result.code is ErrorCode.IMAGE_BLURRY


def test_underexposed_image_rejected_when_enforcing():
    gate = QualityGate(enforce=True)
    dark = Image.new("RGB", (640, 480), (4, 4, 4))
    result = gate.check(dark)
    assert result.outcome == "REJECT"
    assert result.code is ErrorCode.IMAGE_BAD_EXPOSURE


def test_overexposed_image_rejected_when_enforcing():
    gate = QualityGate(enforce=True)
    blown = Image.new("RGB", (640, 480), (253, 253, 253))
    result = gate.check(blown)
    assert result.outcome == "REJECT"
    assert result.code is ErrorCode.IMAGE_BAD_EXPOSURE


def test_scores_are_always_recorded_for_threshold_tuning():
    """FR-05: the computed scores are retained whatever the outcome (T-505)."""
    result = QualityGate().check(checkerboard())
    for key in ("width", "height", "blur_laplacian_var", "mean_luminance"):
        assert key in result.scores


def test_thresholds_are_configurable_not_hardcoded():
    strict = QualityGate(QualityThresholds(blur_below=10**9), enforce=True)
    assert strict.check(checkerboard()).code is ErrorCode.IMAGE_BLURRY


def test_produce_gate_skips_when_manifest_has_no_allowlist():
    from inference.gates import ProduceGate

    result = ProduceGate().check(checkerboard(), [], 0.1)
    assert result.outcome == "SKIP"
    assert "allowlist" in result.detail
