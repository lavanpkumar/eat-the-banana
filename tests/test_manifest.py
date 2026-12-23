"""T-101: manifest schema and the P5 runtime invariant."""

from __future__ import annotations

import json

import pytest

from registry.manifest import EvalStatus, Manifest, validate_file
from tests.conftest import BASE_MANIFEST, evaluated


def test_valid_manifest_loads():
    manifest = Manifest.model_validate(BASE_MANIFEST)
    assert manifest.key == "banana-spoilage@0.1.0"
    assert manifest.evaluation.status is EvalStatus.UNEVALUATED
    assert manifest.serving.enabled is False


def test_serving_requires_evaluation():
    """P5 as a schema rule: an unevaluated model cannot be marked servable."""
    payload = json.loads(json.dumps(BASE_MANIFEST))
    payload["serving"] = {"enabled": True}
    with pytest.raises(ValueError, match="requires evaluation.status=EVALUATED"):
        Manifest.model_validate(payload)


def test_evaluated_status_requires_numbers():
    payload = json.loads(json.dumps(BASE_MANIFEST))
    payload["evaluation"] = {"status": "EVALUATED"}
    with pytest.raises(ValueError, match="requires"):
        Manifest.model_validate(payload)


def test_duplicate_vocab_rejected():
    payload = json.loads(json.dumps(BASE_MANIFEST))
    payload["labels"][1]["vocab"] = "freshbanana"
    with pytest.raises(ValueError, match="unique"):
        Manifest.model_validate(payload)


def test_unmapped_vocab_raises_rather_than_guessing():
    manifest = Manifest.model_validate(BASE_MANIFEST)
    with pytest.raises(KeyError):
        manifest.label_for("overripebanana")


def test_validator_reports_field_level_errors(tmp_path):
    bad = json.loads(json.dumps(BASE_MANIFEST))
    bad["artifact"]["sha256"] = "not-a-hash"
    del bad["thresholds"]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))

    manifest, errors = validate_file(path)
    assert manifest is None
    joined = " ".join(errors)
    assert "artifact.sha256" in joined
    assert "thresholds" in joined


def test_evaluated_fixture_is_servable():
    manifest = Manifest.model_validate(evaluated(BASE_MANIFEST))
    assert manifest.serving.enabled
    assert manifest.evaluation.rotten_recall == 0.96


def test_shipped_banana_manifest_is_valid_and_held_back():
    """The real manifest must exist, validate, and start life behind the gate."""
    manifest, errors = validate_file("registry/manifests/banana-spoilage-0.1.0.json")
    assert errors == []
    assert manifest is not None
    assert manifest.evaluation.status is EvalStatus.UNEVALUATED
    assert manifest.serving.enabled is False
