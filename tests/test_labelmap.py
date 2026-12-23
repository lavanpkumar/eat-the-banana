"""T-106: manifest-driven label mapping. The direct test of C-01."""

from __future__ import annotations

import json

import pytest

from inference.labelmap import apply_temperature, decide
from registry.manifest import Manifest, Verdict
from tests.conftest import BASE_MANIFEST


def manifest_with(**changes) -> Manifest:
    payload = json.loads(json.dumps(BASE_MANIFEST))
    payload.update(changes)
    return Manifest.model_validate(payload)


def test_reordered_vocab_still_maps_correctly():
    """C-01: `app.py` zipped labels positionally, so a vocab that sorts the
    other way round would have inverted every verdict. Keyed on the vocab
    string, order is irrelevant."""
    forward = manifest_with()
    reversed_labels = manifest_with(labels=list(reversed(BASE_MANIFEST["labels"])))

    probs = {"rottenbanana": 0.93, "freshbanana": 0.07}
    a = decide(forward, probs, "Banana")
    b = decide(reversed_labels, probs, "Banana")

    assert a.verdict is Verdict.DO_NOT_EAT
    assert b.verdict is Verdict.DO_NOT_EAT
    assert a.label == b.label == "ROTTEN"


def test_three_class_ripeness_model_maps():
    """P4: a different question with a different class count needs no new code."""
    manifest = manifest_with(
        model_id="banana-ripeness",
        question="RIPENESS",
        labels=[
            {"vocab": "overripe", "label": "OVERRIPE", "verdict": "CAUTION", "display": "Very ripe"},
            {"vocab": "ripe", "label": "RIPE", "verdict": "EAT", "display": "Ripe"},
            {"vocab": "unripe", "label": "UNRIPE", "verdict": "CAUTION", "display": "Not ready"},
        ],
    )
    decision = decide(manifest, {"overripe": 0.1, "ripe": 0.85, "unripe": 0.05}, "Banana")
    assert decision.question == "RIPENESS"
    assert decision.label == "RIPE"
    assert decision.verdict is Verdict.EAT


def test_unmapped_class_fails_loudly():
    with pytest.raises(KeyError):
        decide(manifest_with(), {"freshbanana": 0.5, "shoe": 0.5}, "Banana")


def test_abstains_below_threshold():
    """FR-09 / P2: abstention is a designed result, not an error."""
    decision = decide(manifest_with(), {"freshbanana": 0.6, "rottenbanana": 0.4}, "Banana")
    assert decision.abstained is True
    assert decision.verdict is Verdict.UNCERTAIN
    assert decision.label is None
    assert decision.abstain_reason == "LOW_CONFIDENCE"
    assert "lighting" in decision.guidance


def test_do_not_eat_suppresses_confidence():
    """FR-04 / P1: never hand the user a number to bargain against."""
    decision = decide(manifest_with(), {"freshbanana": 0.02, "rottenbanana": 0.98}, "Banana")
    assert decision.verdict is Verdict.DO_NOT_EAT
    assert decision.suppress_confidence is True

    eat = decide(manifest_with(), {"freshbanana": 0.98, "rottenbanana": 0.02}, "Banana")
    assert eat.suppress_confidence is False


def test_advisory_always_present():
    """P3: the app advises, the human decides."""
    for probs in ({"freshbanana": 0.99, "rottenbanana": 0.01}, {"freshbanana": 0.5, "rottenbanana": 0.5}):
        assert "senses" in decide(manifest_with(), probs, "Banana").advisory


def test_temperature_softens_confidence():
    """R-05: T > 1 flattens an overconfident distribution."""
    probs = {"freshbanana": 0.99, "rottenbanana": 0.01}
    softened = apply_temperature(probs, 2.5)
    assert softened["freshbanana"] < probs["freshbanana"]
    assert abs(sum(softened.values()) - 1.0) < 1e-9
    assert apply_temperature(probs, None) == probs


def test_calibration_can_flip_a_result_into_abstention():
    """The reason order matters: calibrate, then threshold."""
    raw = {"freshbanana": 0.80, "rottenbanana": 0.20}
    assert decide(manifest_with(), raw, "Banana").abstained is False

    calibrated = manifest_with(calibration={"temperature": 3.0})
    assert decide(calibrated, raw, "Banana").abstained is True
