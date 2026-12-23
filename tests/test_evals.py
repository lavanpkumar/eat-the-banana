"""M2 tooling: metrics, calibration, threshold sweep, and the promotion gate."""

from __future__ import annotations

import json
import math

import pytest

from evals.calibrate import calibrate_and_sweep, choose_operating_point, fit_temperature, sweep
from evals.metrics import evaluate, expected_calibration_error
from evals.promote import PromotionRefused, promote
from registry.manifest import EvalStatus, Manifest
from tests.conftest import BASE_MANIFEST


def prediction(truth: str, rotten_prob: float) -> dict:
    return {
        "truth": truth,
        "probs": {"freshbanana": 1 - rotten_prob, "rottenbanana": rotten_prob},
    }


# --- metrics --------------------------------------------------------------


def test_headline_recall_is_reported_on_the_unsafe_class():
    """NFR-08: accuracy is the wrong headline. A model that is right most of the
    time but misses rotten fruit is the worse product."""
    rows = [prediction("rottenbanana", 0.9) for _ in range(8)]
    rows += [prediction("rottenbanana", 0.2) for _ in range(2)]  # two misses
    rows += [prediction("freshbanana", 0.1) for _ in range(90)]

    metrics = evaluate(
        [r["truth"] for r in rows],
        [r["probs"] for r in rows],
        ["freshbanana", "rottenbanana"],
        headline_class="rottenbanana",
    )
    assert metrics.accuracy == 0.98
    assert metrics.headline_recall == pytest.approx(0.8)
    assert metrics.confusion["rottenbanana"]["freshbanana"] == 2


def test_ece_detects_overconfidence():
    """A model that says 0.99 and is right 60% of the time is badly calibrated,
    and the number must say so (R-05)."""
    rows = [prediction("rottenbanana", 0.99) for _ in range(6)]
    rows += [prediction("freshbanana", 0.99) for _ in range(4)]  # confidently wrong
    ece = expected_calibration_error(
        [r["truth"] for r in rows],
        [max(r["probs"], key=r["probs"].__getitem__) for r in rows],
        [max(r["probs"].values()) for r in rows],
    )
    assert ece > 0.3


def test_reliability_bins_cover_the_range():
    rows = [prediction("rottenbanana", p / 100) for p in range(51, 100)]
    metrics = evaluate(
        [r["truth"] for r in rows], [r["probs"] for r in rows], ["freshbanana", "rottenbanana"]
    )
    assert len(metrics.reliability) == 10
    assert sum(b.count for b in metrics.reliability) == len(rows)


# --- calibration ----------------------------------------------------------


def test_temperature_above_one_fitted_for_an_overconfident_model():
    rows = [prediction("rottenbanana", 0.99) for _ in range(7)]
    rows += [prediction("freshbanana", 0.99) for _ in range(3)]
    assert fit_temperature(rows) > 1.0


def test_temperature_near_one_for_a_well_calibrated_model():
    rows = [prediction("rottenbanana", 0.8) for _ in range(8)]
    rows += [prediction("freshbanana", 0.8) for _ in range(2)]
    assert 0.5 < fit_temperature(rows) < 2.5


# --- threshold sweep ------------------------------------------------------


def test_abstention_counts_as_a_miss_on_the_unsafe_class():
    """The honest accounting: 'not sure' did not warn the user about a rotten
    banana, so it cannot be excluded from the recall denominator."""
    rows = [prediction("rottenbanana", 0.70) for _ in range(10)]
    points = {p.threshold: p for p in sweep(rows, "rottenbanana", None, 0.6, 0.8, 2)}
    lenient = points[0.6]
    strict = points[0.8]
    assert lenient.headline_recall == 1.0
    assert strict.headline_recall == 0.0
    assert strict.abstention_rate == 1.0


def test_operating_point_respects_both_constraints():
    rows = [prediction("rottenbanana", 0.99) for _ in range(50)]
    rows += [prediction("freshbanana", 0.01) for _ in range(50)]
    points = sweep(rows, "rottenbanana", None)
    chosen = choose_operating_point(points, min_headline_recall=0.95, max_abstention=0.15)
    assert chosen is not None
    assert chosen.headline_recall >= 0.95
    assert chosen.abstention_rate <= 0.15


def test_no_operating_point_when_the_model_cannot_clear_nfr_08():
    """The expected branch, not a failure: §3.6 says stop and retrain."""
    rows = [prediction("rottenbanana", 0.55) for _ in range(5)]
    rows += [prediction("rottenbanana", 0.2) for _ in range(5)]  # half missed outright
    rows += [prediction("freshbanana", 0.05) for _ in range(90)]
    points = sweep(rows, "rottenbanana", None)
    assert choose_operating_point(points, 0.95, 0.15) is None


# --- promotion gate (T-208) ----------------------------------------------


def write_report(tmp_path, eval_set_id, recall, accuracy=0.97):
    path = tmp_path / f"{eval_set_id}.report.json"
    path.write_text(
        json.dumps(
            {
                "model_id": "banana-spoilage",
                "model_version": "0.1.0",
                "eval_set_id": eval_set_id,
                "metrics": {
                    "accuracy": accuracy,
                    "headline_recall": recall,
                    "headline_class": "rottenbanana",
                },
            }
        )
    )
    return path


def write_calibration(tmp_path, ece=0.03, threshold=0.82, met=True):
    path = tmp_path / "calibration.json"
    path.write_text(
        json.dumps(
            {
                "temperature": 1.7,
                "ece_after_holdout": ece,
                "nfr_08_met": met,
                "chosen": {"threshold": threshold, "abstention_rate": 0.08} if met else None,
            }
        )
    )
    return path


def manifest_file(tmp_path):
    path = tmp_path / "banana.json"
    path.write_text(json.dumps(BASE_MANIFEST))
    return path


def test_promotion_refused_on_low_recall(tmp_path):
    with pytest.raises(PromotionRefused, match="NFR-08"):
        promote(
            manifest_file(tmp_path),
            [
                write_report(tmp_path, "banana-source-test-v1", 0.98),
                write_report(tmp_path, "banana-field-v1", 0.71),
            ],
            write_calibration(tmp_path),
        )


def test_promotion_refused_on_poor_calibration(tmp_path):
    with pytest.raises(PromotionRefused, match="NFR-09"):
        promote(
            manifest_file(tmp_path),
            [
                write_report(tmp_path, "banana-source-test-v1", 0.98),
                write_report(tmp_path, "banana-field-v1", 0.97),
            ],
            write_calibration(tmp_path, ece=0.19),
        )


def test_promotion_refused_without_a_field_eval_set(tmp_path):
    """§3.6: shipping the source-test number while the field number is unknown
    is exactly what the gate exists to stop."""
    with pytest.raises(PromotionRefused, match="field eval set"):
        promote(
            manifest_file(tmp_path),
            [write_report(tmp_path, "banana-source-test-v1", 0.99)],
            write_calibration(tmp_path),
        )


def test_promotion_writes_metrics_and_flips_the_gate(tmp_path):
    path = manifest_file(tmp_path)
    result = promote(
        path,
        [
            write_report(tmp_path, "banana-source-test-v1", 0.985),
            write_report(tmp_path, "banana-field-v1", 0.962, accuracy=0.94),
        ],
        write_calibration(tmp_path),
    )

    assert result["evaluation"]["status"] == "EVALUATED"
    assert result["serving"]["enabled"] is True
    # The weakest eval set is the one quoted — never the flattering one.
    assert result["evaluation"]["rotten_recall"] == 0.962
    assert result["evaluation"]["accuracy"] == 0.94
    assert result["calibration"]["temperature"] == 1.7
    assert result["thresholds"]["abstain_below"] == 0.82

    reloaded = Manifest.load(path)
    assert reloaded.evaluation.status is EvalStatus.EVALUATED
    assert reloaded.serving.enabled is True


def test_end_to_end_calibration_report(tmp_path):
    rows = [prediction("rottenbanana", 0.97) for _ in range(60)]
    rows += [prediction("freshbanana", 0.03) for _ in range(60)]
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps(rows))

    report = calibrate_and_sweep(path, "rottenbanana")
    assert report["n"] == 120
    assert not math.isnan(report["temperature"])
    assert report["chosen"] is not None
    assert report["nfr_08_met"] is True
