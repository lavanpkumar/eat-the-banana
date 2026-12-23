"""Temperature scaling (T-206) and the threshold sweep (T-207).

Order matters and is not negotiable: calibrate first, then choose an operating
point. Sweeping a threshold over an uncalibrated softmax is R-05 — the numbers
move but they do not mean anything.

Runs off the predictions file written by the eval runner, so neither step needs
a second inference pass.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from evals.metrics import expected_calibration_error, negative_log_likelihood
from inference.labelmap import apply_temperature


def _split(rows: list[dict], holdout: float, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Deterministic interleaved split. Fitting and measuring the temperature on
    the same rows would report a calibration that does not exist."""
    import random

    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    cut = int(len(shuffled) * (1 - holdout))
    return shuffled[:cut], shuffled[cut:]


def fit_temperature(rows: list[dict], lo: float = 0.05, hi: float = 10.0, steps: int = 200) -> float:
    """Minimise NLL over a single scalar. A grid search is ample for one
    parameter and avoids a gradient dependency."""
    best_t, best_nll = 1.0, float("inf")
    for i in range(steps + 1):
        t = lo + (hi - lo) * i / steps
        scaled = [apply_temperature(r["probs"], t) for r in rows]
        nll = negative_log_likelihood(scaled, [r["truth"] for r in rows])
        if nll < best_nll:
            best_t, best_nll = t, nll
    return best_t


@dataclass
class SweepPoint:
    threshold: float
    abstention_rate: float
    headline_recall: float
    accuracy_on_answered: float
    answered: int

    def as_dict(self) -> dict:
        return {
            "threshold": round(self.threshold, 3),
            "abstention_rate": round(self.abstention_rate, 4),
            "headline_recall": round(self.headline_recall, 4),
            "accuracy_on_answered": round(self.accuracy_on_answered, 4),
            "answered": self.answered,
        }


def sweep(
    rows: list[dict],
    headline_class: str,
    temperature: float | None,
    lo: float = 0.5,
    hi: float = 0.99,
    steps: int = 50,
) -> list[SweepPoint]:
    """Recall on the unsafe class against abstention rate.

    Recall is computed over *all* items of the headline class, counting an
    abstention as a miss. That is the honest accounting: from the user's point
    of view, "not sure" did not warn them about a rotten banana.
    """
    calibrated = [
        {"truth": r["truth"], "probs": apply_temperature(r["probs"], temperature)} for r in rows
    ]
    headline_total = sum(1 for r in calibrated if r["truth"] == headline_class)
    points: list[SweepPoint] = []

    for i in range(steps + 1):
        threshold = lo + (hi - lo) * i / steps
        answered = 0
        correct = 0
        headline_caught = 0
        for row in calibrated:
            top = max(row["probs"], key=row["probs"].__getitem__)
            confidence = row["probs"][top]
            if confidence < threshold:
                continue  # abstained
            answered += 1
            if top == row["truth"]:
                correct += 1
                if row["truth"] == headline_class:
                    headline_caught += 1
        points.append(
            SweepPoint(
                threshold=threshold,
                abstention_rate=1 - answered / len(calibrated) if calibrated else 0.0,
                headline_recall=headline_caught / headline_total if headline_total else 0.0,
                accuracy_on_answered=correct / answered if answered else 0.0,
                answered=answered,
            )
        )
    return points


def choose_operating_point(
    points: list[SweepPoint],
    min_headline_recall: float = 0.95,
    max_abstention: float = 0.15,
) -> SweepPoint | None:
    """NFR-08 within the Q-03 budget. Among the points that satisfy both, take
    the highest threshold — the most conservative one that still qualifies."""
    viable = [
        p
        for p in points
        if p.headline_recall >= min_headline_recall and p.abstention_rate <= max_abstention
    ]
    if not viable:
        return None
    return max(viable, key=lambda p: p.threshold)


def calibrate_and_sweep(
    predictions_path: Path,
    headline_class: str,
    holdout: float = 0.4,
    min_headline_recall: float = 0.95,
    max_abstention: float = 0.15,
) -> dict:
    rows = json.loads(predictions_path.read_text())
    fit_rows, measure_rows = _split(rows, holdout)

    truth_all = [r["truth"] for r in rows]
    pred_all = [max(r["probs"], key=r["probs"].__getitem__) for r in rows]
    conf_all = [max(r["probs"].values()) for r in rows]
    ece_before = expected_calibration_error(truth_all, pred_all, conf_all)

    temperature = fit_temperature(fit_rows)

    scaled = [apply_temperature(r["probs"], temperature) for r in measure_rows]
    ece_after = expected_calibration_error(
        [r["truth"] for r in measure_rows],
        [max(p, key=p.__getitem__) for p in scaled],
        [max(p.values()) for p in scaled],
    )

    points = sweep(rows, headline_class, temperature)
    chosen = choose_operating_point(points, min_headline_recall, max_abstention)

    return {
        "predictions_file": str(predictions_path),
        "n": len(rows),
        "headline_class": headline_class,
        "temperature": round(temperature, 4),
        "ece_before": round(ece_before, 4),
        "ece_after_holdout": round(ece_after, 4),
        "nfr_09_met": ece_after <= 0.05,
        "sweep": [p.as_dict() for p in points],
        "chosen": chosen.as_dict() if chosen else None,
        "nfr_08_met": bool(chosen),
        "constraints": {
            "min_headline_recall": min_headline_recall,
            "max_abstention_rate": max_abstention,
        },
        "note": (
            None
            if chosen
            else "No threshold satisfies NFR-08 within the Q-03 abstention budget. "
            "§3.6: retrain, gather more field data, or widen the budget — do not "
            "ship the number anyway."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T-206 / T-207 calibration and sweep")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--headline-class", required=True)
    parser.add_argument("--min-recall", type=float, default=0.95)
    parser.add_argument("--max-abstention", type=float, default=0.15)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    report = calibrate_and_sweep(
        Path(args.predictions),
        args.headline_class,
        min_headline_recall=args.min_recall,
        max_abstention=args.max_abstention,
    )
    summary = {k: v for k, v in report.items() if k != "sweep"}
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["nfr_08_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
