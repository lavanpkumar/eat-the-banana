"""Flip the M2 gate (T-208).

This is the only code path that may set `evaluation.status: EVALUATED` and
`serving.enabled: true`. It refuses unless the numbers justify it — NFR-08 on
the headline class, NFR-09 on calibration — and it refuses on the source test
set alone unless you say so explicitly, because §3.6 is clear that shipping the
source-test number while the field number is worse is not acceptable.

P5 stops being a promise here and becomes a check that can fail.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from registry.manifest import EvalStatus, Manifest


class PromotionRefused(RuntimeError):
    pass


def promote(
    manifest_path: Path,
    reports: list[Path],
    calibration_path: Path,
    min_headline_recall: float = 0.95,
    max_ece: float = 0.05,
    allow_source_only: bool = False,
) -> dict:
    manifest = Manifest.load(manifest_path)
    calibration = json.loads(calibration_path.read_text())
    loaded = [json.loads(p.read_text()) for p in reports]

    eval_set_ids = [r["eval_set_id"] for r in loaded]
    has_field = any("field" in eid for eid in eval_set_ids)
    if not has_field and not allow_source_only:
        raise PromotionRefused(
            "no field eval set among "
            f"{eval_set_ids}. The definition of done requires clearing NFR-08 on "
            "both banana-source-test-v1 and banana-field-v1. Pass "
            "--allow-source-only only for a deliberate staging promotion."
        )

    failures: list[str] = []
    for report in loaded:
        recall = report["metrics"].get("headline_recall")
        if recall is None:
            failures.append(f"{report['eval_set_id']}: no headline class in manifest")
        elif recall < min_headline_recall:
            failures.append(
                f"{report['eval_set_id']}: headline recall {recall:.3f} < {min_headline_recall} (NFR-08)"
            )

    if not calibration.get("nfr_08_met") or not calibration.get("chosen"):
        failures.append("no operating point satisfies NFR-08 within the abstention budget (T-207)")
    if calibration.get("ece_after_holdout", 1.0) > max_ece:
        failures.append(
            f"ECE {calibration.get('ece_after_holdout')} > {max_ece} after temperature scaling (NFR-09)"
        )

    if failures:
        raise PromotionRefused(
            "promotion refused (this is the gate doing its job, §3.6):\n  - "
            + "\n  - ".join(failures)
        )

    headline = min(
        (r for r in loaded),
        key=lambda r: r["metrics"]["headline_recall"],
    )
    manifest.calibration.temperature = calibration["temperature"]
    manifest.thresholds.abstain_below = calibration["chosen"]["threshold"]
    manifest.evaluation.eval_set_id = ",".join(eval_set_ids)
    manifest.evaluation.evaluated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest.evaluation.accuracy = headline["metrics"]["accuracy"]
    manifest.evaluation.rotten_recall = headline["metrics"]["headline_recall"]
    manifest.evaluation.ece = calibration["ece_after_holdout"]
    manifest.evaluation.status = EvalStatus.EVALUATED
    manifest.serving.enabled = True

    # Re-validate: the model validators are what actually enforce P5.
    validated = Manifest.model_validate(manifest.model_dump(mode="json"))
    validated.dump(manifest_path)
    return validated.model_dump(mode="json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T-208 promote a model past the M2 gate")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--report", action="append", required=True, help="eval report json (repeatable)")
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--min-recall", type=float, default=0.95)
    parser.add_argument("--max-ece", type=float, default=0.05)
    parser.add_argument("--allow-source-only", action="store_true")
    args = parser.parse_args(argv)

    try:
        result = promote(
            Path(args.manifest),
            [Path(p) for p in args.report],
            Path(args.calibration),
            args.min_recall,
            args.max_ece,
            args.allow_source_only,
        )
    except PromotionRefused as exc:
        print(str(exc))
        return 1
    print(json.dumps(result["evaluation"], indent=2))
    print(f"serving.enabled = {result['serving']['enabled']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
