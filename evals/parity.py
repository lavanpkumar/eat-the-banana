"""Parity harness (T-201).

The most important test in the plan, and the cheapest. `app.py` reimplemented
the transform pipeline (C-02); the service calls `learn.predict()` (D-08). If
those two paths disagree, then every number measured in the notebook describes
something the server does not compute.

Running this against the real artifact turned C-02 from a suspicion into a
measured defect. It reports three things:

  1. **served vs validation-context manual** — must match to float tolerance.
     This proves we understand the pipeline: the same tensors, the same answer.
  2. **served vs the legacy `app.py` path** — the divergence C-02 warned about.
  3. **legacy-path determinism** — the same image, twice, through the legacy
     path. `Resize(method='crop')` is a `RandTransform`, so a pipeline invoked
     outside a validation context random-crops, and the legacy path returns a
     different answer every time it is called.

Only (1) gates the exit code. (2) and (3) are evidence, and their size is the
argument for D-08.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from inference.predictor import predict_manual, predict_sync
from registry.loader import load_artifact
from registry.manifest import Manifest

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VALIDATION_CONTEXT = 1


@dataclass
class ParityReport:
    compared: int = 0
    tolerance: float = 1e-4

    # (1) the assertion
    label_mismatches: list[dict] = field(default_factory=list)
    max_abs_prob_delta: float = 0.0
    mean_abs_prob_delta: float = 0.0

    # (2) and (3) the evidence
    legacy_max_abs_delta: float = 0.0
    legacy_mean_abs_delta: float = 0.0
    legacy_label_flips: int = 0
    legacy_nondeterministic: int = 0
    legacy_max_self_delta: float = 0.0

    served_ms: list[float] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return (
            self.compared > 0
            and not self.label_mismatches
            and self.max_abs_prob_delta <= self.tolerance
        )

    def as_dict(self) -> dict:
        served = sorted(self.served_ms)
        p95 = served[max(int(len(served) * 0.95) - 1, 0)] if served else None
        return {
            "compared": self.compared,
            "passed": self.passed,
            "tolerance": self.tolerance,
            "served_vs_validation_context": {
                "max_abs_prob_delta": self.max_abs_prob_delta,
                "mean_abs_prob_delta": self.mean_abs_prob_delta,
                "label_mismatch_count": len(self.label_mismatches),
                "examples": self.label_mismatches[:20],
            },
            "served_vs_legacy_app_py": {
                "max_abs_prob_delta": self.legacy_max_abs_delta,
                "mean_abs_prob_delta": self.legacy_mean_abs_delta,
                "label_flips": self.legacy_label_flips,
                "note": "C-02: the legacy path random-crops; divergence is expected here.",
            },
            "legacy_self_determinism": {
                "images_that_changed_answer_on_a_second_call": self.legacy_nondeterministic,
                "max_abs_delta_between_two_calls": self.legacy_max_self_delta,
                "note": (
                    "Anything above zero means the demo returns a different "
                    "answer for the same photo on every press."
                ),
            },
            "served_latency_ms_p95": p95,
        }


def iter_images(root: Path, limit: int | None = None) -> list[Path]:
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    return paths[:limit] if limit else paths


def _max_delta(a: dict[str, float], b: dict[str, float]) -> float:
    return max(abs(a[k] - b[k]) for k in a)


def _mean_delta(a: dict[str, float], b: dict[str, float]) -> float:
    return sum(abs(a[k] - b[k]) for k in a) / len(a)


def run_parity(
    manifest: Manifest,
    image_dir: Path,
    limit: int = 200,
    tolerance: float = 1e-4,
    artifact_root: str = ".",
) -> ParityReport:
    learn = load_artifact(manifest, root=artifact_root)
    report = ParityReport(tolerance=tolerance)

    for path in iter_images(image_dir, limit):
        with Image.open(path) as handle:
            image = handle.convert("RGB")

        served = predict_sync(learn, image)
        valid_ctx = predict_manual(learn, image, split_idx=VALIDATION_CONTEXT)
        legacy_a = predict_manual(learn, image)
        legacy_b = predict_manual(learn, image)
        report.served_ms.append(served.latency_ms)
        report.compared += 1

        # (1) the assertion
        report.max_abs_prob_delta = max(
            report.max_abs_prob_delta, _max_delta(served.probs, valid_ctx.probs)
        )
        report.mean_abs_prob_delta += _mean_delta(served.probs, valid_ctx.probs)
        if served.top_vocab != valid_ctx.top_vocab:
            report.label_mismatches.append(
                {
                    "image": str(path),
                    "served": served.top_vocab,
                    "validation_context": valid_ctx.top_vocab,
                    "served_probs": served.probs,
                    "manual_probs": valid_ctx.probs,
                }
            )

        # (2) divergence from what the demo actually computed
        report.legacy_max_abs_delta = max(
            report.legacy_max_abs_delta, _max_delta(served.probs, legacy_a.probs)
        )
        report.legacy_mean_abs_delta += _mean_delta(served.probs, legacy_a.probs)
        if served.top_vocab != legacy_a.top_vocab:
            report.legacy_label_flips += 1

        # (3) the legacy path against itself
        self_delta = _max_delta(legacy_a.probs, legacy_b.probs)
        report.legacy_max_self_delta = max(report.legacy_max_self_delta, self_delta)
        if self_delta > tolerance:
            report.legacy_nondeterministic += 1

    if report.compared:
        report.mean_abs_prob_delta /= report.compared
        report.legacy_mean_abs_delta /= report.compared
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T-201 parity harness")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--artifact-root", default=".")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    manifest = Manifest.load(args.manifest)
    report = run_parity(
        manifest,
        Path(args.images),
        limit=args.limit,
        tolerance=args.tolerance,
        artifact_root=args.artifact_root,
    )
    payload = report.as_dict()
    print(json.dumps(payload, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")

    if report.compared == 0:
        print("no images compared", file=sys.stderr)
        return 2
    if report.compared < 200:
        print(
            f"warning: T-201 acceptance requires >= 200 images, compared {report.compared}",
            file=sys.stderr,
        )
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
