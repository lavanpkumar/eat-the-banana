"""Eval runner (T-204). Reproducible from a single command.

    python -m evals.runner --manifest registry/manifests/banana-spoilage-0.1.0.json \
        --eval-set data/eval/banana-source-test-v1 --eval-set-id banana-source-test-v1

Expects one subdirectory per class, named exactly as the model's vocab strings
(`freshbanana/`, `rottenbanana/`).

Predictions are written out before metrics are computed, so calibration (T-206)
and the threshold sweep (T-207) never need a second inference pass — the same
reasoning that puts `raw_probs` in the `checks` table on day one.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from PIL import Image

from evals.metrics import evaluate
from inference.predictor import predict_sync
from registry.loader import load_artifact
from registry.manifest import Manifest, Verdict

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def headline_class_for(manifest: Manifest) -> str | None:
    """The unsafe class — the one NFR-08's recall target is about."""
    for label in manifest.labels:
        if label.verdict is Verdict.DO_NOT_EAT:
            return label.vocab
    return None


def collect(eval_dir: Path, vocab: list[str], limit: int | None = None) -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []
    for label in vocab:
        class_dir = eval_dir / label
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"eval set {eval_dir} has no directory for class {label!r}; "
                f"expected one subdirectory per vocab string: {vocab}"
            )
        paths = sorted(p for p in class_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        if limit:
            paths = paths[:limit]
        items.extend((p, label) for p in paths)
    return items


def predict_all(manifest: Manifest, items: list[tuple[Path, str]], artifact_root: str = ".") -> list[dict]:
    learn = load_artifact(manifest, root=artifact_root)
    rows: list[dict] = []
    for index, (path, truth) in enumerate(items, start=1):
        with Image.open(path) as handle:
            image = handle.convert("RGB")
        result = predict_sync(learn, image)
        rows.append(
            {
                "image": str(path),
                "truth": truth,
                "probs": result.probs,
                "latency_ms": result.latency_ms,
            }
        )
        if index % 50 == 0:
            print(f"  predicted {index}/{len(items)}", flush=True)
    return rows


def run(
    manifest: Manifest,
    eval_dir: Path,
    eval_set_id: str,
    out_dir: Path,
    limit: int | None = None,
    artifact_root: str = ".",
) -> dict:
    vocab = [label.vocab for label in manifest.labels]
    items = collect(eval_dir, vocab, limit)
    if not items:
        raise ValueError(f"no images found under {eval_dir}")

    started = time.time()
    rows = predict_all(manifest, items, artifact_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / f"{manifest.model_id}-{manifest.version}-{eval_set_id}.predictions.json"
    predictions_path.write_text(json.dumps(rows, indent=2) + "\n")

    metrics = evaluate(
        truth=[r["truth"] for r in rows],
        probs=[r["probs"] for r in rows],
        labels=vocab,
        headline_class=headline_class_for(manifest),
    )
    report = {
        "model_id": manifest.model_id,
        "model_version": manifest.version,
        "eval_set_id": eval_set_id,
        "eval_dir": str(eval_dir),
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "class_balance": {
            label: sum(1 for _, t in items if t == label) for label in vocab
        },
        "predictions_file": str(predictions_path),
        "metrics": metrics.as_dict(),
        "note": (
            "Uncalibrated. Do not threshold against these confidences until "
            "T-206 has fitted a temperature (R-05)."
        ),
    }
    report_path = out_dir / f"{manifest.model_id}-{manifest.version}-{eval_set_id}.report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T-204 eval runner")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--eval-set", required=True, help="directory with one subdir per vocab class")
    parser.add_argument("--eval-set-id", required=True)
    parser.add_argument("--out", default="evals/reports")
    parser.add_argument("--limit", type=int, default=None, help="max images per class")
    parser.add_argument("--artifact-root", default=".")
    args = parser.parse_args(argv)

    manifest = Manifest.load(args.manifest)
    report = run(
        manifest,
        Path(args.eval_set),
        args.eval_set_id,
        Path(args.out),
        args.limit,
        args.artifact_root,
    )
    print(json.dumps(report["metrics"], indent=2))
    print(f"\nwrote {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
