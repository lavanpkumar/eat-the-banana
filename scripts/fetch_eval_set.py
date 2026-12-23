"""Ingest the never-used source `test/` split as an eval set (T-202).

Fact 2: the notebook split 20% off the *train* folder with `valid_pct=0.2`, and
a genuinely untouched `test/` split has been sitting in the source dataset the
whole time. This is the cheapest, highest-value fix in the plan.

Requires a Kaggle API token (~/.kaggle/kaggle.json) or a pre-downloaded copy:

    .venv/bin/python scripts/fetch_eval_set.py                       # via Kaggle API
    .venv/bin/python scripts/fetch_eval_set.py --from-dir /path/to/dataset

Produces data/eval/banana-source-test-v1/{freshbanana,rottenbanana}/ — the
directory layout the eval runner expects, named for the model's vocab strings.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DATASET = "sriramr/fruits-fresh-and-rotten-for-classification"
CLASSES = ["freshbanana", "rottenbanana"]
EVAL_SET_ID = "banana-source-test-v1"
SUFFIXES = {".jpg", ".jpeg", ".png"}


def find_split(root: Path, split: str) -> Path:
    """The archive nests differently across mirrors; locate `<split>/freshbanana`."""
    for candidate in root.rglob(split):
        if candidate.is_dir() and (candidate / CLASSES[0]).is_dir():
            return candidate
    raise FileNotFoundError(f"no {split}/{CLASSES[0]} directory under {root}")


def download(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    print(f"downloading {DATASET} (this is ~2 GB) ...")
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", DATASET, "-p", str(dest), "--unzip"],
        check=True,
    )
    return dest


def ingest(source_root: Path, out_root: Path, split: str = "test") -> dict:
    split_dir = find_split(source_root, split)
    counts = {}
    for label in CLASSES:
        src = split_dir / label
        dst = out_root / label
        dst.mkdir(parents=True, exist_ok=True)
        files = [p for p in sorted(src.iterdir()) if p.suffix.lower() in SUFFIXES]
        for path in files:
            shutil.copy2(path, dst / path.name)
        counts[label] = len(files)
        print(f"  {label:<14} {len(files)} images")
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T-202 eval set ingest")
    parser.add_argument("--from-dir", default=None, help="already-downloaded dataset root")
    parser.add_argument("--split", default="test", help="'test' for T-202, 'train' for T-203")
    parser.add_argument("--out", default=None)
    parser.add_argument("--cache", default="data/raw")
    args = parser.parse_args(argv)

    source = Path(args.from_dir) if args.from_dir else download(Path(args.cache))
    out = Path(args.out) if args.out else Path("data/eval") / (
        EVAL_SET_ID if args.split == "test" else f"banana-source-{args.split}"
    )

    print(f"ingesting {args.split} split -> {out}")
    counts = ingest(source, out, args.split)
    total = sum(counts.values())
    if total == 0:
        print("no images ingested", file=sys.stderr)
        return 1

    balance = {k: round(v / total, 3) for k, v in counts.items()}
    print(f"\n{total} images, class balance {balance}")
    print(
        "\nNext:\n"
        f"  1. leakage audit (T-203):\n"
        f"     .venv/bin/python -m evals.leakage --train data/eval/banana-source-train "
        f"--eval {out}\n"
        "  2. eval run (T-204):\n"
        "     .venv/bin/python -m evals.runner "
        "--manifest registry/manifests/banana-spoilage-0.1.0.json \\\n"
        f"       --eval-set {out} --eval-set-id {EVAL_SET_ID}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
