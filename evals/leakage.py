"""Perceptual-hash leakage audit (T-203).

The source dataset is widely reported to contain augmented variants (rotations,
flips) of the same source photographs. If augmented siblings straddle the
train/eval boundary, every number downstream is inflated — and you need to know
that *before* quoting it, not after.

Reported as a first-class output of the eval run, never a footnote (§3.6 step 2).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def dhash(image: Image.Image, size: int = 8) -> int:
    """Difference hash: robust to rescaling and mild recompression."""
    gray = image.convert("L").resize((size + 1, size), Image.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    bits = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return value


def phash_variants(path: Path) -> list[int]:
    """Hash the image and its flips, so a flipped augmentation of a training
    photo is recognised as the same photograph."""
    with Image.open(path) as handle:
        image = handle.convert("RGB")
    return [
        dhash(image),
        dhash(image.transpose(Image.FLIP_LEFT_RIGHT)),
        dhash(image.transpose(Image.FLIP_TOP_BOTTOM)),
        dhash(image.rotate(90, expand=True)),
        dhash(image.rotate(270, expand=True)),
    ]


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


@dataclass
class LeakageReport:
    train_images: int
    eval_images: int
    colliding_eval_images: int
    collision_rate: float
    threshold: int
    examples: list[dict]

    def as_dict(self) -> dict:
        return {
            "train_images": self.train_images,
            "eval_images": self.eval_images,
            "colliding_eval_images": self.colliding_eval_images,
            "collision_rate": round(self.collision_rate, 4),
            "hamming_threshold": self.threshold,
            "examples": self.examples[:20],
        }


def iter_images(root: Path, limit: int | None = None) -> list[Path]:
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    return paths[:limit] if limit else paths


def audit(
    train_dir: Path, eval_dir: Path, threshold: int = 6, limit: int | None = None
) -> LeakageReport:
    train_paths = iter_images(train_dir, limit)
    eval_paths = iter_images(eval_dir, limit)

    train_hashes: dict[int, Path] = {}
    for path in train_paths:
        for value in phash_variants(path):
            train_hashes.setdefault(value, path)

    train_values = list(train_hashes)
    examples: list[dict] = []
    colliding = 0
    for path in eval_paths:
        base = dhash(Image.open(path).convert("RGB"))
        hit = next(
            (value for value in train_values if hamming(base, value) <= threshold), None
        )
        if hit is not None:
            colliding += 1
            examples.append(
                {
                    "eval_image": str(path),
                    "train_image": str(train_hashes[hit]),
                    "hamming": hamming(base, hit),
                }
            )

    return LeakageReport(
        train_images=len(train_paths),
        eval_images=len(eval_paths),
        colliding_eval_images=colliding,
        collision_rate=colliding / len(eval_paths) if eval_paths else 0.0,
        threshold=threshold,
        examples=examples,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T-203 leakage audit")
    parser.add_argument("--train", required=True)
    parser.add_argument("--eval", required=True)
    parser.add_argument("--threshold", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    report = audit(Path(args.train), Path(args.eval), args.threshold, args.limit)
    payload = report.as_dict()
    print(json.dumps(payload, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
