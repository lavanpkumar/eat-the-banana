"""Metrics that matter (§3.6 step 4).

Overall accuracy is the wrong headline here. A model that is 97% accurate but
misses one rotten banana in ten is a worse product than a 92%-accurate model
that catches 98% of rotten ones. The headline is recall on the unsafe class
(NFR-08); that is P1 expressed as a number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class ClassMetrics:
    support: int
    precision: float
    recall: float
    f1: float


def confusion_matrix(truth: list[str], predicted: list[str], labels: list[str]) -> dict:
    matrix = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(truth, predicted, strict=False):
        matrix[t][p] += 1
    return matrix


def per_class(truth: list[str], predicted: list[str], labels: list[str]) -> dict[str, ClassMetrics]:
    out: dict[str, ClassMetrics] = {}
    for label in labels:
        tp = sum(1 for t, p in zip(truth, predicted, strict=False) if t == label and p == label)
        fp = sum(1 for t, p in zip(truth, predicted, strict=False) if t != label and p == label)
        fn = sum(1 for t, p in zip(truth, predicted, strict=False) if t == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[label] = ClassMetrics(tp + fn, precision, recall, f1)
    return out


def accuracy(truth: list[str], predicted: list[str]) -> float:
    if not truth:
        return 0.0
    return sum(1 for t, p in zip(truth, predicted, strict=False) if t == p) / len(truth)


@dataclass
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float


def reliability(
    truth: list[str], predicted: list[str], confidence: list[float], bins: int = 10
) -> list[ReliabilityBin]:
    out: list[ReliabilityBin] = []
    for i in range(bins):
        lower, upper = i / bins, (i + 1) / bins
        members = [
            (t, p, c)
            for t, p, c in zip(truth, predicted, confidence, strict=False)
            if (lower < c <= upper) or (i == 0 and c <= upper)
        ]
        if not members:
            out.append(ReliabilityBin(lower, upper, 0, 0.0, 0.0))
            continue
        out.append(
            ReliabilityBin(
                lower,
                upper,
                len(members),
                sum(c for _, _, c in members) / len(members),
                sum(1 for t, p, _ in members if t == p) / len(members),
            )
        )
    return out


def expected_calibration_error(
    truth: list[str], predicted: list[str], confidence: list[float], bins: int = 10
) -> float:
    """ECE (NFR-09). A resnet34 fine-tuned for one epoch is very likely
    overconfident; the raw softmax value is not a probability you should show a
    user or threshold against (R-05)."""
    total = len(truth)
    if not total:
        return 0.0
    return sum(
        (b.count / total) * abs(b.accuracy - b.mean_confidence)
        for b in reliability(truth, predicted, confidence, bins)
    )


def negative_log_likelihood(probs: list[dict[str, float]], truth: list[str]) -> float:
    return -sum(math.log(max(p.get(t, 1e-12), 1e-12)) for p, t in zip(probs, truth, strict=False)) / max(
        len(truth), 1
    )


@dataclass
class EvalMetrics:
    n: int
    accuracy: float
    ece: float
    per_class: dict[str, ClassMetrics]
    confusion: dict
    reliability: list[ReliabilityBin] = field(default_factory=list)
    headline_class: str | None = None

    @property
    def headline_recall(self) -> float | None:
        if self.headline_class is None:
            return None
        return self.per_class[self.headline_class].recall

    def as_dict(self) -> dict:
        return {
            "n": self.n,
            "accuracy": round(self.accuracy, 4),
            "ece": round(self.ece, 4),
            "headline_class": self.headline_class,
            "headline_recall": (
                round(self.headline_recall, 4) if self.headline_recall is not None else None
            ),
            "per_class": {
                k: {
                    "support": v.support,
                    "precision": round(v.precision, 4),
                    "recall": round(v.recall, 4),
                    "f1": round(v.f1, 4),
                }
                for k, v in self.per_class.items()
            },
            "confusion": self.confusion,
            "reliability": [
                {
                    "bin": f"({b.lower:.1f}, {b.upper:.1f}]",
                    "count": b.count,
                    "mean_confidence": round(b.mean_confidence, 4),
                    "accuracy": round(b.accuracy, 4),
                }
                for b in self.reliability
            ],
        }


def evaluate(
    truth: list[str],
    probs: list[dict[str, float]],
    labels: list[str],
    headline_class: str | None = None,
) -> EvalMetrics:
    predicted = [max(p, key=p.__getitem__) for p in probs]
    confidence = [max(p.values()) for p in probs]
    return EvalMetrics(
        n=len(truth),
        accuracy=accuracy(truth, predicted),
        ece=expected_calibration_error(truth, predicted, confidence),
        per_class=per_class(truth, predicted, labels),
        confusion=confusion_matrix(truth, predicted, labels),
        reliability=reliability(truth, predicted, confidence),
        headline_class=headline_class,
    )
