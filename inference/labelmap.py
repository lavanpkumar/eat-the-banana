"""Manifest-driven label mapping and verdict assembly (T-106).

Resolves C-01. `app.py` zipped `("Eat!", "Don't Eat!")` positionally against the
probability tensor, which hardcodes "vocab index 0 is the good one". Here every
mapping goes through the vocab *string* declared in the manifest, so a model
whose vocab sorts differently (`['overripe','ripe','unripe']`) cannot silently
invert its meaning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from registry.manifest import Manifest, Verdict

# P3: the app advises, the human decides. Never dismissible (FR-04).
ADVISORY = (
    "This is a guide, not a food-safety guarantee. Trust your own senses."
)

ABSTAIN_GUIDANCE = (
    "Not confident enough to call this one. Try better lighting, or judge by "
    "smell and firmness."
)


@dataclass
class Decision:
    question: str
    label: str | None
    verdict: Verdict
    display: str
    confidence: float
    raw_probs: dict[str, float]
    calibrated_probs: dict[str, float]
    abstained: bool = False
    abstain_reason: str | None = None
    # FR-04 / P1: a DO_NOT_EAT verdict must not be presented with a number that
    # invites the user to bargain with it. The client is told, not trusted to
    # infer it.
    suppress_confidence: bool = False
    guidance: str = ""
    advisory: str = ADVISORY
    context: dict = field(default_factory=dict)


def apply_temperature(probs: dict[str, float], temperature: float | None) -> dict[str, float]:
    """Temperature-scale a probability distribution (T-206).

    Softmax is shift-invariant, so `softmax(log(p) / T)` reproduces
    `softmax(logits / T)` exactly — we do not need the original logits.
    """
    if temperature is None or temperature == 1.0:
        return dict(probs)
    scaled = {k: math.log(max(p, 1e-12)) / temperature for k, p in probs.items()}
    peak = max(scaled.values())
    exps = {k: math.exp(v - peak) for k, v in scaled.items()}
    total = sum(exps.values())
    return {k: v / total for k, v in exps.items()}


def guidance_for(manifest: Manifest, verdict: Verdict, produce_display: str) -> str:
    """Plain-language guidance (FR-04). Phrased so it never claims certainty (P1)."""
    subject = produce_display.lower()
    if manifest.question.value == "SPOILAGE":
        return {
            Verdict.EAT: (
                f"This {subject} shows no signs of spoilage. Give it a smell "
                "before you use it."
            ),
            Verdict.CAUTION: (
                f"This {subject} is borderline. Check for off smells and soft "
                "patches before using it."
            ),
            Verdict.DO_NOT_EAT: (
                f"This {subject} shows signs of spoilage. Check for off smells "
                "before using it."
            ),
        }.get(verdict, ABSTAIN_GUIDANCE)
    return {
        Verdict.EAT: f"This {subject} looks ready to eat.",
        Verdict.CAUTION: f"This {subject} is not at its best yet.",
        Verdict.DO_NOT_EAT: f"This {subject} is past the point of eating.",
    }.get(verdict, ABSTAIN_GUIDANCE)


def decide(
    manifest: Manifest,
    raw_probs: dict[str, float],
    produce_display: str,
) -> Decision:
    """Turn a vocab->probability mapping into a user-facing decision.

    Order matters: calibrate, then threshold, then map. Thresholding an
    uncalibrated softmax is the R-05 failure mode.
    """
    for vocab in raw_probs:
        manifest.label_for(vocab)  # fail loudly on an unmapped class

    calibrated = apply_temperature(raw_probs, manifest.calibration.temperature)
    top_vocab = max(calibrated, key=calibrated.__getitem__)
    confidence = calibrated[top_vocab]
    spec = manifest.label_for(top_vocab)

    if confidence < manifest.thresholds.abstain_below:
        # FR-09 / P2: abstention is a designed result, not an error.
        return Decision(
            question=manifest.question.value,
            label=None,
            verdict=Verdict.UNCERTAIN,
            display="Not sure",
            confidence=confidence,
            raw_probs=raw_probs,
            calibrated_probs=calibrated,
            abstained=True,
            abstain_reason="LOW_CONFIDENCE",
            guidance=ABSTAIN_GUIDANCE,
            context={"would_have_said": spec.label},
        )

    return Decision(
        question=manifest.question.value,
        label=spec.label,
        verdict=spec.verdict,
        display=spec.display,
        confidence=confidence,
        raw_probs=raw_probs,
        calibrated_probs=calibrated,
        suppress_confidence=spec.verdict is Verdict.DO_NOT_EAT,
        guidance=guidance_for(manifest, spec.verdict, produce_display),
    )
