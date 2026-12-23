"""Gates that run in front of the specialist model (M5, FR-05, FR-06).

Fact 3: a two-class softmax over [freshbanana, rottenbanana] returns a confident
answer for a photo of a shoe. A confidence threshold behind the classifier
cannot fix that, because the wrong answer is confident. So the checks live in
front of it.

Both gates ship in permissive mode (`enforce=False`): scores are computed and
recorded on every check, but only hard failures reject. T-505 sets the real
thresholds from the logged distribution — the alternative is hardcoding a blur
threshold today and discovering in month two that it rejects a fifth of
legitimate kitchen photos (R-11).
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from api.taxonomy import ErrorCode

log = logging.getLogger(__name__)

MIN_EDGE_PX = 224  # the model's own input size; below this we are upscaling noise


@dataclass
class GateResult:
    outcome: str  # PASS | REJECT | SKIP
    scores: dict[str, float] = field(default_factory=dict)
    code: ErrorCode | None = None
    detail: str | None = None
    enforced: bool = True

    @property
    def passed(self) -> bool:
        return self.outcome != "REJECT"

    def as_dict(self) -> dict:
        payload: dict = {"outcome": self.outcome, "scores": self.scores}
        if self.code is not None:
            payload["code"] = self.code.value
        if self.detail:
            payload["detail"] = self.detail
        if not self.enforced:
            payload["enforced"] = False
        return payload


# --- FR-05: image quality -------------------------------------------------


def laplacian_variance(gray: np.ndarray) -> float:
    """Variance of the Laplacian (T-501). Low variance means few sharp edges,
    which is what blur looks like numerically."""
    kernel = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    padded = np.pad(gray, 1, mode="edge")
    out = np.zeros_like(gray, dtype=np.float64)
    for dy in range(3):
        for dx in range(3):
            weight = kernel[dy, dx]
            if weight:
                out += weight * padded[dy : dy + gray.shape[0], dx : dx + gray.shape[1]]
    return float(out.var())


def exposure_scores(gray: np.ndarray) -> dict[str, float]:
    """Mean luminance plus the fraction of pixels pinned at either end. A photo
    can have an acceptable mean and still be unusable if half of it is clipped."""
    return {
        "mean_luminance": float(gray.mean()),
        "clipped_dark_frac": float((gray <= 8).mean()),
        "clipped_bright_frac": float((gray >= 247).mean()),
    }


@dataclass
class QualityThresholds:
    min_edge_px: int = MIN_EDGE_PX
    blur_below: float = 60.0
    mean_luminance_min: float = 30.0
    mean_luminance_max: float = 225.0
    clipped_frac_max: float = 0.55


class QualityGate:
    def __init__(
        self,
        thresholds: QualityThresholds | None = None,
        enforce: bool = False,
    ) -> None:
        self.thresholds = thresholds or QualityThresholds()
        self.enforce = enforce

    def check(self, image: Image.Image) -> GateResult:
        gray = np.asarray(image.convert("L"), dtype=np.float64)
        # Score on a bounded copy so the number means the same thing regardless
        # of how large the upload was.
        scored = image.convert("L")
        scored.thumbnail((512, 512))
        small = np.asarray(scored, dtype=np.float64)

        scores = {
            "width": float(image.width),
            "height": float(image.height),
            "blur_laplacian_var": laplacian_variance(small),
            **exposure_scores(gray),
        }
        t = self.thresholds

        # Resolution is always enforced: below the model's own input size there
        # is nothing to recover, permissive mode or not.
        if min(image.width, image.height) < t.min_edge_px:
            return GateResult(
                "REJECT",
                scores,
                ErrorCode.IMAGE_TOO_SMALL,
                f"shortest edge {min(image.width, image.height)}px < {t.min_edge_px}px",
            )

        # Exposure is diagnosed before blur, and the order is deliberate: a
        # frame that is black or blown out has no edges *because* of the
        # exposure, so reporting "too blurry" would send the user off to steady
        # their hands when the actual fix is to find better light. The first
        # failure in this list is the one the user is told about, so it has to
        # be the cause rather than the symptom.
        soft_failures: list[tuple[ErrorCode, str]] = []
        if not (t.mean_luminance_min <= scores["mean_luminance"] <= t.mean_luminance_max):
            soft_failures.append(
                (
                    ErrorCode.IMAGE_BAD_EXPOSURE,
                    f"mean luminance {scores['mean_luminance']:.1f} outside "
                    f"[{t.mean_luminance_min}, {t.mean_luminance_max}]",
                )
            )
        elif max(scores["clipped_dark_frac"], scores["clipped_bright_frac"]) > t.clipped_frac_max:
            soft_failures.append(
                (ErrorCode.IMAGE_BAD_EXPOSURE, "more than half the frame is clipped")
            )
        if scores["blur_laplacian_var"] < t.blur_below:
            soft_failures.append(
                (
                    ErrorCode.IMAGE_BLURRY,
                    f"laplacian variance {scores['blur_laplacian_var']:.1f} < {t.blur_below}",
                )
            )

        if not soft_failures:
            return GateResult("PASS", scores)

        code, detail = soft_failures[0]
        if self.enforce:
            return GateResult("REJECT", scores, code, detail)
        # Permissive mode: record what we would have done, let it through.
        return GateResult(
            "PASS", scores, code, f"would reject: {detail}", enforced=False
        )


# --- FR-06: produce match -------------------------------------------------


class ProduceGate:
    """Is the declared produce plausibly in this photo? (D-06, T-503)

    Zero-shot over an ImageNet-pretrained classifier, scored against a
    per-produce allowlist carried in the model manifest. No new dataset, no new
    training run, and it is the check that makes "the user declares the type"
    a safe design instead of an unchecked assertion routed into a classifier
    that has to answer.
    """

    def __init__(self, enforce: bool = False, uncertain_band: float = 0.5) -> None:
        self.enforce = enforce
        # Below `min_confidence` we reject; between it and `min_confidence *
        # (1 + band)` we are unsure and fail open to UNCERTAIN rather than
        # fabricating a verdict (FR-06).
        self.uncertain_band = uncertain_band
        self._model: Any = None
        self._categories: list[str] = []
        self._transform: Any = None
        self._lock = threading.Lock()
        self.load_error: str | None = None

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        with self._lock:
            if self._model is not None:
                return True
            try:
                import torch
                from torchvision.models import ResNet18_Weights, resnet18

                weights = ResNet18_Weights.IMAGENET1K_V1
                model = resnet18(weights=weights)
                model.eval()
                self._model = model
                self._categories = list(weights.meta["categories"])
                self._transform = weights.transforms()
                self._torch = torch
                log.info("produce gate loaded resnet18/imagenet (%d classes)", len(self._categories))
                return True
            except Exception as exc:  # noqa: BLE001
                self.load_error = str(exc)
                log.error("produce gate unavailable: %s", exc)
                return False

    def check(self, image: Image.Image, allow: list[str], min_confidence: float) -> GateResult:
        if not allow:
            return GateResult("SKIP", {}, detail="no allowlist in manifest")
        if not self._ensure_loaded():
            # Failing open is deliberate: an unavailable gate must not take the
            # whole service down, and the outcome is recorded either way.
            return GateResult("SKIP", {}, detail=f"gate unavailable: {self.load_error}")

        torch = self._torch
        batch = self._transform(image.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(self._model(batch), dim=1)[0]

        wanted = {a.lower() for a in allow}
        matched = {
            name: float(probs[i])
            for i, name in enumerate(self._categories)
            if name.lower() in wanted
        }
        mass = float(sum(matched.values()))
        top_idx = int(torch.argmax(probs))
        scores = {
            "allowlist_mass": mass,
            "top_class_confidence": float(probs[top_idx]),
        }
        detail_top = self._categories[top_idx]

        if mass >= min_confidence * (1 + self.uncertain_band):
            return GateResult("PASS", scores, detail=f"top imagenet class: {detail_top}")

        if mass >= min_confidence:
            # In the band: not confident either way. FR-06 says fail open to
            # UNCERTAIN, not to a fabricated verdict.
            return GateResult(
                "UNCERTAIN" if self.enforce else "PASS",
                scores,
                detail=f"borderline match (top imagenet class: {detail_top})",
                enforced=self.enforce,
            )

        detail = (
            f"allowlist mass {mass:.3f} < {min_confidence}; "
            f"top imagenet class: {detail_top}"
        )
        if self.enforce:
            return GateResult("REJECT", scores, ErrorCode.PRODUCE_MISMATCH, detail)
        return GateResult(
            "PASS", scores, ErrorCode.PRODUCE_MISMATCH, f"would reject: {detail}", enforced=False
        )
