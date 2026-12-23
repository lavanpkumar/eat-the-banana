"""Inference orchestration: the five steps of §3.1.

    1. quality gate      (FR-05)
    2. produce gate      (FR-06)
    3. specialist model  (the part that already existed)
    4. calibration + threshold
    5. manifest label mapping

Steps 1, 2, 4 and 5 are the entire difference between a Gradio demo and a
product. This module owns the ordering and nothing else — no HTTP, no storage.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from PIL import Image

from api.taxonomy import AppError, ErrorCode
from inference.cache import ModelCache
from inference.gates import ProduceGate, QualityGate
from inference.labelmap import ABSTAIN_GUIDANCE, ADVISORY, Decision, decide
from inference.predictor import predict_sync
from registry.manifest import Manifest, Verdict

log = logging.getLogger(__name__)


@dataclass
class CheckOutcome:
    decision: Decision
    gates: dict = field(default_factory=dict)
    model_id: str = ""
    model_version: str = ""
    latency_ms: float = 0.0


class InferenceService:
    def __init__(
        self,
        cache: ModelCache,
        quality_gate: QualityGate | None = None,
        produce_gate: ProduceGate | None = None,
    ) -> None:
        self.cache = cache
        self.quality_gate = quality_gate or QualityGate()
        self.produce_gate = produce_gate or ProduceGate()

    def run(
        self,
        image: Image.Image,
        manifest: Manifest,
        produce_display: str,
    ) -> CheckOutcome:
        """Blocking. The API layer calls this in a thread pool (D-08)."""
        started = time.perf_counter()

        quality = self.quality_gate.check(image)
        gates = {"quality": quality.as_dict()}
        if not quality.passed:
            raise AppError(quality.code or ErrorCode.IMAGE_UNREADABLE, quality.detail, gates=gates)

        produce = (
            self.produce_gate.check(
                image,
                manifest.produce_gate.allow,
                manifest.produce_gate.min_confidence,
            )
            if manifest.produce_gate.enabled
            else GateSkipped()
        )
        gates["produce_match"] = produce.as_dict()

        if produce.outcome == "REJECT":
            # The specialist model is never invoked (FR-06).
            raise AppError(ErrorCode.PRODUCE_MISMATCH, produce.detail, gates=gates)

        if produce.outcome == "UNCERTAIN":
            # Fail open to an abstention, not to a verdict.
            decision = Decision(
                question=manifest.question.value,
                label=None,
                verdict=Verdict.UNCERTAIN,
                display="Not sure",
                confidence=0.0,
                raw_probs={},
                calibrated_probs={},
                abstained=True,
                abstain_reason="PRODUCE_MATCH_UNCERTAIN",
                guidance=ABSTAIN_GUIDANCE,
                advisory=ADVISORY,
            )
            return CheckOutcome(
                decision=decision,
                gates=gates,
                model_id=manifest.model_id,
                model_version=manifest.version,
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )

        learn = self.cache.get(manifest)
        raw = predict_sync(learn, image)
        decision = decide(manifest, raw.probs, produce_display)

        outcome = CheckOutcome(
            decision=decision,
            gates=gates,
            model_id=manifest.model_id,
            model_version=manifest.version,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )
        log.info(
            "check model=%s verdict=%s confidence=%.3f abstained=%s inference_ms=%.0f",
            manifest.key,
            decision.verdict.value,
            decision.confidence,
            decision.abstained,
            raw.latency_ms,
        )
        return outcome


class GateSkipped:
    outcome = "SKIP"
    detail = "disabled in manifest"
    code = None

    @property
    def passed(self) -> bool:
        return True

    def as_dict(self) -> dict:
        return {"outcome": "SKIP", "scores": {}, "detail": self.detail}
