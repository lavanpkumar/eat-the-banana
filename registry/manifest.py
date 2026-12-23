"""Model manifest schema and validator (T-101, §3.3).

The manifest is the load-bearing artifact of the platform. It is what makes P4
("adding produce type #2 requires zero backend code changes") true, and what
turns P5 ("no number in front of a user unless it was measured on held-out
data") into a runtime invariant rather than a promise.
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Question(str, Enum):
    """The question a model answers. Fact 1 / FR-08: this is a first-class field
    rather than an assumption baked into the copy."""

    SPOILAGE = "SPOILAGE"
    RIPENESS = "RIPENESS"


class Verdict(str, Enum):
    EAT = "EAT"
    CAUTION = "CAUTION"
    DO_NOT_EAT = "DO_NOT_EAT"
    UNCERTAIN = "UNCERTAIN"


class EvalStatus(str, Enum):
    UNEVALUATED = "UNEVALUATED"
    EVALUATED = "EVALUATED"
    FAILED = "FAILED"


class ArtifactSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    uri: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(gt=0)
    format: Literal["fastai-learner-pkl"] = "fastai-learner-pkl"


class RuntimeSpec(BaseModel):
    """Pinned library versions (T-002, R-07). Verified at load time so a version
    drift is a loud error rather than silent behavioural drift."""

    model_config = ConfigDict(extra="forbid")

    python: str
    torch: str
    fastai: str
    torchvision: str
    # Not in the spec's §3.3 sketch. Added after T-002 found the artifact
    # references `fasttransform` — it was exported by fastai >= 2.8, and the
    # fastcore/fasttransform pair is as load-bearing for unpickling as fastai.
    fastcore: str | None = None
    fasttransform: str | None = None


class PreprocessingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resize: int = Field(gt=0)
    method: Literal["crop", "squish", "pad"] = "crop"
    normalize: Literal["imagenet", "none"] = "imagenet"


class LabelSpec(BaseModel):
    """Maps a fastai vocab *string* to a normalized label and verdict.

    Keyed on the vocab string, never the index (D-04). This is what kills C-01:
    a model whose vocab sorts differently cannot silently invert its meaning.
    """

    model_config = ConfigDict(extra="forbid")

    vocab: str
    label: str
    verdict: Verdict
    display: str


class CalibrationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(default=None, gt=0)


class ThresholdSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    abstain_below: float = Field(ge=0.0, le=1.0)


class EvaluationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    eval_set_id: str | None = None
    evaluated_at: str | None = None
    accuracy: float | None = None
    rotten_recall: float | None = None
    ece: float | None = None
    status: EvalStatus = EvalStatus.UNEVALUATED

    @model_validator(mode="after")
    def _evaluated_requires_numbers(self) -> EvaluationSpec:
        # P5 enforced in the schema: you cannot mark a model EVALUATED without
        # the numbers that justify it.
        if self.status is EvalStatus.EVALUATED:
            missing = [
                f
                for f in ("eval_set_id", "evaluated_at", "accuracy", "ece")
                if getattr(self, f) is None
            ]
            if missing:
                raise ValueError(
                    f"status=EVALUATED requires: {', '.join(missing)}"
                )
        return self


class ServingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False


class ProduceGateSpec(BaseModel):
    """Per-produce allowlist for the FR-06 produce-match gate (T-503, D-06).

    `allow` holds ImageNet class names that count as "this is plausibly the
    declared produce". `min_confidence` is the mass that must land on the
    allowlist for the gate to PASS.
    """

    model_config = ConfigDict(extra="forbid")

    allow: list[str] = Field(default_factory=list)
    min_confidence: float = Field(default=0.10, ge=0.0, le=1.0)
    enabled: bool = True


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    version: str
    produce_ids: list[str] = Field(min_length=1)

    artifact: ArtifactSpec
    runtime: RuntimeSpec
    preprocessing: PreprocessingSpec
    question: Question
    labels: list[LabelSpec] = Field(min_length=2)
    calibration: CalibrationSpec = Field(default_factory=CalibrationSpec)
    thresholds: ThresholdSpec
    evaluation: EvaluationSpec = Field(default_factory=EvaluationSpec)
    serving: ServingSpec = Field(default_factory=ServingSpec)
    produce_gate: ProduceGateSpec = Field(default_factory=ProduceGateSpec)

    @field_validator("labels")
    @classmethod
    def _unique_vocab(cls, labels: list[LabelSpec]) -> list[LabelSpec]:
        seen = [label.vocab for label in labels]
        if len(set(seen)) != len(seen):
            raise ValueError("labels[].vocab must be unique")
        return labels

    @model_validator(mode="after")
    def _serving_requires_evaluation(self) -> Manifest:
        # The runtime invariant behind P5: an unevaluated model cannot be
        # marked servable, so it cannot reach a user.
        if self.serving.enabled and self.evaluation.status is not EvalStatus.EVALUATED:
            raise ValueError(
                "serving.enabled=true requires evaluation.status=EVALUATED (P5)"
            )
        return self

    # --- convenience -----------------------------------------------------

    @property
    def key(self) -> str:
        return f"{self.model_id}@{self.version}"

    def label_for(self, vocab: str) -> LabelSpec:
        """Vocab string -> label spec. Raises rather than guessing (D-04)."""
        for spec in self.labels:
            if spec.vocab == vocab:
                return spec
        raise KeyError(
            f"vocab {vocab!r} is not mapped by manifest {self.key}; "
            f"known: {[label.vocab for label in self.labels]}"
        )

    @classmethod
    def load(cls, path: str | Path) -> Manifest:
        return cls.model_validate_json(Path(path).read_text())

    def dump(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.model_dump(mode="json"), indent=2) + "\n")


def validate_file(path: str | Path) -> tuple[Manifest | None, list[str]]:
    """Validate a manifest file, returning field-level errors (T-101 acceptance)."""
    try:
        return Manifest.load(path), []
    except Exception as exc:  # pydantic ValidationError or JSON error
        errors = getattr(exc, "errors", None)
        if callable(errors):
            return None, [
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in errors()
            ]
        return None, [str(exc)]
