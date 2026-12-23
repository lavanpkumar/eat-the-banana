"""Error taxonomy (§3.4, T-005) as shared constants.

Every failure path in the system emits one of these codes. FR-05 and T-406
require that each code names a specific problem *and* a corrective action, so
the copy lives here next to the code rather than being invented per call site.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ErrorCode(str, Enum):
    IMAGE_TOO_SMALL = "IMAGE_TOO_SMALL"
    IMAGE_BLURRY = "IMAGE_BLURRY"
    IMAGE_BAD_EXPOSURE = "IMAGE_BAD_EXPOSURE"
    IMAGE_UNREADABLE = "IMAGE_UNREADABLE"
    PRODUCE_MISMATCH = "PRODUCE_MISMATCH"
    PRODUCE_UNKNOWN = "PRODUCE_UNKNOWN"
    PRODUCE_UNSUPPORTED = "PRODUCE_UNSUPPORTED"
    RATE_LIMITED = "RATE_LIMITED"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    VALIDATION_FAILED = "VALIDATION_FAILED"


@dataclass(frozen=True)
class ErrorSpec:
    status: int
    message: str
    action: str


TAXONOMY: dict[ErrorCode, ErrorSpec] = {
    ErrorCode.IMAGE_TOO_SMALL: ErrorSpec(
        400,
        "That photo is too small to judge.",
        "Move closer and take it again at full resolution.",
    ),
    ErrorCode.IMAGE_BLURRY: ErrorSpec(
        400,
        "That photo is too blurry to judge.",
        "Hold still, tap to focus, and take it again.",
    ),
    ErrorCode.IMAGE_BAD_EXPOSURE: ErrorSpec(
        400,
        "That photo is too dark or too bright to judge.",
        "Move to more even light and take it again.",
    ),
    ErrorCode.IMAGE_UNREADABLE: ErrorSpec(
        400,
        "We could not open that image file.",
        "Take a new photo, or pick a different one from your library.",
    ),
    ErrorCode.PRODUCE_MISMATCH: ErrorSpec(
        400,
        "We could not find the produce you selected in that photo.",
        "Check you picked the right produce, and frame it so it fills the shot.",
    ),
    ErrorCode.PRODUCE_UNKNOWN: ErrorSpec(
        404,
        "We do not know that produce type.",
        "Pick one from the list.",
    ),
    ErrorCode.PRODUCE_UNSUPPORTED: ErrorSpec(
        409,
        "We cannot check that produce type yet.",
        "Tap notify me and we will tell you when it is added.",
    ),
    ErrorCode.RATE_LIMITED: ErrorSpec(
        429,
        "Too many checks in a short time.",
        "Wait a moment and try again.",
    ),
    ErrorCode.MODEL_UNAVAILABLE: ErrorSpec(
        503,
        "The checker is temporarily unavailable.",
        "Try again in a moment; your photo is kept.",
    ),
    ErrorCode.VALIDATION_FAILED: ErrorSpec(
        400,
        "That request was not complete.",
        "Add a photo and choose a produce type.",
    ),
}


class AppError(Exception):
    """Raised anywhere in the stack; rendered by one exception handler."""

    def __init__(self, code: ErrorCode, detail: str | None = None, **context: object):
        self.code = code
        self.spec = TAXONOMY[code]
        self.detail = detail
        self.context = context
        super().__init__(detail or self.spec.message)

    def body(self) -> dict:
        payload: dict = {
            "code": self.code.value,
            "message": self.spec.message,
            "action": self.spec.action,
        }
        if self.detail:
            payload["detail"] = self.detail
        if self.context:
            payload["context"] = self.context
        return payload
