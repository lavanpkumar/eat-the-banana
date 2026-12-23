"""Shared fixtures.

The suite never loads the real 84 MB artifact: a stub Learner exercises exactly
the surface the service uses (`dls.vocab` and `predict`). Loading the real model
is what T-201's parity harness is for, and it needs the dataset, not pytest.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw


class StubDataLoaders:
    def __init__(self, vocab):
        self.vocab = list(vocab)


class StubLearner:
    """Returns a fixed probability vector, ordered to match `vocab`."""

    def __init__(self, vocab, probs=None):
        self.dls = StubDataLoaders(vocab)
        self._probs = list(probs) if probs else [1.0 / len(vocab)] * len(vocab)
        self.calls = 0

    def predict(self, _img):
        self.calls += 1
        top = max(range(len(self._probs)), key=self._probs.__getitem__)
        return self.dls.vocab[top], top, self._probs


@pytest.fixture
def sharp_image() -> Image.Image:
    """A high-contrast synthetic image: passes blur and exposure gates."""
    image = Image.new("RGB", (640, 480), (120, 120, 120))
    draw = ImageDraw.Draw(image)
    for x in range(0, 640, 16):
        draw.rectangle([x, 0, x + 8, 480], fill=(250, 230, 40))
    for y in range(0, 480, 32):
        draw.rectangle([0, y, 640, y + 6], fill=(20, 20, 20))
    return image


@pytest.fixture
def image_bytes(sharp_image) -> bytes:
    buffer = io.BytesIO()
    sharp_image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


BASE_MANIFEST = {
    "model_id": "banana-spoilage",
    "version": "0.1.0",
    "produce_ids": ["banana"],
    "artifact": {
        "uri": "model.pkl",
        "sha256": "e57e25f68732b879134a915780cbc8156b21ff8b9eec3296ea78b0c85feb67cc",
        "size_bytes": 87510991,
        "format": "fastai-learner-pkl",
    },
    "runtime": {
        "python": "3.12",
        "torch": "2.4.1",
        "fastai": "2.8.12",
        "torchvision": "0.19.1",
    },
    "preprocessing": {"resize": 224, "method": "crop", "normalize": "imagenet"},
    "question": "SPOILAGE",
    "labels": [
        {"vocab": "freshbanana", "label": "FRESH", "verdict": "EAT", "display": "Looks fresh"},
        {
            "vocab": "rottenbanana",
            "label": "ROTTEN",
            "verdict": "DO_NOT_EAT",
            "display": "Looks spoiled",
        },
    ],
    "calibration": {"temperature": None},
    "thresholds": {"abstain_below": 0.75},
    "evaluation": {"status": "UNEVALUATED"},
    "serving": {"enabled": False},
    "produce_gate": {"allow": ["banana"], "min_confidence": 0.1, "enabled": False},
}


def evaluated(manifest: dict) -> dict:
    """Same manifest, past the M2 gate."""
    out = json.loads(json.dumps(manifest))
    out["evaluation"] = {
        "eval_set_id": "banana-source-test-v1",
        "evaluated_at": "2026-09-09T00:00:00Z",
        "accuracy": 0.97,
        "rotten_recall": 0.96,
        "ece": 0.03,
        "status": "EVALUATED",
    }
    out["serving"] = {"enabled": True}
    return out


@pytest.fixture
def manifest_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "manifests"
    directory.mkdir()
    (directory / "banana.json").write_text(json.dumps(evaluated(BASE_MANIFEST)))
    return directory


@pytest.fixture
def unevaluated_manifest_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "manifests_unevaluated"
    directory.mkdir()
    (directory / "banana.json").write_text(json.dumps(BASE_MANIFEST))
    return directory


@pytest.fixture
def make_client(tmp_path):
    from fastapi.testclient import TestClient

    from api.main import build_app

    started: list = []

    def _make(manifest_dir: Path, probs=None, **overrides):
        learner = StubLearner(["freshbanana", "rottenbanana"], probs or [0.05, 0.95])

        def loader(manifest, _root):
            return learner

        app = build_app(
            {
                "db_path": str(tmp_path / f"{manifest_dir.name}.db"),
                "image_dir": str(tmp_path / "images"),
                "manifest_dir": str(manifest_dir),
                "model_loader": loader,
                "json_logs": False,
                "warm_on_deploy": False,
                **overrides,
            }
        )
        # Entering the context is what runs the lifespan — and the lifespan is
        # where the catalog is seeded and models are registered.
        client = TestClient(app)
        client.__enter__()
        started.append(client)
        client.headers.update({"X-Device-Id": "dev-test-1"})
        client.learner = learner  # type: ignore[attr-defined]
        return client

    yield _make

    for client in started:
        client.__exit__(None, None, None)
