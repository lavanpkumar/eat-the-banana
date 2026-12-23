"""M7: the direct test of P4 (T-702, T-703).

"Adding produce type #2 must require zero backend code changes." The only way
to know that is to add one. This registers a second model that differs from the
banana model in every way the abstraction is supposed to absorb —

  * a different produce type
  * a different question (RIPENESS, not SPOILAGE)
  * a different class count (three, not two)
  * a vocab whose alphabetical order puts the *worst* class first
    (`['overripe', 'ripe', 'unripe']`), which is precisely the arrangement that
    would have inverted C-01's positional mapping

— and serves it through the same routes, with no `if produce == "mango"`
anywhere. If this file needed a production code change to pass, the platform is
a banana app with aspirations (§4, M7).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import build_app
from tests.conftest import BASE_MANIFEST, StubLearner, evaluated

# Deliberately alphabetical-worst-first. Nothing in the system may depend on it.
RIPENESS_VOCAB = ["overripe", "ripe", "unripe"]

MANGO_RIPENESS = {
    **json.loads(json.dumps(BASE_MANIFEST)),
    "model_id": "mango-ripeness",
    "version": "0.2.0",
    "produce_ids": ["mango"],
    "question": "RIPENESS",
    "labels": [
        {"vocab": "overripe", "label": "OVERRIPE", "verdict": "CAUTION", "display": "Very ripe"},
        {"vocab": "ripe", "label": "RIPE", "verdict": "EAT", "display": "Ready to eat"},
        {"vocab": "unripe", "label": "UNRIPE", "verdict": "CAUTION", "display": "Not ready yet"},
    ],
    "thresholds": {"abstain_below": 0.6},
    "produce_gate": {"allow": [], "min_confidence": 0.1, "enabled": False},
}


@pytest.fixture
def two_model_client(tmp_path):
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    (manifest_dir / "banana.json").write_text(json.dumps(evaluated(BASE_MANIFEST)))
    (manifest_dir / "mango.json").write_text(json.dumps(evaluated(MANGO_RIPENESS)))

    learners = {
        "banana-spoilage": StubLearner(["freshbanana", "rottenbanana"], [0.02, 0.98]),
        # 65% ripe: above this model's 0.6 threshold, below banana's 0.75. The
        # threshold is per-model because it lives in the manifest.
        "mango-ripeness": StubLearner(RIPENESS_VOCAB, [0.20, 0.65, 0.15]),
    }

    app = build_app(
        {
            "db_path": str(tmp_path / "contract.db"),
            "image_dir": str(tmp_path / "images"),
            "manifest_dir": str(manifest_dir),
            "model_loader": lambda manifest, _root: learners[manifest.model_id],
            "json_logs": False,
            "warm_on_deploy": False,
        }
    )
    client = TestClient(app)
    client.__enter__()
    client.headers.update({"X-Device-Id": "dev-contract"})
    client.learners = learners  # type: ignore[attr-defined]
    yield client
    client.__exit__(None, None, None)


def submit(client, image_bytes, produce_id):
    return client.post(
        "/v1/checks",
        files={"image": ("photo.jpg", image_bytes, "image/jpeg")},
        data={"produce_id": produce_id},
    )


def test_second_produce_type_appears_without_an_app_release(two_model_client):
    """FR-07 / P4: registering a model is what makes a produce type supported."""
    items = {item["id"]: item for item in two_model_client.get("/v1/produce").json()["items"]}
    assert items["mango"]["supported"] is True
    assert items["mango"]["question"] == "RIPENESS"
    assert items["banana"]["question"] == "SPOILAGE"


def test_three_class_ripeness_model_serves_through_the_same_route(
    two_model_client, image_bytes
):
    """T-703."""
    body = submit(two_model_client, image_bytes, "mango").json()
    assert body["question"] == "RIPENESS"
    assert body["label"] == "RIPE"
    assert body["verdict"] == "EAT"
    assert body["model"] == {"id": "mango-ripeness", "version": "0.2.0"}
    assert body["produce_id"] == "mango"


def test_worst_first_vocab_order_does_not_invert_the_verdict(two_model_client, image_bytes):
    """C-01 could not recur: `overripe` sorts to index 0, and a positional
    mapping would have called a ripe mango overripe."""
    body = submit(two_model_client, image_bytes, "mango").json()
    assert body["label"] != "OVERRIPE"
    assert body["label"] == "RIPE"


def test_each_model_uses_its_own_threshold(two_model_client, image_bytes):
    """0.65 confidence clears mango's 0.6 and would fail banana's 0.75. The
    operating point is a per-model property, chosen by T-207."""
    mango = submit(two_model_client, image_bytes, "mango").json()
    assert mango["abstained"] is False
    assert 0.6 <= mango["confidence"] < 0.75


def test_both_models_resident_in_one_service(two_model_client, image_bytes):
    """D-07: one inference service, lazy load, LRU — not a container per model."""
    submit(two_model_client, image_bytes, "banana")
    submit(two_model_client, image_bytes, "mango")
    resident = two_model_client.app.state.cache.resident_keys()
    assert set(resident) == {"banana-spoilage@0.1.0", "mango-ripeness@0.2.0"}


def test_a_v1_client_can_degrade_gracefully_on_an_unknown_question(
    two_model_client, image_bytes
):
    """FR-08 forward compatibility: a client that has never heard of RIPENESS
    still gets a verdict, guidance, and the advisory — everything it needs to
    render something honest."""
    body = submit(two_model_client, image_bytes, "mango").json()
    for field in ("verdict", "guidance", "advisory", "confidence", "abstained"):
        assert body[field] is not None


def test_no_produce_specific_branching_in_production_code():
    """P4 stated as a grep. If a produce id appears in a conditional in the
    service layer, the abstraction has already failed."""
    import re

    offenders = []
    for path in Path(".").glob("[air]*/*.py"):  # api/, inference/, registry/
        if "catalog.py" in str(path):
            continue  # the catalog is data about produce; that is its job
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if re.search(r"(if|elif).*(banana|mango|apple|tomato)", line, re.IGNORECASE):
                offenders.append(f"{path}:{number}: {line.strip()}")
    assert not offenders, "produce-specific branching found:\n" + "\n".join(offenders)
