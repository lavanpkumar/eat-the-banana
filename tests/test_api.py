"""M3 acceptance: FR-03, FR-04, FR-07, FR-09, FR-10, FR-11, NFR-11, P5."""

from __future__ import annotations

import io

from PIL import Image


def submit(client, image_bytes, produce_id="banana", **fields):
    return client.post(
        "/v1/checks",
        files={"image": ("photo.jpg", image_bytes, "image/jpeg")},
        data={"produce_id": produce_id, **fields},
    )


# --- P5: the M2 gate is binding at runtime -------------------------------


def test_unevaluated_model_is_not_served(make_client, unevaluated_manifest_dir, image_bytes):
    """The whole point of P5. The model exists, the artifact is fine, and the
    service still refuses, because nobody has measured it."""
    client = make_client(unevaluated_manifest_dir)
    response = submit(client, image_bytes)
    assert response.status_code == 409
    body = response.json()
    assert body["code"] == "PRODUCE_UNSUPPORTED"
    assert "UNEVALUATED" in body["detail"]
    assert client.learner.calls == 0, "an unevaluated model was invoked"


def test_catalog_marks_unevaluated_produce_unsupported(make_client, unevaluated_manifest_dir):
    client = make_client(unevaluated_manifest_dir)
    items = {item["id"]: item for item in client.get("/v1/produce").json()["items"]}
    assert items["banana"]["supported"] is False
    assert items["banana"]["question"] is None


def test_readiness_is_false_without_a_servable_resident_model(
    make_client, unevaluated_manifest_dir
):
    """T-107."""
    client = make_client(unevaluated_manifest_dir)
    response = client.get("/readyz")
    assert response.status_code == 503
    assert response.json()["ready"] is False


# --- FR-03 / FR-04: results ----------------------------------------------


def test_successful_check_returns_full_advisory_result(make_client, manifest_dir, image_bytes):
    client = make_client(manifest_dir, probs=[0.03, 0.97])
    body = submit(client, image_bytes).json()

    assert body["verdict"] == "DO_NOT_EAT"
    assert body["label"] == "ROTTEN"
    assert body["question"] == "SPOILAGE"  # FR-08
    assert body["produce_id"] == "banana"  # FR-03: a mis-tap is visible
    assert body["abstained"] is False
    assert "spoilage" in body["guidance"]
    assert "senses" in body["advisory"]  # P3
    assert body["suppress_confidence"] is True  # P1 / FR-04
    assert body["model"] == {"id": "banana-spoilage", "version": "0.1.0"}
    assert body["gates"]["quality"]["outcome"] == "PASS"


def test_eat_verdict_keeps_its_confidence(make_client, manifest_dir, image_bytes):
    client = make_client(manifest_dir, probs=[0.97, 0.03])
    body = submit(client, image_bytes).json()
    assert body["verdict"] == "EAT"
    assert body["suppress_confidence"] is False
    assert body["confidence"] > 0.9


def test_low_confidence_abstains_with_http_200(make_client, manifest_dir, image_bytes):
    """FR-09 / P2: abstention is a result, not an error."""
    client = make_client(manifest_dir, probs=[0.55, 0.45])
    response = submit(client, image_bytes)
    assert response.status_code == 200
    body = response.json()
    assert body["verdict"] == "UNCERTAIN"
    assert body["abstained"] is True
    assert body["abstain_reason"] == "LOW_CONFIDENCE"
    assert body["label"] is None


def test_raw_probs_stored_for_retrospective_threshold_tuning(
    make_client, manifest_dir, image_bytes
):
    """§3.5: storing the pre-threshold distribution is what lets T-207 be redone
    against real traffic without re-running inference."""
    client = make_client(manifest_dir)
    check_id = submit(client, image_bytes).json()["check_id"]
    row = client.app.state.db.get_check(check_id)
    import json

    assert json.loads(row["raw_probs"]) == {"freshbanana": 0.05, "rottenbanana": 0.95}


# --- error taxonomy -------------------------------------------------------


def test_unknown_produce_is_404_not_409(make_client, manifest_dir, image_bytes):
    body = submit(make_client(manifest_dir), image_bytes, produce_id="dragonfruit")
    assert body.status_code == 404
    assert body.json()["code"] == "PRODUCE_UNKNOWN"


def test_known_but_unsupported_produce_is_409(make_client, manifest_dir, image_bytes):
    response = submit(make_client(manifest_dir), image_bytes, produce_id="mango")
    assert response.status_code == 409
    assert response.json()["code"] == "PRODUCE_UNSUPPORTED"


def test_undecodable_image_is_named_specifically(make_client, manifest_dir):
    response = submit(make_client(manifest_dir), b"this is not a jpeg")
    assert response.status_code == 400
    assert response.json()["code"] == "IMAGE_UNREADABLE"


def test_every_error_carries_a_corrective_action(make_client, manifest_dir, image_bytes):
    """T-406: no generic error strings anywhere in the taxonomy."""
    client = make_client(manifest_dir)
    for response in (
        submit(client, b"nope"),
        submit(client, image_bytes, produce_id="dragonfruit"),
        submit(client, image_bytes, produce_id="mango"),
    ):
        body = response.json()
        assert body["message"] and body["action"]
        assert "invalid" not in body["message"].lower()


def test_tiny_image_rejected_by_the_quality_gate(make_client, manifest_dir):
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 180, 40)).save(buffer, format="JPEG")
    response = submit(make_client(manifest_dir), buffer.getvalue())
    assert response.status_code == 400
    assert response.json()["code"] == "IMAGE_TOO_SMALL"


def test_gate_rejections_are_recorded_for_calibration(make_client, manifest_dir):
    """FR-05: the computed scores are retained so T-505 can set thresholds from
    a real distribution instead of a guess."""
    client = make_client(manifest_dir)
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 180, 40)).save(buffer, format="JPEG")
    submit(client, buffer.getvalue())

    rows = client.app.state.db.query("SELECT * FROM checks WHERE verdict = 'REJECTED'")
    assert len(rows) == 1
    assert rows[0]["abstain_reason"] == "IMAGE_TOO_SMALL"
    assert "blur_laplacian_var" in rows[0]["quality_gate"]


def test_device_id_required(make_client, manifest_dir, image_bytes):
    client = make_client(manifest_dir)
    del client.headers["X-Device-Id"]
    assert submit(client, image_bytes).json()["code"] == "VALIDATION_FAILED"


def test_rate_limit_returns_taxonomy_code(make_client, manifest_dir, image_bytes):
    """T-307."""
    client = make_client(manifest_dir, rate_capacity=2, rate_refill=0.0001)
    codes = [submit(client, image_bytes).status_code for _ in range(4)]
    assert 429 in codes
    limited = next(r for r in (submit(client, image_bytes),) if r.status_code == 429)
    assert limited.json()["code"] == "RATE_LIMITED"


# --- T-303 idempotency ----------------------------------------------------


def test_duplicate_client_request_id_returns_original_without_reinference(
    make_client, manifest_dir, image_bytes
):
    client = make_client(manifest_dir)
    first = submit(client, image_bytes, client_request_id="uuid-1").json()
    second = submit(client, image_bytes, client_request_id="uuid-1").json()

    assert first["check_id"] == second["check_id"]
    assert client.learner.calls == 1, "retry ran a second inference"


# --- FR-10 history and retention -----------------------------------------


def test_history_lists_recent_checks_newest_first(make_client, manifest_dir, image_bytes):
    client = make_client(manifest_dir)
    ids = [submit(client, image_bytes).json()["check_id"] for _ in range(3)]
    items = client.get("/v1/checks?limit=10").json()["items"]
    assert [item["check_id"] for item in items] == list(reversed(ids))


def test_history_is_scoped_to_the_device(make_client, manifest_dir, image_bytes):
    client = make_client(manifest_dir)
    check_id = submit(client, image_bytes).json()["check_id"]
    client.headers["X-Device-Id"] = "someone-else"
    assert client.get("/v1/checks").json()["items"] == []
    assert client.get(f"/v1/checks/{check_id}").status_code == 404


def test_image_not_persisted_without_consent(make_client, manifest_dir, image_bytes):
    """Q-02 / NFR-11: opt-in, off by default. Not stored at all beats stored and
    deleted within 60 minutes."""
    client = make_client(manifest_dir)
    check_id = submit(client, image_bytes).json()["check_id"]
    row = client.app.state.db.get_check(check_id)
    assert row["image_uri"] is None
    assert row["retain_until"] is None


def test_image_persisted_only_when_opted_in(make_client, manifest_dir, image_bytes, tmp_path):
    from pathlib import Path

    client = make_client(manifest_dir)
    check_id = submit(client, image_bytes, retain_image="true").json()["check_id"]
    row = client.app.state.db.get_check(check_id)
    assert row["image_uri"] and Path(row["image_uri"]).exists()
    assert row["retain_until"] > row["created_at"]


def test_delete_removes_record_and_image(make_client, manifest_dir, image_bytes):
    from pathlib import Path

    client = make_client(manifest_dir)
    check_id = submit(client, image_bytes, retain_image="true").json()["check_id"]
    image_uri = client.app.state.db.get_check(check_id)["image_uri"]

    assert client.delete(f"/v1/checks/{check_id}").status_code == 204
    assert client.app.state.db.get_check(check_id) is None
    assert not Path(image_uri).exists()


def test_retention_job_clears_expired_images(make_client, manifest_dir, image_bytes):
    from pathlib import Path

    client = make_client(manifest_dir, retention_days=0)
    check_id = submit(client, image_bytes, retain_image="true").json()["check_id"]
    image_uri = client.app.state.db.get_check(check_id)["image_uri"]

    assert client.post("/v1/admin/retention").json()["images_removed"] == 1
    assert not Path(image_uri).exists()
    assert client.app.state.db.get_check(check_id) is not None  # metadata survives


# --- FR-11 feedback -------------------------------------------------------


def test_feedback_links_model_version_confidence_and_gates(
    make_client, manifest_dir, image_bytes
):
    client = make_client(manifest_dir)
    check_id = submit(client, image_bytes).json()["check_id"]
    response = client.post(
        f"/v1/checks/{check_id}/feedback",
        data={"was_correct": "false", "corrected_label": "FRESH", "note": "it was fine"},
    )
    assert response.status_code == 201

    row = client.app.state.db.one("SELECT * FROM feedback WHERE check_id = ?", (check_id,))
    assert row["was_correct"] == 0
    assert row["corrected_label"] == "FRESH"
    assert row["model_version"] == "0.1.0"
    assert row["confidence"] is not None
    assert "quality" in row["gates"]


def test_produce_request_records_demand_signal(make_client, manifest_dir):
    """FR-11 / T-306: in v1 the unsupported path is the common path."""
    client = make_client(manifest_dir)
    response = client.post("/v1/produce/mango/requests", data={"requested_text": "mango"})
    assert response.status_code == 202
    rows = client.app.state.db.query("SELECT * FROM produce_requests")
    assert rows[0]["requested_text"] == "mango"
    assert rows[0]["resolved_produce_id"] == "mango"


# --- FR-07 catalog --------------------------------------------------------


def test_catalog_reports_supported_and_question(make_client, manifest_dir):
    client = make_client(manifest_dir)
    items = {item["id"]: item for item in client.get("/v1/produce").json()["items"]}
    assert items["banana"]["supported"] is True
    assert items["banana"]["question"] == "SPOILAGE"
    assert items["mango"]["supported"] is False


def test_catalog_etag_allows_cheap_staleness_check(make_client, manifest_dir):
    client = make_client(manifest_dir)
    first = client.get("/v1/produce")
    etag = first.headers["etag"]
    second = client.get("/v1/produce", headers={"If-None-Match": etag})
    assert second.status_code == 304
    assert not second.content


def test_catalog_search_endpoint_ranks_aliases(make_client, manifest_dir):
    client = make_client(manifest_dir)
    items = client.get("/v1/produce?q=kela").json()["items"]
    assert items[0]["id"] == "banana"


def test_models_endpoint_exposes_gate_state(make_client, unevaluated_manifest_dir):
    client = make_client(unevaluated_manifest_dir)
    model = client.get("/v1/models").json()["models"][0]
    assert model["eval_status"] == "UNEVALUATED"
    assert model["serving"] is False
