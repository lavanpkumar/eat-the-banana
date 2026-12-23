"""API service (§3.4, M3).

One synchronous `POST /v1/checks` (D-09): inference is sub-second, so a job
queue would add latency and complexity for no user benefit at this scale.
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Form, Header, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from api import catalog as catalog_mod
from api import images as images_mod
from api import logging_setup
from api.db import Database, new_id
from api.ratelimit import RateLimiter
from api.taxonomy import AppError, ErrorCode
from inference.cache import ModelCache
from inference.gates import ProduceGate, QualityGate
from inference.service import InferenceService
from registry.loader import ArtifactError
from registry.store import ModelNotServable, Registry

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).lower() in {"1", "true", "yes", "on"}


class Settings:
    db_path = os.environ.get("DB_PATH", str(REPO_ROOT / "var" / "produce.db"))
    image_dir = os.environ.get("IMAGE_DIR", str(REPO_ROOT / "var" / "images"))
    manifest_dir = os.environ.get("MANIFEST_DIR", str(REPO_ROOT / "registry" / "manifests"))
    artifact_root = os.environ.get("ARTIFACT_ROOT", str(REPO_ROOT))
    cache_capacity = int(os.environ.get("MODEL_CACHE_CAPACITY", "8"))
    strict_runtime = _env_bool("STRICT_RUNTIME", True)
    # Gates ship permissive and tighten with evidence (T-505, R-11).
    enforce_quality_gate = _env_bool("ENFORCE_QUALITY_GATE", False)
    enforce_produce_gate = _env_bool("ENFORCE_PRODUCE_GATE", False)
    warm_on_deploy = _env_bool("WARM_ON_DEPLOY", True)
    retention_days = int(os.environ.get("RETENTION_DAYS", "90"))
    rate_capacity = int(os.environ.get("RATE_CAPACITY", "30"))
    rate_refill = float(os.environ.get("RATE_REFILL_PER_SECOND", "0.5"))
    json_logs = _env_bool("JSON_LOGS", True)


settings = Settings()


def build_app(overrides: dict | None = None) -> FastAPI:
    cfg = overrides or {}
    logging_setup.configure(json_logs=cfg.get("json_logs", settings.json_logs))

    db = Database(cfg.get("db_path", settings.db_path))
    registry = Registry(
        manifest_dir=cfg.get("manifest_dir", settings.manifest_dir),
        artifact_root=cfg.get("artifact_root", settings.artifact_root),
    )
    cache = ModelCache(
        capacity=cfg.get("cache_capacity", settings.cache_capacity),
        artifact_root=cfg.get("artifact_root", settings.artifact_root),
        # Tests inject a stub loader so the suite does not read 84 MB per case.
        loader=cfg.get("model_loader"),
        strict_runtime=cfg.get("strict_runtime", settings.strict_runtime),
    )
    service = InferenceService(
        cache=cache,
        quality_gate=QualityGate(
            enforce=cfg.get("enforce_quality_gate", settings.enforce_quality_gate)
        ),
        produce_gate=ProduceGate(
            enforce=cfg.get("enforce_produce_gate", settings.enforce_produce_gate)
        ),
    )
    limiter = RateLimiter(
        capacity=cfg.get("rate_capacity", settings.rate_capacity),
        refill_per_second=cfg.get("rate_refill", settings.rate_refill),
    )
    image_dir = Path(cfg.get("image_dir", settings.image_dir))
    retention_days = cfg.get("retention_days", settings.retention_days)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        for entry in catalog_mod.SEED_CATALOG:
            catalog_mod.validate_aliases(entry["id"], entry["aliases"])
            db.upsert_produce(entry["id"], entry["display"], entry["aliases"])
        for manifest in registry.all():
            db.register_model(manifest.model_dump(mode="json"))

        app.state.warm_results = {}
        if cfg.get("warm_on_deploy", settings.warm_on_deploy):
            servable = [
                m
                for m in registry.all()
                if m.serving.enabled and m.evaluation.status.value == "EVALUATED"
            ]
            # NFR-03: the 84 MB cold load must never land on a user.
            app.state.warm_results = await run_in_threadpool(cache.warm, servable)
            log.info("warm-on-deploy: %s", app.state.warm_results)
        yield

    app = FastAPI(
        title="Produce Checker API",
        version="1.0.0",
        summary="Advisory produce checks. The app advises; the human decides.",
        lifespan=lifespan,
    )
    app.state.db = db
    app.state.registry = registry
    app.state.cache = cache
    app.state.service = service
    app.state.limiter = limiter
    app.state.image_dir = image_dir
    app.state.retention_days = retention_days

    # --- plumbing ---------------------------------------------------------

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("X-Request-Id") or logging_setup.new_request_id()
        token = logging_setup.request_id_var.set(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            logging_setup.request_id_var.reset(token)
        response.headers["X-Request-Id"] = request_id
        log.info(
            "%s %s -> %s in %.0fms",
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started) * 1000,
        )
        return response

    @app.exception_handler(AppError)
    async def app_error_handler(_request: Request, exc: AppError):
        # Every error path emits a taxonomy code (T-005).
        log.warning("taxonomy=%s detail=%s", exc.code.value, exc.detail)
        return JSONResponse(status_code=exc.spec.status, content=exc.body())

    def device_id_of(header_value: str | None) -> str:
        # Q-04: anonymous device ID for v1, no accounts.
        if not header_value or len(header_value) > 128:
            raise AppError(ErrorCode.VALIDATION_FAILED, "X-Device-Id header required")
        return header_value

    def enforce_rate_limit(device_id: str) -> None:
        allowed, retry_after = limiter.allow(device_id)
        if not allowed:
            raise AppError(
                ErrorCode.RATE_LIMITED,
                f"retry after {retry_after:.0f}s",
                retry_after_seconds=round(retry_after, 1),
            )

    # --- health (T-107) ---------------------------------------------------

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz(response: Response):
        servable = [
            m.key
            for m in registry.all()
            if m.serving.enabled and m.evaluation.status.value == "EVALUATED"
        ]
        resident = cache.resident_keys()
        # Ready only once at least one servable model is actually in memory.
        ready = bool(servable) and any(key in resident for key in servable)
        if not ready:
            response.status_code = 503
        return {
            "ready": ready,
            "servable": servable,
            "resident": resident,
            "cache": cache.stats(),
            "warm_results": getattr(app.state, "warm_results", {}),
        }

    @app.get("/v1/models")
    def list_models():
        """Registry state, including models being held back by the M2 gate."""
        return {
            "models": [
                {
                    "model_id": m.model_id,
                    "version": m.version,
                    "produce_ids": m.produce_ids,
                    "question": m.question.value,
                    "eval_status": m.evaluation.status.value,
                    "serving": m.serving.enabled,
                    "resident": cache.is_resident(m.key),
                    "labels": [label.model_dump(mode="json") for label in m.labels],
                }
                for m in registry.all()
            ]
        }

    # --- catalog (FR-07) --------------------------------------------------

    @app.get("/v1/produce")
    def get_catalog(
        response: Response,
        q: str | None = Query(default=None),
        if_none_match: str | None = Header(default=None, alias="If-None-Match"),
    ):
        entries = catalog_mod.build_catalog(db.produce_types(), registry)
        version = catalog_mod.catalog_version(entries)
        etag = f'"{version}"'
        if if_none_match == etag:
            # Staleness detected cheaply, without shipping the catalog (FR-07).
            return Response(status_code=304, headers={"ETag": etag})
        if q is not None:
            entries = catalog_mod.search(entries, q)
        response.headers["ETag"] = etag
        response.headers["Cache-Control"] = "public, max-age=300"
        return {
            "version": version,
            "items": [entry.as_dict() for entry in entries],
        }

    @app.post("/v1/produce/{produce_id}/requests", status_code=202)
    def request_produce(
        produce_id: str,
        requested_text: str = Form(default=""),
        x_device_id: str | None = Header(default=None, alias="X-Device-Id"),
    ):
        """Demand signal for an unsupported type (FR-11, T-306). In v1 this is
        the common path, not an edge case."""
        device_id = device_id_of(x_device_id)
        known = {row["id"] for row in db.produce_types()}
        request_id = new_id("prq")
        db.execute(
            """INSERT INTO produce_requests
               (id, device_id, requested_text, resolved_produce_id, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (
                request_id,
                device_id,
                requested_text or produce_id,
                produce_id if produce_id in known else None,
                time.time(),
            ),
        )
        return {"request_id": request_id, "produce_id": produce_id, "recorded": True}

    # --- checks (FR-03) ---------------------------------------------------

    @app.post("/v1/checks")
    async def create_check(
        image: UploadFile | None = None,
        produce_id: str = Form(...),
        client_request_id: str | None = Form(default=None),
        retain_image: bool = Form(default=False),  # Q-02: opt-in, off by default
        x_device_id: str | None = Header(default=None, alias="X-Device-Id"),
    ):
        device_id = device_id_of(x_device_id)
        enforce_rate_limit(device_id)

        if image is None:
            raise AppError(ErrorCode.VALIDATION_FAILED, "image is required")

        if client_request_id:
            existing = db.find_by_client_request_id(device_id, client_request_id)
            if existing is not None:
                # T-303: a retry returns the original result, never a second
                # inference on the same photo.
                return _check_response(existing)

        catalog_rows = {row["id"]: row for row in db.produce_types()}
        if produce_id not in catalog_rows:
            raise AppError(ErrorCode.PRODUCE_UNKNOWN, f"unknown produce_id {produce_id!r}")

        try:
            manifest = registry.servable_for_produce(produce_id)
        except KeyError:
            raise AppError(
                ErrorCode.PRODUCE_UNSUPPORTED, f"no model registered for {produce_id}"
            ) from None
        except ModelNotServable as exc:
            raise AppError(ErrorCode.PRODUCE_UNSUPPORTED, str(exc)) from None

        raw = await image.read()
        decoded = images_mod.normalize(images_mod.decode(raw))
        display = catalog_rows[produce_id]["display"]

        check_id = new_id("chk")
        created_at = time.time()
        try:
            outcome = await run_in_threadpool(service.run, decoded, manifest, display)
        except AppError as exc:
            # Gate rejections are still checks: record them so T-505 has the
            # distribution it needs to calibrate thresholds.
            _record_gate_rejection(db, check_id, device_id, client_request_id, produce_id, manifest, exc, created_at)
            raise
        except ArtifactError as exc:
            raise AppError(ErrorCode.MODEL_UNAVAILABLE, str(exc)) from exc

        image_uri = None
        retain_until = None
        if retain_image:
            image_uri = images_mod.store(decoded, image_dir, check_id)
            retain_until = created_at + retention_days * 86400
        # Not opted in: the image is never written to disk at all, which is
        # stricter than NFR-11's 60-minute window and simpler to prove.

        decision = outcome.decision
        db.insert_check(
            {
                "id": check_id,
                "device_id": device_id,
                "client_request_id": client_request_id,
                "produce_id": produce_id,
                "model_id": outcome.model_id,
                "model_version": outcome.model_version,
                "image_uri": image_uri,
                "question": decision.question,
                "label": decision.label,
                "verdict": decision.verdict.value,
                "confidence": decision.confidence,
                "raw_probs": json.dumps(decision.raw_probs),
                "abstained": int(decision.abstained),
                "abstain_reason": decision.abstain_reason,
                "quality_gate": json.dumps(outcome.gates.get("quality")),
                "produce_gate": json.dumps(outcome.gates.get("produce_match")),
                "latency_ms": outcome.latency_ms,
                "created_at": created_at,
                "retain_until": retain_until,
            }
        )
        return _check_response(db.get_check(check_id))

    @app.get("/v1/checks/{check_id}")
    def get_check(
        check_id: str, x_device_id: str | None = Header(default=None, alias="X-Device-Id")
    ):
        device_id = device_id_of(x_device_id)
        row = db.get_check(check_id)
        if row is None or row["device_id"] != device_id:
            return JSONResponse(status_code=404, content={"code": "NOT_FOUND"})
        return _check_response(row)

    @app.get("/v1/checks")
    def list_checks(
        limit: int = Query(default=20, ge=1, le=100),
        cursor: float | None = Query(default=None),
        x_device_id: str | None = Header(default=None, alias="X-Device-Id"),
    ):
        device_id = device_id_of(x_device_id)
        rows = db.history(device_id, limit, cursor)
        return {
            "items": [_check_response(row) for row in rows],
            "next_cursor": rows[-1]["created_at"] if len(rows) == limit else None,
        }

    @app.delete("/v1/checks/{check_id}", status_code=204)
    def delete_check(
        check_id: str, x_device_id: str | None = Header(default=None, alias="X-Device-Id")
    ):
        device_id = device_id_of(x_device_id)
        image_uri = db.delete_check(check_id, device_id)
        images_mod.delete(image_uri)  # FR-10: image and record, not just the row
        return Response(status_code=204)

    @app.post("/v1/checks/{check_id}/feedback", status_code=201)
    def submit_feedback(
        check_id: str,
        was_correct: bool = Form(...),
        corrected_label: str | None = Form(default=None),
        note: str | None = Form(default=None),
        x_device_id: str | None = Header(default=None, alias="X-Device-Id"),
    ):
        device_id = device_id_of(x_device_id)
        row = db.get_check(check_id)
        if row is None or row["device_id"] != device_id:
            return JSONResponse(status_code=404, content={"code": "NOT_FOUND"})
        feedback_id = new_id("fbk")
        # FR-11: feedback is worthless unless it is linked to the model version,
        # the confidence, and the gate outcomes that produced the answer.
        db.execute(
            """INSERT INTO feedback (id, check_id, was_correct, corrected_label, note,
                                     model_id, model_version, confidence, gates, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                feedback_id,
                check_id,
                int(was_correct),
                corrected_label,
                note,
                row["model_id"],
                row["model_version"],
                row["confidence"],
                json.dumps(
                    {
                        "quality": json.loads(row["quality_gate"] or "null"),
                        "produce_match": json.loads(row["produce_gate"] or "null"),
                    }
                ),
                time.time(),
            ),
        )
        return {"feedback_id": feedback_id}

    @app.post("/v1/admin/retention", include_in_schema=False)
    def run_retention():
        """Retention sweep (NFR-11). Scheduled in production; callable here so
        the retention behaviour is testable rather than aspirational."""
        removed = 0
        for row in db.expired_images():
            images_mod.delete(row["image_uri"])
            db.clear_image_uri(row["id"])
            removed += 1
        return {"images_removed": removed}

    return app


def _record_gate_rejection(db, check_id, device_id, client_request_id, produce_id, manifest, exc, created_at) -> None:
    gates = exc.context.get("gates", {}) if exc.context else {}
    db.insert_check(
        {
            "id": check_id,
            "device_id": device_id,
            "client_request_id": client_request_id,
            "produce_id": produce_id,
            "model_id": manifest.model_id,
            "model_version": manifest.version,
            "image_uri": None,
            "question": manifest.question.value,
            "label": None,
            "verdict": "REJECTED",
            "confidence": None,
            "raw_probs": None,
            "abstained": 0,
            "abstain_reason": exc.code.value,
            "quality_gate": json.dumps(gates.get("quality")),
            "produce_gate": json.dumps(gates.get("produce_match")),
            "latency_ms": None,
            "created_at": created_at,
            "retain_until": None,
        }
    )


def _check_response(row) -> dict:
    from inference.labelmap import ADVISORY

    verdict = row["verdict"]
    body = {
        "check_id": row["id"],
        "produce_id": row["produce_id"],
        "question": row["question"],
        "label": row["label"],
        "verdict": verdict,
        "confidence": row["confidence"],
        "abstained": bool(row["abstained"]),
        "abstain_reason": row["abstain_reason"],
        "guidance": _guidance_from_row(row),
        # P3: not dismissible, not collapsible, always present.
        "advisory": ADVISORY,
        "model": {"id": row["model_id"], "version": row["model_version"]},
        "gates": {
            "quality": json.loads(row["quality_gate"] or "null"),
            "produce_match": json.loads(row["produce_gate"] or "null"),
        },
        "created_at": row["created_at"],
    }
    # P1 / FR-04: a DO_NOT_EAT verdict must not arrive with a number the user
    # can bargain against.
    body["suppress_confidence"] = verdict == "DO_NOT_EAT"
    return body


def _guidance_from_row(row) -> str:
    from inference.labelmap import ABSTAIN_GUIDANCE, guidance_for
    from registry.manifest import Verdict

    if row["verdict"] in {"UNCERTAIN", "REJECTED"}:
        return ABSTAIN_GUIDANCE
    manifest_stub = _ManifestStub(row["question"])
    return guidance_for(manifest_stub, Verdict(row["verdict"]), row["produce_id"].replace("_", " "))


class _ManifestStub:
    """Just enough manifest for guidance rendering off a stored row."""

    def __init__(self, question: str | None):
        from registry.manifest import Question

        self.question = Question(question) if question else Question.SPOILAGE


app = build_app()
