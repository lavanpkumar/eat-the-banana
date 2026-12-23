# Status against the plan

Position of every task in `ripeness-checker-spec-plan.md` §4 as of 2026-09-09.

Legend: **done** · **partial** — built but not exercisable here · **not started**

---

## M0 — Foundations

| ID | Status | Notes |
|---|---|---|
| T-001 | done | `client/ api/ inference/ registry/ evals/ docs/` + `.github/workflows/ci.yml` running ruff and pytest on every push |
| T-002 | done | Pins in `requirements.txt` and every manifest's `runtime` block. **The plan's assumed versions were wrong**: the artifact references `fasttransform`, so fastai 2.7.x cannot unpickle it. Correct set: python 3.12, torch 2.4.1, torchvision 0.19.1, fastai 2.8.12, fastcore 2.2.23, fasttransform 0.0.5 |
| T-003 | done | `docs/openapi.json`, OpenAPI 3.1, all 7 §3.4 endpoints plus health. CI fails if it drifts |
| T-004 | partial | One command brings up the stack (`uvicorn api.main:app`), but on SQLite and a local image directory rather than compose + Postgres + object store. The storage layer is behind `api/db.py`; the schema is §3.5 verbatim |
| T-005 | done | JSON logs with request IDs (`api/logging_setup.py`); taxonomy as shared constants with per-code message **and** corrective action (`api/taxonomy.py`); one exception handler renders every error path |

## M1 — Inference service

| ID | Status | Notes |
|---|---|---|
| T-101 | done | Pydantic schema, field-level errors, `serving.enabled` rejected without `EVALUATED` at the schema level |
| T-102 | done | `banana-spoilage@0.1.0` registered, SHA-256 `e57e25f6…`, `UNEVALUATED` / `serving: false` |
| T-103 | done | Size → checksum → runtime pins → unpickle, in that order. Test asserts `load_learner` never runs on a checksum mismatch. C-03 fixed with a scoped context manager instead of a process-wide monkeypatch |
| T-104 | done | LRU cache, lazy load, pinning, warm-on-deploy, per-model load lock so concurrent cold requests load once. 200 models through a capacity-8 cache stays at 8 resident |
| T-105 | done | `learn.predict()` in a thread pool. Real-artifact p95 60 ms (NFR-02 budget 400 ms) |
| T-106 | done | Vocab-string mapping. Tested with reversed 2-class and worst-first 3-class vocabs |
| T-107 | done | `/healthz`, `/readyz` (503 until a servable model is resident), `/v1/models` showing what the gate holds back |

## M2 — Evaluation (**hard gate — nothing ships before this**)

| ID | Status | Notes |
|---|---|---|
| T-201 | done (tooling), needs the dataset | **Found a real defect.** See `findings-T-201.md`. Served path is deterministic and reproduces validation-context inference exactly (0.0 delta over 12 images); the `app.py` path random-crops and returns a different answer on every call. Acceptance needs ≥ 200 real images |
| T-202 | partial | `scripts/fetch_eval_set.py` ingests the unused `test/` split into the runner's layout. Not run — needs a Kaggle token or a local copy |
| T-203 | partial | `evals/leakage.py` — dHash over the image and its flips, cross-boundary collision rate as a first-class output. Needs both splits present |
| T-204 | partial | `evals/runner.py` — accuracy, per-class P/R/F1, confusion matrix, reliability diagram, predictions persisted for reuse. Reproducible from one command. Needs an eval set |
| T-205 | **not started — start now** | 100–200 real phone photos, double-labelled. The only task with human latency; nothing else on the critical path compresses it |
| T-206 | partial | Temperature fitted by NLL grid search on a held-out slice, ECE re-measured on the slice it was not fitted on |
| T-207 | partial | Threshold sweep with abstentions counted as misses on the unsafe class; operating point chosen against NFR-08 within the Q-03 budget |
| T-208 | done (tooling) | `evals/promote.py` is the only path that can flip the gate. Refuses on low recall, poor calibration, no viable operating point, or a missing field eval set. Writes the **weakest** eval set's numbers |

## M3 — API service

| ID | Status | Notes |
|---|---|---|
| T-301 | done | Catalog with ETag/304, supported derived from the registry, 10 seed produce types with aliases |
| T-302 | done | Validation, gates, inference, storage, result assembly |
| T-303 | done | Idempotent on `client_request_id`; a retry returns the original result and runs no second inference |
| T-304 | done | History (device-scoped, cursor-paged), delete removes record and image, retention sweep endpoint |
| T-305 | done | Feedback linked to check, model version, confidence and gate outcomes |
| T-306 | done | Demand-signal endpoint for unsupported types |
| T-307 | done | Per-device token bucket, 429 with taxonomy code |
| T-308 | done | Opt-in retention, off by default. Not opted in means the image is **never written to disk** — stricter than NFR-11's 60-minute window and easier to prove |

## M4 — Mobile client

| ID | Status |
|---|---|
| T-401 … T-410 | **not started.** `client/` is empty. The API contract they build against is frozen in `docs/openapi.json`, and every error code has message + corrective-action copy in `api/taxonomy.py` ready for T-406 |

## M5 — Gates

| ID | Status | Notes |
|---|---|---|
| T-501 | done | Variance of Laplacian, computed and recorded on every submission including rejections |
| T-502 | done | Exposure (mean luminance + clipping fraction) and resolution. Exposure is diagnosed **before** blur: a black frame has no edges because it is black, so "too blurry" would send the user to fix the wrong thing |
| T-503 | done, untuned | ImageNet zero-shot against a per-manifest allowlist. Fails open to `UNCERTAIN` in the uncertainty band rather than fabricating a verdict. **Not yet verified against the adversarial set** (shoes, plantains, other fruit, empty counters) that the acceptance criterion requires |
| T-504 | done | `gates` block on every result and every stored check, rejections included |
| T-505 | blocked on telemetry, as designed | Gates ship permissive: scores recorded, only hard failures reject. Thresholds come from the logged distribution |

## M6 — Telemetry

| ID | Status |
|---|---|
| T-601 | partial — structured logs carry latency, verdict, confidence, abstention and gate outcomes; no dashboard |
| T-602 – T-604 | not started |

## M7 — Prove the platform abstraction (P4)

| ID | Status | Notes |
|---|---|---|
| T-701 | done | `docs/model-onboarding-runbook.md`, end to end with a checklist |
| T-702 | **done and passing** | `tests/test_platform_contract.py` registers `mango-ripeness@0.2.0` — different produce, different question, three classes, vocab sorting worst-first — and serves it through the same routes with zero production code changes. Includes a grep asserting no produce name appears in a conditional in `api/`, `inference/` or `registry/` |
| T-703 | done | The same test covers `RIPENESS` flow-through and the FR-08 forward-compatibility criterion |

## M8 — Launch readiness

| ID | Status |
|---|---|
| T-801 – T-806 | not started. T-801's raw material exists: all user-facing copy is centralised in `api/taxonomy.py` and `inference/labelmap.py` |

---

## Open questions still yours to answer (§2.5)

Defaults have been implemented where the plan suggested one. Each is one config
or copy change to reverse.

| ID | Implemented as | Reverse by |
|---|---|---|
| Q-01 | Freshness framing. `question: SPOILAGE` is explicit in every response; guidance never says "ripe" | Registering a `RIPENESS` model — the contract already carries it |
| Q-02 | Opt-in retention, off by default, image never written unless opted in | `retain_image` form field, `RETENTION_DAYS` env var |
| Q-03 | 5–15% abstention budget, enforced by the promotion tool | `--max-abstention` |
| Q-04 | Anonymous device ID via `X-Device-Id` | — |
| Q-05 | Not applicable yet; no client built | — |

**The fourth question in §7 is the one still outstanding: is the M2 gate
genuinely binding?** It is binding in code today — the schema refuses to mark an
unevaluated model servable, the registry refuses to serve one, the API returns
409, and the promotion tool refuses on numbers that miss NFR-08 or NFR-09. If a
bad evaluation would not in practice stop a launch, say so now, because that
decision is currently written into the source.
