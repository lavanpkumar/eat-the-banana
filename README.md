# Produce Checker

Advisory produce checks. The app advises; the human decides.

Implementation of [`ripeness-checker-spec-plan.md`](ripeness-checker-spec-plan.md).
Read that first — it is the spec, and everything here traces back to a
requirement ID in it.

**The banana model is not being served.** It is registered, loadable, and held
behind the M2 evaluation gate, because nobody has measured it on data it was not
trained on. `POST /v1/checks` returns `409 PRODUCE_UNSUPPORTED` for banana until
that changes. That is P5 working as designed, not a bug.

## Quick start

```bash
uv venv --python 3.12 .venv
VIRTUAL_ENV=.venv uv pip install -r requirements.txt

.venv/bin/python -m pytest -q              # 93 tests
.venv/bin/python scripts/smoke_real_model.py   # exercises the real 84 MB artifact
.venv/bin/uvicorn api.main:app --port 8000
```

```bash
curl -s localhost:8000/v1/produce | jq
curl -s localhost:8000/v1/models  | jq        # shows what the gate is holding back
curl -s localhost:8000/readyz     | jq
```

## Layout

| Path | What lives there |
|---|---|
| `registry/` | Manifest schema, checksum-gated loader, model registry |
| `inference/` | Gates, model cache, predictor, label mapping, pipeline |
| `api/` | FastAPI service, storage, catalog, taxonomy, rate limiting |
| `evals/` | Parity harness, leakage audit, eval runner, calibration, promotion |
| `scripts/` | Smoke test, OpenAPI export, dataset ingest |
| `docs/` | OpenAPI contract, onboarding runbook, findings |
| `client/` | Empty — the React Native app (M4) is not built |

## The shape of it

```
POST /v1/checks
   ├─ 1. quality gate      blur / exposure / resolution        (FR-05)
   ├─ 2. produce gate      is it actually a banana?            (FR-06)
   ├─ 3. specialist model  learn.predict(), thread pool        (D-08)
   ├─ 4. calibration       temperature scaling, then threshold (T-206)
   └─ 5. label mapping     vocab string -> label / verdict     (D-04)
```

Steps 1, 2, 4 and 5 are the difference between a Gradio demo and a product.

## Things worth knowing

**The parity harness found a real bug.** `app.py` reconstructed the transform
pipeline by hand, which invoked `Resize(method='crop')` outside a validation
context — a random crop instead of a centre crop. The same photo got a different
answer on every press: a 12× spread in the rotten probability on one measured
image, while `learn.predict()` returns the same value every time. Full writeup
in [`docs/findings-T-201.md`](docs/findings-T-201.md).

**The runtime pin was wrong until it was tested.** `model.pkl` references
`fasttransform`, so it was exported by fastai ≥ 2.8 and fastai 2.7.x cannot
unpickle it at all. `fastcore` and `fasttransform` are pinned in the manifest
alongside torch and fastai.

**Gates ship permissive.** Blur, exposure and produce-match compute and record
their scores on every check but only hard failures reject, until T-505 sets
thresholds from the logged distribution. Hardcoding a blur threshold today is
how you discover in month two that it rejects a fifth of real kitchen photos.

**Adding produce type #2 requires no backend code.** New artifact, new manifest,
new catalog row. `tests/test_platform_contract.py` proves it by registering a
three-class `RIPENESS` model whose vocab sorts worst-first, and serving it
through the same routes — including a grep asserting no produce name appears in
a conditional anywhere in the service.

## What is not built

- **M4, the mobile client.** No React Native app.
- **M2's data.** The eval tooling is written and tested; it needs the Kaggle
  `test/` split and a field set to run against. Start the field set now — it is
  the only task with human latency.
- **M6 telemetry**, beyond structured logs and stored gate scores.
- **M8 launch readiness** — load test, legal review, field beta, store listings.

See [`docs/status.md`](docs/status.md) for the task-by-task position.

## The old demo

`app.py` is the original Gradio demo and is superseded by this service. It still
carries C-01 through C-06 and should not be used as a reference — in particular
`demo.launch(share=True)` opens a public tunnel with no auth, rate limit, or
logging.
