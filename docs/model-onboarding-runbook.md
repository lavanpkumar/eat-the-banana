# Model onboarding runbook (T-701)

How to take a trained model from an export file to serving traffic. A person who
did not build this system should be able to follow it end to end. If any step
here requires editing `api/`, `inference/`, or `registry/`, the platform
abstraction has failed and that is the bug to fix first (P4).

Worked example throughout: adding `mango-ripeness`.

---

## 0. Before you start

You need:

- an exported fastai learner (`model.pkl`),
- the exact library versions it was exported with,
- an evaluation set the model has **never** seen,
- ideally a second, field-collected evaluation set (see step 6 — it is what the
  definition of done actually requires).

---

## 1. Pin the runtime

Load the artifact in a clean environment and record what worked.

```bash
.venv/bin/python -c "
from fastai.learner import load_learner
import sys, torch, torchvision, fastai, fastcore
learn = load_learner('model.pkl', cpu=True)
print('vocab', list(learn.dls.vocab))
print(f'python {sys.version_info.major}.{sys.version_info.minor}')
print('torch', torch.__version__.split('+')[0])
print('torchvision', torchvision.__version__.split('+')[0])
print('fastai', fastai.__version__)
print('fastcore', fastcore.__version__)
"
```

> A `ModuleNotFoundError: No module named 'fasttransform'` means the artifact was
> exported by fastai ≥ 2.8 and you are on 2.7.x. This is not hypothetical — it is
> what happened with the banana model. `fastcore` and `fasttransform` are as
> load-bearing for unpickling as `fastai` itself, so both are pinned.

Copy the printed versions into the manifest's `runtime` block. The loader
verifies them at load time and refuses on drift (R-07).

## 2. Place the artifact and compute its checksum

```bash
sha256sum model.pkl
stat -c %s model.pkl
```

`load_learner` executes pickled code. The loader verifies the SHA-256 while the
bytes are still inert and refuses to unpickle on a mismatch (D-05, C-05). No
checksum, no load.

## 3. Author the manifest

Copy `registry/manifests/banana-spoilage-0.1.0.json` and edit. The two fields
that do the heavy lifting:

- **`labels[].vocab`** — the mapping key is the string fastai stored. Never an
  index. A model whose vocab sorts differently (`['overripe','ripe','unripe']`
  sorts the worst class first) must not be able to invert its own meaning
  (D-04, C-01).
- **`evaluation.status`** — start at `UNEVALUATED`, with `serving.enabled:
  false`. The schema will reject any manifest that claims to be servable
  without evaluation numbers. That is P5 as a runtime invariant.

Also set:

- `question` — `SPOILAGE` or `RIPENESS`. The client renders different copy for
  each, and an unrecognised value must degrade gracefully rather than crash
  (FR-08).
- `produce_gate.allow` — ImageNet class names that count as "plausibly this
  produce" for the FR-06 gate. Synonyms of the same physical produce only.
- `thresholds.abstain_below` — a placeholder. Step 7 replaces it with a measured
  value; do not hand-pick it.

Validate:

```bash
.venv/bin/python -c "
from registry.manifest import validate_file
m, errs = validate_file('registry/manifests/mango-ripeness-0.1.0.json')
print(errs or f'{m.key} OK')"
```

## 4. Add the produce type to the catalog

`api/catalog.py`, `SEED_CATALOG`. **Aliases are synonyms, never
near-neighbours** — `kela` is a banana, a plantain is not. Aliasing a
near-neighbour routes an out-of-distribution image into a classifier that has to
answer (R-12). `FORBIDDEN_ALIASES` enforces the known cases; add to it when you
meet a new one.

This is data, not logic. No route changes.

## 5. Prove the served path is the path you measured

```bash
.venv/bin/python -m evals.parity \
  --manifest registry/manifests/mango-ripeness-0.1.0.json \
  --images data/eval/mango-source-test-v1/ripe \
  --limit 200 --out evals/reports/parity-mango.json
```

Must pass before any number below means anything. See
[`findings-T-201.md`](findings-T-201.md) for what this test caught the first
time it was run.

## 6. Build the eval sets

**Source held-out split** (T-202) — whatever split the training run never
touched:

```bash
.venv/bin/python scripts/fetch_eval_set.py --split test
```

**Leakage audit** (T-203) — before trusting any number:

```bash
.venv/bin/python -m evals.leakage \
  --train data/eval/mango-source-train \
  --eval  data/eval/mango-source-test-v1 \
  --out evals/reports/leakage-mango.json
```

Report the collision rate as a first-class output. Datasets built by augmenting
a small number of source photographs routinely leak across splits, and a leaked
split reports a number that does not exist.

**Field set** (T-205) — 100–200 photos on real phones, in kitchen and shop
lighting, at the angles real users use, labelled independently by two people
with disagreements resolved.

> Start this first. It is the only step with human latency, no amount of
> engineering parallelism compresses it, and it is worth more than the other two
> combined because it is the only data that resembles production input.

## 7. Evaluate, calibrate, choose an operating point

```bash
# T-204
.venv/bin/python -m evals.runner \
  --manifest registry/manifests/mango-ripeness-0.1.0.json \
  --eval-set data/eval/mango-source-test-v1 \
  --eval-set-id mango-source-test-v1

# T-206 + T-207
.venv/bin/python -m evals.calibrate \
  --predictions evals/reports/mango-ripeness-0.1.0-mango-source-test-v1.predictions.json \
  --headline-class overripe \
  --out evals/reports/calibration-mango.json
```

The headline metric is recall on the class whose verdict is `DO_NOT_EAT`, not
accuracy (NFR-08). Abstentions count as misses in that recall: from the user's
point of view, "not sure" did not warn them.

Calibrate before thresholding. A model fine-tuned for one epoch is very likely
overconfident, and a threshold over an uncalibrated softmax is a number without
a meaning (R-05).

## 8. Promote

```bash
.venv/bin/python -m evals.promote \
  --manifest registry/manifests/mango-ripeness-0.1.0.json \
  --report evals/reports/mango-ripeness-0.1.0-mango-source-test-v1.report.json \
  --report evals/reports/mango-ripeness-0.1.0-mango-field-v1.report.json \
  --calibration evals/reports/calibration-mango.json
```

This is the only code path permitted to set `EVALUATED` / `serving: true`. It
refuses when:

- headline recall is below 0.95 on **any** eval set (NFR-08),
- ECE after temperature scaling exceeds 0.05 (NFR-09),
- no threshold satisfies NFR-08 within the abstention budget (Q-03),
- there is no field eval set (unless you pass `--allow-source-only`, which is
  for staging).

It writes the **weakest** eval set's numbers into the manifest, never the
flattering one.

**A refusal here is the gate working, not a project failure.** The honest
responses are to retrain with stronger augmentation and more epochs, gather more
field data, or raise the abstention threshold and accept a higher `UNCERTAIN`
rate. Shipping the source-test number while the field number is worse is not on
the list.

## 9. Deploy and verify

```bash
.venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000
curl -s localhost:8000/readyz | jq
curl -s localhost:8000/v1/produce | jq '.items[] | select(.supported)'
```

`/readyz` returns 503 until at least one servable model is resident in the cache
(T-107). Warm-on-deploy loads servable models at boot so the cold load never
lands on a user (NFR-03).

## 10. Rollback

```bash
# Fastest: stop serving, no deploy needed
jq '.serving.enabled = false' registry/manifests/mango-ripeness-0.1.0.json > tmp && mv tmp $_
# then restart, or hit the registry reload path
```

The produce type reverts to `supported: false` in the catalog on the next fetch,
and clients render the unsupported state they already have. Rehearse this in
staging before you need it (T-806).

---

## Checklist

- [ ] Runtime pins recorded from a clean load, in the manifest
- [ ] SHA-256 and byte size in the manifest
- [ ] Labels keyed on vocab strings, every class mapped
- [ ] `question` set; `produce_gate.allow` set
- [ ] Catalog entry added, aliases are synonyms only
- [ ] Parity harness passes on ≥ 200 images
- [ ] Leakage audit run, collision rate recorded
- [ ] Source held-out eval run
- [ ] Field eval set collected, double-labelled, eval run
- [ ] Temperature fitted, ECE ≤ 0.05
- [ ] Threshold chosen by sweep, written by the promotion tool
- [ ] `promote` succeeded; manifest shows EVALUATED / serving true
- [ ] `/readyz` ready; catalog shows the produce type supported
- [ ] Rollback rehearsed
