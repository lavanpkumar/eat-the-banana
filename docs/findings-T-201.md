# T-201 finding: C-02 is a real defect, and it is worse than "unverified"

**Status:** confirmed on the real artifact, root cause identified, fixed by D-08.
**Date:** 2026-09-09

## What the plan predicted

> **C-02** — Inference reimplements the transform pipeline by calling
> `dls.after_item` / `dls.after_batch` directly instead of `learn.predict()`.
> The DataLoader's train/valid transform context isn't established the way
> `predict()` establishes it, so inference-time preprocessing is not *provably*
> identical to validation-time preprocessing.

The plan rated this as a correctness risk to any quoted accuracy number. That
was the right instinct and it understated the problem.

## What actually happens

`Resize` in fastai is a `RandTransform`, and the exported model uses
`method='crop'`:

```
Resize mro:    ['Resize', 'RandTransform', 'DisplayedTransform', 'Transform']
Resize method: crop
```

A `RandTransform` chooses its behaviour from the pipeline's `split_idx`:
training context (`split_idx=0`) takes a **random** crop, validation context
(`split_idx=1`) takes a **centre** crop. Calling `learn.dls.after_item(img)`
directly — which is what `app.py` does — invokes the pipeline with no
validation context established, so it random-crops.

The consequence is not a small numerical difference. It is that **the demo
returns a different answer every time you press the button on the same photo.**

Measured on `model.pkl`, one fixed image, rotten-class probability:

| Path | Call 1 | Call 2 | Call 3 | Call 4 |
|---|---|---|---|---|
| `learn.predict()` (served, D-08) | 0.00234887 | 0.00234887 | 0.00234887 | 0.00234887 |
| `dls.after_item` direct (`app.py`) | 0.00216810 | 0.00136133 | 0.00064811 | 0.00125828 |

A 12× spread across repeated calls on identical input. On a confident image the
verdict survives; on a borderline image — exactly the images where the
abstention threshold decides the answer — it will not.

## Proof of the root cause

Setting the validation context by hand makes the manual path reproduce
`learn.predict()` **exactly**, bit for bit, and makes it deterministic:

```
served                     : 0.0023488733
manual split_idx=1 (valid) : [0.0023488733, 0.0023488733, 0.0023488733]
manual split_idx=0 (train) : [0.0029973139, 0.0043157781, 0.0003727962]
```

So the two implementations are the same computation. Only the transform context
differed, and that difference was silent.

## Why this matters beyond the demo

1. **Every number the notebook produced described a different computation than
   `app.py` performed.** The validation loop runs in validation context; the
   demo did not. Fact 2 in the plan says you do not know how good the model is;
   this says you did not even know what the served model *was*.
2. **It would have poisoned M2.** Had the eval runner reused the `app.py`
   pipeline, the measured accuracy, the fitted temperature, and the chosen
   threshold would all have been fitted to random crops and then applied to a
   different distribution in production.
3. **It is invisible without this test.** Nothing crashes. Nothing logs. The
   probabilities look plausible. The only symptom is that the answer changes,
   and a user who presses the button twice is unlikely to be believed.

## Resolution

- The served path calls `learn.predict()` (D-08, `inference/predictor.py`),
  which establishes the validation context itself. Deterministic, and provably
  the same path fastai's own validation uses.
- `predict_manual()` is retained **only** as the comparison arm of the parity
  harness, with a `split_idx` argument so the harness can measure all three
  quantities that matter.
- `evals/parity.py` now reports:
  1. served vs validation-context manual — **must** match to tolerance (gates
     the exit code);
  2. served vs the legacy `app.py` path — the divergence, quantified;
  3. the legacy path against itself — the non-determinism, quantified.

Smoke run over 12 images:

```json
"served_vs_validation_context": { "max_abs_prob_delta": 0.0, "label_mismatch_count": 0 },
"served_vs_legacy_app_py":      { "max_abs_prob_delta": 0.00013042, "label_flips": 0 },
"legacy_self_determinism":      { "images_that_changed_answer_on_a_second_call": 1 }
```

These are synthetic images with little high-frequency detail, so the crop
matters less than it does on a real photograph — the 12× spread above came from
a more detailed image. Re-run against `banana-source-test-v1` and
`banana-field-v1` when they exist; T-201's acceptance criterion is ≥ 200 images.

## Open item

`app.py` at the repository root still contains the original path and still calls
`demo.launch(share=True)` (C-04). It has been left as-is because it is the
existing demo, but it should not be treated as a reference implementation, and
anything it printed in the past should be re-derived through the served path.
