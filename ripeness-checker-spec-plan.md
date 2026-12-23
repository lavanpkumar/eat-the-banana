# Produce Checker — Spec-Driven Development Plan

**Version:** 0.1 (draft for review)
**Status:** Pre-implementation. Nothing is built.
**Scope of v1:** One produce type (banana), one trained model (the uploaded `model.pkl`), full mobile app around it.

This document follows the spec-driven sequence: **Constitution → Specification (what/why) → Plan (how) → Tasks (ordered, testable)**. The specification layer deliberately contains no technology choices. If you disagree with a technology in the Plan, you should be able to swap it without touching the Specification.

---

## 0. Ground truth: what you actually have

Everything below was read from the uploaded artifacts, not assumed. This is the foundation the whole plan rests on.

### 0.1 The training run (`eat-the-banana.ipynb`)

| Item | Value |
|---|---|
| Source dataset | Kaggle `sriramr/fruits-fresh-and-rotten-for-classification` |
| Folders used | `train/freshbanana`, `train/rottenbanana` only |
| Split | `valid_pct=0.2`, `seed=42`, random split of the **train** folder |
| Held-out `test/` folder | **Copied? No. Used? No.** Never touched |
| Item transform | `Resize(224)` |
| Architecture | `vision_learner(dls, resnet34)`, ImageNet-pretrained |
| Training | `fine_tune(1)` — 1 frozen epoch + 1 unfrozen epoch |
| Metric | `error_rate` |
| Export | `learn.export('model.pkl')` |

### 0.2 The artifact (`model.pkl`)

Read by disassembling the pickle without executing it:

| Item | Value |
|---|---|
| Size | 84 MB |
| Backbone | `torchvision.models.resnet34` + fastai head (`AdaptiveConcatPool2d` → `Flatten` → `BatchNorm1d` → `Dropout` → `Linear`) |
| Outputs | `n_out = 2` |
| Vocab | `['freshbanana', 'rottenbanana']` — index 0 is fresh, index 1 is rotten |
| Preprocessing | Resize to `(224, 224)`, `method='crop'`, ImageNet normalization |
| Loss / optimizer | `CrossEntropyLossFlat` / `Adam` |
| Recorded metrics in export | `final_record = [None, None]` — **the artifact carries no evaluation numbers at all** |
| Serialization | Python pickle via cloudpickle, `PosixPath` objects baked in (exported on Linux) |

### 0.3 The three facts that shape this entire plan

**Fact 1 — The model answers a different question than the product asks.**
The product is a *ripeness* checker. The model is a *spoilage* classifier: fresh vs rotten. "Unripe green banana" and "perfectly ripe yellow banana" both fall into `freshbanana`. The model has no vocabulary for underripe. Shipping this as "ripeness" would be inaccurate, and the inaccuracy is user-visible on day one (a rock-hard green banana returns "Eat!"). The spec resolves this by making the *question type* a first-class field in the API rather than by pretending the model does something it doesn't. See FR-08 and D-03.

**Fact 2 — You have no idea how good the model is, and neither do I.**
There is no held-out evaluation. The 20% validation split was drawn randomly from the same folder the training images came from, and that dataset is widely reported to contain augmented variants (rotations, flips) of the same source photographs. If augmented siblings straddled the split, the validation error rate was optimistic — and in any case the export preserved no number. Meanwhile a genuinely untouched `test/` split exists in the source dataset and was never used. This is the single cheapest, highest-value fix in the plan (Milestone M2), and M2 is a **hard gate** before any beta.

**Fact 3 — The model cannot say "that isn't a banana."**
A two-class softmax over `[freshbanana, rottenbanana]` will return a confident answer for a photo of a shoe. Because the product design has the *user* declare the produce type, every mismatch (user types "banana", photographs a plantain) hits the banana model and gets a fluent, wrong, food-safety-adjacent answer. The spec therefore requires gates *in front of* the classifier, not just a confidence threshold behind it. See FR-05, FR-06.

### 0.4 Carry-over defects in `app.py`

These are not blockers for a demo, but each becomes a real bug at platform scale. They are tracked as tasks, not left as folklore.

| ID | Finding | Why it matters at N models |
|---|---|---|
| C-01 | `categories = ("Eat!", "Don't Eat!")` zipped positionally against `probs` | Hardcodes "vocab index 0 = good". Breaks the moment a model's vocab sorts differently (e.g. `['overripe','ripe','unripe']` sorts to overripe-first). Fixed by manifest-driven label mapping (D-04) |
| C-02 | Inference reimplements the transform pipeline by calling `dls.after_item` / `dls.after_batch` directly instead of `learn.predict()` | The DataLoader's train/valid transform context isn't established the way `predict()` establishes it, so inference-time preprocessing is not *provably* identical to validation-time preprocessing. Any accuracy number measured in the notebook may not describe what the server actually computes. Needs an explicit parity test (T-201) |
| C-03 | `pathlib.WindowsPath = pathlib.PosixPath` global monkeypatch | Process-wide mutation of the stdlib to work around pickled paths. Harmless on a Linux server, but it should not ship — it silently corrupts path handling for anything else in the process |
| C-04 | `demo.launch(share=True)` | Opens a public tunnel with no auth, no rate limit, no logging. Fine for a demo, not a backend |
| C-05 | `load_learner()` unpickles arbitrary Python | Deserializing a pickle executes code. Acceptable when you built the file; unacceptable as a general "load whatever is in the model bucket" mechanism. Requires checksum pinning (D-05) |
| C-06 | Model loaded once at import into a single global | No versioning, no eviction, no health check, no way to hold 20 models × 84 MB |

---

## 1. Constitution

Non-negotiable principles. Every requirement, design decision, and task below must be traceable to at least one. If a proposed change violates one of these, the change loses.

- **P1 — Under-claim, never over-claim.** This app influences whether someone eats something. A false "safe to eat" is far more costly than a false "don't eat." Every threshold, metric, and piece of copy is tuned around that asymmetry.
- **P2 — Abstain instead of guessing.** "I'm not sure, here's why" is a first-class, fully designed result state, not an error path.
- **P3 — The model never has the last word.** Copy always defers to the user's own senses. The app advises; the human decides.
- **P4 — Adding produce type #2 must require zero backend code changes.** New produce = new artifact + new manifest + config. If it requires an `if produce == "mango"` anywhere, the abstraction failed.
- **P5 — No number goes in front of a user unless it was measured on data the model never trained on.** Consequence: nothing ships until M2 completes.
- **P6 — Every requirement carries a machine-checkable acceptance test.** A requirement you can't fail is a requirement you can't verify.
- **P7 — The photo belongs to the user.** Retention is opt-in, purpose-limited, and revocable.

---

## 2. Specification (WHAT and WHY)

No technology in this section by design.

### 2.1 Users and primary journey

**Primary persona — "Home cook, mid-decision."** Standing at a counter or in a shop, holding something, deciding whether to use it, buy it, or bin it. Wants an answer in seconds. Will not read instructions. May be on poor connectivity in a shop basement.

**Happy path:**
1. Opens app, lands directly on capture (no home screen tax).
2. Takes or picks a photo.
3. Types into a search field; a list of produce types filters as they type; taps one.
4. Waits (with honest progress feedback).
5. Sees a verdict, a confidence indication, and a plain-language explanation of what that means.
6. Optionally tells the app whether it was right.

### 2.2 Functional requirements

Each has an ID, a statement, and acceptance criteria.

---

**FR-01 — Image capture**
The user can supply a photo by camera or by picking from their library.

*Acceptance:*
- Given camera permission is granted, when the user opens the app, then the camera viewfinder is the first interactive surface.
- Given permission is denied, when the user opens the app, then library import remains available and a non-blocking explanation of the permission is shown.
- Given a photo is captured, when it is prepared for upload, then it is downscaled so the longest edge is ≤ 1024 px and encoded as JPEG at quality ≥ 80.
- Given EXIF orientation is set, when the image is prepared, then the rotation is baked into the pixels and the EXIF orientation tag is normalized. *(Rationale: the model center-crops. An unrotated portrait photo crops to the wrong region.)*
- Given the image contains EXIF GPS or device identifiers, when it is prepared, then those tags are stripped before it leaves the device. *(P7)*

---

**FR-02 — Produce selection by search**
The user identifies the produce via a searchable list.

*Acceptance:*
- Given the catalog is loaded, when the user types ≥ 1 character, then matching entries appear within 100 ms, ranked by prefix match, then substring match, then alias match.
- Given a produce type has aliases (`aubergine`/`eggplant`, `capsicum`/`bell pepper`, `kela`/`banana`), when the user types any alias, then the canonical entry appears.
- Given the catalog contains entries with no trained model, when they are displayed, then they are visibly marked as unsupported and cannot be submitted.
- Given the user selects an unsupported entry, when they tap it, then they are offered a "notify me when this is added" action, and no inference is attempted.
- Given the user's query matches nothing, when results are empty, then an explicit "we don't support that yet" state is shown, not a blank list.
- Given no produce type is selected, when the user attempts to submit, then submission is blocked with an inline prompt.

> **v1 reality:** the catalog ships with banana as the only supported entry. The unsupported-entry path is therefore the *common* path in v1 and must be designed as a real screen, not a stub. It is also the highest-signal demand data you will collect (FR-11).

---

**FR-03 — Submission and result delivery**
A photo plus a produce type yields a result.

*Acceptance:*
- Given a valid photo and produce type, when the user submits, then a result or an explicit failure state is presented within the NFR-01 latency budget.
- Given the network is unavailable, when the user submits, then the request is queued locally, the user is told it is queued, and it is retried automatically on reconnect.
- Given the request fails, when the failure is transient, then retry is offered without requiring the user to re-take the photo.
- Given a result is produced, when it is displayed, then it names the produce type that was evaluated, so a mis-tap is visible to the user.

---

**FR-04 — Result presentation**
Results are presented as an advisory, with the uncertainty visible.

*Acceptance:*
- Given a confident result, when it is shown, then it contains: a verdict, the assessed produce type, a confidence indication, and one line of plain-language guidance.
- Given confidence is below the model's configured threshold, when the result is shown, then the verdict is `UNCERTAIN` and the guidance explains what to do (retake with better light, or judge by smell and touch). *(P2)*
- Given any verdict at all, when it is shown, then advisory framing is present and is not dismissible or collapsible. *(P3)*
- Given a `DO_NOT_EAT` verdict, when it is shown, then no confidence value is presented in a way that invites the user to discount it. *(P1)*
- Given the model answers the spoilage question rather than the ripeness question, when the result is shown, then the copy states what was assessed (spoilage) and explicitly does not claim to assess ripeness. *(Fact 1, FR-08)*

---

**FR-05 — Image quality gate**
Unusable photos are rejected before inference, with an actionable reason.

*Acceptance:*
- Given an image below the minimum resolution, when it is submitted, then it is rejected with `IMAGE_TOO_SMALL` and the user is asked to retake.
- Given an image whose blur score falls below threshold, when it is submitted, then it is rejected with `IMAGE_BLURRY`.
- Given an image that is severely under- or over-exposed, when it is submitted, then it is rejected with `IMAGE_BAD_EXPOSURE`.
- Given a rejection, when it is shown, then it names the specific problem and the corrective action. Never a generic "invalid image."
- Given the gate rejects an image, when the event is logged, then the computed scores are retained for threshold tuning. *(Thresholds are calibrated in T-505, not guessed.)*

---

**FR-06 — Produce-match gate**
The system verifies the photo plausibly contains the produce the user declared, before consulting the specialist model.

*Acceptance:*
- Given the user declared "banana" and the image contains no banana, when it is submitted, then the result is `PRODUCE_MISMATCH` naming what was expected, and the specialist model is **not** invoked.
- Given the gate is uncertain whether the produce matches, when it resolves, then it fails open to `UNCERTAIN` rather than fabricating a verdict.
- Given the gate passes, when the specialist model runs, then the gate's own confidence is recorded alongside the result for later analysis.

*This is the requirement that makes the "user declares the type" design safe. Without it, the declaration is an unchecked assertion routed straight into a two-class classifier that must answer.* See D-06 for the implementation options and the v1 fallback.

---

**FR-07 — Produce catalog**
The set of produce types and their support status is served from the backend, not compiled into the app.

*Acceptance:*
- Given a new model is registered server-side, when a client next fetches the catalog, then the new produce type appears as supported without an app store release. *(P4)*
- Given the client is offline, when the catalog is needed, then the last-known catalog is used from cache.
- Given the catalog changes, when a client holds a stale cache, then the client can detect staleness cheaply (version or ETag) without downloading the whole catalog.

---

**FR-08 — Question-type transparency**
Every model declares which question it answers, and the answer surfaces that.

*Acceptance:*
- Given a model of question type `SPOILAGE`, when a result is returned, then the response carries `question: "SPOILAGE"` and the UI describes it as a freshness check.
- Given a model of question type `RIPENESS`, when a result is returned, then the response carries `question: "RIPENESS"` and may return a graded label.
- Given a client receives a question type it does not recognize, when it renders, then it degrades to showing the verdict and guidance without crashing. *(Forward compatibility: v1 clients must survive a v2 ripeness model.)*

---

**FR-09 — Abstention**
The system declines to answer when it should.

*Acceptance:*
- Given the calibrated confidence is below the model's manifest threshold, when the result is assembled, then `verdict = UNCERTAIN` and `abstained = true`.
- Given abstention occurs, when it is logged, then the raw probabilities and the reason are retained for threshold review.
- Given a model has not passed M2 evaluation, when it is requested, then it is not served at all. *(P5)*

---

**FR-10 — Result history**
The user can see their recent checks.

*Acceptance:*
- Given a completed check, when the user opens history, then it appears with timestamp, produce type, verdict, and thumbnail.
- Given the user deletes a history entry, when deletion is confirmed, then the image and its record are removed from the backend within 24 hours. *(P7)*
- Given the user has not opted into retention, when a check completes, then the server-side image is deleted after processing and only the metadata row survives.

---

**FR-11 — Feedback capture**
The user can tell the app it was wrong. This is the training-data flywheel and the only real-world signal in the system.

*Acceptance:*
- Given any result, when it is shown, then a lightweight correct/incorrect control is present.
- Given the user marks a result incorrect, when they do, then they may optionally supply the correct answer.
- Given feedback is submitted, when it is stored, then it is linked to the result, the model version, the confidence, and the gate outcomes.
- Given the user requested a produce type that is unsupported, when they tap notify-me, then the request is recorded as demand signal for model roadmap prioritization.

---

**FR-12 — Onboarding and expectation-setting**
First-run explains the boundary of what the app does.

*Acceptance:*
- Given a first launch, when onboarding runs, then it states in one screen: what the app checks, what it does not check, and that it is advisory.
- Given onboarding has been completed, when the app launches again, then it goes straight to capture.

### 2.3 Non-functional requirements

| ID | Requirement | Target | How verified |
|---|---|---|---|
| NFR-01 | End-to-end latency, capture-to-result, warm model, 4G | p50 ≤ 2.0 s, p95 ≤ 4.0 s | Load test + real-device field test |
| NFR-02 | Server inference time, warm model, excluding network | p95 ≤ 400 ms | Service benchmark |
| NFR-03 | Cold model load (84 MB artifact from object storage into memory) | ≤ 8 s, and never on the user's critical path | Warm-on-deploy + synthetic probe |
| NFR-04 | Availability of the inference API | 99.5% monthly | Uptime monitoring |
| NFR-05 | Concurrent model capacity per inference node | ≥ 8 resident models without OOM | Memory soak test |
| NFR-06 | Upload payload size | ≤ 500 KB typical | Client instrumentation |
| NFR-07 | App cold start to viewfinder | ≤ 1.5 s on a mid-tier device | Device profiling |
| NFR-08 | Recall on the ROTTEN class at the shipped threshold | ≥ 0.95 on held-out data | M2 evaluation gate (P1) |
| NFR-09 | Calibration error (ECE) after temperature scaling | ≤ 0.05 | M2 evaluation gate |
| NFR-10 | Accessibility | WCAG 2.1 AA for contrast; screen-reader labels on all controls; verdict never conveyed by colour alone | Audit |
| NFR-11 | Image retention when not opted in | Deleted within 60 minutes of processing | Automated retention job + audit log |

**NFR-08 deserves emphasis.** Overall accuracy is the wrong headline metric here. A model that is 97% accurate but misses one rotten banana in ten is a worse product than a 92%-accurate model that catches 98% of rotten ones. Tune the threshold for rotten-class recall and accept the false-alarm cost. That is P1 expressed as a number.

### 2.4 Explicitly out of scope for v1

- Any produce type other than banana having a working model.
- Grading beyond the model's two classes (no "ripe in 2 days" prediction).
- Multiple items in one photo; the spec assumes one subject.
- On-device inference.
- Accounts, social features, sharing, shopping lists, recipes.
- Non-English localisation (though FR-02 aliases anticipate it).
- Any claim about food safety, allergens, pathogens, or mould species.

### 2.5 Open questions requiring your decision

| ID | Question | Why it blocks | Suggested default |
|---|---|---|---|
| Q-01 | Do you want the product framed as "freshness" for v1, or do you want to hold launch until a genuine ripeness model exists? | Determines all UI copy and app store positioning | Ship as freshness; build ripeness taxonomy into the API now (D-03) so the pivot costs nothing later |
| Q-02 | Is retaining user photos for retraining acceptable to you, and under which jurisdiction's rules? | Determines the consent flow and the retention job | Opt-in only, off by default |
| Q-03 | What is the abstention budget? An `UNCERTAIN` rate above ~15% feels broken to users; below ~2% suggests the threshold is too permissive | Sets the operating point in M2 | Target 5–10%, revisit with real data |
| Q-04 | Anonymous use, or accounts? | Determines whether history syncs across devices | Anonymous device ID for v1 |
| Q-05 | Which platforms at launch? | Determines client stack in D-01 | Both, via cross-platform |

---

## 3. Plan (HOW)

### 3.1 Architecture

```
┌─────────────────┐
│  Mobile client  │  capture · downscale · EXIF strip · produce search · queue
└────────┬────────┘
         │ HTTPS
┌────────▼────────┐
│   API service   │  auth · rate limit · validation · catalog · history · feedback
└────────┬────────┘
         │
   ┌─────▼─────────────────────────────────┐
   │  Inference service                    │
   │  ┌─────────────────────────────────┐  │
   │  │ 1. Quality gate    (FR-05)      │  │  blur / exposure / resolution
   │  │ 2. Produce gate    (FR-06)      │  │  is it actually a banana?
   │  │ 3. Specialist model             │  │  ← your model.pkl lives here
   │  │ 4. Calibration + threshold      │  │  temperature scaling → verdict
   │  │ 5. Manifest label mapping       │  │  vocab string → normalized label
   │  └─────────────────────────────────┘  │
   │  Model cache: LRU, lazy-load, pinned  │
   └───────────┬───────────────────────────┘
               │
   ┌───────────▼───────────┐   ┌──────────────┐   ┌────────────────┐
   │ Model registry (blob) │   │  Object store │   │   Database     │
   │ artifacts + manifests │   │    images     │   │ catalog·checks │
   └───────────────────────┘   └──────────────┘   │ feedback·models│
                                                  └────────────────┘
```

Steps 1, 2, 4, and 5 are the entire difference between a Gradio demo and a product. Step 3 is the part you already have.

### 3.2 Technology decisions

| ID | Decision | Choice | Rationale | Alternatives rejected |
|---|---|---|---|---|
| D-01 | Mobile client | React Native (Expo) | One codebase; camera/filesystem/queue libraries are mature; JS talent is easy to hire | Flutter (fine, choose it if the team knows Dart); native ×2 (twice the work for no v1 benefit) |
| D-02 | Backend | Python (FastAPI) | The model is fastai. Any non-Python backend means either a second service or an ONNX export you haven't validated. Keep the runtime identical to the training runtime | Node/Go BFF (adds a hop for no v1 gain) |
| D-03 | Result contract | `question` + `label` + `verdict` triple | Lets a `SPOILAGE` model and a future `RIPENESS` model share one API without a breaking change. Directly resolves Fact 1 | Boolean `is_edible` (locks you out of graded ripeness forever) |
| D-04 | Label mapping | Per-model manifest, keyed on **vocab string** not index | Kills C-01 permanently. Index-based mapping is a latent bug in every future model | Convention-based (`index 0 = good`) — fragile and unenforceable |
| D-05 | Artifact loading | SHA-256 pinned in manifest, verified before unpickle; registry write access restricted | `load_learner` executes pickled code (C-05). Checksum + restricted writes is the minimum control | Unrestricted bucket load (unacceptable) |
| D-06 | Produce-match gate | ImageNet-pretrained classifier (or CLIP zero-shot) mapping to a produce allowlist per type | Reuses a general model you already implicitly depend on; no new dataset needed | Per-produce detector (requires data you don't have); confidence-only rejection (doesn't work — a shoe gets a confident banana score) |
| D-07 | Model serving topology | Single inference service, lazy-load + LRU cache | At v1 there is one model. The cache is what makes P4 true at N=20 without re-architecting | One container per model (operationally heavy at N=20); load-all-at-boot (84 MB × N of RAM) |
| D-08 | Inference call path | `learn.predict()` inside a thread pool, behind a parity test | Removes C-02's ambiguity by using the path fastai's own validation uses. Thread pool because `predict` is blocking and FastAPI is async | Manual pipeline reconstruction (what `app.py` does — fast, but unverified) |
| D-09 | Async vs sync API | Synchronous `POST /checks` returning the result | Inference is sub-second. A job queue adds latency and complexity for no user benefit at this scale | Job + poll (revisit only if p95 exceeds NFR-01) |

### 3.3 The model manifest

This is the load-bearing artifact of the whole plan. It is what turns "a banana script" into "a platform," and it is what P4 is enforced by.

```jsonc
{
  "model_id": "banana-spoilage",
  "version": "0.1.0",
  "produce_ids": ["banana"],

  "artifact": {
    "uri": "models/banana-spoilage/0.1.0/model.pkl",
    "sha256": "<computed at registration, verified at load>",
    "size_bytes": 88080384,
    "format": "fastai-learner-pkl"
  },

  "runtime": {
    "python": "3.10",
    "torch": "<pinned>",
    "fastai": "<pinned>",
    "torchvision": "<pinned>"
  },

  "preprocessing": {
    "resize": 224,
    "method": "crop",
    "normalize": "imagenet"
  },

  "question": "SPOILAGE",

  "labels": [
    { "vocab": "freshbanana",  "label": "FRESH",  "verdict": "EAT",         "display": "Looks fresh" },
    { "vocab": "rottenbanana", "label": "ROTTEN", "verdict": "DO_NOT_EAT",  "display": "Looks spoiled" }
  ],

  "calibration": { "temperature": null },
  "thresholds":  { "abstain_below": 0.75 },

  "evaluation": {
    "eval_set_id": null,
    "evaluated_at": null,
    "accuracy": null,
    "rotten_recall": null,
    "ece": null,
    "status": "UNEVALUATED"
  },

  "serving": { "enabled": false }
}
```

Two fields do heavy lifting:

- **`labels[].vocab`** — the mapping key is the string fastai stored (`freshbanana`), so label order can never silently shift. C-01 cannot recur.
- **`evaluation.status`** — the registry refuses to serve a model whose status is `UNEVALUATED`. P5 becomes a runtime invariant rather than a promise. Your banana model starts life as `UNEVALUATED` and `serving: false`, and M2 is what flips it.

Note that the `runtime` block matters more than it looks: the artifact is a cloudpickle of live fastai objects with `PosixPath` instances inside. Mismatched library versions produce unpickling failures or, worse, silent behavioural drift. Pin them, and make the pin part of the manifest so a load-time mismatch is a loud error rather than a mystery.

### 3.4 API contract (v1)

```
GET  /v1/produce                          → catalog (ETag-cacheable)
POST /v1/checks       multipart           → result
GET  /v1/checks/{id}                      → single result
GET  /v1/checks?limit=&cursor=            → history
POST /v1/checks/{id}/feedback             → correctness feedback
DELETE /v1/checks/{id}                    → delete check + image
POST /v1/produce/{id}/requests            → demand signal for unsupported type
```

**`GET /v1/produce`**

```json
{
  "version": "2026-08-26T10:00:00Z",
  "items": [
    { "id": "banana", "display": "Banana", "aliases": ["kela", "plantain?"],
      "supported": true, "question": "SPOILAGE" },
    { "id": "mango", "display": "Mango", "aliases": ["aam"],
      "supported": false, "question": null }
  ]
}
```

> The `"plantain?"` alias is a trap and should **not** ship. A plantain is not a banana as far as this model is concerned, and aliasing it routes an out-of-distribution image into a confident classifier. Aliases must be synonyms for the same physical produce, never near-neighbours. Worth writing down as a catalog authoring rule.

**`POST /v1/checks`** — `multipart/form-data`: `image` (JPEG), `produce_id` (string), `client_request_id` (UUID, for idempotent retry).

Success:
```json
{
  "check_id": "chk_01J...",
  "produce_id": "banana",
  "question": "SPOILAGE",
  "label": "ROTTEN",
  "verdict": "DO_NOT_EAT",
  "confidence": 0.94,
  "abstained": false,
  "guidance": "This banana shows signs of spoilage. Check for off smells before using it.",
  "advisory": "This is a guide, not a food-safety guarantee. Trust your own senses.",
  "model": { "id": "banana-spoilage", "version": "0.1.0" },
  "gates": { "quality": "PASS", "produce_match": "PASS", "produce_match_confidence": 0.88 },
  "created_at": "2026-08-26T10:03:11Z"
}
```

Abstention (HTTP 200, not an error — abstention is a result):
```json
{
  "check_id": "chk_01J...",
  "produce_id": "banana",
  "question": "SPOILAGE",
  "label": null,
  "verdict": "UNCERTAIN",
  "confidence": 0.61,
  "abstained": true,
  "abstain_reason": "LOW_CONFIDENCE",
  "guidance": "Not confident enough to call this one. Try better lighting, or judge by smell and firmness."
}
```

**Error taxonomy** (every code maps to specific UI copy and a specific corrective action):

| HTTP | Code | Trigger |
|---|---|---|
| 400 | `IMAGE_TOO_SMALL` | Below minimum resolution |
| 400 | `IMAGE_BLURRY` | Blur score below threshold |
| 400 | `IMAGE_BAD_EXPOSURE` | Under/over-exposed |
| 400 | `IMAGE_UNREADABLE` | Decode failure |
| 400 | `PRODUCE_MISMATCH` | FR-06 gate rejected |
| 404 | `PRODUCE_UNKNOWN` | Not in catalog |
| 409 | `PRODUCE_UNSUPPORTED` | In catalog, no serving model |
| 429 | `RATE_LIMITED` | Abuse control |
| 503 | `MODEL_UNAVAILABLE` | Load failure or checksum mismatch |

### 3.5 Data model

```
produce_types  (id PK, display, aliases[], created_at)
models         (id PK, version, produce_id FK, manifest JSONB, sha256,
                eval_status, serving_enabled, registered_at)
checks         (id PK, device_id, produce_id, model_id, model_version,
                image_uri NULLABLE, question, label, verdict, confidence,
                raw_probs JSONB, abstained, abstain_reason,
                quality_gate JSONB, produce_gate JSONB,
                latency_ms, created_at, retain_until)
feedback       (id PK, check_id FK, was_correct, corrected_label,
                note, created_at)
produce_requests (id PK, device_id, requested_text, resolved_produce_id
                  NULLABLE, created_at)
eval_sets      (id PK, name, description, item_count, created_at)
eval_runs      (id PK, model_id, model_version, eval_set_id, metrics JSONB,
                confusion JSONB, threshold, temperature, created_at)
```

`checks.raw_probs` is not decoration. Storing the pre-threshold distribution means you can re-tune the abstention threshold retrospectively against real traffic, without re-running inference. Do it from day one.

### 3.6 Evaluation strategy (the M2 gate)

This is the part of the plan that converts an unknown-quality model into a shippable one.

**Step 1 — Build a true held-out set.** The source dataset's `test/freshbanana` and `test/rottenbanana` folders were never used. Use them. Register as `eval_set: banana-source-test-v1`.

**Step 2 — Check for leakage before trusting anything.** Perceptual-hash every training image and every eval image; report near-duplicate collisions across the boundary. If that dataset's augmented variants are split across train and test, your numbers are inflated and you need to know that *before* you quote them. Report the collision rate as a first-class output of the eval run, not a footnote.

**Step 3 — Build a small field set.** 100–200 photos taken on actual phones, in kitchen and shop lighting, at the angles real users use, labelled by two people independently with disagreements resolved. This is small, tedious, and worth more than the other two steps combined: it is the only data that resembles production input. Register as `eval_set: banana-field-v1`.

**Step 4 — Report the metrics that matter.** Per eval set: accuracy, precision/recall/F1 per class, the full confusion matrix, and the reliability diagram. Headline metric is **rotten-class recall** (NFR-08), not accuracy.

**Step 5 — Calibrate.** Fit a single temperature parameter on a held-out slice, then re-measure ECE. A resnet34 fine-tuned for one epoch is very likely overconfident; the raw softmax value is not a probability you should show a user or threshold against.

**Step 6 — Choose the operating point.** Sweep the abstention threshold, plot rotten-recall against abstention rate, pick the point that satisfies NFR-08 within the Q-03 abstention budget. Write the chosen value into the manifest.

**Step 7 — Flip the gate.** Write metrics into `evaluation`, set `status: EVALUATED`, set `serving: true`. Only now can the model be served.

**If Step 4 shows field-set recall well below the source-test recall** — which is a realistic outcome — the honest responses are: retrain with stronger augmentation and more epochs, gather more field data, or raise the abstention threshold and accept a higher `UNCERTAIN` rate. All three are acceptable. Shipping the number from the source test set while the field number is worse is not.

---

## 4. Tasks

Ordered. Each has an ID, a deliverable, and an acceptance test. Dependencies in brackets.

### M0 — Foundations

| ID | Task | Acceptance |
|---|---|---|
| T-001 | Monorepo scaffold: `client/`, `api/`, `inference/`, `registry/`, `evals/`, `docs/` | CI runs lint + tests on every push |
| T-002 | Pin the runtime: exact Python, torch, torchvision, fastai versions that load the artifact cleanly | `load_learner` succeeds in a clean container; versions recorded for the manifest `runtime` block |
| T-003 | Freeze the API contract as OpenAPI 3.1 from §3.4 | Spec validates; client and server types generate from it |
| T-004 | Local dev environment (compose: API, inference, Postgres, object store) | One command brings up a working stack |
| T-005 | Structured logging, request IDs, error taxonomy from §3.4 as shared constants | Every error path emits a taxonomy code |

### M1 — Inference service on the banana model

| ID | Task | Acceptance |
|---|---|---|
| T-101 | Manifest schema + validator (§3.3) | Invalid manifests rejected with field-level errors |
| T-102 | Author `banana-spoilage@0.1.0` manifest; compute SHA-256; register with `status: UNEVALUATED`, `serving: false` | Registry lists the model; serving refuses it [T-101] |
| T-103 | Registry loader: fetch → verify checksum → verify runtime pins → `load_learner` | Checksum mismatch raises before unpickling. Resolves C-05 [T-102] |
| T-104 | LRU model cache with configurable capacity, lazy load, warm-on-deploy | Memory soak with N stub models stays flat; NFR-05 [T-103] |
| T-105 | Inference wrapper using `learn.predict()` in a thread pool (D-08) | Concurrent requests don't block the event loop. Resolves C-02, C-03, C-04 [T-104] |
| T-106 | Manifest-driven label mapping: vocab string → label/verdict/display | Unit test with a deliberately reordered vocab still maps correctly. Resolves C-01 [T-105] |
| T-107 | Health/readiness endpoints reporting per-model load state | Readiness false until at least one serving model is resident |

### M2 — Evaluation and calibration (**HARD GATE — nothing ships before this**)

| ID | Task | Acceptance |
|---|---|---|
| T-201 | **Parity harness.** Assert the served inference path reproduces `learn.predict()` outputs to within float tolerance across ≥ 200 images | Zero mismatches. This is what makes every subsequent number trustworthy [T-105] |
| T-202 | Ingest the unused source `test/` split as `banana-source-test-v1` | Eval set registered with item count and class balance |
| T-203 | Perceptual-hash leakage audit, train vs eval | Collision rate reported; result recorded on the eval run [T-202] |
| T-204 | Eval runner: accuracy, per-class P/R/F1, confusion matrix, reliability diagram; writes an `eval_runs` row | Reproducible from a single command [T-201, T-202] |
| T-205 | Collect and label `banana-field-v1` (100–200 real phone photos, double-labelled) | Inter-annotator agreement reported; disagreements resolved |
| T-206 | Temperature scaling; re-measure ECE | ECE ≤ 0.05 (NFR-09) [T-204] |
| T-207 | Threshold sweep; select operating point satisfying NFR-08 within the Q-03 budget | Recall/abstention curve produced; chosen threshold justified [T-206] |
| T-208 | Write metrics, temperature, and threshold into the manifest; flip `status: EVALUATED`, `serving: true` | Serving refuses any model still `UNEVALUATED` [T-207] |

> If T-204/T-205 show the model doesn't clear NFR-08, **stop and retrain**. That branch is expected and is not a project failure — it is the gate doing its job. Budget for one retrain cycle in the schedule rather than treating it as a slip.

### M3 — API service

| ID | Task | Acceptance |
|---|---|---|
| T-301 | Catalog endpoint with ETag; banana supported, seed set of unsupported entries with aliases | FR-07 acceptance passes [T-003] |
| T-302 | `POST /v1/checks`: validation, storage, inference call, result assembly | FR-03 acceptance passes [T-105, T-301] |
| T-303 | Idempotency on `client_request_id` | Duplicate submit returns the original result, no double inference [T-302] |
| T-304 | History + delete endpoints with retention job | FR-10, NFR-11 acceptance passes [T-302] |
| T-305 | Feedback endpoint linking result + model version + confidence + gate outcomes | FR-11 acceptance passes [T-302] |
| T-306 | Produce-request endpoint for unsupported types | FR-11 demand-signal criterion passes [T-301] |
| T-307 | Rate limiting and abuse controls | Limits enforced per device; 429 returns taxonomy code |
| T-308 | Consent + retention flags honoured end to end (Q-02) | Image absent from storage after the retention window when consent not given |

### M4 — Mobile client

| ID | Task | Acceptance |
|---|---|---|
| T-401 | App shell, navigation, design tokens, accessibility baseline | NFR-10 audit passes on shipped screens |
| T-402 | Camera + library capture; downscale, EXIF orientation bake-in, EXIF strip | FR-01 acceptance passes, all five criteria |
| T-403 | Produce search: prefix → substring → alias ranking, unsupported states, empty state | FR-02 acceptance passes [T-301] |
| T-404 | Submit flow with honest progress and offline queue | FR-03 acceptance passes [T-302] |
| T-405 | Result screen: verdict, confidence, guidance, non-dismissible advisory, question-type copy | FR-04 and FR-08 acceptance pass |
| T-406 | Uncertain and gate-rejection screens, one per error code | Every code in §3.4 has designed copy and a corrective action. No generic error strings |
| T-407 | History with local cache | FR-10 acceptance passes [T-304] |
| T-408 | Feedback control | FR-11 acceptance passes [T-305] |
| T-409 | Onboarding | FR-12 acceptance passes |
| T-410 | Catalog caching with staleness detection | FR-07 offline criterion passes [T-301] |

### M5 — Gates

| ID | Task | Acceptance |
|---|---|---|
| T-501 | Blur scoring (variance of Laplacian or equivalent) | Score computed and logged for every submission |
| T-502 | Exposure and resolution checks | FR-05 first three criteria pass [T-501] |
| T-503 | Produce-match gate per D-06, with per-produce allowlist in the manifest | FR-06 acceptance passes. Verified with a deliberate adversarial set: shoes, plantains, other fruit, empty counters |
| T-504 | Gate outcomes recorded on every check | `gates` block populated on all results [T-503] |
| T-505 | **Calibrate gate thresholds on real data**, not guesses | Thresholds derived from the distribution of logged scores; false-rejection rate measured and reported [T-501, T-502, T-601] |

> T-505 depends on telemetry, which means gates ship in permissive mode first and tighten with evidence. Do not hardcode a blur threshold on day one and discover in month two that it rejects 20% of legitimate kitchen photos.

### M6 — Telemetry and the feedback loop

| ID | Task | Acceptance |
|---|---|---|
| T-601 | Metrics: latency percentiles, verdict distribution, abstention rate, gate rejection rates, per-model | Dashboard live; NFR-01/02 observable |
| T-602 | Alerting on abstention-rate drift, gate-rejection spikes, model load failures | Alerts fire on synthetic anomalies |
| T-603 | Feedback review pipeline: export disagreements with images and metadata for labelling | Weekly export produces a reviewable batch [T-305] |
| T-604 | Shadow evaluation: run a candidate model version alongside production, compare, no user impact | Candidate metrics reported without serving a single user [T-104] |

### M7 — Prove the platform abstraction (P4)

| ID | Task | Acceptance |
|---|---|---|
| T-701 | Write the model onboarding runbook: train → export → author manifest → register → evaluate → enable | A person who did not build the system can follow it end to end |
| T-702 | Contract test: register a synthetic second model with a **deliberately different vocab order and class count** and serve it | Passes with **zero** changes to API, inference, or client code. This is the direct test of P4 [T-106, T-301] |
| T-703 | Verify a `RIPENESS`-question model with three classes flows through the contract | v1 clients degrade gracefully per FR-08 [T-702] |

> T-702 is the most important task in M7 and possibly in the plan. If it fails, the "platform" is a banana app with aspirations, and you'll find that out in a day rather than after the second model is trained.

### M8 — Launch readiness

| ID | Task | Acceptance |
|---|---|---|
| T-801 | Copy review of every user-facing string against P1 and P3 | No string implies certainty or food-safety guarantee |
| T-802 | Legal review: disclaimers, privacy policy, consent flow (Q-02) | Sign-off obtained |
| T-803 | Load test to NFR-01/02/04/05 | Targets met under 3× expected peak |
| T-804 | Field beta, 20–50 users, ≥ 2 weeks | Field verdict accuracy measured against feedback; abstention rate within Q-03 budget |
| T-805 | Store listings, screenshots, review-guideline compliance | Submitted |
| T-806 | Runbook: model rollback, cache flush, gate disable, incident response | Rollback rehearsed in staging |

### Critical path

```
T-002 → T-103 → T-105 → T-201 → T-204 → T-207 → T-208 → T-302 → T-404 → T-804
                                    ↑
                                 T-205 (field set — start this early, it has
                                        human latency that nothing else has)
```

T-205 is the schedule risk hiding in plain sight. Collecting and double-labelling 200 real photos takes calendar time that no amount of engineering parallelism compresses. Start it in M0, not M2.

---

## 5. Risk register

| ID | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R-01 | Model performs materially worse on real phone photos than on the source dataset (different backgrounds, lighting, angles, multiple bananas per frame) | **High** | High | T-205 field set makes it visible before launch; T-207 threshold can trade abstention for safety; retrain cycle budgeted |
| R-02 | Near-duplicate leakage across the original train/valid split means any quoted accuracy is inflated | **High** | Medium | T-203 measures it explicitly; all shipped numbers come from `test/` and the field set, never the original valid split |
| R-03 | Users interpret "fresh" as "ripe" and the app appears wrong on green bananas | **High** | Medium | FR-08 question-type transparency; explicit onboarding copy; Q-01 decision |
| R-04 | Out-of-distribution images produce confident wrong verdicts | Medium | **High** | FR-06 gate (T-503) with an adversarial test set; abstention (FR-09) |
| R-05 | Overconfident softmax makes the abstention threshold meaningless | **High** | Medium | T-206 temperature scaling before any thresholding |
| R-06 | Model memory footprint blocks scaling (84 MB × N) | Medium | Medium | T-104 LRU cache; NFR-05 soak test; consider distillation or quantization once N > 10 |
| R-07 | fastai/torch version drift breaks unpickling on a future deploy | Medium | **High** | T-002 pins; manifest `runtime` block; load-time version assertion fails loudly (T-103) |
| R-08 | Pickle deserialization as an execution vector | Low | **High** | D-05 checksum pinning; restricted registry writes; artifacts only from your own pipeline |
| R-09 | A user eats spoiled food after an "EAT" verdict and attributes harm to the app | Low | **High** | P1/P3 throughout; non-dismissible advisory; NFR-08 recall target; T-802 legal review |
| R-10 | Only one produce type at launch limits retention | **High** | Medium | Frame v1 honestly as banana-focused; T-306 demand signal prioritizes model #2 |
| R-11 | Gate thresholds guessed rather than measured, rejecting valid photos | Medium | Medium | T-505 calibrates from logged distributions; gates ship permissive |
| R-12 | Alias list routes near-neighbour produce (plantain → banana) into the wrong model | Medium | Medium | Catalog authoring rule in §3.4: synonyms only, never near-neighbours; FR-06 catches the rest |

---

## 6. Definition of done for v1

- Every FR has a passing automated acceptance test.
- Every NFR has a measurement, and the measurement meets target.
- The banana model has `evaluation.status: EVALUATED` with metrics from both `banana-source-test-v1` and `banana-field-v1`, and clears NFR-08 on **both**.
- T-702 passes: a second model with a different vocab order and class count serves correctly with zero code changes.
- Every error taxonomy code has designed UI copy with a corrective action.
- Rollback has been rehearsed in staging.
- Legal sign-off obtained on disclaimers and the consent flow.

---

## 7. What I'd want decided before writing any code

1. **Q-01** — freshness framing for v1, or hold for ripeness? Everything in the UI layer depends on this answer, and the API is designed to make either choice cheap.
2. **Q-02** — photo retention and consent posture. This determines the storage design, not just a checkbox.
3. **Q-03** — the abstention budget. This is where you decide, numerically, how P1 trades off against feeling useful.
4. Whether the M2 gate is genuinely binding. If a bad evaluation result would not actually stop a launch, then P5 is decorative and the whole evaluation milestone is theatre. Better to know that now.
