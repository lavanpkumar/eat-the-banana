"""The inference call path (T-105, D-08).

`app.py` reimplemented the transform pipeline by calling `dls.after_item` and
`dls.after_batch` directly (C-02). That path is *probably* equivalent to what
fastai does at validation time, but "probably" is not good enough when every
accuracy number you quote assumes the server computes what the notebook
measured. Here we call `learn.predict()` — the same path fastai's own
validation uses — and T-201 asserts the equivalence rather than assuming it.

`predict()` is blocking, so the API layer runs it in a thread pool (D-08).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

from PIL import Image

log = logging.getLogger(__name__)

# fastai's `predict` builds a test dataloader and touches learner state; two
# threads sharing one Learner is not a supported pattern. One lock per resident
# model: different models still run concurrently, one model serializes.
_model_locks: dict[int, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(learn: Any) -> threading.Lock:
    with _locks_guard:
        return _model_locks.setdefault(id(learn), threading.Lock())


@dataclass
class RawPrediction:
    probs: dict[str, float]
    top_vocab: str
    latency_ms: float


def predict_sync(learn: Any, image: Image.Image) -> RawPrediction:
    """Run one image through `learn.predict()`. Blocking; call off the loop."""
    from fastai.vision.core import PILImage

    started = time.perf_counter()
    img = PILImage.create(image)
    with _lock_for(learn):
        _pred, _idx, probs = learn.predict(img)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    vocab = [str(v) for v in learn.dls.vocab]
    values = [float(p) for p in probs]
    if len(vocab) != len(values):
        raise RuntimeError(
            f"vocab/probability length mismatch: {len(vocab)} vs {len(values)}"
        )
    mapping = dict(zip(vocab, values, strict=False))
    return RawPrediction(
        probs=mapping,
        top_vocab=max(mapping, key=mapping.__getitem__),
        latency_ms=elapsed_ms,
    )


def predict_manual(learn: Any, image: Image.Image, split_idx: int | None = None) -> RawPrediction:
    """Reconstruct the transform pipeline by hand. Not used in production.

    `split_idx=None` reproduces `app.py` byte for byte, and T-201 measured what
    that costs: `Resize(method='crop')` is a `RandTransform`, so a pipeline
    invoked outside a validation context performs a **random** crop rather than
    a centre crop. The same photo therefore gets a different answer on every
    call. Measured on the real artifact, the rotten-class probability for one
    fixed image moved between 0.00037 and 0.0043 — a 12x spread — while
    `learn.predict()` returned 0.0023488733 every time.

    `split_idx=1` sets the validation context, and then this path reproduces
    `learn.predict()` exactly. That is the evidence that the two pipelines are
    the same computation and only the context differed (C-02).
    """
    import torch
    from fastai.vision.core import PILImage

    started = time.perf_counter()
    img = PILImage.create(image)
    with _lock_for(learn):
        previous = (learn.dls.after_item.split_idx, learn.dls.after_batch.split_idx)
        if split_idx is not None:
            learn.dls.after_item.split_idx = split_idx
            learn.dls.after_batch.split_idx = split_idx
        try:
            x = learn.dls.after_item(img).unsqueeze(0)
            batch = learn.dls.after_batch((x,))[0]
            device = next(learn.model.parameters()).device
            learn.model.eval()
            with torch.no_grad():
                out = learn.model(batch.to(device))
                probs = torch.softmax(out, dim=1)[0]
        finally:
            learn.dls.after_item.split_idx, learn.dls.after_batch.split_idx = previous
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    mapping = {str(v): float(p) for v, p in zip(learn.dls.vocab, probs, strict=False)}
    return RawPrediction(
        probs=mapping,
        top_vocab=max(mapping, key=mapping.__getitem__),
        latency_ms=elapsed_ms,
    )
