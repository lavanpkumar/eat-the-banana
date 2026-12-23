"""Smoke test against the real artifact.

Proves the pieces that the unit suite deliberately stubs: checksum verification,
runtime pin verification, unpickling `model.pkl`, and one image through the full
five-step pipeline. Run it after any dependency change.

    .venv/bin/python scripts/smoke_real_model.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference.cache import ModelCache  # noqa: E402
from inference.gates import ProduceGate, QualityGate  # noqa: E402
from inference.predictor import predict_manual, predict_sync  # noqa: E402
from inference.service import InferenceService  # noqa: E402
from registry.loader import installed_runtime, sha256_file, verify_runtime  # noqa: E402
from registry.manifest import Manifest  # noqa: E402

MANIFEST_PATH = "registry/manifests/banana-spoilage-0.1.0.json"


def synthetic_banana() -> Image.Image:
    image = Image.new("RGB", (640, 480), (235, 232, 225))
    draw = ImageDraw.Draw(image)
    draw.ellipse([120, 180, 520, 320], fill=(232, 200, 45), outline=(120, 100, 20), width=4)
    draw.ellipse([150, 200, 480, 290], fill=(245, 220, 70))
    for x in range(160, 470, 40):
        draw.line([(x, 210), (x + 20, 280)], fill=(150, 130, 30), width=3)
    return image


def main() -> int:
    manifest = Manifest.load(MANIFEST_PATH)
    print(f"manifest      {manifest.key}")
    print(f"question      {manifest.question.value}")
    print(f"gate status   {manifest.evaluation.status.value} / serving={manifest.serving.enabled}")

    print("\n[1] runtime pins")
    for lib, version in installed_runtime().items():
        print(f"    {lib:<14} {version}")
    verify_runtime(manifest, strict=True)
    print("    pins verified")

    print("\n[2] artifact checksum (before any unpickling)")
    started = time.monotonic()
    digest = sha256_file(manifest.artifact.uri)
    print(f"    {digest}")
    assert digest == manifest.artifact.sha256, "checksum mismatch"
    print(f"    verified in {time.monotonic() - started:.1f}s")

    print("\n[3] load artifact through the registry loader")
    cache = ModelCache(capacity=2, artifact_root=".")
    started = time.monotonic()
    learn = cache.get(manifest)
    load_seconds = time.monotonic() - started
    print(f"    loaded in {load_seconds:.1f}s (NFR-03 budget: 8s)")
    print(f"    vocab {[str(v) for v in learn.dls.vocab]}")

    image = synthetic_banana()

    print("\n[4] parity: served path vs the app.py path (T-201, one image)")
    served = predict_sync(learn, image)
    manual = predict_manual(learn, image)
    delta = max(abs(served.probs[k] - manual.probs[k]) for k in served.probs)
    print(f"    served  {served.probs}")
    print(f"    manual  {manual.probs}")
    print(f"    max delta {delta:.2e}  ({'MATCH' if delta < 1e-4 else 'MISMATCH'})")

    print("\n[5] full pipeline")
    service = InferenceService(
        cache=cache,
        quality_gate=QualityGate(enforce=False),
        produce_gate=ProduceGate(enforce=False),
    )
    outcome = service.run(image, manifest, "Banana")
    decision = outcome.decision
    print(f"    verdict     {decision.verdict.value}")
    print(f"    label       {decision.label}")
    print(f"    confidence  {decision.confidence:.4f}")
    print(f"    abstained   {decision.abstained} ({decision.abstain_reason})")
    print(f"    guidance    {decision.guidance}")
    print(f"    advisory    {decision.advisory}")
    print(f"    gates       {outcome.gates}")
    print(f"    latency     {outcome.latency_ms:.0f} ms (NFR-02 p95 budget: 400 ms)")

    print("\n[6] warm cache hit")
    started = time.monotonic()
    cache.get(manifest)
    print(f"    {(time.monotonic() - started) * 1000:.2f} ms")

    print("\nsmoke test OK")
    print(
        "\nNote: this model is UNEVALUATED, so the API will refuse to serve it "
        "(409 PRODUCE_UNSUPPORTED) until M2 completes. That is P5 working."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
