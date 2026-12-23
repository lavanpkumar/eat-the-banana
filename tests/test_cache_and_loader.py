"""T-103 / T-104: checksum-gated loading and the LRU model cache."""

from __future__ import annotations

import json
import threading

import pytest

from inference.cache import ModelCache
from registry.loader import ChecksumMismatch, RuntimeMismatch, sha256_file, verify_runtime
from registry.manifest import Manifest
from tests.conftest import BASE_MANIFEST, StubLearner


def manifest_named(model_id: str) -> Manifest:
    payload = json.loads(json.dumps(BASE_MANIFEST))
    payload["model_id"] = model_id
    return Manifest.model_validate(payload)


def test_checksum_verified_before_unpickle(tmp_path, monkeypatch):
    """D-05: `load_learner` executes pickled code, so the bytes must be checked
    while they are still inert."""
    artifact = tmp_path / "model.pkl"
    artifact.write_bytes(b"not the model you registered")

    payload = json.loads(json.dumps(BASE_MANIFEST))
    payload["artifact"]["size_bytes"] = artifact.stat().st_size
    manifest = Manifest.model_validate(payload)

    unpickled = []
    monkeypatch.setattr(
        "fastai.learner.load_learner", lambda *a, **k: unpickled.append(1)
    )

    from registry.loader import load_artifact

    with pytest.raises(ChecksumMismatch):
        load_artifact(manifest, root=tmp_path, strict_runtime=False)
    assert unpickled == [], "load_learner ran despite a checksum mismatch"


def test_size_mismatch_rejected_before_hashing(tmp_path):
    artifact = tmp_path / "model.pkl"
    artifact.write_bytes(b"short")
    manifest = Manifest.model_validate(BASE_MANIFEST)  # declares 87 MB

    from registry.loader import load_artifact

    with pytest.raises(ChecksumMismatch, match="bytes"):
        load_artifact(manifest, root=tmp_path, strict_runtime=False)


def test_sha256_file_matches_hashlib(tmp_path):
    import hashlib

    path = tmp_path / "blob"
    path.write_bytes(b"abc" * 10_000)
    assert sha256_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_runtime_pin_mismatch_fails_loudly():
    """R-07: version drift must be a loud error, not silent behavioural drift."""
    payload = json.loads(json.dumps(BASE_MANIFEST))
    payload["runtime"]["torch"] = "1.0.0"
    manifest = Manifest.model_validate(payload)

    with pytest.raises(RuntimeMismatch, match="torch"):
        verify_runtime(manifest, strict=True)
    assert verify_runtime(manifest, strict=False), "non-strict should report drift"


def test_null_pin_is_not_enforced():
    manifest = Manifest.model_validate(BASE_MANIFEST)
    assert manifest.runtime.fastcore is None
    drift = verify_runtime(manifest, strict=False)
    assert not any("fastcore" in line for line in drift)


# --- cache ---------------------------------------------------------------


def test_lru_evicts_least_recently_used():
    loads = []

    def loader(manifest, _root):
        loads.append(manifest.key)
        return StubLearner(["freshbanana", "rottenbanana"])

    cache = ModelCache(capacity=2, loader=loader)
    a, b, c = (manifest_named(x) for x in ("a", "b", "c"))

    cache.get(a)
    cache.get(b)
    cache.get(a)  # a is now the most recent
    cache.get(c)  # evicts b

    assert cache.is_resident(a.key)
    assert cache.is_resident(c.key)
    assert not cache.is_resident(b.key)
    assert loads == ["a@0.1.0", "b@0.1.0", "c@0.1.0"], "a should have been served warm"


def test_pinned_models_survive_eviction():
    cache = ModelCache(capacity=1, loader=lambda m, _r: StubLearner(["x", "y"]))
    a, b = manifest_named("a"), manifest_named("b")

    cache.get(a)
    cache.pin(a.key)
    cache.get(b)

    assert cache.is_resident(a.key), "warmed-and-pinned model was evicted"


def test_concurrent_cold_requests_load_once():
    """Two requests for a cold model must not race two 84 MB loads."""
    loads = []
    barrier = threading.Barrier(4)

    def loader(manifest, _root):
        loads.append(manifest.key)
        return StubLearner(["x", "y"])

    cache = ModelCache(capacity=4, loader=loader)
    manifest = manifest_named("slow")

    def worker():
        barrier.wait()
        cache.get(manifest)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(loads) == 1, f"expected one load, got {len(loads)}"


def test_load_failure_is_recorded_and_reraised():
    def loader(manifest, _root):
        raise RuntimeError("object store down")

    cache = ModelCache(capacity=2, loader=loader)
    with pytest.raises(RuntimeError):
        cache.get(manifest_named("broken"))
    assert "broken@0.1.0" in cache.stats()["load_failures"]


def test_warm_reports_failures_without_raising():
    def loader(manifest, _root):
        if manifest.model_id == "bad":
            raise RuntimeError("nope")
        return StubLearner(["x", "y"])

    cache = ModelCache(capacity=4, loader=loader)
    results = cache.warm([manifest_named("good"), manifest_named("bad")])
    assert results["good@0.1.0"] == "OK"
    assert results["bad@0.1.0"].startswith("FAILED")


def test_memory_soak_stays_flat():
    """NFR-05 in miniature: many models through a bounded cache, bounded
    residency."""
    cache = ModelCache(capacity=8, loader=lambda m, _r: StubLearner(["x", "y"]))
    for i in range(200):
        cache.get(manifest_named(f"m{i}"))
    assert len(cache.resident_keys()) == 8
