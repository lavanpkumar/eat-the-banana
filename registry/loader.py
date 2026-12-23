"""Artifact loading: fetch -> verify checksum -> verify runtime pins -> unpickle.

T-103. Resolves C-05 (unpickling arbitrary code) by refusing to hand the file to
`load_learner` unless its SHA-256 matches the manifest (D-05), and C-03 (the
process-wide `pathlib.WindowsPath = pathlib.PosixPath` monkeypatch) by scoping
the compatibility shim to the unpickle call and restoring it afterwards.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import pathlib
import platform
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from registry.manifest import Manifest

log = logging.getLogger(__name__)

CHUNK = 1024 * 1024


class ArtifactError(RuntimeError):
    """Artifact could not be loaded. Maps to MODEL_UNAVAILABLE (503)."""


class ChecksumMismatch(ArtifactError):
    pass


class RuntimeMismatch(ArtifactError):
    pass


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksum(path: str | Path, expected: str) -> None:
    """Verify *before* unpickling. The whole point of D-05 is that this runs
    while the bytes are still inert."""
    actual = sha256_file(path)
    if actual != expected:
        raise ChecksumMismatch(
            f"artifact {path} sha256={actual} does not match manifest {expected}"
        )


def installed_runtime() -> dict[str, str | None]:
    import fastai
    import fastcore
    import torch
    import torchvision

    versions: dict[str, str | None] = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "torch": torch.__version__.split("+")[0],
        "fastai": fastai.__version__,
        "torchvision": torchvision.__version__.split("+")[0],
        "fastcore": fastcore.__version__,
    }
    try:
        import fasttransform

        versions["fasttransform"] = fasttransform.__version__
    except (ImportError, AttributeError):  # pre-2.8 fastai has no fasttransform
        versions["fasttransform"] = None
    return versions


def verify_runtime(manifest: Manifest, strict: bool = True) -> list[str]:
    """Compare installed versions against the manifest pins (R-07).

    Returns the list of mismatches; raises when `strict`. A drift here produces
    unpickling failures or, worse, silent behavioural drift, so it fails loudly.
    """
    have = installed_runtime()
    want = manifest.runtime.model_dump()
    drift = [
        f"{lib}: manifest pins {want[lib]}, environment has {have.get(lib)}"
        for lib in want
        # A null pin means "unpinned"; only declared pins are enforced.
        if want[lib] is not None and want[lib] != have.get(lib)
    ]
    if drift and strict:
        raise RuntimeMismatch(
            f"runtime pin mismatch for {manifest.key}: " + "; ".join(drift)
        )
    for line in drift:
        log.warning("runtime drift (non-strict): %s", line)
    return drift


@contextlib.contextmanager
def _pathlib_compat() -> Iterator[None]:
    """Scoped fix for `PosixPath` instances baked into a Linux-exported pickle.

    C-03: `app.py` mutated the stdlib process-wide and never put it back. Here
    the swap lives only for the duration of the unpickle.
    """
    if platform.system() == "Windows":
        original, attr, replacement = pathlib.PosixPath, "PosixPath", pathlib.WindowsPath
    else:
        original, attr, replacement = pathlib.WindowsPath, "WindowsPath", pathlib.PosixPath
    setattr(pathlib, attr, replacement)
    try:
        yield
    finally:
        setattr(pathlib, attr, original)


def load_artifact(manifest: Manifest, root: str | Path = ".", strict_runtime: bool = True) -> Any:
    """Load a fastai Learner for a manifest. Ordering is the requirement."""
    path = Path(root) / manifest.artifact.uri
    if not path.exists():
        raise ArtifactError(f"artifact not found: {path}")

    size = path.stat().st_size
    if size != manifest.artifact.size_bytes:
        raise ChecksumMismatch(
            f"artifact {path} is {size} bytes, manifest declares "
            f"{manifest.artifact.size_bytes}"
        )

    verify_checksum(path, manifest.artifact.sha256)  # before any unpickling
    verify_runtime(manifest, strict=strict_runtime)

    from fastai.learner import load_learner

    with _pathlib_compat():
        learn = load_learner(path, cpu=True)

    manifest_vocab = {label.vocab for label in manifest.labels}
    artifact_vocab = {str(v) for v in learn.dls.vocab}
    if manifest_vocab != artifact_vocab:
        raise ArtifactError(
            f"vocab mismatch for {manifest.key}: artifact has "
            f"{sorted(artifact_vocab)}, manifest maps {sorted(manifest_vocab)}"
        )

    log.info("loaded %s (%d classes) from %s", manifest.key, len(artifact_vocab), path)
    return learn
