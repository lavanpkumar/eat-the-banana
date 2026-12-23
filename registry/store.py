"""Model registry: the set of known manifests and which of them may be served.

The registry is the enforcement point for P5. `servable()` refuses anything
whose evaluation status is not EVALUATED, so an unevaluated model cannot reach
a user even if a route forgets to check.
"""

from __future__ import annotations

import logging
from pathlib import Path

from registry.manifest import EvalStatus, Manifest

log = logging.getLogger(__name__)

DEFAULT_MANIFEST_DIR = Path(__file__).parent / "manifests"


class ModelNotServable(RuntimeError):
    """Model exists but must not be served. Maps to PRODUCE_UNSUPPORTED (409)."""


class Registry:
    def __init__(
        self,
        manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
        artifact_root: str | Path = Path(__file__).resolve().parent.parent,
    ) -> None:
        self.manifest_dir = Path(manifest_dir)
        self.artifact_root = Path(artifact_root)
        self._manifests: dict[str, Manifest] = {}
        self.reload()

    def reload(self) -> None:
        found: dict[str, Manifest] = {}
        for path in sorted(self.manifest_dir.glob("*.json")):
            manifest = Manifest.load(path)
            found[manifest.key] = manifest
        self._manifests = found
        log.info("registry loaded %d manifest(s): %s", len(found), sorted(found))

    def all(self) -> list[Manifest]:
        return list(self._manifests.values())

    def get(self, key: str) -> Manifest:
        return self._manifests[key]

    def latest_for_produce(self, produce_id: str) -> Manifest | None:
        """Highest version registered for a produce type, servable or not."""
        candidates = [m for m in self._manifests.values() if produce_id in m.produce_ids]
        if not candidates:
            return None
        return max(candidates, key=lambda m: _version_key(m.version))

    def servable_for_produce(self, produce_id: str) -> Manifest:
        """The model that may actually answer for this produce type.

        Raises ModelNotServable when the produce type is known but has no model
        that has cleared the M2 gate. That distinction is the difference between
        the 404 and the 409 in the error taxonomy.
        """
        manifest = self.latest_for_produce(produce_id)
        if manifest is None:
            raise KeyError(produce_id)
        if manifest.evaluation.status is not EvalStatus.EVALUATED:
            raise ModelNotServable(
                f"{manifest.key} has evaluation.status="
                f"{manifest.evaluation.status.value}; M2 gate not cleared (P5)"
            )
        if not manifest.serving.enabled:
            raise ModelNotServable(f"{manifest.key} has serving.enabled=false")
        return manifest

    def supported_produce_ids(self) -> set[str]:
        supported: set[str] = set()
        for manifest in self._manifests.values():
            if manifest.evaluation.status is EvalStatus.EVALUATED and manifest.serving.enabled:
                supported.update(manifest.produce_ids)
        return supported


def _version_key(version: str) -> tuple:
    parts = []
    for chunk in version.split("."):
        digits = "".join(c for c in chunk if c.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)
