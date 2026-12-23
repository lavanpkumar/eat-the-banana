"""LRU model cache with lazy load and warm-on-deploy (T-104, D-07, NFR-05).

At v1 there is exactly one model. The cache is what makes P4 survive N=20
without re-architecting: 84 MB per artifact means "load them all at boot" stops
working somewhere around N=8 on a normal box.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from registry.loader import ArtifactError, load_artifact
from registry.manifest import Manifest

log = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    learn: Any
    manifest: Manifest
    loaded_at: float
    load_seconds: float
    hits: int = 0


class ModelCache:
    def __init__(
        self,
        capacity: int = 8,
        artifact_root: str | Path = ".",
        loader: Callable[[Manifest, str | Path], Any] | None = None,
        strict_runtime: bool = True,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.artifact_root = artifact_root
        self._loader = loader or (
            lambda manifest, root: load_artifact(
                manifest, root=root, strict_runtime=strict_runtime
            )
        )
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._pinned: set[str] = set()
        self._lock = threading.RLock()
        # Per-model lock so two concurrent requests for a cold model produce one
        # load, not two 84 MB loads racing each other.
        self._load_locks: dict[str, threading.Lock] = {}
        self.load_failures: dict[str, str] = {}

    # --- state ------------------------------------------------------------

    def is_resident(self, key: str) -> bool:
        with self._lock:
            return key in self._entries

    def resident_keys(self) -> list[str]:
        with self._lock:
            return list(self._entries)

    def stats(self) -> dict:
        with self._lock:
            return {
                "capacity": self.capacity,
                "resident": [
                    {
                        "key": key,
                        "loaded_at": entry.loaded_at,
                        "load_seconds": round(entry.load_seconds, 3),
                        "hits": entry.hits,
                        "pinned": key in self._pinned,
                    }
                    for key, entry in self._entries.items()
                ],
                "load_failures": dict(self.load_failures),
            }

    # --- access -----------------------------------------------------------

    def get(self, manifest: Manifest) -> Any:
        key = manifest.key
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                entry.hits += 1
                self._entries.move_to_end(key)
                return entry.learn
            load_lock = self._load_locks.setdefault(key, threading.Lock())

        with load_lock:
            with self._lock:  # another thread may have loaded it while we waited
                entry = self._entries.get(key)
                if entry is not None:
                    entry.hits += 1
                    self._entries.move_to_end(key)
                    return entry.learn
            started = time.monotonic()
            try:
                learn = self._loader(manifest, self.artifact_root)
            except Exception as exc:
                with self._lock:
                    self.load_failures[key] = str(exc)
                log.error("model load failed for %s: %s", key, exc)
                raise
            elapsed = time.monotonic() - started
            with self._lock:
                self.load_failures.pop(key, None)
                self._entries[key] = CacheEntry(learn, manifest, time.time(), elapsed)
                self._entries.move_to_end(key)
                self._evict_if_needed()
            log.info("loaded %s in %.2fs (NFR-03 budget 8s)", key, elapsed)
            return learn

    def warm(self, manifests: list[Manifest]) -> dict[str, str]:
        """Warm-on-deploy so NFR-03's cold load never lands on a user."""
        results: dict[str, str] = {}
        for manifest in manifests:
            try:
                self.get(manifest)
                self.pin(manifest.key)
                results[manifest.key] = "OK"
            except ArtifactError as exc:
                results[manifest.key] = f"FAILED: {exc}"
            except Exception as exc:  # noqa: BLE001 - warming must not crash boot
                results[manifest.key] = f"FAILED: {exc}"
        return results

    def pin(self, key: str) -> None:
        with self._lock:
            self._pinned.add(key)

    def unpin(self, key: str) -> None:
        with self._lock:
            self._pinned.discard(key)

    def evict(self, key: str) -> bool:
        with self._lock:
            self._pinned.discard(key)
            return self._entries.pop(key, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._pinned.clear()

    def _evict_if_needed(self) -> None:
        while len(self._entries) > self.capacity:
            for key in list(self._entries):
                if key not in self._pinned:
                    self._entries.pop(key)
                    log.info("evicted %s (capacity %d)", key, self.capacity)
                    break
            else:
                # Everything resident is pinned; pinning more than capacity is a
                # configuration error, not something to silently paper over.
                log.warning(
                    "cache over capacity (%d/%d) but all entries pinned",
                    len(self._entries),
                    self.capacity,
                )
                return
