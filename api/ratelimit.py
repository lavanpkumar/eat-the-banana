"""Per-device rate limiting (T-307). In-process token bucket; swap for Redis
when there is more than one API instance."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass
class Bucket:
    tokens: float
    updated_at: float


class RateLimiter:
    def __init__(self, capacity: int = 30, refill_per_second: float = 0.5) -> None:
        self.capacity = capacity
        self.refill_per_second = refill_per_second
        self._buckets: dict[str, Bucket] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, cost: float = 1.0) -> tuple[bool, float]:
        """Returns (allowed, retry_after_seconds)."""
        now = time.monotonic()
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = Bucket(float(self.capacity), now)
                self._buckets[key] = bucket
            elapsed = now - bucket.updated_at
            bucket.tokens = min(
                self.capacity, bucket.tokens + elapsed * self.refill_per_second
            )
            bucket.updated_at = now
            if bucket.tokens >= cost:
                bucket.tokens -= cost
                return True, 0.0
            deficit = cost - bucket.tokens
            return False, deficit / self.refill_per_second

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
