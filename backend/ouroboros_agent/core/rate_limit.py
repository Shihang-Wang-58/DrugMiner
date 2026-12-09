"""Small in-process rate limiter for authentication endpoints."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Dict, Tuple

from fastapi import HTTPException


@dataclass
class RateLimitRule:
    max_attempts: int
    window_seconds: int


class InMemoryRateLimiter:
    """Thread-safe fixed-window limiter.

    This is intentionally local-process only. It is enough for the current
    single-node public test deployment; a Redis-backed limiter should replace
    it when API workers are scaled horizontally.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: Dict[Tuple[str, str], Tuple[int, float]] = {}

    def check(self, bucket: str, key: str, rule: RateLimitRule) -> None:
        now = time.time()
        normalized_key = (key or "unknown").strip().lower()
        storage_key = (bucket, normalized_key)
        with self._lock:
            count, reset_at = self._buckets.get(storage_key, (0, now + rule.window_seconds))
            if now >= reset_at:
                count = 0
                reset_at = now + rule.window_seconds
            if count >= rule.max_attempts:
                retry_after = max(1, int(reset_at - now))
                raise HTTPException(
                    status_code=429,
                    detail=f"Too many requests. Try again in {retry_after} seconds.",
                    headers={"Retry-After": str(retry_after)},
                )
            self._buckets[storage_key] = (count + 1, reset_at)


rate_limiter = InMemoryRateLimiter()
