import math
import time
from collections import deque
from collections.abc import Callable
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException, Request

from project_assistant.config import Settings, get_settings


class SlidingWindowRateLimiter:
    """In-memory per-key sliding-window rate limiter with bounded stale-key cleanup."""

    def __init__(
        self,
        max_requests: int,
        window_s: float = 60.0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be at least 1")
        if window_s <= 0:
            raise ValueError("window_s must be positive")
        self._max_requests = max_requests
        self._window_s = window_s
        self._clock = clock
        self._buckets: dict[str, deque[float]] = {}

    def check(self, key: str) -> int | None:
        """Record a request if allowed; otherwise return Retry-After seconds."""
        now = self._clock()
        cutoff = now - self._window_s

        # Periodically prune stale keys so memory stays bounded on long-lived servers.
        if len(self._buckets) > 1024:
            stale = [
                k
                for k, stamps in self._buckets.items()
                if not stamps or stamps[-1] <= cutoff
            ]
            for k in stale:
                del self._buckets[k]

        bucket = self._buckets.setdefault(key, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self._max_requests:
            wait_s = self._window_s - (now - bucket[0])
            return max(1, math.ceil(wait_s))

        bucket.append(now)
        return None


def client_ip(request: Request) -> str:
    """Extract client IP, honoring the leftmost X-Forwarded-For entry behind a proxy."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    return request.client.host if request.client else "unknown"


@lru_cache(maxsize=8)
def _cached_rate_limiter(max_requests: int) -> SlidingWindowRateLimiter:
    return SlidingWindowRateLimiter(max_requests=max_requests, window_s=60.0)


def enforce_rate_limit(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    if settings.rate_limit_per_minute <= 0:
        return

    limiter = _cached_rate_limiter(settings.rate_limit_per_minute)
    retry_after = limiter.check(client_ip(request))
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please wait a moment and try again.",
            headers={"Retry-After": str(retry_after)},
        )
