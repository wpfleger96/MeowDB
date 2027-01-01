"""Per-address request limits for public write routes."""

from __future__ import annotations

import time

from collections import deque

from fastapi import HTTPException, Request

from meowdb.api.auth import _client_ip

_MAX_TRACKED = 10_000


class RateLimit:
    """Dependency allowing `limit` requests per client address per `window` seconds."""

    def __init__(self, limit: int, window: float) -> None:
        self._limit = limit
        self._window = window
        self._hits: dict[str, deque[float]] = {}

    # async so it runs on the event loop: no two calls mutate _hits at once.
    async def __call__(self, request: Request) -> None:
        now = time.monotonic()
        ip = _client_ip(request)
        # Re-inserting keeps the dict in least-recently-seen order, so the first
        # key is always the one to evict when the table is full.
        hits = self._hits.pop(ip, None) or deque()
        self._hits[ip] = hits
        if len(self._hits) > _MAX_TRACKED:
            del self._hits[next(iter(self._hits))]
        while hits and now - hits[0] >= self._window:
            hits.popleft()
        if len(hits) >= self._limit:
            raise HTTPException(status_code=429, detail="Too many requests. Try again later.")
        hits.append(now)
