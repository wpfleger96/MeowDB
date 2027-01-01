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
        if len(self._hits) > _MAX_TRACKED:
            self._hits = {ip: h for ip, h in self._hits.items() if now - h[-1] < self._window}
        hits = self._hits.setdefault(_client_ip(request), deque())
        while hits and now - hits[0] >= self._window:
            hits.popleft()
        if len(hits) >= self._limit:
            raise HTTPException(status_code=429, detail="Too many requests. Try again later.")
        hits.append(now)
