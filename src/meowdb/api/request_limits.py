from __future__ import annotations

import re

from starlette.middleware.body_limit import RequestBodyLimitMiddleware
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from meowdb.api.auth import is_authenticated

# Enforced while the body streams, so a missing or false Content-Length doesn't get around
# them. Upload routes raise their own limit with `max_body_size`, which overrides this one.
MAX_BODY_BYTES = 1024 * 1024
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
MAX_PHOTO_BYTES = 20 * 1024 * 1024

# The only routes a stranger may send a body to.
_PUBLIC_BODY_ROUTE = re.compile(r"/api/(auth/(login|logout)|sounds/[^/]+/(play|feedback))")


class RequestBodyGuard:
    """Refuse a body from a stranger before reading any of it, and cap every other body.

    FastAPI reads and parses a body before running route dependencies, so `require_auth`
    alone would let a stranger spool or buffer a large body before the 401. Must run inside
    `SessionMiddleware` (to read the session) and `CORSMiddleware` (so the 401 is readable).
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.limited_app = RequestBodyLimitMiddleware(app, max_body_size=MAX_BODY_BYTES)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Decided by method, not by length headers: HTTP/2 can send a body with neither.
        if (
            scope["method"] not in ("GET", "HEAD", "OPTIONS")
            and scope["path"].startswith("/api/")
            and not _PUBLIC_BODY_ROUTE.fullmatch(scope["path"])
            and not is_authenticated(HTTPConnection(scope))
        ):
            # Answered here, outside the body limit, so it stays a 401 whatever the declared length.
            response = JSONResponse({"detail": "Authentication required"}, status_code=401)
            await response(scope, receive, send)
            return

        await self.limited_app(scope, receive, send)
