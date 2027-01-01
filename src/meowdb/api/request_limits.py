from __future__ import annotations

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from meowdb.api.auth import is_authenticated

# FastAPI enforces these while the body streams, so a missing or false Content-Length
# doesn't get around them. Routes that take uploads raise their own limit.
MAX_BODY_BYTES = 1024 * 1024
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
MAX_PHOTO_BYTES = 20 * 1024 * 1024


class UploadAuthGuard:
    """Refuse an unauthenticated upload before reading any of its body.

    FastAPI parses a body before running route dependencies, so `require_auth` alone would
    let a stranger spool an upload to disk before the 401. Every multipart route is
    protected, so a multipart body needs a session. Must run inside `SessionMiddleware`.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and not is_authenticated(scope["session"]):
            content_type = Headers(scope=scope).get("content-type", "").lower()
            if content_type.startswith("multipart/form-data"):
                response = JSONResponse({"detail": "Authentication required"}, status_code=401)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)
