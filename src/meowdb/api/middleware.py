"""Security headers and the request log for every response."""

from __future__ import annotations

import logging
import time

from collections.abc import Callable
from typing import Any

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from meowdb.api.auth import _client_ip

# Logs the visitor's real address; uvicorn's access log only sees the tunnel.
_access_logger = logging.getLogger("meowdb.access")

# 'unsafe-eval' is required by Alpine's standard build, which compiles x- expressions.
# Inline styles are used throughout the markup and by Alpine's :style bindings.
_CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-eval'{nonce}; "
    "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; "
    "object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
)
_STATIC_HEADERS = {
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), geolocation=(), microphone=(self), payment=()",
}


class SecurityAndLogMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Callable[[Request], Any]) -> Response:
        start = time.perf_counter()
        response: Response = await call_next(request)
        # The SPA page sets csp_nonce for its inline scripts.
        nonce = getattr(request.state, "csp_nonce", None)
        response.headers["Content-Security-Policy"] = _CSP.format(
            nonce=f" 'nonce-{nonce}'" if nonce else ""
        )
        response.headers.update(_STATIC_HEADERS)
        _access_logger.info(
            '%s "%s %s" %d %.0fms',
            _client_ip(request),
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - start) * 1000,
        )
        return response
