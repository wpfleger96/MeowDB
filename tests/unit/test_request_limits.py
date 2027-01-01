from __future__ import annotations

import asyncio

from collections.abc import MutableMapping
from typing import Any
from unittest.mock import patch

import pytest

from meowdb.api.request_limits import RequestBodyGuard

pytestmark = pytest.mark.unit


def _run(
    path: str,
    headers: list[tuple[bytes, bytes]],
    authenticated: bool = False,
    method: str = "POST",
) -> tuple[list[MutableMapping[str, Any]], int]:
    """Run the guard around an app that reads the body; return sent messages and body reads."""
    reads = 0
    sent: list[MutableMapping[str, Any]] = []

    async def receive() -> dict[str, Any]:
        nonlocal reads
        reads += 1
        return {"type": "http.request", "body": b"x" * 10, "more_body": False}

    async def send(message: MutableMapping[str, Any]) -> None:
        sent.append(message)

    async def app(scope: Any, receive: Any, send: Any) -> None:
        await receive()

    scope = {"type": "http", "method": method, "path": path, "headers": headers, "session": {}}
    with (
        patch("meowdb.api.auth.PASSWORD_HASH", "hash"),
        patch("meowdb.api.auth.IS_LOCALHOST", False),
        patch("meowdb.api.request_limits.is_authenticated", return_value=authenticated),
    ):
        asyncio.run(RequestBodyGuard(app)(scope, receive, send))
    return sent, reads


_FORM = (b"content-type", b"application/x-www-form-urlencoded")


@pytest.mark.parametrize(
    "headers",
    [
        [_FORM, (b"content-length", b"10")],
        [_FORM, (b"transfer-encoding", b"chunked")],
        [(b"content-type", b"multipart/form-data; boundary=x"), (b"content-length", b"500000000")],
    ],
)
def test_unauthenticated_body_on_protected_route_refused_before_read_401(headers) -> None:
    sent, reads = _run("/api/ingest", headers)

    assert sent[0]["status"] == 401
    assert reads == 0


def test_authenticated_body_reaches_app() -> None:
    sent, reads = _run("/api/ingest", [_FORM, (b"content-length", b"10")], authenticated=True)

    assert sent == []
    assert reads == 1


@pytest.mark.parametrize(
    "path", ["/api/auth/login", "/api/sounds/abc/play", "/api/sounds/abc/feedback"]
)
def test_unauthenticated_body_on_public_route_reaches_app(path: str) -> None:
    sent, reads = _run(path, [(b"content-length", b"10")])

    assert sent == []
    assert reads == 1


def test_unauthenticated_post_without_length_headers_refused_401() -> None:
    sent, reads = _run("/api/ingest", [])

    assert sent[0]["status"] == 401
    assert reads == 0


def test_get_reaches_app() -> None:
    sent, reads = _run("/api/sounds/abc", [], method="GET")

    assert sent == []
    assert reads == 1
