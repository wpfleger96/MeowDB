from __future__ import annotations

import asyncio

from collections.abc import MutableMapping
from typing import Any
from unittest.mock import patch

import pytest

from meowdb.api.request_limits import UploadAuthGuard

pytestmark = pytest.mark.unit


def _run(content_type: str, session: dict[str, Any]) -> tuple[list[MutableMapping[str, Any]], int]:
    """Run the guard around an app that reads the body; return sent messages and body reads."""
    reads = 0
    sent: list[MutableMapping[str, Any]] = []

    async def receive() -> dict[str, Any]:
        nonlocal reads
        reads += 1
        return {"type": "http.request", "body": b"x" * 4096, "more_body": False}

    async def send(message: MutableMapping[str, Any]) -> None:
        sent.append(message)

    async def app(scope: Any, receive: Any, send: Any) -> None:
        await receive()

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/",
        "headers": [(b"content-type", content_type.encode())],
        "session": session,
    }
    with (
        patch("meowdb.api.auth.PASSWORD_HASH", "hash"),
        patch("meowdb.api.auth.IS_LOCALHOST", False),
    ):
        asyncio.run(UploadAuthGuard(app)(scope, receive, send))
    return sent, reads


def test_unauthenticated_upload_refused_before_body_read_returns_401() -> None:
    sent, reads = _run("multipart/form-data; boundary=x", {})

    assert sent[0]["status"] == 401
    assert reads == 0


def test_authenticated_upload_reaches_app() -> None:
    sent, reads = _run("Multipart/Form-Data; boundary=x", {"authenticated": True})

    assert sent == []
    assert reads == 1


def test_unauthenticated_json_reaches_app() -> None:
    sent, reads = _run("application/json", {})

    assert sent == []
    assert reads == 1
