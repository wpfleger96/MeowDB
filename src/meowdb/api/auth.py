from __future__ import annotations

import hashlib
import ipaddress
import logging
import time

import bcrypt

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.requests import HTTPConnection

from meowdb.config import IS_LOCALHOST, PASSWORD_HASH

_logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])

_failed_attempts: dict[str, tuple[int, float]] = {}
_MAX_ATTEMPTS = 5
_LOCKOUT_BASE_SECONDS = 30
_MAX_TRACKED_ADDRESSES = 1000
# Also the longest lockout, so a record is only dropped once it can no longer lock anyone out.
_RECORD_TTL_SECONDS = 3600


def _client_ip(request: Request) -> str:
    if not IS_LOCALHOST:
        # Cloudflare sets this itself; anything that isn't an address (spaces, quotes) is
        # ignored so it can't reach the logs or the limiters.
        try:
            return str(ipaddress.ip_address(request.headers.get("cf-connecting-ip", "")))
        except ValueError:
            pass
    return request.client.host if request.client else "unknown"


def _check_lockout(ip: str) -> None:
    if ip not in _failed_attempts:
        return
    count, last_time = _failed_attempts[ip]
    if time.time() - last_time > _RECORD_TTL_SECONDS:
        del _failed_attempts[ip]
        return
    if count < _MAX_ATTEMPTS:
        return
    exponent = min(count - _MAX_ATTEMPTS, 7)
    lockout_duration = min(_LOCKOUT_BASE_SECONDS * (2**exponent), _RECORD_TTL_SECONDS)
    # The count is kept after the lockout ends, so each further failure doubles it.
    if time.time() - last_time < lockout_duration:
        raise HTTPException(status_code=429, detail="Too many failed attempts. Try again later.")


def _record_failure(ip: str) -> None:
    # Re-inserting keeps the dict ordered by last failure, oldest first.
    count = _failed_attempts.pop(ip, (0, 0.0))[0]
    _failed_attempts[ip] = (count + 1, time.time())
    while len(_failed_attempts) > _MAX_TRACKED_ADDRESSES:
        del _failed_attempts[next(iter(_failed_attempts))]


def _record_success(ip: str) -> None:
    _failed_attempts.pop(ip, None)


SESSION_MAX_AGE_SECONDS = 7 * 24 * 3600


def password_fingerprint() -> str | None:
    return hashlib.sha256(PASSWORD_HASH.encode()).hexdigest() if PASSWORD_HASH else None


def _has_live_session(conn: HTTPConnection) -> bool:
    session_id = conn.session.get("sid")
    fingerprint = password_fingerprint()
    return (
        fingerprint is not None
        and isinstance(session_id, str)
        and conn.app.state.db.is_auth_session_valid(session_id, fingerprint)
    )


def is_authenticated(conn: HTTPConnection) -> bool:
    return (not PASSWORD_HASH and IS_LOCALHOST) or _has_live_session(conn)


async def require_auth(request: Request) -> None:
    if not is_authenticated(request):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required"
        )


class LoginRequest(BaseModel):
    password: str


@router.post("/login")
async def login(body: LoginRequest, request: Request) -> dict[str, str]:
    ip = _client_ip(request)
    _check_lockout(ip)

    if not PASSWORD_HASH:
        raise HTTPException(status_code=503, detail="Authentication not configured")

    try:
        valid = await run_in_threadpool(
            bcrypt.checkpw, body.password.encode(), PASSWORD_HASH.encode()
        )
    except ValueError:
        valid = False

    if valid:
        _record_success(ip)
        _end_session(request)
        request.session["sid"] = request.app.state.db.create_auth_session(
            password_fingerprint(), time.time() + SESSION_MAX_AGE_SECONDS
        )
        _logger.info("Login success from %s", ip)
        return {"status": "ok"}

    _record_failure(ip)
    _logger.warning("Login failure from %s (attempt %d)", ip, _failed_attempts.get(ip, (0,))[0])
    raise HTTPException(status_code=401, detail="Invalid password")


def _end_session(request: Request) -> None:
    session_id = request.session.get("sid")
    if isinstance(session_id, str):
        request.app.state.db.delete_auth_session(session_id)
    request.session.clear()


@router.post("/logout")
async def logout(request: Request) -> dict[str, str]:
    _end_session(request)
    return {"status": "ok"}


def auth_status_payload(request: Request) -> dict[str, bool]:
    return {
        "authenticated": _has_live_session(request),
        "auth_required": bool(PASSWORD_HASH) or not IS_LOCALHOST,
    }


@router.get("/status")
async def auth_status(request: Request) -> dict[str, bool]:
    return auth_status_payload(request)
