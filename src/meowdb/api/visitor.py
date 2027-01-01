"""Anonymous visitor identity, so a browser can change only its own votes."""

from __future__ import annotations

import re
import secrets

from fastapi import Request, Response

from meowdb.config import IS_LOCALHOST

VISITOR_COOKIE = "meowdb_visitor"
_VISITOR_RE = re.compile(r"[A-Za-z0-9_-]{32}")


def visitor_id(request: Request, response: Response) -> str:
    """Return the caller's visitor ID, issuing a new cookie if it is missing or malformed."""
    vid = request.cookies.get(VISITOR_COOKIE, "")
    if not _VISITOR_RE.fullmatch(vid):
        vid = secrets.token_urlsafe(24)
        response.set_cookie(
            VISITOR_COOKIE,
            vid,
            max_age=365 * 24 * 3600,
            httponly=True,
            secure=not IS_LOCALHOST,
            samesite="lax",
        )
    return vid
