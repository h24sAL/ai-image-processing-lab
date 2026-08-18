"""Optional shared-password gate for public / LAN exposure.

When env ``AILAB_ACCESS_PASSWORD`` is set (non-empty), all ``/api/*`` routes
except ``/api/health`` require either:

- header ``X-AILab-Password: <password>``, or
- header ``Authorization: Bearer <password>``, or
- query ``ailab_password=<password>`` (for browser navigations such as HTML reports).

When the env var is unset or empty, the gate is disabled (local lab default).
"""

from __future__ import annotations

import os
import secrets
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response


HEALTH_PATH = "/api/health"
PASSWORD_HEADER = "X-AILab-Password"
QUERY_PARAM = "ailab_password"


def access_password() -> str | None:
    value = os.environ.get("AILAB_ACCESS_PASSWORD", "").strip()
    return value or None


def auth_required() -> bool:
    return access_password() is not None


def extract_provided_password(request: Request) -> str | None:
    header = request.headers.get(PASSWORD_HEADER)
    if header is not None and header.strip():
        return header.strip()

    auth = request.headers.get("Authorization")
    if auth:
        scheme, _, token = auth.partition(" ")
        if scheme.lower() == "bearer" and token.strip():
            return token.strip()

    query = request.query_params.get(QUERY_PARAM)
    if query is not None and query.strip():
        return query.strip()

    return None


def password_matches(provided: str | None, expected: str) -> bool:
    if provided is None:
        return False
    # compare_digest requires equal-length strings; pad via hmac-style length check.
    if len(provided) != len(expected):
        # Still run compare_digest on equal-length dummies to reduce timing skew.
        secrets.compare_digest(expected, expected)
        return False
    return secrets.compare_digest(provided, expected)


class AccessPasswordMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        expected = access_password()
        if expected is None:
            return await call_next(request)

        path = request.url.path
        if path == HEALTH_PATH or not path.startswith("/api"):
            return await call_next(request)

        provided = extract_provided_password(request)
        if not password_matches(provided, expected):
            return JSONResponse(
                {"detail": "Unauthorized. Provide X-AILab-Password or Authorization: Bearer."},
                status_code=401,
            )
        return await call_next(request)
