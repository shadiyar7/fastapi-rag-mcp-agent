"""HTTP middleware for request correlation IDs and optional API-key tenant auth."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import Settings

RequestHandler = Callable[[Request], Awaitable[Response]]

_PUBLIC_PREFIXES: tuple[str, ...] = ("/health", "/docs", "/openapi.json", "/redoc")


class CorrelationIdMiddleware(BaseHTTPMiddleware):
    """Propagates or generates X-Request-Id on every HTTP request/response."""

    async def dispatch(self, request: Request, call_next: RequestHandler) -> Response:
        request_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-Id"] = request_id
        return response


class ApiKeyAuthMiddleware(BaseHTTPMiddleware):
    """Optional API-key enforcement mapping X-Api-Key/Bearer tokens to X-Tenant-Id."""

    def __init__(self, app, settings: Settings) -> None:
        super().__init__(app)
        self._settings = settings

    async def dispatch(self, request: Request, call_next: RequestHandler) -> Response:
        if not self._settings.require_api_key or request.url.path.startswith(_PUBLIC_PREFIXES):
            return await call_next(request)

        api_key = request.headers.get("X-Api-Key", "").strip()
        if not api_key:
            auth = request.headers.get("Authorization", "")
            if auth.lower().startswith("bearer "):
                api_key = auth[7:].strip()

        tenant = self._settings.api_keys.get(api_key)
        if not tenant:
            return JSONResponse(
                status_code=401,
                content={"detail": "A valid X-Api-Key header or Bearer token is required."},
            )

        request.state.tenant_id = tenant
        response = await call_next(request)
        response.headers["X-Tenant-Id"] = tenant
        return response
