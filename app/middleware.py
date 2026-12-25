"""Pure ASGI middleware for request correlation IDs and optional API-key tenant auth.

Using pure ASGI middleware (rather than Starlette's ``BaseHTTPMiddleware``) avoids
buffering ``StreamingResponse`` bodies so Server-Sent Events (SSE) flush token by
token, and lets non-HTTP scopes (lifespan, WebSockets) pass through untouched.
"""

from __future__ import annotations

import uuid

from fastapi.responses import JSONResponse
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import Settings

_PUBLIC_PREFIXES: tuple[str, ...] = ("/health", "/docs", "/openapi.json", "/redoc")


class CorrelationIdMiddleware:
    """Propagates or generates ``X-Request-Id`` on every HTTP request/response."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        request_id = headers.get("x-request-id") or uuid.uuid4().hex
        state = scope.setdefault("state", {})
        state["request_id"] = request_id

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                response_headers = MutableHeaders(scope=message)
                response_headers["X-Request-Id"] = request_id
            await send(message)

        await self.app(scope, receive, send_with_request_id)


class ApiKeyAuthMiddleware:
    """Optional API-key enforcement mapping ``X-Api-Key``/Bearer tokens to ``X-Tenant-Id``."""

    def __init__(self, app: ASGIApp, settings: Settings) -> None:
        self.app = app
        self._settings = settings

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if not self._settings.require_api_key or path.startswith(_PUBLIC_PREFIXES):
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        api_key = headers.get("x-api-key", "").strip()
        if not api_key:
            auth = headers.get("authorization", "")
            if auth.lower().startswith("bearer "):
                api_key = auth[7:].strip()

        tenant = self._settings.api_keys.get(api_key)
        if not tenant:
            response = JSONResponse(
                status_code=401,
                content={"detail": "A valid X-Api-Key header or Bearer token is required."},
            )
            await response(scope, receive, send)
            return

        state = scope.setdefault("state", {})
        state["tenant_id"] = tenant

        async def send_with_tenant(message: Message) -> None:
            if message["type"] == "http.response.start":
                response_headers = MutableHeaders(scope=message)
                response_headers["X-Tenant-Id"] = tenant
            await send(message)

        await self.app(scope, receive, send_with_tenant)
