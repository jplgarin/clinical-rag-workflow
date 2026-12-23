"""Access control, request limits and response headers for the HTTP API.

``POST /api/generate`` spends money on every call: one model request per
report section. These pieces keep that endpoint from being open to anyone who
can reach the service, and bound what a single request or a burst of requests
can cost.
"""

from __future__ import annotations

import hmac
import logging
import os
import threading
from typing import Optional

from fastapi import Header, HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)

API_KEY_ENV = "CLINICAL_RAG_API_KEY"
API_KEY_HEADER = "X-API-Key"

MAX_REQUEST_BYTES_ENV = "MAX_REQUEST_BYTES"
DEFAULT_MAX_REQUEST_BYTES = 256 * 1024

MAX_CONCURRENT_GENERATIONS_ENV = "MAX_CONCURRENT_GENERATIONS"
DEFAULT_MAX_CONCURRENT_GENERATIONS = 4
BUSY_RETRY_AFTER_SECONDS = 5

# The bundled UI loads only its own script and stylesheet, so everything can
# be limited to the same origin.
UI_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)
UI_PATH_PREFIX = "/app"
API_PATH_PREFIX = "/api/"


def configured_api_key() -> Optional[str]:
    """Return the API key the service requires, or ``None`` when it is open."""
    key = os.getenv(API_KEY_ENV, "").strip()
    return key or None


def require_api_key(
    x_api_key: Optional[str] = Header(default=None, alias=API_KEY_HEADER),
) -> None:
    """FastAPI dependency: refuse the request unless it carries the API key.

    When ``CLINICAL_RAG_API_KEY`` is not set the service is open and every
    request passes, which is the local quickstart. The comparison runs in
    constant time so the key cannot be recovered from response timing.

    Raises:
        HTTPException: 401 when a key is required and the header is missing
            or does not match.
    """
    expected = configured_api_key()
    if expected is None:
        return
    supplied = x_api_key or ""
    if not hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(
            status_code=401,
            detail=f"missing or invalid API key (send it in the {API_KEY_HEADER} header)",
        )


def positive_int_from_env(name: str, default: int) -> int:
    """Read a positive integer setting, falling back to ``default``.

    A value that is not a positive integer is ignored with a warning, so a
    typo cannot switch a limit off.
    """
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        logger.warning("%s=%r is not a positive integer; using %d", name, raw, default)
        return default
    return value


class GenerationSlots:
    """A fixed number of report generations allowed to run at once.

    Each generation holds a worker thread for as long as the model takes to
    write every section. Without a cap, a burst of requests fills the thread
    pool and the health endpoints stop answering.
    """

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._semaphore = threading.BoundedSemaphore(limit)

    def try_acquire(self) -> bool:
        """Take a slot if one is free. Never blocks."""
        return self._semaphore.acquire(blocking=False)

    def release(self) -> None:
        """Give a slot back."""
        self._semaphore.release()


class BodySizeLimitMiddleware:
    """Refuse request bodies over ``max_bytes`` with 413.

    The findings payload is free-form and ends up in the prompt, so its size
    is what bounds the cost of a request. A declared ``Content-Length`` over
    the limit is refused before the body is read; a body sent without one is
    counted as it arrives.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared = _content_length(scope)
        if declared is not None and declared > self.max_bytes:
            await self._refuse(send)
            return

        received = 0

        async def counting_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise HTTPException(status_code=413, detail=self._detail())
            return message

        await self.app(scope, counting_receive, send)

    def _detail(self) -> str:
        return f"request body is larger than {self.max_bytes} bytes"

    async def _refuse(self, send: Send) -> None:
        body = ('{"detail":"%s"}' % self._detail()).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def _content_length(scope: Scope) -> Optional[int]:
    """Return the declared body size, or ``None`` when it is absent or malformed."""
    for name, value in scope.get("headers") or []:
        if name == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None
    return None


class SecurityHeadersMiddleware:
    """Add the response headers a browser needs to treat the service safely.

    Every response is marked non-sniffable and non-frameable. API responses
    carry report text, so they are marked non-cacheable. The bundled UI gets a
    content security policy limited to its own origin. The interactive API
    docs are left without one because they load their assets from a CDN.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        extra: list[tuple[bytes, bytes]] = [
            (b"x-content-type-options", b"nosniff"),
            (b"x-frame-options", b"DENY"),
            (b"referrer-policy", b"no-referrer"),
        ]
        if path.startswith(API_PATH_PREFIX):
            extra.append((b"cache-control", b"no-store"))
        if path == UI_PATH_PREFIX or path.startswith(UI_PATH_PREFIX + "/"):
            extra.append(
                (b"content-security-policy", UI_CONTENT_SECURITY_POLICY.encode("ascii"))
            )

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers") or [])
                present = {name.lower() for name, _ in headers}
                headers.extend(h for h in extra if h[0] not in present)
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)
