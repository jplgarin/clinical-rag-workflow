"""FastAPI application entrypoint.

Run locally with::

    uvicorn api.main:app --reload

The web UI is served at ``/app`` and the JSON API lives under ``/api``.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from core import __version__
from api.routes import registry, router
from api.security import (
    API_KEY_ENV,
    API_KEY_HEADER,
    DEFAULT_MAX_REQUEST_BYTES,
    MAX_REQUEST_BYTES_ENV,
    BodySizeLimitMiddleware,
    SecurityHeadersMiddleware,
    configured_api_key,
    positive_int_from_env,
)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
logger = logging.getLogger("clinical_rag")

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

CORS_ORIGINS_ENV = "CORS_ORIGINS"


def cors_origins() -> list[str]:
    """Origins allowed to call the API from a browser on another site.

    Empty by default. The bundled UI is served from the same origin and needs
    none. A wildcard would let any web page a user visits call a service
    running on their machine and read the reports it returns.
    """
    raw = os.getenv(CORS_ORIGINS_ENV, "")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def _load_adapters() -> None:
    """Discover and register adapters at startup.

    The bundled Neuraxis example is registered when present. Real deployments
    typically replace this with their own registration, or drive it from
    configuration. Failures are logged but do not abort startup, so the
    service still answers /health while one domain is misconfigured.
    """
    try:
        from examples.adhd_neuraxis.adapter import NeuraxisAdapter

        registry.register(NeuraxisAdapter())
    except Exception:  # pragma: no cover - best-effort discovery
        logger.exception("could not register the Neuraxis example adapter")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("starting clinical-rag-workflow v%s", __version__)
    if configured_api_key() is None:
        logger.warning(
            "%s is not set: POST /api/generate is open to anyone who can reach "
            "this service and every call is billed to the Anthropic key. Set "
            "it before exposing the service beyond this machine.",
            API_KEY_ENV,
        )
    _load_adapters()
    logger.info("ready | domains=%s", registry.domains())
    yield
    logger.info("shutting down")


app = FastAPI(
    title="Clinical RAG Workflow",
    description="Domain-agnostic clinical report generation with RAG.",
    version=__version__,
    lifespan=lifespan,
)

_allowed_origins = cors_origins()
if _allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", API_KEY_HEADER],
    )
app.add_middleware(
    BodySizeLimitMiddleware,
    max_bytes=positive_int_from_env(MAX_REQUEST_BYTES_ENV, DEFAULT_MAX_REQUEST_BYTES),
)
# Added last so it wraps everything, including the responses the two above
# produce themselves.
app.add_middleware(SecurityHeadersMiddleware)

app.include_router(router)


@app.get("/health", tags=["meta"])
def health() -> dict:
    """Plain liveness check: ``ok`` for as long as the process answers.

    ``/api/health`` is the one that also says whether a domain is loaded.
    """
    return {"status": "ok", "version": __version__}


@app.get("/", include_in_schema=False)
def index() -> RedirectResponse:
    return RedirectResponse(url="/app/")


if WEB_DIR.exists():
    app.mount("/app", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
