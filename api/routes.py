"""HTTP routes and the in-process adapter registry.

The registry owns one fully wired pipeline per domain. Building a pipeline
embeds that domain's knowledge base once at startup, so requests only pay for
retrieval and generation.
"""

from __future__ import annotations

import logging
import os
import uuid
from typing import Optional

import anthropic
from fastapi import APIRouter, Depends, HTTPException
from pydantic import ValidationError

from adapters.base import BaseAdapter
from core import __version__
from core.generator import ReportGenerator
from core.pipeline import ClinicalReportPipeline
from core.retriever import DEFAULT_EMBEDDING_MODEL, Retriever, VectorStore
from core.verifier import ReportVerifier, embedder_from_model
from api.models import (
    DomainInfo,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
)
from api.security import (
    BUSY_RETRY_AFTER_SECONDS,
    DEFAULT_MAX_CONCURRENT_GENERATIONS,
    MAX_CONCURRENT_GENERATIONS_ENV,
    GenerationSlots,
    configured_api_key,
    positive_int_from_env,
    require_api_key,
)

logger = logging.getLogger(__name__)

EMBEDDING_MODEL_ENV = "EMBEDDING_MODEL"

# Longest input error message returned to a caller.
MAX_ERROR_DETAIL_CHARS = 500
# Hex digits of the reference that ties a 500 response to its log entry.
ERROR_REFERENCE_CHARS = 8

STATUS_OK = "ok"
STATUS_DEGRADED = "degraded"


class Registry:
    """Holds the adapters and pipelines available to the API."""

    def __init__(self) -> None:
        self._pipelines: dict[str, ClinicalReportPipeline] = {}
        self._adapters: dict[str, BaseAdapter] = {}

    def register(
        self,
        adapter: BaseAdapter,
        generator: Optional[ReportGenerator] = None,
        embed: bool = True,
    ) -> None:
        """Wire an adapter into a ready-to-run pipeline.

        Args:
            adapter: The domain adapter to register.
            generator: Generator to use. A default is created when omitted.
            embed: When ``True``, load and embed the domain knowledge base now.
                Set ``False`` in tests to skip the embedding model.
        """
        domain = adapter.get_domain()
        retriever = Retriever()
        embedder = None
        if embed:
            store = VectorStore(
                name=domain,
                model_name=os.getenv(EMBEDDING_MODEL_ENV) or DEFAULT_EMBEDDING_MODEL,
            )
            kb_path = adapter.get_knowledge_base_path()
            if kb_path.exists():
                store.load_documents(kb_path)
                store.embed_documents()
                retriever.add_store(store)
                # Reuse the store's loaded model so the verifier judges
                # grounding by semantic similarity, not strict token overlap.
                embedder = embedder_from_model(store.model)
            else:
                logger.warning("knowledge path missing for %s: %s", domain, kb_path)

        pipeline = ClinicalReportPipeline(
            retriever=retriever,
            generator=generator or ReportGenerator(),
            verifier=ReportVerifier(embedder=embedder),
            adapter=adapter,
        )
        self._pipelines[domain] = pipeline
        self._adapters[domain] = adapter
        logger.info("registered domain '%s'", domain)

    def get(self, domain: str) -> ClinicalReportPipeline:
        if domain not in self._pipelines:
            raise KeyError(domain)
        return self._pipelines[domain]

    def domains(self) -> list[str]:
        return sorted(self._pipelines)

    def adapter(self, domain: str) -> BaseAdapter:
        return self._adapters[domain]


# Single process-wide registry, populated by the app lifespan.
registry = Registry()

# How many reports may be in generation at once, across all domains.
generation_slots = GenerationSlots(
    positive_int_from_env(
        MAX_CONCURRENT_GENERATIONS_ENV, DEFAULT_MAX_CONCURRENT_GENERATIONS
    )
)

router = APIRouter(prefix="/api", tags=["reports"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness and readiness, including which domains are loaded.

    A service with no domain cannot generate anything, which happens when
    adapter registration failed at startup. It reports ``degraded`` so the
    misconfiguration is visible instead of looking healthy.
    """
    domains = registry.domains()
    return HealthResponse(
        status=STATUS_OK if domains else STATUS_DEGRADED,
        loaded_domains=domains,
        version=__version__,
        auth_required=configured_api_key() is not None,
    )


@router.get("/domains", response_model=list[DomainInfo])
def list_domains() -> list[DomainInfo]:
    """List every registered domain with its metadata and section layout."""
    out: list[DomainInfo] = []
    for domain in registry.domains():
        adapter = registry.adapter(domain)
        out.append(
            DomainInfo(
                domain=domain,
                metadata=adapter.get_report_metadata(),
                sections=adapter.get_report_sections(),
            )
        )
    return out


@router.post(
    "/generate",
    response_model=GenerateResponse,
    dependencies=[Depends(require_api_key)],
)
def generate(request: GenerateRequest) -> GenerateResponse:
    """Generate a verified report for the requested domain.

    Errors are reported by where they come from: 404 for an unknown domain,
    422 for a payload the adapter or the schema rejects, 502 when the call to
    the language model fails, 503 when too many reports are in generation,
    and 500 for anything else. Only the 422 carries the underlying message,
    because it is about the caller's own input. The others are logged in
    full and answered with a fixed text, so nothing internal (paths,
    upstream error bodies) reaches the client.
    """
    try:
        pipeline = registry.get(request.domain)
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail=f"unknown domain '{request.domain}'. "
            f"Available: {registry.domains()}",
        )

    if not generation_slots.try_acquire():
        raise HTTPException(
            status_code=503,
            detail="too many reports are being generated; try again shortly",
            headers={"Retry-After": str(BUSY_RETRY_AFTER_SECONDS)},
        )
    try:
        try:
            findings, patient = pipeline.prepare(request.findings, request.patient)
        except Exception as exc:  # whatever is raised here is about the input
            logger.info(
                "payload rejected for domain %r: %s", request.domain, type(exc).__name__
            )
            raise HTTPException(status_code=422, detail=_input_error(exc)) from exc

        try:
            report = pipeline.run_prepared(findings, patient)
        except anthropic.APIError as exc:
            logger.exception("model request failed for domain %r", request.domain)
            raise HTTPException(
                status_code=502,
                detail="the language model request failed; see the server log",
            ) from exc
        except Exception as exc:
            reference = uuid.uuid4().hex[:ERROR_REFERENCE_CHARS]
            logger.exception(
                "generation failed for domain %r (reference %s)",
                request.domain,
                reference,
            )
            raise HTTPException(
                status_code=500,
                detail=f"report generation failed (reference {reference})",
            ) from exc
    finally:
        generation_slots.release()
    return GenerateResponse(domain=request.domain, report=report)


def _input_error(exc: Exception) -> str:
    """Describe a rejected payload to the caller who sent it."""
    if isinstance(exc, ValidationError):
        text = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors(include_url=False)
        )
    else:
        text = str(exc) or type(exc).__name__
        if isinstance(exc, KeyError):
            text = f"missing field {text}"
    return text[:MAX_ERROR_DETAIL_CHARS]
