"""End-to-end orchestration: raw payload in, verified report out.

The pipeline is intentionally thin. It wires the adapter, retriever,
generator, and verifier together and logs each hand-off. All the domain
knowledge lives in the adapter; all the heavy lifting lives in the components.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from core.generator import ReportGenerator, render_inputs
from core.retriever import Retriever, default_queries
from core.schema import (
    ClinicalFindings,
    GeneratedReport,
    PatientContext,
    ReportContext,
)
from core.verifier import ReportVerifier

if TYPE_CHECKING:
    from adapters.base import BaseAdapter

logger = logging.getLogger(__name__)


class ClinicalReportPipeline:
    """Compose the four stages into a single ``run`` call."""

    def __init__(
        self,
        retriever: Retriever,
        generator: ReportGenerator,
        verifier: ReportVerifier,
        adapter: "BaseAdapter",
    ):
        self.retriever = retriever
        self.generator = generator
        self.verifier = verifier
        self.adapter = adapter

    def run(self, raw_findings: dict, patient_context: dict) -> GeneratedReport:
        """Run the full pipeline.

        Args:
            raw_findings: The domain-specific payload, as the adapter expects.
            patient_context: Demographic context. Keys not understood by
                :class:`~core.schema.PatientContext` land in
                ``additional_context``.

        Returns:
            A verified :class:`~core.schema.GeneratedReport`.
        """
        findings, patient = self.prepare(raw_findings, patient_context)
        return self.run_prepared(findings, patient)

    def prepare(
        self, raw_findings: dict, patient_context: dict
    ) -> tuple[ClinicalFindings, PatientContext]:
        """Validate the caller's input and map it onto the generic schema.

        This is the only step that reads the raw payload, so whatever it
        raises is about the input. A caller that needs to tell a bad payload
        from a failure further down (the HTTP API does) calls this and
        :meth:`run_prepared` separately.

        Args:
            raw_findings: The domain-specific payload, as the adapter expects.
            patient_context: Demographic context, as for :meth:`run`.

        Returns:
            The findings and the patient context the report is written from.
        """
        domain = self.adapter.get_domain()
        logger.info("pipeline start | domain=%s", domain)

        findings = self.adapter.format_findings(raw_findings)
        logger.info("step 1 format_findings | %d findings", len(findings.findings))
        return findings, _build_patient_context(patient_context)

    def run_prepared(
        self, findings: ClinicalFindings, patient: PatientContext
    ) -> GeneratedReport:
        """Retrieve, generate and verify a report for already prepared input.

        Args:
            findings: The findings returned by :meth:`prepare`.
            patient: The patient context returned by :meth:`prepare`.

        Returns:
            A verified :class:`~core.schema.GeneratedReport`.
        """
        started = time.perf_counter()
        domain = self.adapter.get_domain()

        sections = self.adapter.get_report_sections()
        # An adapter written before get_retrieval_queries existed, and not
        # derived from BaseAdapter, still gets the default queries.
        build_queries = getattr(self.adapter, "get_retrieval_queries", default_queries)
        queries = {section: build_queries(section, findings) for section in sections}
        chunks = self.retriever.retrieve_for_sections(sections, queries=queries)
        retrieved_total = sum(len(v) for v in chunks.values())
        logger.info(
            "step 2 retrieve | %d sections, %d chunks", len(sections), retrieved_total
        )

        context = ReportContext(
            patient=patient, findings=findings, report_sections=sections
        )
        templates = self.adapter.get_prompt_templates()
        report = self.generator.generate_report(context, chunks, templates)
        logger.info("step 3 generate | %d sections written", len(report.sections))

        # The verifier checks each claim against what the generator was given:
        # the evidence on each section, plus the findings and the templates.
        report = self.verifier.verify_report(
            report,
            inputs_text=render_inputs(findings, patient),
            prompt_text="\n".join(templates.values()),
        )
        logger.info("step 4 verify | %d warnings", len(report.warnings))

        elapsed = time.perf_counter() - started
        report.generation_metadata.update(
            {
                "elapsed_seconds": round(elapsed, 3),
                "report_metadata": self.adapter.get_report_metadata(),
            }
        )
        logger.info("pipeline done | domain=%s | %.2fs", domain, elapsed)
        return report


def _build_patient_context(raw: dict) -> PatientContext:
    known = {"age", "sex", "age_group", "additional_context"}
    extra = {k: v for k, v in raw.items() if k not in known}
    payload = {k: v for k, v in raw.items() if k in known}
    if extra:
        payload.setdefault("additional_context", {}).update(extra)
    return PatientContext(**payload)
