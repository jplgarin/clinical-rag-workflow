from pathlib import Path
from unittest.mock import MagicMock

from adapters.base import BaseAdapter
from core.generator import LLMClient, ReportGenerator
from core.pipeline import ClinicalReportPipeline, _build_patient_context
from core.retriever import Retriever, VectorStore
from core.schema import ClinicalFinding, ClinicalFindings, RetrievedChunk
from core.verifier import ReportVerifier


class StubAdapter(BaseAdapter):
    def get_domain(self):
        return "stub"

    def get_knowledge_base_path(self):
        return Path(".")

    def format_findings(self, raw):
        return ClinicalFindings(
            domain="stub",
            findings=[ClinicalFinding(name="m", value=raw.get("m", 1.0))],
        )

    def get_prompt_templates(self):
        return {"Summary": "{evidence}"}

    def get_report_sections(self):
        return ["Summary"]

    def get_report_metadata(self):
        return {"display_name": "Stub"}


def build_pipeline(llm_text="Body text [1]."):
    client = MagicMock(spec=LLMClient)
    client.complete.return_value = llm_text
    generator = ReportGenerator(model="fake", client=client)

    store = MagicMock(spec=VectorStore)
    store.search.return_value = [
        RetrievedChunk(
            content="Body text supporting evidence.",
            source="s.txt",
            relevance_score=0.7,
            chunk_id="s::0",
        )
    ]
    retriever = Retriever([store])
    return ClinicalReportPipeline(retriever, generator, ReportVerifier(), StubAdapter())


class RecordingStore:
    """Stands in for a VectorStore and records the queries it is asked."""

    def __init__(self):
        self.queries = []

    def search(self, query, top_k=5):
        self.queries.append(query)
        return [
            RetrievedChunk(
                content=f"Passage about {query}.",
                source="s.txt",
                relevance_score=0.7,
                chunk_id=f"s::{query}",
            )
        ]


class NamedFindingAdapter(StubAdapter):
    def format_findings(self, raw):
        return ClinicalFindings(
            domain="stub",
            findings=[ClinicalFinding(name=raw["name"], value=1.0, status="abnormal")],
        )


def pipeline_with(adapter, store):
    client = MagicMock(spec=LLMClient)
    client.complete.return_value = "Body text [1]."
    generator = ReportGenerator(model="fake", client=client)
    return ClinicalReportPipeline(Retriever([store]), generator, ReportVerifier(), adapter)


def test_retrieval_follows_the_case_not_only_the_section_title():
    store = RecordingStore()
    pipeline = pipeline_with(NamedFindingAdapter(), store)

    first = pipeline.run({"name": "Fz_theta_beta_ratio"}, {})
    second = pipeline.run({"name": "O1_alpha_rel"}, {})

    assert store.queries == ["Summary", "Fz theta beta ratio", "Summary", "O1 alpha rel"]
    ids = [[c.chunk_id for c in r.sections[0].supporting_chunks] for r in (first, second)]
    assert ids[0] != ids[1]


def test_an_adapter_can_retrieve_by_title_alone():
    class TitleOnly(NamedFindingAdapter):
        def get_retrieval_queries(self, section, findings):
            return [section]

    store = RecordingStore()
    pipeline_with(TitleOnly(), store).run({"name": "Fz_theta_beta_ratio"}, {})
    assert store.queries == ["Summary"]


def test_an_adapter_without_the_query_method_gets_the_default():
    class Legacy:
        """Follows the adapter contract as it was before retrieval queries."""

        def __init__(self):
            self._inner = NamedFindingAdapter()

        def get_domain(self):
            return self._inner.get_domain()

        def format_findings(self, raw):
            return self._inner.format_findings(raw)

        def get_report_sections(self):
            return self._inner.get_report_sections()

        def get_prompt_templates(self):
            return self._inner.get_prompt_templates()

        def get_report_metadata(self):
            return self._inner.get_report_metadata()

    store = RecordingStore()
    pipeline_with(Legacy(), store).run({"name": "TBR_Fz"}, {})
    assert store.queries == ["Summary", "TBR Fz"]


def test_prepare_and_run_prepared_together_equal_run():
    pipeline = build_pipeline()
    findings, patient = pipeline.prepare({"m": 2.0}, {"age": 12, "sex": "M"})
    assert findings.findings[0].value == 2.0
    assert patient.age == 12
    report = pipeline.run_prepared(findings, patient)
    assert [s.title for s in report.sections] == ["Summary"]


def test_build_patient_context_routes_extras():
    ctx = _build_patient_context({"age": 12, "sex": "M", "weird": "value"})
    assert ctx.age == 12
    assert ctx.additional_context["weird"] == "value"


def test_pipeline_run_produces_report():
    pipeline = build_pipeline()
    report = pipeline.run({"m": 2.0}, {"age": 12, "sex": "M"})
    assert [s.title for s in report.sections] == ["Summary"]
    assert report.sources_used == ["s.txt"]
    assert "elapsed_seconds" in report.generation_metadata
    assert report.generation_metadata["report_metadata"]["display_name"] == "Stub"


def test_pipeline_calls_each_stage_in_order():
    pipeline = build_pipeline()
    pipeline.adapter = MagicMock(wraps=StubAdapter())
    pipeline.run({"m": 1.0}, {})
    pipeline.adapter.format_findings.assert_called_once()
    pipeline.adapter.get_report_sections.assert_called()
    pipeline.adapter.get_prompt_templates.assert_called_once()
