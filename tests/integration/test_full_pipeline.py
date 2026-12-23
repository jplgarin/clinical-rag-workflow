"""Full pipeline against the real Neuraxis adapter with mocked LLM + embeddings.

This exercises the genuine wiring (adapter -> retriever -> generator ->
verifier) end to end. Only the two external dependencies are faked: the
embedding model and the LLM call. Everything else is the production code path.
"""

import json
import zlib
from pathlib import Path

import numpy as np
import pytest

from core.generator import ReportGenerator
from core.pipeline import ClinicalReportPipeline
from core.retriever import Retriever, VectorStore
from core.verifier import ReportVerifier
from examples.adhd_neuraxis.adapter import NeuraxisAdapter

SAMPLE = Path("examples/adhd_neuraxis/sample_findings.json")


class HashingModel:
    """Cheap deterministic embedder so we avoid downloading a real model.

    crc32 and not the built-in ``hash``, which is salted per process and
    would give different embeddings on every run.
    """

    DIM = 32

    def encode(self, texts, show_progress_bar=False):
        vectors = []
        for t in texts:
            v = np.zeros(self.DIM, dtype=np.float32)
            for token in t.lower().split():
                v[zlib.crc32(token.encode("utf-8")) % self.DIM] += 1.0
            vectors.append(v)
        return np.asarray(vectors, dtype=np.float32)


class CannedLLM:
    """Echoes a plausible, evidence-grounded body for any section."""

    def complete(self, system, user, max_tokens, temperature):
        return (
            "The theta beta ratio was elevated relative to the normative mean [1]. "
            "This pattern is reported in a subgroup of children with ADHD [1]."
        )


@pytest.fixture
def pipeline():
    adapter = NeuraxisAdapter()
    store = VectorStore(name="adhd")
    store._model = HashingModel()
    store.load_documents(adapter.get_knowledge_base_path())
    store.embed_documents()

    retriever = Retriever([store])
    generator = ReportGenerator(model="fake", client=CannedLLM())
    return ClinicalReportPipeline(retriever, generator, ReportVerifier(), adapter)


def test_knowledge_base_loaded(pipeline):
    store = pipeline.retriever.stores[0]
    assert len(store) > 0


def test_full_run_over_sample(pipeline):
    raw = json.loads(SAMPLE.read_text())
    report = pipeline.run(raw, {"age": raw["patient_age"], "sex": raw["patient_sex"]})

    expected = NeuraxisAdapter().get_report_sections()
    assert [s.title for s in report.sections] == expected
    assert all(s.content for s in report.sections)
    assert report.sources_used  # retrieval actually pulled evidence
    assert 0.0 <= report.overall_confidence <= 1.0
    assert report.generation_metadata["domain"] == "adhd_neuraxis"


def test_each_section_has_supporting_chunks(pipeline):
    raw = json.loads(SAMPLE.read_text())
    report = pipeline.run(raw, {"age": 12, "sex": "M"})
    assert any(s.supporting_chunks for s in report.sections)


def test_shap_features_are_drivers_not_graded_findings():
    raw = json.loads(SAMPLE.read_text())
    findings = NeuraxisAdapter().format_findings(raw)
    drivers = [f for f in findings.findings if f.metadata.get("kind") == "shap_feature"]

    assert len(drivers) == len(raw["top_shap_features"])
    # A negative attribution (Cz_beta_rel pushes away from ADHD) used to be
    # written into the prompt as "borderline", a large one as "abnormal".
    assert {f.status for f in drivers} == {"ungraded"}
    # Cz_beta_rel has a negative attribution: it lowered the score.
    labels = {f.name: f.label for f in drivers}
    assert "raised the score" in labels["F3_theta_rel"]
    assert "lowered the score" in labels["Cz_beta_rel"]
    assert all("no reference range" in label for label in labels.values())
    assert all(f not in findings.abnormal for f in drivers)


def test_retrieval_differs_between_cases(pipeline):
    theta = pipeline.run(
        {"top_shap_features": [{"name": "Fz_theta_beta_ratio", "value": 3.2, "shap_value": 0.2}]},
        {"age": 9},
    )
    shap = pipeline.run(
        {"top_shap_features": [{"name": "SHAP_classifier_probability", "value": 0.9, "shap_value": 0.2}]},
        {"age": 9},
    )

    def ids(report):
        return [[c.chunk_id for c in s.supporting_chunks] for s in report.sections]

    assert ids(theta) != ids(shap)


def test_returned_chunks_do_not_carry_server_paths(pipeline):
    raw = json.loads(SAMPLE.read_text())
    report = pipeline.run(raw, {"age": 12, "sex": "M"})
    root = str(NeuraxisAdapter().get_knowledge_base_path().resolve().parent)
    assert root not in report.model_dump_json()


def test_probability_is_ungraded_and_z_score_reaches_the_prompt():
    raw = json.loads(SAMPLE.read_text())
    findings = {f.name: f for f in NeuraxisAdapter().format_findings(raw).findings}
    assert findings["adhd_probability"].status == "ungraded"
    assert "model estimate" in findings["adhd_probability"].label
    assert findings["TBR_Fz"].label == "abnormal, z-score 2.75"
