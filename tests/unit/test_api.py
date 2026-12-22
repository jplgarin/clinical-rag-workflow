"""API tests.

We mount the router on a bare app and register a stub adapter with
``embed=False`` so nothing touches the embedding model or the network.
"""

from pathlib import Path
from unittest.mock import MagicMock

import anthropic
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.routes as routes
from adapters.base import BaseAdapter
from core.generator import LLMClient, ReportGenerator
from core.schema import ClinicalFinding, ClinicalFindings
from api.routes import registry, router
from api.security import API_KEY_ENV, API_KEY_HEADER, GenerationSlots


class ApiStubAdapter(BaseAdapter):
    def get_domain(self):
        return "stub"

    def get_knowledge_base_path(self):
        return Path("does-not-exist")

    def format_findings(self, raw):
        if raw.get("boom"):
            raise ValueError("bad findings")
        finding = ClinicalFinding(name=raw.get("name", "m"), value=raw.get("value", 1.0))
        return ClinicalFindings(domain="stub", findings=[finding])

    def get_prompt_templates(self):
        return {"Summary": "{evidence}"}

    def get_report_sections(self):
        return ["Summary"]

    def get_report_metadata(self):
        return {"display_name": "Stub Domain"}


@pytest.fixture
def fake_llm():
    llm = MagicMock(spec=LLMClient)
    llm.complete.return_value = "Section body."
    return llm


@pytest.fixture
def client(fake_llm, monkeypatch):
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    app = FastAPI()
    app.include_router(router)

    generator = ReportGenerator(model="fake", client=fake_llm)

    registry._pipelines.clear()
    registry._adapters.clear()
    registry.register(ApiStubAdapter(), generator=generator, embed=False)
    return TestClient(app)


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "stub" in body["loaded_domains"]


def test_list_domains(client):
    r = client.get("/api/domains")
    assert r.status_code == 200
    data = r.json()
    assert data[0]["domain"] == "stub"
    assert data[0]["metadata"]["display_name"] == "Stub Domain"
    assert data[0]["sections"] == ["Summary"]


def test_generate_success(client):
    r = client.post(
        "/api/generate",
        json={"domain": "stub", "patient": {"age": 12}, "findings": {}},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["domain"] == "stub"
    assert body["report"]["sections"][0]["title"] == "Summary"


def test_generate_unknown_domain(client):
    r = client.post("/api/generate", json={"domain": "nope", "findings": {}})
    assert r.status_code == 404
    assert "unknown domain" in r.json()["detail"]


def test_generate_adapter_error_is_422(client):
    r = client.post(
        "/api/generate", json={"domain": "stub", "findings": {"boom": True}}
    )
    assert r.status_code == 422
    assert "bad findings" in r.json()["detail"]


def test_registry_missing_domain_raises():
    registry._pipelines.clear()
    with pytest.raises(KeyError):
        registry.get("absent")


def test_health_is_degraded_without_domains(client):
    registry._pipelines.clear()
    registry._adapters.clear()
    body = client.get("/api/health").json()
    assert body["status"] == "degraded"
    assert body["loaded_domains"] == []


def test_generate_is_open_when_no_key_is_configured(client):
    assert client.get("/api/health").json()["auth_required"] is False
    r = client.post("/api/generate", json={"domain": "stub", "findings": {}})
    assert r.status_code == 200


def test_generate_requires_the_configured_key(client, fake_llm, monkeypatch):
    monkeypatch.setenv(API_KEY_ENV, "s3cret-value")
    payload = {"domain": "stub", "findings": {}}

    assert client.get("/api/health").json()["auth_required"] is True
    assert client.get("/api/domains").status_code == 200

    missing = client.post("/api/generate", json=payload)
    wrong = client.post("/api/generate", json=payload, headers={API_KEY_HEADER: "nope"})
    assert missing.status_code == wrong.status_code == 401
    assert "s3cret-value" not in missing.text + wrong.text
    fake_llm.complete.assert_not_called()

    ok = client.post(
        "/api/generate", json=payload, headers={API_KEY_HEADER: "s3cret-value"}
    )
    assert ok.status_code == 200


def test_schema_rejection_is_422_with_a_compact_message(client, fake_llm):
    r = client.post(
        "/api/generate",
        json={"domain": "stub", "findings": {"name": "two\nlines"}},
    )
    assert r.status_code == 422
    assert r.json()["detail"] == "name: Value error, must be a single line without control characters"
    fake_llm.complete.assert_not_called()


def test_a_value_that_is_not_a_number_is_422(client):
    r = client.post("/api/generate", json={"domain": "stub", "findings": {"value": "x"}})
    assert r.status_code == 422
    assert "value" in r.json()["detail"]


def test_internal_failure_is_500_and_leaks_nothing(client, fake_llm, caplog):
    fake_llm.complete.side_effect = RuntimeError("cannot read /srv/app/.env: sk-ant-abc")
    r = client.post("/api/generate", json={"domain": "stub", "findings": {}})

    assert r.status_code == 500
    detail = r.json()["detail"]
    assert detail.startswith("report generation failed (reference ")
    assert "/srv/app" not in detail and "sk-ant" not in detail
    # The reference in the response is the one written to the log.
    reference = detail.rsplit(" ", 1)[1].rstrip(")")
    assert reference in caplog.text


def test_model_failure_is_502_and_leaks_nothing(client, fake_llm):
    class UpstreamError(anthropic.APIError):
        def __init__(self):
            Exception.__init__(self, "401 invalid x-api-key sk-ant-abc")

    fake_llm.complete.side_effect = UpstreamError()
    r = client.post("/api/generate", json={"domain": "stub", "findings": {}})
    assert r.status_code == 502
    assert "sk-ant" not in r.text and "x-api-key" not in r.text


def test_generate_is_refused_when_all_slots_are_taken(client, fake_llm, monkeypatch):
    slots = GenerationSlots(1)
    monkeypatch.setattr(routes, "generation_slots", slots)
    assert slots.try_acquire()

    busy = client.post("/api/generate", json={"domain": "stub", "findings": {}})
    assert busy.status_code == 503
    assert busy.headers["retry-after"]
    fake_llm.complete.assert_not_called()

    slots.release()
    assert client.post("/api/generate", json={"domain": "stub", "findings": {}}).status_code == 200
    # The slot is given back after a request, also after a failed one.
    fake_llm.complete.side_effect = RuntimeError("boom")
    assert client.post("/api/generate", json={"domain": "stub", "findings": {}}).status_code == 500
    assert slots.try_acquire()


def test_overlong_domain_is_rejected_by_the_request_model(client):
    r = client.post("/api/generate", json={"domain": "d" * 101, "findings": {}})
    assert r.status_code == 422
