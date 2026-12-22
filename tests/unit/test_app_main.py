"""Cover the app wiring in api.main without running the embedding lifespan.

The TestClient is used outside a context manager on purpose, so the startup
hook (which would load the embedding model) does not fire.
"""

from fastapi.testclient import TestClient

from api.main import CORS_ORIGINS_ENV, app, cors_origins
from api.security import DEFAULT_MAX_REQUEST_BYTES, UI_CONTENT_SECURITY_POLICY
from core import __version__


def test_plain_health():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": __version__}


def test_root_redirects_to_app():
    client = TestClient(app)
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (307, 308)
    assert r.headers["location"] == "/app/"


def test_web_static_mounted():
    client = TestClient(app)
    r = client.get("/app/")
    assert r.status_code == 200
    assert "Clinical RAG Workflow" in r.text


def test_no_cross_origin_access_by_default(monkeypatch):
    monkeypatch.delenv(CORS_ORIGINS_ENV, raising=False)
    assert cors_origins() == []

    client = TestClient(app)
    preflight = client.options(
        "/api/generate",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert "access-control-allow-origin" not in preflight.headers
    simple = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in simple.headers


def test_cors_origins_are_trimmed_and_blanks_dropped(monkeypatch):
    monkeypatch.setenv(CORS_ORIGINS_ENV, " https://a.example , ,https://b.example")
    assert cors_origins() == ["https://a.example", "https://b.example"]


def test_security_headers():
    client = TestClient(app)

    ui = client.get("/app/")
    assert ui.headers["content-security-policy"] == UI_CONTENT_SECURITY_POLICY
    assert ui.headers["x-content-type-options"] == "nosniff"
    assert ui.headers["x-frame-options"] == "DENY"

    api = client.get("/api/health")
    assert api.headers["cache-control"] == "no-store"
    assert api.headers["x-content-type-options"] == "nosniff"
    # The interactive docs load their assets from a CDN, so no policy there.
    assert "content-security-policy" not in client.get("/docs").headers


def test_oversized_body_is_refused_before_it_is_parsed():
    client = TestClient(app)
    too_big = b'{"domain": "x", "findings": {"pad": "' + b"a" * DEFAULT_MAX_REQUEST_BYTES + b'"}}'

    declared = client.post(
        "/api/generate", content=too_big, headers={"Content-Type": "application/json"}
    )
    assert declared.status_code == 413
    assert declared.headers["x-content-type-options"] == "nosniff"

    def chunks():
        for start in range(0, len(too_big), 65536):
            yield too_big[start:start + 65536]

    streamed = client.post(
        "/api/generate", content=chunks(), headers={"Content-Type": "application/json"}
    )
    assert streamed.status_code == 413

    small = client.post("/api/generate", json={"domain": "missing", "findings": {}})
    assert small.status_code == 404
