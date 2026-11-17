from fastapi.testclient import TestClient

from app.api.v1 import health
from app.main import app


def _patch(monkeypatch, **states):
    for name, ok in states.items():
        async def f(ok=ok):
            return ok
        monkeypatch.setattr(health, f"check_{name}", f)


def test_health_ok(monkeypatch):
    _patch(monkeypatch, postgres=True, qdrant=True, redis=True, ollama=True)
    r = TestClient(app).get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_health_degraded(monkeypatch):
    _patch(monkeypatch, postgres=False, qdrant=True, redis=True, ollama=True)
    body = TestClient(app).get("/health").json()
    assert body["status"] == "degraded"
    assert body["dependencies"]["postgres"] == "down"
