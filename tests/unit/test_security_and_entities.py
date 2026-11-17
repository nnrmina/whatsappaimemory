from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.database.repositories.memory_repository import (
    looks_like_organization,
    parse_fact_structure,
)
from app.main import app


def test_organization_type_guard():
    assert looks_like_organization("Delta Group") is True
    assert looks_like_organization("Orion Ltd") is True
    assert looks_like_organization("Kapital Bank") is True
    assert looks_like_organization("Каспий Банк") is True
    assert looks_like_organization("Nərgiz") is False
    assert looks_like_organization("Rəşad") is False


def test_fact_structure_and_uncertainty():
    subj, pred, _, unit, conf = parse_fact_structure(
        "Project budget is 15,000 AZN, pending approval.", []
    )
    assert subj == "project"
    assert pred == "budget"
    assert unit == "AZN"
    assert conf == "unconfirmed"

    subj2, pred2, _, unit2, conf2 = parse_fact_structure(
        "Project budget is now 18,000 AZN and approved.", []
    )
    assert subj2 == "project"
    assert pred2 == "budget"
    assert unit2 == "AZN"
    assert conf2 == "stated"


def test_api_key_auth_enforced_when_configured():
    s = Settings(
        postgres_db="d",
        postgres_user="u",
        postgres_password="p",
        api_key="secret-test-key",
        _env_file=None,
    )
    app.dependency_overrides[get_settings] = lambda: s
    try:
        c = TestClient(app)
        assert c.post("/api/v1/analysis", json={"text": "hi"}).status_code == 401
        assert (
            c.post(
                "/api/v1/analysis",
                json={"text": "hi"},
                headers={"X-API-Key": "wrong"},
            ).status_code
            == 401
        )
        assert (
            c.post(
                "/api/v1/analysis",
                json={"text": "hi"},
                headers={"X-API-Key": "secret-test-key"},
            ).status_code
            == 400
        )  # missing X-Tenant-ID / X-User-ID
    finally:
        app.dependency_overrides.clear()
