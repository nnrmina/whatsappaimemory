import pytest
from pydantic import ValidationError

from app.core.config import Settings

BASE = dict(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None)


def test_database_url(monkeypatch):
    monkeypatch.delenv("POSTGRES_HOST", raising=False)
    monkeypatch.delenv("POSTGRES_PORT", raising=False)
    s = Settings(**BASE)
    assert s.database_url == "postgresql+asyncpg://u:p@localhost:5432/d"


def test_missing_required_fails(monkeypatch):
    monkeypatch.delenv("POSTGRES_DB", raising=False)
    with pytest.raises(ValidationError):
        Settings(postgres_user="u", postgres_password="p", _env_file=None)


def test_bad_log_level():
    with pytest.raises(ValidationError):
        Settings(**BASE, log_level="LOUD")


def test_bad_port():
    with pytest.raises(ValidationError):
        Settings(**BASE, postgres_port=70000)


def test_placeholder_password_rejected_in_prod():
    with pytest.raises(ValidationError):
        Settings(postgres_db="d", postgres_user="u", postgres_password="CHANGE_ME",
                 app_env="production", _env_file=None)
