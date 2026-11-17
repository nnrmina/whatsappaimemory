from fastapi.testclient import TestClient

from app.api.v1 import transcriptions as t
from app.main import app
from app.services.transcription_service import TranscriptionService
from tests import audio_factory as af
from tests.unit.test_transcription_service import FakeASR, raw


def client(tmp_path, monkeypatch, r=None):
    from app.core.config import Settings, get_settings
    s = Settings(postgres_db="d", postgres_user="u", postgres_password="p",
                 storage_temp_dir=str(tmp_path / "t"), max_audio_bytes=200_000, _env_file=None)
    app.dependency_overrides[get_settings] = lambda: s
    app.dependency_overrides[t.get_service] = lambda: TranscriptionService(FakeASR(r or raw()), settings=s)
    return TestClient(app)


def teardown_function():
    app.dependency_overrides.clear()


def test_success(tmp_path, monkeypatch):
    f = af.make_noise(tmp_path / "a.wav", 1.0)
    r = client(tmp_path, monkeypatch).post("/api/v1/transcriptions", files={"file": ("a.wav", f.read_bytes())})
    assert r.status_code == 200 and r.json()["language"] == "az"


def test_corrupted_415(tmp_path, monkeypatch):
    f = af.make_corrupted(tmp_path / "c.ogg")
    r = client(tmp_path, monkeypatch).post("/api/v1/transcriptions", files={"file": ("c.ogg", f.read_bytes())})
    assert r.status_code == 415 and r.json()["detail"] == "unsupported_audio_format"


def test_silent_422(tmp_path, monkeypatch):
    f = af.make_silence(tmp_path / "s.wav", 1.0)
    r = client(tmp_path, monkeypatch).post("/api/v1/transcriptions", files={"file": ("s.wav", f.read_bytes())})
    assert r.status_code == 422 and r.json()["detail"] == "audio_silent"


def test_too_large_413(tmp_path, monkeypatch):
    r = client(tmp_path, monkeypatch).post("/api/v1/transcriptions", files={"file": ("a.wav", b"0" * 300_000)})
    assert r.status_code == 413
    assert list((tmp_path / "t").glob("*.upload")) == []
