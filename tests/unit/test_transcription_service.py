from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.exceptions import SilentAudioError
from app.schemas.transcription import (
    RawAsrOutput, TranscriptionSegment, TranscriptionStatus,
)
from app.services.transcription_service import TranscriptionService
from tests import audio_factory as af

S = dict(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None)


class FakeASR:
    """Adapter stub proving the interface is swappable."""
    model_name = "fake"

    def __init__(self, raw: RawAsrOutput):
        self.raw, self.called = raw, 0

    def transcribe(self, wav_path: Path) -> RawAsrOutput:
        self.called += 1
        return self.raw

    def unload(self) -> None: ...


def raw(text=" Salam, sabah görüşək?", code="az", prob=0.98, probs=None, lp=-0.2):
    segs = [TranscriptionSegment(start=0, end=2, text=text, avg_logprob=lp)] if text else []
    return RawAsrOutput(segments=segs, detected_code=code, detected_probability=prob,
                        all_language_probs=probs or {code: prob}, duration=2.0, model="fake")


def service(tmp_path, r):
    s = Settings(**S, storage_temp_dir=str(tmp_path / "t"))
    return TranscriptionService(FakeASR(r), settings=s), s


async def test_ok_az_preserves_text(tmp_path):
    svc, _ = service(tmp_path, raw())
    res = await svc.transcribe_file(af.make_noise(tmp_path / "a.wav"))
    assert res.status == TranscriptionStatus.OK and res.language == "az"
    assert res.transcript == "Salam, sabah görüşək?"
    assert res.segments[0].text == " Salam, sabah görüşək?"  # verbatim
    assert not res.low_confidence and res.timings.rtf is not None


@pytest.mark.parametrize("code", ["en", "ru"])
async def test_other_supported(tmp_path, code):
    svc, _ = service(tmp_path, raw(code=code))
    res = await svc.transcribe_file(af.make_noise(tmp_path / "a.wav"))
    assert res.language == code


async def test_unsupported_language_not_guessed(tmp_path):
    svc, _ = service(tmp_path, raw(code="fr", prob=0.9, probs={"fr": 0.9, "en": 0.05}))
    res = await svc.transcribe_file(af.make_noise(tmp_path / "a.wav"))
    assert res.language is None and res.status == TranscriptionStatus.LANGUAGE_UNDETERMINED
    assert res.language_detection.detected_code == "fr" and res.low_confidence
    assert "language_unsupported" in res.warnings


async def test_low_probability_undetermined(tmp_path):
    svc, _ = service(tmp_path, raw(code="az", prob=0.3))
    res = await svc.transcribe_file(af.make_noise(tmp_path / "a.wav"))
    assert res.language is None and "language_low_probability" in res.warnings


async def test_mixed_flagged(tmp_path):
    svc, _ = service(tmp_path, raw(code="az", prob=0.6, probs={"az": 0.6, "ru": 0.3, "en": 0.05}))
    res = await svc.transcribe_file(af.make_noise(tmp_path / "a.wav"))
    assert res.language == "az" and "mixed_language_suspected" in res.warnings


async def test_no_speech(tmp_path):
    svc, _ = service(tmp_path, raw(text=""))
    res = await svc.transcribe_file(af.make_noise(tmp_path / "a.wav"))
    assert res.status == TranscriptionStatus.NO_SPEECH and res.transcript == ""
    assert res.language is None


async def test_low_confidence(tmp_path):
    svc, _ = service(tmp_path, raw(lp=-1.8))
    res = await svc.transcribe_file(af.make_noise(tmp_path / "a.wav"))
    assert res.low_confidence


async def test_silent_skips_asr(tmp_path):
    svc, _ = service(tmp_path, raw())
    with pytest.raises(SilentAudioError):
        await svc.transcribe_file(af.make_silence(tmp_path / "s.wav"))
    assert svc._asr.called == 0


async def test_temp_wav_cleaned(tmp_path):
    svc, s = service(tmp_path, raw())
    await svc.transcribe_file(af.make_noise(tmp_path / "a.wav"))
    assert list((tmp_path / "t").glob("*.wav")) == []
