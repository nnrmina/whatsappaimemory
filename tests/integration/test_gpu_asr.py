"""Real-model integration tests (GPU). Skipped if the converted model is absent."""
import gc
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.exceptions import SilentAudioError
from app.schemas.transcription import TranscriptionStatus
from app.services.faster_whisper_adapter import FasterWhisperAdapter
from app.services.transcription_service import TranscriptionService
from tests import audio_factory as af

MODEL = Path("models/ct2/whisper-large-v3-turbo-fp16/model.bin")
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="converted Whisper model not present")
S = dict(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None)


@pytest.fixture(scope="module")
def svc(tmp_path_factory):
    s = Settings(**S, storage_temp_dir=str(tmp_path_factory.mktemp("t")))
    asr = FasterWhisperAdapter(s)
    yield TranscriptionService(asr, settings=s)
    asr.unload()
    gc.collect()


async def test_gpu_tone_is_no_speech(svc, tmp_path):
    res = await svc.transcribe_file(af.make_tone(tmp_path / "t.ogg", 3.0, codec="libopus"))
    assert res.status == TranscriptionStatus.NO_SPEECH  # VAD drops a pure tone
    assert res.model == "whisper-large-v3-turbo"


async def test_gpu_noise_no_crash(svc, tmp_path):
    res = await svc.transcribe_file(af.make_noise(tmp_path / "n.wav", 3.0))
    assert res.timings.rtf is not None


async def test_gpu_silence_rejected(svc, tmp_path):
    with pytest.raises(SilentAudioError):
        await svc.transcribe_file(af.make_silence(tmp_path / "s.wav"))
