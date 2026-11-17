"""Quality tests over a REAL dataset (tests/data/audio). Skipped when none provided."""
import pytest

from scripts.benchmark_asr import collect, wer
from pathlib import Path

ROOT = Path("tests/data/audio")
ITEMS = [i for i in collect(ROOT) if i[0] != "mixed"] if ROOT.exists() else []
MODEL = Path("models/ct2/whisper-large-v3-turbo-fp16/model.bin")
pytestmark = pytest.mark.skipif(
    not ITEMS or not MODEL.exists(), reason="Not Evaluated: no real audio dataset provided"
)


@pytest.mark.parametrize("lang,path,ref", ITEMS, ids=[i[1].name for i in ITEMS])
async def test_language_and_wer(lang, path, ref):
    from app.services.faster_whisper_adapter import FasterWhisperAdapter
    from app.services.transcription_service import TranscriptionService
    res = await TranscriptionService(FasterWhisperAdapter()).transcribe_file(path)
    assert res.language == lang
    assert wer(ref, res.transcript) < 0.6  # loose sanity bound; real thresholds set per dataset
