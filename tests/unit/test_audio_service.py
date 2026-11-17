import pytest

from app.core.config import Settings
from app.core.exceptions import (
    AudioCorruptedError, AudioTooLargeError, AudioTooLongError, AudioTooShortError,
    SilentAudioError, UnsupportedAudioFormatError,
)
from app.services.audio_service import AudioService
from tests import audio_factory as af

S = dict(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None)


def svc(tmp_path, **kw):
    return AudioService(Settings(**S, storage_temp_dir=str(tmp_path / "tmp"), **kw))


async def test_probe_and_convert_opus(tmp_path):
    src = af.make_tone(tmp_path / "a.ogg", 2.0, codec="libopus")
    s = svc(tmp_path)
    info = await s.probe(src)
    assert info.codec == "opus" and info.duration == pytest.approx(2.0, abs=0.2)
    wav, _ = await s.prepare(src)
    assert wav.suffix == ".wav" and wav.exists()
    probed = await s.probe(wav)
    assert (probed.sample_rate, probed.channels) == (16000, 1)


async def test_silent_rejected(tmp_path):
    with pytest.raises(SilentAudioError):
        await svc(tmp_path).prepare(af.make_silence(tmp_path / "s.wav"))


async def test_corrupted_rejected(tmp_path):
    with pytest.raises(UnsupportedAudioFormatError):
        await svc(tmp_path).prepare(af.make_corrupted(tmp_path / "c.ogg"))


async def test_empty_file(tmp_path):
    p = tmp_path / "e.ogg"; p.write_bytes(b"")
    with pytest.raises(AudioCorruptedError):
        await svc(tmp_path).probe(p)


async def test_missing_file(tmp_path):
    with pytest.raises(AudioCorruptedError):
        await svc(tmp_path).probe(tmp_path / "nope.ogg")


async def test_truncated_does_not_crash(tmp_path):
    src = af.make_tone(tmp_path / "a.ogg", 3.0, codec="libopus")
    bad = af.make_truncated(tmp_path / "t.ogg", src)
    try:
        await svc(tmp_path).prepare(bad)  # may legitimately decode a partial file
    except (AudioCorruptedError, UnsupportedAudioFormatError, SilentAudioError):
        pass


async def test_too_long(tmp_path):
    src = af.make_tone(tmp_path / "l.wav", 3.0)
    with pytest.raises(AudioTooLongError):
        await svc(tmp_path, max_audio_seconds=1.0).prepare(src)


async def test_too_short(tmp_path):
    src = af.make_tone(tmp_path / "x.wav", 0.1)
    with pytest.raises(AudioTooShortError):
        await svc(tmp_path).prepare(src)


async def test_too_large(tmp_path):
    src = af.make_tone(tmp_path / "b.wav", 2.0)
    with pytest.raises(AudioTooLargeError):
        await svc(tmp_path, max_audio_bytes=1000).probe(src)


def test_level_noise_is_not_silent(tmp_path):
    import asyncio
    src = af.make_noise(tmp_path / "n.wav")
    wav = asyncio.run(svc(tmp_path).to_wav16k(src))
    assert svc(tmp_path).measure_level(wav) > -40
