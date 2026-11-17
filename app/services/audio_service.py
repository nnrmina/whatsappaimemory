"""Audio inspection, validation and FFmpeg preprocessing (16 kHz mono WAV)."""
import asyncio
import json
import math
import tempfile
import wave
from pathlib import Path

import numpy as np

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AudioCorruptedError,
    AudioTooLargeError,
    AudioTooLongError,
    AudioTooShortError,
    SilentAudioError,
    UnsupportedAudioFormatError,
)
from app.schemas.transcription import AudioInfo

TARGET_SAMPLE_RATE = 16_000
_FFMPEG_TIMEOUT = 600


async def _run(*args: str) -> tuple[int, bytes, bytes]:
    proc = await asyncio.create_subprocess_exec(
        *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=_FFMPEG_TIMEOUT)
    except TimeoutError:
        proc.kill()
        raise AudioCorruptedError("ffmpeg timed out") from None
    return proc.returncode or 0, out, err


class AudioService:
    """Validates untrusted audio and converts it for the ASR model."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._s = settings or get_settings()

    async def probe(self, path: Path) -> AudioInfo:
        """Inspect a file with ffprobe; raises on size/format/corruption problems."""
        if not path.is_file():
            raise AudioCorruptedError("file not found")
        size = path.stat().st_size
        if size == 0:
            raise AudioCorruptedError("empty file")
        if size > self._s.max_audio_bytes:
            raise AudioTooLargeError(f"file exceeds {self._s.max_audio_bytes} bytes")
        code, out, _ = await _run(
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_format", "-show_streams", str(path),
        )
        if code != 0:
            raise UnsupportedAudioFormatError("not a readable audio/media file")
        try:
            data = json.loads(out)
            stream = next(s for s in data["streams"] if s.get("codec_type") == "audio")
            fmt = data["format"]
            duration = float(stream.get("duration") or fmt.get("duration") or 0)
            return AudioInfo(
                format_name=fmt.get("format_name", "unknown"),
                codec=stream.get("codec_name", "unknown"),
                duration=duration,
                sample_rate=int(stream["sample_rate"]),
                channels=int(stream["channels"]),
                size_bytes=size,
            )
        except (StopIteration, KeyError, ValueError, TypeError):
            raise UnsupportedAudioFormatError("no valid audio stream") from None

    def validate(self, info: AudioInfo) -> None:
        """Enforce duration limits."""
        if info.duration < self._s.min_audio_seconds:
            raise AudioTooShortError("audio shorter than minimum duration")
        if info.duration > self._s.max_audio_seconds:
            raise AudioTooLongError(f"audio exceeds {self._s.max_audio_seconds}s")

    async def to_wav16k(self, src: Path, dst: Path | None = None) -> Path:
        """Convert to 16 kHz mono 16-bit PCM WAV. Output is a new file."""
        if dst is None:
            fd, name = tempfile.mkstemp(suffix=".wav", dir=self._temp_dir())
            Path(name).unlink(missing_ok=True)
            dst = Path(name)
            del fd
        code, _, _ = await _run(
            "ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src),
            "-vn", "-ac", "1", "-ar", str(TARGET_SAMPLE_RATE),
            "-c:a", "pcm_s16le", str(dst),
        )
        if code != 0 or not dst.is_file() or dst.stat().st_size < 100:
            dst.unlink(missing_ok=True)
            raise AudioCorruptedError("ffmpeg could not decode audio")
        return dst

    def measure_level(self, wav: Path) -> float:
        """Return RMS level in dBFS of a 16-bit mono WAV (-inf if digital silence)."""
        try:
            with wave.open(str(wav), "rb") as w:
                frames = w.readframes(w.getnframes())
        except (wave.Error, EOFError):
            raise AudioCorruptedError("decoded WAV unreadable") from None
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float64)
        if samples.size == 0:
            raise AudioCorruptedError("decoded audio is empty")
        rms = math.sqrt(float(np.mean(samples**2)))
        return 20 * math.log10(rms / 32768) if rms > 0 else float("-inf")

    def ensure_not_silent(self, wav: Path) -> float:
        level = self.measure_level(wav)
        if level < self._s.silence_rms_dbfs:
            raise SilentAudioError(f"audio level {level:.1f} dBFS below threshold")
        return level

    async def prepare(self, src: Path) -> tuple[Path, AudioInfo]:
        """Full pipeline: probe → validate → convert → silence check."""
        info = await self.probe(src)
        self.validate(info)
        wav = await self.to_wav16k(src)
        try:
            self.ensure_not_silent(wav)
        except Exception:
            wav.unlink(missing_ok=True)
            raise
        return wav, info

    def _temp_dir(self) -> str:
        d = Path(self._s.storage_temp_dir)
        d.mkdir(parents=True, exist_ok=True)
        return str(d)
