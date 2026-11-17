"""faster-whisper (CTranslate2) adapter. Model is loaded lazily and can be unloaded."""
import gc
import logging
import threading
import time
import wave
from pathlib import Path

import numpy as np

from app.core.cuda import preload_cuda_libs
from app.core.config import Settings, get_settings
from app.core.exceptions import ModelUnavailableError, TranscriptionError
from app.schemas.transcription import RawAsrOutput, TranscriptionSegment

logger = logging.getLogger(__name__)


class FasterWhisperAdapter:
    """Whisper large-v3-turbo via faster-whisper. Thread-safe, lazy, unloadable."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._s = settings or get_settings()
        self.model_name = self._s.whisper_model_name
        self._model = None
        self._lock = threading.Lock()
        self._last_used = 0.0

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load(self):
        if self._model is not None:
            return self._model
        path = Path(self._s.whisper_model_path)
        if not (path / "model.bin").is_file():
            raise ModelUnavailableError("converted Whisper model not found")
        try:
            preload_cuda_libs()
            from faster_whisper import WhisperModel

            logger.info("Loading ASR model on %s (%s)", self._s.whisper_device,
                        self._s.whisper_compute_type)
            self._model = WhisperModel(
                str(path), device=self._s.whisper_device,
                compute_type=self._s.whisper_compute_type,
            )
        except Exception as exc:  # CUDA/driver/model errors
            raise ModelUnavailableError(f"cannot load ASR model: {type(exc).__name__}") from exc
        return self._model

    @staticmethod
    def _read_wav(path: Path) -> np.ndarray:
        """Load a 16 kHz mono 16-bit WAV as float32 (avoids extra decoder deps)."""
        with wave.open(str(path), "rb") as w:
            if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
                raise TranscriptionError("input must be 16 kHz mono 16-bit WAV")
            data = w.readframes(w.getnframes())
        return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0

    def transcribe(self, wav_path: Path) -> RawAsrOutput:
        audio = self._read_wav(wav_path)
        with self._lock:
            model = self._load()
            try:
                seg_iter, info = model.transcribe(
                    audio,
                    language=None,                      # auto-detect
                    task="transcribe",                  # never translate
                    beam_size=self._s.whisper_beam_size,
                    vad_filter=self._s.whisper_vad_filter,
                    condition_on_previous_text=False,   # reduces hallucination loops
                )
                segments = [
                    TranscriptionSegment(
                        start=s.start, end=s.end, text=s.text,
                        avg_logprob=s.avg_logprob, no_speech_prob=s.no_speech_prob,
                    )
                    for s in seg_iter
                ]
            except Exception as exc:
                raise TranscriptionError(f"inference failed: {type(exc).__name__}") from exc
            self._last_used = time.monotonic()
        probs = dict(info.all_language_probs or [])
        return RawAsrOutput(
            segments=segments,
            detected_code=info.language,
            detected_probability=float(info.language_probability),
            all_language_probs={k: float(v) for k, v in probs.items()},
            duration=float(info.duration),
            model=self.model_name,
        )

    def unload_if_idle(self) -> bool:
        """Free GPU memory if unused for `whisper_idle_unload_seconds`."""
        ttl = self._s.whisper_idle_unload_seconds
        if ttl and self.loaded and time.monotonic() - self._last_used > ttl:
            self.unload()
            return True
        return False

    def unload(self) -> None:
        with self._lock:
            self._model = None
            gc.collect()
