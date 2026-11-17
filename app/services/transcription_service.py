"""Transcription orchestration: preprocess → ASR → language analysis → result.

Original model text is preserved: segments are stored verbatim; the transcript is the
verbatim concatenation of segment texts with only outer whitespace trimmed. No
translation, normalization or correction is applied.
"""
import asyncio
import time
from pathlib import Path

from app.core.config import Settings, get_settings
from app.schemas.transcription import (
    AudioInfo,
    LanguageDetection,
    RawAsrOutput,
    TranscriptionResult,
    TranscriptionStatus,
    TranscriptionTimings,
)
from app.services.asr_base import ASRAdapter
from app.services.audio_service import AudioService

_MIXED_SECOND_PROB = 0.2  # runner-up supported language this likely ⇒ possible mixing


class TranscriptionService:
    def __init__(
        self,
        asr: ASRAdapter,
        audio: AudioService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._s = settings or get_settings()
        self._asr = asr
        self._audio = audio or AudioService(self._s)

    def analyze_language(self, raw: RawAsrOutput) -> LanguageDetection:
        """Interpret Whisper's language probabilities without guessing."""
        supported = self._s.supported_language_list
        cands = {c: raw.all_language_probs.get(c, 0.0) for c in supported}
        code, prob = raw.detected_code, raw.detected_probability
        if not code or prob < self._s.language_min_probability:
            return LanguageDetection(
                language=None, detected_code=code, probability=prob,
                supported=False, candidates=cands,
            )
        ranked = sorted(cands.values(), reverse=True)
        mixed = len(ranked) > 1 and ranked[0] > 0 and ranked[1] >= _MIXED_SECOND_PROB
        return LanguageDetection(
            language=code if code in supported else None,
            detected_code=code, probability=prob,
            supported=code in supported, candidates=cands, mixed_suspected=mixed,
        )

    def _build(self, raw: RawAsrOutput, info: AudioInfo, t_pre: float, t_asr: float,
               t_total: float) -> TranscriptionResult:
        lang = self.analyze_language(raw)
        transcript = "".join(s.text for s in raw.segments).strip()
        warnings: list[str] = []
        if not transcript:
            # A language "detected" on non-speech is meaningless; do not report one.
            status = TranscriptionStatus.NO_SPEECH
            lang = lang.model_copy(update={"language": None, "supported": False,
                                           "mixed_suspected": False})
            warnings.append("no_speech_detected")
        elif lang.language is None:
            status = TranscriptionStatus.LANGUAGE_UNDETERMINED
            warnings.append(
                "language_unsupported" if lang.detected_code and lang.probability
                >= self._s.language_min_probability else "language_low_probability"
            )
        else:
            status = TranscriptionStatus.OK
        if lang.mixed_suspected:
            warnings.append("mixed_language_suspected")
        logprobs = [s.avg_logprob for s in raw.segments if s.avg_logprob is not None]
        low_conf = bool(logprobs) and (
            sum(logprobs) / len(logprobs) < self._s.low_confidence_avg_logprob
        )
        if lang.language is None and transcript:
            low_conf = True
        dur = raw.duration or info.duration
        return TranscriptionResult(
            status=status, language=lang.language,
            language_probability=lang.probability, language_detection=lang,
            transcript=transcript, segments=raw.segments, model=raw.model,
            duration=dur, low_confidence=low_conf, warnings=warnings, audio=info,
            timings=TranscriptionTimings(
                preprocess_seconds=t_pre, asr_seconds=t_asr, total_seconds=t_total,
                rtf=(t_asr / dur) if dur else None,
            ),
        )

    async def transcribe_file(self, path: Path) -> TranscriptionResult:
        """Transcribe an untrusted audio file. Raises AudioError subclasses on bad input."""
        t0 = time.perf_counter()
        wav, info = await self._audio.prepare(path)
        t1 = time.perf_counter()
        try:
            # Blocking GPU inference runs off the event loop.
            raw = await asyncio.to_thread(self._asr.transcribe, wav)
        finally:
            wav.unlink(missing_ok=True)
        t2 = time.perf_counter()
        return self._build(raw, info, t1 - t0, t2 - t1, t2 - t0)
