"""Pydantic schemas for audio inspection and transcription results."""
from enum import StrEnum

from pydantic import BaseModel, Field


class TranscriptionStatus(StrEnum):
    OK = "ok"
    NO_SPEECH = "no_speech"
    LANGUAGE_UNDETERMINED = "language_undetermined"


class AudioInfo(BaseModel):
    """Technical facts about an input audio file (from ffprobe)."""

    format_name: str
    codec: str
    duration: float = Field(ge=0)
    sample_rate: int = Field(gt=0)
    channels: int = Field(gt=0)
    size_bytes: int = Field(ge=0)


class TranscriptionSegment(BaseModel):
    """One ASR segment; `text` is stored exactly as produced by the model."""

    start: float
    end: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


class LanguageDetection(BaseModel):
    """Language detection outcome. Never guessed: `language` is None when unsure."""

    language: str | None = None
    detected_code: str | None = None  # raw top model prediction (any Whisper language)
    probability: float = Field(0.0, ge=0, le=1)
    supported: bool = False
    candidates: dict[str, float] = Field(default_factory=dict)  # az/en/ru probabilities
    mixed_suspected: bool = False


class TranscriptionTimings(BaseModel):
    preprocess_seconds: float
    asr_seconds: float
    total_seconds: float
    rtf: float | None = None  # real-time factor = asr_seconds / audio duration


class TranscriptionResult(BaseModel):
    status: TranscriptionStatus
    language: str | None
    language_probability: float
    language_detection: LanguageDetection
    transcript: str
    segments: list[TranscriptionSegment]
    model: str
    duration: float
    low_confidence: bool
    warnings: list[str] = Field(default_factory=list)
    audio: AudioInfo
    timings: TranscriptionTimings


class RawAsrOutput(BaseModel):
    """What an ASR adapter returns (before service-level interpretation)."""

    segments: list[TranscriptionSegment]
    detected_code: str | None
    detected_probability: float
    all_language_probs: dict[str, float] = Field(default_factory=dict)
    duration: float
    model: str
