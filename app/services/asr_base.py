"""ASR adapter interface so alternative speech-to-text models can be swapped in."""
from pathlib import Path
from typing import Protocol

from app.schemas.transcription import RawAsrOutput


class ASRAdapter(Protocol):
    """Contract for speech-to-text backends (local inference only)."""

    model_name: str

    def transcribe(self, wav_path: Path) -> RawAsrOutput:
        """Transcribe a 16 kHz mono WAV, auto-detecting the language."""
        ...

    def unload(self) -> None:
        """Release model memory (GPU/CPU)."""
        ...
