"""Transcription endpoint (development/testing entry point for Phase 2)."""
import tempfile
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile

from app.core.config import Settings, get_settings
from app.core.security import AuthContext, get_auth_context
from app.core.exceptions import (
    AudioCorruptedError,
    AudioError,
    AudioTooLargeError,
    AudioTooLongError,
    AudioTooShortError,
    ModelUnavailableError,
    SilentAudioError,
    TranscriptionError,
    UnsupportedAudioFormatError,
)
from app.schemas.transcription import TranscriptionResult
from app.services.faster_whisper_adapter import FasterWhisperAdapter
from app.services.transcription_service import TranscriptionService

router = APIRouter(prefix="/api/v1/transcriptions", tags=["transcriptions"])

_STATUS = {
    AudioTooLargeError: 413,
    AudioTooLongError: 413,
    AudioTooShortError: 422,
    SilentAudioError: 422,
    AudioCorruptedError: 422,
    UnsupportedAudioFormatError: 415,
    ModelUnavailableError: 503,
    TranscriptionError: 500,
    AudioError: 422,
}


@lru_cache
def get_service() -> TranscriptionService:
    return TranscriptionService(FasterWhisperAdapter())


def _http_status(exc: Exception) -> int:
    for cls, status in _STATUS.items():
        if isinstance(exc, cls):
            return status
    return 500


@router.post("", response_model=TranscriptionResult)
async def transcribe(
    file: UploadFile,
    _auth: AuthContext = Depends(get_auth_context),
    service: TranscriptionService = Depends(get_service),
    settings: Settings = Depends(get_settings),
) -> TranscriptionResult:
    """Upload audio, receive a structured transcription. Size is enforced while streaming."""
    tmp_dir = Path(settings.storage_temp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=tmp_dir, suffix=".upload", delete=False) as tmp:
        path = Path(tmp.name)
        size = 0
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > settings.max_audio_bytes:
                path.unlink(missing_ok=True)
                raise HTTPException(413, "audio_too_large")
            tmp.write(chunk)
    try:
        return await service.transcribe_file(path)
    except (AudioError, TranscriptionError) as exc:
        raise HTTPException(_http_status(exc), exc.code) from exc
    finally:
        path.unlink(missing_ok=True)
