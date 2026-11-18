"""Domain exceptions. Messages must never contain transcript text or PII."""


class AppError(Exception):
    """Base class; `code` is a stable machine-readable identifier."""

    code = "app_error"

    def __init__(self, message: str = "") -> None:
        super().__init__(message or self.code)
        self.message = message or self.code


class AudioError(AppError):
    code = "audio_error"


class AudioTooLargeError(AudioError):
    code = "audio_too_large"


class AudioTooLongError(AudioError):
    code = "audio_too_long"


class AudioTooShortError(AudioError):
    code = "audio_too_short"


class AudioCorruptedError(AudioError):
    code = "audio_corrupted"


class UnsupportedAudioFormatError(AudioError):
    code = "unsupported_audio_format"


class SilentAudioError(AudioError):
    code = "audio_silent"


class TranscriptionError(AppError):
    code = "transcription_error"


class ModelUnavailableError(TranscriptionError):
    code = "asr_model_unavailable"


class AnalysisError(AppError):
    code = "analysis_error"


class LLMUnavailableError(AnalysisError):
    code = "llm_unavailable"


class LLMTimeoutError(AnalysisError):
    code = "llm_timeout"


class LLMOutputValidationError(AnalysisError):
    code = "llm_output_invalid"


class EmbeddingError(AppError):
    code = "embedding_error"


class EmbeddingUnavailableError(EmbeddingError):
    code = "embedding_unavailable"


class VectorStoreError(AppError):
    code = "vector_store_error"


class MemoryNotFoundError(AppError):
    code = "memory_not_found"


class RAGError(AppError):
    code = "rag_error"


class WhatsAppError(AppError):
    code = "whatsapp_error"


class WhatsAppSignatureError(WhatsAppError):
    code = "whatsapp_invalid_signature"


class WhatsAppMediaError(WhatsAppError):
    code = "whatsapp_media_download_failed"


class WhatsAppSendError(WhatsAppError):
    code = "whatsapp_send_failed"


class EvolutionMediaError(WhatsAppError):
    code = "evolution_media_download_failed"
