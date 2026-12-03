"""Reprocessing reuses the original transcript and requires a live source."""
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.schemas.memory import MemoryIngestionRequest
from app.services.memory_ingestion_service import MemoryIngestionService


async def test_reprocess_requires_existing_source():
    service = object.__new__(MemoryIngestionService)
    service._repo = SimpleNamespace(get_source_by_external_id=AsyncMock(return_value=None))
    request = MemoryIngestionRequest(
        external_message_id="message", conversation_id="conversation", sender="sender",
        message_timestamp=datetime.now(timezone.utc), text="example", reprocess=True,
    )
    with pytest.raises(ValueError, match="source message is unavailable"):
        await service.ingest("tenant", "user", request)


async def test_voice_reprocess_analyzes_stored_transcript_with_original_date():
    timestamp = datetime(2026, 5, 4, tzinfo=timezone.utc)
    existing = SimpleNamespace(original_text=None, transcription_text="original voice transcript",
                               message_timestamp=timestamp, original_language="az")
    service = object.__new__(MemoryIngestionService)
    service._repo = SimpleNamespace(get_source_by_external_id=AsyncMock(return_value=existing))
    analyze = AsyncMock(side_effect=RuntimeError("stop after checking input"))
    service._analysis = SimpleNamespace(analyze=analyze)
    request = MemoryIngestionRequest(
        external_message_id="voice", conversation_id="conversation", sender="sender",
        message_timestamp=datetime.now(timezone.utc), text="different text", reprocess=True,
    )
    with pytest.raises(RuntimeError, match="stop after checking input"):
        await service.ingest("tenant", "user", request)
    analysis_input = analyze.await_args.args[0]
    assert analysis_input.text == existing.transcription_text
    assert analysis_input.sent_at == timestamp.date()
    assert analysis_input.language == "az"
