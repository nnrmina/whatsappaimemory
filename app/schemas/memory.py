"""Pydantic schemas for memory ingestion, persistence, and retrieval primitives (Phase 4)."""
import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.analysis import AnalysisResult
from app.schemas.transcription import TranscriptionResult


class MemoryIngestionRequest(BaseModel):
    """Ingest a text message, transcribed voice message, or precomputed AnalysisResult."""

    external_message_id: str = Field(min_length=1, max_length=128)
    conversation_id: str = Field(min_length=1, max_length=128)
    sender: str = Field(min_length=1, max_length=128)
    message_type: Literal["text", "audio", "voice"] = "text"
    text: str | None = Field(default=None, max_length=16_000)
    message_timestamp: datetime
    language: str | None = Field(default=None, max_length=16)
    transcription: TranscriptionResult | None = None
    analysis: AnalysisResult | None = None
    source_metadata: dict = Field(default_factory=dict)
    reprocess: bool = False
    think: bool | None = None


class MemoryIngestionResult(BaseModel):
    source_message_id: uuid.UUID
    external_message_id: str
    status: str
    deduplicated: bool = False
    entities_stored: int = 0
    action_items_stored: int = 0
    decisions_stored: int = 0
    facts_stored: int = 0
    facts_superseded: int = 0
    proposals_commitments_stored: int = 0
    relationships_stored: int = 0
    outbox_total: int = 0
    outbox_synced: int = 0
    outbox_pending: int = 0
    warnings: list[str] = Field(default_factory=list)


class SemanticSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None
    contact: str | None = None
    date_from: datetime | None = None
    date_to: datetime | None = None
    memory_types: list[str] | None = None
    language: str | None = None
    limit: int = Field(10, ge=1, le=50)


class SemanticSearchHit(BaseModel):
    point_id: str
    score: float
    memory_type: str
    source_message_id: str
    conversation_id: str
    sender: str
    language: str | None = None
    message_timestamp: int
    text: str
    evidence: str | None = None


class SemanticSearchResponse(BaseModel):
    query: str
    embedding_model: str
    hits: list[SemanticSearchHit]


class OutboxRetryResponse(BaseModel):
    processed: int
    synced: int
    failed: int


class FactHistoryOut(BaseModel):
    id: uuid.UUID
    source_message_id: uuid.UUID
    subject: str
    predicate: str
    value: str
    unit_or_currency: str | None
    confirmation_status: str
    evidence: str
    observation_timestamp: datetime
    valid_from: datetime | None
    valid_to: datetime | None
    is_current: bool
    superseded_by_id: uuid.UUID | None
    version: int


class MessageMemoryOut(BaseModel):
    source_message_id: uuid.UUID
    external_message_id: str
    conversation_id: str
    sender: str
    message_type: str
    original_text: str | None
    transcription_text: str | None
    original_language: str | None
    message_timestamp: datetime
    processing_status: str
    entities: list[dict]
    action_items: list[dict]
    decisions: list[dict]
    facts: list[FactHistoryOut]
    proposals_commitments: list[dict]
    relationships: list[dict]


class MemoryDeleteResult(BaseModel):
    source_message_id: uuid.UUID
    deleted_postgres: bool
    deleted_qdrant_points: int
    qdrant_delete_pending: bool = False
