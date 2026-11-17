"""Pydantic schemas for Phase 5 Query Understanding, Hybrid Retrieval, Evidence & Chat API."""
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

QueryActionKind = Literal["memory_query", "new_information", "correction", "deletion_request"]
TemporalFocus = Literal["current", "historical", "comparison", "any"]
RetrievalStrategy = Literal["hybrid", "dense_only", "structured_only"]


class ParsedQuery(BaseModel):
    """Structured interpretation of a natural-language user query."""

    raw_query: str
    action_kind: QueryActionKind = "memory_query"
    intent: str = "general_memory_lookup"
    language: Literal["az", "en", "ru", "mixed"] = "az"
    entities: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    requested_memory_types: list[str] = Field(default_factory=list)
    temporal_focus: TemporalFocus = "any"
    date_from: datetime | None = None
    date_to: datetime | None = None
    relative_time_expression: str | None = None
    multi_evidence_required: bool = False
    action_status_filter: Literal["pending", "completed"] | None = None


class RetrievalConfig(BaseModel):
    """Optional caller overrides for hybrid retrieval."""

    top_k: int | None = Field(default=None, ge=1, le=50)
    similarity_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    candidate_limit: int | None = Field(default=None, ge=1, le=100)
    strategy: RetrievalStrategy = "hybrid"
    conversation_id: str | None = None
    contact: str | None = None
    date_from: datetime | None = None
    date_to: datetime | None = None
    memory_types: list[str] | None = None
    language: str | None = None


class AssembledEvidence(BaseModel):
    """Single source-grounded evidence unit with full provenance and temporal state."""

    citation_id: str
    source_message_id: str
    external_message_id: str | None = None
    tenant_id: str
    user_id: str
    conversation_id: str
    sender: str
    message_timestamp: datetime
    message_type: str = "text"
    original_language: str | None = None
    memory_type: str
    evidence_text: str
    source_quote: str
    confirmation_status: str = "stated"
    temporal_status: Literal["current", "superseded", "historical", "observed"] = "observed"
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    fact_version: int | None = None
    retrieval_channels: list[str] = Field(default_factory=list)
    score: float = 0.0


class EvidenceBundle(BaseModel):
    """Deduplicated, conflict-checked evidence context passed to generation."""

    items: list[AssembledEvidence] = Field(default_factory=list)
    has_conflicts: bool = False
    conflict_notes: list[str] = Field(default_factory=list)
    stale_outbox_pending: bool = False
    warnings: list[str] = Field(default_factory=list)


class RAGLLMResponse(BaseModel):
    """Strict structured output from Qwen3 14B during answer generation (all required)."""

    answer: str = Field(min_length=1)
    answer_language: Literal["az", "en", "ru"]
    used_citation_ids: list[str]
    abstained: bool
    uncertainty_note: str | None


class CitationOut(BaseModel):
    """Machine-readable & WhatsApp-renderable source citation."""

    citation_id: str
    source_message_id: str
    external_message_id: str | None = None
    conversation_id: str
    sender: str
    message_timestamp: datetime
    memory_type: str
    evidence_text: str
    confirmation_status: str
    temporal_status: str
    whatsapp_label: str


class RetrievalMetadata(BaseModel):
    strategy: RetrievalStrategy
    total_candidates: int
    evidence_count: int
    qdrant_hits: int
    postgres_hits: int
    lexical_hits: int
    has_conflicts: bool
    stale_outbox_pending: bool = False


class RAGTimings(BaseModel):
    query_understanding_seconds: float
    embedding_seconds: float
    postgres_seconds: float
    qdrant_seconds: float
    assembly_seconds: float
    llm_seconds: float
    total_seconds: float
    eval_count: int = 0
    tokens_per_second: float | None = None


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None
    contact: str | None = None
    think: bool | None = None
    reference_date: date | None = None
    retrieval: RetrievalConfig | None = None

    @field_validator("question")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v


class ChatResponse(BaseModel):
    answer: str
    answer_language: str
    abstained: bool
    uncertainty_note: str | None = None
    citations: list[CitationOut] = Field(default_factory=list)
    query_analysis: ParsedQuery
    retrieval_metadata: RetrievalMetadata
    timings: RAGTimings
    model: str
    think: bool
    warnings: list[str] = Field(default_factory=list)
