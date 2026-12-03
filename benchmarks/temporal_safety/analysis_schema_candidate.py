"""Pydantic schemas for multilingual message analysis and source-grounded extraction."""
import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

_ISO_DATE_PREFIX = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?$")


def normalize_iso_date(value: str | None) -> str | None:
    """Deterministically normalize YYYY-MM-DD (or ISO datetime prefix) to YYYY-MM-DD."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    match = _ISO_DATE_PREFIX.match(cleaned)
    if not match:
        raise ValueError("date must be YYYY-MM-DD or null")
    iso_part = match.group(1)
    date.fromisoformat(iso_part)  # validates calendar date (e.g. rejects 2026-02-30)
    return iso_part


class AnalysisInput(BaseModel):
    """Input payload for analyzing a single WhatsApp text or transcribed voice message."""

    message_id: str | None = Field(default=None, max_length=128)
    text: str = Field(min_length=1, max_length=16_000)
    sent_at: date = Field(default_factory=date.today)
    language: str | None = Field(default=None, max_length=16)
    think: bool | None = None

    @field_validator("text")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("message text must not be blank")
        return v


class LLMEvidenceItem(BaseModel):
    text: str = Field(min_length=1)
    evidence: str = Field(min_length=1)


class LLMDateRef(BaseModel):
    text: str = Field(min_length=1)
    iso: str | None = None
    evidence: str = Field(min_length=1)

    @field_validator("iso")
    @classmethod
    def _iso(cls, v: str | None) -> str | None:
        return normalize_iso_date(v)


class LLMActionItem(BaseModel):
    task: str = Field(min_length=1)
    assignee: str | None = None
    due_iso: str | None = None
    due_text: str | None = None
    evidence: str = Field(min_length=1)

    @field_validator("due_iso")
    @classmethod
    def _due(cls, v: str | None) -> str | None:
        return normalize_iso_date(v)


class LLMCommitmentItem(BaseModel):
    statement: str = Field(min_length=1)
    committer: str | None = None
    due_iso: str | None = None
    evidence: str = Field(min_length=1)

    @field_validator("due_iso")
    @classmethod
    def _due(cls, v: str | None) -> str | None:
        return normalize_iso_date(v)


class LLMFactItem(BaseModel):
    """Entity-aware fact returned by the local LLM."""

    text: str = Field(min_length=1)
    evidence: str = Field(min_length=1)
    entity_name: str | None
    entity_type: Literal[
        "person",
        "organization",
        "location",
        "project",
        "other",
    ] | None


class LLMExtractionPayload(BaseModel):
    """Strict schema passed to Ollama structured output (`format`).

    All fields are required (no defaults) so Ollama's grammar constraint forces the
    model to populate every category rather than skipping optional arrays.
    """

    summary: str = Field(min_length=1)
    language: Literal["az", "en", "ru", "mixed", "unknown"]
    intent: str | None
    topics: list[str]
    people: list[str]
    organizations: list[str]
    locations: list[str]
    projects: list[str]
    dates: list[LLMDateRef]
    action_items: list[LLMActionItem]
    decisions: list[LLMEvidenceItem]
    proposals: list[LLMEvidenceItem]
    commitments: list[LLMCommitmentItem]
    uncertain: list[LLMEvidenceItem]
    facts: list[LLMFactItem]


class EvidenceItem(BaseModel):
    text: str
    evidence: str
    grounded: bool = True
    source_message_id: str | None = None


class DateReference(BaseModel):
    text: str
    iso: str | None = None
    evidence: str
    grounded: bool = True
    source_message_id: str | None = None


class ActionItemExtraction(BaseModel):
    task: str
    assignee: str | None = None
    due_iso: str | None = None
    due_text: str | None = None
    status: Literal["pending", "in_progress", "completed"] = "pending"
    evidence: str
    grounded: bool = True
    source_message_id: str | None = None


class CommitmentExtraction(BaseModel):
    statement: str
    committer: str | None = None
    due_iso: str | None = None
    evidence: str
    grounded: bool = True
    source_message_id: str | None = None


class FactExtraction(BaseModel):
    text: str
    entity_name: str | None = None
    entity_type: Literal['person', 'organization', 'location', 'project', 'other'] | None = None
    confirmation_status: Literal["stated", "unconfirmed"] = "stated"
    evidence: str
    grounded: bool = True
    source_message_id: str | None = None


class AnalysisTimings(BaseModel):
    llm_seconds: float
    total_seconds: float
    attempts: int = Field(ge=1)
    eval_count: int = 0
    tokens_per_second: float | None = None


class RawLLMResponse(BaseModel):
    """Low-level response returned by an LLMAdapter."""

    content: str
    thinking: str = ""
    model: str
    eval_count: int = 0
    eval_seconds: float = 0.0
    done_reason: str | None = None


class AnalysisResult(BaseModel):
    """Validated, source-grounded analysis output for downstream memory storage."""

    source_message_id: str | None = None
    sent_at: date
    model: str
    think: bool
    summary: str
    language: str | None = None
    intent: str | None = None
    topics: list[str] = Field(default_factory=list)
    people: list[str] = Field(default_factory=list)
    organizations: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    dates: list[DateReference] = Field(default_factory=list)
    action_items: list[ActionItemExtraction] = Field(default_factory=list)
    decisions: list[EvidenceItem] = Field(default_factory=list)
    proposals: list[EvidenceItem] = Field(default_factory=list)
    commitments: list[CommitmentExtraction] = Field(default_factory=list)
    uncertain: list[EvidenceItem] = Field(default_factory=list)
    facts: list[FactExtraction] = Field(default_factory=list)
    ungrounded_items_dropped: int = 0
    warnings: list[str] = Field(default_factory=list)
    timings: AnalysisTimings
