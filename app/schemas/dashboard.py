"""Dashboard request and response contracts."""
from datetime import date, datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator


class DashboardMessage(BaseModel):
    id: UUID
    conversation_id: str
    sender: str
    message_type: str
    original_text: str | None
    transcription_text: str | None
    original_language: str | None
    message_timestamp: datetime
    processing_status: str
    outgoing: bool
    direction: Literal["inbound", "outbound", "unknown"] = "unknown"


class DashboardConversation(BaseModel):
    id: str
    sender: str
    preview: str | None
    timestamp: datetime
    status: str


class SummaryRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=128)
    mode: Literal["quick", "detailed"] = "quick"
    date_from: date | None = None
    date_to: date | None = None

    @model_validator(mode="after")
    def validate_dates(self):
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must precede date_to")
        return self


class SummaryCitation(BaseModel):
    citation_id: str
    source_message_id: str
    conversation_id: str
    whatsapp_label: str
    evidence_text: str


class SummaryPoint(BaseModel):
    text: str = Field(min_length=1)
    citation_ids: list[str] = Field(default_factory=list)


class SummarySection(BaseModel):
    kind: Literal["topics", "facts", "decisions", "tasks", "dates", "open_questions"]
    title: str = Field(min_length=1)
    points: list[SummaryPoint] = Field(default_factory=list)


class SummaryCoverage(BaseModel):
    message_count: int = 0
    first_message_at: datetime | None = None
    last_message_at: datetime | None = None
    chunk_count: int = 0
    truncated: bool = False


class SummaryResult(BaseModel):
    answer: str
    overview: str
    overview_citation_ids: list[str] = Field(default_factory=list)
    sections: list[SummarySection] = Field(default_factory=list)
    citations: list[SummaryCitation] = Field(default_factory=list)
    abstained: bool = False
    warnings: list[str] = Field(default_factory=list)
    coverage: SummaryCoverage = Field(default_factory=SummaryCoverage)
    duration_seconds: float = 0.0
    model: str | None = None


class SummaryJob(BaseModel):
    id: str
    status: Literal["queued", "processing", "completed", "failed"]
    stage: str = "queued"
    progress_done: int = 0
    progress_total: int = 0
    error_code: str | None = None
    error_message: str | None = None
    result: dict | None = None


class Insights(BaseModel):
    facts: list[dict]
    entities: list[dict]
