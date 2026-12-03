"""Configuration, selection and results for a bounded Evolution history batch."""
from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator

PhoneJID = Annotated[str, StringConstraints(pattern=r"^[0-9]+@s\.whatsapp\.net$", max_length=64)]
LID = Annotated[str, StringConstraints(pattern=r"^[0-9]+@lid$", max_length=64)]
ChatJID = Annotated[str, StringConstraints(pattern=r"^[0-9]+(-[0-9]+)?@(s\.whatsapp\.net|g\.us|lid)$", max_length=64)]
ProviderID = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+$", max_length=100)]


class HistoryAccount(BaseModel):
    """Operator-verified WhatsApp identity and exact conversation grants."""

    model_config = ConfigDict(extra="forbid")
    owner_jid: PhoneJID
    conversations: set[ChatJID] = Field(min_length=1)
    aliases: dict[LID, PhoneJID] = Field(default_factory=dict)


class HistorySelection(BaseModel):
    """Explicit IDs within reviewed conversations and a half-open time interval."""

    model_config = ConfigDict(extra="forbid")
    batch_id: UUID
    conversations: set[ChatJID] = Field(min_length=1)
    since: AwareDatetime
    until: AwareDatetime
    message_ids: list[ProviderID] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def validate_bounds(self):
        if self.since >= self.until:
            raise ValueError("invalid_date_range")
        if len(set(self.message_ids)) != len(self.message_ids):
            raise ValueError("duplicate_selection_ids")
        return self


class ProviderRows(BaseModel):
    """Evolution findMessages result envelope."""

    total: int = Field(strict=True, ge=0)
    pages: int = Field(strict=True, ge=0)
    currentPage: int = Field(strict=True)
    records: list[dict]


class ProviderResult(BaseModel):
    messages: ProviderRows


class ProviderKey(BaseModel):
    id: ProviderID
    remoteJid: str = Field(min_length=1, max_length=64)
    fromMe: bool = Field(strict=True)
    remoteJidAlt: str | None = None
    participant: str | None = None
    participantAlt: str | None = None


class ProviderRecord(BaseModel):
    key: ProviderKey
    messageTimestamp: int = Field(strict=True, gt=0)
    message: dict
    participant: str | None = None
    MessageUpdate: list[dict] = Field(default_factory=list)
    status: str | None = None


class HistoryItem(BaseModel):
    message_id: ProviderID
    status: Literal[
        "candidate", "imported", "duplicate", "quarantined", "failed",
        "media_unavailable", "no_speech", "vector_pending",
    ]
    reason: str
    source_id: UUID | None = None
    conversation_id: str | None = None
    message_timestamp: datetime | None = None
    direction: Literal["inbound", "outbound"] | None = None
    message_type: Literal["text", "audio", "voice"] | None = None
    sender_resolution: Literal["known", "unresolved"] | None = None
    media_status: Literal["missing", "available", "processed"] | None = None
    audio_metadata_present: bool | None = None


class HistoryReport(BaseModel):
    batch_id: UUID
    approval_digest: str
    counts: dict[str, int]
    items: list[HistoryItem]
