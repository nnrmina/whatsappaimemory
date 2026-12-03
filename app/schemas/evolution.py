"""Pydantic schemas for Evolution API v2.3.7 normalized passive-memory events."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class NormalizedEvolutionMessage(BaseModel):
    """Normalized inbound or outbound WhatsApp message from Evolution API."""

    model_config = ConfigDict(extra="ignore")

    external_message_id: str
    instance: str
    chat_id: str
    from_me: bool
    direction: Literal["inbound", "outbound"]
    chat_id_alt: str | None = None
    participant: str | None = None
    participant_alt: str | None = None
    item_participant: str | None = None
    sender_name: str | None = None
    message_type: Literal["text", "audio", "voice"]
    text: str | None = None
    media_base64: str | None = None
    mime_type: str | None = None
    message_timestamp: datetime
    raw_message_key: dict
