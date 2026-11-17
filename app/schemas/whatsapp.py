"""Pydantic schemas for official Meta WhatsApp Cloud API webhooks & normalized events."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class InboundWhatsAppEvent(BaseModel):
    """Normalized incoming WhatsApp message extracted from Meta's webhook envelope."""

    model_config = ConfigDict(extra="ignore")

    external_message_id: str
    phone_number_id: str
    wa_id: str
    sender_name: str | None = None
    message_type: Literal["text", "audio", "voice"]
    text: str | None = None
    media_id: str | None = None
    mime_type: str | None = None
    message_timestamp: datetime
