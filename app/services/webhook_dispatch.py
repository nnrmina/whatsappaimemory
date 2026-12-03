"""Persist normalized inbound jobs before attempting broker publication."""
from uuid import UUID

from app.database.postgres import get_sessionmaker
from app.database.repositories.webhook_dispatch_repository import store_inbound
from app.schemas.evolution import NormalizedEvolutionMessage
from app.schemas.whatsapp import InboundWhatsAppEvent


async def persist_inbound(event: InboundWhatsAppEvent | NormalizedEvolutionMessage) -> UUID | None:
    """Save recoverable work and return the ID reserved for immediate publication."""
    if isinstance(event, InboundWhatsAppEvent):
        provider, external_id = "whatsapp", event.external_message_id
        phone, wa_id = event.phone_number_id, event.wa_id
    else:
        provider, external_id = "evolution", f"evo:{event.instance}:{event.external_message_id}"
        phone, wa_id = f"evo:{event.instance}", event.chat_id
    async with get_sessionmaker()() as session:
        event_id = await store_inbound(
            session, provider=provider, external_message_id=external_id, phone_number_id=phone,
            wa_id=wa_id, message_type=event.message_type, payload=event.model_dump(mode="json"),
        )
        await session.commit()
    return event_id
