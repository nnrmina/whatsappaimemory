"""Tenant-scoped dashboard reads."""
from datetime import datetime
from uuid import UUID

from sqlalchemy import and_, func, literal, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models.memory import Entity, FactRecord, MemoryRelationship, SourceMessage
from app.database.models.whatsapp import WhatsAppContact
from app.core.message_identity import message_direction
from app.schemas.dashboard import DashboardConversation, DashboardMessage, Insights


class DashboardRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    @staticmethod
    def message(row: SourceMessage) -> DashboardMessage:
        direction = message_direction(row.conversation_id, row.source_metadata or {})
        return DashboardMessage(
            id=row.id, conversation_id=row.conversation_id, sender=row.sender,
            message_type=row.message_type, original_text=row.original_text,
            transcription_text=row.transcription_text, original_language=row.original_language,
            message_timestamp=row.message_timestamp, processing_status=row.processing_status,
            outgoing=direction == "outbound", direction=direction,
        )

    async def conversations(self, tenant: str, user: str, search: str, limit: int, offset: int):
        ranked = select(
            SourceMessage,
            func.row_number().over(partition_by=SourceMessage.conversation_id,
                                   order_by=(SourceMessage.message_timestamp.desc(), SourceMessage.id.desc())).label("rank"),
        ).where(SourceMessage.tenant_id == tenant, SourceMessage.user_id == user).subquery()
        contact_name = (select(WhatsAppContact.display_name).where(
            WhatsAppContact.tenant_id == tenant, WhatsAppContact.user_id == user,
            WhatsAppContact.display_name.is_not(None), ~WhatsAppContact.wa_id.like("%@g.us"),
            or_(ranked.c.conversation_id == WhatsAppContact.wa_id,
                ranked.c.conversation_id == literal("wa:") + WhatsAppContact.wa_id),
        ).order_by(WhatsAppContact.id).limit(1).scalar_subquery())
        query = select(ranked, contact_name.label("contact_name")).where(ranked.c.rank == 1)
        if search:
            pattern = f"%{search}%"
            query = query.where(or_(ranked.c.conversation_id.ilike(pattern),
                                    ranked.c.sender.ilike(pattern), contact_name.ilike(pattern)))
        rows = (await self.session.execute(query.order_by(ranked.c.message_timestamp.desc(), ranked.c.id.desc())
                                           .limit(limit).offset(offset))).mappings().all()
        return [DashboardConversation(id=r["conversation_id"], sender=r["contact_name"] or r["sender"],
                                     preview=r["transcription_text"] or r["original_text"],
                                     timestamp=r["message_timestamp"], status=r["processing_status"]) for r in rows]

    async def contact_conversations(self, tenant: str, user: str) -> list[tuple[str, str]]:
        """Return named direct conversations belonging to the authenticated scope."""
        rows = (await self.session.execute(select(
            WhatsAppContact.display_name, SourceMessage.conversation_id,
        ).join(SourceMessage, and_(
            SourceMessage.tenant_id == WhatsAppContact.tenant_id,
            SourceMessage.user_id == WhatsAppContact.user_id,
            or_(SourceMessage.conversation_id == WhatsAppContact.wa_id,
                SourceMessage.conversation_id == literal("wa:") + WhatsAppContact.wa_id),
        )).where(
            WhatsAppContact.tenant_id == tenant, WhatsAppContact.user_id == user,
            WhatsAppContact.display_name.is_not(None),
            ~WhatsAppContact.wa_id.like("%@g.us"),
        ).distinct().order_by(WhatsAppContact.display_name, SourceMessage.conversation_id))).all()
        return [(name, conversation) for name, conversation in rows]

    async def messages(self, tenant: str, user: str, conversation: str, limit: int, offset: int):
        rows = (await self.session.scalars(select(SourceMessage).where(
            SourceMessage.tenant_id == tenant, SourceMessage.user_id == user,
            SourceMessage.conversation_id == conversation,
        ).order_by(SourceMessage.message_timestamp.desc(), SourceMessage.id.desc()).limit(limit).offset(offset))).all()
        return [self.message(row) for row in rows]

    async def conversation_messages(
        self,
        tenant: str,
        user: str,
        conversation: str,
        start: datetime | None,
        end: datetime | None,
        limit: int,
    ) -> tuple[list[SourceMessage], bool]:
        """Return chronological messages for summarization within optional date bounds."""
        filters = [
            SourceMessage.tenant_id == tenant,
            SourceMessage.user_id == user,
            SourceMessage.conversation_id == conversation,
        ]
        if start is not None:
            filters.append(SourceMessage.message_timestamp >= start)
        if end is not None:
            filters.append(SourceMessage.message_timestamp < end)
        query = select(SourceMessage).where(*filters)
        if not limit:
            rows = (await self.session.scalars(
                query.order_by(SourceMessage.message_timestamp, SourceMessage.id)
            )).all()
            return list(rows), False
        rows = (await self.session.scalars(
            query.order_by(SourceMessage.message_timestamp.desc(), SourceMessage.id.desc()).limit(limit + 1)
        )).all()
        return list(reversed(rows[:limit])), len(rows) > limit

    async def contact_name(self, tenant: str, user: str, conversation: str) -> str | None:
        """Return saved display name for a conversation if available."""
        return await self.session.scalar(
            select(WhatsAppContact.display_name).where(
                WhatsAppContact.tenant_id == tenant,
                WhatsAppContact.user_id == user,
                WhatsAppContact.display_name.is_not(None),
                or_(
                    WhatsAppContact.wa_id == conversation,
                    literal("wa:") + WhatsAppContact.wa_id == conversation,
                ),
            ).order_by(WhatsAppContact.id).limit(1)
        )

    async def source(self, tenant: str, user: str, source_id: UUID):
        row = await self.session.scalar(select(SourceMessage).where(
            SourceMessage.tenant_id == tenant, SourceMessage.user_id == user, SourceMessage.id == source_id))
        return self.message(row) if row else None

    async def insights(self, tenant: str, user: str, conversation: str) -> Insights:
        scope = (SourceMessage.tenant_id == tenant, SourceMessage.user_id == user,
                 SourceMessage.conversation_id == conversation)
        facts = (await self.session.execute(select(FactRecord).join(
            SourceMessage, SourceMessage.id == FactRecord.source_message_id).where(
            *scope, FactRecord.tenant_id == tenant, FactRecord.user_id == user,
        ).order_by(FactRecord.observation_timestamp.desc(), FactRecord.id.desc()).limit(50))).scalars().all()
        entities = (await self.session.scalars(select(Entity).join(
            MemoryRelationship, MemoryRelationship.to_id == Entity.id).join(
            SourceMessage, SourceMessage.id == MemoryRelationship.source_message_id).where(
            *scope, Entity.tenant_id == tenant, Entity.user_id == user,
            MemoryRelationship.tenant_id == tenant, MemoryRelationship.user_id == user,
            MemoryRelationship.to_type == "entity").distinct().order_by(Entity.canonical_name).limit(50))).all()
        return Insights(facts=[{"id": str(f.id), "text": f.value, "source_id": str(f.source_message_id),
                                "current": f.is_current} for f in facts],
                        entities=[{"id": str(e.id), "name": e.canonical_name, "type": e.entity_type} for e in entities])
