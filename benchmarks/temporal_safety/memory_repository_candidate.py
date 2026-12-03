"""PostgreSQL memory repository: idempotent persistence, entity resolution, temporal facts, outbox."""
import re
import uuid
from datetime import date, datetime

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models.memory import (
    ActionItemRecord,
    DecisionRecord,
    Entity,
    FactRecord,
    MemoryAuditLog,
    MemoryRelationship,
    ProposalCommitmentRecord,
    SourceMessage,
    VectorOutbox,
)
from app.database.repositories.qdrant_repository import deterministic_point_id
from app.schemas.analysis import AnalysisResult
from app.schemas.memory import FactHistoryOut, MemoryIngestionRequest, MessageMemoryOut

_ORG_HINTS = {
    "group", "ltd", "llc", "inc", "corp", "corporation", "company", "bank", "mmc", "asc",
    "qsc", "holding", "agency", "studio", "şirkət", "şirkəti", "bankı", "qrup",
    "банк", "группа", "ооо", "зао", "оао", "компания",
}
_UNCONFIRMED_HINTS = (
    'pending',
    'not confirmed',
    'unconfirmed',
    'maybe',
    'possible',
    'ola bilsin',
    'bəlkə',
    'təsdiqlənməyib',
    'dəqiq deyil',
    'возможно',
    'не подтвержд',
    'пока не',
    'ola bilər',
    'deyəsən',
    'ehtimal ki',
    'güman ki',
)
_CURRENCY_RE = re.compile(r"\b(AZN|USD|EUR|RUB|manat|dollar|avro|евро|руб(?:л[яей]*)?)\b", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")

_PREDICATE_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("budget", ("budget", "büdcə", "бюджет")),
    ("price", ("price", "qiymət", "cost", "məbləğ", "цена", "стоимость")),
    ("payment", ("payment", "ödəniş", "invoice", "платёж", "платеж", "оплата")),
    ("deadline", ("deadline", "təhvil", "imza tarixi", "срок", "дедлайн")),
    ("status", ("status", "ləğv", "cancelled", "approved", "təsdiq", "отмен", "согласован")),
    ("meeting", ("meeting", "görüş", "встреча")),
]


def normalize_name(name: str) -> str:
    return _SPACE_RE.sub(" ", name.replace("İ", "i").casefold()).strip()


def looks_like_organization(name: str) -> bool:
    tokens = set(re.findall(r"[\w]+", normalize_name(name)))
    return bool(tokens & _ORG_HINTS)


def parse_fact_structure(text: str, entities: list[str]) -> tuple[str, str, str, str | None, str]:
    """Extract (subject, predicate, value, unit_or_currency, confirmation_status) deterministically."""
    normed = normalize_name(text)
    conf_status = "unconfirmed" if any(h in normed for h in _UNCONFIRMED_HINTS) else "stated"

    curr_match = _CURRENCY_RE.search(text)
    unit = curr_match.group(1) if curr_match else None

    predicate = "statement"
    for pred_name, keys in _PREDICATE_KEYWORDS:
        if any(k in normed for k in keys):
            predicate = pred_name
            break

    subject = "general"
    for ent in entities:
        if normalize_name(ent) in normed:
            subject = normalize_name(ent)
            break
    if subject == "general":
        if "project" in normed or "layihə" in normed or "проект" in normed:
            subject = "project"
        elif "contract" in normed or "müqavilə" in normed or "договор" in normed:
            subject = "contract"

    return subject, predicate, text.strip(), unit, conf_status


class MemoryRepository:
    """Data-access layer enforcing `(tenant_id, user_id)` isolation on every query."""

    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    async def get_source_by_external_id(
        self, tenant_id: str, user_id: str, external_message_id: str
    ) -> SourceMessage | None:
        stmt = select(SourceMessage).where(
            SourceMessage.tenant_id == tenant_id,
            SourceMessage.user_id == user_id,
            SourceMessage.external_message_id == external_message_id,
        )
        return (await self._s.execute(stmt)).scalar_one_or_none()

    async def get_source_by_id(
        self, tenant_id: str, user_id: str, message_id: uuid.UUID
    ) -> SourceMessage | None:
        stmt = select(SourceMessage).where(
            SourceMessage.tenant_id == tenant_id,
            SourceMessage.user_id == user_id,
            SourceMessage.id == message_id,
        )
        return (await self._s.execute(stmt)).scalar_one_or_none()

    async def upsert_entity(
        self,
        tenant_id: str,
        user_id: str,
        entity_type: str,
        canonical_name: str,
    ) -> Entity:
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        name = canonical_name.strip()
        norm = normalize_name(name)

        insert_stmt = (
            pg_insert(Entity)
            .values(
                tenant_id=tenant_id,
                user_id=user_id,
                entity_type=entity_type,
                canonical_name=name,
                normalized_name=norm,
                aliases=[],
            )
            .on_conflict_do_nothing(constraint="uq_entity_norm")
            .returning(Entity.id)
        )

        inserted_id = (
            await self._s.execute(insert_stmt)
        ).scalar_one_or_none()

        if inserted_id is not None:
            stmt = select(Entity).where(Entity.id == inserted_id)
        else:
            stmt = select(Entity).where(
                Entity.tenant_id == tenant_id,
                Entity.user_id == user_id,
                Entity.entity_type == entity_type,
                Entity.normalized_name == norm,
            )

        entity = (
            await self._s.execute(stmt)
        ).scalar_one()

        if (
            name != entity.canonical_name
            and name not in entity.aliases
        ):
            entity.aliases = [*entity.aliases, name]

        return entity

    async def clear_derived_for_reprocess(
        self, tenant_id: str, user_id: str, source_message_id: uuid.UUID
    ) -> list[str]:
        """Remove derived rows and outbox for reprocessing; returns old Qdrant point IDs."""
        outbox_rows = (
            await self._s.execute(
                select(VectorOutbox.point_id).where(
                    VectorOutbox.tenant_id == tenant_id,
                    VectorOutbox.user_id == user_id,
                    VectorOutbox.source_message_id == source_message_id,
                )
            )
        ).scalars().all()
        for model in (
            ActionItemRecord,
            DecisionRecord,
            FactRecord,
            ProposalCommitmentRecord,
            MemoryRelationship,
            VectorOutbox,
        ):
            await self._s.execute(
                delete(model).where(
                    model.tenant_id == tenant_id,
                    model.user_id == user_id,
                    model.source_message_id == source_message_id,
                )
            )
        await self._s.flush()
        return [str(pid) for pid in outbox_rows]

    async def persist_extraction(
        self,
        *,
        tenant_id: str,
        user_id: str,
        req: MemoryIngestionRequest,
        analysis: AnalysisResult,
        original_text: str | None,
        transcription_text: str | None,
        existing_msg: SourceMessage | None = None,
    ) -> tuple[SourceMessage, dict[str, int], list[VectorOutbox]]:
        """Persist source message, entities, structured memories, temporal links, and outbox."""
        if existing_msg is not None:
            msg = existing_msg
            msg.original_text = original_text
            msg.transcription_text = transcription_text
            msg.original_language = analysis.language or req.language
            msg.message_timestamp = req.message_timestamp
            msg.processing_status = "processing"
            msg.source_metadata = req.source_metadata
            msg.analysis_payload = analysis.model_dump(mode="json")
            action = "reprocess"
        else:
            msg = SourceMessage(
                tenant_id=tenant_id,
                user_id=user_id,
                external_message_id=req.external_message_id,
                conversation_id=req.conversation_id,
                sender=req.sender,
                message_type=req.message_type,
                original_text=original_text,
                transcription_text=transcription_text,
                original_language=analysis.language or req.language,
                message_timestamp=req.message_timestamp,
                processing_status="processing",
                source_metadata=req.source_metadata,
                analysis_payload=analysis.model_dump(mode="json"),
            )
            self._s.add(msg)
            await self._s.flush()
            action = "create"

        # 1. Entity resolution & type validation (e.g., "Delta Group" never stored as person)
        orgs_clean = list(analysis.organizations)
        people_clean: list[str] = []
        for p in analysis.people:
            if looks_like_organization(p):
                if p not in orgs_clean:
                    orgs_clean.append(p)
            else:
                people_clean.append(p)

        entity_map: dict[str, Entity] = {}
        for etype, names in (
            ("person", people_clean),
            ("organization", orgs_clean),
            ("location", analysis.locations),
        ):
            for name in names:
                ent = await self.upsert_entity(tenant_id, user_id, etype, name)
                entity_map[normalize_name(name)] = ent

        rels = 0
        for ent in entity_map.values():
            self._s.add(
                MemoryRelationship(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    source_message_id=msg.id,
                    from_type="source_message",
                    from_id=msg.id,
                    relation_type=f"mentions_{ent.entity_type}",
                    to_type="entity",
                    to_id=ent.id,
                    evidence=ent.canonical_name,
                )
            )
            rels += 1

        # 2. Action items
        for a in analysis.action_items:
            resp_ent = entity_map.get(normalize_name(a.assignee)) if a.assignee else None
            due_d = date.fromisoformat(a.due_iso) if a.due_iso else None
            rec = ActionItemRecord(
                tenant_id=tenant_id,
                user_id=user_id,
                source_message_id=msg.id,
                task_description=a.task,
                responsible_person=a.assignee,
                responsible_entity_id=resp_ent.id if resp_ent else None,
                due_date=due_d,
                original_due_expression=a.due_text,
                status=a.status,
                uncertainty_metadata={"grounded": a.grounded},
                evidence=a.evidence,
            )
            self._s.add(rec)
            await self._s.flush()
            if resp_ent is not None:
                self._s.add(
                    MemoryRelationship(
                        tenant_id=tenant_id,
                        user_id=user_id,
                        source_message_id=msg.id,
                        from_type="entity",
                        from_id=resp_ent.id,
                        relation_type="assigned_task",
                        to_type="action_item",
                        to_id=rec.id,
                        evidence=a.evidence,
                    )
                )
                rels += 1

        # 3. Decisions
        for d in analysis.decisions:
            self._s.add(
                DecisionRecord(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    source_message_id=msg.id,
                    decision_text=d.text,
                    status="approved",
                    decision_timestamp=req.message_timestamp,
                    evidence=d.evidence,
                )
            )

        # 4. Proposals, commitments & uncertain items (never promoted to verified facts)
        prop_comm_count = 0
        for p in analysis.proposals:
            self._s.add(
                ProposalCommitmentRecord(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    source_message_id=msg.id,
                    kind="proposal",
                    statement=p.text,
                    status="open",
                    evidence=p.evidence,
                )
            )
            prop_comm_count += 1
        for c in analysis.commitments:
            actor_ent = entity_map.get(normalize_name(c.committer)) if c.committer else None
            self._s.add(
                ProposalCommitmentRecord(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    source_message_id=msg.id,
                    kind="commitment",
                    statement=c.statement,
                    actor_name=c.committer,
                    actor_entity_id=actor_ent.id if actor_ent else None,
                    due_date=date.fromisoformat(c.due_iso) if c.due_iso else None,
                    status="open",
                    evidence=c.evidence,
                )
            )
            prop_comm_count += 1
        for u in analysis.uncertain:
            self._s.add(
                ProposalCommitmentRecord(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    source_message_id=msg.id,
                    kind="uncertain",
                    statement=u.text,
                    status="open",
                    evidence=u.evidence,
                )
            )
            prop_comm_count += 1

        # 5. Facts & Temporal Memory (preserve history, supersede only on reliable match)
        superseded_count = 0
        all_entity_names = [e.canonical_name for e in entity_map.values()]
        for f in analysis.facts:
            subj, pred, val, unit, conf = parse_fact_structure(f.text, all_entity_names)

            # Entity-aware temporal identity.
            subject_entity = None

            if f.entity_name and f.entity_type:
                subject_entity = await self.upsert_entity(
                    tenant_id,
                    user_id,
                    f.entity_type,
                    f.entity_name,
                )

            # Conservative confirmation: both sources must agree.
            effective_conf = (
                "stated"
                if conf == "stated" and f.confirmation_status == "stated"
                else "unconfirmed"
            )

            new_fact = FactRecord(
                tenant_id=tenant_id,
                user_id=user_id,
                source_message_id=msg.id,
                subject=subj,
                subject_entity_id=(
                    subject_entity.id if subject_entity is not None else None
                ),
                predicate=pred,
                value=val,
                unit_or_currency=unit,
                confirmation_status=effective_conf,
                evidence=f.evidence,
                observation_timestamp=req.message_timestamp,
                valid_from=req.message_timestamp,
                valid_to=None,
                is_current=True,
                version=1,
            )
            self._s.add(new_fact)
            await self._s.flush()

            if (
                subject_entity is not None
                and f.entity_type == "project"
                and pred == "budget"
                and effective_conf == "stated"
            ):
                # Rebuild confirmed fact history by observation time.
                history_stmt = (
                    select(FactRecord)
                    .where(
                        FactRecord.tenant_id == tenant_id,
                        FactRecord.user_id == user_id,
                        FactRecord.subject_entity_id == subject_entity.id,
                        FactRecord.predicate == pred,
                        FactRecord.confirmation_status == "stated",
                    )
                    .order_by(
                        FactRecord.observation_timestamp.asc(),
                        FactRecord.id.asc(),
                    )
                )

                history = (
                    await self._s.execute(history_stmt)
                ).scalars().all()

                for index, historical_fact in enumerate(history):
                    next_fact = (
                        history[index + 1]
                        if index + 1 < len(history)
                        else None
                    )

                    was_current = historical_fact.is_current
                    should_be_current = next_fact is None

                    historical_fact.version = index + 1
                    historical_fact.is_current = should_be_current
                    historical_fact.valid_from = (
                        historical_fact.observation_timestamp
                    )

                    historical_fact.valid_to = (
                        next_fact.observation_timestamp
                        if next_fact is not None
                        else None
                    )

                    historical_fact.superseded_by_id = (
                        next_fact.id
                        if next_fact is not None
                        else None
                    )

                    # Audit an existing current fact becoming historical.
                    if (
                        historical_fact.id != new_fact.id
                        and was_current
                        and not should_be_current
                    ):
                        superseded_count += 1

                        self._s.add(
                            MemoryAuditLog(
                                tenant_id=tenant_id,
                                user_id=user_id,
                                target_type="fact",
                                target_id=historical_fact.id,
                                action="supersede",
                                details={
                                    "superseded_by": str(next_fact.id),
                                    "subject": subj,
                                    "predicate": pred,
                                },
                            )
                        )

        # 6. Vector Outbox entries (original/transcript, summary, decisions, actions, facts)
        outbox_items = self._build_outbox_entries(
            tenant_id=tenant_id,
            user_id=user_id,
            msg=msg,
            analysis=analysis,
            original_text=original_text,
            transcription_text=transcription_text,
        )
        for ob in outbox_items:
            self._s.add(ob)

        self._s.add(
            MemoryAuditLog(
                tenant_id=tenant_id,
                user_id=user_id,
                target_type="source_message",
                target_id=msg.id,
                action=action,
                details={"external_message_id": req.external_message_id, "outbox_count": len(outbox_items)},
            )
        )
        await self._s.flush()

        counts = {
            "entities": len(entity_map),
            "action_items": len(analysis.action_items),
            "decisions": len(analysis.decisions),
            "facts": len(analysis.facts),
            "facts_superseded": superseded_count,
            "proposals_commitments": prop_comm_count,
            "relationships": rels,
        }
        return msg, counts, outbox_items

    def _build_outbox_entries(
        self,
        *,
        tenant_id: str,
        user_id: str,
        msg: SourceMessage,
        analysis: AnalysisResult,
        original_text: str | None,
        transcription_text: str | None,
    ) -> list[VectorOutbox]:
        entries: list[tuple[str, str, str | None]] = []
        if transcription_text and transcription_text.strip():
            entries.append(("message_transcript", transcription_text.strip(), None))
        elif original_text and original_text.strip():
            entries.append(("original_message", original_text.strip(), None))

        if analysis.summary.strip():
            entries.append(("conversation_summary", analysis.summary.strip(), None))
        for d in analysis.decisions:
            entries.append(("decision", d.text, d.evidence))
        for a in analysis.action_items:
            entries.append(("action_item", a.task, a.evidence))
        for f in analysis.facts:
            entries.append(("fact", f.text, f.evidence))

        ts_epoch = int(msg.message_timestamp.timestamp())
        outbox: list[VectorOutbox] = []
        type_counters: dict[str, int] = {}
        for mtype, text, ev in entries:
            idx = type_counters.get(mtype, 0)
            type_counters[mtype] = idx + 1
            pid = deterministic_point_id(tenant_id, user_id, msg.id, mtype, idx)
            payload = {
                "tenant_id": tenant_id,
                "user_id": user_id,
                "source_message_id": str(msg.id),
                "conversation_id": msg.conversation_id,
                "sender": msg.sender,
                "memory_type": mtype,
                "language": msg.original_language,
                "message_timestamp": ts_epoch,
                "text": text,
                "evidence": ev,
            }
            outbox.append(
                VectorOutbox(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    source_message_id=msg.id,
                    operation="upsert",
                    point_id=pid,
                    memory_type=mtype,
                    text_to_embed=text,
                    payload=payload,
                    status="pending",
                )
            )
        return outbox

    async def get_pending_outbox(
        self, tenant_id: str, user_id: str, limit: int = 100
    ) -> list[VectorOutbox]:
        stmt = (
            select(VectorOutbox)
            .where(
                VectorOutbox.tenant_id == tenant_id,
                VectorOutbox.user_id == user_id,
                VectorOutbox.status.in_(("pending", "failed")),
            )
            .order_by(VectorOutbox.created_at)
            .limit(limit)
        )
        return list((await self._s.execute(stmt)).scalars().all())

    async def get_message_details(
        self, tenant_id: str, user_id: str, message_id: uuid.UUID
    ) -> MessageMemoryOut | None:
        msg = await self.get_source_by_id(tenant_id, user_id, message_id)
        if msg is None:
            return None

        actions = (
            await self._s.execute(
                select(ActionItemRecord).where(
                    ActionItemRecord.tenant_id == tenant_id,
                    ActionItemRecord.user_id == user_id,
                    ActionItemRecord.source_message_id == message_id,
                )
            )
        ).scalars().all()
        decisions = (
            await self._s.execute(
                select(DecisionRecord).where(
                    DecisionRecord.tenant_id == tenant_id,
                    DecisionRecord.user_id == user_id,
                    DecisionRecord.source_message_id == message_id,
                )
            )
        ).scalars().all()
        facts = (
            await self._s.execute(
                select(FactRecord).where(
                    FactRecord.tenant_id == tenant_id,
                    FactRecord.user_id == user_id,
                    FactRecord.source_message_id == message_id,
                )
            )
        ).scalars().all()
        props = (
            await self._s.execute(
                select(ProposalCommitmentRecord).where(
                    ProposalCommitmentRecord.tenant_id == tenant_id,
                    ProposalCommitmentRecord.user_id == user_id,
                    ProposalCommitmentRecord.source_message_id == message_id,
                )
            )
        ).scalars().all()
        rels = (
            await self._s.execute(
                select(MemoryRelationship).where(
                    MemoryRelationship.tenant_id == tenant_id,
                    MemoryRelationship.user_id == user_id,
                    MemoryRelationship.source_message_id == message_id,
                )
            )
        ).scalars().all()
        ent_ids = [r.to_id for r in rels if r.to_type == "entity"]
        entities = []
        if ent_ids:
            entities = list(
                (
                    await self._s.execute(
                        select(Entity).where(
                            Entity.tenant_id == tenant_id,
                            Entity.user_id == user_id,
                            Entity.id.in_(ent_ids),
                        )
                    )
                ).scalars().all()
            )

        return MessageMemoryOut(
            source_message_id=msg.id,
            external_message_id=msg.external_message_id,
            conversation_id=msg.conversation_id,
            sender=msg.sender,
            message_type=msg.message_type,
            original_text=msg.original_text,
            transcription_text=msg.transcription_text,
            original_language=msg.original_language,
            message_timestamp=msg.message_timestamp,
            processing_status=msg.processing_status,
            entities=[
                {"id": str(e.id), "type": e.entity_type, "name": e.canonical_name} for e in entities
            ],
            action_items=[
                {
                    "id": str(a.id),
                    "task": a.task_description,
                    "responsible": a.responsible_person,
                    "due_date": a.due_date.isoformat() if a.due_date else None,
                    "original_due_expression": a.original_due_expression,
                    "status": a.status,
                    "evidence": a.evidence,
                }
                for a in actions
            ],
            decisions=[
                {"id": str(d.id), "text": d.decision_text, "status": d.status, "evidence": d.evidence}
                for d in decisions
            ],
            facts=[
                FactHistoryOut(
                    id=f.id,
                    source_message_id=f.source_message_id,
                    subject=f.subject,
                    predicate=f.predicate,
                    value=f.value,
                    unit_or_currency=f.unit_or_currency,
                    confirmation_status=f.confirmation_status,
                    evidence=f.evidence,
                    observation_timestamp=f.observation_timestamp,
                    valid_from=f.valid_from,
                    valid_to=f.valid_to,
                    is_current=f.is_current,
                    superseded_by_id=f.superseded_by_id,
                    version=f.version,
                )
                for f in facts
            ],
            proposals_commitments=[
                {
                    "id": str(p.id),
                    "kind": p.kind,
                    "statement": p.statement,
                    "actor": p.actor_name,
                    "status": p.status,
                    "evidence": p.evidence,
                }
                for p in props
            ],
            relationships=[
                {
                    "id": str(r.id),
                    "from_type": r.from_type,
                    "from_id": str(r.from_id),
                    "relation_type": r.relation_type,
                    "to_type": r.to_type,
                    "to_id": str(r.to_id),
                }
                for r in rels
            ],
        )

    async def get_facts_history(
        self,
        tenant_id: str,
        user_id: str,
        *,
        subject: str | None = None,
        current_only: bool = False,
    ) -> list[FactHistoryOut]:
        stmt = select(FactRecord).where(
            FactRecord.tenant_id == tenant_id,
            FactRecord.user_id == user_id,
        )
        if subject:
            stmt = stmt.where(FactRecord.subject == normalize_name(subject))
        if current_only:
            stmt = stmt.where(FactRecord.is_current.is_(True))
        stmt = stmt.order_by(FactRecord.observation_timestamp.asc(), FactRecord.version.asc())
        rows = (await self._s.execute(stmt)).scalars().all()
        return [
            FactHistoryOut(
                id=f.id,
                source_message_id=f.source_message_id,
                subject=f.subject,
                predicate=f.predicate,
                value=f.value,
                unit_or_currency=f.unit_or_currency,
                confirmation_status=f.confirmation_status,
                evidence=f.evidence,
                observation_timestamp=f.observation_timestamp,
                valid_from=f.valid_from,
                valid_to=f.valid_to,
                is_current=f.is_current,
                superseded_by_id=f.superseded_by_id,
                version=f.version,
            )
            for f in rows
        ]

    async def find_by_entity(
        self, tenant_id: str, user_id: str, entity_name: str, entity_type: str | None = None
    ) -> dict:
        norm = normalize_name(entity_name)
        stmt = select(Entity).where(
            Entity.tenant_id == tenant_id,
            Entity.user_id == user_id,
            Entity.normalized_name == norm,
        )
        if entity_type:
            stmt = stmt.where(Entity.entity_type == entity_type)
        entities = (await self._s.execute(stmt)).scalars().all()
        if not entities:
            return {"entity": entity_name, "found": False, "messages": []}
        ent_ids = [e.id for e in entities]
        rels = (
            await self._s.execute(
                select(MemoryRelationship).where(
                    MemoryRelationship.tenant_id == tenant_id,
                    MemoryRelationship.user_id == user_id,
                    MemoryRelationship.to_id.in_(ent_ids),
                )
            )
        ).scalars().all()
        msg_ids = list({r.source_message_id for r in rels})
        return {
            "entity": entity_name,
            "found": True,
            "types": [e.entity_type for e in entities],
            "message_ids": [str(m) for m in msg_ids],
        }

    async def delete_message(
        self, tenant_id: str, user_id: str, message_id: uuid.UUID
    ) -> tuple[bool, list[str]]:
        msg = await self.get_source_by_id(tenant_id, user_id, message_id)
        if msg is None:
            return False, []
        outbox_ids = (
            await self._s.execute(
                select(VectorOutbox.point_id).where(
                    VectorOutbox.tenant_id == tenant_id,
                    VectorOutbox.user_id == user_id,
                    VectorOutbox.source_message_id == message_id,
                )
            )
        ).scalars().all()
        self._s.add(
            MemoryAuditLog(
                tenant_id=tenant_id,
                user_id=user_id,
                target_type="source_message",
                target_id=message_id,
                action="delete",
                details={"external_message_id": msg.external_message_id},
            )
        )
        await self._s.delete(msg)
        await self._s.flush()
        return True, [str(pid) for pid in outbox_ids]

    async def list_entity_names(self, tenant_id: str, user_id: str) -> list[str]:
        stmt = select(Entity.canonical_name).where(
            Entity.tenant_id == tenant_id,
            Entity.user_id == user_id,
        )
        return list((await self._s.execute(stmt)).scalars().all())

    async def fetch_messages_map(
        self, tenant_id: str, user_id: str, message_ids: list[uuid.UUID]
    ) -> dict[uuid.UUID, SourceMessage]:
        if not message_ids:
            return {}
        stmt = select(SourceMessage).where(
            SourceMessage.tenant_id == tenant_id,
            SourceMessage.user_id == user_id,
            SourceMessage.id.in_(message_ids),
        )
        rows = (await self._s.execute(stmt)).scalars().all()
        return {m.id: m for m in rows}

    async def search_structured_candidates(
        self,
        tenant_id: str,
        user_id: str,
        *,
        entity_names: list[str] | None = None,
        keywords: list[str] | None = None,
        conversation_id: str | None = None,
        sender: str | None = None,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        language: str | None = None,
        action_status: str | None = None,
        limit: int = 25,
    ) -> dict:
        """Tenant-scoped structured & lexical retrieval across PostgreSQL memory tables."""
        msg_filters = [
            SourceMessage.tenant_id == tenant_id,
            SourceMessage.user_id == user_id,
        ]
        if conversation_id:
            msg_filters.append(SourceMessage.conversation_id == conversation_id)
        if sender:
            msg_filters.append(SourceMessage.sender.ilike(f"%{sender}%"))
        if date_from is not None:
            msg_filters.append(SourceMessage.message_timestamp >= date_from)
        if date_to is not None:
            msg_filters.append(SourceMessage.message_timestamp <= date_to)
        if language:
            msg_filters.append(SourceMessage.original_language == language)

        # 1. Messages matched via Entity relationships
        entity_msg_ids: set[uuid.UUID] = set()
        if entity_names:
            norms = [normalize_name(e) for e in entity_names if e.strip()]
            ent_rows = (
                await self._s.execute(
                    select(Entity.id).where(
                        Entity.tenant_id == tenant_id,
                        Entity.user_id == user_id,
                        Entity.normalized_name.in_(norms),
                    )
                )
            ).scalars().all()
            if ent_rows:
                rel_rows = (
                    await self._s.execute(
                        select(MemoryRelationship.source_message_id).where(
                            MemoryRelationship.tenant_id == tenant_id,
                            MemoryRelationship.user_id == user_id,
                            MemoryRelationship.to_id.in_(ent_rows),
                        )
                    )
                ).scalars().all()
                entity_msg_ids.update(rel_rows)

        # 2. Lexical / keyword match on SourceMessage (preserving strict filters)
        lexical_msgs: list[SourceMessage] = []
        if keywords:
            from sqlalchemy import or_

            kw_conds = []
            for kw in keywords[:5]:
                pat = f"%{kw}%"
                kw_conds.append(SourceMessage.original_text.ilike(pat))
                kw_conds.append(SourceMessage.transcription_text.ilike(pat))
            stmt = (
                select(SourceMessage)
                .where(*msg_filters, or_(*kw_conds))
                .order_by(SourceMessage.message_timestamp.desc())
                .limit(limit)
            )
            lexical_msgs = list((await self._s.execute(stmt)).scalars().all())

        # 3. Filtered base messages (for entity hits or pure metadata filter queries)
        base_stmt = select(SourceMessage).where(*msg_filters)
        if entity_msg_ids:
            base_stmt = base_stmt.where(SourceMessage.id.in_(entity_msg_ids))
        base_stmt = base_stmt.order_by(SourceMessage.message_timestamp.desc()).limit(limit)
        matched_msgs = list((await self._s.execute(base_stmt)).scalars().all()) if (
            entity_msg_ids or conversation_id or sender or date_from or date_to
        ) else []

        msg_by_id: dict[uuid.UUID, SourceMessage] = {m.id: m for m in matched_msgs}
        for m in lexical_msgs:
            msg_by_id.setdefault(m.id, m)
        target_ids = list(msg_by_id.keys())

        # 4. Facts (include BOTH current and historical/superseded within strict filters)
        fact_stmt = (
            select(FactRecord, SourceMessage)
            .join(SourceMessage, FactRecord.source_message_id == SourceMessage.id)
            .where(*msg_filters)
        )
        if target_ids and not (not entity_names and not keywords):
            # If entities/keywords specified, prefer matching messages or subject/value
            from sqlalchemy import or_

            extra = [FactRecord.source_message_id.in_(target_ids)]
            for kw in (keywords or [])[:4]:
                extra.append(FactRecord.value.ilike(f"%{kw}%"))
                extra.append(FactRecord.subject.ilike(f"%{kw}%"))
            fact_stmt = fact_stmt.where(or_(*extra))
        fact_rows = (
            await self._s.execute(
                fact_stmt.order_by(FactRecord.observation_timestamp.desc()).limit(limit)
            )
        ).all()

        # 5. Action items
        act_stmt = (
            select(ActionItemRecord, SourceMessage)
            .join(SourceMessage, ActionItemRecord.source_message_id == SourceMessage.id)
            .where(*msg_filters)
        )
        if action_status:
            act_stmt = act_stmt.where(ActionItemRecord.status == action_status)
        if entity_names:
            from sqlalchemy import or_

            conds = [ActionItemRecord.responsible_person.ilike(f"%{e}%") for e in entity_names]
            if target_ids:
                conds.append(ActionItemRecord.source_message_id.in_(target_ids))
            act_stmt = act_stmt.where(or_(*conds))
        action_rows = (
            await self._s.execute(
                act_stmt.order_by(SourceMessage.message_timestamp.desc()).limit(limit)
            )
        ).all()

        # 6. Decisions
        dec_stmt = (
            select(DecisionRecord, SourceMessage)
            .join(SourceMessage, DecisionRecord.source_message_id == SourceMessage.id)
            .where(*msg_filters)
        )
        if target_ids:
            dec_stmt = dec_stmt.where(DecisionRecord.source_message_id.in_(target_ids))
        decision_rows = (
            await self._s.execute(
                dec_stmt.order_by(SourceMessage.message_timestamp.desc()).limit(limit)
            )
        ).all()

        # 7. Proposals, commitments & uncertain
        prop_stmt = (
            select(ProposalCommitmentRecord, SourceMessage)
            .join(SourceMessage, ProposalCommitmentRecord.source_message_id == SourceMessage.id)
            .where(*msg_filters)
        )
        if target_ids:
            prop_stmt = prop_stmt.where(ProposalCommitmentRecord.source_message_id.in_(target_ids))
        proposal_rows = (
            await self._s.execute(
                prop_stmt.order_by(SourceMessage.message_timestamp.desc()).limit(limit)
            )
        ).all()

        return {
            "entity_msgs": matched_msgs,
            "lexical_msgs": lexical_msgs,
            "fact_rows": fact_rows,
            "action_rows": action_rows,
            "decision_rows": decision_rows,
            "proposal_rows": proposal_rows,
        }
