"""PostgreSQL memory repository: idempotent persistence, entity resolution, temporal facts, outbox."""
import re
import json
import uuid
from datetime import date, datetime

from sqlalchemy import delete, func, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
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
from app.services.analysis_service import is_evidence_grounded, is_fact_entity_grounded
from app.services.project_reference import is_generic_project, resolve_project_reference
from app.services.uncertainty import has_uncertainty, preserve_source_uncertainty

_ORG_HINTS = {
    "group", "ltd", "llc", "inc", "corp", "corporation", "company", "bank", "mmc", "asc",
    "qsc", "holding", "agency", "studio", "şirkət", "şirkəti", "bankı", "qrup",
    "банк", "группа", "ооо", "зао", "оао", "компания",
}
_CURRENCY_RE = re.compile(r"\b(AZN|USD|EUR|RUB|manat|dollar|avro|евро|руб(?:л[яей]*)?)\b", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")
_NAMED_PROJECT_RE = re.compile(r"\b([^\W\d_]+)\s+layihə(?:si|sinin|sinə|sini|sində|sindən)?\b", re.IGNORECASE)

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
    conf_status = "unconfirmed" if has_uncertainty(text) else "stated"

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
        named_project = _NAMED_PROJECT_RE.search(normed)
        if named_project and named_project.group(1) not in {"bu", "bir", "həmin", "deyəsən"}:
            subject = f"{named_project.group(1)} layihəsi"
        elif "project" in normed or "layihə" in normed or "проект" in normed:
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
        return (await self._s.execute(stmt.execution_options(populate_existing=True))).scalar_one_or_none()

    async def get_source_by_id(
        self, tenant_id: str, user_id: str, message_id: uuid.UUID
    ) -> SourceMessage | None:
        stmt = select(SourceMessage).where(
            SourceMessage.tenant_id == tenant_id,
            SourceMessage.user_id == user_id,
            SourceMessage.id == message_id,
        )
        return (await self._s.execute(stmt.execution_options(populate_existing=True))).scalar_one_or_none()

    async def upsert_entity(
        self, tenant_id: str, user_id: str, entity_type: str, canonical_name: str
    ) -> Entity:
        norm = normalize_name(canonical_name)
        await self._s.execute(
            pg_insert(Entity).values(
                tenant_id=tenant_id, user_id=user_id, entity_type=entity_type,
                canonical_name=canonical_name.strip(), normalized_name=norm, aliases=[],
            ).on_conflict_do_nothing(constraint="uq_entity_norm")
        )
        stmt = select(Entity).where(
            Entity.tenant_id == tenant_id,
            Entity.user_id == user_id,
            Entity.entity_type == entity_type,
            Entity.normalized_name == norm,
        )
        return (await self._s.execute(stmt)).scalar_one()

    async def lock_scope(self, tenant_id: str, user_id: str) -> None:
        """Serialize writes and vector dispatch for one memory scope."""
        await self._s.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:scope, 0))"),
            {"scope": json.dumps([tenant_id, user_id], ensure_ascii=False)},
        )

    async def _remove_derived(
        self, tenant_id: str, user_id: str, source_message_id: uuid.UUID
    ) -> None:
        keys = (await self._s.execute(
            select(FactRecord.subject_entity_id, FactRecord.predicate).where(
                FactRecord.tenant_id == tenant_id, FactRecord.user_id == user_id,
                FactRecord.source_message_id == source_message_id,
                FactRecord.subject_entity_id.is_not(None), FactRecord.predicate != "statement",
                FactRecord.confirmation_status == "stated",
            ).distinct()
        )).all()
        for model in (ActionItemRecord, DecisionRecord, FactRecord,
                      ProposalCommitmentRecord, MemoryRelationship):
            await self._s.execute(delete(model).where(
                model.tenant_id == tenant_id, model.user_id == user_id,
                model.source_message_id == source_message_id,
            ))
        for entity_id, predicate in keys:
            await self._rebuild_fact_history(tenant_id, user_id, entity_id, predicate)

    async def _rebuild_fact_history(
        self, tenant_id: str, user_id: str, entity_id: uuid.UUID, predicate: str,
        new_fact_id: uuid.UUID | None = None,
    ) -> int:
        stmt = select(FactRecord).where(
            FactRecord.tenant_id == tenant_id, FactRecord.user_id == user_id,
            FactRecord.subject_entity_id == entity_id, FactRecord.predicate == predicate,
            FactRecord.confirmation_status == "stated",
        ).join(SourceMessage, FactRecord.source_message_id == SourceMessage.id).order_by(
            FactRecord.observation_timestamp, SourceMessage.external_message_id, FactRecord.id
        )
        history = (await self._s.execute(stmt)).scalars().all()
        superseded = 0
        for index, fact in enumerate(history):
            successor = history[index + 1] if index + 1 < len(history) else None
            if fact.id != new_fact_id and fact.is_current and successor is not None:
                superseded += 1
            fact.version = index + 1
            fact.is_current = successor is None
            fact.valid_from = fact.observation_timestamp
            fact.valid_to = successor.observation_timestamp if successor else None
            fact.superseded_by_id = successor.id if successor else None
        return superseded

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
        await self.lock_scope(tenant_id, user_id)
        current = await self.get_source_by_external_id(tenant_id, user_id, req.external_message_id)
        if req.reprocess and (current is None or existing_msg is None or current.id != existing_msg.id):
            raise ValueError("source message is unavailable for reprocessing")
        if current is not None and not req.reprocess:
            return current, {}, []

        if current is not None:
            source_text = current.transcription_text or current.original_text or ""
        else:
            source_text = transcription_text or original_text or ""
        analysis = preserve_source_uncertainty(analysis, source_text)

        generation = None
        if current is not None:
            msg = current
            original_text, transcription_text = msg.original_text, msg.transcription_text
            await self._remove_derived(tenant_id, user_id, msg.id)
            # Drop the previous payload and cancel any unsent upserts atomically.
            await self._s.execute(update(VectorOutbox).where(
                VectorOutbox.tenant_id == tenant_id, VectorOutbox.user_id == user_id,
                VectorOutbox.source_message_id == msg.id, VectorOutbox.operation == "upsert",
            ).values(
                operation="delete", status="pending", text_to_embed="", payload={},
                attempts=0, last_error=None, last_attempt_at=None, synced_at=None,
            ))
            generation = uuid.uuid4()
            msg.processing_status = "processing"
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
                    decision_timestamp=msg.message_timestamp,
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
            source_text = transcription_text or original_text or ""
            subject_entity = None
            entity_name = f.entity_name
            direct = bool(entity_name and is_fact_entity_grounded(entity_name, f.evidence))
            if f.entity_type != "project" and not direct:
                entity_name = None
            if f.entity_type == "project" and entity_name:
                if is_generic_project(entity_name):
                    entity_name = resolve_project_reference(source_text, f.evidence, analysis.facts)
                    direct = False
                elif not direct:
                    resolved = resolve_project_reference(source_text, f.evidence, analysis.facts)
                    if not resolved or normalize_name(resolved) != normalize_name(entity_name):
                        entity_name = None
            if entity_name and f.entity_type and is_evidence_grounded(f.evidence, source_text):
                subject_entity = await self.upsert_entity(tenant_id, user_id, f.entity_type, entity_name)
                subj = normalize_name(entity_name)
            if f.confirmation_status != "stated" or parse_fact_structure(f.evidence, [])[4] != "stated":
                conf = "unconfirmed"
            new_fact = FactRecord(
                tenant_id=tenant_id,
                user_id=user_id,
                source_message_id=msg.id,
                subject=subj,
                subject_entity_id=subject_entity.id if subject_entity else None,
                predicate=pred,
                value=val,
                unit_or_currency=unit,
                confirmation_status=conf,
                evidence=f.evidence,
                observation_timestamp=msg.message_timestamp,
                valid_from=msg.message_timestamp,
                valid_to=None,
                is_current=True,
                version=1,
            )
            self._s.add(new_fact)
            await self._s.flush()

            # Generic categories are not entity identities: two unrelated projects
            # or contracts must never supersede one another solely on this basis.
            if subject_entity is not None and pred != "statement" and conf == "stated":
                superseded_count += await self._rebuild_fact_history(
                    tenant_id, user_id, subject_entity.id, pred, new_fact.id,
                )

        # 6. Vector Outbox entries (original/transcript, summary, decisions, actions, facts)
        outbox_items = self._build_outbox_entries(
            tenant_id=tenant_id,
            user_id=user_id,
            msg=msg,
            analysis=analysis,
            original_text=original_text,
            transcription_text=transcription_text,
            generation=generation,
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
        generation: uuid.UUID | None,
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
            pid = deterministic_point_id(tenant_id, user_id, generation or msg.id, mtype, idx)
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

    async def get_pending_vector_scopes(self, limit: int) -> list[tuple[str, str]]:
        """Find scopes with oldest outstanding work for the internal recovery worker."""
        rows = (await self._s.execute(
            select(VectorOutbox.tenant_id, VectorOutbox.user_id)
            .where(VectorOutbox.status.in_(("pending", "failed")))
            .group_by(VectorOutbox.tenant_id, VectorOutbox.user_id)
            .order_by(func.min(func.coalesce(VectorOutbox.last_attempt_at, VectorOutbox.created_at)),
                      VectorOutbox.tenant_id, VectorOutbox.user_id)
            .limit(limit)
        )).all()
        return [(row.tenant_id, row.user_id) for row in rows]

    async def get_pending_outbox(
        self, tenant_id: str, user_id: str, limit: int | None = 100,
        *, source_message_id: uuid.UUID | None = None,
    ) -> list[VectorOutbox]:
        stmt = (
            select(VectorOutbox)
            .where(
                VectorOutbox.tenant_id == tenant_id,
                VectorOutbox.user_id == user_id,
                VectorOutbox.status.in_(("pending", "failed")),
            )
            .order_by(func.coalesce(VectorOutbox.last_attempt_at, VectorOutbox.created_at),
                      VectorOutbox.created_at, VectorOutbox.id)
            .limit(limit)
        )
        if source_message_id is not None:
            stmt = stmt.where(VectorOutbox.source_message_id == source_message_id)
        return list((await self._s.execute(stmt.execution_options(populate_existing=True))).scalars().all())

    async def filter_active_vector_hits(
        self, tenant_id: str, user_id: str, hits: list[dict],
    ) -> list[dict]:
        """Validate point membership against the current SQL projection."""
        candidates = []
        for hit in hits:
            try:
                candidates.append((uuid.UUID(hit["point_id"]), uuid.UUID(hit["source_message_id"]), hit))
            except (KeyError, ValueError, TypeError, AttributeError):
                continue
        if not candidates:
            return []
        active = set((await self._s.execute(
            select(VectorOutbox.point_id, VectorOutbox.source_message_id).join(
                SourceMessage, (SourceMessage.id == VectorOutbox.source_message_id)
                & (SourceMessage.tenant_id == tenant_id) & (SourceMessage.user_id == user_id)
            ).where(
                VectorOutbox.tenant_id == tenant_id, VectorOutbox.user_id == user_id,
                VectorOutbox.operation == "upsert",
                VectorOutbox.point_id.in_([point_id for point_id, _, _ in candidates]),
            )
        )).tuples().all())
        return [hit for point_id, message_id, hit in candidates if (point_id, message_id) in active]

    async def has_pending_outbox(self, tenant_id: str, user_id: str, source_message_id: uuid.UUID) -> bool:
        """Check all pending work for one message, including rows outside the current batch."""
        stmt = select(VectorOutbox.id).where(
            VectorOutbox.tenant_id == tenant_id,
            VectorOutbox.user_id == user_id,
            VectorOutbox.source_message_id == source_message_id,
            VectorOutbox.status.in_(("pending", "failed")),
        ).limit(1)
        return (await self._s.execute(stmt)).scalar_one_or_none() is not None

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
    ) -> VectorOutbox | None:
        await self.lock_scope(tenant_id, user_id)
        scope = (
            VectorOutbox.tenant_id == tenant_id, VectorOutbox.user_id == user_id,
            VectorOutbox.source_message_id == message_id,
        )
        msg = await self.get_source_by_id(tenant_id, user_id, message_id)
        if msg is None:
            return await self.get_delete_marker(tenant_id, user_id, message_id)
        await self._s.execute(delete(VectorOutbox).where(*scope))
        marker = VectorOutbox(
            tenant_id=tenant_id, user_id=user_id, source_message_id=message_id,
            operation="delete_message", point_id=message_id, memory_type="",
            text_to_embed="", payload={}, status="pending",
        )
        self._s.add(marker)
        self._s.add(MemoryAuditLog(
            tenant_id=tenant_id, user_id=user_id, target_type="source_message",
            target_id=message_id, action="delete", details={"external_message_id": msg.external_message_id},
        ))
        await self._remove_derived(tenant_id, user_id, message_id)
        await self._s.delete(msg)
        await self._s.flush()
        return marker

    async def get_delete_marker(
        self, tenant_id: str, user_id: str, message_id: uuid.UUID,
    ) -> VectorOutbox | None:
        return await self._s.scalar(select(VectorOutbox).where(
            VectorOutbox.tenant_id == tenant_id, VectorOutbox.user_id == user_id,
            VectorOutbox.source_message_id == message_id, VectorOutbox.operation == "delete_message",
        ).execution_options(populate_existing=True))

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
