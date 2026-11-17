"""Evidence assembly: deduplication, temporal ordering, conflict detection & tenant safety."""
import uuid
from datetime import datetime

from app.schemas.rag import AssembledEvidence, EvidenceBundle, ParsedQuery
from app.services.hybrid_retrieval_service import RetrievalOutput


class EvidenceAssembler:
    """Assembles deduplicated, source-grounded evidence items with C1..Cn citation IDs."""

    def __init__(self, max_items: int = 16) -> None:
        self._max_items = max_items

    def assemble(
        self,
        *,
        tenant_id: str,
        user_id: str,
        parsed: ParsedQuery,
        retrieval: RetrievalOutput,
    ) -> EvidenceBundle:
        # Key: (source_message_id, memory_type, normalized_evidence_text)
        merged: dict[tuple[str, str, str], AssembledEvidence] = {}
        fact_groups: dict[tuple[str, str], list[tuple[str, datetime, str, bool]]] = {}

        def _add(item: AssembledEvidence) -> None:
            if item.tenant_id != tenant_id or item.user_id != user_id:
                return  # strict tenant boundary
            key = (
                item.source_message_id,
                item.memory_type,
                " ".join(item.evidence_text.casefold().split()),
            )
            existing = merged.get(key)
            if existing is None:
                merged[key] = item
            else:
                existing.score = max(existing.score, item.score)
                for ch in item.retrieval_channels:
                    if ch not in existing.retrieval_channels:
                        existing.retrieval_channels.append(ch)

        # 1. Facts (with temporal metadata & conflict tracking)
        for fact, msg in retrieval.structured.get("fact_rows", []):
            if msg.tenant_id != tenant_id or msg.user_id != user_id:
                continue
            temp_status = "current" if fact.is_current else "superseded"
            if parsed.temporal_focus == "current" and not fact.is_current:
                score = 0.55
            elif parsed.temporal_focus in ("historical", "comparison"):
                score = 0.95
            else:
                score = 0.90 if fact.is_current else 0.72
            quote = msg.transcription_text or msg.original_text or fact.evidence
            _add(
                AssembledEvidence(
                    citation_id="",
                    source_message_id=str(msg.id),
                    external_message_id=msg.external_message_id,
                    tenant_id=msg.tenant_id,
                    user_id=msg.user_id,
                    conversation_id=msg.conversation_id,
                    sender=msg.sender,
                    message_timestamp=msg.message_timestamp,
                    message_type=msg.message_type,
                    original_language=msg.original_language,
                    memory_type="fact",
                    evidence_text=fact.value,
                    source_quote=quote,
                    confirmation_status=fact.confirmation_status,
                    temporal_status=temp_status,
                    valid_from=fact.valid_from,
                    valid_to=fact.valid_to,
                    fact_version=fact.version,
                    retrieval_channels=["structured_fact"],
                    score=score,
                )
            )
            if fact.subject != "general" and fact.predicate != "statement":
                fact_groups.setdefault((fact.subject, fact.predicate), []).append(
                    (fact.value, fact.observation_timestamp, fact.confirmation_status, fact.is_current)
                )

        # 2. Decisions
        for dec, msg in retrieval.structured.get("decision_rows", []):
            if msg.tenant_id != tenant_id or msg.user_id != user_id:
                continue
            quote = msg.transcription_text or msg.original_text or dec.evidence
            _add(
                AssembledEvidence(
                    citation_id="",
                    source_message_id=str(msg.id),
                    external_message_id=msg.external_message_id,
                    tenant_id=msg.tenant_id,
                    user_id=msg.user_id,
                    conversation_id=msg.conversation_id,
                    sender=msg.sender,
                    message_timestamp=msg.message_timestamp,
                    message_type=msg.message_type,
                    original_language=msg.original_language,
                    memory_type="decision",
                    evidence_text=dec.decision_text,
                    source_quote=quote,
                    confirmation_status=dec.status,
                    temporal_status="current" if dec.status == "approved" else "historical",
                    retrieval_channels=["structured_decision"],
                    score=0.92,
                )
            )

        # 3. Action items
        for act, msg in retrieval.structured.get("action_rows", []):
            if msg.tenant_id != tenant_id or msg.user_id != user_id:
                continue
            quote = msg.transcription_text or msg.original_text or act.evidence
            due_part = f" (due: {act.due_date.isoformat()})" if act.due_date else ""
            resp_part = f" [{act.responsible_person}]" if act.responsible_person else ""
            _add(
                AssembledEvidence(
                    citation_id="",
                    source_message_id=str(msg.id),
                    external_message_id=msg.external_message_id,
                    tenant_id=msg.tenant_id,
                    user_id=msg.user_id,
                    conversation_id=msg.conversation_id,
                    sender=msg.sender,
                    message_timestamp=msg.message_timestamp,
                    message_type=msg.message_type,
                    original_language=msg.original_language,
                    memory_type="action_item",
                    evidence_text=f"{act.task_description}{resp_part}{due_part} (status: {act.status})",
                    source_quote=quote,
                    confirmation_status=act.status,
                    temporal_status="current" if act.status == "pending" else "historical",
                    retrieval_channels=["structured_action"],
                    score=0.90,
                )
            )

        # 4. Proposals, commitments & uncertain
        for prop, msg in retrieval.structured.get("proposal_rows", []):
            if msg.tenant_id != tenant_id or msg.user_id != user_id:
                continue
            quote = msg.transcription_text or msg.original_text or prop.evidence
            _add(
                AssembledEvidence(
                    citation_id="",
                    source_message_id=str(msg.id),
                    external_message_id=msg.external_message_id,
                    tenant_id=msg.tenant_id,
                    user_id=msg.user_id,
                    conversation_id=msg.conversation_id,
                    sender=msg.sender,
                    message_timestamp=msg.message_timestamp,
                    message_type=msg.message_type,
                    original_language=msg.original_language,
                    memory_type=prop.kind,
                    evidence_text=prop.statement,
                    source_quote=quote,
                    confirmation_status=prop.kind,
                    temporal_status="observed",
                    retrieval_channels=["structured_epistemic"],
                    score=0.84,
                )
            )

        # 5. Entity-matched & lexical-matched original messages
        for ch_name, key_name, base_score in (
            ("entity_match", "entity_msgs", 0.82),
            ("lexical", "lexical_msgs", 0.80),
        ):
            for msg in retrieval.structured.get(key_name, []):
                if msg.tenant_id != tenant_id or msg.user_id != user_id:
                    continue
                body = msg.transcription_text or msg.original_text or ""
                if not body.strip():
                    continue
                _add(
                    AssembledEvidence(
                        citation_id="",
                        source_message_id=str(msg.id),
                        external_message_id=msg.external_message_id,
                        tenant_id=msg.tenant_id,
                        user_id=msg.user_id,
                        conversation_id=msg.conversation_id,
                        sender=msg.sender,
                        message_timestamp=msg.message_timestamp,
                        message_type=msg.message_type,
                        original_language=msg.original_language,
                        memory_type="message_transcript" if msg.transcription_text else "original_message",
                        evidence_text=body,
                        source_quote=body,
                        confirmation_status="stated",
                        temporal_status="observed",
                        retrieval_channels=[ch_name],
                        score=base_score,
                    )
                )

        # 6. Qdrant dense vector hits (only if PG source message still exists for this tenant/user)
        for hit in retrieval.qdrant_hits:
            try:
                mid = uuid.UUID(hit["source_message_id"])
            except (ValueError, KeyError):
                continue
            msg = retrieval.pg_messages.get(mid)
            if msg is None or msg.tenant_id != tenant_id or msg.user_id != user_id:
                continue
            quote = msg.transcription_text or msg.original_text or hit.get("text", "")
            _add(
                AssembledEvidence(
                    citation_id="",
                    source_message_id=str(msg.id),
                    external_message_id=msg.external_message_id,
                    tenant_id=msg.tenant_id,
                    user_id=msg.user_id,
                    conversation_id=msg.conversation_id,
                    sender=msg.sender,
                    message_timestamp=msg.message_timestamp,
                    message_type=msg.message_type,
                    original_language=msg.original_language,
                    memory_type=hit.get("memory_type", "original_message"),
                    evidence_text=hit.get("text", ""),
                    source_quote=quote,
                    confirmation_status="stated",
                    temporal_status="observed",
                    retrieval_channels=["dense_vector"],
                    score=float(hit.get("score", 0.0)),
                )
            )

        # Sort by combined score (multi-channel gets slight boost), then timestamp
        ranked = sorted(
            merged.values(),
            key=lambda x: (x.score + 0.05 * (len(x.retrieval_channels) - 1), x.message_timestamp.timestamp()),
            reverse=True,
        )[: self._max_items]

        for idx, item in enumerate(ranked, 1):
            item.citation_id = f"C{idx}"

        conflict_notes: list[str] = []
        for (subj, pred), vals in fact_groups.items():
            distinct_vals = {v[0] for v in vals}
            if len(distinct_vals) > 1:
                conflict_notes.append(
                    f"Multiple versions/values observed for {subj}.{pred}: {len(distinct_vals)} distinct records across timestamps."
                )

        return EvidenceBundle(
            items=ranked,
            has_conflicts=bool(conflict_notes),
            conflict_notes=conflict_notes,
            stale_outbox_pending=retrieval.stale_outbox_pending,
            warnings=list(retrieval.warnings),
        )
