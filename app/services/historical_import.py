"""Bounded, resumable Evolution import using the regular webhook and memory pipeline."""
import asyncio
import hashlib
import json
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.exceptions import AudioError, EvolutionMediaError
from app.database.models.memory import SourceMessage
from app.database.repositories.historical_import_repository import HistoricalImportRepository
from app.database.repositories.webhook_repository import (
    HistoricalWebhookConflict, claim_webhook, finish_webhook, lock_for_memory_write,
)
from app.schemas.evolution import NormalizedEvolutionMessage
from app.schemas.historical_import import HistoryItem, HistoryReport, HistorySelection, ProviderRecord
from app.services.evolution_message_service import EvolutionMessageService
from app.services.evolution_service import decode_voice_media, extract_evolution_messages, _unwrap_message
from app.services.historical_identity import HistoricalIngestion, HistoryIdentity, HistoryOwnership, HistoryQuarantine

_TERMINAL = {"imported", "duplicate", "quarantined", "no_speech"}


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Candidate:
    item: HistoryItem
    message: NormalizedEvolutionMessage | None = None
    identity: HistoryIdentity | None = None
    fingerprint: str | None = None


class HistoricalImporter:
    """Fetch a reviewed selection, then checkpoint each ID independently."""

    def __init__(
        self, settings: Settings, sessions: async_sessionmaker[AsyncSession],
        fetch_variants: Callable[[str], Awaitable[list[dict] | None]],
        processor: Callable[[AsyncSession], EvolutionMessageService] | None = None,
    ):
        self.ownership = HistoryOwnership(settings)
        self.sessions = sessions
        self.settings = settings
        self.fetch_variants = fetch_variants
        self.processor = processor or (lambda session: EvolutionMessageService(session, settings=settings))

    def _repo(self, session: AsyncSession) -> HistoricalImportRepository:
        return HistoricalImportRepository(session, self.ownership.tenant, self.ownership.user)

    def _candidate(self, selection: HistorySelection, message_id: str, rows: list[dict] | None) -> Candidate:
        try:
            if rows is None:
                raise HistoryQuarantine("provider_result_incomplete")
            if not rows:
                raise HistoryQuarantine("provider_message_missing")
            variants = [self._normalize(selection, message_id, row) for row in rows]
            first = variants[0]
            if any(other.fingerprint != first.fingerprint for other in variants[1:]):
                raise HistoryQuarantine("conflicting_provider_records")
            return first
        except HistoryQuarantine as exc:
            reason = str(exc)
        except (ValidationError, OverflowError, OSError, ValueError):
            reason = "invalid_provider_record"
        return Candidate(HistoryItem(message_id=message_id, status="quarantined", reason=reason))

    def _normalize(self, selection: HistorySelection, message_id: str, raw: dict) -> Candidate:
        row = ProviderRecord.model_validate(raw)
        if row.key.id != message_id:
            raise HistoryQuarantine("provider_id_mismatch")
        if row.key.remoteJid not in selection.conversations:
            raise HistoryQuarantine("variant_outside_selected_conversations")
        identity = self.ownership.resolve(row.key, row.participant)
        if any(str(status).upper() in {"DELETED", "REVOKED"} for status in
               [row.status, *(item.get("status") for item in row.MessageUpdate)]):
            raise HistoryQuarantine("provider_deleted")
        timestamp = datetime.fromtimestamp(row.messageTimestamp, tz=timezone.utc)
        if not selection.since <= timestamp < selection.until:
            raise HistoryQuarantine("variant_outside_date_range")
        parsed = extract_evolution_messages({
            "event": "messages.upsert", "instance": self.ownership.instance, "data": raw,
        })
        if len(parsed) != 1:
            raise HistoryQuarantine("unsupported_message_type")
        msg = parsed[0]
        content = _unwrap_message(row.message)
        if msg.message_type == "text":
            # The live parser trims text; historical import retains the source verbatim.
            msg.text = content.get("conversation")
            if msg.text is None:
                msg.text = content["extendedTextMessage"]["text"]
        media_status = None
        if msg.message_type != "text":
            media_status = "missing"
            if msg.media_base64:
                try:
                    decode_voice_media(msg.media_base64, self.settings.max_audio_bytes)
                    media_status = "available"
                except (AudioError, EvolutionMediaError):
                    msg.media_base64 = None
        return Candidate(
            HistoryItem(message_id=message_id, status="candidate", reason="eligible",
                        conversation_id=identity.conversation_id, message_timestamp=timestamp,
                        direction=msg.direction, message_type=msg.message_type, media_status=media_status,
                        sender_resolution="known" if identity.sender_jid else "unresolved",
                        audio_metadata_present=(bool(content.get("audioMessage")) if media_status else None)),
            msg, identity, _digest({
                "conversation": identity.conversation_id, "sender": identity.sender_jid,
                "unresolved": identity.unresolved_sender, "timestamp": row.messageTimestamp,
                "outgoing": row.key.fromMe, "message": row.message, "inline_media": msg.media_base64,
            }),
        )

    async def _plan(self, selection: HistorySelection) -> tuple[list[Candidate], str]:
        if not (selection.conversations <= self.ownership.account.conversations
                and selection.conversations <= set(self.settings.evolution_allowed_chat_list)):
            raise ValueError("selection_not_granted")
        candidates = []
        signatures = {}
        for message_id in sorted(selection.message_ids):
            if len(self._external_id(message_id)) > 128:
                raise ValueError("provider_message_id_too_long")
            rows = await self.fetch_variants(message_id)
            candidates.append(self._candidate(selection, message_id, rows))
            # Bind approval to the selected record variants, independent of API row order.
            signatures[message_id] = None if rows is None else sorted({
                _digest({k: v for k, v in row.items() if k != "MessageUpdate"}) for row in rows
            })
        approval = _digest({
            "version": 1, "selection": {
                **selection.model_dump(mode="json"), "conversations": sorted(selection.conversations),
                "message_ids": sorted(selection.message_ids),
            },
            "account": {**self.ownership.account.model_dump(mode="json"),
                        "conversations": sorted(self.ownership.account.conversations)},
            "scope": [self.ownership.instance, self.ownership.tenant, self.ownership.user],
            "rows": signatures,
        })
        candidates.sort(key=lambda entry: (
            entry.item.message_timestamp or datetime.max.replace(tzinfo=timezone.utc), entry.item.message_id,
        ))
        return candidates, approval

    def _external_id(self, message_id: str) -> str:
        return f"evo:{self.ownership.instance}:{message_id}"

    @staticmethod
    def _result(item: HistoryItem, status: str, reason: str, **extra: object) -> HistoryItem:
        return HistoryItem.model_validate({**item.model_dump(), "status": status, "reason": reason, **extra})

    @staticmethod
    def _matches(existing: SourceMessage, candidate: Candidate) -> bool:
        msg = candidate.message
        assert msg is not None
        metadata = existing.source_metadata
        if metadata.get("provider_fingerprint"):
            return metadata["provider_fingerprint"] == candidate.fingerprint
        identity = candidate.identity
        if identity is not None and metadata.get("canonical_chat_id"):
            same_route = metadata["canonical_chat_id"] == identity.conversation_id
            same_sender = (
                metadata.get("sender_jid") == identity.sender_jid
                and metadata.get("unresolved_sender_id") == identity.unresolved_sender
            )
        else:
            same_route = existing.conversation_id in {msg.chat_id, candidate.item.conversation_id}
            same_sender = metadata.get("participant") == msg.participant
        return (
            same_route
            and existing.message_timestamp == msg.message_timestamp
            and existing.message_type == msg.message_type
            and metadata.get("direction") == msg.direction
            and same_sender
            and msg.message_type == "text"
            and existing.original_text == msg.text.strip()
        )

    async def _existing(
        self, repo: HistoricalImportRepository, candidate: Candidate, *, owns_claim: bool = False,
    ) -> HistoryItem | None:
        item = candidate.item
        if candidate.message is None:
            return item
        external_id = self._external_id(item.message_id)
        existing = await repo.source(external_id)
        if await repo.deleted(external_id):
            return self._result(item, "quarantined", "previously_deleted")
        if existing is not None:
            if not self._matches(existing, candidate):
                return self._result(item, "quarantined", "existing_source_conflict")
            return self._result(item, "duplicate", "already_present", source_id=existing.id)
        if await repo.previously_used(external_id):
            return self._result(item, "quarantined", "provider_id_already_reserved")
        if await repo.has_unidentified_deletions(
            f"evo:{self.ownership.instance}", f"{self.settings.evolution_tenant_id}:{self.ownership.instance}",
        ):
            return self._result(item, "quarantined", "unidentified_legacy_deletion")
        event = await repo.event(external_id)
        if event is not None and not owns_claim:
            if event.memory_source_id:
                return self._result(item, "quarantined", "previously_consumed_provider_id")
            if event.status in {"completed", "exhausted", "rejected"}:
                return self._result(item, "quarantined", "prior_event_without_source")
            if event.provider != "history" or (
                event.status == "processing" and event.wa_id != candidate.message.chat_id
            ):
                return self._result(item, "failed", "live_event_owns_provider_id")
        return None

    def _report(self, batch_id: UUID, approval: str, items: list[HistoryItem], total: int) -> HistoryReport:
        counts = dict.fromkeys((*sorted(_TERMINAL), "candidate", "failed", "media_unavailable",
                                "vector_pending", "unprocessed"), 0)
        counts.update(Counter(item.status for item in items))
        counts["unprocessed"] = total - len(items)
        return HistoryReport(batch_id=batch_id, approval_digest=approval, counts=counts, items=items)

    async def preview(self, selection: HistorySelection) -> HistoryReport:
        """Dry-run in a PostgreSQL read-only transaction; media checks use stored bytes."""
        candidates, approval = await self._plan(selection)
        async with self.sessions() as session:
            await session.execute(text("SET TRANSACTION READ ONLY"))
            repo = self._repo(session)
            items = []
            for candidate in candidates:
                item = await self._existing(repo, candidate) or candidate.item
                if item.status == "candidate" and item.media_status == "missing":
                    item = self._result(item, "media_unavailable", "no_valid_stored_audio")
                items.append(item)
        return self._report(selection.batch_id, approval, items, len(candidates))

    async def status(self, batch_id: UUID) -> HistoryReport:
        async with self.sessions() as session:
            repo = self._repo(session)
            batch = await repo.batch(batch_id)
            if batch is None:
                raise ValueError("batch_not_found")
            items = []
            for item in (await repo.items(batch_id)).values():
                if item.source_id is not None:
                    source = await repo.source(self._external_id(item.message_id))
                    if source is None or source.id != item.source_id:
                        item = self._result(item, "quarantined", "source_no_longer_exists", source_id=None)
                    else:
                        item = item.model_copy(update={
                            "conversation_id": source.conversation_id,
                            "message_timestamp": source.message_timestamp,
                            "direction": source.source_metadata.get("direction"),
                            "sender_resolution": (
                                "known" if source.source_metadata.get("sender_jid") else "unresolved"
                            ) if source.source_metadata.get("historical_import") else None,
                        })
                        if item.status == "vector_pending" and source.processing_status == "completed":
                            item = self._result(item, "imported", "source_and_vectors_verified")
                items.append(item)
            return self._report(batch_id, batch.approval_digest, items, batch.selected_count)

    async def apply(
        self, selection: HistorySelection, approval: str,
        progress: Callable[[int, int, HistoryItem], None] | None = None,
    ) -> HistoryReport:
        candidates, digest = await self._plan(selection)
        if approval != digest:
            raise ValueError("preview_digest_mismatch")
        batch_id = selection.batch_id
        async with self.sessions() as lock_session, self.sessions() as session:
            await self._repo(lock_session).lock_batch(batch_id)
            repo = self._repo(session)
            await repo.start(batch_id, digest, len(candidates))
            previous = await repo.items(batch_id)
            for index, candidate in enumerate(candidates, 1):
                old = previous.get(candidate.item.message_id)
                if old is not None and old.status in _TERMINAL:
                    result = old
                else:
                    if old is None and candidate.message is not None:
                        await repo.save(batch_id, candidate.item)
                    result = await self._apply_item(repo, batch_id, candidate)
                    await repo.save(batch_id, result)
                if progress is not None:
                    progress(index, len(candidates), result)
        return await self.status(batch_id)

    async def _apply_item(
        self, repo: HistoricalImportRepository, batch_id: UUID, candidate: Candidate,
    ) -> HistoryItem:
        item, msg = candidate.item, candidate.message
        existing = await self._existing(repo, candidate)
        external_id = self._external_id(item.message_id)
        if existing is not None:
            # A prior attempt may have committed memory before its checkpoint.
            if existing.status == "duplicate":
                source = await repo.source(external_id)
                if source and source.source_metadata.get("historical_batch_id") == str(batch_id):
                    return await self._finish_source(repo, item, external_id, recover=True)
            return existing
        assert msg is not None and candidate.identity is not None and candidate.fingerprint is not None
        if item.media_status == "missing":
            return self._result(item, "media_unavailable", "no_valid_stored_audio")
        claim = await claim_webhook(
            repo.session, external_message_id=external_id, phone_number_id=f"evo:{msg.instance}",
            wa_id=msg.chat_id, message_type=msg.message_type, provider="history",
        )
        await repo.session.commit()
        if claim is None:
            return await self._existing(repo, candidate) or self._result(item, "failed", "provider_claim_busy")
        try:
            # Recheck after the shared claim, including legacy ID reservations.
            blocked = await self._existing(repo, candidate, owns_claim=True)
            if blocked is not None:
                await finish_webhook(repo.session, claim, "failed", "history_blocked")
                await repo.session.commit()
                return blocked
            outcome = await self.processor(repo.session).process_message(
                msg, claim=claim, historical=HistoricalIngestion(
                    self.ownership.tenant, self.ownership.user, candidate.identity, candidate.fingerprint, batch_id,
                ),
            )
            if outcome["status"] not in {"ingested_text", "ingested_voice", "no_speech"}:
                raise RuntimeError("historical_ingestion_incomplete")
            if outcome["status"] == "no_speech" and await lock_for_memory_write(repo.session, claim) is not None:
                # Leave a concurrently staged delivery available to the live worker.
                await finish_webhook(repo.session, claim, "failed", "live_delivery_staged")
                await repo.session.commit()
                return self._result(item, "failed", "live_event_owns_provider_id", media_status="processed")
            if not await finish_webhook(repo.session, claim, "completed"):
                raise RuntimeError("historical_claim_lost")
            await repo.session.commit()
            if outcome["status"] == "no_speech":
                return self._result(item, "no_speech", "audio_processed_without_speech", media_status="processed")
            return await self._finish_source(repo, item, external_id)
        except (Exception, asyncio.CancelledError) as exc:
            await repo.session.rollback()
            try:
                await finish_webhook(repo.session, claim, "failed", "history_processing_failed")
                await repo.session.commit()
            except Exception:
                await repo.session.rollback()
            if isinstance(exc, asyncio.CancelledError):
                raise
            if isinstance(exc, HistoricalWebhookConflict):
                return self._result(item, "quarantined", "conflicting_live_webhook")
            source = await repo.source(external_id)
            if source is not None and self._matches(source, candidate):
                return await self._finish_source(repo, item, external_id)
            return self._result(item, "failed", type(exc).__name__)

    async def _finish_source(
        self, repo: HistoricalImportRepository, item: HistoryItem, external_id: str, *, recover: bool = False,
    ) -> HistoryItem:
        source = await repo.source(external_id)
        if source is None:
            return self._result(item, "quarantined", "source_no_longer_exists")
        source_id = source.id
        if recover and source.processing_status != "completed":
            await self.processor(repo.session).retry_vectors(self.ownership.tenant, self.ownership.user, source_id)
            source = await repo.source(external_id)
            if source is None or source.id != source_id:
                return self._result(item, "quarantined", "source_no_longer_exists")
        completed = source.processing_status == "completed"
        return self._result(item, "imported" if completed else "vector_pending",
                            "source_and_vectors_verified" if completed else "outbox_retry_required",
                            source_id=source.id, media_status=source.source_metadata.get("media_status"))
