"""Exercise Evolution delivery without calling a WhatsApp account or broker."""
import asyncio
import base64
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
from fastapi import FastAPI
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.api.v1 import evolution
from app.core.config import get_settings
from app.database.models.memory import SourceMessage, VectorOutbox
from app.database.models.whatsapp import WhatsAppContact, WebhookEvent
from app.database.repositories.memory_repository import MemoryRepository
from app.schemas.historical_import import HistoryAccount, HistorySelection
from app.schemas.rag import ParsedQuery, RetrievalConfig
from app.schemas.transcription import TranscriptionStatus
from app.services import webhook_dispatch
from app.services.evolution_message_service import EvolutionMessageService
from app.services.evolution_service import EvolutionAPIClient
from app.services.historical_import import HistoricalImporter
from app.services.hybrid_retrieval_service import HybridRetrievalService
from app.services.memory_ingestion_service import MemoryIngestionService
from app.workers import ingestion_worker
from tests.integration.e2e_support import memory_lab  # noqa: F401

PHONE = "1001@s.whatsapp.net"
LID = "2001@lid"
GROUP = "3001-4001@g.us"
OWNER = "5001@s.whatsapp.net"
SECRET = "synthetic-e2e-webhook-secret"


def row(message_id, chat=PHONE, *, outbound=False, day=1, audio=False, **hints):
    key = {"id": message_id, "remoteJid": chat, "fromMe": outbound, **hints}
    message = {"audioMessage": {"ptt": True, "mimetype": "audio/ogg"}} if audio else {
        "conversation": "The synthetic Helios equipment shipment arrives Tuesday.",
    }
    return {"key": key, "messageTimestamp": int(instant(day).timestamp()), "message": message}


def instant(day):
    return datetime(2025, 4, day, tzinfo=timezone.utc)


async def test_webhook_to_live_memory_dispatch_and_retrieval(memory_lab, monkeypatch, tmp_path):
    lab = memory_lab
    inst = lab.tenant
    account = f"evo:{inst}"
    settings = lab.settings.model_copy(update={
        "evolution_instance_name": inst, "evolution_webhook_secret": SECRET,
        "evolution_allowed_chats": f"{PHONE},{GROUP}",
        "evolution_history_account": HistoryAccount(
            owner_jid=OWNER, aliases={LID: PHONE}, conversations={PHONE, GROUP},
        ),
        "evolution_api_url": "http://evolution.invalid",
        "evolution_api_key": "synthetic-mock-transport-key",
        "storage_temp_dir": str(tmp_path), "ollama_think": False,
        "dashboard_tenant_id": lab.tenant, "dashboard_user_id": lab.user, "dashboard_access_token": "synthetic",
    })
    sessions = async_sessionmaker(lab.session.bind, expire_on_commit=False)
    monkeypatch.setattr(webhook_dispatch, "get_sessionmaker", lambda: sessions)
    monkeypatch.setattr(ingestion_worker, "get_sessionmaker", lambda: sessions)
    publisher = Mock(return_value=False)
    monkeypatch.setattr(evolution, "publish_inbound", publisher)
    app = FastAPI()
    app.include_router(evolution.router)
    app.dependency_overrides[get_settings] = lambda: settings

    media = b"synthetic media fixture"
    voice_row = row("voice", GROUP, audio=True, participant="2001:5@lid", participantAlt=PHONE)
    calls = []

    async def provider(request):
        import json
        calls.append(request.url.path)
        assert request.method == "POST"
        assert request.url.path == f"/chat/getBase64FromMediaMessage/{inst}"
        assert json.loads(request.content) == {
            "message": {"key": voice_row["key"]}, "convertToMp4": False,
        }
        return httpx.Response(200, json={"base64": base64.b64encode(media).decode()})

    async def verify_audio(path):
        assert path.read_bytes() == media
        return SimpleNamespace(status=TranscriptionStatus.NO_SPEECH, transcript="")

    asr = AsyncMock(side_effect=verify_audio)
    async with (httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http,
                httpx.AsyncClient(transport=httpx.MockTransport(provider)) as media_http):
        def processor(db):
            return EvolutionMessageService(
                db, settings=settings, evo_client=EvolutionAPIClient(settings, media_http),
                transcription_service=SimpleNamespace(transcribe_file=asr),
                ingestion_service=MemoryIngestionService(db, settings=settings, qdrant_repo=lab.qdrant),
            )

        monkeypatch.setattr(ingestion_worker, "EvolutionMessageService", processor)

        async def post(*rows, instance=inst, secret=SECRET):
            return await http.post("/api/v1/webhooks/evolution", headers={"X-Evolution-Secret": secret},
                                   json={"event": "messages.upsert", "instance": instance, "data": rows})

        async def dispatch(message_id):
            event_id = await lab.session.scalar(select(WebhookEvent.id).where(
                WebhookEvent.external_message_id == f"evo:{inst}:{message_id}",
            ))
            assert event_id is not None
            return await ingestion_worker._run_dispatch(event_id)

        lab.session.add_all([
            WhatsAppContact(phone_number_id=account, wa_id=LID, tenant_id=lab.tenant, user_id=lab.user),
            WhatsAppContact(phone_number_id=account, wa_id=GROUP, tenant_id=lab.tenant, user_id=lab.user),
        ])
        await lab.session.commit()
        try:
            assert (await post(row("bad-auth"), secret="bad")).status_code == 401
            assert (await post(row("bad-instance"), instance="other")).json()["ignored_unauthorized"] == 1
            assert (await post(row("bad-lid", "7777@lid", remoteJidAlt=PHONE))).json()["ignored_unauthorized"] == 1
            primary = row("in", "2001:4@lid", day=2, remoteJidAlt=PHONE)
            alias_redelivery = row("in", PHONE, day=2, remoteJidAlt=LID)
            deliveries = await asyncio.gather(post(primary), post(alias_redelivery))
            assert sorted(response.json()["queued"] for response in deliveries) == [0, 1]
            assert sorted(response.json()["duplicates"] for response in deliveries) == [0, 1]
            assert publisher.call_count == 1
            assert any(response.json()["backends"] == ["postgresql"] for response in deliveries)

            assert (await post(row("out", outbound=True, day=3), voice_row)).json()["queued"] == 2
            assert (await dispatch("in"))[2]["status"] == "ingested_text"
            assert (await dispatch("in"))[0] == "not_claimed"
            assert (await dispatch("out"))[2]["status"] == "ingested_text"
            assert (await dispatch("voice"))[2]["status"] == "no_speech"
            asr.assert_awaited_once()
            assert len(calls) == 1 and not list(tmp_path.iterdir())

            sources = (await lab.session.scalars(select(SourceMessage).where(
                SourceMessage.tenant_id == lab.tenant, SourceMessage.user_id == lab.user,
            ).order_by(SourceMessage.message_timestamp))).all()
            assert len(sources) == 2
            assert [source.message_timestamp for source in sources] == [instant(2), instant(3)]
            assert [source.sender for source in sources] == [PHONE, OWNER]
            assert [source.source_metadata["direction"] for source in sources] == ["inbound", "outbound"]
            assert all(source.conversation_id == LID and source.analysis_payload for source in sources)
            assert all(source.source_metadata["canonical_chat_id"] == PHONE for source in sources)
            assert [source.source_metadata["provider_message_id"] for source in sources] == ["in", "out"]
            assert await lab.session.scalar(select(WhatsAppContact.last_inbound_at).where(
                WhatsAppContact.phone_number_id == account, WhatsAppContact.wa_id == LID,
            )) == instant(2)
            outbox = (await lab.session.scalars(select(VectorOutbox).where(
                VectorOutbox.tenant_id == lab.tenant, VectorOutbox.user_id == lab.user,
            ))).all()
            assert outbox and all(item.status == "synced" for item in outbox)
            assert (await lab.client.count(settings.qdrant_collection, count_filter=lab.points(), exact=True)).count > 0

            retrieval = HybridRetrievalService(lab.session, qdrant_repo=lab.qdrant, settings=settings)
            query = ParsedQuery(raw_query="Helios equipment shipment", keywords=["Helios"])
            config = RetrievalConfig(similarity_threshold=0)
            retrieved = await retrieval.retrieve(tenant_id=lab.tenant, user_id=lab.user, parsed=query,
                                                 conversation_id=LID, config=config)
            assert retrieved.qdrant_count and retrieved.postgres_count
            assert set(retrieved.pg_messages) == {source.id for source in sources}
            assert await MemoryRepository(lab.session).get_source_by_id(lab.other_tenant, lab.user, sources[0].id) is None
            excluded = await retrieval.retrieve(tenant_id=lab.other_tenant, user_id=lab.user, parsed=query,
                                                conversation_id=LID, config=config)
            assert not excluded.pg_messages and not excluded.qdrant_hits

            # A conflicting live contact cannot be silently merged after it has been queued.
            lab.session.add(WhatsAppContact(phone_number_id=account, wa_id=PHONE,
                                            tenant_id=lab.other_tenant, user_id=lab.user))
            await lab.session.commit()
            assert (await post(row("conflict"))).json()["queued"] == 1
            state, attempts, result = await dispatch("conflict")
            assert (state, attempts, result["reason"]) == ("rejected", 1, "conflicting_contact_ownership")
            assert (await dispatch("conflict"))[0] == "not_claimed"
            event = await lab.session.scalar(select(WebhookEvent).where(
                WebhookEvent.external_message_id == f"evo:{inst}:conflict",
            ))
            assert event.dispatch_payload is None and event.memory_source_id is None
            assert event.error_code == "conflicting_contact_ownership" and not event.reply_attempted

            async def variants(message_id):
                if message_id == "in":
                    return [alias_redelivery]
                return [row(message_id)]

            preview = await HistoricalImporter(settings, sessions, variants).preview(HistorySelection(
                batch_id=uuid4(), conversations={PHONE}, message_ids=["in", "conflict"],
                since=instant(1), until=instant(4),
            ))
            by_id = {item.message_id: item for item in preview.items}
            assert by_id["in"].reason == "already_present" and by_id["in"].source_id == sources[0].id
            assert by_id["conflict"].status == "quarantined"
        finally:
            await lab.session.rollback()
            await lab.session.execute(delete(WebhookEvent).where(WebhookEvent.phone_number_id == account))
            await lab.session.execute(delete(WhatsAppContact).where(WhatsAppContact.phone_number_id == account))
            await lab.session.commit()
