"""Exercise sequential Evolution Celery tasks on the worker's persistent event loop."""
import asyncio

from qdrant_client import AsyncQdrantClient
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.database.models.memory import SourceMessage
from app.database.models.whatsapp import WhatsAppContact, WebhookEvent
from app.database.repositories.qdrant_repository import QdrantMemoryRepository
from app.services import webhook_dispatch
from app.services.evolution_message_service import EvolutionMessageService
from app.services.evolution_service import extract_evolution_messages
from app.services.memory_ingestion_service import MemoryIngestionService
from app.workers import ingestion_worker as worker
from tests.integration.e2e_support import memory_lab  # noqa: F401
from tests.integration.test_evolution_e2e import PHONE, row


async def test_sequential_celery_tasks_same_worker_process(memory_lab, monkeypatch):
    lab = memory_lab
    account = f"evo:{lab.tenant}"
    settings = lab.settings.model_copy(update={
        "evolution_instance_name": lab.tenant, "evolution_allowed_chats": PHONE, "ollama_think": False,
    })
    lab.session.add(WhatsAppContact(
        phone_number_id=account, wa_id=PHONE, tenant_id=lab.tenant, user_id=lab.user,
    ))
    await lab.session.commit()

    def run_tasks():
        async def connect():
            engine = create_async_engine(settings.database_url, hide_parameters=True)
            client = AsyncQdrantClient(url=settings.qdrant_url, check_compatibility=False, trust_env=False)
            return engine, client

        engine, client = worker.run_in_worker_loop(connect())
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        repository = QdrantMemoryRepository(client=client, settings=settings)
        loops = []

        def processor(db):
            loops.append(asyncio.get_running_loop())
            return EvolutionMessageService(
                db, settings=settings, transcription_service=object(), evo_client=object(),
                ingestion_service=MemoryIngestionService(db, settings=settings, qdrant_repo=repository),
            )

        def apply(item):
            msg, = extract_evolution_messages({
                "event": "messages.upsert", "instance": lab.tenant, "data": item,
            })
            return worker.process_evolution_event_task.apply(args=[msg.model_dump(mode="json")]).get()

        with monkeypatch.context() as patch:
            patch.setattr(webhook_dispatch, "get_sessionmaker", lambda: sessions)
            patch.setattr(worker, "get_sessionmaker", lambda: sessions)
            patch.setattr(worker, "EvolutionMessageService", processor)
            try:
                inbound = row("seq-in")
                assert apply(inbound)["direction"] == "inbound"
                assert apply(row("seq-out", outbound=True, day=2))["direction"] == "outbound"
                assert apply(inbound)["status"] == "duplicate"
                assert apply(row("seq-next", day=3))["status"] == "ingested_text"
                assert len(loops) == 3 and all(loop is loops[0] for loop in loops)
            finally:
                async def close():
                    await client.close()
                    await engine.dispose()

                worker.run_in_worker_loop(close())
                worker._shutdown_worker_loop()

    try:
        await asyncio.to_thread(run_tasks)
        sources = (await lab.session.scalars(select(SourceMessage).filter_by(
            tenant_id=lab.tenant, user_id=lab.user,
        ))).all()
        assert len(sources) == 3
    finally:
        await lab.session.rollback()
        await lab.session.execute(delete(WebhookEvent).where(WebhookEvent.phone_number_id == account))
        await lab.session.execute(delete(WhatsAppContact).where(WhatsAppContact.phone_number_id == account))
        await lab.session.commit()
