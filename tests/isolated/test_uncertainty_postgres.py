"""Uncertain analysis must not replace an entity's confirmed temporal fact."""
from datetime import datetime, timezone

import pytest
from sqlalchemy import select

from app.database.models.memory import FactRecord, SourceMessage
from app.database.repositories.memory_repository import MemoryRepository
from app.schemas.memory import MemoryIngestionRequest
from tests.isolated.test_webhook_postgres import sessions  # noqa: F401
from tests.unit.test_analysis_uncertainty import analyze, fact


@pytest.mark.parametrize("precomputed", [False, True])
async def test_unconfirmed_budget_does_not_supersede_confirmed_history(sessions, precomputed):
    confirmed = "Kamera layihəsinin büdcəsi 20 000 manatdır."
    uncertain = "Deyəsən, Kamera layihəsinin büdcəsi 30 000 manatdır."
    prior_analysis = await analyze(confirmed, [fact(confirmed.rstrip("."))])
    uncertain_analysis = await analyze(
        uncertain, [fact("Kamera layihəsinin büdcəsi 30 000 manatdır")],
        summary="Kamera layihəsinin büdcəsi 30 000 manatdır",
    )
    assert uncertain_analysis.facts[0].confirmation_status == "unconfirmed"
    if precomputed:
        stripped = "Kamera layihəsinin büdcəsi 30 000 manatdır"
        raw_fact = uncertain_analysis.facts[0].model_copy(update={
            "text": stripped, "evidence": stripped, "confirmation_status": "stated",
        })
        uncertain_analysis = uncertain_analysis.model_copy(update={
            "facts": [raw_fact], "uncertain": [], "summary": stripped,
        })

    async with sessions() as session:
        for day, external, source, analysis in [
            (20, "prior", confirmed, prior_analysis),
            (21, "uncertain", uncertain, uncertain_analysis),
        ]:
            req = MemoryIngestionRequest(
                external_message_id=external, conversation_id="chat", sender="sender", text=source,
                message_timestamp=datetime(2026, 11, day, tzinfo=timezone.utc),
            )
            _, counts, _ = await MemoryRepository(session).persist_extraction(
                tenant_id="tenant", user_id="user", req=req, analysis=analysis,
                original_text=source, transcription_text=None,
            )
            assert counts["facts_superseded"] == 0
            await session.commit()

        records = (await session.scalars(select(FactRecord).order_by(FactRecord.observation_timestamp))).all()
        assert len(records) == 2
        confirmed_fact, uncertain_fact = records
        assert confirmed_fact.subject_entity_id == uncertain_fact.subject_entity_id
        assert confirmed_fact.confirmation_status == "stated"
        assert confirmed_fact.is_current and confirmed_fact.superseded_by_id is None
        assert confirmed_fact.valid_to is None and confirmed_fact.version == 1
        assert uncertain_fact.confirmation_status == "unconfirmed"
        assert uncertain_fact.evidence == uncertain
        stored = await session.scalar(select(SourceMessage).where(SourceMessage.external_message_id == "uncertain"))
        assert stored.original_text == uncertain
        assert stored.analysis_payload["facts"][0]["confirmation_status"] == "unconfirmed"
        assert stored.analysis_payload["summary"] == uncertain
