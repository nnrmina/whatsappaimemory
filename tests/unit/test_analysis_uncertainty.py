"""Regressions for uncertainty omitted or duplicated by a local model."""
import json
from datetime import date

import pytest

from app.core.config import Settings
from app.schemas.analysis import AnalysisInput, RawLLMResponse
from app.services.analysis_service import AnalysisService
from app.services.llm_service import LLMService
from tests.unit.test_llm_service import FakeLLMAdapter

SETTINGS = Settings(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None)


async def analyze(source, facts, *, uncertain=None, summary=None):
    payload = {
        "summary": summary or source, "language": "az", "intent": None, "topics": [],
        "people": [], "organizations": [], "locations": [], "dates": [], "action_items": [],
        "decisions": [], "proposals": [], "commitments": [], "uncertain": uncertain or [],
        "facts": facts,
    }
    adapter = FakeLLMAdapter([RawLLMResponse(content=json.dumps(payload), model="mock")])
    service = AnalysisService(LLMService(adapter, SETTINGS), SETTINGS)
    return await service.analyze(AnalysisInput(text=source, sent_at=date(2026, 11, 20), think=False))


def fact(text, entity="Kamera layihəsi"):
    return {"text": text, "evidence": text, "entity_name": entity, "entity_type": "project"}


async def test_source_qualifier_survives_omission_from_all_model_fields():
    source = "Deyəsən, Kamera layihəsinin büdcəsi 30 000 manatdır."
    truncated = "Kamera layihəsinin büdcəsi 30 000 manatdır"
    result = await analyze(source, [fact(truncated)], summary=truncated)
    assert result.facts[0].confirmation_status == "unconfirmed"
    assert result.facts[0].evidence == source
    assert result.facts[0].text == source
    assert result.summary == source
    assert result.uncertain[0].evidence == source


async def test_duplicate_uncertain_and_fact_is_unconfirmed():
    source = "Kamera layihəsinin büdcəsi 25 000 manat ola bilər."
    evidence = source.rstrip(".")
    result = await analyze(source, [fact(evidence)], uncertain=[{"text": evidence, "evidence": evidence}])
    assert result.facts[0].confirmation_status == "unconfirmed"
    assert "ola bilər" in result.facts[0].evidence
    assert "ola bilər" in result.summary


async def test_uncertainty_is_scoped_to_each_source_sentence():
    source = ("Kamera layihəsinin büdcəsi 20 000 manatdır. "
              "Deyəsən, WhatsApp layihəsinin büdcəsi 35 000 manatdır.")
    camera = "Kamera layihəsinin büdcəsi 20 000 manatdır"
    whatsapp = "WhatsApp layihəsinin büdcəsi 35 000 manatdır"
    result = await analyze(source, [fact(camera), fact(whatsapp, "WhatsApp layihəsi")],
                           summary="Kamera və WhatsApp layihələrinin büdcələri 20 000 və 35 000 manatdır.")
    assert [item.confirmation_status for item in result.facts] == ["stated", "unconfirmed"]
    assert result.facts[0].evidence == camera
    assert result.facts[1].evidence == "Deyəsən, WhatsApp layihəsinin büdcəsi 35 000 manatdır."
    assert result.summary == source


@pytest.mark.parametrize(("source", "evidence"), [
    ("Maybe the Camera project budget is 30 dollars.", "the Camera project budget is 30 dollars"),
    ("Возможно, бюджет проекта Камера составляет 30 рублей.", "бюджет проекта Камера составляет 30 рублей"),
])
async def test_multilingual_uncertainty(source, evidence):
    result = await analyze(source, [{"text": evidence, "evidence": evidence,
                                    "entity_name": None, "entity_type": None}], summary=evidence)
    assert result.facts[0].confirmation_status == "unconfirmed"
    assert result.facts[0].evidence == source
    assert result.summary == source
