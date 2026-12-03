"""Regression cases for generic project references and date provenance."""
from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.core.config import Settings
from app.schemas.analysis import AnalysisInput, LLMExtractionPayload, RawLLMResponse
from app.services.analysis_service import AnalysisService


@pytest.mark.parametrize(("source", "name", "first", "generic", "third"), [
    ("Kamera layihəsinin büdcəsi 20 000 manatdır. Murad texniki hissəyə cavabdehdir. Layihə dekabrın 15-də başlayacaq.",
     "Kamera layihəsi", "Kamera layihəsinin büdcəsi 20 000 manatdır", "Layihə", "Layihə dekabrın 15-də başlayacaq"),
    ("The Camera project budget is 20000. The project starts December 15.",
     "Camera project", "The Camera project budget is 20000", "project", "The project starts December 15"),
    ("Проект Камера имеет бюджет 20000. Проект начинается 15 декабря.",
     "Проект Камера", "Проект Камера имеет бюджет 20000", "Проект", "Проект начинается 15 декабря"),
])
async def test_resolve_clear_project_reference(source, name, first, generic, third):
    response = LLMExtractionPayload(
        summary=source, language="unknown", intent=None, topics=[], people=[], organizations=[], locations=[],
        dates=[], action_items=[], decisions=[], proposals=[], commitments=[], uncertain=[],
        facts=[{"text": first, "evidence": first, "entity_name": name, "entity_type": "project"},
               {"text": third, "evidence": third, "entity_name": generic, "entity_type": "project"}],
    )
    llm = SimpleNamespace(generate_structured=AsyncMock(return_value=(
        response, RawLLMResponse(content="{}", model="mock"), 1)))
    result = await AnalysisService(llm, Settings(postgres_db="d", postgres_user="u", postgres_password="p",
                                                 _env_file=None)).analyze(
        AnalysisInput(text=source, sent_at=date(2026, 11, 20)))
    assert result.facts[1].entity_name == name
    assert result.facts[1].evidence == third


@pytest.mark.parametrize(("source", "name", "first", "generic", "third"), [
    ("Kamera layihəsinin büdcəsi 20-dir. Alpha layihəsinin büdcəsi 30-dur. Layihə başlayır.",
     "Kamera layihəsi", "Kamera layihəsinin büdcəsi 20-dir", "Layihə", "Layihə başlayır"),
    ("The Camera project costs 20. The Alpha project costs 30. The project starts.",
     "Camera project", "The Camera project costs 20", "project", "The project starts"),
    ("Проект Камера стоит 20. Проект Альфа стоит 30. Проект начинается.",
     "Проект Камера", "Проект Камера стоит 20", "Проект", "Проект начинается"),
])
async def test_ambiguous_generic_project_is_not_assigned(source, name, first, generic, third):
    response = LLMExtractionPayload(
        summary=source, language="unknown", intent=None, topics=[], people=[], organizations=[], locations=[],
        dates=[], action_items=[], decisions=[], proposals=[], commitments=[], uncertain=[],
        facts=[{"text": first, "evidence": first, "entity_name": name, "entity_type": "project"},
               {"text": third, "evidence": third, "entity_name": generic, "entity_type": "project"}],
    )
    llm = SimpleNamespace(generate_structured=AsyncMock(return_value=(
        response, RawLLMResponse(content="{}", model="mock"), 1)))
    result = await AnalysisService(llm, Settings(postgres_db="d", postgres_user="u", postgres_password="p",
                                                 _env_file=None)).analyze(
        AnalysisInput(text=source, sent_at=date(2026, 11, 20)))
    assert result.facts[1].entity_name is None
    assert result.facts[1].evidence == third


@pytest.mark.parametrize(("evidence", "iso", "expected"), [
    ("dekabrın 15-də", "2026-12-15", "inferred"),
    ("15 December 2026", "2026-12-15", "explicit"),
    ("15 декабря 2026 года", "2026-12-15", "explicit"),
    ("15 December 2025", "2026-12-15", "unknown"),
    ("next month", None, "unknown"),
])
async def test_date_year_provenance(evidence, iso, expected):
    response = LLMExtractionPayload(
        summary=evidence, language="unknown", intent=None, topics=[], people=[], organizations=[], locations=[],
        dates=[{"text": evidence, "evidence": evidence, "iso": iso}],
        action_items=[], decisions=[], proposals=[], commitments=[], uncertain=[], facts=[],
    )
    llm = SimpleNamespace(generate_structured=AsyncMock(return_value=(
        response, RawLLMResponse(content="{}", model="mock"), 1)))
    result = await AnalysisService(llm, Settings(postgres_db="d", postgres_user="u", postgres_password="p",
                                                 _env_file=None)).analyze(
        AnalysisInput(text=evidence, sent_at=date(2026, 11, 20)))
    assert result.dates[0].year_source == expected


def test_resolution_requires_generic_reference_in_evidence():
    from app.schemas.analysis import FactExtraction
    from app.services.project_reference import resolve_project_reference

    source = "Kamera layihəsinin büdcəsi 20 manatdır. Muradın maaşı 25 manatdır."
    facts = [FactExtraction(text="Kamera layihəsinin büdcəsi 20 manatdır",
                            evidence="Kamera layihəsinin büdcəsi 20 manatdır",
                            entity_name="Kamera layihəsi", entity_type="project")]
    assert resolve_project_reference(source, "Muradın maaşı 25 manatdır", facts) is None


def test_legacy_date_provenance_defaults_to_unknown():
    from app.schemas.analysis import DateReference
    legacy = DateReference.model_validate({"text": "December 15", "iso": "2026-12-15", "evidence": "December 15"})
    assert legacy.year_source == "unknown"



@pytest.mark.parametrize("source", [
    "Kamera layihəsinin büdcəsi 20 manatdır. Yeni layihə müzakirə olundu. Layihə başlayır.",
    "The Camera project budget is 20. A new project was discussed. The project starts.",
    "Проект Камера бюджет 20. Новый проект обсуждали. Проект начинается.",
])
def test_other_project_without_name_is_ambiguous(source):
    from app.schemas.analysis import FactExtraction
    from app.services.project_reference import resolve_project_reference

    first, _, last = source.split(". ")[:3]
    names = ["Kamera layihəsi", "Camera project", "Проект Камера"]
    name = next(name for name in names if name.casefold().split()[0] in first.casefold())
    facts = [FactExtraction(text=first, evidence=first, entity_name=name, entity_type="project")]
    assert resolve_project_reference(source, last.rstrip("."), facts) is None



def test_lowercase_second_azerbaijani_project_is_ambiguous():
    from app.schemas.analysis import FactExtraction
    from app.services.project_reference import resolve_project_reference

    first = "Kamera layihəsinin büdcəsi 20 manatdır"
    source = first + ". alpha layihəsinin büdcəsi 30 manatdır. Layihə başlayır."
    facts = [FactExtraction(text=first, evidence=first, entity_name="Kamera layihəsi", entity_type="project")]
    assert resolve_project_reference(source, "Layihə başlayır", facts) is None
