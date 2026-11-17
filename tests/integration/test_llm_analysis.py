"""Integration tests against real local Ollama (`qwen3:14b`). Skipped if unavailable."""
from datetime import date

import httpx
import pytest

from app.core.config import Settings
from app.schemas.analysis import AnalysisInput
from app.services.analysis_service import AnalysisService
from app.services.llm_service import LLMService

S = dict(
    postgres_db="d",
    postgres_user="u",
    postgres_password="p",
    ollama_model="qwen3:14b",
    ollama_timeout_seconds=180.0,
    _env_file=None,
)


def _ollama_has_qwen3_14b() -> bool:
    try:
        r = httpx.get("http://localhost:11434/api/tags", timeout=2.0)
        if r.status_code != 200:
            return False
        names = {m.get("name", "") for m in r.json().get("models", [])}
        return "qwen3:14b" in names
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _ollama_has_qwen3_14b(), reason="Ollama with qwen3:14b not available locally"
)


@pytest.mark.parametrize("think", [True, False])
async def test_real_ollama_az_analysis(think):
    settings = Settings(**S, ollama_think=think)
    svc = AnalysisService(LLMService(settings=settings), settings)
    res = await svc.analyze(
        AnalysisInput(
            message_id="int_az_1",
            sent_at=date(2026, 11, 17),
            text=(
                "Nərgiz təklif etdi ki, görüşü cümə günü keçirək, amma hələ qərar vermədik. "
                "Aysel hesabatı 24 noyabra qədər hazırlayacaq."
            ),
        )
    )
    assert res.think is think
    assert res.model == "qwen3:14b"
    assert res.source_message_id == "int_az_1"
    assert "Nərgiz" in res.people and "Aysel" in res.people
    assert res.decisions == []  # proposal must NOT be promoted to a decision
    assert any(d.iso == "2026-11-24" for d in res.dates)
    assert res.timings.llm_seconds > 0


async def test_real_ollama_ambiguous_date_and_mixed():
    settings = Settings(**S, ollama_think=True)
    svc = AnalysisService(LLMService(settings=settings), settings)
    res = await svc.analyze(
        AnalysisInput(
            message_id="int_mix_1",
            sent_at=date(2026, 11, 17),
            text="Salam Elçin, ola bilsin ödənişi gələn ay edək. Budget is 15 000 AZN, not confirmed yet.",
        )
    )
    assert "Elçin" in res.people
    assert all(d.iso is None for d in res.dates)  # "gələn ay" is ambiguous -> null
    assert res.decisions == []
