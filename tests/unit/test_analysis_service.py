import json
from datetime import date

from fastapi.testclient import TestClient

from app.api.v1 import analysis as api_analysis
from app.core.config import Settings
from app.core.exceptions import LLMTimeoutError, LLMUnavailableError
from app.main import app
from app.schemas.analysis import AnalysisInput, RawLLMResponse
from app.schemas.transcription import (
    AudioInfo,
    LanguageDetection,
    TranscriptionResult,
    TranscriptionStatus,
    TranscriptionTimings,
)
from app.services.analysis_service import AnalysisService
from app.services.llm_service import LLMService
from tests.unit.test_llm_service import FakeLLMAdapter

S = dict(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None)


async def test_grounding_drops_unverified_and_keeps_az_inflected():
    payload = {
        "summary": "Rəşadla Bakıda müqavilə razılaşdırıldı.",
        "language": "az",
        "intent": "agreement",
        "topics": ["müqavilə"],
        "people": ["Rəşad", "Uydurma Şəxs"],
        "organizations": ["Olmayan Şirkət"],
        "locations": ["Bakı"],
        "dates": [
            {"text": "1 dekabr", "iso": "2026-12-01", "evidence": "1 dekabr"},
            {"text": "sabah", "iso": "2026-11-18", "evidence": "mətndə yoxdur"},
        ],
        "action_items": [],
        "decisions": [
            {"text": "Müqavilə imzalanacaq", "evidence": "Müqaviləni imzalamağa razılaşdıq"},
            {"text": "Uydurma qərar", "evidence": "bu cümlə yoxdur"},
        ],
        "proposals": [
            {"text": "Görüş təklifi", "evidence": "Bəlkə görüşək"}  # not in text -> dropped
        ],
        "commitments": [
            {"statement": "Sənədi göndərəcək", "committer": "Rəşad", "due_iso": None, "evidence": "Rəşadla görüşdük"}
        ],
        "uncertain": [],
        "facts": [
            {"text": "Uydurma büdcə", "evidence": "50000 manat"}  # not in text -> dropped
        ],
    }
    adapter = FakeLLMAdapter([
        RawLLMResponse(content=json.dumps(payload), model="qwen3:14b", eval_count=100, eval_seconds=2.0)
    ])
    svc = AnalysisService(LLMService(adapter, Settings(**S)), Settings(**S))
    res = await svc.analyze(
        AnalysisInput(
            message_id="msg_100",
            sent_at=date(2026, 11, 17),
            text="Dünən Bakıda Rəşadla görüşdük. Müqaviləni imzalamağa razılaşdıq, imza tarixi 1 dekabr olacaq.",
        )
    )
    assert res.people == ["Rəşad"]
    assert res.organizations == []
    assert res.locations == ["Bakı"]
    assert len(res.dates) == 1 and res.dates[0].source_message_id == "msg_100"
    assert len(res.decisions) == 1 and res.decisions[0].grounded is True
    assert res.proposals == []
    assert res.facts == []
    assert res.ungrounded_items_dropped == 6
    assert "ungrounded_items_dropped" in res.warnings


def _full_payload(summary="OK", language="en", people=None):
    return json.dumps({
        "summary": summary,
        "language": language,
        "intent": None,
        "topics": [],
        "people": people or [],
        "organizations": [],
        "locations": [],
        "dates": [],
        "action_items": [],
        "decisions": [],
        "proposals": [],
        "commitments": [],
        "uncertain": [],
        "facts": [],
    })


async def test_analyze_transcription_preserves_language():
    adapter = FakeLLMAdapter([
        RawLLMResponse(
            content=_full_payload("Görüş istənilib.", "az", ["Nərgiz"]),
            model="qwen3:14b",
        )
    ])
    svc = AnalysisService(LLMService(adapter, Settings(**S)), Settings(**S))
    tr = TranscriptionResult(
        status=TranscriptionStatus.OK,
        language="az",
        language_probability=0.98,
        language_detection=LanguageDetection(language="az", detected_code="az", probability=0.98, supported=True),
        transcript="Nərgiz sabah görüşmək istəyir.",
        segments=[],
        model="whisper-large-v3-turbo",
        duration=4.0,
        low_confidence=False,
        audio=AudioInfo(format_name="ogg", codec="opus", duration=4.0, sample_rate=16000, channels=1, size_bytes=1000),
        timings=TranscriptionTimings(preprocess_seconds=0.1, asr_seconds=0.5, total_seconds=0.6, rtf=0.125),
    )
    res = await svc.analyze_transcription(tr, message_id="m_voice_1", sent_at=date(2026, 11, 17))
    assert res.source_message_id == "m_voice_1"
    assert res.language == "az"
    assert res.people == ["Nərgiz"]


def test_analysis_api_endpoints():
    adapter = FakeLLMAdapter([
        RawLLMResponse(content=_full_payload("OK", "en"), model="qwen3:14b")
    ])
    svc = AnalysisService(LLMService(adapter, Settings(**S)), Settings(**S))
    app.dependency_overrides[api_analysis.get_analysis_service] = lambda: svc
    try:
        r = TestClient(app).post("/api/v1/analysis", json={"text": "Hello team", "sent_at": "2026-11-17"})
        assert r.status_code == 200 and r.json()["summary"] == "OK"
    finally:
        app.dependency_overrides.clear()


def test_analysis_api_error_mapping():
    for exc, code in [(LLMUnavailableError("down"), 503), (LLMTimeoutError("slow"), 504)]:
        adapter = FakeLLMAdapter([exc])
        svc = AnalysisService(LLMService(adapter, Settings(**S, ollama_max_retries=0)), Settings(**S))
        app.dependency_overrides[api_analysis.get_analysis_service] = lambda s=svc: s
        try:
            r = TestClient(app).post("/api/v1/analysis", json={"text": "test"})
            assert r.status_code == code
        finally:
            app.dependency_overrides.clear()
