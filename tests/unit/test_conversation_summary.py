"""Unit tests for chunked conversation summarization and Redis job manager."""
from datetime import datetime, timezone
import json
from types import SimpleNamespace
import uuid

from app.core.config import Settings
from app.core.exceptions import LLMTimeoutError
from app.schemas.dashboard import SummaryRequest
from app.services.conversation_summary_service import ConversationSummarizer
from app.services.summary_jobs import SummaryJobManager


def _msg(idx: int, text: str, outgoing: bool = False):
    return SimpleNamespace(
        id=uuid.UUID(int=idx),
        conversation_id="c1",
        sender="994550000000@s.whatsapp.net",
        message_type="text",
        original_text=text,
        transcription_text=None,
        message_timestamp=datetime(2026, 11, 19, 10, idx % 60, tzinfo=timezone.utc),
        source_metadata={"direction": "outbound" if outgoing else "inbound", "from_me": outgoing},
    )


def verified_review(prompt, schema):
    data = json.loads(prompt)
    sources = {item["citation_id"]: item for item in data["sources"]}
    verdicts = []
    for claim in data["claims"]:
        cid = claim["citation_ids"][0]
        verdicts.append({"claim_id": claim["claim_id"], "supported": True, "language_ok": True,
                         "witnesses": [{"citation_id": cid, "excerpt": sources[cid]["text"]}]})
    return schema.model_validate({"reviews": verdicts}), None, 1


async def test_empty_messages_abstains_without_llm():
    called = False

    class FakeLLM:
        async def generate_structured(self, **kwargs):
            nonlocal called
            called = True
            raise AssertionError("should not call LLM")

    summarizer = ConversationSummarizer(llm_service=FakeLLM(), settings=Settings(
        postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None,
    ))
    result = await summarizer.summarize(
        conversation_id="c1", contact_name="Cinara", messages=[], mode="quick",
    )
    assert called is False
    assert result.abstained is True
    assert result.coverage.message_count == 0


async def test_hierarchical_merge_and_citation_filtering():
    calls = []

    class FakeLLM:
        async def generate_structured(self, *, user_prompt, schema_model, **kwargs):
            if schema_model.__name__ == "LanguageReview":
                return schema_model.model_validate({"corrections": []}), None, 1
            if schema_model.__name__ == "GroundingReview":
                return verified_review(user_prompt, schema_model)
            calls.append(user_prompt)
            if "<CHUNK_SUMMARIES>" in user_prompt:
                return schema_model.model_validate({
                    "overview": "Yekun icmal",
                    "sections": [
                        {
                            "kind": "decisions",
                            "title": "Qərarlar",
                            "points": [
                                {"text": "Görüş təsdiqləndi", "citation_ids": ["C1", "C999"]},
                            ],
                        }
                    ],
                }), None, 1
            cid = "C1" if "Hissə: 1/2" in user_prompt else "C6"
            return schema_model.model_validate({
                "overview": f"Hissə icmalı ({cid})",
                "sections": [
                    {
                        "kind": "topics",
                        "title": "Mövzular",
                        "points": [{"text": "Mövzu qeyd olunub", "citation_ids": [cid, "C888"]}],
                    }
                ],
            }), None, 1

    settings = Settings(
        postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None,
        summary_chunk_messages=5, summary_chunk_chars=5000,
    )
    progress_events = []

    async def on_progress(stage: str, done: int, total: int):
        progress_events.append((stage, done, total))

    msgs = [_msg(i, f"Mesaj mətni {i}", outgoing=(i % 2 == 0)) for i in range(1, 8)]
    result = await ConversationSummarizer(llm_service=FakeLLM(), settings=settings).summarize(
        conversation_id="c1", contact_name="Cinara", messages=msgs, mode="detailed",
        truncated=True, progress_cb=on_progress,
    )
    assert sum("<CHUNK_SUMMARIES>" in prompt for prompt in calls) == 1
    assert sum("Restate the source" in prompt for prompt in calls) == 4
    assert result.coverage.chunk_count == 2
    assert result.coverage.truncated is True
    assert [c.citation_id for c in result.citations] == ["C1", "C6"]
    assert result.sections[0].points[0].citation_ids == ["C1"]
    assert any(stage == "merging" for stage, _, _ in progress_events)
    assert len(result.warnings) == 1


class _FakeRedis:
    def __init__(self):
        self.store: dict[str, str] = {}

    async def set(self, key: str, value: str, ex: int | None = None):
        self.store[key] = value

    async def get(self, key: str):
        return self.store.get(key)


async def test_summary_job_manager_tenant_isolation_and_error_handling(monkeypatch):
    redis = _FakeRedis()
    settings = Settings(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None)
    mgr = SummaryJobManager(settings=settings, redis_client=redis)

    async def failing_summary(*args, **kwargs):
        raise LLMTimeoutError("timeout")

    monkeypatch.setattr("app.services.summary_jobs.generate_summary", failing_summary)
    monkeypatch.setattr("app.services.summary_jobs.get_sessionmaker", lambda: (lambda: None))

    task_id = await mgr.submit("t1", "u1", SummaryRequest(conversation_id="c1"))
    # Cross-tenant read must return None
    assert await mgr.get(task_id, "t2", "u1") is None
    # Wait briefly for background task to record failure
    import asyncio
    await asyncio.sleep(0.05)
    state = await mgr.get(task_id, "t1", "u1")
    assert state is not None
    assert state["status"] == "failed"
    assert state["error_code"] == "llm_timeout"
    assert "vaxtında cavab vermədi" in state["error_message"]


async def test_summary_retries_uncited_output_and_preserves_only_real_sources():
    prompts = []

    class FakeLLM:
        async def generate_structured(self, *, user_prompt, schema_model, **kwargs):
            if schema_model.__name__ == "LanguageReview":
                return schema_model.model_validate({"corrections": []}), None, 1
            if schema_model.__name__ == "GroundingReview":
                return verified_review(user_prompt, schema_model)
            prompts.append(user_prompt)
            points = [{"text": "Unknown source", "citation_ids": ["C999"]}]
            if len(prompts) == 2:
                points.append({"text": "Grounded topic", "citation_ids": ["[c1]", "C1"]})
            return schema_model.model_validate({
                "overview": "Icmal", "sections": [{"kind": "topics", "title": "Mövzular", "points": points}],
            }), None, 1

    settings = Settings(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None)
    result = await ConversationSummarizer(llm_service=FakeLLM(), settings=settings).summarize(
        conversation_id="c1", contact_name=None, messages=[_msg(1, "Grounded topic")], mode="quick",
    )
    assert len(prompts) == 2
    assert [(point.text, point.citation_ids) for point in result.sections[0].points] == [("Grounded topic", ["C1"])]
    assert [item.citation_id for item in result.citations] == ["C1"]



async def test_review_rechecks_azerbaijani_rewrite_and_drops_wrong_authorship():
    review_inputs = []

    class FakeLLM:
        async def generate_structured(self, *, user_prompt, schema_model, **kwargs):
            if schema_model.__name__ == "LanguageReview":
                claims = json.loads(user_prompt)["claims"]
                changes = [{"claim_id": c["claim_id"], "fragment": "предложили",
                            "replacement": "Siz görüş təklif etdiniz."}
                           for c in claims if "предложили" in c["text"]]
                return schema_model.model_validate({"corrections": changes}), None, 1
            if schema_model.__name__ != "GroundingReview":
                assert '"direction": "outbound"' in user_prompt
                assert '"speaker": "Siz"' in user_prompt
                assert "Cinara" not in user_prompt
                return schema_model.model_validate({"sections": [{"kind": "topics", "title": "Mövzular",
                    "points": [{"text": "Cinara görüşü təsdiqlədi", "citation_ids": ["C1"]},
                               {"text": "Siz предложили görüş", "citation_ids": ["C1"]},
                               {"text": "Siz görüşü ləğv etdiniz", "citation_ids": ["C1"]}]}]}), None, 1
            data = json.loads(user_prompt)
            review_inputs.append(data)
            witness = {"citation_id": "C1", "excerpt": "Görüş təklif edirəm"}
            rows = ([{"claim_id": 1, "supported": False, "language_ok": True},
                     {"claim_id": 2, "supported": True, "language_ok": False,
                      "replacement": "Siz görüş təklif etdiniz.", "witnesses": [witness]},
                     {"claim_id": 3, "supported": True, "language_ok": True,
                      "witnesses": [{"citation_id": "C1", "excerpt": "Fake"}]}]
                    if len(review_inputs) == 1 else
                    [{"claim_id": 2, "supported": True, "language_ok": True, "witnesses": [witness]}])
            return schema_model.model_validate({"reviews": rows}), None, 1

    settings = Settings(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None)
    result = await ConversationSummarizer(FakeLLM(), settings).summarize(
        conversation_id="c1", contact_name="Cinara",
        messages=[_msg(1, "Görüş təklif edirəm", outgoing=True)], mode="quick",
    )
    assert [v["claim_id"] for v in review_inputs[1]["claims"]] == [2]
    assert result.overview == "Siz görüş təklif etdiniz."
    assert result.overview_citation_ids == ["C1"]
    assert len(result.sections[0].points) == 1



def test_weekday_comparison_rejects_ru_to_az_day_swap():
    from app.services.summary_grounding import _time_claims

    source = _time_claims("К пятнице в 09:30 отправлю.")
    assert _time_claims("Cümə günü saat 9:30-da göndərəcəyini dedi.") == source
    assert not _time_claims("Çərşənbə axşamı saat 9:30-da göndərəcəyini dedi.") <= source



def test_language_guard_detects_malformed_words_but_preserves_quotes_and_names():
    from app.services.summary_grounding import _mixed_words

    assert _mixed_words("Təchizatçı gecikdi, təchizatçıны xəbərdar et.") == ["təchizatçıны"]
    assert _mixed_words("Эльнар «тестовыйsöz» və Atlas API haqqında danışdı.") == []
