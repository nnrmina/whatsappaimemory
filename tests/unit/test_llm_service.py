import json

import pytest

from app.core.config import Settings
from app.core.exceptions import LLMOutputValidationError, LLMTimeoutError
from app.schemas.analysis import LLMExtractionPayload, RawLLMResponse
from app.services.llm_service import LLMService

S = dict(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None)


class FakeLLMAdapter:
    model_name = "qwen3:14b"

    def __init__(self, responses: list[RawLLMResponse | Exception]):
        self._responses = list(responses)
        self.calls: list[dict] = []

    async def generate_json(self, *, system_prompt, user_prompt, json_schema, think):
        self.calls.append({"think": think, "user_prompt": user_prompt})
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    async def unload(self) -> None:
        return None


def _ok_json(summary="Xülasə", dates=None):
    return json.dumps({
        "summary": summary,
        "language": "az",
        "intent": None,
        "topics": [],
        "people": [],
        "organizations": [],
        "locations": [],
        "dates": dates or [],
        "action_items": [],
        "decisions": [],
        "proposals": [],
        "commitments": [],
        "uncertain": [],
        "facts": [],
    })


async def test_default_think_true_and_override():
    adapter = FakeLLMAdapter([
        RawLLMResponse(content=_ok_json(), model="qwen3:14b", eval_count=50, eval_seconds=1.0),
        RawLLMResponse(content=_ok_json(), model="qwen3:14b", eval_count=30, eval_seconds=0.5),
    ])
    svc = LLMService(adapter=adapter, settings=Settings(**S, ollama_think=True))
    _, _, att1 = await svc.generate_structured(
        system_prompt="s", user_prompt="u", schema_model=LLMExtractionPayload
    )
    _, _, att2 = await svc.generate_structured(
        system_prompt="s", user_prompt="u", schema_model=LLMExtractionPayload, think=False
    )
    assert att1 == 1 and att2 == 1
    assert adapter.calls[0]["think"] is True
    assert adapter.calls[1]["think"] is False


async def test_retries_on_empty_and_invalid_json():
    adapter = FakeLLMAdapter([
        RawLLMResponse(content="", model="qwen3:14b", done_reason="length"),
        RawLLMResponse(content=_ok_json("ok", dates=[{"text": "x", "iso": "bad", "evidence": "x"}]), model="qwen3:14b"),
        RawLLMResponse(content=_ok_json("Düzəldi"), model="qwen3:14b"),
    ])
    svc = LLMService(adapter=adapter, settings=Settings(**S, ollama_max_retries=2))
    parsed, _, attempts = await svc.generate_structured(
        system_prompt="s", user_prompt="u", schema_model=LLMExtractionPayload
    )
    assert attempts == 3
    assert parsed.summary == "Düzəldi"


async def test_raises_after_retries_exhausted():
    adapter = FakeLLMAdapter([
        RawLLMResponse(content="not json", model="qwen3:14b"),
        RawLLMResponse(content="still not json", model="qwen3:14b"),
    ])
    svc = LLMService(adapter=adapter, settings=Settings(**S, ollama_max_retries=1))
    with pytest.raises(LLMOutputValidationError):
        await svc.generate_structured(
            system_prompt="s", user_prompt="u", schema_model=LLMExtractionPayload
        )


async def test_timeout_retried_then_raised():
    adapter = FakeLLMAdapter([LLMTimeoutError("t1"), LLMTimeoutError("t2")])
    svc = LLMService(adapter=adapter, settings=Settings(**S, ollama_max_retries=1))
    with pytest.raises(LLMTimeoutError):
        await svc.generate_structured(
            system_prompt="s", user_prompt="u", schema_model=LLMExtractionPayload
        )
