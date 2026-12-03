"""Regression checks for benchmark labels, matching and production contract capture."""
from collections import Counter
import json

import httpx
import pytest

from app.prompts.analysis import SYSTEM_PROMPT
from app.schemas.analysis import LLMExtractionPayload
from scripts.model_comparison.dataset import LANGUAGES, SMOKE, generate
from scripts.model_comparison.run import Trace, checkpoints, checkpoint
from scripts.model_comparison.scoring import evaluate, match, summarize, technical


def test_dataset_is_deterministic_and_has_exact_evidence():
    cases, gold = generate()
    assert (cases, gold) == generate()
    assert Counter(c["lang"] for c in cases if c["stage"] == "main") == dict.fromkeys(LANGUAGES, 28)
    assert Counter(c["lang"] for c in cases if c["stage"] == "deep") == dict.fromkeys(LANGUAGES, 2)
    assert set(SMOKE) <= {c["id"] for c in cases}
    assert all(c["id"] == g["id"] for c, g in zip(cases, gold, strict=True))
    for case, labels in zip(cases, gold, strict=True):
        assert all(quote in case["text"] for item in labels["items"] for quote in item["evidence_alternatives"])


def test_duplicates_and_grounding_are_counted_independently():
    cases, keys = generate()
    case, key = cases[0], keys[0]
    fact = next(item for item in key["items"] if item["category"] == "facts")
    supported = {
        "text": fact["evidence"], "evidence": fact["evidence"], "entity_name": fact["attributes"]["entity_name"],
    }
    score = evaluate({"facts": [supported, supported], "language": "az"}, case, key)
    result = summarize([{"scores": {"final": score}}])
    assert result["categories"]["facts"] == dict(tp=1, fp=1, fn=0, precision=.5, recall=1., f1=2/3)
    assert result["evidence_exact"] == 1 and result["unsupported_fact_rate"] == .5
    score = evaluate({"facts": [{**supported, "evidence": "invented quote"}]}, case, key)
    assert score["unsupported.fact"] == 1 and not score["evidence.exact"]
    assert evaluate(None, case, key)["facts.fn"] == 1


def test_maximum_assignment_avoids_greedy_undercount():
    assert len(match(["Lumen 4300", "Lumen"], [{"anchors": ["Lumen"]}, {"anchors": ["4300"]}])) == 2


def test_checkpoints_are_idempotent_and_failed_runs_have_zero_success(tmp_path):
    record = dict(phase="smoke", model="qwen3:14b", id="main-az-00", rep=0, cold=True,
                  ok=False, wall_s=3., gpu={"samples": 0}, attempts=[
                      {"json_valid": True, "schema_valid": False}, {"json_valid": False, "schema_valid": False},
                  ])
    checkpoint(tmp_path, record)
    checkpoint(tmp_path, record)
    assert checkpoints(tmp_path) == [record]
    metrics = technical(checkpoints(tmp_path))
    assert metrics["completed"] == 0 and metrics["retries"] == 1
    assert metrics["first_json_rate"] == 1 and metrics["first_schema_rate"] == 0
    assert metrics["cold"]["median"] == 3 and metrics["warm"]["median"] is None


@pytest.mark.parametrize("mode", [False, "low", None])
async def test_http_trace_preserves_schema_and_captures_invalid_payload(mode):
    trace = Trace(mode, 123)

    async def server(req):
        body = json.loads(b"".join([chunk async for chunk in req.stream]))
        assert body["options"]["seed"] == 123
        assert body["messages"] == [{"role": "system", "content": SYSTEM_PROMPT}]
        assert body["format"] == LLMExtractionPayload.model_json_schema()
        assert ("think" in body) == (mode is not None) and body.get("think") == mode
        return httpx.Response(200, json={"message": {"content": '{"summary":"fixture"}'}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(server), event_hooks={
        "request": [trace.request], "response": [trace.response],
    }) as client:
        await client.post("http://127.0.0.1/api/chat", json={
            "options": {}, "think": True, "format": LLMExtractionPayload.model_json_schema(),
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}],
        })
    attempt, = trace.attempts
    assert attempt["json_valid"] and not attempt["schema_valid"]
    assert attempt["validation"] and attempt["envelope"]["message"]["content"]
