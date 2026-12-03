"""Run the production summarizer on synthetic chats with local Qwen3:14B.

Usage: python -m benchmarks.summary.evaluate /tmp/summary-evaluation.json
Reference notes are serialized for manual review and are excluded from model input.
"""
import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
from urllib.parse import urlparse
from uuid import UUID

from app.core.config import get_settings
from app.services.conversation_summary_service import ConversationSummarizer
from app.services.llm_service import LLMService


async def main(path: Path, only: set[str]) -> None:
    settings = get_settings()
    address = urlparse(settings.ollama_base_url)
    if address.hostname not in {"127.0.0.1", "localhost", "::1"} or settings.ollama_model != "qwen3:14b":
        raise ValueError("Expected local Qwen3:14B")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    traces = []
    real = LLMService(settings=settings)

    class EvaluationLLM:
        async def generate_structured(self, **kwargs):
            result = await real.generate_structured(**kwargs)
            traces.append({"schema": kwargs["schema_model"].__name__, "attempts": result[2],
                           "output": result[0].model_dump(mode="json")})
            return result

    engine = ConversationSummarizer(EvaluationLLM(), settings=settings)
    recorded = []
    for case in json.loads(Path(__file__).with_name("cases.json").read_text()):
        if only and case["id"] not in only:
            continue
        traces.clear()
        messages = [
            SimpleNamespace(
                id=UUID(int=index), conversation_id="synthetic", sender="fixture", message_type="text",
                original_text=item["text"], transcription_text=None,
                message_timestamp=datetime(2026, 11, 23, 10, tzinfo=timezone.utc) + timedelta(minutes=index),
                source_metadata={"direction": item["direction"]},
            ) for index, item in enumerate(case["messages"], 1)
        ]
        try:
            result = await engine.summarize(conversation_id="synthetic", contact_name=None, messages=messages, mode="detailed")
            entry = {
                "id": case["id"], "reference": case["reference"],
                "result": result.model_dump(mode="json"),
                "valid_citation_ids": all(1 <= int(c.citation_id[1:]) <= len(messages) for c in result.citations),
                "coverage_matches": result.coverage.message_count == len(messages),
            }
        except Exception as exc:
            entry = {"id": case["id"], "reference": case["reference"], "error": type(exc).__name__}
        entry["stages"] = list(traces)
        recorded.append(entry)
        path.write_text(json.dumps(recorded, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"case": case["id"], "status": entry.get("error", "completed")}), flush=True)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), set(sys.argv[2:])))
