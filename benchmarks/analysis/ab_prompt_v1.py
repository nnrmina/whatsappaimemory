"""Read-only A/B benchmark for WhatsApp memory extraction."""

import asyncio
import json
import time
from datetime import date
from pathlib import Path

from app.core.config import get_settings
from app.prompts.analysis import SYSTEM_PROMPT, build_user_prompt
from app.schemas.analysis import LLMExtractionPayload
from app.services.llm_service import LLMService


IMPROVED_RULES = """
Additional extraction rules:
9. Questions are NOT uncertain statements, proposals, decisions,
   commitments, or facts. Do not put ordinary questions into those arrays.
10. Preserve explicitly stated personal future plans in "facts" as
    stated intentions, NOT as guaranteed future events.
11. A commitment requires a clear promise or obligation.
    Ordinary personal plans are not automatically commitments.
12. Preserve speaker perspective and attribution.
13. Write a concise summary in the message's primary language.
    Include important plans, amounts, dates, and actions.
    Do not copy the entire message as the summary.
14. Evidence must support the specific claim, not merely appear
    somewhere in the original message.
15. For dates, preserve the original date expression in "text".
    Put the resolved YYYY-MM-DD date in "iso".
16. Respect negation. Do not turn "will not" into "will".
"""

TESTS = [
    {
        "id": "T01",
        "text": "Sabah mən qızlarla gəzməyə gedəcəyəm.",
        "checks": {"facts_min": 1, "commitments_max": 0},
    },
    {
        "id": "T02",
        "text": "Sabahkı planların nədir?",
        "checks": {
            "facts_max": 0,
            "uncertain_max": 0,
            "commitments_max": 0,
            "decisions_max": 0,
        },
    },
    {
        "id": "T03",
        "text": "Söz verirəm ki, sabah sənə müqaviləni göndərəcəyəm.",
        "checks": {"commitments_min": 1},
    },
    {
        "id": "T04",
        "text": "Bəlkə gələn həftə görüşək, amma hələ qərar verməmişik.",
        "checks": {"proposals_min": 1, "decisions_max": 0},
    },
    {
        "id": "T05",
        "text": "Razılaşdıq ki, layihəyə bazar ertəsi başlayacağıq.",
        "checks": {"decisions_min": 1},
    },
    {
        "id": "T06",
        "text": "Layihənin təsdiqlənmiş büdcəsi 20 min manatdır.",
        "checks": {"facts_min": 1, "fact_contains": "20"},
    },
    {
        "id": "T07",
        "text": "Sabah saat 18:00-da Muradla görüşümüz var.",
        "checks": {
            "dates_min": 1,
            "date_iso_contains": "2026-11-21",
        },
    },
    {
        "id": "T08",
        "text": "Sabah görüşə gələ bilməyəcəyəm.",
        "checks": {
            "summary_contains": "gəl",
            "commitments_max": 0,
        },
    },
    {
        "id": "T09",
        "text": "Aysel dedi ki, Murad sabah sənədi göndərəcək.",
        "checks": {
            "people_min": 2,
            "summary_contains": "Murad",
        },
    },
    {
        "id": "T10",
        "text": "Salam, necəsən? Günün uğurlu keçsin.",
        "checks": {
            "facts_max": 0,
            "commitments_max": 0,
            "decisions_max": 0,
        },
    },
]


def evaluate(result, checks):
    output = {}
    payload = result.model_dump()

    for rule, expected in checks.items():
        if rule.endswith("_min"):
            field = rule[:-4]
            output[rule] = len(payload[field]) >= expected

        elif rule.endswith("_max"):
            field = rule[:-4]
            output[rule] = len(payload[field]) <= expected

        elif rule == "fact_contains":
            texts = " ".join(x["text"] for x in payload["facts"])
            output[rule] = str(expected).lower() in texts.lower()

        elif rule == "date_iso_contains":
            output[rule] = any(
                x.get("iso") == expected for x in payload["dates"]
            )

        elif rule == "summary_contains":
            output[rule] = expected.lower() in payload["summary"].lower()

        else:
            raise ValueError(f"Unknown check: {rule}")

    return output


async def main():
    settings = get_settings()
    llm = LLMService(settings=settings)

    output_dir = Path("benchmarks/analysis/results")
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for test in TESTS:
        for variant, prompt in [
            ("A", SYSTEM_PROMPT),
            ("B", SYSTEM_PROMPT + "\n" + IMPROVED_RULES),
        ]:
            print(
                f"\n[{test['id']}] Variant {variant}",
                flush=True,
            )

            started = time.perf_counter()

            try:
                extraction, raw, attempts = await llm.generate_structured(
                    system_prompt=prompt,
                    user_prompt=build_user_prompt(
                        sent_at=date(2026, 11, 20),
                        text=test["text"],
                        language_hint="az",
                    ),
                    schema_model=LLMExtractionPayload,
                    think=True,
                )

                elapsed = time.perf_counter() - started
                checks = evaluate(extraction, test["checks"])

                record = {
                    "test_id": test["id"],
                    "variant": variant,
                    "input": test["text"],
                    "model": raw.model,
                    "elapsed_seconds": round(elapsed, 3),
                    "attempts": attempts,
                    "checks": checks,
                    "passed": sum(checks.values()),
                    "total": len(checks),
                    "extraction": extraction.model_dump(),
                }

                print(
                    f"Score: {record['passed']}/{record['total']} "
                    f"| Time: {record['elapsed_seconds']}s",
                    flush=True,
                )

            except Exception as exc:
                record = {
                    "test_id": test["id"],
                    "variant": variant,
                    "input": test["text"],
                    "error": f"{type(exc).__name__}: {exc}",
                    "passed": 0,
                    "total": len(test["checks"]),
                }

                print(
                    f"ERROR: {record['error']}",
                    flush=True,
                )

            results.append(record)

    path = output_dir / "ab_prompt_v1_results.json"

    path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    print("\n========== SUMMARY ==========")

    for variant in ("A", "B"):
        subset = [x for x in results if x["variant"] == variant]
        passed = sum(x["passed"] for x in subset)
        total = sum(x["total"] for x in subset)

        print(f"Variant {variant}: {passed}/{total}")

    print("\nResults saved:", path)


if __name__ == "__main__":
    asyncio.run(main())
