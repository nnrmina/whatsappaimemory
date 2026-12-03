"""Check cited claims against original scoped evidence and review Azerbaijani narration."""
from dataclasses import dataclass
import re

from pydantic import BaseModel, Field

from app.prompts.summary import SUMMARY_LANGUAGE_SYSTEM_PROMPT, SUMMARY_REVIEW_SYSTEM_PROMPT, prompt_json
from app.schemas.dashboard import SummaryPoint, SummarySection
from app.services.llm_service import LLMService


class Witness(BaseModel):
    citation_id: str
    excerpt: str = Field(min_length=1, max_length=240)


class ClaimReview(BaseModel):
    claim_id: int
    supported: bool
    witnesses: list[Witness] = Field(default_factory=list)


class GroundingReview(BaseModel):
    reviews: list[ClaimReview]


class LanguageCorrection(BaseModel):
    claim_id: int
    fragment: str
    replacement: str


class LanguageReview(BaseModel):
    corrections: list[LanguageCorrection]


@dataclass(frozen=True)
class ReviewResult:
    accepted: dict[int, tuple[str, SummaryPoint]]
    rejected: int


_WEEKDAYS = (
    r"bazar ertəsi|monday|понедельник[ау]?", r"çərşənbə axşamı|tuesday|вторник[ау]?",
    r"çərşənbə|wednesday|сред[ауые]", r"cümə axşamı|thursday|четверг[ау]?",
    r"cümə|friday|пятниц[аеуы]", r"şənbə|saturday|суббот[ауые]", r"bazar|sunday|воскресень[еяю]",
)
_WEEKDAY = re.compile(r"(?<!\w)(?:" + "|".join(
    f"(?P<d{index}>{values})" for index, values in enumerate(_WEEKDAYS)
) + r")(?!\w)", re.IGNORECASE)
_RELATIVE_DAY = re.compile(
    r"(?<!\w)(?:(?P<today>bu gün(?:ə|dən|ədək)?|today|сегодня)|"
    r"(?P<tomorrow>sabah(?:a|adək|dan)?|tomorrow|завтра)|(?P<yesterday>dünən|yesterday|вчера))(?!\w)",
    re.IGNORECASE,
)
_CLOCK = re.compile(r"(?<!\d)\d{1,2}:\d{2}(?!\d)")


def _time_claims(text: str) -> set[str]:
    """Compare literal weekdays and clock times without resolving relative dates."""
    return {match.lastgroup for pattern in (_WEEKDAY, _RELATIVE_DAY)
            for match in pattern.finditer(text) if match.lastgroup} | {
        period.lstrip("0") for period in _CLOCK.findall(text)
    }


async def _supported(
    llm: LLMService, claims: dict[int, dict], evidence: dict[str, dict], think: bool,
) -> dict[int, dict]:
    if not claims:
        return {}
    source_ids = {cid for claim in claims.values() for cid in claim["citation_ids"]}
    payload, _, _ = await llm.generate_structured(
        system_prompt=SUMMARY_REVIEW_SYSTEM_PROMPT,
        user_prompt=prompt_json({
            "claims": [{"claim_id": key, **claim} for key, claim in claims.items()],
            "sources": [evidence[cid] for cid in sorted(source_ids)],
        }),
        schema_model=GroundingReview, think=think,
    )
    checked = {}
    for review in payload.reviews:
        claim = claims.get(review.claim_id)
        if not claim or not review.supported:
            continue
        verified = {witness.citation_id for witness in review.witnesses
                    if witness.citation_id in claim["citation_ids"] and witness.excerpt.strip()
                    and witness.excerpt.strip() in evidence[witness.citation_id]["text"]}
        if verified and _time_claims(claim["text"]) <= set().union(
            *(_time_claims(evidence[cid]["text"]) for cid in verified)
        ):
            checked[review.claim_id] = {
                **claim, "citation_ids": [cid for cid in claim["citation_ids"] if cid in verified],
            }
    return checked


def _mixed_words(text: str) -> list[str]:
    """Find malformed mixed-script words outside marked quotations."""
    narrative = re.sub(r'«[^»]*»|“[^”]*”|"[^"]*"', "", text)
    return [word for word in re.findall(r"[^\W\d_]+", narrative)
            if word[0].islower() and re.search(r"[A-Za-zƏəÜüÖöĞğÇçŞşİı]", word)
            and re.search(r"[Ѐ-ӿ]", word)]


async def _language_flags(llm: LLMService, claims: dict[int, dict], think: bool) -> dict[int, str]:
    if not claims:
        return {}
    items = []
    caught = {}
    for key, claim in claims.items():
        item = {"claim_id": key, "text": claim["text"]}
        if words := _mixed_words(claim["text"]):
            item["mixed_script_words"] = words
            caught[key] = ""
        items.append(item)
    payload, _, _ = await llm.generate_structured(
        system_prompt=SUMMARY_LANGUAGE_SYSTEM_PROMPT,
        user_prompt=prompt_json({"claims": items}),
        schema_model=LanguageReview, think=think,
    )
    caught.update({
        row.claim_id: row.replacement.strip() for row in payload.corrections
        if row.claim_id in claims and row.fragment.strip() and row.fragment in claims[row.claim_id]["text"]
    })
    return caught


async def review_claims(
    llm: LLMService, sections: list[SummarySection], evidence: dict[str, dict], *, think: bool,
) -> ReviewResult:
    """Verify content and language independently, then recheck a bounded language rewrite."""
    claims = {}
    for section in sections:
        for point in section.points:
            claims[len(claims) + 1] = {"kind": section.kind, **point.model_dump()}

    checked = await _supported(llm, claims, evidence, think)
    flags = await _language_flags(llm, checked, think)
    replacements = {}
    for claim_id, replacement in flags.items():
        original = checked.pop(claim_id)
        if replacement and replacement != original["text"]:
            replacements[claim_id] = {**original, "original_text": original["text"], "text": replacement}
    revised = await _supported(llm, replacements, evidence, think)
    remaining_flags = await _language_flags(llm, revised, think)
    checked.update((key, claim) for key, claim in revised.items() if key not in remaining_flags)

    accepted = {}
    for key, claim in sorted(checked.items()):
        kind = "open_questions" if claim["text"].rstrip().endswith("?") else claim["kind"]
        accepted[key] = (kind, SummaryPoint(text=claim["text"], citation_ids=claim["citation_ids"]))
    return ReviewResult(accepted, len(claims) - len(accepted))
