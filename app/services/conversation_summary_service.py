"""Hierarchical, evidence-reviewed Azerbaijani conversation summaries."""
from collections import defaultdict
from collections.abc import Awaitable, Callable
import re
import time
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from app.core.config import Settings, get_settings
from app.core.message_identity import message_direction, speaker_label
from app.database.models.memory import SourceMessage
from app.prompts.summary import (
    prompt_json,
    SUMMARY_CHUNK_SYSTEM_PROMPT, SUMMARY_MERGE_SYSTEM_PROMPT, build_chunk_prompt, build_merge_prompt,
)
from app.schemas.dashboard import SummaryCitation, SummaryCoverage, SummaryPoint, SummaryResult, SummarySection
from app.services.llm_service import LLMService
from app.services.summary_grounding import review_claims

ProgressCallback = Callable[[str, int, int], Awaitable[None]]

TITLES = {
    "topics": "Əsas mövzular", "facts": "Təsdiqlənmiş faktlar", "decisions": "Qərarlar",
    "tasks": "Tapşırıqlar", "dates": "Vacib tarixlər", "open_questions": "Açıq suallar",
}


class DraftPoint(BaseModel):
    text: str = Field(min_length=1, max_length=1200)
    citation_ids: list[str] = Field(min_length=1)


class DraftSection(BaseModel):
    kind: Literal["topics", "facts", "decisions", "tasks", "dates", "open_questions"]
    points: list[DraftPoint]


class SummaryDraft(BaseModel):
    """Candidate points that still require source review."""

    sections: list[DraftSection] = Field(default_factory=list)


def _citation_tokens(value: str) -> list[str]:
    normalized = value.strip().strip("[]").strip().upper()
    if re.fullmatch(r"C\d+(?:\s*[,;]\s*C\d+)*", normalized):
        return re.findall(r"C\d+", normalized)
    return []


def _chunk_sources(sources: list[dict], max_messages: int, max_chars: int) -> list[list[dict]]:
    chunks: list[list[dict]] = []
    current: list[dict] = []
    chars = 0
    body_limit = max_chars - 180
    parts = (
        {**source, "text": source["text"][start:start + body_limit]}
        for source in sources for start in range(0, max(1, len(source["text"])), body_limit)
    )
    for source in parts:
        size = len(source["text"]) + 180
        if current and (len(current) >= max_messages or chars + size > max_chars):
            chunks.append(current)
            current, chars = [], 0
        current.append(source)
        chars += size
    if current:
        chunks.append(current)
    return chunks


def _group(sections: list[SummarySection]) -> list[SummarySection]:
    grouped = defaultdict(list)
    seen = set()
    for section in sections:
        for point in section.points:
            key = (section.kind, point.text, tuple(point.citation_ids))
            if key not in seen:
                grouped[section.kind].append(point)
                seen.add(key)
    return [SummarySection(kind=kind, title=title, points=grouped[kind])
            for kind, title in TITLES.items() if grouped[kind]]


class ConversationSummarizer:
    """Keep only sourced narrative and use original-message metadata for authorship."""

    def __init__(self, llm_service: LLMService | None = None, settings: Settings | None = None) -> None:
        self._s = settings or get_settings()
        self._llm = llm_service or LLMService(settings=self._s)

    async def _draft(self, system: str, prompt: str, allowed: set[str]) -> list[SummarySection]:
        for attempt in range(2):
            draft, _, _ = await self._llm.generate_structured(
                system_prompt=system, user_prompt=prompt, schema_model=SummaryDraft, think=self._s.summary_think,
            )
            sections = []
            for section in draft.sections:
                points = []
                for point in section.points:
                    ids = dict.fromkeys(cid for value in point.citation_ids for cid in _citation_tokens(value))
                    valid = [cid for cid in ids if cid in allowed]
                    if valid and len(point.text.split()) >= 2:
                        points.append(SummaryPoint(text=point.text.strip(), citation_ids=valid))
                if points:
                    sections.append(SummarySection(kind=section.kind, title=TITLES[section.kind], points=points))
            if sections:
                return _group(sections)
            if not attempt:
                prompt += "\nUse exact C-number citation IDs from the evidence in citation_ids."
        return []

    async def _review(self, sections: list[SummarySection], sources: list[dict]) -> tuple[list[SummarySection], int]:
        reviewed = await review_claims(
            self._llm, sections, {item["citation_id"]: item for item in sources}, think=self._s.summary_think,
        )
        accepted = defaultdict(list)
        for kind, point in reviewed.accepted.values():
            accepted[kind].append(point)
        return [
            SummarySection(kind=kind, title=TITLES[kind], points=points)
            for kind, points in accepted.items()
        ], reviewed.rejected

    async def _merge(
        self, reviewed: list[list[SummarySection]], mode: str, progress_cb: ProgressCallback | None,
    ) -> list[SummarySection]:
        """Use bounded fan-in. Merge can select or deduplicate reviewed claims, never rewrite them."""
        while len(reviewed) > 1:
            groups = [reviewed[i:i + 4] for i in range(0, len(reviewed), 4)]
            combined = []
            for i, group in enumerate(groups):
                if progress_cb:
                    await progress_cb("merging", i, len(groups))
                original = _group([section for chunk in group for section in chunk])
                if len(group) == 1:
                    combined.append(original)
                    continue
                notes = [part.model_dump() for part in original]
                if len(prompt_json(notes)) > self._s.summary_chunk_chars:
                    combined.append(original)
                    continue
                allowed = {cid for part in original for point in part.points for cid in point.citation_ids}
                drafts = await self._draft(
                    SUMMARY_MERGE_SYSTEM_PROMPT, build_merge_prompt(mode=mode, summaries=notes), allowed,
                )
                # Reorder accepted claims using the merge, retaining every distinct reviewed claim.
                order = {(section.kind, point.text): i for section in drafts
                         for i, point in enumerate(section.points)}
                sections = [section.model_copy(update={"points": sorted(
                    section.points, key=lambda point: order.get((section.kind, point.text), len(order))
                )}) for section in original]
                combined.append(sections)
            reviewed = combined
        return reviewed[0] if reviewed else []

    async def summarize(
        self, *, conversation_id: str, contact_name: str | None, messages: list[SourceMessage],
        mode: Literal["quick", "detailed"], truncated: bool = False, progress_cb: ProgressCallback | None = None,
    ) -> SummaryResult:
        started = time.monotonic()
        if not messages:
            message = "Seçilmiş tarix aralığında mesaj tapılmadı."
            return SummaryResult(answer=message, overview=message, abstained=True)
        if any(row.conversation_id != conversation_id for row in messages):
            raise ValueError("summary_source_scope_mismatch")

        tz = ZoneInfo(self._s.summary_timezone)
        evidence, citations = [], {}
        for index, row in enumerate(messages, 1):
            cid = f"C{index}"
            metadata = row.source_metadata or {}
            speaker = speaker_label(conversation_id, metadata, contact_name)
            timestamp = row.message_timestamp.astimezone(tz)
            body = row.transcription_text or row.original_text or ""
            evidence.append({"citation_id": cid, "direction": message_direction(conversation_id, metadata),
                             "speaker": speaker, "timestamp": timestamp.isoformat(), "text": body})
            citations[cid] = SummaryCitation(
                citation_id=cid, source_message_id=str(row.id), conversation_id=conversation_id,
                whatsapp_label=f"{speaker} · {timestamp:%Y-%m-%d %H:%M}", evidence_text=body[:240],
            )

        chunks = _chunk_sources(evidence, self._s.summary_chunk_messages, self._s.summary_chunk_chars)
        results = []
        rejected, empty_chunks = 0, 0
        for index, chunk in enumerate(chunks, 1):
            if progress_cb:
                await progress_cb("summarizing", index - 1, len(chunks))
            draft = await self._draft(
                SUMMARY_CHUNK_SYSTEM_PROMPT,
                build_chunk_prompt(mode=mode, chunk_index=index, chunk_total=len(chunks), sources=chunk),
                {item["citation_id"] for item in chunk},
            )
            if progress_cb:
                await progress_cb("verifying", index - 1, len(chunks))
            reviewed, dropped = await self._review(draft, chunk)
            rejected += dropped
            cited = {cid for section in reviewed for point in section.points for cid in point.citation_ids}
            remaining = [item for item in chunk if item["citation_id"] not in cited and item["text"].strip()]
            if remaining and (len(chunk) <= 8 or not reviewed):
                recovery = await self._draft(
                    SUMMARY_CHUNK_SYSTEM_PROMPT,
                    build_chunk_prompt(mode=mode, chunk_index=index, chunk_total=len(chunks), sources=remaining)
                    + "\nRestate the source as literally as possible in natural Azerbaijani. "
                    "Keep each question or commitment separate. Check weekdays and numbers twice.",
                    {item["citation_id"] for item in remaining},
                )
                more, dropped = await self._review(recovery, remaining)
                reviewed = _group(reviewed + more)
                rejected += dropped
            if reviewed:
                results.append(reviewed)
            else:
                empty_chunks += 1
        sections = await self._merge(results, mode, progress_cb)
        points = [point for section in sections for point in section.points]
        overview_points = points[:1 if mode == "quick" else 2]
        overview = " ".join(point.text for point in overview_points) or "Təsdiqlənən məlumat xülasə üçün kifayət etmir."
        warnings = []
        if truncated:
            warnings.append(f"Əhatə qisməndir. Son {len(messages)} mesaj yoxlanılıb.")
        if rejected or empty_chunks:
            warnings.append("Mənbə və ya dil yoxlamasından keçməyən bəndlər çıxarılıb.")
        return SummaryResult(
            answer=overview, overview=overview, sections=sections, abstained=not points, warnings=warnings,
            overview_citation_ids=list(dict.fromkeys(cid for point in overview_points for cid in point.citation_ids)),
            citations=[citations[cid] for cid in dict.fromkeys(cid for p in points for cid in p.citation_ids)],
            coverage=SummaryCoverage(
                message_count=len(messages), first_message_at=messages[0].message_timestamp,
                last_message_at=messages[-1].message_timestamp, chunk_count=len(chunks),
                truncated=truncated,
            ),
            duration_seconds=round(time.monotonic() - started, 3), model=self._s.ollama_model,
        )


ConversationSummaryService = ConversationSummarizer
