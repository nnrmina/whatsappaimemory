"""Source-grounded AI analysis orchestration service (Phase 3)."""
import re
import time
import unicodedata
from datetime import date

from app.core.config import Settings, get_settings
from app.prompts.analysis import SYSTEM_PROMPT, build_user_prompt
from app.schemas.analysis import (
    ActionItemExtraction,
    AnalysisInput,
    AnalysisResult,
    AnalysisTimings,
    CommitmentExtraction,
    DateReference,
    EvidenceItem,
    FactExtraction,
    LLMExtractionPayload,
)
from app.schemas.transcription import TranscriptionResult
from app.services.llm_service import LLMService
from app.services.project_reference import is_generic_project, resolve_project_reference
from app.services.uncertainty import preserve_source_uncertainty

_NON_WORD_RE = re.compile(r"[^\w]+")
_SPACE_RE = re.compile(r"\s+")
_DIGIT_RE = re.compile(r"\d")
_AMBIGUOUS_DATE_PHRASES = (
    "gələn ay",
    "gələn həftə",
    "gələn il",
    "növbəti ay",
    "növbəti həftə",
    "next week",
    "next month",
    "next year",
    "следующ",
    "следующем месяце",
    "следующую неделю",
    "sonra",
    "later",
)


def _is_ambiguous_date_expr(text: str, evidence: str) -> bool:
    """Return True for vague relative ranges without a concrete day/date number."""
    combined = f"{text} {evidence}"
    if _DIGIT_RE.search(combined):
        return False
    normed = _normalize(combined)
    return any(_normalize(phrase) in normed for phrase in _AMBIGUOUS_DATE_PHRASES)


def _normalize(text: str) -> str:
    """Case-fold with Azerbaijani dotted-I handling and collapse punctuation."""
    folded = text.replace("İ", "i").casefold()
    return _SPACE_RE.sub(" ", _NON_WORD_RE.sub(" ", folded)).strip()


def is_evidence_grounded(evidence: str, source_text: str) -> bool:
    """Return True if `evidence` appears verbatim (modulo case/punctuation) in `source_text`."""
    ev = _normalize(evidence)
    if not ev:
        return False
    return ev in _normalize(source_text)


def is_entity_grounded(entity: str, source_text: str) -> bool:
    """Return True if an entity's stem appears in `source_text` (handles AZ/RU suffixes)."""
    ent_tokens = [t for t in _normalize(entity).split() if len(t) >= 2]
    if not ent_tokens:
        return False
    src_tokens = _normalize(source_text).split()
    for et in ent_tokens:
        stem = et[:4] if len(et) >= 4 else et
        if any(st.startswith(stem) or et.startswith(st[:4]) for st in src_tokens if len(st) >= 2):
            return True
    return False


def is_fact_entity_grounded(entity: str, evidence: str) -> bool:
    """Require all contiguous name tokens, allowing known project inflections."""
    def tokens(value: str) -> list[str]:
        return _normalize(unicodedata.normalize("NFC", value)).split()

    name, source = tokens(entity), tokens(evidence)
    forms = {
        "layihə": {"layihə", "layihəsi", "layihəsinin", "layihəsinə", "layihəni", "layihədə", "layihədən"},
        "layihəsi": {"layihəsi", "layihəsinin", "layihəsinə", "layihəsini", "layihəsində", "layihəsindən"},
    }
    return bool(name) and any(
        all(a == b or b in forms.get(a, set()) for a, b in zip(name, source[i:i + len(name)]))
        for i in range(len(source) - len(name) + 1)
    )


class AnalysisService:
    """Extracts structured, source-grounded memory items from messages using local Qwen3."""

    def __init__(
        self,
        llm: LLMService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._s = settings or get_settings()
        self._llm = llm or LLMService(settings=self._s)

    async def analyze(self, payload: AnalysisInput) -> AnalysisResult:
        """Analyze one message, enforce schema + grounding, and attach source references."""
        t0 = time.perf_counter()
        use_think = self._s.ollama_think if payload.think is None else payload.think
        user_prompt = build_user_prompt(payload.sent_at, payload.text, payload.language)

        extracted, raw, attempts = await self._llm.generate_structured(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema_model=LLMExtractionPayload,
            think=use_think,
        )
        total_s = time.perf_counter() - t0
        return self._ground_and_build(
            extracted=extracted,
            payload=payload,
            model=raw.model,
            think=use_think,
            llm_s=raw.eval_seconds if raw.eval_seconds > 0 else total_s,
            total_s=total_s,
            attempts=attempts,
            eval_count=raw.eval_count,
            eval_seconds=raw.eval_seconds,
        )

    async def analyze_transcription(
        self,
        transcription: TranscriptionResult,
        *,
        message_id: str | None = None,
        sent_at: date | None = None,
        think: bool | None = None,
    ) -> AnalysisResult:
        """Analyze a Phase 2 TranscriptionResult without modifying the original transcript."""
        return await self.analyze(
            AnalysisInput(
                message_id=message_id,
                text=transcription.transcript,
                sent_at=sent_at or date.today(),
                language=transcription.language,
                think=think,
            )
        )

    def _ground_and_build(
        self,
        *,
        extracted: LLMExtractionPayload,
        payload: AnalysisInput,
        model: str,
        think: bool,
        llm_s: float,
        total_s: float,
        attempts: int,
        eval_count: int,
        eval_seconds: float,
    ) -> AnalysisResult:
        src = payload.text
        msg_id = payload.message_id
        dropped = 0
        warnings: list[str] = []

        def filter_entities(items: list[str]) -> list[str]:
            nonlocal dropped
            kept: list[str] = []
            seen: set[str] = set()
            for item in items:
                clean = item.strip()
                if not clean:
                    continue
                if is_entity_grounded(clean, src):
                    key = _normalize(clean)
                    if key not in seen:
                        seen.add(key)
                        kept.append(clean)
                else:
                    dropped += 1
            return kept

        people = filter_entities(extracted.people)
        organizations = filter_entities(extracted.organizations)
        locations = filter_entities(extracted.locations)

        dates: list[DateReference] = []
        for d in extracted.dates:
            if is_evidence_grounded(d.evidence, src):
                iso_val = None if _is_ambiguous_date_expr(d.text, d.evidence) else d.iso
                year_source = "unknown"
                if iso_val:
                    years = set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", d.evidence))
                    if iso_val[:4] in years and len(years) == 1:
                        year_source = "explicit"
                    elif not years:
                        year_source = "inferred"
                dates.append(DateReference(
                    text=d.text, iso=iso_val, year_source=year_source, evidence=d.evidence,
                    grounded=True, source_message_id=msg_id,
                ))
            else:
                dropped += 1

        action_items: list[ActionItemExtraction] = []
        for a in extracted.action_items:
            if is_evidence_grounded(a.evidence, src):
                assignee = a.assignee if (a.assignee and is_entity_grounded(a.assignee, src)) else None
                action_items.append(ActionItemExtraction(
                    task=a.task, assignee=assignee, due_iso=a.due_iso, due_text=a.due_text,
                    evidence=a.evidence, grounded=True, source_message_id=msg_id,
                ))
            else:
                dropped += 1

        def filter_ev(items) -> list[EvidenceItem]:
            nonlocal dropped
            out: list[EvidenceItem] = []
            for it in items:
                if is_evidence_grounded(it.evidence, src):
                    out.append(EvidenceItem(
                        text=it.text, evidence=it.evidence, grounded=True, source_message_id=msg_id
                    ))
                else:
                    dropped += 1
            return out

        decisions = filter_ev(extracted.decisions)
        proposals = filter_ev(extracted.proposals)
        uncertain = filter_ev(extracted.uncertain)

        commitments: list[CommitmentExtraction] = []
        for c in extracted.commitments:
            if is_evidence_grounded(c.evidence, src):
                committer = c.committer if (c.committer and is_entity_grounded(c.committer, src)) else None
                commitments.append(CommitmentExtraction(
                    statement=c.statement, committer=committer, due_iso=c.due_iso,
                    evidence=c.evidence, grounded=True, source_message_id=msg_id,
                ))
            else:
                dropped += 1

        facts: list[FactExtraction] = []
        for f in extracted.facts:
            if is_evidence_grounded(f.evidence, src):
                grounded_entity = bool(f.entity_name and f.entity_type and is_fact_entity_grounded(f.entity_name, f.evidence))
                entity_name = f.entity_name.strip() if grounded_entity and f.entity_name else None
                if entity_name and f.entity_type == "project" and is_generic_project(entity_name):
                    entity_name = resolve_project_reference(src, f.evidence, extracted.facts)
                facts.append(FactExtraction(
                    text=f.text, confirmation_status="stated",
                    entity_name=entity_name,
                    entity_type=f.entity_type if entity_name else None,
                    evidence=f.evidence, grounded=True, source_message_id=msg_id,
                ))
            else:
                dropped += 1

        if dropped > 0:
            warnings.append("ungrounded_items_dropped")

        tps = (eval_count / eval_seconds) if eval_seconds > 0 and eval_count > 0 else None
        lang = payload.language or (None if extracted.language == "unknown" else extracted.language)

        result = AnalysisResult(
            source_message_id=msg_id,
            sent_at=payload.sent_at,
            model=model,
            think=think,
            summary=extracted.summary,
            language=lang,
            intent=extracted.intent,
            topics=[t.strip() for t in extracted.topics if t.strip()],
            people=people,
            organizations=organizations,
            locations=locations,
            dates=dates,
            action_items=action_items,
            decisions=decisions,
            proposals=proposals,
            commitments=commitments,
            uncertain=uncertain,
            facts=facts,
            ungrounded_items_dropped=dropped,
            warnings=warnings,
            timings=AnalysisTimings(
                llm_seconds=round(llm_s, 4),
                total_seconds=round(total_s, 4),
                attempts=attempts,
                eval_count=eval_count,
                tokens_per_second=round(tps, 2) if tps is not None else None,
            ),
        )
        return preserve_source_uncertainty(result, src)
