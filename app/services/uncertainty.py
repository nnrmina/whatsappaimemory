"""Detect uncertainty and recover the source context of an extracted fact."""
import re
import unicodedata

from app.schemas.analysis import AnalysisResult, EvidenceItem

_MARKERS = (
    "pending", "not confirmed", "unconfirmed", "maybe", "possible",
    "ola bilsin", "bəlkə", "təsdiqlənməyib", "dəqiq deyil",
    "ola bilər", "deyəsən", "ehtimal ki", "güman ki",
    "возможно", "не подтвержд", "пока не",
)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?;])(?=\s|$)|\n+")


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFC", text).replace("İ", "i").casefold()))


def has_uncertainty(text: str) -> bool:
    """Find explicit uncertainty indicators in the supplied context."""
    normalized = _normalize(text)
    return any(_normalize(marker) in normalized for marker in _MARKERS)


def fact_source_context(source: str, evidence: str) -> list[str]:
    """Return all source sentences containing the normalized evidence.

    Multiple matches remain separate so a repeated statement with a different
    certainty cannot accidentally become a confirmed fact.
    """
    needle = _normalize(evidence)
    if not needle:
        return []
    return [part.strip() for part in _SENTENCE_BREAK.split(source)
            if part.strip() and needle in _normalize(part)]


def preserve_source_uncertainty(analysis: AnalysisResult, source: str) -> AnalysisResult:
    """Keep uncertainty attached to each fact and to the stored summary."""
    uncertain = list(analysis.uncertain)
    facts = []
    for fact in analysis.facts:
        contexts = fact_source_context(source, fact.evidence)
        uncertain_contexts = [context for context in contexts if has_uncertainty(context)]
        fact_evidence = _normalize(fact.evidence)
        overlapping = bool(fact_evidence) and any(
            _normalize(item.evidence)
            and (_normalize(item.evidence) in fact_evidence or fact_evidence in _normalize(item.evidence))
            for item in uncertain
        )
        if not contexts and fact_evidence and fact_evidence in _normalize(source) and has_uncertainty(source):
            uncertain_contexts = [source]
        is_uncertain = bool(uncertain_contexts or overlapping or fact.confirmation_status == "unconfirmed")
        evidence = uncertain_contexts[0] if uncertain_contexts else fact.evidence
        fact_text = evidence if uncertain_contexts else fact.text
        facts.append(fact.model_copy(update={
            "text": fact_text, "evidence": evidence,
            "confirmation_status": "unconfirmed" if is_uncertain else "stated",
        }))
        if is_uncertain and not overlapping:
            uncertain.append(EvidenceItem(
                text=fact_text, evidence=evidence, grounded=fact.grounded,
                source_message_id=fact.source_message_id,
            ))
    summary = source if uncertain or has_uncertainty(source) or any(
        fact.confirmation_status == "unconfirmed" for fact in facts
    ) else analysis.summary
    return analysis.model_copy(update={"facts": facts, "uncertain": uncertain, "summary": summary})
