"""Conservative same-message resolution of generic project references."""
import re

from app.schemas.analysis import FactExtraction, LLMFactItem

_GENERIC = {"layihə", "layihəsi", "layihənin", "project", "проект", "проекта", "проекту"}
_GENERIC_MENTION = re.compile(r"\b(?:layihə\w*|project\w*|проект\w*)\b", re.IGNORECASE)
_GENERIC_CONTEXT = re.compile(r"\b(?:another|other|different|new|başqa|digər|yeni|друг\w*|нов\w*|иные?)\s+(?:project|layihə\w*|проект\w*)", re.IGNORECASE)
_NAMED_PATTERNS = (
    re.compile(r"\b(?P<name>[\w-]+)\s+layihə\w*", re.UNICODE | re.IGNORECASE),
    re.compile(r"\b(?P<name>[A-Z][\w-]*)\s+project\b", re.UNICODE | re.IGNORECASE),
    re.compile(r"\b(?i:проект)\w*\s+(?P<name>[А-ЯЁA-ZƏÖÜĞŞÇİ][\w-]*)", re.UNICODE),
)
_EN_STOPWORDS = {"the", "a", "an", "this", "that", "another", "other", "different", "our", "their", "each"}
_AZ_STOPWORDS = {"bu", "həmin", "bir", "başqa", "digər"}


def is_generic_project(name: str) -> bool:
    """Recognize project category labels without creating shared identities."""
    normalized = name.strip().casefold()
    return normalized in _GENERIC or normalized in {
        "the project", "this project", "that project", "a project", "another project",
        "bu layihə", "həmin layihə", "başqa layihə", "digər layihə",
        "этот проект", "тот проект", "другой проект", "этого проекта",
    }


def resolve_project_reference(
    source: str, evidence: str, facts: list[FactExtraction] | list[LLMFactItem],
) -> str | None:
    """Resolve only a single explicit project preceding a unique evidence span."""
    position = source.find(evidence)
    if (position < 0 or source.find(evidence, position + 1) >= 0
            or not _GENERIC_MENTION.search(evidence) or _GENERIC_CONTEXT.search(source)):
        return None

    names: set[str] = set()
    for pattern_index, pattern in enumerate(_NAMED_PATTERNS):
        for match in pattern.finditer(source):
            name = match.group("name").casefold()
            if pattern_index == 0 and name in _AZ_STOPWORDS:
                continue
            if pattern_index == 1 and name in _EN_STOPWORDS:
                continue
            names.add(name)
    if len(names) != 1:
        return None
    candidates: dict[str, str] = {}
    from app.services.analysis_service import is_fact_entity_grounded

    for fact in facts:
        if fact.entity_type != "project" or not fact.entity_name or is_generic_project(fact.entity_name):
            continue
        fact_position = source.find(fact.evidence)
        if fact_position < 0 or fact_position >= position or source.find(fact.evidence, fact_position + 1) >= 0:
            continue
        if not is_fact_entity_grounded(fact.entity_name, fact.evidence):
            continue
        tokens = set(re.findall(r"\w+", fact.entity_name.casefold()))
        if not names.issubset(tokens):
            continue
        candidates[fact.entity_name.casefold()] = fact.entity_name.strip()
    return next(iter(candidates.values())) if len(candidates) == 1 else None
