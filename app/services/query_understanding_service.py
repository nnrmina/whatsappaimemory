"""Multilingual deterministic + DB-grounded query understanding service (Phase 5)."""
import calendar
import re
from datetime import date, datetime, time, timedelta, timezone

from app.database.repositories.memory_repository import normalize_name
from app.schemas.rag import ParsedQuery, QueryActionKind, TemporalFocus

_CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁ]")
_AZ_SPECIAL_RE = re.compile(r"[əƏçÇğĞıİöÖşŞüÜ]")
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_WORD_RE = re.compile(r"[\w]+")

_AZ_STOPWORDS = {
    "nə", "kim", "hansı", "nədir", "vaxt", "harada", "niyə", "necə", "var", "yox",
    "idi", "oldu", "olub", "haqqında", "ilə", "üçün", "görə", "də", "da", "ki", "bu", "o",
    "biz", "mən", "sən", "onlar", "keçən", "sonuncu", "hazırkı", "əvvəlki",
    "danışmışdıq", "tamamlamadığı", "qədərdir", "dəyişdi", "söhbət",
}
_EN_HINTS = {"what", "who", "when", "where", "which", "how", "did", "was", "were", "is", "are", "the", "last", "latest", "budget", "decisions", "tasks", "changed"}

_MONTHS = {
    "january": 1, "yanvar": 1, "январ": 1,
    "february": 2, "fevral": 2, "феврал": 2,
    "march": 3, "mart": 3, "март": 3,
    "april": 4, "aprel": 4, "апрел": 4,
    "may": 5, "май": 5, "мая": 5,
    "june": 6, "iyun": 6, "июн": 6,
    "july": 7, "iyul": 7, "июл": 7,
    "august": 8, "avqust": 8, "август": 8,
    "september": 9, "sentyabr": 9, "сентябр": 9,
    "october": 10, "oktyabr": 10, "октябр": 10,
    "november": 11, "noyabr": 11, "ноябр": 11,
    "december": 12, "dekabr": 12, "декабр": 12,
}


def _day_bounds(d_start: date, d_end: date | None = None) -> tuple[datetime, datetime]:
    end_d = d_end or d_start
    return (
        datetime.combine(d_start, time.min, tzinfo=timezone.utc),
        datetime.combine(end_d, time.max, tzinfo=timezone.utc),
    )


class QueryUnderstandingService:
    """Parses multilingual queries into structured retrieval constraints without inventing data."""

    def detect_language(self, text: str) -> str:
        has_cyr = bool(_CYRILLIC_RE.search(text))
        has_az = bool(_AZ_SPECIAL_RE.search(text))
        tokens = set(_WORD_RE.findall(normalize_name(text)))
        has_az_word = bool(tokens & _AZ_STOPWORDS)
        has_en_word = bool(tokens & _EN_HINTS)

        if has_cyr and (has_az or has_az_word):
            return "mixed"
        if has_cyr:
            return "ru"
        if (has_az or has_az_word) and has_en_word:
            return "mixed"
        if has_az or has_az_word:
            return "az"
        if has_en_word:
            return "en"
        return "az"

    def parse(
        self,
        question: str,
        *,
        known_entities: list[str] | None = None,
        reference_date: date | None = None,
    ) -> ParsedQuery:
        ref = reference_date or date.today()
        normed = normalize_name(question)
        lang = self.detect_language(question)

        action_kind = self._detect_action_kind(normed)
        temporal_focus = self._detect_temporal_focus(normed)
        date_from, date_to, rel_expr = self._parse_dates(normed, ref)
        mem_types, action_status = self._detect_memory_types(normed)
        entities = self._match_entities(question, normed, known_entities or [])
        keywords = self._extract_keywords(normed, entities)
        multi_ev = (
            temporal_focus == "comparison"
            or any(k in normed for k in ("hamısı", "bütün", "all", "every", "все", "changes", "dəyişdi", "изменилось"))
            or len(mem_types) > 1
        )
        intent = self._detect_intent(action_kind, temporal_focus, mem_types, normed)

        return ParsedQuery(
            raw_query=question,
            action_kind=action_kind,
            intent=intent,
            language=lang,  # type: ignore[arg-type]
            entities=entities,
            keywords=keywords,
            requested_memory_types=mem_types,
            temporal_focus=temporal_focus,
            date_from=date_from,
            date_to=date_to,
            relative_time_expression=rel_expr,
            multi_evidence_required=multi_ev,
            action_status_filter=action_status,
        )

    @staticmethod
    def _detect_action_kind(normed: str) -> QueryActionKind:
        if any(k in normed for k in ("yaddaşa yaz", "yadda saxla:", "save this:", "запомни:")):
            return "new_information"
        if any(k in normed for k in ("düzəliş et", "səhvdir, düzəlt", "correct this:", "исправь")):
            return "correction"
        if any(
            k in normed
            for k in (
                "mesajı sil",
                "mesajımı sil",
                "son mesajı sil",
                "yaddaşı sil",
                "delete message",
                "delete my last message",
                "forget this",
                "удали сообщение",
            )
        ):
            return "deletion_request"
        return "memory_query"

    @staticmethod
    def _detect_temporal_focus(normed: str) -> TemporalFocus:
        if any(k in normed for k in ("nə dəyişdi", "dəyişiklik", "what changed", "tarixçə", "history", "что изменилось", "история")):
            return "comparison"
        if any(k in normed for k in ("əvvəlki", "ilk ", "köhnə", "original", "previous", "earlier", "first ", "предыдущ", "первоначальн", "раньше")):
            return "historical"
        if any(k in normed for k in ("hazırkı", "indiki", "sonuncu", "cari", "latest", "current", "confirmed", "текущ", "последн", "актуальн")):
            return "current"
        return "any"

    @staticmethod
    def _parse_dates(normed: str, ref: date) -> tuple[datetime | None, datetime | None, str | None]:
        iso_m = _ISO_DATE_RE.search(normed)
        if iso_m:
            try:
                d = date.fromisoformat(iso_m.group(1))
                return (*_day_bounds(d), iso_m.group(1))
            except ValueError:
                pass

        if any(k in normed for k in ("dünən", "yesterday", "вчера")):
            d = ref - timedelta(days=1)
            return (*_day_bounds(d), "yesterday/dünən/вчера")

        if any(k in normed for k in ("bu gün", "bugün", "today", "сегодня")):
            return (*_day_bounds(ref), "today/bugün/сегодня")

        if any(k in normed for k in ("keçən həftə", "last week", "на прошлой неделе", "прошлую неделю")):
            # Previous calendar week Mon..Sun
            this_mon = ref - timedelta(days=ref.weekday())
            prev_mon = this_mon - timedelta(days=7)
            prev_sun = this_mon - timedelta(days=1)
            return (*_day_bounds(prev_mon, prev_sun), "last_week")

        if any(k in normed for k in ("keçən ay", "last month", "в прошлом месяце", "прошлый месяц")):
            first_this = ref.replace(day=1)
            last_prev = first_this - timedelta(days=1)
            first_prev = last_prev.replace(day=1)
            return (*_day_bounds(first_prev, last_prev), "last_month")

        if any(k in normed for k in ("son üç ay", "son 3 ay", "last 3 months", "последние 3 месяца")):
            return (*_day_bounds(ref - timedelta(days=90), ref), "last_3_months")

        # Concrete "17 noyabr" / "November 17" / "17 ноября"
        for m_name, m_num in _MONTHS.items():
            m = re.search(rf"\b(\d{{1,2}})\s+{m_name}\w*|\b{m_name}\w*\s+(\d{{1,2}})\b", normed)
            if m:
                day_num = int(m.group(1) or m.group(2))
                last_dom = calendar.monthrange(ref.year, m_num)[1]
                if 1 <= day_num <= last_dom:
                    d = date(ref.year, m_num, day_num)
                    return (*_day_bounds(d), m.group(0))

        return None, None, None

    @staticmethod
    def _detect_memory_types(normed: str) -> tuple[list[str], str | None]:
        types: list[str] = []
        action_status: str | None = None
        if any(k in normed for k in ("tapşırıq", "task", "todo", "задач", "поручен")):
            types.append("action_item")
            if any(k in normed for k in ("tamamlamadığı", "bitməmiş", "açıq", "pending", "open", "incomplete", "невыполнен")):
                action_status = "pending"
            elif any(k in normed for k in ("tamamlanmış", "bitmiş", "completed", "выполнен")):
                action_status = "completed"
        if any(k in normed for k in ("qərar", "razılaş", "decision", "decided", "approved", "решени", "договорил")):
            types.append("decision")
        if any(k in normed for k in ("büdcə", "qiymət", "məbləğ", "budget", "price", "cost", "бюджет", "цена", "стоимост")):
            types.append("fact")
        if any(k in normed for k in ("təklif", "proposal", "suggest", "предложен")):
            types.append("proposal")
        if any(k in normed for k in ("vəd", "söz ver", "öhdəlik", "promise", "commitment", "обеща")):
            types.append("commitment")
        return types, action_status

    @staticmethod
    def _match_entities(raw: str, normed: str, known_entities: list[str]) -> list[str]:
        matched: list[str] = []
        seen: set[str] = set()
        q_tokens = _WORD_RE.findall(normed)
        for ent in known_entities:
            ne = normalize_name(ent)
            if not ne or ne in seen:
                continue
            ent_tokens = [t for t in _WORD_RE.findall(ne) if len(t) >= 3]
            if not ent_tokens:
                continue
            if ne in normed or all(
                any(qt.startswith(et[: min(len(et), 5)]) for qt in q_tokens) for et in ent_tokens
            ):
                seen.add(ne)
                matched.append(ent)
        return matched

    @staticmethod
    def _extract_keywords(normed: str, entities: list[str]) -> list[str]:
        ent_words = {w for e in entities for w in _WORD_RE.findall(normalize_name(e))}
        stop = _AZ_STOPWORDS | _EN_HINTS | ent_words
        kws: list[str] = []
        for tok in _WORD_RE.findall(normed):
            if len(tok) >= 4 and tok not in stop and tok not in kws:
                kws.append(tok)
        return kws[:8]

    @staticmethod
    def _detect_intent(
        action_kind: QueryActionKind,
        temporal: TemporalFocus,
        mem_types: list[str],
        normed: str,
    ) -> str:
        if action_kind != "memory_query":
            return action_kind
        if temporal == "comparison":
            return "temporal_comparison"
        if "action_item" in mem_types:
            return "task_lookup"
        if "decision" in mem_types:
            return "decision_lookup"
        if "fact" in mem_types:
            return "fact_lookup"
        if any(k in normed for k in ("xülasə", "summary", "danışmışdıq", "обсуждали", "discussed")):
            return "conversation_summary"
        return "general_memory_lookup"
