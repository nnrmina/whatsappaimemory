"""Source-grounded multilingual RAG orchestration service (Phase 5)."""
import time

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.database.repositories.memory_repository import MemoryRepository
from app.prompts.rag import RAG_SYSTEM_PROMPT, build_rag_user_prompt
from app.schemas.rag import (
    AssembledEvidence,
    ChatRequest,
    ChatResponse,
    CitationOut,
    RAGLLMResponse,
    RAGTimings,
    RetrievalMetadata,
)
from app.services.evidence_assembler import EvidenceAssembler
from app.services.hybrid_retrieval_service import HybridRetrievalService
from app.services.llm_service import LLMService
from app.services.query_understanding_service import QueryUnderstandingService

_NOT_FOUND_MSG = {
    "az": "Saxlanılmış yaddaşda bu suala aid etibarlı məlumat tapılmadı.",
    "en": "No reliable information matching your question was found in stored memory.",
    "ru": "В сохранённой памяти не найдено достоверной информации по вашему вопросу.",
}

_NON_QUERY_MSG = {
    "az": "Bu sorğu məlumat axtarışı deyil (yeni qeyd, düzəliş və ya silmə sorğusudur). Çat sorğusu yaddaşı avtomatik dəyişdirmir.",
    "en": "This input is not a memory lookup query (it looks like new data, a correction, or a deletion request). Chat queries do not modify stored memory.",
    "ru": "Этот запрос не является поиском по памяти (похоже на добавление, исправление или удаление). Чат-запросы не изменяют память автоматически.",
}


def _to_citation(item: AssembledEvidence) -> CitationOut:
    label = f"{item.sender} · {item.message_timestamp.strftime('%d.%m.%Y')}"
    return CitationOut(
        citation_id=item.citation_id,
        source_message_id=item.source_message_id,
        external_message_id=item.external_message_id,
        conversation_id=item.conversation_id,
        sender=item.sender,
        message_timestamp=item.message_timestamp,
        memory_type=item.memory_type,
        evidence_text=item.evidence_text,
        confirmation_status=item.confirmation_status,
        temporal_status=item.temporal_status,
        whatsapp_label=label,
    )


class RAGService:
    """End-to-end source-grounded RAG pipeline: Query -> Hybrid Retrieval -> Assembly -> Qwen3."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        llm_service: LLMService | None = None,
        retrieval_service: HybridRetrievalService | None = None,
        query_service: QueryUnderstandingService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._s = settings or get_settings()
        self._session = session
        self._repo = MemoryRepository(session)
        self._llm = llm_service or LLMService(settings=self._s)
        self._retrieval = retrieval_service or HybridRetrievalService(session, settings=self._s)
        self._qu = query_service or QueryUnderstandingService()
        self._assembler = EvidenceAssembler(max_items=self._s.rag_max_evidence_items)

    async def answer(self, tenant_id: str, user_id: str, req: ChatRequest) -> ChatResponse:
        t_start = time.perf_counter()
        use_think = self._s.ollama_think if req.think is None else req.think
        strategy = req.retrieval.strategy if req.retrieval else "hybrid"

        # 1. Query Understanding (grounded in tenant's existing entities)
        t_qu0 = time.perf_counter()
        known_entities = await self._repo.list_entity_names(tenant_id, user_id)
        parsed = self._qu.parse(
            req.question,
            known_entities=known_entities,
            reference_date=req.reference_date,
        )
        t_qu = time.perf_counter() - t_qu0

        ans_lang = "az" if parsed.language == "mixed" else parsed.language

        # Guard: do not treat non-query instructions as memory lookup or mutation
        if parsed.action_kind != "memory_query":
            t_tot = time.perf_counter() - t_start
            return ChatResponse(
                answer=_NON_QUERY_MSG.get(ans_lang, _NON_QUERY_MSG["az"]),
                answer_language=ans_lang,
                abstained=True,
                uncertainty_note=f"query_classified_as:{parsed.action_kind}",
                citations=[],
                query_analysis=parsed,
                retrieval_metadata=RetrievalMetadata(
                    strategy=strategy,
                    total_candidates=0,
                    evidence_count=0,
                    qdrant_hits=0,
                    postgres_hits=0,
                    lexical_hits=0,
                    has_conflicts=False,
                ),
                timings=RAGTimings(
                    query_understanding_seconds=round(t_qu, 4),
                    embedding_seconds=0.0,
                    postgres_seconds=0.0,
                    qdrant_seconds=0.0,
                    assembly_seconds=0.0,
                    llm_seconds=0.0,
                    total_seconds=round(t_tot, 4),
                ),
                model=self._llm.model_name,
                think=use_think,
                warnings=[f"non_query_input:{parsed.action_kind}"],
            )

        # 2. Hybrid Retrieval
        ret_out = await self._retrieval.retrieve(
            tenant_id=tenant_id,
            user_id=user_id,
            parsed=parsed,
            config=req.retrieval,
            conversation_id=req.conversation_id,
            contact=req.contact,
        )

        # 3. Evidence Assembly
        t_asm0 = time.perf_counter()
        bundle = self._assembler.assemble(
            tenant_id=tenant_id,
            user_id=user_id,
            parsed=parsed,
            retrieval=ret_out,
        )
        t_asm = time.perf_counter() - t_asm0

        total_cands = ret_out.qdrant_count + ret_out.postgres_count + ret_out.lexical_count
        ret_meta = RetrievalMetadata(
            strategy=strategy,
            total_candidates=total_cands,
            evidence_count=len(bundle.items),
            qdrant_hits=ret_out.qdrant_count,
            postgres_hits=ret_out.postgres_count,
            lexical_hits=ret_out.lexical_count,
            has_conflicts=bundle.has_conflicts,
            stale_outbox_pending=bundle.stale_outbox_pending,
        )

        # 4. Abstain deterministically when no evidence was retrieved
        if not bundle.items:
            t_tot = time.perf_counter() - t_start
            return ChatResponse(
                answer=_NOT_FOUND_MSG.get(ans_lang, _NOT_FOUND_MSG["az"]),
                answer_language=ans_lang,
                abstained=True,
                uncertainty_note="no_matching_evidence",
                citations=[],
                query_analysis=parsed,
                retrieval_metadata=ret_meta,
                timings=RAGTimings(
                    query_understanding_seconds=round(t_qu, 4),
                    embedding_seconds=round(ret_out.embedding_seconds, 4),
                    postgres_seconds=round(ret_out.postgres_seconds, 4),
                    qdrant_seconds=round(ret_out.qdrant_seconds, 4),
                    assembly_seconds=round(t_asm, 4),
                    llm_seconds=0.0,
                    total_seconds=round(t_tot, 4),
                ),
                model=self._llm.model_name,
                think=use_think,
                warnings=bundle.warnings,
            )

        # 5. Source-grounded Answer Generation with Qwen3 14B
        user_prompt = build_rag_user_prompt(req.question, parsed, bundle)
        t_llm0 = time.perf_counter()
        llm_out, raw, _attempts = await self._llm.generate_structured(
            system_prompt=RAG_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema_model=RAGLLMResponse,
            think=use_think,
        )
        t_llm = raw.eval_seconds if raw.eval_seconds > 0 else (time.perf_counter() - t_llm0)

        # Verify citations against assembled evidence (never allow fabricated citation IDs)
        by_cid = {it.citation_id: it for it in bundle.items}
        verified_citations: list[CitationOut] = []
        seen_cids: set[str] = set()
        for cid in llm_out.used_citation_ids:
            clean_cid = cid.strip().lstrip("[").rstrip("]")
            if clean_cid in by_cid and clean_cid not in seen_cids:
                seen_cids.add(clean_cid)
                verified_citations.append(_to_citation(by_cid[clean_cid]))

        warnings = list(bundle.warnings)
        if not llm_out.abstained and not verified_citations and bundle.items:
            # Attach top supporting evidence if model omitted citation IDs despite answering
            verified_citations = [_to_citation(bundle.items[0])]
            warnings.append("citation_fallback_attached")

        t_tot = time.perf_counter() - t_start
        tps = (
            round(raw.eval_count / raw.eval_seconds, 2)
            if raw.eval_seconds > 0 and raw.eval_count > 0
            else None
        )

        return ChatResponse(
            answer=llm_out.answer,
            answer_language=llm_out.answer_language,
            abstained=llm_out.abstained,
            uncertainty_note=llm_out.uncertainty_note,
            citations=[] if llm_out.abstained else verified_citations,
            query_analysis=parsed,
            retrieval_metadata=ret_meta,
            timings=RAGTimings(
                query_understanding_seconds=round(t_qu, 4),
                embedding_seconds=round(ret_out.embedding_seconds, 4),
                postgres_seconds=round(ret_out.postgres_seconds, 4),
                qdrant_seconds=round(ret_out.qdrant_seconds, 4),
                assembly_seconds=round(t_asm, 4),
                llm_seconds=round(t_llm, 4),
                total_seconds=round(t_tot, 4),
                eval_count=raw.eval_count,
                tokens_per_second=tps,
            ),
            model=raw.model,
            think=use_think,
            warnings=warnings,
        )
