"""Hybrid retrieval combining Qdrant dense BGE-M3 search and PostgreSQL structured/lexical queries."""
import logging
import time
import uuid
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.exceptions import EmbeddingError, VectorStoreError
from app.database.repositories.memory_repository import MemoryRepository
from app.database.repositories.qdrant_repository import QdrantMemoryRepository
from app.schemas.rag import ParsedQuery, RetrievalConfig
from app.services.embedding_service import EmbeddingService
from app.services.memory_ingestion_service import MemoryIngestionService

logger = logging.getLogger(__name__)


@dataclass
class RetrievalOutput:
    qdrant_hits: list[dict]
    pg_messages: dict[uuid.UUID, object]
    structured: dict
    qdrant_count: int
    postgres_count: int
    lexical_count: int
    embedding_seconds: float
    postgres_seconds: float
    qdrant_seconds: float
    stale_outbox_pending: bool
    warnings: list[str]


class HybridRetrievalService:
    """Executes configurable tenant-isolated hybrid retrieval with graceful degradation."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        embedding_service: EmbeddingService | None = None,
        qdrant_repo: QdrantMemoryRepository | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._s = settings or get_settings()
        self._session = session
        self._repo = MemoryRepository(session)
        self._embed = embedding_service or EmbeddingService(settings=self._s)
        self._qdrant = qdrant_repo or QdrantMemoryRepository(settings=self._s)

    async def retrieve(
        self,
        *,
        tenant_id: str,
        user_id: str,
        parsed: ParsedQuery,
        config: RetrievalConfig | None = None,
        conversation_id: str | None = None,
        contact: str | None = None,
    ) -> RetrievalOutput:
        cfg = config or RetrievalConfig()
        top_k = cfg.top_k or self._s.rag_default_top_k
        sim_thresh = (
            cfg.similarity_threshold
            if cfg.similarity_threshold is not None
            else self._s.rag_similarity_threshold
        )
        cand_limit = cfg.candidate_limit or self._s.rag_candidate_limit
        strategy = cfg.strategy

        eff_conv = cfg.conversation_id or conversation_id
        eff_contact = cfg.contact or contact
        eff_date_from = cfg.date_from or parsed.date_from
        eff_date_to = cfg.date_to or parsed.date_to
        eff_mem_types = cfg.memory_types or (parsed.requested_memory_types or None)
        eff_lang = cfg.language

        warnings: list[str] = []
        stale_outbox = False

        # Task 12: Bounded automatic outbox recovery before retrieval
        if self._s.rag_auto_recover_outbox:
            pending = await self._repo.get_pending_outbox(tenant_id, user_id, limit=25)
            if pending:
                try:
                    ing = MemoryIngestionService(
                        self._session,
                        embedding_service=self._embed,
                        qdrant_repo=self._qdrant,
                        settings=self._s,
                    )
                    retry_res = await ing.retry_pending_outbox(tenant_id, user_id, limit=25)
                    if retry_res.failed > 0:
                        stale_outbox = True
                        warnings.append("stale_outbox_pending")
                except Exception:
                    await self._session.rollback()
                    stale_outbox = True
                    warnings.append("stale_outbox_pending")

        # 1. PostgreSQL structured + lexical retrieval
        t_pg0 = time.perf_counter()
        structured: dict = {
            "entity_msgs": [],
            "lexical_msgs": [],
            "fact_rows": [],
            "action_rows": [],
            "decision_rows": [],
            "proposal_rows": [],
        }
        if strategy in ("hybrid", "structured_only"):
            try:
                structured = await self._repo.search_structured_candidates(
                    tenant_id,
                    user_id,
                    entity_names=parsed.entities or None,
                    keywords=parsed.keywords or None,
                    conversation_id=eff_conv,
                    sender=eff_contact,
                    date_from=eff_date_from,
                    date_to=eff_date_to,
                    language=eff_lang,
                    action_status=parsed.action_status_filter,
                    limit=cand_limit,
                )
            except Exception as exc:
                logger.warning("PostgreSQL structured retrieval failed: %s", type(exc).__name__)
                warnings.append("postgres_retrieval_failed")
        t_pg = time.perf_counter() - t_pg0

        # 2. Qdrant dense vector search with BGE-M3
        t_emb = 0.0
        t_qd = 0.0
        qdrant_hits: list[dict] = []
        if strategy in ("hybrid", "dense_only"):
            try:
                t_e0 = time.perf_counter()
                q_vec = await self._embed.embed_one(parsed.raw_query)
                t_emb = time.perf_counter() - t_e0

                t_q0 = time.perf_counter()
                raw_hits = await self._qdrant.search(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    query_vector=q_vec,
                    conversation_id=eff_conv,
                    sender=eff_contact,
                    date_from=eff_date_from,
                    date_to=eff_date_to,
                    memory_types=eff_mem_types,
                    language=eff_lang,
                    limit=max(cand_limit, top_k * 2),
                )
                t_qd = time.perf_counter() - t_q0
                qdrant_hits = [h for h in raw_hits if h["score"] >= sim_thresh]
            except (EmbeddingError, VectorStoreError) as exc:
                logger.warning("Vector retrieval unavailable (%s); falling back to structured", exc.code)
                warnings.append(f"vector_retrieval_unavailable:{exc.code}")

        # 3. Hydrate and verify PostgreSQL source messages for Qdrant hits (filters out deleted msgs)
        qdrant_hits = await self._repo.filter_active_vector_hits(tenant_id, user_id, qdrant_hits)
        q_msg_ids: list[uuid.UUID] = []
        for h in qdrant_hits:
            try:
                q_msg_ids.append(uuid.UUID(h["source_message_id"]))
            except (ValueError, KeyError):
                continue
        pg_messages = await self._repo.fetch_messages_map(tenant_id, user_id, q_msg_ids)

        pg_count = (
            len(structured["entity_msgs"])
            + len(structured["fact_rows"])
            + len(structured["action_rows"])
            + len(structured["decision_rows"])
            + len(structured["proposal_rows"])
        )
        lex_count = len(structured["lexical_msgs"])

        return RetrievalOutput(
            qdrant_hits=qdrant_hits,
            pg_messages=pg_messages,
            structured=structured,
            qdrant_count=len(qdrant_hits),
            postgres_count=pg_count,
            lexical_count=lex_count,
            embedding_seconds=t_emb,
            postgres_seconds=t_pg,
            qdrant_seconds=t_qd,
            stale_outbox_pending=stale_outbox,
            warnings=warnings,
        )
