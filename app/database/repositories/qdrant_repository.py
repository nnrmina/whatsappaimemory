"""Qdrant vector memory repository with strict tenant filtering and deterministic IDs."""
import uuid
from datetime import datetime

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    HasIdCondition,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    Range,
    VectorParams,
    WriteOrdering,
)

from app.core.config import Settings, get_settings
from app.core.exceptions import VectorStoreError
from app.database.qdrant import get_qdrant

_POINT_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def deterministic_point_id(
    tenant_id: str,
    user_id: str,
    source_message_id: uuid.UUID | str,
    memory_type: str,
    index: int,
) -> uuid.UUID:
    """Stable UUIDv5 so retries and re-syncs overwrite the exact same Qdrant point."""
    key = f"{tenant_id}:{user_id}:{source_message_id}:{memory_type}:{index}"
    return uuid.uuid5(_POINT_NAMESPACE, key)


class QdrantMemoryRepository:
    """Manages `conversation_memories` collection, payload indexes, and tenant-scoped search."""

    def __init__(
        self,
        client: AsyncQdrantClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._s = settings or get_settings()
        self._client = client or get_qdrant()
        self._collection = self._s.qdrant_collection
        self._dim = self._s.embedding_dim

    async def ensure_collection(self) -> None:
        """Create collection (COSINE, 1024-dim) and payload indexes if missing."""
        try:
            if not await self._client.collection_exists(self._collection):
                try:
                    await self._client.create_collection(
                        collection_name=self._collection,
                        vectors_config=VectorParams(size=self._dim, distance=Distance.COSINE),
                    )
                except Exception:
                    if not await self._client.collection_exists(self._collection):
                        raise
            existing = (await self._client.get_collection(self._collection)).payload_schema
            for field, schema in (
                ("tenant_id", PayloadSchemaType.KEYWORD),
                ("user_id", PayloadSchemaType.KEYWORD),
                ("conversation_id", PayloadSchemaType.KEYWORD),
                ("sender", PayloadSchemaType.KEYWORD),
                ("memory_type", PayloadSchemaType.KEYWORD),
                ("language", PayloadSchemaType.KEYWORD),
                ("source_message_id", PayloadSchemaType.KEYWORD),
                ("message_timestamp", PayloadSchemaType.INTEGER),
            ):
                if field in existing:
                    continue
                await self._client.create_payload_index(
                    collection_name=self._collection,
                    field_name=field,
                    field_schema=schema,
                )
        except Exception as exc:
            raise VectorStoreError(f"qdrant collection setup failed: {type(exc).__name__}") from exc

    async def upsert_points(self, points: list[PointStruct]) -> None:
        if not points:
            return
        try:
            await self._client.upsert(collection_name=self._collection, points=points, wait=True,
                                      ordering=WriteOrdering.STRONG)
        except Exception as exc:
            raise VectorStoreError(f"qdrant upsert failed: {type(exc).__name__}") from exc

    async def delete_by_point_ids(
        self, tenant_id: str, user_id: str, source_message_id: uuid.UUID,
        point_ids: list[str],
    ) -> None:
        if point_ids:
            await self._delete(tenant_id, user_id, source_message_id, point_ids)

    async def delete_by_message(
        self, tenant_id: str, user_id: str, source_message_id: uuid.UUID,
    ) -> int:
        return await self._delete(tenant_id, user_id, source_message_id)

    async def _delete(
        self, tenant_id: str, user_id: str, source_message_id: uuid.UUID,
        point_ids: list[str] | None = None,
    ) -> int:
        must = [
            FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id)),
            FieldCondition(key="user_id", match=MatchValue(value=user_id)),
            FieldCondition(key="source_message_id", match=MatchValue(value=str(source_message_id))),
        ]
        if point_ids is not None:
            must.append(HasIdCondition(has_id=point_ids))
        try:
            if not await self._client.collection_exists(self._collection):
                return 0
            selector = Filter(must=must)
            count = 0
            if point_ids is None:
                result = await self._client.count(self._collection, count_filter=selector, exact=True)
                count = result.count
            await self._client.delete(
                collection_name=self._collection, points_selector=selector,
                wait=True, ordering=WriteOrdering.STRONG,
            )
            return count
        except Exception as exc:
            raise VectorStoreError(f"qdrant delete failed: {type(exc).__name__}") from exc

    async def search(
        self,
        *,
        tenant_id: str,
        user_id: str,
        query_vector: list[float],
        conversation_id: str | None = None,
        sender: str | None = None,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        memory_types: list[str] | None = None,
        language: str | None = None,
        limit: int = 10,
    ) -> list[dict]:
        """Dense cosine similarity search strictly scoped to `(tenant_id, user_id)`."""
        must: list[FieldCondition] = [
            FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id)),
            FieldCondition(key="user_id", match=MatchValue(value=user_id)),
        ]
        if conversation_id:
            must.append(FieldCondition(key="conversation_id", match=MatchValue(value=conversation_id)))
        if sender:
            must.append(FieldCondition(key="sender", match=MatchValue(value=sender)))
        if language:
            must.append(FieldCondition(key="language", match=MatchValue(value=language)))
        if memory_types:
            must.append(FieldCondition(key="memory_type", match=MatchAny(any=memory_types)))
        if date_from is not None or date_to is not None:
            must.append(
                FieldCondition(
                    key="message_timestamp",
                    range=Range(
                        gte=int(date_from.timestamp()) if date_from else None,
                        lte=int(date_to.timestamp()) if date_to else None,
                    ),
                )
            )
        try:
            res = await self._client.query_points(
                collection_name=self._collection,
                query=query_vector,
                query_filter=Filter(must=must),
                limit=limit,
                with_payload=True,
            )
        except Exception as exc:
            raise VectorStoreError(f"qdrant search failed: {type(exc).__name__}") from exc

        hits: list[dict] = []
        for p in res.points:
            pl = p.payload or {}
            hits.append(
                {
                    "point_id": str(p.id),
                    "score": float(p.score),
                    "memory_type": pl.get("memory_type", ""),
                    "source_message_id": pl.get("source_message_id", ""),
                    "conversation_id": pl.get("conversation_id", ""),
                    "sender": pl.get("sender", ""),
                    "language": pl.get("language"),
                    "message_timestamp": int(pl.get("message_timestamp", 0)),
                    "text": pl.get("text", ""),
                    "evidence": pl.get("evidence"),
                }
            )
        return hits
