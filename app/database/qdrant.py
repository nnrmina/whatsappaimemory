"""Qdrant client factory and health check."""
from functools import lru_cache

from qdrant_client import AsyncQdrantClient

from app.core.config import get_settings


@lru_cache
def get_qdrant() -> AsyncQdrantClient:
    return AsyncQdrantClient(url=get_settings().qdrant_url)


async def check_qdrant() -> bool:
    try:
        await get_qdrant().get_collections()
        return True
    except Exception:
        return False
