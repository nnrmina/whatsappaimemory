"""Redis client factory and health check."""
from functools import lru_cache

from redis.asyncio import Redis

from app.core.config import get_settings


@lru_cache
def get_redis() -> Redis:
    return Redis.from_url(get_settings().redis_url)


async def check_redis() -> bool:
    try:
        return bool(await get_redis().ping())
    except Exception:
        return False
