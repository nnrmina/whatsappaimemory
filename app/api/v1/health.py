"""Health endpoint. Reports dependency status; 'ok' only if all are reachable."""
import httpx
from fastapi import APIRouter

from app.core.config import get_settings
from app.database.postgres import check_postgres
from app.database.qdrant import check_qdrant
from app.database.redis import check_redis

router = APIRouter(tags=["health"])


async def check_ollama() -> bool:
    try:
        async with httpx.AsyncClient(timeout=2) as c:
            r = await c.get(f"{get_settings().ollama_base_url}/api/tags")
            return r.status_code == 200
    except Exception:
        return False


@router.get("/health")
async def health() -> dict:
    deps = {
        "postgres": await check_postgres(),
        "qdrant": await check_qdrant(),
        "redis": await check_redis(),
        "ollama": await check_ollama(),
    }
    return {
        "status": "ok" if all(deps.values()) else "degraded",
        "dependencies": {k: "up" if v else "down" for k, v in deps.items()},
    }
