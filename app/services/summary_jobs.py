"""Redis-backed asynchronous summary job manager with bounded GPU concurrency."""
import asyncio
from functools import lru_cache
import json
import logging
import uuid

from fastapi import Depends
import redis.asyncio as aioredis

from app.core.config import Settings, get_settings
from app.core.exceptions import LLMOutputValidationError, LLMTimeoutError, LLMUnavailableError
from app.database.postgres import get_sessionmaker
from app.schemas.dashboard import SummaryRequest
from app.services.dashboard_service import generate_summary

logger = logging.getLogger(__name__)

_ACTIVE_TASKS: set[asyncio.Task] = set()
_GPU_SEMAPHORE = asyncio.Semaphore(1)

_ERROR_MESSAGES = {
    "llm_timeout": "AI modeli vaxtında cavab vermədi. Daha qısa tarix aralığı seçib yenidən cəhd edin.",
    "llm_unavailable": "Yerli AI xidməti (Ollama) hazırda əlçatan deyil.",
    "llm_validation_error": "AI cavabı gözlənilən struktura uyğun gəlmədi. Yenidən cəhd edin.",
    "summary_failed": "Xülasə hazırlanarkən xəta baş verdi. Yenidən cəhd edin.",
}


class SummaryJobManager:
    """Tracks dashboard summary jobs in Redis and runs them in-process without Celery."""

    def __init__(
        self,
        redis_client=None,
        settings: Settings | None = None,
        runner=None,
    ) -> None:
        self._s = settings or get_settings()
        self._redis = redis_client or aioredis.from_url(self._s.redis_url, decode_responses=True)
        self._runner = runner
        self._tasks: set[asyncio.Task] = _ACTIVE_TASKS

    @staticmethod
    def _key(task_id: str) -> str:
        return f"summary:job:{task_id}"

    async def _write(self, task_id: str, state: dict) -> None:
        await self._redis.set(
            self._key(task_id),
            json.dumps(state, ensure_ascii=False),
            ex=self._s.summary_job_ttl_seconds,
        )

    async def submit(self, tenant_id: str, user_id: str, payload: SummaryRequest) -> str:
        task_id = str(uuid.uuid4())
        initial = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "status": "queued",
            "stage": "queued",
            "progress_done": 0,
            "progress_total": 0,
            "error_code": None,
            "error_message": None,
            "result": None,
        }
        await self._write(task_id, initial)
        task = asyncio.create_task(self._run(task_id, tenant_id, user_id, payload))
        _ACTIVE_TASKS.add(task)
        task.add_done_callback(_ACTIVE_TASKS.discard)
        return task_id

    async def get(self, task_id: str, tenant_id: str, user_id: str) -> dict | None:
        raw = await self._redis.get(self._key(task_id))
        if not raw:
            return None
        state = json.loads(raw)
        if state.get("tenant_id") != tenant_id or state.get("user_id") != user_id:
            return None
        return state

    async def _run(self, task_id: str, tenant_id: str, user_id: str, payload: SummaryRequest) -> None:
        base = {"tenant_id": tenant_id, "user_id": user_id}

        async def _progress(stage: str, done: int, total: int) -> None:
            await self._write(task_id, {
                **base,
                "status": "processing",
                "stage": stage,
                "progress_done": done,
                "progress_total": total,
                "error_code": None,
                "error_message": None,
                "result": None,
            })

        try:
            async with _GPU_SEMAPHORE:
                await _progress("loading_messages", 0, 0)
                if self._runner is not None:
                    result = await self._runner(tenant_id, user_id, payload, _progress)
                else:
                    session = get_sessionmaker()()
                    result = await generate_summary(
                        session, tenant_id, user_id, payload, settings=self._s, progress_cb=_progress,
                    )
            await self._write(task_id, {
                **base,
                "status": "completed",
                "stage": "completed",
                "progress_done": 1,
                "progress_total": 1,
                "error_code": None,
                "error_message": None,
                "result": result,
            })
        except LLMTimeoutError:
            await self._fail(task_id, base, "llm_timeout")
        except LLMUnavailableError:
            await self._fail(task_id, base, "llm_unavailable")
        except LLMOutputValidationError:
            await self._fail(task_id, base, "llm_validation_error")
        except Exception as exc:
            logger.warning("Summary job %s failed (%s)", task_id, type(exc).__name__)
            await self._fail(task_id, base, "summary_failed")

    async def _fail(self, task_id: str, base: dict, error_code: str) -> None:
        try:
            await self._write(task_id, {
                **base,
                "status": "failed",
                "stage": "failed",
                "progress_done": 0,
                "progress_total": 0,
                "error_code": error_code,
                "error_message": _ERROR_MESSAGES.get(error_code, _ERROR_MESSAGES["summary_failed"]),
                "result": None,
            })
        except Exception:
            logger.warning("Failed to persist failure state for summary job %s", task_id)


@lru_cache
def _cached_manager() -> SummaryJobManager:
    return SummaryJobManager()


def get_summary_jobs(settings: Settings = Depends(get_settings)) -> SummaryJobManager:
    return _cached_manager()
