"""Ollama LLM adapter and resilient structured-output service."""
import asyncio
import logging
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    LLMOutputValidationError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from app.schemas.analysis import RawLLMResponse
from app.services.llm_base import LLMAdapter

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class OllamaLLMAdapter:
    """Async Ollama `/api/chat` adapter for local structured JSON inference."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._s = settings or get_settings()
        self.model_name = self._s.ollama_model
        self._external_client = client

    def _client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        return httpx.AsyncClient(base_url=self._s.ollama_base_url, timeout=self._s.ollama_timeout_seconds)

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        think: bool,
    ) -> RawLLMResponse:
        body = {
            "model": self.model_name,
            "stream": False,
            "think": think,
            "format": json_schema,
            "keep_alive": self._s.ollama_keep_alive,
            "options": {
                "temperature": self._s.ollama_temperature,
                "top_p": self._s.ollama_top_p,
                "top_k": self._s.ollama_top_k,
                "num_ctx": self._s.ollama_num_ctx,
                "num_predict": self._s.ollama_num_predict,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            if self._external_client is not None:
                resp = await self._external_client.post(
                    "/api/chat", json=body, timeout=self._s.ollama_timeout_seconds
                )
            else:
                async with self._client() as client:
                    resp = await client.post("/api/chat", json=body)
            resp.raise_for_status()
            data = resp.json()
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("ollama request timed out") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMUnavailableError(f"ollama request failed: {type(exc).__name__}") from exc

        msg = data.get("message") or {}
        eval_ns = data.get("eval_duration") or 0
        return RawLLMResponse(
            content=msg.get("content") or "",
            thinking=msg.get("thinking") or "",
            model=data.get("model") or self.model_name,
            eval_count=int(data.get("eval_count") or 0),
            eval_seconds=float(eval_ns) / 1e9 if eval_ns else 0.0,
            done_reason=data.get("done_reason"),
        )

    async def unload(self) -> None:
        """Ask Ollama to unload the model from GPU memory."""
        body = {"model": self.model_name, "keep_alive": 0}
        try:
            if self._external_client is not None:
                await self._external_client.post("/api/generate", json=body, timeout=30.0)
            else:
                async with httpx.AsyncClient(base_url=self._s.ollama_base_url, timeout=30.0) as client:
                    await client.post("/api/generate", json=body)
        except httpx.HTTPError:
            logger.warning("Failed to unload Ollama model %s", self.model_name)


class LLMService:
    """Executes structured LLM calls with schema validation and bounded retries."""

    def __init__(
        self,
        adapter: LLMAdapter | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._s = settings or get_settings()
        self._adapter = adapter or OllamaLLMAdapter(self._s)

    @property
    def model_name(self) -> str:
        return self._adapter.model_name

    async def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema_model: type[T],
        think: bool | None = None,
    ) -> tuple[T, RawLLMResponse, int]:
        """Return (validated_payload, raw_response, attempts). Retries on transient/schema errors."""
        use_think = self._s.ollama_think if think is None else think
        max_attempts = 1 + self._s.ollama_max_retries
        schema = schema_model.model_json_schema()
        prompt = user_prompt
        last_exc: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            try:
                raw = await self._adapter.generate_json(
                    system_prompt=system_prompt,
                    user_prompt=prompt,
                    json_schema=schema,
                    think=use_think,
                )
            except (LLMTimeoutError, LLMUnavailableError) as exc:
                last_exc = exc
                logger.warning("LLM call failed (attempt %d/%d, code=%s)", attempt, max_attempts, exc.code)
                if attempt < max_attempts:
                    await asyncio.sleep(0.25 * attempt)
                continue

            if not raw.content.strip():
                last_exc = LLMOutputValidationError("empty_llm_content")
                logger.warning(
                    "LLM returned empty content (attempt %d/%d, done_reason=%s)",
                    attempt,
                    max_attempts,
                    raw.done_reason,
                )
                prompt = user_prompt + "\n\nIMPORTANT: Output non-empty valid JSON only."
                continue

            try:
                parsed = schema_model.model_validate_json(raw.content)
                return parsed, raw, attempt
            except ValidationError as exc:
                last_exc = LLMOutputValidationError(f"schema_validation_failed: {exc.error_count()} errors")
                logger.warning(
                    "LLM output failed schema validation (attempt %d/%d, errors=%d)",
                    attempt,
                    max_attempts,
                    exc.error_count(),
                )
                prompt = (
                    user_prompt
                    + "\n\nIMPORTANT: Your previous JSON failed schema validation. "
                    "Ensure all dates are YYYY-MM-DD or null (never include time) and all required fields are present."
                )

        assert last_exc is not None
        raise last_exc

    async def unload(self) -> None:
        await self._adapter.unload()
