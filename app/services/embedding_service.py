"""BGE-M3 dense embedding adapter and batching/normalization service via local Ollama."""
import asyncio
import logging
import math

import httpx

from app.core.config import Settings, get_settings
from app.core.exceptions import EmbeddingError, EmbeddingUnavailableError
from app.services.embedding_base import EmbeddingAdapter

logger = logging.getLogger(__name__)


def l2_normalize(vec: list[float], expected_dim: int) -> list[float]:
    """Validate finiteness, dimension, non-zero norm, and return unit-length vector."""
    if len(vec) != expected_dim:
        raise EmbeddingError(f"embedding dimension mismatch: got {len(vec)}, expected {expected_dim}")
    sq_sum = 0.0
    for x in vec:
        if not isinstance(x, (int, float)) or not math.isfinite(x):
            raise EmbeddingError("embedding contains non-finite value")
        sq_sum += float(x) * float(x)
    norm = math.sqrt(sq_sum)
    if norm <= 0.0:
        raise EmbeddingError("embedding has zero norm")
    return [float(x) / norm for x in vec]


class OllamaEmbeddingAdapter:
    """Local Ollama `/api/embed` adapter for dense BGE-M3 embeddings."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._s = settings or get_settings()
        self.model_name = self._s.embedding_model
        self.dimension = self._s.embedding_dim
        self._external_client = client

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        body = {
            "model": self.model_name,
            "input": texts,
            "truncate": True,
            "keep_alive": self._s.embedding_keep_alive,
        }
        try:
            if self._external_client is not None:
                resp = await self._external_client.post(
                    "/api/embed", json=body, timeout=self._s.embedding_timeout_seconds
                )
            else:
                async with httpx.AsyncClient(
                    base_url=self._s.ollama_base_url,
                    timeout=self._s.embedding_timeout_seconds,
                ) as client:
                    resp = await client.post("/api/embed", json=body)
            resp.raise_for_status()
            data = resp.json()
        except httpx.TimeoutException as exc:
            raise EmbeddingUnavailableError("ollama embed timed out") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise EmbeddingUnavailableError(f"ollama embed failed: {type(exc).__name__}") from exc

        raw_embs = data.get("embeddings")
        if not isinstance(raw_embs, list) or len(raw_embs) != len(texts):
            raise EmbeddingError("unexpected embedding response shape")
        return [l2_normalize(vec, self.dimension) for vec in raw_embs]

    async def unload(self) -> None:
        body = {"model": self.model_name, "keep_alive": 0}
        try:
            if self._external_client is not None:
                await self._external_client.post("/api/generate", json=body, timeout=30.0)
            else:
                async with httpx.AsyncClient(base_url=self._s.ollama_base_url, timeout=30.0) as client:
                    await client.post("/api/generate", json=body)
        except httpx.HTTPError:
            logger.warning("Failed to unload embedding model %s", self.model_name)


class EmbeddingService:
    """Batching, deduplicating, bounded-retry embedding service with GPU concurrency guard."""

    def __init__(
        self,
        adapter: EmbeddingAdapter | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._s = settings or get_settings()
        self._adapter = adapter or OllamaEmbeddingAdapter(self._s)
        self._sem = asyncio.Semaphore(self._s.max_concurrent_ai_tasks)

    @property
    def model_name(self) -> str:
        return self._adapter.model_name

    @property
    def dimension(self) -> int:
        return self._adapter.dimension

    async def embed_one(self, text: str) -> list[float]:
        if not text.strip():
            raise EmbeddingError("cannot embed blank text")
        return (await self.embed_many([text]))[0]

    async def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Embed texts in bounded batches, deduplicating identical strings within the call."""
        if not texts:
            return []
        unique_texts: list[str] = []
        index_map: dict[str, int] = {}
        for t in texts:
            if not t.strip():
                raise EmbeddingError("cannot embed blank text")
            if t not in index_map:
                index_map[t] = len(unique_texts)
                unique_texts.append(t)

        batch_size = self._s.embedding_batch_size
        unique_vecs: list[list[float]] = []
        async with self._sem:
            for start in range(0, len(unique_texts), batch_size):
                chunk = unique_texts[start : start + batch_size]
                vecs = await self._embed_with_retry(chunk)
                unique_vecs.extend(vecs)

        return [unique_vecs[index_map[t]] for t in texts]

    async def _embed_with_retry(self, chunk: list[str]) -> list[list[float]]:
        max_attempts = 1 + self._s.embedding_max_retries
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                return await self._adapter.embed_batch(chunk)
            except EmbeddingUnavailableError as exc:
                last_exc = exc
                logger.warning("Embedding attempt %d/%d failed (%s)", attempt, max_attempts, exc.code)
                if attempt < max_attempts:
                    await asyncio.sleep(0.25 * attempt)
        assert last_exc is not None
        raise last_exc

    async def unload(self) -> None:
        await self._adapter.unload()
