import math

import pytest

from app.core.config import Settings
from app.core.exceptions import EmbeddingError, EmbeddingUnavailableError
from app.services.embedding_service import EmbeddingService, l2_normalize

S = dict(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None)


class FakeEmbeddingAdapter:
    model_name = "bge-m3:latest"
    dimension = 4

    def __init__(self, fail_times: int = 0):
        self.fail_times = fail_times
        self.calls: list[list[str]] = []

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.fail_times > 0:
            self.fail_times -= 1
            raise EmbeddingUnavailableError("transient")
        return [l2_normalize([float(i + 1), 1.0, 0.0, 0.0], 4) for i, _ in enumerate(texts)]

    async def unload(self) -> None:
        return None


def test_l2_normalize_validation():
    vec = l2_normalize([3.0, 4.0], 2)
    assert math.isclose(vec[0], 0.6, rel_tol=1e-6)
    assert math.isclose(vec[1], 0.8, rel_tol=1e-6)

    with pytest.raises(EmbeddingError):
        l2_normalize([1.0, 2.0], 3)
    with pytest.raises(EmbeddingError):
        l2_normalize([1.0, float("nan")], 2)
    with pytest.raises(EmbeddingError):
        l2_normalize([0.0, 0.0], 2)


async def test_embedding_service_batch_dedup_and_retry():
    adapter = FakeEmbeddingAdapter(fail_times=1)
    svc = EmbeddingService(
        adapter=adapter,
        settings=Settings(**S, embedding_batch_size=2, embedding_max_retries=2),
    )
    vecs = await svc.embed_many(["Salam", "Hello", "Salam", "Привет"])
    assert len(vecs) == 4
    assert vecs[0] == vecs[2]  # deduplicated
    assert len(adapter.calls) == 3  # 1 failed + 2 batches (["Salam", "Hello"], ["Привет"])


async def test_embedding_rejects_blank():
    svc = EmbeddingService(adapter=FakeEmbeddingAdapter(), settings=Settings(**S))
    with pytest.raises(EmbeddingError):
        await svc.embed_one("   ")
