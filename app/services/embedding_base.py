"""Embedding adapter interface so local embedding models can be swapped."""
from typing import Protocol


class EmbeddingAdapter(Protocol):
    """Contract for local dense embedding backends."""

    model_name: str
    dimension: int

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Return dense L2-normalized vectors matching `dimension` for each input text."""
        ...

    async def unload(self) -> None:
        """Release model memory from GPU/CPU when supported."""
        ...
