"""LLM adapter interface so local models/runtimes can be swapped."""
from typing import Any, Protocol

from app.schemas.analysis import RawLLMResponse


class LLMAdapter(Protocol):
    """Contract for local LLM inference backends."""

    model_name: str

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        think: bool,
    ) -> RawLLMResponse:
        """Run a single structured-output chat completion."""
        ...

    async def unload(self) -> None:
        """Release model memory from GPU/CPU when supported."""
        ...
