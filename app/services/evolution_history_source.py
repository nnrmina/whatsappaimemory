"""Read selected provider IDs across an entire Evolution instance."""
from urllib.parse import quote

import httpx

from app.core.config import Settings
from app.schemas.historical_import import ProviderResult


class EvolutionHistorySource:
    """Use only findMessages, with exact-ID and complete-result checks."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient):
        if not settings.evolution_api_key:
            raise ValueError("evolution_api_key_missing")
        instance = quote(settings.evolution_instance_name, safe="")
        self._url = f"{settings.evolution_api_url.rstrip('/')}/chat/findMessages/{instance}"
        self._headers = {"apikey": settings.evolution_api_key}
        self._timeout = settings.evolution_timeout_seconds
        self._client = client

    async def variants(self, message_id: str) -> list[dict] | None:
        """Return all variants, or None if completeness cannot be established."""
        response = await self._client.post(
            self._url, headers=self._headers, timeout=self._timeout,
            json={"where": {"key": {"id": message_id}}, "page": 1, "offset": 100},
        )
        response.raise_for_status()
        rows = ProviderResult.model_validate(response.json()).messages
        if rows.currentPage != 1 or rows.pages > 1 or len(rows.records) != rows.total:
            return None
        if any(not isinstance(row.get("key"), dict) or row["key"].get("id") != message_id
               for row in rows.records):
            return None
        return rows.records
