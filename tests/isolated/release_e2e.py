"""Run the synthetic historical-import E2E suite on the preverified wam-e2e server."""
import os
import re

import pytest_asyncio
from qdrant_client import AsyncQdrantClient

from tests.isolated import test_historical_import as suite
from tests.isolated.test_historical_import import (
    test_cancelled_analysis_and_vector_retry,
    test_historical_batch_recovery_dashboard_and_rag,
    test_live_delivery_racing_history_has_one_writer,
)
from tests.isolated.test_webhook_postgres import sessions


@pytest_asyncio.fixture
async def qdrant_client(monkeypatch):
    endpoint = "http://127.0.0.1:16333"
    if os.environ.get("APP_ENV") != "test" or os.environ.get("QDRANT_URL") != endpoint:
        raise RuntimeError("Expected wam-e2e loopback Qdrant")
    client = AsyncQdrantClient(url=endpoint, trust_env=False, check_compatibility=False)
    created = set()
    original = suite.adapters
    try:
        existing = {c.name for c in (await client.get_collections()).collections}

        def scoped_adapters(connection):
            deps = original(connection)
            name = deps["settings"].qdrant_collection
            if not re.fullmatch(r"isolated_[0-9a-f]{32}", name) or name in existing:
                raise RuntimeError("Expected fresh synthetic collection")
            created.add(name)
            return deps

        monkeypatch.setattr(suite, "adapters", scoped_adapters)
        yield client
    finally:
        try:
            for name in created:
                if await client.collection_exists(name):
                    await client.delete_collection(name)
        finally:
            await client.close()
