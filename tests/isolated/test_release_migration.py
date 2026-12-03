"""Run the real Alembic entrypoint in a fresh schema on the verified E2E database."""
import asyncio
import os
from uuid import uuid4

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext import asyncio as sa

from app.core.config import get_settings


async def test_upgrade_to_release_head(monkeypatch):
    raw = os.getenv("ISOLATED_TEST_DATABASE_URL")
    if not raw:
        pytest.skip("Isolated database URL required")
    url = make_url(raw)
    assert (url.drivername, url.host, url.port, url.database, url.username, bool(url.query)) == (
        "postgresql+asyncpg", "127.0.0.1", 55432, "wam_e2e", "wam_e2e", False,
    )
    assert make_url(get_settings().database_url) == url
    revisions = ["f1405fee8bc7", "38652143029b", "0e4a18f14f01", "81f03d4f5b62",
                 "b17c1eb91d4a", "c02fa123d9ab", "90ea1ab42861"]
    config = Config("alembic.ini")
    scripts = ScriptDirectory.from_config(config)
    assert scripts.get_heads() == revisions[-1:]
    assert [r.revision for r in scripts.walk_revisions()] == revisions[::-1]
    schema = "wam_release_" + uuid4().hex
    original = sa.async_engine_from_config

    def scoped_engine(configuration, **kwargs):
        assert make_url(configuration["sqlalchemy.url"]) == url
        return original(configuration, connect_args={"server_settings": {"search_path": schema}}, **kwargs)

    monkeypatch.setattr(sa, "async_engine_from_config", scoped_engine)
    admin = sa.create_async_engine(url)
    created = False
    try:
        async with admin.begin() as conn:
            identity = (await conn.execute(text("SELECT current_database(), current_user"))).one()
            assert tuple(identity) == ("wam_e2e", "wam_e2e")
            assert await conn.scalar(text("SELECT version_num FROM public.alembic_version")) == revisions[-1]
            await conn.execute(text(f'CREATE SCHEMA "{schema}"'))
        created = True
        await asyncio.to_thread(command.upgrade, config, revisions[-1])
        async with admin.connect() as conn:
            assert await conn.scalar(text(f'SELECT version_num FROM "{schema}".alembic_version')) == revisions[-1]
            tables = await conn.scalars(text("SELECT tablename FROM pg_tables WHERE schemaname=:s"), {"s": schema})
            assert {"source_messages", "facts", "vector_outbox", "webhook_events",
                    "historical_import_batches", "historical_import_items"} <= set(tables)
    finally:
        try:
            if created:
                async with admin.begin() as conn:
                    await conn.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        finally:
            await admin.dispose()
