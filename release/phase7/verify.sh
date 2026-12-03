#!/bin/sh
# Run with a hash-locked Linux Python 3.12 environment on PATH.
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/wam-phase7-qa.XXXXXXXX")
python "$repo/release/phase7/package.py" "$work/candidate.tar"
mkdir "$work/src"
tar -xf "$work/candidate.tar" -C "$work/src"
while IFS= read -r file; do
    mkdir -p "$work/src/$(dirname -- "$file")"
    cp -- "$repo/$file" "$work/src/$file"
done < "$repo/release/phase7/qa-files.txt"
cd "$work/src"
test "$(docker port wam-e2e-postgres-1 5432/tcp)" = "127.0.0.1:55432"
test "$(docker port wam-e2e-qdrant-1 6333/tcp)" = "127.0.0.1:16333"
for service in wam-e2e-postgres-1 wam-e2e-qdrant-1; do
    test "$(docker inspect --format '{{index .Config.Labels "com.docker.compose.project"}}' "$service")" = wam-e2e
done
# The parent environment can contain real endpoints. Pass only explicitly allowed variables.
env -i PATH="$PATH" HOME="$HOME" PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
    APP_ENV=test API_KEY='' POSTGRES_HOST=127.0.0.1 POSTGRES_PORT=1 POSTGRES_DB=test \
    POSTGRES_USER=test POSTGRES_PASSWORD=unused QDRANT_URL=http://127.0.0.1:1 \
    REDIS_URL=redis://127.0.0.1:1 OLLAMA_BASE_URL=http://127.0.0.1:1 EVOLUTION_API_URL=http://127.0.0.1:1 \
    WHATSAPP_OUTBOUND_ENABLED=false WHATSAPP_REPLY_ON_INGEST=false \
    sh -eu <<'UNIT'
python - <<'PY'
from pathlib import Path
import sys
from app.main import app
from app.workers.celery_app import celery_app
from app.core.config import get_settings
celery_app.loader.import_default_modules()
assert "/api/v1/webhooks/evolution" in app.openapi()["paths"]
assert {"webhook.process_durable_event", "dashboard.generate_summary"} <= set(celery_app.tasks)
assert not get_settings().whatsapp_outbound_enabled and not get_settings().whatsapp_reply_on_ingest
assert all(Path(m.__file__).resolve().is_relative_to(Path.cwd()) for n, m in sys.modules.items()
           if n == "app" or n.startswith("app."))
print("API and worker source origins and registrations verified")
PY
python -m pytest -q tests/unit
UNIT
# The compose project and both port bindings were checked above. Never read the production dotenv.
test_password=$(docker exec wam-e2e-postgres-1 printenv POSTGRES_PASSWORD)
test -n "$test_password"
env -i PATH="$PATH" HOME="$HOME" PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
    APP_ENV=test POSTGRES_HOST=127.0.0.1 POSTGRES_PORT=55432 POSTGRES_DB=wam_e2e \
    POSTGRES_USER=wam_e2e POSTGRES_PASSWORD="$test_password" QDRANT_URL=http://127.0.0.1:16333 \
    QDRANT_COLLECTION=conversation_memories_e2e ISOLATED_TEST_REDIS_BINARY="$(command -v redis-server)" \
    REDIS_URL=redis://127.0.0.1:1 OLLAMA_BASE_URL=http://127.0.0.1:1 EVOLUTION_API_URL=http://127.0.0.1:1 \
    WHATSAPP_OUTBOUND_ENABLED=false WHATSAPP_REPLY_ON_INGEST=false sh -eu <<'E2E'
python - <<'PY'
import asyncio
import os
import asyncpg
import httpx
async def check():
    conn = await asyncpg.connect(host="127.0.0.1", port=55432, user="wam_e2e",
                                 database="wam_e2e", password=os.environ["POSTGRES_PASSWORD"])
    try:
        assert tuple(await conn.fetchrow("SELECT current_database(), current_user")) == ("wam_e2e", "wam_e2e")
        assert await conn.fetchval("SELECT version_num FROM public.alembic_version") == "90ea1ab42861"
    finally:
        await conn.close()
asyncio.run(check())
with httpx.Client(trust_env=False) as http:
    r = http.get("http://127.0.0.1:16333/collections")
    r.raise_for_status()
    assert r.json()["status"] == "ok"
PY
ISOLATED_TEST_DATABASE_URL=$(python -c 'import os; from urllib.parse import quote; print("postgresql+asyncpg://wam_e2e:" + quote(os.environ["POSTGRES_PASSWORD"], safe="") + "@127.0.0.1:55432/wam_e2e")')
export ISOLATED_TEST_DATABASE_URL
python -m pytest -q tests/isolated/test_webhook_postgres.py tests/isolated/test_dispatch_recovery.py \
    tests/isolated/test_dashboard_postgres.py tests/isolated/test_project_reference_postgres.py \
    tests/isolated/test_uncertainty_postgres.py tests/isolated/test_vector_recovery.py \
    tests/isolated/test_release_migration.py tests/isolated/release_e2e.py \
    -k 'not test_delete_and_reprocess_across_qdrant_server_restart'
E2E
cd frontend
npm ci --offline --no-audit --no-fund
npm run build
npm test -- --maxWorkers=1 --minWorkers=1
