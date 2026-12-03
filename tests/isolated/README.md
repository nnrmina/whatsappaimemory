# Isolated recovery regression

Run from the repository root on Ubuntu. The fixtures use disposable PostgreSQL schemas, a private
Qdrant process on ephemeral loopback ports, and a private Redis process on a Unix socket. The
providers and model adapters use synthetic inputs and mocks. The safe suite is `tests/unit
tests/isolated`.

## Run against the designated test database

Set `ISOLATED_TEST_DATABASE_URL` to the SQLAlchemy async URL for the test database, using
credentials from the test setup. Use `postgresql+asyncpg`, `127.0.0.1`, port `55432` or `55433`,
database `whatsapp_memory_test`, and user `wam_test`. Percent-encode special password characters.
The fixture checks the database and role before writes. The test role needs permission to create and
drop its temporary schemas.

For all restart tests, supply absolute paths to the Qdrant server and Redis server executables.
The host needs FFmpeg for the audio unit tests. On x86-64 Ubuntu with `redis-server` installed,
these commands fetch the tested Qdrant release and run the suite:

```bash
test_bin_dir=$(mktemp -d /tmp/wam-recovery-bin.XXXXXX)
curl --fail --location --silent --show-error \
  https://github.com/qdrant/qdrant/releases/download/v1.16.0/qdrant-x86_64-unknown-linux-musl.tar.gz \
  --output "$test_bin_dir/qdrant.tar.gz"
tar -xzf "$test_bin_dir/qdrant.tar.gz" -C "$test_bin_dir" qdrant

env APP_ENV=test POSTGRES_HOST=127.0.0.1 POSTGRES_PORT=1 \
  QDRANT_URL=http://127.0.0.1:1 REDIS_URL=redis://127.0.0.1:1/0 \
  OLLAMA_BASE_URL=http://127.0.0.1:1 WHATSAPP_ACCESS_TOKEN= \
  EVOLUTION_API_KEY= EVOLUTION_API_URL=http://127.0.0.1:1 \
  ISOLATED_TEST_QDRANT_BINARY="$test_bin_dir/qdrant" \
  ISOLATED_TEST_REDIS_BINARY="$(command -v redis-server)" \
  .venv/bin/pytest -q -s tests/unit tests/isolated --durations=5
```

Export `ISOLATED_TEST_DATABASE_URL` in the same shell before running the command. Missing
infrastructure variables cause the corresponding tests to skip. A complete run exercises both real
server restarts and prints `PERF` lines for steady-state ingestion, cold setup, Qdrant recovery
after readiness and Celery Beat redelivery after Redis restart. The timings use mock embeddings and
precomputed analysis. The Redis timing includes the dispatch reservation and Beat interval. The
Qdrant timing starts at readiness and invokes the recovery worker directly.

## Optional disposable PostgreSQL container

If the designated test database is unavailable, run these commands in the same shell before the
suite above. Port `55433` must be available. The container gets its own credentials and temporary
in-container storage. The exit trap removes only the container just started by these commands.

```bash
test_pg_pass=$(openssl rand -hex 24)
test_pg_container="wam-recovery-$(openssl rand -hex 6)"
POSTGRES_PASSWORD="$test_pg_pass" \
  docker run --detach --rm --name "$test_pg_container" \
    --publish 127.0.0.1:55433:5432 \
    --env POSTGRES_USER=wam_test --env POSTGRES_DB=whatsapp_memory_test \
    --env POSTGRES_PASSWORD postgres:16 &&
  trap 'docker stop "$test_pg_container" >/dev/null 2>&1' EXIT || exit 1
for attempt in $(seq 1 30); do
  if docker exec "$test_pg_container" pg_isready -h 127.0.0.1 -U wam_test -d whatsapp_memory_test; then
    break
  fi
  sleep 1
done
export ISOLATED_TEST_DATABASE_URL="postgresql+asyncpg://wam_test:$test_pg_pass@127.0.0.1:55433/whatsapp_memory_test"
```

Legacy processing events without tokens become claimable after one hour through the legacy route.
Drain old workers before deploying the lease-aware worker. Outbound replies use an at-most-once
attempt marker. A crash after reservation can lose a reply.
