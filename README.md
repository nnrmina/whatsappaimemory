# WhatsApp AI Memory Assistant

Multilingual (AZ/EN/RU) assistant that ingests WhatsApp voice/text messages, processes them with **local** AI, stores long-term memories and answers questions about past conversations via RAG.

## Architecture
WhatsApp Cloud API → FastAPI → (Celery/Redis) → Whisper → Ollama/Qwen3 → BGE-M3 → Qdrant + PostgreSQL → RAG chatbot.

```
app/api (HTTP) → app/services (logic) → app/database (postgres, qdrant, redis, repositories)
app/workers (Celery)   app/prompts   app/schemas   app/core (config, logging, security)
```

## Phase 2 — Audio processing
`POST /api/v1/transcriptions` (multipart `file`) → FFmpeg (16 kHz mono) → faster-whisper large-v3-turbo FP16 (local GPU) → structured `TranscriptionResult` (language az/en/ru, probabilities, verbatim segments, low_confidence, RTF).
Model setup and provenance: `docs/ASR_MODEL.md`. Real-dataset evaluation: `tests/data/README.md`, `python -m scripts.benchmark_asr`.

## Phase 3 — AI Analysis
`POST /api/v1/analysis` → Ollama `qwen3:14b` (default `think=True`, optional `think=False`) → Pydantic validation + bounded retry → source-grounding & ambiguous-date guard → `AnalysisResult`.

## Phase 4 — Embedding & Long-Term Memory
- **PostgreSQL + Alembic (`migrations/versions/f1405fee8bc7_phase4_memory_schema.py`):** 9 normalized tables (`source_messages`, `entities`, `action_items`, `decisions`, `facts`, `proposals_commitments`, `memory_relationships`, `vector_outbox`, `memory_audit_logs`) with strict `(tenant_id, user_id)` isolation and temporal fact history.
- **Qdrant (`conversation_memories`):** 1024-dim `bge-m3:latest` dense vectors (`COSINE`), deterministic point IDs per memory revision, payload indexes, and durable upsert and delete recovery.
- **API Auth (`app/core/security.py`):** All `/api/v1/transcriptions`, `/api/v1/analysis`, and `/api/v1/memories/*` endpoints require `X-API-Key` (or Bearer token) + `X-Tenant-ID` + `X-User-ID` whenever `API_KEY` is configured (mandatory in `production`).

## Phase 5 — RAG Engine & Chat API
`POST /api/v1/chat` (authenticated, tenant-isolated) → `QueryUnderstandingService` (AZ/EN/RU/mixed + deterministic dates) → `HybridRetrievalService` (Qdrant BGE-M3 + PostgreSQL structured/lexical + auto outbox recovery) → `EvidenceAssembler` (dedup, temporal versions, conflict detection) → `RAGService` (`qwen3:14b`, default `think=True`, verified `C1..Cn` citations, abstention & prompt-injection guards).

## Phase 6 — Official WhatsApp Cloud API Integration
- **Webhooks:** `GET /api/v1/webhooks/whatsapp` (Meta verification) & `POST /api/v1/webhooks/whatsapp` (HMAC `X-Hub-Signature-256` verification, PostgreSQL acceptance before Celery/Redis publication, and `worker_concurrency=1`).
- **Pipelines:** Text & Voice (`WhatsAppCloudClient` Media API → Whisper Large-v3-Turbo → Qwen3 14B → PostgreSQL + BGE-M3 + Qdrant) and RAG Q&A (`RAGService` → readable `📚 Mənbələr:` WhatsApp replies).
- **Identity & Idempotency:** `whatsapp_contacts` (`(phone_number_id, wa_id) -> (tenant_id, user_id)`) & `webhook_events` (`wamid` deduplication), migration `38652143029b`.
- **Evolution API v2.3.7 (Passive Memory):** `POST /api/v1/webhooks/evolution` (`X-Evolution-Secret` auth, `EVOLUTION_ALLOWED_CHATS` allowlist, `MESSAGES_UPSERT` inbound/outbound text & voice -> Celery -> Whisper -> Qwen3 -> PG/Qdrant; strictly read-only/passive — never replies or marks as read). Configure via `python -m scripts.configure_evolution_webhook`.

### Recovery workers

Deploy the recovery migration with the API and worker. Drain old workers before replacing them so
all active processors use the same fencing and outbox rules. Run one Celery Beat scheduler in
addition to the ingestion worker.

```bash
celery -A app.workers.celery_app:celery_app worker --loglevel=INFO
# In a separate process
celery -A app.workers.celery_app:celery_app beat --loglevel=INFO
```

Webhook recovery runs every 15 seconds by default (`WEBHOOK_RECOVERY_INTERVAL_SECONDS`).
A queued job is eligible for republishing after its 30-second dispatch reservation. Failed
processing uses 10-, 20- and 40-second backoffs and four PostgreSQL-fenced attempts in total.
After completion, identity rejection, or exhaustion PostgreSQL clears the normalized payload. Celery receives the job
ID. Recovery covers jobs with a payload retained in PostgreSQL.

Vector recovery runs every 30 seconds by default (`VECTOR_RECOVERY_INTERVAL_SECONDS`).
A memory delete commits PostgreSQL changes and a Qdrant deletion intent together. The delete
API returns `qdrant_delete_pending: true` while physical deletion still needs confirmation.
Reprocessing uses the stored original text or transcript and replaces the derived records and vector
IDs. Semantic search and RAG check current point membership in PostgreSQL.

See [Historical Import v1](docs/HISTORICAL_IMPORT.md) for the bounded Evolution import and pilot commands.

## Phase 7 — Evolution identity and routing

The webhook and worker accept one configured `EVOLUTION_INSTANCE_NAME`. Bare
`EVOLUTION_ALLOWED_CHATS` numbers grant only phone JIDs. Groups require their full JID when
the allowlist is enabled. Device suffixes are stripped for identity comparisons. The raw key
is retained for Evolution media lookup.

Operator-verified aliases in `EVOLUTION_HISTORY_ACCOUNT.aliases` also resolve live identities
for that instance. A provider alternate identifier or a matching numeric prefix cannot establish
an alias. Unknown direct LIDs are rejected. Unknown group senders are retained as unresolved
inside the group's conversation. An authenticated payload must carry a boolean `fromMe` and a
valid provider timestamp. Evolution uses the original timestamp for memory ingestion.

Existing contact scopes and conversation IDs are preserved. New contacts receive namespaced
user IDs. If verified aliases already point to competing scopes, or legacy numeric scopes
collide across chats, the worker records a terminal rejection and creates no memory. Historical
import still requires its explicit conversation grants and dashboard owner scope.

See [isolated regression commands](tests/isolated/README.md) for disposable PostgreSQL, Qdrant
and Redis verification.

## Status
**Phase 1 — Foundation** (done) · **Phase 2 — Audio Processing** (done, quality metrics Not Evaluated) · **Phase 3 — AI Analysis** (done) · **Phase 4 — Memory & Embeddings** (done) · **Phase 5 — RAG Engine & Chat API** (done) · **Phase 6 — WhatsApp Cloud API** (done, Meta Graph API mocked locally — live credentials not configured).
Next (needs approval): 7 Async · 8 Security.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # set POSTGRES_PASSWORD yourself
docker compose --env-file .env up -d
uvicorn app.main:app --reload
curl localhost:8000/health
pytest
```
Ollama runs on the host (default `http://localhost:11434`, model `qwen3:8b`).
Requires Docker (+ compose plugin) and, from Phase 2, FFmpeg.

## Local dashboard

The dashboard uses a single server-configured identity. Set DASHBOARD_ACCESS_TOKEN,
DASHBOARD_TENANT_ID and DASHBOARD_USER_ID in your local environment. Choose a strong,
unique token. The browser holds the token only until the page is reloaded or the user signs out.

Start the existing services and the API, a Celery worker and the Vite development server in
separate terminals:

    .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
    .venv/bin/celery -A app.workers.celery_app:celery_app worker --loglevel=INFO
    npm --prefix frontend install
    npm --prefix frontend run dev

Open http://127.0.0.1:5173 and enter the configured dashboard token. The Vite development
server proxies /api to the local API. Qdrant, PostgreSQL, Redis and local Ollama must be
configured and available for the associated features. The dashboard summary currently uses
bounded RAG retrieval and Celery's result backend. It does not yet persist summary history or
perform hierarchical summarization over every message of a long conversation.
