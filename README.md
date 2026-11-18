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
- **Qdrant (`conversation_memories`):** 1024-dim `bge-m3:latest` dense vectors (`COSINE`), deterministic `uuid5` point IDs, payload indexes, outbox sync & retry.
- **API Auth (`app/core/security.py`):** All `/api/v1/transcriptions`, `/api/v1/analysis`, and `/api/v1/memories/*` endpoints require `X-API-Key` (or Bearer token) + `X-Tenant-ID` + `X-User-ID` whenever `API_KEY` is configured (mandatory in `production`).

## Phase 5 — RAG Engine & Chat API
`POST /api/v1/chat` (authenticated, tenant-isolated) → `QueryUnderstandingService` (AZ/EN/RU/mixed + deterministic dates) → `HybridRetrievalService` (Qdrant BGE-M3 + PostgreSQL structured/lexical + auto outbox recovery) → `EvidenceAssembler` (dedup, temporal versions, conflict detection) → `RAGService` (`qwen3:14b`, default `think=True`, verified `C1..Cn` citations, abstention & prompt-injection guards).

## Phase 6 — Official WhatsApp Cloud API Integration
- **Webhooks:** `GET /api/v1/webhooks/whatsapp` (Meta verification) & `POST /api/v1/webhooks/whatsapp` (HMAC `X-Hub-Signature-256` verification, immediate enqueue to Celery/Redis with `worker_concurrency=1`).
- **Pipelines:** Text & Voice (`WhatsAppCloudClient` Media API → Whisper Large-v3-Turbo → Qwen3 14B → PostgreSQL + BGE-M3 + Qdrant) and RAG Q&A (`RAGService` → readable `📚 Mənbələr:` WhatsApp replies).
- **Identity & Idempotency:** `whatsapp_contacts` (`(phone_number_id, wa_id) -> (tenant_id, user_id)`) & `webhook_events` (`wamid` deduplication), migration `38652143029b`.
- **Evolution API v2.3.7 (Passive Memory):** `POST /api/v1/webhooks/evolution` (`X-Evolution-Secret` auth, `EVOLUTION_ALLOWED_CHATS` allowlist, `MESSAGES_UPSERT` inbound/outbound text & voice -> Celery -> Whisper -> Qwen3 -> PG/Qdrant; strictly read-only/passive — never replies or marks as read). Configure via `python -m scripts.configure_evolution_webhook`.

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
