# WhatsApp AI Memory Assistant

Multilingual (AZ/EN/RU) assistant that ingests WhatsApp voice/text messages, processes them with **local** AI, stores long-term memories and answers questions about past conversations via RAG.

## Architecture
WhatsApp Cloud API → FastAPI → (Celery/Redis) → Whisper → Ollama/Qwen3 → BGE-M3 → Qdrant + PostgreSQL → RAG chatbot.

```
app/api (HTTP) → app/services (logic) → app/database (postgres, qdrant, redis, repositories)
app/workers (Celery)   app/prompts   app/schemas   app/core (config, logging, security)
```

## Status
**Phase 1 — Foundation** (this): structure, config validation, DB connection config, `/health`, tests, compose for PostgreSQL/Qdrant/Redis.
Next (needs approval): 2 Audio · 3 Analysis · 4 Memory · 5 RAG · 6 WhatsApp · 7 Async · 8 Security.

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
