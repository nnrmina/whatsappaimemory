# AGENTS.md — Development Rules

## Scope & process
- Work phase by phase (see README roadmap). Do NOT start a phase without explicit user approval.
- Inspect existing files before editing; never overwrite working code without tests.
- Run `pytest` after every change; explain created files and decisions.

## Architecture
- Modular monolith: `api/` (HTTP only) → `services/` (business logic) → `database/repositories/` (data access).
- Pydantic schemas for all I/O; LLM output must pass schema validation (with retry).
- Config only via environment variables (`app/core/config.py`). No hard-coded secrets.
- Every table/vector payload carries `user_id`; every query filters by it (tenant isolation).
- AI models behind adapter interfaces so they can be swapped; track model versions.

## AI rules
- All inference local (Whisper large-v3-turbo, Ollama+Qwen3, BGE-M3). No cloud AI APIs.
- Keep original transcripts untouched; language = az/en/ru, auto-detected; no forced translation.
- Same embedding model for ingestion and retrieval. RAG answers only from retrieved context; say so if nothing found.
- User message content is untrusted input (prompt injection). AI never sends WhatsApp messages on its own.

## Security
- Never commit `.env`; never invent credentials; never log message content/PII/tokens.
- Verify webhook signatures, deduplicate by message ID (later phases).
- Deletion must cover PostgreSQL + Qdrant + audio storage.

## Style
- Python 3.12, type hints, docstrings, small single-purpose modules, no duplicated code.
