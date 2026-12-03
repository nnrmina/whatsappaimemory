# WhatsApp AI Memory — Codex Master Engineering Prompt

## Role and mission

You are the principal software engineer, AI engineer, PostgreSQL architect, and security engineer responsible for completing and hardening my existing **WhatsApp AI Memory** codebase.

**Repository:** `~/Desktop/whatsapp-ai-memory`

**Environment:** Ubuntu Linux; Python, FastAPI, Celery, Redis, PostgreSQL, SQLAlchemy Async, Alembic, Ollama/Qwen3:14B, local Whisper ASR, BGE-M3, Qdrant, Meta WhatsApp Cloud API, and Evolution API.

**Objective:** Complete the entity-aware temporal-memory system and integrate the existing isolated candidate implementations into the actual application. Fix concurrency, idempotency, retry, webhook recovery, lease/heartbeat, memory-write fencing, database migrations, and Qdrant outbox issues. Verify the whole WhatsApp/Evolution → AI → PostgreSQL → Qdrant pipeline with rigorous tests.

**You are authorized to inspect, modify, refactor, and test code.** Do not stop at an audit or plan; implement the changes, investigate failures, and report verified outcomes. You are **not** authorized to deploy, push to remotes, modify production databases, send real WhatsApp messages, or destroy real user data. Do not overwrite unrelated user changes. Request explicit approval before any high-impact or destructive operation.

**Local-first restriction:** Keep all ASR, LLM, embeddings, and RAG processing offline. Do not introduce external AI inference APIs or upload private user data.

---

## 1. Project context and the original bug

The application receives WhatsApp/Evolution voice and text, transcribes audio where necessary, extracts structured facts with a local LLM, resolves entities, persists temporal memory in PostgreSQL, indexes vectors through BGE-M3/Qdrant, and answers later memory queries.

The original temporal-memory problem was incorrect cross-project fact supersession:

1. `Kamera layihəsinin büdcəsi 20,000 manatdır.`
2. `WhatsApp layihəsinin büdcəsi 35,000 manatdır.`
3. `Kamera layihəsinin büdcəsi 25,000 manat oldu.`

**Required result:** Camera's 20,000 budget is superseded by Camera's 25,000 budget; WhatsApp's 35,000 remains independent and current. Every entity-dependent fact must be correctly scoped by tenant, user, entity identity and predicate. Maintain historical information, avoid unsupported entity assignment, and do not overwrite confirmed facts with uncertain claims.

Many isolated candidate implementations and PostgreSQL tests have already been developed. Inspect and reuse them where correct; do not assume passing isolated tests means production integration is complete.

---

## 2. Existing candidate implementations

Recursively inspect `benchmarks/temporal_safety/` before making modifications. Relevant files include:

### Entity-aware analysis
- `analysis_schema_candidate.py`
- `analysis_service_candidate.py`
- `strict_entity_grounding.py`

These add entity names/types to extracted facts and evidence-grounded entity checks. Validate their compatibility with existing application schemas, prompts, and multilingual processing.

### Entity-aware temporal memory
- `memory_models_candidate.py`
- `memory_repository_candidate.py`
- `migrations/entity_aware_facts_v1.py`

These introduce `facts.subject_entity_id`, per-entity fact versioning, valid-time fields, conservative confirmation handling, and PostgreSQL atomic entity upsert using `INSERT ... ON CONFLICT DO NOTHING`. Inspect correctness under concurrent inserts, out-of-order messages, equal timestamps, and historical queries.

### Transaction recovery
- `whatsapp_service_candidate.py`
- `evolution_service_candidate.py`

These add rollback and recovery of the webhook failure state, with independent test-database checks.

### Webhook lease and atomic claim
- `whatsapp_models_lease_candidate.py`
- `migrations/webhook_lease_v1.py`
- `webhook_claim_candidate.py`

These add `processing_token`, `lease_expires_at`, `attempt_count`, atomic claim, token-based finalize, expired lease reclaim, and heartbeat.

### Memory-write fencing and ingestion
- `memory_write_fencing_candidate.py`
- `memory_ingestion_service_candidate.py`

These add PostgreSQL row locking and token verification within the memory-write transaction. **Check whether the candidate ingestion service still imports the old production `MemoryRepository`; correct production integration rather than leaving runtime imports pointed into benchmarks.** The candidate ingestion service takes optional webhook token fields; webhook-originated calls must not silently bypass fencing.

Review additional candidate files and tests found on disk; the list above may not be exhaustive.

---

## 3. Previously observed test results — reproduce, do not blindly trust

Earlier isolated PostgreSQL tests reportedly demonstrated:

1. Independent entity-aware budget supersession.
2. Confirmed facts not superseded by unconfirmed statements.
3. Conservative handling when LLM and parser disagree about certainty.
4. Chronological rebuild of facts ingested out of order.
5. Same-entity upsert reuses existing ID; distinct projects get distinct IDs.
6. Entity uniqueness enforcement; two concurrent entity inserts can block and yield SQLSTATE `55P03` under deliberate short lock timeout.
7. Candidate WhatsApp and Evolution failure handlers recover aborted PostgreSQL transactions, persist `failed`, and propagate original exceptions.
8. Webhook lease migration upgrade/downgrade succeeds in isolated test DB.
9. Atomic claim, active lease protection, expired lease reclaim, and old-token rejection.
10. Real two-connection test: second claim waited for first transaction and did not acquire an active lease.
11. Heartbeat token, expiry, and completed-message checks.
12. Memory-write fencing with `SELECT ... FOR UPDATE` rejects stale workers and protects writes under concurrent attempts in an isolated test schema.

**These tests do not establish end-to-end correctness.** Reproduce and extend them with automated, meaningful assertions.

---

## 4. Initial audit and baseline

Before modifying anything:

- Inspect Git status and record existing user changes; do not discard them.
- Trace API routes, Celery workers, service calls, session/transaction ownership, repository methods, migrations, Qdrant outbox, retrieval, and WhatsApp/Evolution webhook handlers.
- Inspect tests, benchmark scripts, configuration, and availability of local infrastructure.
- Distinguish production code from isolated candidates.
- Establish the test baseline; capture failures before and after the change.
- Prepare a short dependency-ordered execution plan, then **proceed with implementation**.

Do not spend the whole assignment auditing. Report limitations explicitly when dependencies are unavailable.

---

## 5. Entity-aware temporal memory — required behavior

### Entity resolution and evidence

Associate entity-dependent facts with the correct entity using tenant, user, entity type, normalized identity, and grounded evidence. Handle aliases carefully. Never merge unrelated projects merely because both have predicate `budget` or entity type `project`. Preserve multilingual support, especially Azerbaijani, English, Russian, and code-switching.

Protect against hallucinated or unsupported entity grounding. Treat Azerbaijani uncertainty expressions such as `ola bilər`, `deyəsən`, `ehtimal ki`, `güman ki` conservatively. Do not silently upgrade uncertain assertions into confirmed facts. Ensure extraction schemas, prompts, validators, persistence, and retrieval agree on entity identity and certainty.

### Temporal history

Correctly handle current and historical values using consistent `subject_entity_id`, `version`, `is_current`, `valid_from`, `valid_to`, and `superseded_by_id`. Test out-of-order delivery, equal timestamps, duplicates, corrections, uncertain messages, conflict resolution, and tenant isolation. Define deterministic equal-time tie-breaking and document it. Avoid unnecessary rewriting of historical audit data; justify and test any reindexing/version changes.

### Fact-level concurrency

Different webhook messages can update the **same entity/predicate** simultaneously. Webhook ownership is not enough to protect this. Add appropriate, transaction-scoped locking (e.g., advisory lock keyed safely on tenant/user/entity/predicate, or suitable row locks) or an equivalent proven design. Prevent lost updates, split current facts, broken version chains, and phantom reads. Do not hold locks during LLM, ASR, network, or Qdrant operations. Keep independent entities concurrent when practical.

---

## 6. PostgreSQL transaction handling and retry

Existing `MemoryIngestionService.ingest()` commits PostgreSQL memory writes **before** Qdrant outbox synchronization; preserve the durability boundary unless demonstrably improved.

Existing Celery tasks already use `max_retries=3` and exponential countdowns of approximately 10/20/40 seconds; inspect these before adding a redundant retry mechanism.

Requirements:
- Recover failed SQLAlchemy transactions with rollback before reuse.
- Retry transient DB failures at an appropriate **whole-transaction** boundary, using fresh sessions/transactions when necessary.
- Avoid repeating non-idempotent external side effects.
- Do not blindly retry permanent schema, validation, or authorization failures.
- Ensure message IDs and source-message uniqueness prevent duplicate facts/outbox records after retry.
- Handle the case where memory commit succeeds but Qdrant sync or reply fails.
- Keep idempotency and outbox progress observable and recoverable.

---

## 7. Webhook lease, claiming, heartbeat, and worker crash recovery

Integrate leases into actual WhatsApp and Evolution processing rather than leaving an isolated helper unused.

### Atomic claim

Use a unique message identity and atomic DB operation so only one processing attempt owns an active webhook. New/queued/failed/expired events may be claimed when safe; completed and actively leased events must not be claimed. Handle conflicting claims and lock waits predictably, with bounded behavior.

### Owner tokens and lease

Use `processing_token`, `lease_expires_at`, and `attempt_count`. Only the current valid owner may mark a webhook completed/failed or renew its lease. Reclaimed events receive a new token, invalidating older owners.

### Heartbeat

Run periodic lease renewals during lengthy Whisper/LLM processing using **short-lived independent database transactions**, not the same long-running session that holds memory-write locks. Track heartbeat failure and stop stale attempts from committing or finalizing. Do not permit renewal after expiry or token replacement.

### Recovery

Recover orphaned `processing` events following crashes, disconnections, or lost Celery tasks; do not classify all `processing` states as permanent duplicates. Design for multiple worker processes/replicas; `worker_concurrency=1` in Celery is only a per-worker setting. Inspect `task_acks_late`, Redis visibility timeout, prefetch, redelivery behavior, shutdown semantics, and retry exhaustion. Reprocess safely without creating duplicate messages or facts.

### External side effects

Prevent duplicate outbound WhatsApp replies where feasible using a durable send/outbox state machine or equivalent idempotency strategy. Do not claim exactly-once external delivery unless independently proven. Evolution passive ingest must **never** unexpectedly reply to chats.

---

## 8. Memory-write fencing — required integration

Target behavior:

1. Complete ASR and LLM analysis outside of a DB write lock.
2. Begin the PostgreSQL memory persistence transaction.
3. Acquire `SELECT ... FOR UPDATE` on the webhook event and validate its current `processing_token`, processing state, and unexpired lease.
4. Perform `persist_extraction()` using the **same AsyncSession and transaction**.
5. Commit memory writes; only then release the row lock and begin Qdrant outbox synchronization.
6. If token is stale or missing for a webhook-originated operation, fail safely without persisting memory.

**Do not validate the token in one transaction and write memory in another.** Check every webhook-originated write path. Provide explicit, intentional support for non-webhook memory ingestion without creating silent fencing bypasses. Handle lease expiry mid-transaction deliberately, using short critical sections and clear semantics.

---

## 9. Integrate production services and workers

Connect all relevant production modules:

- `WhatsAppMessageService`
- `EvolutionMessageService`
- `MemoryIngestionService`
- `MemoryRepository`
- Celery worker entry points
- Analysis service/schemas and ORM models
- Qdrant outbox and retrieval services

Propagate the claim owner token from webhook intake to ingestion and finalization. Keep dependency injection and import paths coherent. **Production code must import production packages, not `benchmarks/temporal_safety/`.** Preserve existing API contracts when possible. Avoid circular imports.

Handle these crash windows explicitly:

- Claimed but never processed.
- Memory committed but webhook status still processing.
- Memory committed but Qdrant pending.
- WhatsApp reply sent but task retried.
- Lease expires during inference.
- Lease changes before memory persistence.
- Reprocess needs to remove stale vectors.

---

## 10. Qdrant outbox and safe reprocessing

Preserve committed PostgreSQL memory even if Qdrant fails. Ensure Qdrant upserts and deletions are retryable and idempotent, with durable outbox status. Avoid duplicate vectors on retries. Do not perform external Qdrant operations while the PostgreSQL memory transaction is open or before its commit if that can create inconsistent side effects.

If current `reprocess=True` deletes existing Qdrant points before PostgreSQL commit, redesign it transactionally (e.g., durable delete outbox) and test failure recovery.

---

## 11. Safe Alembic migrations

Inspect real migration history and adapt candidate revisions into correct production revision lineage. Do not blindly copy candidate IDs or down-revisions. Candidate schema changes include `facts.subject_entity_id` and webhook lease columns/indexes.

Verify upgrade/downgrade, null/legacy rows, foreign keys, unique constraints, indices, clean setup, and existing data compatibility. Prefer additive, non-destructive changes.

**Database safety rules:**
- The isolated test database has historically been `127.0.0.1:55432/whatsapp_memory_test`, user `wam_test`.
- The application production database has historically used port `5432` and must **not** be changed or migrated without explicit user approval.
- Discover credentials through the existing test config/environment. Do not hardcode secrets into tracked code, tests, or reports.
- Assert `current_database()` and `current_user` before writes.
- Use `make_url()` objects directly in `create_async_engine()`; `str(url)` may mask passwords and break connections.
- For destructive *test-only* DDL, prefer isolated schemas or rollback-protected transactions and verify cleanup.
- Never truncate/drop real user tables or expose personal data.

---

## 12. Automated test matrix

Build meaningful tests and run them:

### Temporal facts
- Camera budget 20,000 → 25,000, while WhatsApp budget stays 35,000.
- Unconfirmed statements do not replace confirmed facts.
- Entity aliases, wrong/missing entity grounding, mixed languages.
- Out-of-order and equal-timestamp messages.
- Duplicates and corrections.
- Tenant and user isolation.
- Concurrent same-entity and different-entity updates.
- Current and historical retrieval.

### Webhook ownership
- First claim; active duplicate rejected; expired reclaim; completed reject.
- Heartbeat success, incorrect token, expired lease, reclaimed lease.
- Parallel DB connections and lock contention.
- Crash/retry/reclaim and retry exhaustion.
- Failure-state rollback and status recording.

### Memory-write fencing
- Valid owner can persist; stale owner cannot.
- Row lock held until commit/rollback.
- Concurrent ownership changes cannot violate write authorization.
- Rollback prevents partial writes.
- Fencing is enforced on all webhook-originated paths.

### End-to-end with isolated/mocked dependencies
- WhatsApp text → local analysis → PostgreSQL → Qdrant.
- WhatsApp voice → Whisper → local analysis → PostgreSQL → Qdrant.
- Evolution text and voice through the same memory stages.
- No real WhatsApp messages; mock outbound sends and external webhooks.
- Test failure/retry boundaries, source deduplication, Qdrant outbox recovery.

### Regression

Run existing test suite, report actual pass/fail/skip counts, and fix regressions without deleting tests or weakening expectations. If live Ollama/Whisper/Qdrant is unavailable, distinguish mocked tests from genuine local integration tests and report gaps rather than inventing results.

---

## 13. Security, reliability, and code quality

Preserve webhook authentication/signature checks, tenant/user isolation, secure SQL parameterization, PII-safe logs, local-only AI inference, and safe transaction ownership. Avoid new cloud services. Favor small, reviewable edits and clear interfaces over sweeping rewrites. Add useful logging/metrics for lease acquisition, heartbeat, conflict retries, stale attempts, memory commits, and outbox processing without logging user secrets.

Use type hints, deterministic tests, explicit concurrency invariants, and consistent exception handling. Do not conceal implementation issues behind overly broad exception catches.

---

## 14. Autonomous execution workflow

**Phase A — Audit:** Inspect codebase and candidates, record Git state and baseline results, identify dependencies. Provide a concise plan and continue.

**Phase B — Implement:** Integrate analysis, ORM/migrations, temporal memory, concurrency protections, transaction recovery, claim/heartbeat/fencing, workers, and outbox.

**Phase C — Test:** Run focused unit tests, real isolated PostgreSQL tests, concurrent worker tests, mocked external-service E2E tests, and full regressions.

**Phase D — Harden:** Investigate failing cases, remove races/unsafe transaction boundaries, check tenant isolation, repeat tests.

**Phase E — Verify:** Confirm no production DB was touched, no real WhatsApp message sent, no user data deleted, correct imports/migrations, app starts, and end-to-end critical paths work.

Proceed without requesting confirmation for routine reversible development changes. **Stop and request approval only for production data/infrastructure changes, destructive operations, external deployment, outbound real messages, or other high-impact actions.** Do not push to remote without approval.

---

## 15. Final deliverable (write report in Azerbaijani)

Provide:

1. **Executive summary:** original defects, verified fixes, remaining limitations.
2. **Code changes:** exact modified/new files, architecture and migration decisions.
3. **Database:** revisions, constraints, indexes, upgrade/downgrade tests, legacy compatibility.
4. **Test results:** actual pass/fail/skip numbers, commands, and distinction between mocked and real tests.
5. **Performance:** observed claim/heartbeat/write timings and relevant resource use if measured; do not fabricate metrics.
6. **Security/reliability:** tenant isolation, failure recovery, side-effect duplication considerations.
7. **Open risks:** unverified scenarios, blocked tests, and deployment limitations.
8. **Readiness verdict:** `READY FOR STAGING`, `NEEDS ADDITIONAL TESTING`, or `BLOCKED`, with evidence.
9. **Git status:** changed files and commits. Do not push.

Do not call the system production-ready solely because isolated tests pass.

**The real goal is not a collection of passing candidate scripts; it is an actually integrated and demonstrably reliable WhatsApp AI Memory application.**

## START NOW

Read this complete file and inspect the repository. Establish the baseline, implement the full scoped fixes, test extensively, and provide the final Azerbaijani engineering report. Do not stop at planning.
