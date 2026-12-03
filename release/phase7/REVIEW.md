# Phase 7 reliz namizədinin baxışı

Baza `master` üzərində `64fb3f3340adeb67592c9a8c9070d40054a829ef` reviziyasıdır. Mənbə arxivinin SHA-256 dəyəri `1d5d32e434849299d132faa3b955cb14fdcfd22aa36b8406a07d7f207e96d558`, üzvlərinin sayı 119-dur. İki müstəqil yığım bayt səviyyəsində eyni nəticə verdi.

## Yığım və sübut

- `files.txt` arxivə daxil olan hər yolu göstərir. `qa-files.txt` müvəqqəti test qovluğuna əlavə edilən 56 yolu göstərir. Aşağıdakı commit siyahıları yalnız baza reviziyasından fərqlənən faylları əhatə edir. `reviewed.sha256` hər iki manifestdəki məzmunu, QA manifestinin özünü, yoxlama skriptini və Git istisnalarını təsdiqləyir.
- Linux x86-64, CPython 3.12.3. 77 Python paketinin wheel hash-i kilidlənib. Təmiz virtual mühitdə oflayn, hash yoxlaması ilə quraşdırma və `pip check` keçdi. Frontend Node 18.19.1 və npm 9.2.0 ilə `package-lock.json` əsasında oflayn quruldu. Təsdiqlənmiş wheel və npm keşləri oflayn yığım üçün ayrıca saxlanmalıdır.
- API və Celery eyni arxivdən import edildi. Webhook marşrutu, davamlı hadisə və dashboard task qeydiyyatı, import edilmiş tətbiq modullarının mənşəyi və söndürülmüş göndəriş bayraqları yoxlanıldı. Tətbiq proseslərini başlatmaq üçün nəzərdə tutulan rollar eyni reliz kökünü və aktiv Python mühitini istifadə edir. `start.sh` hər iki rol üçün `WHATSAPP_OUTBOUND_ENABLED=false` və `WHATSAPP_REPLY_ON_INGEST=false` təyin edir. Birbaşa Uvicorn/Celery çağırışında bu mühafizə tətbiq olunmur, köhnə tətbiq kodunda hər iki standart dəyər `True` olaraq qalır.
- 162 unit testi və 34 izolə edilmiş backend testi keçdi. Yeddi Alembic addımı real PostgreSQL-də təsadüfi boş sxemə tətbiq edildi. İdentifikatorların ardıcıllığı, yeganə head, versiya cədvəli və əsas cədvəllər yoxlanıldı. Sintetik mənbələrlə webhook, dispatch, outbox, konflikt, bərpa və RAG istinadları yoxlanıldı. Oflayn dashboard build və 6 Vitest testi keçdi. Bir Qdrant restart testi port məhdudiyyəti səbəbilə seçimdən çıxarıldı. Real model inteqrasiyaları bu test seçiminə daxil edilmədi.
- İzolyasiya yoxlamaları hər iki konteynerin `wam-e2e` Compose layihəsini, loopback portlarını, PostgreSQL rolunu, baza adını, ictimai sxemin reviziyasını və Qdrant collections cavabını təsdiqləyir. Redis testləri öz Unix soketindən istifadə edir. Bəzi sınaqlar Qdrant-ı yaddaşda və ya əlçatmaz saxta ünvanda yoxlayır.
- Mövcud PostgreSQL, Qdrant, Redis, Evolution, Ollama, model çəkiləri, dashboard üçün veb-server və məxfi mühit dəyişənləri ayrıca təmin edilir. Arxiv tətbiq mənbəyini və dashboard yığım girişlərini daşıyır. Production xidmətlərinin konfiqurasiyası bu yoxlamanın əhatəsindən kənardadır.

## Təkrar yoxlama

Təsdiqlənmiş wheel qovluğunun yolunu `WHEELHOUSE` ilə verin. Əmrlər checkout-un kökündən işlədilir. Son addım işlək izolə edilmiş `wam-e2e` infrastrukturu, Docker oxuma icazəsi, FFmpeg, redis-server və dolu npm keşi tələb edir.

```sh
set -eu
sha256sum --quiet -c release/phase7/reviewed.sha256
work=$(mktemp -d)
python3.12 -m venv "$work/venv"
export PATH="$work/venv/bin:$PATH"
python -m pip install --no-index --only-binary=:all: --require-hashes --find-links "${WHEELHOUSE:?}" -r release/phase7/requirements-linux-py312.lock
python -m pip check
python release/phase7/package.py "$work/phase7.tar"
sh release/phase7/verify.sh
```

## Commit sərhədləri

Açıq commit təsdiqindən sonra baza SHA-sından ayrıca təmiz klonda bu faylların nəzərdən keçirilmiş işçi nüsxələrini köçürün. Hər qrupu ayrıca və yalnız sadalanmış yollarla stage edin. Hər commit-dən əvvəl staged yolları və diff-i yoxlayın. Əsas worktree-dəki iki ORM faylının mövcud indeks versiyalarını qoruyun. Son commit-dən təmiz checkout götürüb hash-ləri, yığımı və izolə edilmiş testləri təkrar yoxlayın. Production deploy ayrıca təsdiq tələb edir.

### 1. Backend, ORM, miqrasiyalar və məlumat yolu (59 fayl)

```text
.gitignore
app/api/v1/dashboard.py
app/api/v1/evolution.py
app/api/v1/whatsapp.py
app/core/config.py
app/core/dashboard_security.py
app/core/message_identity.py
app/database/models/__init__.py
app/database/models/historical_import.py
app/database/models/memory.py
app/database/models/whatsapp.py
app/database/postgres.py
app/database/repositories/dashboard_repository.py
app/database/repositories/evolution_contact_repository.py
app/database/repositories/historical_import_repository.py
app/database/repositories/memory_repository.py
app/database/repositories/qdrant_repository.py
app/database/repositories/webhook_dispatch_repository.py
app/database/repositories/webhook_repository.py
app/main.py
app/prompts/analysis.py
app/prompts/summary.py
app/schemas/analysis.py
app/schemas/dashboard.py
app/schemas/evolution.py
app/schemas/historical_import.py
app/schemas/memory.py
app/schemas/summary.py
app/services/analysis_service.py
app/services/conversation_summary_service.py
app/services/dashboard_service.py
app/services/evolution_history_source.py
app/services/evolution_identity.py
app/services/evolution_message_service.py
app/services/evolution_service.py
app/services/historical_identity.py
app/services/historical_import.py
app/services/historical_import_preflight.py
app/services/hybrid_retrieval_service.py
app/services/memory_ingestion_service.py
app/services/memory_retrieval_service.py
app/services/project_reference.py
app/services/summary_grounding.py
app/services/summary_jobs.py
app/services/uncertainty.py
app/services/webhook_dispatch.py
app/services/webhook_lease.py
app/services/whatsapp_message_service.py
app/services/whatsapp_service.py
app/workers/celery_app.py
app/workers/dashboard_worker.py
app/workers/ingestion_worker.py
migrations/versions/0e4a18f14f01_entity_facts.py
migrations/versions/81f03d4f5b62_webhook_lease.py
migrations/versions/90ea1ab42861_historical_import.py
migrations/versions/b17c1eb91d4a_reply_attempt.py
migrations/versions/c02fa123d9ab_durable_recovery.py
scripts/historical_migration_preflight.py
scripts/import_evolution_history.py
```

### 2. Dashboard yığım mənbələri (13 fayl)

```text
frontend/.gitignore
frontend/index.html
frontend/package-lock.json
frontend/package.json
frontend/postcss.config.cjs
frontend/src/format.ts
frontend/src/main.tsx
frontend/src/panels.tsx
frontend/src/style.css
frontend/src/summary-view.tsx
frontend/tailwind.config.cjs
frontend/tsconfig.json
frontend/vite.config.ts
```

### 3. İzolə edilmiş QA və regressiyalar (39 fayl)

```text
docker-compose.e2e.yml
frontend/src/format.test.ts
tests/integration/e2e_support.py
tests/integration/test_evolution_e2e.py
tests/integration/test_memory_e2e.py
tests/integration/test_rag_e2e.py
tests/integration/test_worker_sequential.py
tests/isolated/README.md
tests/isolated/release_e2e.py
tests/isolated/test_dashboard_postgres.py
tests/isolated/test_dispatch_recovery.py
tests/isolated/test_historical_import.py
tests/isolated/test_project_reference_postgres.py
tests/isolated/test_release_migration.py
tests/isolated/test_uncertainty_postgres.py
tests/isolated/test_vector_recovery.py
tests/isolated/test_webhook_postgres.py
tests/unit/test_analysis_uncertainty.py
tests/unit/test_celery_dispatch.py
tests/unit/test_config.py
tests/unit/test_conversation_summary.py
tests/unit/test_dashboard_api.py
tests/unit/test_dashboard_contact_search.py
tests/unit/test_dashboard_security.py
tests/unit/test_evolution_history_source.py
tests/unit/test_evolution_unit.py
tests/unit/test_fact_entity_grounding.py
tests/unit/test_historical_import_preflight.py
tests/unit/test_memory_fencing.py
tests/unit/test_migration_schema.py
tests/unit/test_outbox_qdrant_local.py
tests/unit/test_outbox_safety.py
tests/unit/test_reference_resolution.py
tests/unit/test_reprocess_guard.py
tests/unit/test_summary_service.py
tests/unit/test_temporal_identity_regression.py
tests/unit/test_webhook_enqueue_recovery.py
tests/unit/test_whatsapp_send_safety.py
tests/unit/test_whatsapp_unit.py
```

### 4. Reliz konfiqurasiyası və təkrar yığım (9 fayl)

```text
.env.example
release/phase7/REVIEW.md
release/phase7/files.txt
release/phase7/package.py
release/phase7/qa-files.txt
release/phase7/requirements-linux-py312.lock
release/phase7/reviewed.sha256
release/phase7/start.sh
release/phase7/verify.sh
```
