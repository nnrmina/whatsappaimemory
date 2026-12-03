# Historical Import v1 — production keçidi

Bu plan `c02fa123d9ab` → `90ea1ab42861` keçidi üçündür.
Production miqrasiyası, son backup pəncərəsi və pilot idxalı ayrı qərarlardır.
Aşağıdakı yazma əmrlərini yalnız müvafiq əməliyyat təsdiqləndikdən sonra icra edin.

## Əhatə və əvvəlcədən yoxlama

- Tətbiqin PostgreSQL ünvanı loopback port 5432, baza `whatsapp_memory`, rol
  `wam` və mühərrik PostgreSQL 16-dır. Backup köməkçisi bu kimliyi və
  gözlənilən revision-u serverdə təsdiqləyir.
- Yeganə pending revision `90ea1ab42861`-dir. Miqrasiya tenant və user ilə
  əlaqəli iki boş jurnal cədvəli, iki primary key, bir kompozit foreign key
  və `source_messages` ilə `memory_audit_logs` üzərində iki adi indeks
  yaradır. Mesajların, faktların, entitilərin, webhook hadisələrinin və
  vector outbox qeydlərinin sətirlərinə toxunmur.
- Standart indeks qurularkən müvafiq cədvəllərə yazılar bloklanır.
  Ehtiyat nüsxə və müqayisə eyni PostgreSQL snapshot-ını istifadə edir.
  [CREATE INDEX](https://www.postgresql.org/docs/16/sql-createindex.html) ·
  [pg_dump](https://www.postgresql.org/docs/16/app-pgdump.html)
- Rehearsal snapshot-ında 17 mənbə mesajı, 12 fakt, 2 entiti, 17 tamamlanmış
  webhook hadisəsi və 48 sinxronlaşdırılmış vector outbox əməliyyatı vardı.
  Restore, upgrade və downgrade zamanı bütün 11 mövcud cədvəlin sətir
  heşləri və sayları, eləcə də mövcud sütunlar, indekslər və constraint-lər
  tutuşduruldu.
- Canlı API cari `SummaryJobManager` kodunu işlətmək üçün nəzarətlə
  yenidən başladılıb. Frontend və asılı servislər işləyir. API webhook
  qəbul edərkən və yaddaş yazan autentifikasiyalı çağırışları işlədərkən
  PostgreSQL-ə yaza bilər. Keçiddən əvvəl operator tətbiq girişini bağlamalı,
  aktiv xülasənin bitməsini gözləməli və API-ni dayandırmalıdır. Evolution
  konfiqurasiyasına toxunmayın. Celery worker və Beat bağlı qalır.
- `WHATSAPP_OUTBOUND_ENABLED=false` bütün Meta çıxış yollarını, o cümlədən
  sual, xəta və silinmə cavablarını bloklayır. `WHATSAPP_REPLY_ON_INGEST=false`
  də saxlanılır. Gələn webhook və media üçün istifadə olunan Meta etimad
  məlumatları öz yerində qalır. Son baxışda Redis-də köhnə Celery yoluna aid dörd
  `dashboard.generate_summary` tapşırığı var idi. Onları saxlayın.
  Digər queued tapşırıqlar, aktiv webhook, pending outbox və ya açıq client
  DB sessiyası varsa keçidi dayandırın. Çıxış təhlükəsizliyi ayrıca
  təsdiqlənənədək worker və Beat-i işə salmayın.

## Təsdiqdən sonra son backup və restore yoxlaması

Tətbiqə gedən yazma ingress-ini dayandırın və həmin pəncərədə onu bağlı saxlayın.
API-ni onu idarə edən terminal və ya supervisor vasitəsilə normal şəkildə
dayandırın. Supervisor yoxdursa, `ss` çıxışından təsdiqlənmiş API PID-nə
`kill -TERM -- "$verified_api_pid"` göndərin. Worker və Beat görünürsə eyni
qaydada dayandırın və işləyən tapşırıqların bitməsini gözləyin. Frontend statik
olaraq açıq qala bilər. Servis adları, sessiya və növbə sayları yenidən yoxlanmalıdır.

```bash
cd /home/pc/Desktop/whatsapp-ai-memory
set -euo pipefail
umask 077
ss -lnt '( sport = :8000 or sport = :8001 )'
.venv/bin/python - <<'PY_CHECK'
from app.core.config import get_settings

settings = get_settings()
if settings.whatsapp_outbound_enabled or settings.whatsapp_reply_on_ingest:
    raise SystemExit("Maintenance outbound guard is off")
PY_CHECK
.venv/bin/alembic heads
.venv/bin/python -m scripts.historical_migration_preflight drain-check --allow-queued-summaries

backup_root="$PWD/backups/production_migration_preflight"
git check-ignore -q "$backup_root/verify-probe/snapshot.dump"
final_dir=$(mktemp -d "$backup_root/historical-final.XXXXXX")
.venv/bin/python -m scripts.historical_migration_preflight capture "$final_dir" --quiesced
(cd "$final_dir" && sha256sum --check snapshot.sha256)
```

İlk `ss` yoxlamasında API listener-ləri görünürsə dayanıb səbəbini tapın.
`drain-check` uğursuzdursa davam etməyin. `--allow-queued-summaries` bəndi
yalnız növbədəki bütün tapşırıqlar köhnə xülasə işləridirsə tətbiq olunur.
Redis key və payload-ları olduğu kimi saxlanılır.

Ən son nüsxəni ayrıca müvəqqəti PostgreSQL 16 konteynerinə bərpa edin.
Bu yoxlama production rolu və hüquqlarını dəyişmir. Nüsxə məxfi məlumatdır.
Arxivi və checksum-u təsdiqlənmiş ehtiyat saxlama yerində qoruyun.

```bash
(
  set -euo pipefail
  restore_lab="wam-history-restore-$(openssl rand -hex 8)"
  export POSTGRES_PASSWORD=$(openssl rand -hex 24)
  export POSTGRES_USER=wam_test POSTGRES_DB=whatsapp_memory_test
  export POSTGRES_HOST=127.0.0.1 POSTGRES_PORT=55433 APP_ENV=test
  docker run -d --rm --pull never --name "$restore_lab" \
    --tmpfs /var/lib/postgresql/data -p 127.0.0.1:55433:5432 \
    -e POSTGRES_USER -e POSTGRES_DB -e POSTGRES_PASSWORD postgres:16
  trap 'docker rm -f "$restore_lab" >/dev/null' EXIT
  for attempt in $(seq 1 30); do
    if docker exec "$restore_lab" pg_isready -h 127.0.0.1 -U wam_test -d whatsapp_memory_test; then
      break
    fi
    sleep 1
  done
  PGPASSWORD="$POSTGRES_PASSWORD" pg_restore --exit-on-error --single-transaction \
    --no-owner --no-privileges -h 127.0.0.1 -p 55433 -U wam_test \
    -d whatsapp_memory_test "$final_dir/snapshot.dump"
  .venv/bin/python -m scripts.historical_migration_preflight inspect-isolated \
    --revision c02fa123d9ab > "$final_dir/final-restore.json"
  cmp "$final_dir/inventory.json" "$final_dir/final-restore.json"
)
```

## Təsdiqlənmiş production keçidi

Eyni shell və dəyişməyən tətbiq konfiqurasiyası ilə, ingress və writer-lər
hələ dayandırılmışkən:

```bash
.venv/bin/python -m scripts.historical_migration_preflight drain-check --allow-queued-summaries
.venv/bin/python -m scripts.historical_migration_preflight inspect-production \
  --revision c02fa123d9ab > "$final_dir/immediately-before.json"
cmp "$final_dir/inventory.json" "$final_dir/immediately-before.json"
timeout --signal=TERM 60s .venv/bin/alembic upgrade 90ea1ab42861
.venv/bin/python -m scripts.historical_migration_preflight inspect-production \
  --revision 90ea1ab42861 > "$final_dir/immediately-after.json"
.venv/bin/python -m scripts.historical_migration_preflight verify-upgrade \
  "$final_dir/inventory.json" "$final_dir/immediately-after.json"
```

Yoxlama uğurlu olduqdan sonra təsdiqlənmiş API-ni əvvəlki bind və supervisor
ilə bərpa edin. API əvvəldən manual olaraq loopback-də işləyirdisə, eyni
terminal rejimini ayrıca terminalda bərpa edin:

```bash
WHATSAPP_OUTBOUND_ENABLED=false WHATSAPP_REPLY_ON_INGEST=false \
  .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

`GET /health`, dashboard autentifikasiyası və Cinara-nın 17 mənbəsinin
görünməsini yoxlayın. İşləyən API-nin `/openapi.json` cavabında
`SummaryJob.properties.stage` sahəsi olmalıdır. Bu sahə yoxdursa cari
worker-siz xülasə kodu həmin prosesə yüklənməyib. Brauzerdə bir xülasə
yaradıb mənbə keçidini yoxlayın. Celery və Beat üçün mövcud təhlükəsizlik
qapısı qüvvədə qalır.

### Production sxeminin geri qaytarılması

Writer-lər bağlı qalmalıdır. Upgrade xətası olduqda əvvəl `inspect-production
--revision c02fa123d9ab` ilə transaction-ın geri döndüyünü yoxlayın.
Revision artıq `90ea1ab42861`-dirsə, aşağıdakı müqayisə iki jurnalın boş
olmasını və köhnə sətirlərin dəyişmədiyini tələb edir. Hər hansı yeni idxal
və ya başqa yazı varsa bu downgrade prosedurunu icra etməyin.

```bash
.venv/bin/python -m scripts.historical_migration_preflight drain-check --allow-queued-summaries
.venv/bin/python -m scripts.historical_migration_preflight inspect-production \
  --revision 90ea1ab42861 > "$final_dir/before-downgrade.json"
.venv/bin/python -m scripts.historical_migration_preflight verify-upgrade \
  "$final_dir/inventory.json" "$final_dir/before-downgrade.json"
timeout --signal=TERM 60s .venv/bin/alembic downgrade c02fa123d9ab
.venv/bin/python -m scripts.historical_migration_preflight inspect-production \
  --revision c02fa123d9ab > "$final_dir/after-downgrade.json"
cmp "$final_dir/inventory.json" "$final_dir/after-downgrade.json"
```

Schema müqayisəsi uğursuz olarsa ingress-i bağlı saxlayın. Son arxivi yuxarıdakı
restore əmrləri ilə ayrıca boş mühitdə yoxlayın. Canlı bazanı əvəzləmək ayrıca
bərpa qərarıdır. Ehtiyat nüsxə üzərindən avtomatik replacement yoxdur.

## Cinara-nın dəyişdirilməmiş beş mesajlıq manifesti

Manifest və təsdiqlənmiş hesab/JID/LID faylı Git tərəfindən istisna edilmiş
`backups/production_migration_preflight/cinara-pilot` qovluğunda saxlanır.
Production revision təsdiqləndikdən sonra istifadə ediləcək dry-run:

```bash
cd /home/pc/Desktop/whatsapp-ai-memory
set -euo pipefail
umask 077
pilot_dir="$PWD/backups/production_migration_preflight/cinara-pilot"
(cd "$pilot_dir" && sha256sum --status --check original.sha256)
.venv/bin/python -m scripts.historical_migration_preflight inspect-production \
  --revision 90ea1ab42861 > /dev/null
(
  export EVOLUTION_HISTORY_ACCOUNT="$(cat "$pilot_dir/account.json")"
  export EVOLUTION_ALLOWED_CHATS="$(jq -er '.conversations | join(",")' "$pilot_dir/account.json")"
  .venv/bin/python -m scripts.import_evolution_history dry-run \
    "$pilot_dir/selection.provisional.json" > "$pilot_dir/preview.json"
)
jq '{counts, valid_digest:(.approval_digest | test("^[a-f0-9]{64}$"))}' "$pilot_dir/preview.json"
```

İzolyasiyada gözlənilən nəticə iki `already_present` və üç daxil olan
`candidate` qeydidir. Karantin, emal xətası və digər namizəd varsa dayanın.
Gələcək ayrıca təsdiqlənmiş pilotdan sonra CLI `status` ilə məhz həmin paketə
aid üç yeni source UUID-ni və outbox vəziyyətini qeydə alın. Dashboard mənbə
yolunda üç yeni mesajın vaxtını yoxlayın. Orijinal provider ID-lərini
səlahiyyətli tenant/user sorğusunda mənbə metadata-sı ilə manifestə tutuşdurun. İki mövcud mesajın UUID-ləri və əvvəlki 17 mesaj saxlanmalıdır.

Pilotun kompensasiya proseduru ayrıca silmə təsdiqi tələb edir. Yalnız
`historical_batch_id` və tenant/user scope-u təsdiqlənmiş yeni source
UUID-lərini `DELETE /api/v1/memories/messages/{source_id}` ilə silmək olar.
`duplicate` qeydlərin UUID-ləri bu siyahıya daxil edilmir. Hər nəticədə
`deleted_postgres` və `qdrant_delete_pending` yoxlanır. Mövcud silmə yolu
temporal fakt tarixçəsini yenidən hesablayır və Qdrant silinməsini outbox-da
izləyir. Məlumatın yenidən idxalını bloklayan tombstone və audit qalır.
Bu əməliyyat boş qalmış entitiləri təmizləmədiyi üçün snapshot ilə bit-bit
eyni vəziyyət yaratmır. Bu preflight zamanı production idxalı və silmə əmri
icra edilmir.
