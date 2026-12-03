#!/bin/sh
# Launch either role from the root of the extracted release.
set -eu
cd "$(dirname "$0")/../.."
export WHATSAPP_OUTBOUND_ENABLED=false WHATSAPP_REPLY_ON_INGEST=false
case "${1-}" in
  api) exec python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 ;;
  worker) exec python -m celery -A app.workers.celery_app:celery_app worker --loglevel=INFO ;;
  *) echo "Usage: sh release/phase7/start.sh api|worker" >&2; exit 2 ;;
esac
