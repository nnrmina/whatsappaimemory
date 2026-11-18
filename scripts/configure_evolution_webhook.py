"""Configure Evolution API v2 instance webhook to deliver ONLY MESSAGES_UPSERT.

Usage:
  EVOLUTION_API_KEY=... EVOLUTION_WEBHOOK_SECRET=... \\
  python -m scripts.configure_evolution_webhook [WEBHOOK_URL]

Default WEBHOOK_URL uses Docker bridge gateway http://172.19.0.1:8000/api/v1/webhooks/evolution
(never localhost, because Evolution runs inside a Docker container).
"""
import os
import sys

import httpx

from app.core.config import get_settings


def main() -> None:
    s = get_settings()
    api_key = os.environ.get("EVOLUTION_API_KEY") or s.evolution_api_key
    secret = os.environ.get("EVOLUTION_WEBHOOK_SECRET") or s.evolution_webhook_secret
    if not api_key or not secret:
        raise SystemExit("EVOLUTION_API_KEY and EVOLUTION_WEBHOOK_SECRET must be set.")

    webhook_url = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "http://172.19.0.1:8000/api/v1/webhooks/evolution"
    )
    url = f"{s.evolution_api_url.rstrip('/')}/webhook/set/{s.evolution_instance_name}"
    body = {
        "webhook": {
            "enabled": True,
            "url": webhook_url,
            "byEvents": False,
            "base64": False,
            "headers": {"X-Evolution-Secret": secret},
            "events": ["MESSAGES_UPSERT"],
        }
    }
    resp = httpx.post(url, json=body, headers={"apikey": api_key}, timeout=15.0)
    resp.raise_for_status()
    print("Evolution webhook configured:", {"instance": s.evolution_instance_name, "url": webhook_url, "events": ["MESSAGES_UPSERT"]})


if __name__ == "__main__":
    main()
