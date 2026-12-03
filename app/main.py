from fastapi import FastAPI

from app.api.v1 import dashboard, analysis, chat, evolution, health, memories, transcriptions, whatsapp
from app.core.config import get_settings
from app.core.logging import setup_logging


def create_app() -> FastAPI:
    setup_logging(get_settings().log_level)
    app = FastAPI(title="WhatsApp AI Memory Assistant", version="0.1.0")
    app.include_router(health.router)  # /health (unversioned, for probes)
    app.include_router(transcriptions.router)
    app.include_router(analysis.router)
    app.include_router(memories.router)
    app.include_router(chat.router)
    app.include_router(dashboard.router)
    app.include_router(whatsapp.router)
    app.include_router(evolution.router)
    # Versioned API routers are mounted under /api/v1 in later phases.
    return app


app = create_app()
