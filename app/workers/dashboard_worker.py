"""Background dashboard summary task."""
from app.database.postgres import get_sessionmaker
from app.schemas.dashboard import SummaryRequest
from app.services.dashboard_service import generate_summary
from app.workers.celery_app import celery_app
from app.workers.ingestion_worker import run_in_worker_loop


async def _summary(tenant, user, payload):
    async with get_sessionmaker()() as session:
        return await generate_summary(session, tenant, user, SummaryRequest.model_validate(payload))


@celery_app.task(name="dashboard.generate_summary", track_started=True)
def generate_summary_task(tenant: str, user: str, payload: dict):
    return run_in_worker_loop(_summary(tenant, user, payload))
