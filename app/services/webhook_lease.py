"""Renew webhook ownership using independent, short-lived sessions."""
import asyncio
import logging

from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from app.database.repositories.webhook_repository import LeaseLost, WebhookClaim, heartbeat_webhook

logger = logging.getLogger(__name__)


class WebhookLease:
    """Maintain an active lease while inference and external calls are in progress."""

    def __init__(self, engine: AsyncEngine, claim: WebhookClaim, lease_seconds: int = 300) -> None:
        self._sessions = async_sessionmaker(engine, expire_on_commit=False)
        self._claim = claim
        self._seconds = lease_seconds
        self._stop = asyncio.Event()
        self._lost = False
        self._task: asyncio.Task | None = None

    async def __aenter__(self) -> "WebhookLease":
        self._task = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, *_args: object) -> None:
        self._stop.set()
        if self._task:
            await self._task

    async def _run(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self._seconds / 3)
                return
            except TimeoutError:
                try:
                    async with self._sessions() as session:
                        renewed = await heartbeat_webhook(session, self._claim, self._seconds)
                        await session.commit()
                    if not renewed:
                        self._lost = True
                        return
                except Exception:
                    logger.warning("Webhook heartbeat failed", exc_info=True)
                    self._lost = True
                    return

    def ensure_active(self) -> None:
        """Fail closed when a heartbeat failed or ownership was lost."""
        if self._lost:
            raise LeaseLost("webhook heartbeat failed or lease was lost")
