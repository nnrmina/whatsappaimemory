"""A lost or ambiguous send response must not cause a second POST."""
import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import WhatsAppSendError
from app.services.whatsapp_service import WhatsAppCloudClient


@pytest.mark.parametrize("mode", ["timeout", "server_error"])
async def test_ambiguous_send_is_not_retried(mode: str) -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if mode == "timeout":
            raise httpx.ReadTimeout("test", request=request)
        return httpx.Response(503)

    settings = Settings(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None,
                        whatsapp_access_token="test", whatsapp_phone_number_id="123",
                        whatsapp_max_retries=3, whatsapp_outbound_enabled=True)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = WhatsAppCloudClient(settings, client=client)
        with pytest.raises(WhatsAppSendError):
            await service.send_text_message("test-recipient", "test")
    assert calls == 1


async def test_maintenance_outbound_switch_prevents_any_post() -> None:
    settings = Settings(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None,
                        whatsapp_outbound_enabled=False, whatsapp_reply_on_ingest=True,
                        whatsapp_access_token="test", whatsapp_phone_number_id="123")

    async def reject_request(request: httpx.Request) -> httpx.Response:
        pytest.fail("Outbound maintenance switch allowed an HTTP request")

    async with httpx.AsyncClient(transport=httpx.MockTransport(reject_request)) as client:
        service = WhatsAppCloudClient(settings, client=client)
        with pytest.raises(WhatsAppSendError, match="whatsapp_outbound_disabled"):
            await service.send_text_message("test-recipient", "test")
