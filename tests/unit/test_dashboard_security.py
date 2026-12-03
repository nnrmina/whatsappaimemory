"""Dashboard access binds the caller to the server-configured memory owner."""
import pytest
from fastapi import HTTPException

from app.core.config import Settings
from app.core.dashboard_security import get_dashboard_auth


def settings(**kwargs):
    return Settings(postgres_db="test", postgres_user="test", postgres_password="test",
                    _env_file=None, **kwargs)


async def test_dashboard_access_requires_complete_configuration():
    with pytest.raises(HTTPException) as error:
        await get_dashboard_auth(settings(), "Bearer arbitrary")
    assert error.value.status_code == 503


@pytest.mark.parametrize("header", [None, "Bearer wrong", "Basic secret", "Bearer sécret"])
async def test_dashboard_access_rejects_invalid_credentials(header):
    config = settings(dashboard_access_token="secret", dashboard_tenant_id="tenant",
                      dashboard_user_id="user")
    with pytest.raises(HTTPException) as error:
        await get_dashboard_auth(config, header)
    assert error.value.status_code == 401


async def test_dashboard_access_returns_configured_identity():
    config = settings(dashboard_access_token="secret", dashboard_tenant_id="tenant",
                      dashboard_user_id="user")
    identity = await get_dashboard_auth(config, "Bearer secret")
    assert (identity.tenant_id, identity.user_id) == ("tenant", "user")
