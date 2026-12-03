"""Authenticate a dashboard token bound to one server-configured memory scope."""
import hmac

from fastapi import Depends, Header, HTTPException

from app.core.config import Settings, get_settings
from app.core.security import AuthContext, _extract_bearer


async def get_dashboard_auth(
    settings: Settings = Depends(get_settings),
    authorization: str | None = Header(default=None),
) -> AuthContext:
    """Resolve the dashboard identity solely from server-side configuration."""
    token = settings.dashboard_access_token
    tenant = settings.dashboard_tenant_id.strip()
    user = settings.dashboard_user_id.strip()
    if not token or not tenant or not user:
        raise HTTPException(status_code=503, detail="dashboard_not_configured")
    supplied = _extract_bearer(authorization)
    if supplied is None or not hmac.compare_digest(supplied.encode(), token.encode()):
        raise HTTPException(status_code=401, detail="unauthorized")
    return AuthContext(tenant_id=tenant, user_id=user)
