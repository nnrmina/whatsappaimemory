"""API authentication and tenant/user isolation boundaries."""
import hmac
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException

from app.core.config import Settings, get_settings


@dataclass(frozen=True)
class AuthContext:
    """Verified tenant and user identity for every data-access call."""

    tenant_id: str
    user_id: str


def _extract_bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


async def get_auth_context(
    settings: Settings = Depends(get_settings),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
    x_tenant_id: str | None = Header(default=None, alias="X-Tenant-ID"),
    x_user_id: str | None = Header(default=None, alias="X-User-ID"),
) -> AuthContext:
    """Enforce API key authentication when configured and resolve tenant/user scope.

    In `production`, `API_KEY` is required by Settings validation.
    In `development`/`test`, if `API_KEY` is configured, it is strictly enforced;
    if unconfigured, local dev defaults (`default`/`default`) are allowed when headers
    are omitted so local tests remain ergonomic without exposing production.
    """
    configured_key = settings.api_key.strip()
    provided_key = x_api_key or _extract_bearer(authorization)

    if configured_key:
        if not provided_key or not hmac.compare_digest(provided_key, configured_key):
            raise HTTPException(status_code=401, detail="unauthorized")
        if not x_tenant_id or not x_user_id:
            raise HTTPException(status_code=400, detail="missing_tenant_or_user_header")
        return AuthContext(tenant_id=x_tenant_id.strip(), user_id=x_user_id.strip())

    if settings.app_env == "production":
        raise HTTPException(status_code=401, detail="unauthorized")

    tenant = (x_tenant_id or "default").strip() or "default"
    user = (x_user_id or "default").strip() or "default"
    return AuthContext(tenant_id=tenant, user_id=user)
