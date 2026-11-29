"""Admin authentication dependency using constant-time X-Admin-Key verification."""

import hmac
from typing import Annotated

from fastapi import Header, HTTPException, status

from app.config import get_settings


def require_admin(
    x_admin_key: Annotated[str | None, Header(alias="X-Admin-Key")] = None,
) -> None:
    """Verify the X-Admin-Key header against ADMIN_API_KEY."""
    settings = get_settings()
    configured_key = settings.admin_api_key
    if not configured_key or configured_key == "change-this-strong-admin-secret":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ADMIN_API_KEY is not configured on the server.",
        )
    if not x_admin_key or not hmac.compare_digest(x_admin_key, configured_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Admin-Key header.",
        )
