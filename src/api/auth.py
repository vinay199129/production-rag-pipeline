"""API authentication.

Single shared API key auth via the ``X-API-Key`` header. Returns the key
itself to downstream dependencies so the rate limiter can scope buckets
per-caller (today there is only one key in ``settings.api_key`` — when
this grows into per-user keys, the same dependency shape works without
endpoint changes).
"""

from __future__ import annotations

import hmac

from fastapi import Header, HTTPException, status

from src.settings import get_settings

API_KEY_HEADER = "X-API-Key"


async def require_api_key(
    x_api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
) -> str:
    """FastAPI dependency that validates the ``X-API-Key`` header.

    - 401 if the header is missing.
    - 403 if the header is present but does not match.

    Returns the validated key so other dependencies (rate limiting,
    audit logging) can identify the caller.
    """
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Missing {API_KEY_HEADER} header",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    expected = get_settings().api_key.get_secret_value()
    if not expected or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key",
        )
    return x_api_key
