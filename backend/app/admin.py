import hmac

from fastapi import Header, HTTPException

from app.config import settings


async def require_admin(x_admin_key: str | None = Header(default=None)) -> None:
    """Gate for catalog writes. There are no admin accounts, so writes need the
    shared key in the X-Admin-Key header. With ADMIN_API_KEY unset the writes are
    off: a deploy that forgot the key must not fall back to open."""
    if not settings.admin_api_key:
        raise HTTPException(status_code=403, detail="Catalog writes are disabled: ADMIN_API_KEY is not set.")
    if x_admin_key is None or not hmac.compare_digest(x_admin_key, settings.admin_api_key):
        raise HTTPException(status_code=401, detail="Invalid or missing admin key.")
