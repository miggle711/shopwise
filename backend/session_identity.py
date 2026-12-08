import logging

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from auth import decode_access_token, extract_bearer_token
from models_db import User

logger = logging.getLogger(__name__)


def _shadow_email(session_id: str) -> str:
    return f"session-{session_id}@shadow.local"


async def get_shadow_user(session: AsyncSession, session_id: str) -> User | None:
    """The guest user for a session_id, or None if that session never needed
    one. Unlike get_or_create_shadow_user, never creates a row."""
    result = await session.execute(select(User).where(User.email == _shadow_email(session_id)))
    return result.scalar_one_or_none()


async def get_or_create_shadow_user(session: AsyncSession, session_id: str) -> User:
    """Resolves a browser session_id to a Postgres User row for cart/order
    ownership, since there is no real authentication."""
    user = await get_shadow_user(session, session_id)
    if user is None:
        user = User(email=_shadow_email(session_id), name="Session User")
        try:
            # A savepoint, so losing a race to another request for the same new
            # session_id (the email is unique) undoes only this insert.
            async with session.begin_nested():
                session.add(user)
            logger.info("Created shadow user %s for session %s", user.id, session_id)
        except IntegrityError:
            user = await get_shadow_user(session, session_id)
            if user is None:
                raise
    return user


async def get_acting_user(session: AsyncSession, *, session_id: str, user_id: int | None) -> User:
    """Resolves the acting user from an already-verified user_id (taken from
    a validated JWT, never from the client body), falling back to the guest
    shadow user keyed by session_id.

    For callers that no longer have the request, like the agent's cart and
    order tools, which only receive what the chat route injected.
    """
    if user_id is not None:
        user = await session.get(User, user_id)
        if user is not None:
            return user
        logger.warning("Valid JWT for nonexistent user_id=%s; falling back to guest identity", user_id)

    return await get_or_create_shadow_user(session, session_id)


async def resolve_user(session: AsyncSession, *, authorization_header: str | None, session_id: str) -> User:
    """Resolves the acting identity for a request: a real logged-in user if
    a valid JWT is present in authorization_header, otherwise the existing
    shadow-user (guest) flow keyed by session_id (#82).

    Every route/tool that currently calls get_or_create_shadow_user directly
    should call this instead: same User return shape either way, so nothing
    downstream (cart_tools.py, order_tools.py) needs to change to support
    real accounts.
    """
    token = extract_bearer_token(authorization_header)
    user_id = decode_access_token(token) if token is not None else None
    return await get_acting_user(session, session_id=session_id, user_id=user_id)
