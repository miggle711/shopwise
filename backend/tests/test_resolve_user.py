"""Tests for session_identity.py's resolve_user (#82) — the shared identity
resolver used by every route/tool that currently calls
get_or_create_shadow_user. Uses the same in-memory async SQLite fixture
pattern as test_session_identity.py.
"""

import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from auth import create_access_token
from db import Base
from session_identity import get_or_create_shadow_user, resolve_user


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    async with session_factory() as s:
        yield s

    await engine.dispose()


async def test_resolves_to_the_real_user_for_a_valid_token(session):
    real_user = await get_or_create_shadow_user(session, "not-used-for-this-user")
    real_user.name = "Real Account Holder"
    await session.commit()
    token = create_access_token(real_user.id)

    resolved = await resolve_user(session, authorization_header=f"Bearer {token}", session_id="irrelevant")

    assert resolved.id == real_user.id
    assert resolved.name == "Real Account Holder"


async def test_falls_back_to_guest_when_no_authorization_header(session):
    resolved = await resolve_user(session, authorization_header=None, session_id="guest-session-1")
    await session.commit()

    assert resolved.email == "session-guest-session-1@shadow.local"


async def test_falls_back_to_guest_for_a_malformed_token(session):
    resolved = await resolve_user(session, authorization_header="Bearer not-a-real-token", session_id="guest-session-2")
    await session.commit()

    assert resolved.email == "session-guest-session-2@shadow.local"


async def test_falls_back_to_guest_when_token_points_to_a_nonexistent_user(session):
    token = create_access_token(999999)

    resolved = await resolve_user(session, authorization_header=f"Bearer {token}", session_id="guest-session-3")
    await session.commit()

    assert resolved.email == "session-guest-session-3@shadow.local"


async def test_requires_bearer_scheme_prefix(session):
    # A bare token with no "Bearer " scheme is not a valid Authorization
    # header (RFC 7235) — must fall back to guest, not be lenient about it.
    real_user = await get_or_create_shadow_user(session, "not-used")
    await session.commit()
    token = create_access_token(real_user.id)

    resolved = await resolve_user(session, authorization_header=token, session_id="guest-session-4")
    await session.commit()

    assert resolved.id != real_user.id
    assert resolved.email == "session-guest-session-4@shadow.local"


async def test_bearer_scheme_is_case_insensitive(session):
    real_user = await get_or_create_shadow_user(session, "not-used")
    await session.commit()
    token = create_access_token(real_user.id)

    resolved = await resolve_user(session, authorization_header=f"bearer {token}", session_id="irrelevant")

    assert resolved.id == real_user.id


async def test_get_acting_user_prefers_user_id_over_session_id(session):
    from session_identity import get_acting_user

    guest = await get_or_create_shadow_user(session, "guest-session")
    account = await get_or_create_shadow_user(session, "account")
    await session.commit()

    acting = await get_acting_user(session, session_id="guest-session", user_id=account.id)

    assert acting.id == account.id
    assert acting.id != guest.id


async def test_get_acting_user_falls_back_to_guest_without_user_id(session):
    from session_identity import get_acting_user

    guest = await get_or_create_shadow_user(session, "guest-session")
    await session.commit()

    acting = await get_acting_user(session, session_id="guest-session", user_id=None)

    assert acting.id == guest.id


async def test_get_acting_user_falls_back_to_guest_for_a_deleted_user(session):
    from session_identity import get_acting_user

    acting = await get_acting_user(session, session_id="guest-session", user_id=99999)

    assert acting.email == "session-guest-session@shadow.local"
