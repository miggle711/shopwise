"""Tests for carrying a guest's cart into their account on login/signup (#84).

Same in-memory async SQLite pattern as test_cart_tools.py, calling the merge
and the auth route helper directly rather than through TestClient.
"""

import pytest_asyncio
from sqlalchemy import event, func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.routes import auth as auth_routes
from cart_tools import merge_guest_cart
from db import Base
from models_db import Cart, CartItem, Product, User
from session_identity import get_or_create_shadow_user


@pytest_asyncio.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_sqlite_fk(dbapi_connection, connection_record):
        dbapi_connection.execute("PRAGMA foreign_keys=ON")

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    async with factory() as s:
        s.add_all(
            [
                Product(id="p1", name="Widget", category="Electronics", price=10.0),
                Product(id="p2", name="Gadget", category="Electronics", price=20.0),
            ]
        )
        await s.commit()

    yield factory
    await engine.dispose()


@pytest_asyncio.fixture
async def session(session_factory):
    async with session_factory() as s:
        yield s


async def _account(session, email="real@example.com") -> User:
    user = User(email=email, name="Real", password_hash="x")
    session.add(user)
    await session.commit()
    return user


async def _guest_cart(session, session_id, lines: dict[str, int]) -> User:
    guest = await get_or_create_shadow_user(session, session_id)
    cart = Cart(user_id=guest.id)
    session.add(cart)
    await session.flush()
    for product_id, quantity in lines.items():
        session.add(CartItem(cart_id=cart.id, product_id=product_id, quantity=quantity))
    await session.commit()
    return guest


async def _lines(session, user_id) -> dict[str, int]:
    result = await session.execute(
        select(CartItem.product_id, CartItem.quantity)
        .join(Cart, CartItem.cart_id == Cart.id)
        .where(Cart.user_id == user_id)
    )
    return dict(result.all())


async def test_guest_items_move_into_an_account_with_no_cart(session):
    account = await _account(session)
    guest = await _guest_cart(session, "s1", {"p1": 2, "p2": 1})

    merged = await merge_guest_cart(session, session_id="s1", user_id=account.id)
    await session.commit()

    assert merged == 2
    assert await _lines(session, account.id) == {"p1": 2, "p2": 1}
    assert await _lines(session, guest.id) == {}


async def test_quantities_add_up_when_both_carts_hold_the_product(session):
    account = await _account(session)
    cart = Cart(user_id=account.id)
    session.add(cart)
    await session.flush()
    session.add(CartItem(cart_id=cart.id, product_id="p1", quantity=3))
    await session.commit()
    guest = await _guest_cart(session, "s1", {"p1": 2, "p2": 1})

    await merge_guest_cart(session, session_id="s1", user_id=account.id)
    await session.commit()

    assert await _lines(session, account.id) == {"p1": 5, "p2": 1}
    assert await _lines(session, guest.id) == {}
    count = await session.scalar(select(func.count()).select_from(CartItem))
    assert count == 2  # no duplicate rows left behind


async def test_merging_twice_does_not_double_the_items(session):
    account = await _account(session)
    await _guest_cart(session, "s1", {"p1": 2})

    await merge_guest_cart(session, session_id="s1", user_id=account.id)
    await session.commit()
    again = await merge_guest_cart(session, session_id="s1", user_id=account.id)
    await session.commit()

    assert again == 0
    assert await _lines(session, account.id) == {"p1": 2}


async def test_no_guest_user_for_the_session_is_a_no_op(session):
    account = await _account(session)

    assert await merge_guest_cart(session, session_id="never-seen", user_id=account.id) == 0
    assert await session.scalar(select(func.count()).select_from(User)) == 1  # nothing created


async def test_guest_with_an_empty_cart_creates_no_account_cart(session):
    account = await _account(session)
    await get_or_create_shadow_user(session, "s1")
    await session.commit()

    assert await merge_guest_cart(session, session_id="s1", user_id=account.id) == 0
    assert await session.scalar(select(func.count()).select_from(Cart)) == 0


async def test_another_sessions_cart_is_left_alone(session):
    account = await _account(session)
    other = await _guest_cart(session, "someone-else", {"p1": 4})
    await _guest_cart(session, "s1", {"p2": 1})

    await merge_guest_cart(session, session_id="s1", user_id=account.id)
    await session.commit()

    assert await _lines(session, account.id) == {"p2": 1}
    assert await _lines(session, other.id) == {"p1": 4}


async def test_the_route_helper_merges_through_its_own_session(session_factory, mocker):
    async with session_factory() as s:
        account = await _account(s)
        await _guest_cart(s, "s1", {"p1": 2})
    mocker.patch.object(auth_routes, "get_session", side_effect=session_factory)

    await auth_routes._carry_over_guest_cart("s1", account.id)

    async with session_factory() as s:
        assert await _lines(s, account.id) == {"p1": 2}


async def test_the_route_helper_ignores_a_missing_session_id(mocker):
    get_session = mocker.patch.object(auth_routes, "get_session")

    await auth_routes._carry_over_guest_cart(None, 1)

    get_session.assert_not_called()


async def test_a_failed_merge_does_not_fail_the_login_or_log_the_session_id(mocker, caplog):
    mocker.patch.object(auth_routes, "get_session", side_effect=RuntimeError("db down"))

    await auth_routes._carry_over_guest_cart("secret-session-id", 1)  # must not raise

    assert "Could not merge a guest cart into user 1" in caplog.text
    assert "secret-session-id" not in caplog.text  # it's what claims the guest cart
