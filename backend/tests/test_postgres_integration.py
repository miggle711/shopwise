"""Tests against a real Postgres, for what the in-memory SQLite tests can't show:
that the Alembic migrations build the schema the models expect, and how the cart
and checkout routes behave when two requests run at the same time.

Skipped unless TEST_DATABASE_URL points at a throwaway Postgres database, for
example postgresql+asyncpg://postgres:postgres@localhost:5544/shopwise_test.
The module drops and recreates the public schema, so never point it at data you
want to keep.
"""

import asyncio
import os
import subprocess
import sys

import pytest
import pytest_asyncio
from fastapi import HTTPException, Request
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.models import AddToCartRequest, CheckoutRequest
import cart_tools
from app.routes import addresses as address_routes
from app.routes import cart as cart_routes
from db import Base
from models_db import Address, Cart, CartItem, Order, OrderItem, Payment, Product, User
from session_identity import get_or_create_shadow_user

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL")

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(not TEST_DATABASE_URL, reason="TEST_DATABASE_URL is not set"),
]

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


async def _reset_schema() -> None:
    engine = create_async_engine(TEST_DATABASE_URL, poolclass=NullPool)
    async with engine.begin() as conn:
        await conn.execute(text("DROP SCHEMA public CASCADE"))
        await conn.execute(text("CREATE SCHEMA public"))
    await engine.dispose()


@pytest.fixture(scope="module", autouse=True)
def migrated_schema():
    """An empty schema brought to head by the real migrations, once per module."""
    asyncio.run(_reset_schema())
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=BACKEND_DIR,
        env={**os.environ, "DATABASE_URL": TEST_DATABASE_URL},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest_asyncio.fixture
async def engine():
    engine = create_async_engine(TEST_DATABASE_URL, poolclass=NullPool)
    async with engine.begin() as conn:
        tables = ", ".join(f'"{t.name}"' for t in Base.metadata.sorted_tables)
        await conn.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def factory(engine, mocker):
    factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    mocker.patch("app.routes.cart.get_session", lambda: factory())
    mocker.patch("cart_tools.get_session", lambda: factory())
    mocker.patch("app.routes.addresses.get_session", lambda: factory())
    return factory


def _request() -> Request:
    return Request({"type": "http", "headers": []})


async def _seed_product(factory, product_id="p1", price=10.0):
    async with factory() as s:
        s.add(Product(id=product_id, name="Thing", category="Home", price=price))
        await s.commit()


async def _seed_buyer(factory, session_id="buyer"):
    """A guest with an address, returned as (user_id, address_id)."""
    async with factory() as s:
        user = await get_or_create_shadow_user(s, session_id)
        address = Address(user_id=user.id, street="1 Main St", city="Town", zip_code="00000", country="US")
        s.add(address)
        await s.commit()
        return user.id, address.id


async def _count(factory, model) -> int:
    async with factory() as s:
        return (await s.execute(select(func.count()).select_from(model))).scalar_one()


async def test_migrations_build_the_schema_the_models_describe(engine):
    """No drift: autogenerate finds nothing to add, drop or change."""
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    def diff(sync_conn):
        return compare_metadata(MigrationContext.configure(sync_conn), Base.metadata)

    async with engine.connect() as conn:
        differences = await conn.run_sync(diff)
    assert differences == []


async def test_checkout_writes_order_items_payment_and_clears_cart(factory):
    await _seed_product(factory, price=12.5)
    _, address_id = await _seed_buyer(factory)
    await cart_routes.add_to_cart(_request(), AddToCartRequest(session_id="buyer", product_id="p1", quantity=3))

    response = await cart_routes.checkout(_request(), CheckoutRequest(session_id="buyer", address_id=address_id))

    assert response.order.payment_status == "succeeded"
    assert [(i.product_id, i.quantity, i.unit_price) for i in response.order.items] == [("p1", 3, 12.5)]
    assert await _count(factory, Order) == 1
    assert await _count(factory, Payment) == 1
    assert await _count(factory, CartItem) == 0


async def test_failed_checkout_leaves_the_cart_and_orders_untouched(factory, mocker):
    await _seed_product(factory)
    _, address_id = await _seed_buyer(factory)
    await cart_routes.add_to_cart(_request(), AddToCartRequest(session_id="buyer", product_id="p1", quantity=2))
    mocker.patch("app.routes.cart.Payment", side_effect=RuntimeError("payment provider down"))

    with pytest.raises(HTTPException) as err:
        await cart_routes.checkout(_request(), CheckoutRequest(session_id="buyer", address_id=address_id))

    assert err.value.status_code == 500
    assert await _count(factory, Order) == 0
    assert await _count(factory, OrderItem) == 0
    assert await _count(factory, CartItem) == 1


async def test_two_simultaneous_checkouts_place_one_order(factory):
    await _seed_product(factory)
    _, address_id = await _seed_buyer(factory)
    await cart_routes.add_to_cart(_request(), AddToCartRequest(session_id="buyer", product_id="p1", quantity=1))
    body = CheckoutRequest(session_id="buyer", address_id=address_id)

    results = await asyncio.gather(
        cart_routes.checkout(_request(), body),
        cart_routes.checkout(_request(), body),
        return_exceptions=True,
    )

    placed = [r for r in results if not isinstance(r, Exception)]
    assert len(placed) == 1, results
    assert await _count(factory, Order) == 1
    assert await _count(factory, Payment) == 1


async def test_simultaneous_adds_of_one_product_all_count(factory):
    await _seed_product(factory)
    await cart_routes.add_to_cart(_request(), AddToCartRequest(session_id="buyer", product_id="p1", quantity=1))

    results = await asyncio.gather(
        *[cart_routes.add_to_cart(_request(), AddToCartRequest(session_id="buyer", product_id="p1", quantity=1)) for _ in range(5)],
        return_exceptions=True,
    )

    assert not [r for r in results if isinstance(r, Exception)], results
    async with factory() as s:
        quantity = (await s.execute(select(CartItem.quantity))).scalar_one()
    assert quantity == 6


async def test_first_requests_from_a_new_guest_arriving_together_all_succeed(factory):
    """A brand-new session_id has no user or cart yet; two requests racing to create
    them must not make either one fail."""
    await _seed_product(factory)
    await _seed_product(factory, product_id="p2")

    results = await asyncio.gather(
        cart_routes.add_to_cart(_request(), AddToCartRequest(session_id="fresh", product_id="p1", quantity=1)),
        cart_routes.add_to_cart(_request(), AddToCartRequest(session_id="fresh", product_id="p2", quantity=1)),
        return_exceptions=True,
    )

    assert not [r for r in results if isinstance(r, Exception)], results
    async with factory() as s:
        assert (await s.execute(select(func.count()).select_from(User))).scalar_one() == 1
        assert (await s.execute(select(func.count()).select_from(Cart))).scalar_one() == 1


async def test_simultaneous_agent_tool_adds_all_count(factory):
    """The agent's add_to_cart tool has its own code path, so it needs the same guarantee."""
    await _seed_product(factory)

    results = await asyncio.gather(
        *[cart_tools.add_to_cart_impl("p1", 1, session_id="buyer", user_id=None) for _ in range(5)]
    )

    assert all('"error"' not in r for r in results), results
    async with factory() as s:
        quantity = (await s.execute(select(CartItem.quantity))).scalar_one()
    assert quantity == 5


async def test_an_address_used_by_an_order_cannot_be_deleted(factory):
    """Postgres enforces the RESTRICT foreign key from orders to addresses."""
    await _seed_product(factory)
    _, address_id = await _seed_buyer(factory)
    await cart_routes.add_to_cart(_request(), AddToCartRequest(session_id="buyer", product_id="p1", quantity=1))
    await cart_routes.checkout(_request(), CheckoutRequest(session_id="buyer", address_id=address_id))

    with pytest.raises(HTTPException) as err:
        await address_routes.delete_address(_request(), address_id, session_id="buyer")

    assert err.value.status_code == 409
    assert await _count(factory, Address) == 1
