"""Address routes (POST/GET/DELETE /addresses), called directly against in-memory
SQLite with get_session patched, like test_cart_routes.py (no TestClient: see the
note at the top of that file)."""

from contextlib import asynccontextmanager

import pytest
import pytest_asyncio
from fastapi import HTTPException, Request
from pydantic import ValidationError
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from auth import create_access_token
from db import Base
from models_db import Address, Product, User
from app.models import AddToCartRequest, CheckoutRequest, CreateAddressRequest
from app.routes import addresses as address_routes
from app.routes import cart as cart_routes
from app.routes.addresses import MAX_ADDRESSES_PER_USER


@pytest_asyncio.fixture
async def session(mocker):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_sqlite_fk(dbapi_connection, connection_record):
        dbapi_connection.execute("PRAGMA foreign_keys=ON")

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    async with factory() as s:

        @asynccontextmanager
        async def _fake_get_session():
            try:
                yield s
            finally:
                await s.rollback()

        mocker.patch("app.routes.addresses.get_session", _fake_get_session)
        mocker.patch("app.routes.cart.get_session", _fake_get_session)
        yield s

    await engine.dispose()


def _request(token: str | None = None) -> Request:
    headers = [(b"authorization", f"Bearer {token}".encode())] if token else []
    return Request({"type": "http", "headers": headers})


def _body(session_id="guest-1", **overrides) -> CreateAddressRequest:
    fields = dict(session_id=session_id, street="1 Main St", city="Springfield", zip_code="00000", country="US")
    return CreateAddressRequest(**{**fields, **overrides})


async def test_guest_creates_an_address_and_sees_it_listed(session):
    created = await address_routes.create_address(_request(), _body(state="IL"))
    listed = await address_routes.list_addresses(_request(), "guest-1")

    assert created.street == "1 Main St" and created.state == "IL"
    assert [a.id for a in listed] == [created.id]


async def test_blank_state_is_stored_as_none(session):
    created = await address_routes.create_address(_request(), _body(state="  "))
    assert created.state is None


async def test_one_guest_cannot_see_another_guests_addresses(session):
    await address_routes.create_address(_request(), _body("guest-1"))

    assert await address_routes.list_addresses(_request(), "guest-2") == []


async def test_account_addresses_are_separate_from_a_guest_using_the_same_session_id(session):
    account = User(email="real@example.com", name="Real", password_hash="x")
    session.add(account)
    await session.commit()
    token = create_access_token(account.id)

    await address_routes.create_address(_request(token), _body("shared-id"))

    assert len(await address_routes.list_addresses(_request(token), "shared-id")) == 1
    assert await address_routes.list_addresses(_request(), "shared-id") == []


@pytest.mark.parametrize("field,value", [("street", ""), ("street", "   "), ("city", ""), ("zip_code", ""), ("country", ""), ("street", "x" * 201), ("zip_code", "1" * 21)])
def test_bad_fields_are_rejected(field, value):
    with pytest.raises(ValidationError):
        _body(**{field: value})


def test_fields_are_trimmed():
    assert _body(street="  1 Main St  ").street == "1 Main St"


async def test_address_count_is_capped(session):
    for _ in range(MAX_ADDRESSES_PER_USER):
        await address_routes.create_address(_request(), _body())

    with pytest.raises(HTTPException) as err:
        await address_routes.create_address(_request(), _body())
    assert err.value.status_code == 400


async def test_owner_deletes_their_address(session):
    created = await address_routes.create_address(_request(), _body())

    await address_routes.delete_address(_request(), created.id, session_id="guest-1")

    assert await address_routes.list_addresses(_request(), "guest-1") == []


async def test_deleting_someone_elses_address_is_a_404_and_leaves_it(session):
    created = await address_routes.create_address(_request(), _body("owner"))

    with pytest.raises(HTTPException) as err:
        await address_routes.delete_address(_request(), created.id, session_id="intruder")

    assert err.value.status_code == 404
    assert len(await address_routes.list_addresses(_request(), "owner")) == 1


async def test_deleting_an_unknown_address_is_a_404(session):
    with pytest.raises(HTTPException) as err:
        await address_routes.delete_address(_request(), 999, session_id="guest-1")
    assert err.value.status_code == 404


async def test_an_address_used_by_an_order_cannot_be_deleted(session):
    session.add(Product(id="p1", name="Widget", category="Home", price=5.0))
    await session.commit()
    created = await address_routes.create_address(_request(), _body("buyer"))
    await cart_routes.add_to_cart(_request(), AddToCartRequest(session_id="buyer", product_id="p1", quantity=1))
    await cart_routes.checkout(_request(), CheckoutRequest(session_id="buyer", address_id=created.id))

    with pytest.raises(HTTPException) as err:
        await address_routes.delete_address(_request(), created.id, session_id="buyer")

    assert err.value.status_code == 409
    assert (await session.execute(select(Address).where(Address.id == created.id))).scalar_one_or_none() is not None


async def test_a_new_account_can_check_out_with_an_address_it_created(session):
    """The gap this closes: a signed-up user had no way to get an address, so checkout always failed."""
    session.add(Product(id="p1", name="Widget", category="Home", price=5.0))
    account = User(email="new@example.com", name="New", password_hash="x")
    session.add(account)
    await session.commit()
    token = create_access_token(account.id)

    address = await address_routes.create_address(_request(token), _body("browser-1"))
    await cart_routes.add_to_cart(_request(token), AddToCartRequest(session_id="browser-1", product_id="p1", quantity=2))
    response = await cart_routes.checkout(_request(token), CheckoutRequest(session_id="browser-1", address_id=address.id))

    assert response.order.address_id == address.id
    assert response.order.payment_status == "succeeded"
