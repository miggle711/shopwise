"""Structural tests for the session-based cart/checkout identity resolution
(backend/app/routes/cart.py, #55) — exercised directly against the ORM via
the same in-memory async SQLite fixture pattern as test_models_db.py, not
through HTTP/TestClient. See test_product_writes_structural.py's docstring
for why a real TestClient-based integration suite was deliberately not
attempted (a known aiosqlite/TestClient event-loop bug).
"""

from contextlib import asynccontextmanager

import pytest
import pytest_asyncio
from fastapi import HTTPException, Request
from pydantic import ValidationError
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from auth import create_access_token
from cart_rules import MAX_ITEM_QUANTITY
from db import Base
from models_db import Address, Cart, CartItem, Order, OrderItem, Payment, Product, User
from session_identity import get_or_create_shadow_user, resolve_user
from app.models import AddToCartRequest, CheckoutRequest, UpdateCartItemRequest
from app.routes import cart as cart_routes
from app.routes.cart import _get_or_create_cart


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_sqlite_fk(dbapi_connection, connection_record):
        dbapi_connection.execute("PRAGMA foreign_keys=ON")

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    async with session_factory() as s:
        yield s

    await engine.dispose()


async def test_first_cart_action_creates_shadow_user_and_cart(session):
    user = await get_or_create_shadow_user(session, "session-1")
    cart = await _get_or_create_cart(session, user.id)
    await session.commit()

    assert user.email == "session-session-1@shadow.local"
    assert cart.user_id == user.id


async def test_repeat_cart_action_reuses_same_cart(session):
    user = await get_or_create_shadow_user(session, "session-1")
    first_cart = await _get_or_create_cart(session, user.id)
    await session.commit()

    # simulates a second /cart/add call with the same session_id
    same_user = await get_or_create_shadow_user(session, "session-1")
    second_cart = await _get_or_create_cart(session, same_user.id)
    await session.commit()

    assert first_cart.id == second_cart.id
    result = await session.execute(select(Cart))
    assert len(result.scalars().all()) == 1


async def test_checkout_address_ownership_check_rejects_other_users_address(session):
    owner = await get_or_create_shadow_user(session, "session-owner")
    other = await get_or_create_shadow_user(session, "session-other")
    address = Address(
        user_id=owner.id, street="1 Main St", city="Springfield", zip_code="00000", country="US"
    )
    session.add(address)
    await session.commit()

    # mirrors checkout()'s ownership check: Address.id == body.address_id AND Address.user_id == user.id
    result = await session.execute(
        select(Address).where(Address.id == address.id, Address.user_id == other.id)
    )
    assert result.scalar_one_or_none() is None

    result = await session.execute(
        select(Address).where(Address.id == address.id, Address.user_id == owner.id)
    )
    assert result.scalar_one_or_none() is not None


async def test_same_session_id_resolves_to_different_carts_authenticated_vs_guest(session):
    """cart.py's routes now resolve identity via resolve_user (#82), not
    get_or_create_shadow_user directly — a real account's cart must stay
    fully separate from a guest cart, even if a guest request happens to
    reuse the same session_id string a logged-in user's request also sends."""
    real_user = User(email="real@example.com", name="Real User", password_hash="irrelevant-for-this-test")
    session.add(real_user)
    await session.commit()
    real_cart = await _get_or_create_cart(session, real_user.id)
    await session.commit()

    token = create_access_token(real_user.id)
    shared_session_id = "same-session-id-both-requests"

    # Authenticated request: JWT present, resolves to the real account
    authenticated_user = await resolve_user(session, authorization_header=f"Bearer {token}", session_id=shared_session_id)
    await session.commit()
    assert authenticated_user.id == real_user.id

    # Guest request: no JWT, same session_id string — must NOT resolve to the real account
    guest_user = await resolve_user(session, authorization_header=None, session_id=shared_session_id)
    await session.commit()
    assert guest_user.id != real_user.id
    assert guest_user.email == f"session-{shared_session_id}@shadow.local"

    guest_cart = await _get_or_create_cart(session, guest_user.id)
    await session.commit()
    assert guest_cart.id != real_cart.id


# --- cart item routes check ownership ---------------------------------------
# PATCH/DELETE /cart/item/{id} used to take only an item id, so anyone could
# change or remove anyone's cart line. Called directly (no TestClient: see the
# note at the top of this file), with get_session patched to the fixture session.

def _request(token: str | None = None) -> Request:
    headers = [(b"authorization", f"Bearer {token}".encode())] if token else []
    return Request({"type": "http", "headers": headers})


@pytest.fixture
def use_session(session, mocker):
    @asynccontextmanager
    async def _fake_get_session():
        # The real session context closes on exit, which rolls back anything
        # that was not committed. Do the same here.
        try:
            yield session
        finally:
            await session.rollback()

    mocker.patch("app.routes.cart.get_session", _fake_get_session)
    return session


async def _line_for(session, session_id, quantity=2):
    """A cart line owned by the guest for this session_id."""
    if await session.get(Product, "p1") is None:
        session.add(Product(id="p1", name="Widget", category="Toys & Games", price=10.0))
    user = await get_or_create_shadow_user(session, session_id)
    cart = await _get_or_create_cart(session, user.id)
    item = CartItem(cart_id=cart.id, product_id="p1", quantity=quantity)
    session.add(item)
    await session.commit()
    return item.id


async def test_owner_can_change_and_remove_their_own_line(use_session):
    item_id = await _line_for(use_session, "owner")

    await cart_routes.update_cart_item(_request(), item_id, UpdateCartItemRequest(session_id="owner", quantity=5))
    assert (await use_session.get(CartItem, item_id)).quantity == 5

    await cart_routes.remove_cart_item(_request(), item_id, session_id="owner")
    assert await use_session.get(CartItem, item_id) is None


async def test_another_guest_cannot_change_the_line(use_session):
    item_id = await _line_for(use_session, "owner")

    with pytest.raises(HTTPException) as err:
        await cart_routes.update_cart_item(_request(), item_id, UpdateCartItemRequest(session_id="intruder", quantity=9))

    assert err.value.status_code == 404
    assert (await use_session.get(CartItem, item_id)).quantity == 2


async def test_another_guest_cannot_remove_the_line(use_session):
    item_id = await _line_for(use_session, "owner")

    with pytest.raises(HTTPException) as err:
        await cart_routes.remove_cart_item(_request(), item_id, session_id="intruder")

    assert err.value.status_code == 404
    assert await use_session.get(CartItem, item_id) is not None


async def test_a_logged_in_user_cannot_touch_a_guests_line_even_with_the_guests_session_id(use_session):
    item_id = await _line_for(use_session, "owner")
    account = User(email="b@example.com", name="B", password_hash="x")
    use_session.add(account)
    await use_session.commit()
    token = create_access_token(account.id)

    with pytest.raises(HTTPException) as err:
        await cart_routes.update_cart_item(_request(token), item_id, UpdateCartItemRequest(session_id="owner", quantity=9))

    assert err.value.status_code == 404
    assert (await use_session.get(CartItem, item_id)).quantity == 2


async def test_a_logged_in_owner_can_change_their_line_whatever_session_id_they_send(use_session):
    account = User(email="a@example.com", name="A", password_hash="x")
    use_session.add(account)
    use_session.add(Product(id="p1", name="Widget", category="Toys & Games", price=10.0))
    await use_session.commit()
    cart = await _get_or_create_cart(use_session, account.id)
    item = CartItem(cart_id=cart.id, product_id="p1", quantity=1)
    use_session.add(item)
    await use_session.commit()

    await cart_routes.update_cart_item(_request(create_access_token(account.id)), item.id, UpdateCartItemRequest(session_id="any", quantity=4))

    assert (await use_session.get(CartItem, item.id)).quantity == 4


async def test_unknown_item_is_a_404(use_session):
    with pytest.raises(HTTPException) as err:
        await cart_routes.remove_cart_item(_request(), 999, session_id="owner")

    assert err.value.status_code == 404


# --- checkout ----------------------------------------------------------------
# POST /checkout used to raise "A transaction is already begun on this Session" for
# every valid order: it opened session.begin() after earlier queries had already
# started a transaction. The mocked unit tests never reached that line.

async def _guest_with_line_and_address(session, session_id="buyer", quantity=2):
    await _line_for(session, session_id, quantity=quantity)
    user = await get_or_create_shadow_user(session, session_id)
    address = Address(user_id=user.id, street="1 Main St", city="Springfield", zip_code="00000", country="US")
    session.add(address)
    await session.commit()
    return address.id


async def test_checkout_places_the_order_charges_the_total_and_clears_the_cart(use_session):
    address_id = await _guest_with_line_and_address(use_session, quantity=2)

    response = await cart_routes.checkout(_request(), CheckoutRequest(session_id="buyer", address_id=address_id))

    assert response.message == "Order placed successfully"
    assert [(i.product_id, i.quantity, i.unit_price) for i in response.order.items] == [("p1", 2, 10.0)]
    payment = (await use_session.execute(select(Payment))).scalar_one()
    assert payment.amount == 20.0 and payment.status == "succeeded"
    assert (await use_session.execute(select(CartItem))).scalars().all() == []


async def test_checkout_with_an_empty_cart_is_a_400_and_places_no_order(use_session):
    user = await get_or_create_shadow_user(use_session, "buyer")
    address = Address(user_id=user.id, street="1 Main St", city="Springfield", zip_code="00000", country="US")
    use_session.add(address)
    await use_session.commit()

    with pytest.raises(HTTPException) as err:
        await cart_routes.checkout(_request(), CheckoutRequest(session_id="buyer", address_id=address.id))

    assert err.value.status_code == 400
    assert (await use_session.execute(select(Order))).scalars().all() == []


async def test_checkout_rejects_an_address_that_belongs_to_someone_else(use_session):
    owner_address = await _guest_with_line_and_address(use_session, "owner")
    await _line_for(use_session, "thief")

    with pytest.raises(HTTPException) as err:
        await cart_routes.checkout(_request(), CheckoutRequest(session_id="thief", address_id=owner_address))

    assert err.value.status_code == 400
    assert (await use_session.execute(select(Order))).scalars().all() == []


async def test_a_failure_while_placing_the_order_rolls_everything_back(use_session, mocker):
    address_id = await _guest_with_line_and_address(use_session, quantity=2)
    mocker.patch("app.routes.cart.Payment", side_effect=RuntimeError("payment provider down"))

    with pytest.raises(HTTPException) as err:
        await cart_routes.checkout(_request(), CheckoutRequest(session_id="buyer", address_id=address_id))

    assert err.value.status_code == 500
    # no order, no order items, and the cart is untouched
    assert (await use_session.execute(select(Order))).scalars().all() == []
    assert (await use_session.execute(select(OrderItem))).scalars().all() == []
    assert len((await use_session.execute(select(CartItem))).scalars().all()) == 1


# --- quantity limits ---------------------------------------------------------
# The cart routes took any integer: -5 made the cart total negative and a
# billion-unit line made it $19.9 billion.

@pytest.mark.parametrize("quantity", [-5, 0, MAX_ITEM_QUANTITY + 1, 10**9])
def test_adding_an_out_of_range_quantity_is_rejected(quantity):
    with pytest.raises(ValidationError):
        AddToCartRequest(session_id="s", product_id="p1", quantity=quantity)


@pytest.mark.parametrize("quantity", [1, 2, MAX_ITEM_QUANTITY])
def test_adding_an_in_range_quantity_is_accepted(quantity):
    assert AddToCartRequest(session_id="s", product_id="p1", quantity=quantity).quantity == quantity


@pytest.mark.parametrize("quantity", [-1, MAX_ITEM_QUANTITY + 1, 10**9])
def test_setting_an_out_of_range_quantity_is_rejected(quantity):
    with pytest.raises(ValidationError):
        UpdateCartItemRequest(session_id="s", quantity=quantity)


def test_setting_the_quantity_to_zero_is_allowed_and_removes_the_line():
    assert UpdateCartItemRequest(session_id="s", quantity=0).quantity == 0


async def test_adding_past_the_limit_to_an_existing_line_is_a_400(use_session):
    await _line_for(use_session, "buyer", quantity=MAX_ITEM_QUANTITY)

    with pytest.raises(HTTPException) as err:
        await cart_routes.add_to_cart(_request(), AddToCartRequest(session_id="buyer", product_id="p1", quantity=1))

    assert err.value.status_code == 400
    assert (await use_session.execute(select(CartItem))).scalar_one().quantity == MAX_ITEM_QUANTITY


async def test_updating_a_line_to_zero_removes_it(use_session):
    item_id = await _line_for(use_session, "buyer")

    await cart_routes.update_cart_item(_request(), item_id, UpdateCartItemRequest(session_id="buyer", quantity=0))

    assert await use_session.get(CartItem, item_id) is None
