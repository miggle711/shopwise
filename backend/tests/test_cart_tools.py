"""Structural tests for the cart-action tools (backend/cart_tools.py, #61)
— exercised directly against the ORM via the same in-memory async SQLite
fixture pattern as test_cart_routes.py, not through LangChain's tool-calling
machinery (StructuredTool.ainvoke). Tests call the _impl functions directly,
matching test_tools.py's existing convention.
"""

import json

import pytest_asyncio
from sqlalchemy import event
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from db import Base
from models_db import Product
import cart_tools
from cart_rules import MAX_ITEM_QUANTITY


@pytest_asyncio.fixture
async def session(mocker):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_sqlite_fk(dbapi_connection, connection_record):
        dbapi_connection.execute("PRAGMA foreign_keys=ON")

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)

    # cart_tools' _impl functions open their own session via db.get_session()
    # (they have no caller-supplied session param, unlike cart.py's route
    # handlers) since a real tool call has no HTTP request session to reuse.
    # Patch get_session to hand out sessions from this test's in-memory engine.
    mocker.patch("cart_tools.get_session", side_effect=session_factory)

    async with session_factory() as s:
        yield s

    await engine.dispose()


async def _seed_product(session, product_id="p1", name="Widget", price=9.99):
    product = Product(id=product_id, name=name, category="Electronics", price=price)
    session.add(product)
    await session.commit()
    return product


async def test_add_to_cart_impl_creates_cart_item_for_new_shadow_user(session):
    await _seed_product(session)

    result = json.loads(await cart_tools.add_to_cart_impl(product_id="p1", quantity=2, session_id="session-1"))

    assert "error" not in result
    assert result["items"] == [{"product_id": "p1", "name": "Widget", "quantity": 2}]
    assert result["total"] == 19.98


async def test_add_to_cart_impl_increments_existing_item_quantity(session):
    await _seed_product(session)

    await cart_tools.add_to_cart_impl(product_id="p1", quantity=1, session_id="session-1")
    result = json.loads(await cart_tools.add_to_cart_impl(product_id="p1", quantity=2, session_id="session-1"))

    assert result["items"] == [{"product_id": "p1", "name": "Widget", "quantity": 3}]


async def test_add_to_cart_impl_returns_error_json_for_missing_product(session):
    result = json.loads(await cart_tools.add_to_cart_impl(product_id="nonexistent", quantity=1, session_id="session-1"))

    assert result["error"] == "Product not found"


async def test_add_to_cart_impl_rejects_non_positive_quantity(session):
    await _seed_product(session)

    result = json.loads(await cart_tools.add_to_cart_impl(product_id="p1", quantity=0, session_id="session-1"))

    assert "error" in result
    view = json.loads(await cart_tools.view_cart_impl(session_id="session-1"))
    assert view["items"] == []


async def test_view_cart_impl_returns_current_items_and_total(session):
    await _seed_product(session)
    await cart_tools.add_to_cart_impl(product_id="p1", quantity=2, session_id="session-1")

    result = json.loads(await cart_tools.view_cart_impl(session_id="session-1"))

    assert result["items"] == [{"product_id": "p1", "name": "Widget", "quantity": 2}]
    assert result["total"] == 19.98


async def test_view_cart_impl_returns_empty_cart_for_new_session(session):
    result = json.loads(await cart_tools.view_cart_impl(session_id="brand-new-session"))

    assert result["items"] == []
    assert result["total"] == 0


async def test_remove_from_cart_impl_removes_existing_item(session):
    await _seed_product(session)
    await cart_tools.add_to_cart_impl(product_id="p1", quantity=2, session_id="session-1")

    result = json.loads(await cart_tools.remove_from_cart_impl(product_id="p1", session_id="session-1"))

    assert "error" not in result
    assert result["items"] == []
    assert result["total"] == 0


async def test_remove_from_cart_impl_returns_error_for_item_not_in_cart(session):
    await _seed_product(session)

    result = json.loads(await cart_tools.remove_from_cart_impl(product_id="p1", session_id="session-1"))

    assert result["error"] == "Item not in cart"


async def test_remove_from_cart_impl_only_removes_specified_product(session):
    await _seed_product(session, product_id="p1", name="Widget")
    await _seed_product(session, product_id="p2", name="Gadget")
    await cart_tools.add_to_cart_impl(product_id="p1", quantity=1, session_id="session-1")
    await cart_tools.add_to_cart_impl(product_id="p2", quantity=1, session_id="session-1")

    result = json.loads(await cart_tools.remove_from_cart_impl(product_id="p1", session_id="session-1"))

    assert result["items"] == [{"product_id": "p2", "name": "Gadget", "quantity": 1}]


async def test_update_quantity_impl_updates_existing_item(session):
    await _seed_product(session)
    await cart_tools.add_to_cart_impl(product_id="p1", quantity=1, session_id="session-1")

    result = json.loads(await cart_tools.update_quantity_impl(product_id="p1", quantity=5, session_id="session-1"))

    assert "error" not in result
    assert result["items"] == [{"product_id": "p1", "name": "Widget", "quantity": 5}]
    assert result["total"] == 49.95


async def test_update_quantity_impl_sets_absolute_not_delta(session):
    await _seed_product(session)
    await cart_tools.add_to_cart_impl(product_id="p1", quantity=3, session_id="session-1")

    result = json.loads(await cart_tools.update_quantity_impl(product_id="p1", quantity=1, session_id="session-1"))

    assert result["items"] == [{"product_id": "p1", "name": "Widget", "quantity": 1}]


async def test_update_quantity_impl_returns_error_for_item_not_in_cart(session):
    await _seed_product(session)

    result = json.loads(await cart_tools.update_quantity_impl(product_id="p1", quantity=2, session_id="session-1"))

    assert result["error"] == "Item not in cart"


async def test_update_quantity_impl_rejects_non_positive_quantity(session):
    await _seed_product(session)
    await cart_tools.add_to_cart_impl(product_id="p1", quantity=2, session_id="session-1")

    result = json.loads(await cart_tools.update_quantity_impl(product_id="p1", quantity=0, session_id="session-1"))

    assert "error" in result
    view = json.loads(await cart_tools.view_cart_impl(session_id="session-1"))
    assert view["items"] == [{"product_id": "p1", "name": "Widget", "quantity": 2}]  # unchanged, not deleted


async def test_get_product_impl_returns_product_details(session):
    await _seed_product(session, product_id="p1", name="Widget", price=9.99)

    result = json.loads(await cart_tools.get_product_impl(product_id="p1"))

    assert result["id"] == "p1"
    assert result["name"] == "Widget"
    assert result["price"] == 9.99
    assert result["category"] == "Electronics"


async def test_get_product_impl_returns_error_for_missing_product(session):
    result = json.loads(await cart_tools.get_product_impl(product_id="nonexistent"))

    assert result["error"] == "Product not found"


# The tests above call the _impl functions directly, per this file's own
# docstring — deliberately bypassing StructuredTool.ainvoke(). That gap let a
# real bug through: session_id was declared as a plain (non-injected)
# keyword-only argument, which StructuredTool's input validation silently
# strips before calling the coroutine, since it isn't in args_schema. Calling
# through the real tool (as app/agent.py's tool-calling loop does) reproduces
# and guards against that specific failure mode.
async def test_add_to_cart_tool_ainvoke_receives_injected_session_id(session):
    await _seed_product(session, product_id="p1", name="Widget", price=9.99)

    tool = next(t for t in cart_tools.CART_TOOLS if t.name == "add_to_cart")
    result = json.loads(await tool.ainvoke({"product_id": "p1", "quantity": 1, "session_id": "session-1"}))

    assert "error" not in result
    assert result["items"] == [{"product_id": "p1", "name": "Widget", "quantity": 1}]


async def test_view_cart_tool_ainvoke_receives_injected_session_id(session):
    await _seed_product(session, product_id="p1", name="Widget", price=9.99)
    await cart_tools.add_to_cart_impl(product_id="p1", quantity=1, session_id="session-1")

    tool = next(t for t in cart_tools.CART_TOOLS if t.name == "view_cart")
    result = json.loads(await tool.ainvoke({"session_id": "session-1"}))

    assert result["items"] == [{"product_id": "p1", "name": "Widget", "quantity": 1}]


async def _account_id(session, label):
    from session_identity import get_or_create_shadow_user

    user = await get_or_create_shadow_user(session, label)
    await session.commit()
    return user.id


async def test_add_to_cart_tool_acts_on_user_id_not_a_forged_session_id(session):
    """A signed-in user who sends someone else's session_id must not touch
    that session's cart: the tool resolves identity from user_id first."""
    await _seed_product(session, product_id="p1", name="Widget", price=9.99)
    await _seed_product(session, product_id="p2", name="Gadget", price=5.00)
    await cart_tools.add_to_cart_impl(product_id="p1", quantity=1, session_id="victim-session")
    attacker_id = await _account_id(session, "attacker-account")

    tool = next(t for t in cart_tools.CART_TOOLS if t.name == "add_to_cart")
    result = json.loads(
        await tool.ainvoke(
            {"product_id": "p2", "quantity": 1, "session_id": "victim-session", "user_id": attacker_id}
        )
    )

    assert result["items"] == [{"product_id": "p2", "name": "Gadget", "quantity": 1}]
    victim = json.loads(await cart_tools.view_cart_impl(session_id="victim-session"))
    assert victim["items"] == [{"product_id": "p1", "name": "Widget", "quantity": 1}]


async def test_view_cart_tool_acts_on_user_id_not_a_forged_session_id(session):
    await _seed_product(session, product_id="p1", name="Widget", price=9.99)
    await cart_tools.add_to_cart_impl(product_id="p1", quantity=1, session_id="victim-session")
    attacker_id = await _account_id(session, "attacker-account")

    tool = next(t for t in cart_tools.CART_TOOLS if t.name == "view_cart")
    result = json.loads(await tool.ainvoke({"session_id": "victim-session", "user_id": attacker_id}))

    assert result["items"] == []


async def test_cart_tools_share_one_cart_per_account_regardless_of_session_id(session):
    """Chat-added items must land in the same cart the HTTP cart routes use
    for a logged-in user, whatever session_id the browser happens to send."""
    await _seed_product(session, product_id="p1", name="Widget", price=9.99)
    account_id = await _account_id(session, "account")

    await cart_tools.add_to_cart_impl(product_id="p1", quantity=2, session_id="session-a", user_id=account_id)
    view = json.loads(await cart_tools.view_cart_impl(session_id="session-b", user_id=account_id))
    assert view["items"] == [{"product_id": "p1", "name": "Widget", "quantity": 2}]

    updated = json.loads(
        await cart_tools.update_quantity_impl(
            product_id="p1", quantity=5, session_id="session-c", user_id=account_id
        )
    )
    assert updated["items"][0]["quantity"] == 5

    removed = json.loads(
        await cart_tools.remove_from_cart_impl(product_id="p1", session_id="session-d", user_id=account_id)
    )
    assert removed["items"] == []

    # the guest carts for those session ids were never created or touched
    guest = json.loads(await cart_tools.view_cart_impl(session_id="session-a"))
    assert guest["items"] == []


async def test_add_to_cart_impl_rejects_a_quantity_above_the_limit(session):
    await _seed_product(session)

    result = json.loads(await cart_tools.add_to_cart_impl(product_id="p1", quantity=MAX_ITEM_QUANTITY + 1, session_id="session-1"))

    assert "at most" in result["error"]


async def test_add_to_cart_impl_rejects_adding_past_the_limit_to_an_existing_line(session):
    await _seed_product(session)
    await cart_tools.add_to_cart_impl(product_id="p1", quantity=MAX_ITEM_QUANTITY, session_id="session-1")

    result = json.loads(await cart_tools.add_to_cart_impl(product_id="p1", quantity=1, session_id="session-1"))

    assert "at most" in result["error"]


async def test_update_quantity_impl_rejects_a_quantity_above_the_limit(session):
    await _seed_product(session)
    await cart_tools.add_to_cart_impl(product_id="p1", quantity=1, session_id="session-1")

    result = json.loads(await cart_tools.update_quantity_impl(product_id="p1", quantity=MAX_ITEM_QUANTITY + 1, session_id="session-1"))

    assert "at most" in result["error"]
