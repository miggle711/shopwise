import json
import logging
from typing import Annotated, Optional

from langchain_core.tools import InjectedToolArg, StructuredTool
from pydantic import BaseModel, Field
from sqlalchemy import select

from cart_rules import MAX_ITEM_QUANTITY
from db import get_session
from models_db import Cart, CartItem, Product
from session_identity import get_acting_user, get_shadow_user

logger = logging.getLogger(__name__)


class AddToCartInput(BaseModel):
    product_id: str = Field(description="The id of the product to add to the cart")
    quantity: int = Field(default=1, description="How many units to add")


class RemoveFromCartInput(BaseModel):
    product_id: str = Field(description="The id of the product to remove from the cart")


class UpdateQuantityInput(BaseModel):
    product_id: str = Field(description="The id of the product whose quantity should be updated")
    quantity: int = Field(description="The new total quantity for this item (not a delta)")


class GetProductInput(BaseModel):
    product_id: str = Field(description="The id of the product to look up")


async def _get_or_create_cart(session, user_id: int) -> Cart:
    result = await session.execute(select(Cart).where(Cart.user_id == user_id))
    cart = result.scalar_one_or_none()
    if cart is None:
        cart = Cart(user_id=user_id)
        session.add(cart)
        await session.flush()
    return cart


async def merge_guest_cart(session, *, session_id: str, user_id: int) -> int:
    """Moves a guest session's cart items into a real account's cart, so
    logging in or signing up doesn't strand them under the guest's shadow
    user (#84). Quantities add up when both carts hold the same product.

    Returns how many guest lines were merged. Safe to call again: the guest
    cart is empty afterwards, so a repeat merges nothing. The caller commits.
    """
    guest = await get_shadow_user(session, session_id)
    if guest is None or guest.id == user_id:
        return 0

    # Lock the guest cart for the rest of the transaction: a concurrent merge of
    # the same session (two logins, or two tabs) waits here, then finds it empty
    # instead of copying the same items into a second account. No-op on SQLite.
    guest_cart = (
        await session.execute(select(Cart).where(Cart.user_id == guest.id).with_for_update())
    ).scalar_one_or_none()
    if guest_cart is None:
        return 0
    guest_items = (await session.execute(select(CartItem).where(CartItem.cart_id == guest_cart.id))).scalars().all()
    if not guest_items:
        return 0

    cart = await _get_or_create_cart(session, user_id)
    owned = {
        item.product_id: item
        for item in (await session.execute(select(CartItem).where(CartItem.cart_id == cart.id))).scalars()
    }
    for item in guest_items:
        if item.product_id in owned:
            owned[item.product_id].quantity += item.quantity
            await session.delete(item)
        else:
            item.cart_id = cart.id
    await session.flush()
    return len(guest_items)


async def _cart_summary(session, user_id: int) -> dict:
    cart = await _get_or_create_cart(session, user_id)
    result = await session.execute(
        select(CartItem, Product.name, Product.price)
        .join(Product, CartItem.product_id == Product.id)
        .where(CartItem.cart_id == cart.id)
    )
    rows = result.all()
    items = [
        {"product_id": ci.product_id, "name": name, "quantity": ci.quantity}
        for ci, name, _ in rows
    ]
    total = sum(price * ci.quantity for ci, _, price in rows)
    return {"items": items, "total": round(total, 2)}


async def add_to_cart_impl(product_id: str, quantity: int = 1, *, session_id: Annotated[str, InjectedToolArg], user_id: Annotated[Optional[int], InjectedToolArg] = None) -> str:
    try:
        if quantity <= 0:
            return json.dumps({"error": "Quantity must be a positive number"})
        if quantity > MAX_ITEM_QUANTITY:
            return json.dumps({"error": f"A cart line holds at most {MAX_ITEM_QUANTITY} of one item"})

        async with get_session() as session:
            product = await session.get(Product, product_id)
            if product is None:
                return json.dumps({"error": "Product not found"})

            user = await get_acting_user(session, session_id=session_id, user_id=user_id)
            cart = await _get_or_create_cart(session, user.id)

            result = await session.execute(
                select(CartItem).where(CartItem.cart_id == cart.id, CartItem.product_id == product_id)
            )
            existing = result.scalar_one_or_none()
            if existing:
                if existing.quantity + quantity > MAX_ITEM_QUANTITY:
                    return json.dumps({"error": f"A cart line holds at most {MAX_ITEM_QUANTITY} of one item"})
                existing.quantity += quantity
            else:
                session.add(CartItem(cart_id=cart.id, product_id=product_id, quantity=quantity))
            await session.commit()

            summary = await _cart_summary(session, user.id)
            await session.commit()

        return json.dumps({"message": f"Added {quantity} x {product.name} to cart", **summary})
    except Exception as e:
        logger.exception("Exception in add_to_cart_impl: %s", str(e))
        return json.dumps({"error": str(e)})


async def view_cart_impl(*, session_id: Annotated[str, InjectedToolArg], user_id: Annotated[Optional[int], InjectedToolArg] = None) -> str:
    try:
        async with get_session() as session:
            user = await get_acting_user(session, session_id=session_id, user_id=user_id)
            summary = await _cart_summary(session, user.id)
            await session.commit()
        return json.dumps(summary)
    except Exception as e:
        logger.exception("Exception in view_cart_impl: %s", str(e))
        return json.dumps({"error": str(e)})


async def remove_from_cart_impl(product_id: str, *, session_id: Annotated[str, InjectedToolArg], user_id: Annotated[Optional[int], InjectedToolArg] = None) -> str:
    try:
        async with get_session() as session:
            user = await get_acting_user(session, session_id=session_id, user_id=user_id)
            cart = await _get_or_create_cart(session, user.id)

            result = await session.execute(
                select(CartItem).where(CartItem.cart_id == cart.id, CartItem.product_id == product_id)
            )
            existing = result.scalar_one_or_none()
            if existing is None:
                return json.dumps({"error": "Item not in cart"})

            await session.delete(existing)
            await session.commit()

            summary = await _cart_summary(session, user.id)
            await session.commit()

        return json.dumps({"message": "Removed item from cart", **summary})
    except Exception as e:
        logger.exception("Exception in remove_from_cart_impl: %s", str(e))
        return json.dumps({"error": str(e)})


async def update_quantity_impl(product_id: str, quantity: int, *, session_id: Annotated[str, InjectedToolArg], user_id: Annotated[Optional[int], InjectedToolArg] = None) -> str:
    try:
        if quantity <= 0:
            return json.dumps({"error": "Quantity must be a positive number"})
        if quantity > MAX_ITEM_QUANTITY:
            return json.dumps({"error": f"A cart line holds at most {MAX_ITEM_QUANTITY} of one item"})

        async with get_session() as session:
            user = await get_acting_user(session, session_id=session_id, user_id=user_id)
            cart = await _get_or_create_cart(session, user.id)

            result = await session.execute(
                select(CartItem).where(CartItem.cart_id == cart.id, CartItem.product_id == product_id)
            )
            existing = result.scalar_one_or_none()
            if existing is None:
                return json.dumps({"error": "Item not in cart"})

            existing.quantity = quantity
            await session.commit()

            summary = await _cart_summary(session, user.id)
            await session.commit()

        return json.dumps({"message": f"Updated quantity to {quantity}", **summary})
    except Exception as e:
        logger.exception("Exception in update_quantity_impl: %s", str(e))
        return json.dumps({"error": str(e)})


async def get_product_impl(product_id: str) -> str:
    try:
        async with get_session() as session:
            product = await session.get(Product, product_id)
            if product is None:
                return json.dumps({"error": "Product not found"})

            summary = json.dumps({
                "id": product.id,
                "name": product.name,
                "description": product.description,
                "category": product.category,
                "price": product.price,
                "original_price": product.original_price,
                "rating": product.rating,
                "reviews": product.reviews or 0,
                "image": product.image,
            })
            await session.commit()
        return summary
    except Exception as e:
        logger.exception("Exception in get_product_impl: %s", str(e))
        return json.dumps({"error": str(e)})


_add_to_cart_tool = StructuredTool(
    name="add_to_cart",
    coroutine=add_to_cart_impl,
    args_schema=AddToCartInput,
    description="Add a product to the customer's cart. Use when the customer asks to add, buy, or order a specific product.",
)
_add_to_cart_tool._needs_session_id = True  # type: ignore[attr-defined]

_view_cart_tool = StructuredTool.from_function(
    coroutine=view_cart_impl,
    name="view_cart",
    description="View the current contents and total of the customer's cart. Use when the customer asks what's in their cart.",
)
# args_schema is inferred from view_cart_impl's signature (no explicit
# args_schema=) rather than an empty pydantic model — StructuredTool has a
# fast path for tools whose args_schema has zero fields that skips input
# parsing entirely (_to_args_and_kwargs), which would silently drop the
# injected session_id before it ever reaches _parse_input. An explicit but
# empty ViewCartInput(BaseModel) hits that same fast path; inferring the
# schema from the signature does not, since session_id (with its
# InjectedToolArg annotation) becomes a real field on the inferred model —
# still correctly excluded from what the LLM sees (tool.args), just not
# zero fields internally.
_view_cart_tool._needs_session_id = True  # type: ignore[attr-defined]

_remove_from_cart_tool = StructuredTool(
    name="remove_from_cart",
    coroutine=remove_from_cart_impl,
    args_schema=RemoveFromCartInput,
    description=(
        "Remove a product entirely from the customer's cart, regardless of its current quantity. "
        "Use when the customer wants an item taken out of their cart completely (e.g. 'remove the widget', "
        "'take that off my cart', 'I don't want the X anymore'). "
        "Do NOT use this to reduce how many units of an item are in the cart — use update_quantity for that instead."
    ),
)
_remove_from_cart_tool._needs_session_id = True  # type: ignore[attr-defined]

_update_quantity_tool = StructuredTool(
    name="update_quantity",
    coroutine=update_quantity_impl,
    args_schema=UpdateQuantityInput,
    description=(
        "Change the quantity of a product already in the customer's cart to a new total amount "
        "(this sets the absolute quantity, it does not add or subtract units). "
        "Use when the customer wants more or fewer units of something already in their cart "
        "(e.g. 'make that 3 instead', 'I only want 1 now', 'change quantity to 5'). "
        "Quantity must be a positive number — to remove the item entirely, use remove_from_cart instead."
    ),
)
_update_quantity_tool._needs_session_id = True  # type: ignore[attr-defined]

_get_product_tool = StructuredTool(
    name="get_product",
    coroutine=get_product_impl,
    args_schema=GetProductInput,
    description=(
        "Look up full details (description, price, rating, category, etc.) for a single specific product "
        "by its id. Use when the customer asks for more details about one particular product you already "
        "know the id of (e.g. from a prior search result), not for browsing or searching the catalog."
    ),
)
# No _needs_session_id — product lookups are not session-scoped.

CART_TOOLS = [_add_to_cart_tool, _view_cart_tool, _remove_from_cart_tool, _update_quantity_tool, _get_product_tool]
