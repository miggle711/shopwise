"""Cart lookup shared by the cart routes and the agent's cart tools."""

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from models_db import Cart


async def get_or_create_cart(session, user_id: int, *, lock: bool = False) -> Cart:
    """The user's cart, created if missing. With lock=True the row is locked until
    the transaction ends, so two requests changing one cart (two adds, or two
    checkouts) run one after the other instead of reading the same old quantities.
    (SQLite ignores the lock; Postgres honours it.)"""
    query = select(Cart).where(Cart.user_id == user_id)
    if lock:
        query = query.with_for_update()
    cart = (await session.execute(query)).scalar_one_or_none()
    if cart is None:
        cart = Cart(user_id=user_id)
        try:
            async with session.begin_nested():  # savepoint: a lost race undoes only this insert
                session.add(cart)
        except IntegrityError:  # another request created it first (user_id is unique)
            cart = (await session.execute(query)).scalar_one()
    return cart
