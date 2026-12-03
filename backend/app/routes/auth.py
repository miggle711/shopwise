import logging
import sys
import os

logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from fastapi import APIRouter, HTTPException
from sqlalchemy import select

from auth import create_access_token, hash_password, verify_password
from cart_tools import merge_guest_cart
from db import get_session
from models_db import User
from app.models import AuthResponse, LoginRequest, SignupRequest

router = APIRouter()


async def _carry_over_guest_cart(session_id: str | None, user_id: int) -> None:
    """Moves the browser's guest cart into the account (#84). Best effort:
    the user is already authenticated, so a failure here is logged and must
    not turn a successful login into an error."""
    if not session_id:
        return
    try:
        async with get_session() as session:
            merged = await merge_guest_cart(session, session_id=session_id, user_id=user_id)
            await session.commit()
        if merged:
            logger.info("Merged %d guest cart line(s) into user %s", merged, user_id)
    except Exception:
        # The session_id is what claims a guest cart, so it stays out of the logs.
        logger.exception("Could not merge a guest cart into user %s", user_id)


@router.post("/auth/signup", status_code=201)
async def signup(body: SignupRequest) -> AuthResponse:
    try:
        async with get_session() as session:
            result = await session.execute(select(User).where(User.email == body.email))
            if result.scalar_one_or_none() is not None:
                raise HTTPException(status_code=409, detail="An account with this email already exists")

            user = User(
                email=body.email,
                name=body.name,
                password_hash=hash_password(body.password),
            )
            session.add(user)
            await session.commit()

        await _carry_over_guest_cart(body.session_id, user.id)
        return AuthResponse(access_token=create_access_token(user.id), user_id=user.id)
    except HTTPException:
        raise
    except Exception as e:
        # Unlike other routes in this codebase, auth endpoints deliberately
        # don't echo str(e) back to the client — a DB error or other
        # internal detail here could leak more than a product-catalog
        # route's equivalent would. Full detail still goes to the logs.
        logger.exception("Exception in signup: %s", str(e))
        raise HTTPException(status_code=500, detail="Something went wrong. Please try again.")


@router.post("/auth/login")
async def login(body: LoginRequest) -> AuthResponse:
    try:
        async with get_session() as session:
            result = await session.execute(select(User).where(User.email == body.email))
            user = result.scalar_one_or_none()

            # Same "invalid email or password" message for both a missing
            # account and a wrong password — don't reveal whether an email
            # is registered.
            if user is None or user.password_hash is None or not verify_password(body.password, user.password_hash):
                raise HTTPException(status_code=401, detail="Invalid email or password")

        await _carry_over_guest_cart(body.session_id, user.id)
        return AuthResponse(access_token=create_access_token(user.id), user_id=user.id)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Exception in login: %s", str(e))
        raise HTTPException(status_code=500, detail="Something went wrong. Please try again.")
