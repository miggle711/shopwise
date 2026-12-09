import logging

from fastapi import APIRouter, HTTPException, Request
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.models import AddressResponse, CreateAddressRequest
from db import get_session
from models_db import Address
from session_identity import resolve_user

logger = logging.getLogger(__name__)

router = APIRouter()

# Guests can create these without an account, so the count is capped.
MAX_ADDRESSES_PER_USER = 10


def _to_response(a: Address) -> AddressResponse:
    return AddressResponse(id=a.id, street=a.street, city=a.city, state=a.state, zip_code=a.zip_code, country=a.country)


@router.post("/addresses", status_code=201)
async def create_address(request: Request, body: CreateAddressRequest) -> AddressResponse:
    try:
        async with get_session() as session:
            user = await resolve_user(session, authorization_header=request.headers.get("authorization"), session_id=body.session_id)
            count = (await session.execute(select(func.count()).select_from(Address).where(Address.user_id == user.id))).scalar_one()
            if count >= MAX_ADDRESSES_PER_USER:
                raise HTTPException(status_code=400, detail=f"At most {MAX_ADDRESSES_PER_USER} saved addresses")
            address = Address(
                user_id=user.id,
                street=body.street,
                city=body.city,
                state=body.state or None,
                zip_code=body.zip_code,
                country=body.country,
            )
            session.add(address)
            await session.commit()
            return _to_response(address)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Exception in create_address: %s", str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/addresses/{session_id}")
async def list_addresses(request: Request, session_id: str) -> list[AddressResponse]:
    try:
        async with get_session() as session:
            user = await resolve_user(session, authorization_header=request.headers.get("authorization"), session_id=session_id)
            await session.commit()
            result = await session.execute(select(Address).where(Address.user_id == user.id).order_by(Address.id))
            return [_to_response(a) for a in result.scalars().all()]
    except Exception as e:
        logger.exception("Exception in list_addresses: %s", str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/addresses/{address_id}")
async def delete_address(request: Request, address_id: int, session_id: str) -> dict[str, str]:
    try:
        async with get_session() as session:
            user = await resolve_user(session, authorization_header=request.headers.get("authorization"), session_id=session_id)
            result = await session.execute(select(Address).where(Address.id == address_id, Address.user_id == user.id))
            address = result.scalar_one_or_none()
            if address is None:
                # Same answer whether it doesn't exist or belongs to someone else.
                raise HTTPException(status_code=404, detail="Address not found")
            try:
                await session.delete(address)
                await session.commit()
            except IntegrityError:
                await session.rollback()
                raise HTTPException(status_code=409, detail="This address is on an existing order and can't be deleted")
            return {"message": "Address deleted"}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Exception in delete_address: %s", str(e))
        raise HTTPException(status_code=500, detail=str(e))
