from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints
from langchain_core.chat_history import InMemoryChatMessageHistory
from typing import Optional, TypedDict

from cart_rules import MAX_ITEM_QUANTITY


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    session_id: str
    response: str
    message_count: int
    trace_id: str | None = None


class ConversationData(TypedDict):
    history: InMemoryChatMessageHistory

class FeedbackRequest(BaseModel):
    trace_id: str
    value: bool          # True = thumbs up, False = thumbs down
    comment: str | None = None


class FeedbackResponse(BaseModel):
    message: str


class CartItemResponse(BaseModel):
    id: int
    product_id: str
    quantity: int


class CartResponse(BaseModel):
    session_id: str
    items: list[CartItemResponse]
    total: float


class AddToCartRequest(BaseModel):
    session_id: str
    product_id: str
    quantity: int = Field(default=1, ge=1, le=MAX_ITEM_QUANTITY)


class UpdateCartItemRequest(BaseModel):
    session_id: str
    quantity: int = Field(ge=0, le=MAX_ITEM_QUANTITY)  # 0 removes the line


class CheckoutRequest(BaseModel):
    session_id: str
    address_id: int


class OrderItemResponse(BaseModel):
    product_id: str
    quantity: int
    unit_price: float


class OrderResponse(BaseModel):
    id: int
    session_id: str
    address_id: int
    status: str
    items: list[OrderItemResponse]
    payment_status: str


class CheckoutResponse(BaseModel):
    order: OrderResponse
    message: str


class ProductCreateRequest(BaseModel):
    name: str
    description: str | None = None
    category: str
    price: float
    original_price: float | None = None
    rating: float | None = None
    reviews: int = 0
    image: str | None = None


class ProductUpdateRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    category: str | None = None
    price: float | None = None
    original_price: float | None = None
    rating: float | None = None
    reviews: int | None = None
    image: str | None = None


class ProductResponse(BaseModel):
    id: str
    name: str
    description: str | None = None
    category: str
    price: float
    original_price: float | None = None
    rating: float | None = None
    reviews: int
    image: str | None = None


class SignupRequest(BaseModel):
    email: str
    password: str
    name: str
    # The browser's guest session, so its cart can follow the user into the account (#84).
    session_id: Optional[str] = None


class LoginRequest(BaseModel):
    email: str
    password: str
    session_id: Optional[str] = None


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: int


# Trimmed, non-empty, and capped so a client can't store huge strings.
_AddressText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]


class CreateAddressRequest(BaseModel):
    session_id: str
    street: _AddressText
    city: _AddressText
    state: Annotated[str, StringConstraints(strip_whitespace=True, max_length=100)] | None = None
    zip_code: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20)]
    country: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class AddressResponse(BaseModel):
    id: int
    street: str
    city: str
    state: str | None = None
    zip_code: str
    country: str
