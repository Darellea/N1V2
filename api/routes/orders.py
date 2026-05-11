from __future__ import annotations

"""Order-related API endpoints.

Provides a single ``/orders`` GET endpoint that returns an empty list
with an explanatory message — order history is not tracked in paper mode.
"""

from datetime import UTC, datetime

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict

router = APIRouter(tags=["orders"])


class OrderModel(BaseModel):
    """A single order record (placeholder)."""
    order_id: str
    symbol: str
    side: str
    quantity: str
    price: str
    status: str
    filled_quantity: str
    filled_price: str
    timestamp: datetime

    model_config = ConfigDict(from_attributes=True)


class OrdersResponse(BaseModel):
    """Order list response."""
    orders: list[OrderModel]
    count: int
    message: str
    timestamp: datetime

    model_config = ConfigDict(from_attributes=True)


@router.get("/orders", response_model=OrdersResponse)
async def orders() -> OrdersResponse:
    """Return order history (currently empty — no order tracking in paper mode)."""
    return OrdersResponse(
        orders=[],
        count=0,
        message="Order history is not tracked in paper mode. "
                "Use /performance for portfolio state and /signals for signal history.",
        timestamp=datetime.now(UTC),
    )