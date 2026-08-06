"""Authoritative order lifecycle registry.

Tracks every order through a state machine
(``CREATED -> SUBMITTED -> PARTIALLY_FILLED -> FILLED -> CLOSED``, with
``CANCELLED``/``REJECTED`` as terminal bypass states) and answers
"what's currently open" — the single source of truth that shutdown-time
cancellation (H-05) and fill reconciliation rely on.

The registry is keyed by both order ID and idempotency key, so either
lookup is O(1).  All mutations are serialised behind an ``asyncio.Lock`` so
the background poll loop and concurrent signal processing cannot corrupt
lifecycle state.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from decimal import Decimal

import structlog

from infrastructure.enums import OrderStatus

logger = structlog.get_logger(__name__)

# Terminal states — never returned by ``open_orders()``.
_TERMINAL: frozenset[OrderStatus] = frozenset(
    {
        OrderStatus.FILLED,
        OrderStatus.CLOSED,
        OrderStatus.CANCELLED,
        OrderStatus.REJECTED,
    }
)

# Mapping of ccxt/exchange status strings onto our canonical lifecycle enum.
_RAW_TO_STATUS: dict[str, OrderStatus] = {
    "open": OrderStatus.SUBMITTED,
    "new": OrderStatus.SUBMITTED,
    "submitted": OrderStatus.SUBMITTED,
    "partial": OrderStatus.PARTIALLY_FILLED,
    "partially_filled": OrderStatus.PARTIALLY_FILLED,
    "filled": OrderStatus.FILLED,
    "closed": OrderStatus.FILLED,
    "canceled": OrderStatus.CANCELLED,
    "cancelled": OrderStatus.CANCELLED,
    "expired": OrderStatus.CANCELLED,
    "rejected": OrderStatus.REJECTED,
}


def map_exchange_status(raw_status: str) -> OrderStatus:
    """Map a raw exchange status string onto the canonical ``OrderStatus``.

    Unknown statuses conservatively map to ``SUBMITTED`` (still working) so
    they remain queryable as open and are never silently dropped.
    """
    normalized = raw_status.strip().lower()
    return _RAW_TO_STATUS.get(normalized, OrderStatus.SUBMITTED)



class OrderManager:
    """Async-safe in-memory registry of order lifecycle state."""

    def __init__(self) -> None:
        self._by_order: dict[str, OrderRecord] = {}
        self._by_idempotency: dict[str, str] = {}
        self._lock: asyncio.Lock = asyncio.Lock()

    async def create(
        self,
        order_id: str,
        idempotency_key: str,
        symbol: str,
        side: str,
        size: Decimal,
    ) -> OrderRecord:
        """Register an order in the ``CREATED`` state.

        Raises:
            ValueError: If ``order_id`` or ``idempotency_key`` is already present.
        """
        async with self._lock:
            if order_id in self._by_order:
                raise ValueError(f"Order {order_id!r} already registered")
            if idempotency_key in self._by_idempotency:
                raise ValueError(
                    f"Idempotency key {idempotency_key!r} already registered",
                )
            record = OrderRecord(
                order_id=order_id,
                idempotency_key=idempotency_key,
                symbol=symbol,
                side=side,
                size=size,
                status=OrderStatus.CREATED,
                exchange_status="",
            )
            self._by_order[order_id] = record
            self._by_idempotency[idempotency_key] = order_id
            return record

    async def mark_submitted(
        self,
        order_id: str,
        exchange_status: str = "open",
    ) -> OrderRecord:
        """Transition an order from ``CREATED`` to ``SUBMITTED``."""
        async with self._lock:
            current = self._by_order[order_id]
            return self._put(
                OrderRecord(
                    order_id=current.order_id,
                    idempotency_key=current.idempotency_key,
                    symbol=current.symbol,
                    side=current.side,
                    size=current.size,
                    status=OrderStatus.SUBMITTED,
                    exchange_status=exchange_status,
                ),
            )

    async def transition(
        self,
        order_id: str,
        exchange_status: str,
    ) -> OrderRecord | None:
        """Advance lifecycle state from a raw exchange status poll.

        Returns the updated ``OrderRecord`` when the mapped status actually
        changed (or was first observed), otherwise ``None``.
        """
        async with self._lock:
            current = self._by_order.get(order_id)
            if current is None:
                return None
            new_status = map_exchange_status(exchange_status)
            if (
                new_status == current.status
                and exchange_status == current.exchange_status
            ):
                return None
            return self._put(
                OrderRecord(
                    order_id=current.order_id,
                    idempotency_key=current.idempotency_key,
                    symbol=current.symbol,
                    side=current.side,
                    size=current.size,
                    status=new_status,
                    exchange_status=exchange_status,
                ),
            )

    async def cancel(self, order_id: str) -> OrderRecord | None:
        """Mark an open order as ``CANCELLED``.  No-op if already terminal."""
        async with self._lock:
            current = self._by_order.get(order_id)
            if current is None or current.status in _TERMINAL:
                return None
            return self._put(
                OrderRecord(
                    order_id=current.order_id,
                    idempotency_key=current.idempotency_key,
                    symbol=current.symbol,
                    side=current.side,
                    size=current.size,
                    status=OrderStatus.CANCELLED,
                    exchange_status="canceled",
                ),
            )

    async def get(self, order_id: str) -> OrderRecord | None:
        async with self._lock:
            return self._by_order.get(order_id)

    async def get_by_idempotency(self, idempotency_key: str) -> OrderRecord | None:
        async with self._lock:
            order_id = self._by_idempotency.get(idempotency_key)
            if order_id is None:
                return None
            return self._by_order.get(order_id)

    async def open_orders(self) -> list[OrderRecord]:
        """Return all currently-open (non-terminal) orders."""
        async with self._lock:
            return [r for r in self._by_order.values() if r.is_open]

    async def all_orders(self) -> list[OrderRecord]:
        async with self._lock:
            return list(self._by_order.values())

    async def clear(self) -> None:
        async with self._lock:
            self._by_order.clear()
            self._by_idempotency.clear()

    def _put(self, record: OrderRecord) -> OrderRecord:
        """Store *record* and keep the idempotency index (lock must be held)."""
        self._by_order[record.order_id] = record
        self._by_idempotency[record.idempotency_key] = record.order_id
        return record

@dataclass(frozen=True)
class OrderRecord:
    """Immutable snapshot of a tracked order's lifecycle state."""

    order_id: str
    idempotency_key: str
    symbol: str
    side: str
    size: Decimal
    status: OrderStatus
    exchange_status: str

    @property
    def is_open(self) -> bool:
        """Whether the order is still actionable (non-terminal)."""
        return self.status not in _TERMINAL

