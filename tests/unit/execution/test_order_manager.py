from __future__ import annotations

from decimal import Decimal

import pytest

from infrastructure.enums import OrderStatus
from execution.order_manager import OrderManager, map_exchange_status


class TestMapExchangeStatus:
    def test_known_statuses(self) -> None:
        assert map_exchange_status("open") is OrderStatus.SUBMITTED
        assert map_exchange_status("partial") is OrderStatus.PARTIALLY_FILLED
        assert map_exchange_status("filled") is OrderStatus.FILLED
        assert map_exchange_status("closed") is OrderStatus.FILLED
        assert map_exchange_status("canceled") is OrderStatus.CANCELLED
        assert map_exchange_status("cancelled") is OrderStatus.CANCELLED
        assert map_exchange_status("rejected") is OrderStatus.REJECTED

    def test_unknown_status_conservatively_submitted(self) -> None:
        assert map_exchange_status("weird_state") is OrderStatus.SUBMITTED


class TestOrderManager:
    async def test_full_lifecycle_transition_sequence(self) -> None:
        mgr = OrderManager()
        created = await mgr.create("o1", "k1", "BTC/USDT", "BUY", Decimal("1.0"))
        assert created.status is OrderStatus.CREATED

        submitted = await mgr.mark_submitted("o1", "open")
        assert submitted.status is OrderStatus.SUBMITTED

        partial = await mgr.transition("o1", "partial")
        assert partial is not None
        assert partial.status is OrderStatus.PARTIALLY_FILLED

        filled = await mgr.transition("o1", "closed")
        assert filled is not None
        assert filled.status is OrderStatus.FILLED

        # Lookups by order id and by idempotency key both resolve.
        assert (await mgr.get("o1")) is not None
        assert (await mgr.get_by_idempotency("k1")) is filled

    async def test_open_orders_returns_correct_set(self) -> None:
        mgr = OrderManager()
        await mgr.create("o1", "k1", "BTC/USDT", "BUY", Decimal("1.0"))
        await mgr.mark_submitted("o1")
        await mgr.create("o2", "k2", "ETH/USDT", "SELL", Decimal("2.0"))
        await mgr.mark_submitted("o2")
        assert len(await mgr.open_orders()) == 2

    async def test_terminal_order_excluded_from_open(self) -> None:
        mgr = OrderManager()
        await mgr.create("o1", "k1", "BTC/USDT", "BUY", Decimal("1.0"))
        await mgr.mark_submitted("o1")
        await mgr.transition("o1", "filled")  # terminal

        await mgr.create("o2", "k2", "ETH/USDT", "SELL", Decimal("2.0"))
        await mgr.mark_submitted("o2")

        open_records = await mgr.open_orders()
        assert [r.order_id for r in open_records] == ["o2"]

    async def test_cancelled_order_removed_from_open(self) -> None:
        mgr = OrderManager()
        await mgr.create("o1", "k1", "BTC/USDT", "BUY", Decimal("1.0"))
        await mgr.mark_submitted("o1")
        cancelled = await mgr.cancel("o1")
        assert cancelled is not None
        assert cancelled.status is OrderStatus.CANCELLED
        assert await mgr.open_orders() == []

    async def test_cancel_on_terminal_is_noop(self) -> None:
        mgr = OrderManager()
        await mgr.create("o1", "k1", "BTC/USDT", "BUY", Decimal("1.0"))
        await mgr.mark_submitted("o1")
        await mgr.transition("o1", "filled")
        assert await mgr.cancel("o1") is None

    async def test_transition_no_change_returns_none(self) -> None:
        mgr = OrderManager()
        await mgr.create("o1", "k1", "BTC/USDT", "BUY", Decimal("1.0"))
        await mgr.mark_submitted("o1", "open")
        # Same mapped status and same raw status -> no change detected.
        assert await mgr.transition("o1", "open") is None

    async def test_transition_unknown_order_returns_none(self) -> None:
        mgr = OrderManager()
        assert await mgr.transition("ghost", "closed") is None

    async def test_duplicate_create_raises(self) -> None:
        mgr = OrderManager()
        await mgr.create("o1", "k1", "BTC/USDT", "BUY", Decimal("1.0"))
        with pytest.raises(ValueError):
            await mgr.create("o1", "k2", "BTC/USDT", "BUY", Decimal("1.0"))
        with pytest.raises(ValueError):
            await mgr.create("o2", "k1", "BTC/USDT", "BUY", Decimal("1.0"))

    async def test_clear_removes_all(self) -> None:
        mgr = OrderManager()
        await mgr.create("o1", "k1", "BTC/USDT", "BUY", Decimal("1.0"))
        await mgr.clear()
        assert await mgr.open_orders() == []
        assert await mgr.all_orders() == []

    async def test_all_orders_and_get_missing(self) -> None:
        mgr = OrderManager()
        await mgr.create("o1", "k1", "BTC/USDT", "BUY", Decimal("1.0"))
        assert len(await mgr.all_orders()) == 1
        assert await mgr.get("missing") is None
        assert await mgr.get_by_idempotency("missing") is None
