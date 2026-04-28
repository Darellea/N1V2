from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import patch

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.types import AccountSnapshot
from risk.circuit_breaker import CircuitBreaker


_TS = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _account(equity: Decimal = Decimal("10000")) -> AccountSnapshot:
    return AccountSnapshot(
        balance=equity, equity=equity,
        used_margin=Decimal("0"), free_margin=equity,
        timestamp=_TS,
    )


class TestCircuitBreaker:
    @pytest.fixture
    def cb(self) -> CircuitBreaker:
        return CircuitBreaker(N1V2Config())

    async def test_fresh_instance_returns_false(self, cb: CircuitBreaker) -> None:
        tripped, reason = await cb.check(_account())
        assert tripped is False
        assert reason == ""

    async def test_daily_loss_limit_exceeded(self, cb: CircuitBreaker) -> None:
        cfg = N1V2Config()
        await cb.record_loss(cfg.risk.max_daily_loss_usdt + Decimal("1"), _account())
        tripped, reason = await cb.check(_account())
        assert tripped is True
        assert "Daily loss" in reason

    async def test_drawdown_limit_exceeded(self, cb: CircuitBreaker) -> None:
        # Record a win to set peak equity
        await cb.record_win(_account(Decimal("20000")))
        # Now check with lower equity
        tripped, reason = await cb.check(_account(Decimal("10000")))
        assert tripped is True
        assert "drawdown" in reason.lower()

    async def test_loss_streak_exceeded(self, cb: CircuitBreaker) -> None:
        cfg = N1V2Config()
        for _ in range(cfg.risk.max_consecutive_losses):
            await cb.record_loss(Decimal("100"), _account())
        tripped, reason = await cb.check(_account())
        assert tripped is True
        assert "consecutive" in reason.lower()

    async def test_priority_daily_loss_before_drawdown(self, cb: CircuitBreaker) -> None:
        cfg = N1V2Config()
        # Trigger both daily loss and drawdown
        await cb.record_win(_account(Decimal("20000")))
        await cb.record_loss(cfg.risk.max_daily_loss_usdt + Decimal("1"), _account(Decimal("10000")))
        tripped, reason = await cb.check(_account(Decimal("10000")))
        assert "Daily loss" in reason

    async def test_record_win_resets_consecutive_losses(self, cb: CircuitBreaker) -> None:
        await cb.record_loss(Decimal("100"), _account())
        await cb.record_loss(Decimal("100"), _account())
        await cb.record_win(_account())
        cfg = N1V2Config()
        for _ in range(cfg.risk.max_consecutive_losses - 1):
            await cb.record_loss(Decimal("100"), _account())
        tripped, reason = await cb.check(_account())
        assert tripped is False

    async def test_record_win_updates_peak_equity(self, cb: CircuitBreaker) -> None:
        await cb.record_win(_account(Decimal("20000")))
        await cb.record_win(_account(Decimal("30000")))
        # Drawdown check: 30000 -> 10000 should trip
        tripped, reason = await cb.check(_account(Decimal("10000")))
        assert tripped is True

    async def test_utc_midnight_resets_daily_loss(self, cb: CircuitBreaker) -> None:
        cfg = N1V2Config()
        await cb.record_loss(cfg.risk.max_daily_loss_usdt + Decimal("1"), _account())
        tripped, reason = await cb.check(_account())
        assert tripped is True

        # Mock midnight
        with patch("risk.circuit_breaker.datetime") as mock_dt:
            mock_dt.now.return_value = datetime(2024, 1, 2, tzinfo=timezone.utc)
            mock_dt.side_effect = lambda *a, **kw: datetime(*a, **kw) if a else datetime(2024, 1, 2, tzinfo=timezone.utc)
            # Need to also mock the date comparison
            mock_dt.now.return_value = datetime(2024, 1, 2, tzinfo=timezone.utc)
            tripped, reason = await cb.check(_account())
            assert tripped is False

    async def test_peak_equity_initialized_on_first_call(self) -> None:
        cb = CircuitBreaker(N1V2Config())
        # No record_win/record_loss called yet
        tripped, reason = await cb.check(_account())
        assert tripped is False

    async def test_check_never_raises(self, cb: CircuitBreaker) -> None:
        # Should never raise regardless of state
        await cb.check(_account())
        await cb.record_loss(Decimal("-1"), _account())
        await cb.check(_account())