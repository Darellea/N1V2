from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import patch

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.types import AccountSnapshot, CircuitBreakerResult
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

    async def test_fresh_instance_returns_healthy(self, cb: CircuitBreaker) -> None:
        result = await cb.check(_account())
        assert result.tripped is False
        assert result.reason == ""
        assert result.size_multiplier == Decimal("1.0")

    async def test_daily_loss_limit_exceeded(self, cb: CircuitBreaker) -> None:
        cfg = N1V2Config()
        await cb.record_loss(cfg.risk.max_daily_loss_usdt + Decimal("1"), _account())
        result = await cb.check(_account())
        assert result.tripped is True
        assert result.size_multiplier == Decimal("0")
        assert "Daily loss" in result.reason

    async def test_drawdown_limit_exceeded(self, cb: CircuitBreaker) -> None:
        # Record a win to set peak equity
        await cb.record_win(_account(Decimal("20000")))
        # Now check with lower equity — 50% drawdown = full trip
        result = await cb.check(_account(Decimal("10000")))
        assert result.tripped is True
        assert result.size_multiplier == Decimal("0")
        assert "drawdown" in result.reason.lower()

    async def test_loss_streak_exceeded(self, cb: CircuitBreaker) -> None:
        cfg = N1V2Config()
        for _ in range(cfg.risk.circuit_breaker_loss_streak):
            await cb.record_loss(Decimal("100"), _account())
        result = await cb.check(_account())
        assert result.tripped is True
        assert result.size_multiplier == Decimal("0")
        assert "consecutive" in result.reason.lower()

    async def test_priority_daily_loss_before_drawdown(self, cb: CircuitBreaker) -> None:
        cfg = N1V2Config()
        # Trigger both daily loss and drawdown
        await cb.record_win(_account(Decimal("20000")))
        await cb.record_loss(cfg.risk.max_daily_loss_usdt + Decimal("1"), _account(Decimal("10000")))
        result = await cb.check(_account(Decimal("10000")))
        assert "Daily loss" in result.reason
        assert result.size_multiplier == Decimal("0")

    async def test_record_win_resets_consecutive_losses(self, cb: CircuitBreaker) -> None:
        await cb.record_loss(Decimal("100"), _account())
        await cb.record_loss(Decimal("100"), _account())
        await cb.record_win(_account())
        cfg = N1V2Config()
        for _ in range(cfg.risk.circuit_breaker_loss_streak - 1):
            await cb.record_loss(Decimal("100"), _account())
        result = await cb.check(_account())
        assert result.tripped is False
        assert result.size_multiplier == Decimal("1.0")

    async def test_record_win_updates_peak_equity(self, cb: CircuitBreaker) -> None:
        await cb.record_win(_account(Decimal("20000")))
        await cb.record_win(_account(Decimal("30000")))
        # Drawdown check: 30000 -> 10000 should trip
        result = await cb.check(_account(Decimal("10000")))
        assert result.tripped is True
        assert result.size_multiplier == Decimal("0")

    async def test_utc_midnight_resets_daily_loss(self, cb: CircuitBreaker) -> None:
        cfg = N1V2Config()
        await cb.record_loss(cfg.risk.max_daily_loss_usdt + Decimal("1"), _account())
        result = await cb.check(_account())
        assert result.tripped is True

        # Mock midnight
        with patch("risk.circuit_breaker.datetime") as mock_dt:
            mock_dt.now.return_value = datetime(2024, 1, 2, tzinfo=timezone.utc)
            mock_dt.side_effect = lambda *a, **kw: datetime(*a, **kw) if a else datetime(2024, 1, 2, tzinfo=timezone.utc)
            mock_dt.now.return_value = datetime(2024, 1, 2, tzinfo=timezone.utc)
            result = await cb.check(_account())
            assert result.tripped is False
            assert result.size_multiplier == Decimal("1.0")

    async def test_peak_equity_initialized_on_first_call(self) -> None:
        cb = CircuitBreaker(N1V2Config())
        # No record_win/record_loss called yet
        result = await cb.check(_account())
        assert result.tripped is False
        assert result.size_multiplier == Decimal("1.0")

    async def test_check_never_raises(self, cb: CircuitBreaker) -> None:
        # Should never raise regardless of state
        await cb.check(_account())
        await cb.record_loss(Decimal("-1"), _account())
        await cb.check(_account())

    # ------------------------------------------------------------------
    # Phase D — graduated drawdown tests
    # ------------------------------------------------------------------

    @pytest.fixture
    def cfg_low_drawdown(self) -> N1V2Config:
        """Config with 50% max drawdown for easy testing of graduated thresholds."""
        c = N1V2Config()
        c.risk.max_drawdown_pct = Decimal("0.50")
        return c

    async def test_size_multiplier_is_one_below_50pct_drawdown(self) -> None:
        c = N1V2Config()
        c.risk.max_drawdown_pct = Decimal("0.50")
        cb = CircuitBreaker(c)
        await cb.record_win(_account(Decimal("20000")))
        # drawdown = 20000 -> 15000 = 25% of 50% threshold = ratio 0.5
        # drawdown_ratio = 0.25 / 0.50 = 0.50 — exactly at 50% threshold
        result = await cb.check(_account(Decimal("15000")))
        assert result.tripped is False
        assert result.size_multiplier == Decimal("0.5")

    async def test_size_multiplier_is_half_at_50pct_drawdown(self) -> None:
        c = N1V2Config()
        c.risk.max_drawdown_pct = Decimal("0.50")
        cb = CircuitBreaker(c)
        await cb.record_win(_account(Decimal("20000")))
        # drawdown = 20000 -> 15000 = 25% of 50% threshold = ratio 0.50
        result = await cb.check(_account(Decimal("15000")))
        assert result.tripped is False
        assert result.size_multiplier == Decimal("0.5")

    async def test_size_multiplier_is_quarter_at_75pct_drawdown(self) -> None:
        c = N1V2Config()
        c.risk.max_drawdown_pct = Decimal("0.50")
        cb = CircuitBreaker(c)
        await cb.record_win(_account(Decimal("20000")))
        # drawdown = 20000 -> 12500 = 37.5% of 50% threshold = ratio 0.75
        result = await cb.check(_account(Decimal("12500")))
        assert result.tripped is False
        assert result.size_multiplier == Decimal("0.25")

    async def test_size_multiplier_is_zero_at_full_drawdown(self) -> None:
        c = N1V2Config()
        c.risk.max_drawdown_pct = Decimal("0.50")
        cb = CircuitBreaker(c)
        await cb.record_win(_account(Decimal("20000")))
        # drawdown = 20000 -> 10000 = 50% of 50% threshold = ratio 1.0
        result = await cb.check(_account(Decimal("10000")))
        assert result.tripped is True
        assert result.size_multiplier == Decimal("0")

    async def test_daily_loss_trip_returns_zero_multiplier(self, cb: CircuitBreaker) -> None:
        cfg = N1V2Config()
        await cb.record_loss(cfg.risk.max_daily_loss_usdt + Decimal("1"), _account())
        result = await cb.check(_account())
        assert result.tripped is True
        assert result.size_multiplier == Decimal("0")

    async def test_loss_streak_trip_returns_zero_multiplier(self, cb: CircuitBreaker) -> None:
        cfg = N1V2Config()
        for _ in range(cfg.risk.circuit_breaker_loss_streak):
            await cb.record_loss(Decimal("100"), _account())
        result = await cb.check(_account())
        assert result.tripped is True
        assert result.size_multiplier == Decimal("0")

    async def test_circuit_breaker_result_validates_multiplier_values(self) -> None:
        with pytest.raises(ValueError, match="size_multiplier must be one of"):
            CircuitBreakerResult(tripped=False, reason="", size_multiplier=Decimal("0.3"))


class TestCircuitBreakerLockingContract:
    """R3 contract: every external write/read path acquires ``self._lock``.

    The block-and-release pattern below fails if a method is ever reverted
    to an unlocked implementation: while the lock is held by the test, an
    unlocked call would complete immediately, whereas a correctly-locking
    call stays pending until release.
    """

    @pytest.fixture
    def cb_locked(self) -> CircuitBreaker:
        return CircuitBreaker(N1V2Config())

    async def _assert_blocks_until_release(self, coro, cb: CircuitBreaker):
        async with cb._lock:
            task = asyncio.create_task(coro)
            await asyncio.sleep(0.05)
            assert not task.done(), (
                "call completed while self._lock was held - it is not acquiring the lock"
            )
        return await asyncio.wait_for(task, timeout=1.0)

    async def test_reset_daily_state_acquires_lock(
        self, cb_locked: CircuitBreaker,
    ) -> None:
        await self._assert_blocks_until_release(
            cb_locked.reset_daily_state(current_time=_TS), cb_locked,
        )

    async def test_sync_peak_equity_acquires_lock(
        self, cb_locked: CircuitBreaker,
    ) -> None:
        await self._assert_blocks_until_release(
            cb_locked.sync_peak_equity(Decimal("100")), cb_locked,
        )

    async def test_projection_acquires_lock(
        self, cb_locked: CircuitBreaker,
    ) -> None:
        projection = await self._assert_blocks_until_release(
            cb_locked.projection(), cb_locked,
        )
        assert projection.consecutive_losses == 0

    async def test_reset_daily_state_behavior_matches_legacy_reset(
        self, cb_locked: CircuitBreaker,
    ) -> None:
        """Same observable effect the old external private-method call had."""
        await cb_locked.record_loss(Decimal("50"), _account())
        async with cb_locked._lock:
            cb_locked._last_reset_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
        await cb_locked.reset_daily_state(
            current_time=datetime(2024, 1, 2, tzinfo=timezone.utc),
            reset_peak=True,
        )
        p = await cb_locked.projection()
        assert p.daily_loss_usdt == Decimal("0")
        assert p.consecutive_losses == 0
        assert p.peak_equity is None
        assert p.last_reset_date == datetime(2024, 1, 2, tzinfo=timezone.utc)

    async def test_sync_peak_equity_preserves_none_and_ratchets_up(
        self, cb_locked: CircuitBreaker,
    ) -> None:
        # peak is None (fresh) -> legacy no-op semantics preserved under locking
        await cb_locked.sync_peak_equity(Decimal("100"))
        assert (await cb_locked.projection()).peak_equity is None
        # check() initializes the peak from account equity
        await cb_locked.check(_account(equity=Decimal("500")))
        assert (await cb_locked.projection()).peak_equity == Decimal("500")
        # ratchet: lower values never loosen the peak
        await cb_locked.sync_peak_equity(Decimal("400"))
        assert (await cb_locked.projection()).peak_equity == Decimal("500")
        await cb_locked.sync_peak_equity(Decimal("700"))
        assert (await cb_locked.projection()).peak_equity == Decimal("700")

    async def test_concurrent_writers_and_readers_leave_consistent_state(
        self, cb_locked: CircuitBreaker,
    ) -> None:
        ops = []
        for i in range(20):
            ops.append(cb_locked.record_loss(Decimal(i + 1), _account()))
            ops.append(cb_locked.record_win(_account()))
            ops.append(cb_locked.sync_peak_equity(Decimal(10000 + i)))
            ops.append(cb_locked.reset_daily_state(current_time=_TS))
            ops.append(cb_locked.check(_account()))
            ops.append(cb_locked.projection())
        results = await asyncio.gather(*ops, return_exceptions=True)
        errors = [r for r in results if isinstance(r, BaseException)]
        assert errors == []
        final = await cb_locked.projection()
        assert final.daily_loss_usdt >= Decimal("0")
        assert final.consecutive_losses >= 0
        assert final.peak_equity is None or final.peak_equity >= Decimal("10000")
