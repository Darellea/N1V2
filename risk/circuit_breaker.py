from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from decimal import Decimal

from infrastructure.config.models import N1V2Config
from infrastructure.types import AccountSnapshot, CircuitBreakerProjection, CircuitBreakerResult

logger = __import__("structlog").get_logger()


class CircuitBreaker:
    """Stateful circuit breaker that tracks drawdown, loss streak, and daily loss.

    Trip conditions (checked in priority order):
        1. Daily loss limit — resets at UTC midnight.
        2. Max drawdown — (peak_equity - current) / peak_equity.
        3. Max consecutive losses.
    """

    def __init__(self, config: N1V2Config) -> None:
        self._config = config
        self._lock = asyncio.Lock()

        # State (all mutations under self._lock)
        self._peak_equity: Decimal | None = None
        self._consecutive_losses: int = 0
        self._daily_loss_usdt: Decimal = Decimal("0")
        self._last_reset_date: datetime | None = None

    async def reset(self) -> None:
        """Reset all circuit-breaker state.

        Called at the start of each backtest run so that residual state
        from a previous run does not bleed into the next run.
        """
        async with self._lock:
            self._peak_equity = None
            self._consecutive_losses = 0
            self._daily_loss_usdt = Decimal("0")
            self._last_reset_date = None

    async def check(
        self,
        account: AccountSnapshot,
        current_time: datetime | None = None,
    ) -> CircuitBreakerResult:
        """Evaluate all trip conditions.

        Args:
            account: Current account snapshot.
            current_time: Override for backtest mode — use the current bar's
                timestamp instead of wall-clock time.  Pass ``None`` to use
                ``datetime.now(UTC)`` (live/paper mode).

        Returns:
            A ``CircuitBreakerResult`` with graduated size multiplier.
            ``tripped=False`` with ``size_multiplier=1.0`` when healthy.
        """
        async with self._lock:
            self._update_peak_equity(account)
            result = await self._check_all(account, current_time=current_time)
        return result

    async def sync_peak_equity(self, peak: Decimal) -> None:
        """Sync bar-level peak from PortfolioTracker into CircuitBreaker.

        Called from core/bot_engine.py after update_prices() on every bar.
        Acquires ``self._lock`` internally — callers do NOT need to hold it
        (R3 contract: no unlocked external write path may remain).

        Skips update when ``_peak_equity is None`` so that a freshly-reset
        peak (from daily reset) is not overwritten by the all-time peak.
        ``_update_peak_equity()`` inside ``check()`` handles the initial
        ``None`` → current equity initialization.
        """
        async with self._lock:
            if self._peak_equity is not None and peak > self._peak_equity:
                self._peak_equity = peak

    async def reset_daily_state(
        self,
        current_time: datetime | None = None,
        reset_peak: bool = False,
    ) -> None:
        """Reset daily counters if the UTC date has changed (public entry point).

        Public, locking form of ``_reset_daily_counters`` for external callers
        (core/bot_engine.py calls this once per bar).  Acquires ``self._lock``
        internally — callers do NOT need to hold it (R3 contract: no unlocked
        external write path may remain).

        Args:
            current_time: Override for backtest mode — use the current bar's
                timestamp instead of wall-clock time.  Pass ``None`` to use
                ``datetime.now(UTC)`` (live/paper mode).
            reset_peak: If ``True``, also reset ``_peak_equity`` to ``None``
                so that the next bar sets a fresh peak (backtest per-day
                drawdown semantics).  Default ``False`` preserves live/paper
                behavior.
        """
        async with self._lock:
            self._reset_daily_counters(current_time=current_time, reset_peak_equity=reset_peak)

    async def projection(self) -> CircuitBreakerProjection:
        """Return a frozen point-in-time view of the four write-shared fields.

        Acquires ``self._lock`` so readers get an internally consistent value
        without needing to lock themselves (R3 contract).
        """
        async with self._lock:
            return CircuitBreakerProjection(
                peak_equity=self._peak_equity,
                consecutive_losses=self._consecutive_losses,
                daily_loss_usdt=self._daily_loss_usdt,
                last_reset_date=self._last_reset_date,
            )

    async def record_loss(
        self,
        amount: Decimal,
        account: AccountSnapshot,
        current_time: datetime | None = None,
    ) -> None:
        """Record a losing trade and update all trackers.

        Args:
            amount: Absolute loss amount in USDT.
            account: Current account snapshot.
            current_time: Override for backtest mode — use the current bar's
                timestamp instead of wall-clock time.
        """
        async with self._lock:
            self._reset_daily_counters(current_time=current_time)
            self._daily_loss_usdt += amount
            self._consecutive_losses += 1
            self._update_peak_equity(account)

    async def record_win(
        self,
        account: AccountSnapshot,
        current_time: datetime | None = None,
    ) -> None:
        """Record a winning trade — resets loss streak, updates peak equity.

        Args:
            account: Current account snapshot.
            current_time: Override for backtest mode — use the current bar's
                timestamp instead of wall-clock time.
        """
        async with self._lock:
            self._consecutive_losses = 0
            self._update_peak_equity(account)

    # ------------------------------------------------------------------
    # Internal helpers (must be called under self._lock)
    # ------------------------------------------------------------------

    def _reset_daily_counters(
        self,
        current_time: datetime | None = None,
        reset_peak_equity: bool = False,
    ) -> None:
        """Reset daily counters if the UTC date has changed.

        Args:
            current_time: Override for backtest mode — use the current bar's
                timestamp instead of wall-clock time.  Pass ``None`` to use
                ``datetime.now(UTC)`` (live/paper mode).
            reset_peak_equity: If ``True``, also reset ``_peak_equity`` to
                ``None`` so that the next bar sets a fresh peak.  Used in
                backtest mode to mimic realistic daily risk limits.
                Default ``False`` preserves current live/paper behavior.
        """
        if current_time is not None:
            assert current_time.tzinfo is not None, "current_time must be UTC-aware"
        now = current_time if current_time is not None else datetime.now(UTC)
        if self._last_reset_date is None:
            self._last_reset_date = now.replace(microsecond=0)
            return

        if now.date() != self._last_reset_date.date():
            self._daily_loss_usdt = Decimal("0")
            self._consecutive_losses = 0
            if reset_peak_equity:
                self._peak_equity = None
            self._last_reset_date = now.replace(microsecond=0)

    def _update_peak_equity(self, account: AccountSnapshot) -> None:
        if self._peak_equity is None or account.equity > self._peak_equity:
            self._peak_equity = account.equity

    async def _check_all(
        self,
        account: AccountSnapshot,
        current_time: datetime | None = None,
    ) -> CircuitBreakerResult:
        """Run all three checks in priority order.

        Args:
            account: Current account snapshot.
            current_time: Override for backtest mode — use the current bar's
                timestamp instead of wall-clock time.

        Returns:
            A ``CircuitBreakerResult`` with graduated size reduction.
        """
        self._reset_daily_counters(current_time=current_time)

        # 1. Daily loss limit — hard trip
        max_daily_loss = Decimal(str(self._config.risk.max_daily_loss_usdt))
        if self._daily_loss_usdt >= max_daily_loss:
            return CircuitBreakerResult(
                tripped=True,
                reason=f"Daily loss limit reached: {self._daily_loss_usdt} USDT",
                size_multiplier=Decimal("0"),
            )

        # 2. Drawdown — graduated response
        if self._peak_equity is not None and self._peak_equity > Decimal("0"):
            max_drawdown = Decimal(str(self._config.risk.max_drawdown_pct))
            drawdown = (self._peak_equity - account.equity) / self._peak_equity
            drawdown_ratio = drawdown / max_drawdown if max_drawdown > Decimal("0") else Decimal("0")

            logger.debug(
                "circuit_breaker_drawdown",
                current_equity=str(account.equity),
                peak_equity=str(self._peak_equity),
                drawdown_pct=f"{float(drawdown * 100):.2f}%",
                limit_pct=f"{float(max_drawdown * 100):.2f}%",
                drawdown_ratio=f"{float(drawdown_ratio):.3f}",
            )

            if drawdown_ratio >= Decimal("1.0"):
                return CircuitBreakerResult(
                    tripped=True,
                    reason=f"Max drawdown exceeded: {drawdown:.4%} (limit {max_drawdown:.4%})",
                    size_multiplier=Decimal("0"),
                )
            elif drawdown_ratio >= Decimal("0.75"):
                return CircuitBreakerResult(
                    tripped=False,
                    reason="Defensive mode (75% drawdown threshold)",
                    size_multiplier=Decimal("0.25"),
                )
            elif drawdown_ratio >= Decimal("0.50"):
                return CircuitBreakerResult(
                    tripped=False,
                    reason="Reduced size (50% drawdown threshold)",
                    size_multiplier=Decimal("0.5"),
                )

        # 3. Loss streak — hard trip
        if self._consecutive_losses >= self._config.risk.circuit_breaker_loss_streak:
            return CircuitBreakerResult(
                tripped=True,
                reason=(
                    f"Max consecutive losses exceeded: {self._consecutive_losses} "
                    f"(limit {self._config.risk.circuit_breaker_loss_streak})"
                ),
                size_multiplier=Decimal("0"),
            )

        # All clear
        return CircuitBreakerResult(
            tripped=False,
            reason="",
            size_multiplier=Decimal("1.0"),
        )
