from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from decimal import Decimal

from infrastructure.config.models import N1V2Config
from infrastructure.types import AccountSnapshot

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

    async def check(
        self,
        account: AccountSnapshot,
    ) -> tuple[bool, str]:
        """Evaluate all trip conditions.

        Returns:
            A ``(is_tripped, reason)`` pair.  ``(False, "")`` when healthy.
        """
        async with self._lock:
            reason = await self._check_all(account)
        return reason

    async def record_loss(
        self,
        amount: Decimal,
        account: AccountSnapshot,
    ) -> None:
        """Record a losing trade and update all trackers."""
        async with self._lock:
            self._reset_daily_if_midnight()
            self._daily_loss_usdt += amount
            self._consecutive_losses += 1
            self._update_peak_equity(account)

    async def record_win(
        self,
        account: AccountSnapshot,
    ) -> None:
        """Record a winning trade — resets loss streak, updates peak equity."""
        async with self._lock:
            self._consecutive_losses = 0
            self._update_peak_equity(account)

    # ------------------------------------------------------------------
    # Internal helpers (must be called under self._lock)
    # ------------------------------------------------------------------

    def _reset_daily_if_midnight(self) -> None:
        """Reset daily loss tracker if the UTC date has changed."""
        now = datetime.now(UTC)
        if self._last_reset_date is None:
            self._last_reset_date = now.replace(microsecond=0)
            return

        if now.date() != self._last_reset_date.date():
            self._daily_loss_usdt = Decimal("0")
            self._last_reset_date = now.replace(microsecond=0)

    def _update_peak_equity(self, account: AccountSnapshot) -> None:
        if self._peak_equity is None or account.equity > self._peak_equity:
            self._peak_equity = account.equity

    async def _check_all(
        self,
        account: AccountSnapshot,
    ) -> tuple[bool, str]:
        """Run all three checks in priority order.  Returns ``(True, reason)``
        on first trip, or ``(False, "")`` if all clear."""
        self._reset_daily_if_midnight()

        # 1. Daily loss limit
        max_daily_loss = Decimal(str(self._config.risk.max_daily_loss_usdt))
        if self._daily_loss_usdt >= max_daily_loss:
            return (True, f"Daily loss limit reached: {self._daily_loss_usdt} USDT")

        # 2. Drawdown
        if self._peak_equity is not None and self._peak_equity > Decimal("0"):
            drawdown = (self._peak_equity - account.equity) / self._peak_equity
            max_drawdown = Decimal(str(self._config.risk.max_drawdown_pct))
            if drawdown >= max_drawdown:
                return (
                    True,
                    f"Max drawdown exceeded: {drawdown:.4%} "
                    f"(limit {max_drawdown:.4%})",
                )

        # 3. Loss streak
        if self._consecutive_losses >= self._config.risk.max_consecutive_losses:
            return (
                True,
                f"Max consecutive losses exceeded: {self._consecutive_losses} "
                f"(limit {self._config.risk.max_consecutive_losses})",
            )

        return (False, "")