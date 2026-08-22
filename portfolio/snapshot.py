from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal

import structlog

from infrastructure.enums import SignalType
from infrastructure.exceptions import PortfolioError
from infrastructure.types import AccountSnapshot, BarIndex, WallClockTime

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class Position:
    """A single open position in the portfolio."""

    symbol: str
    side: SignalType  # LONG or SHORT only — never HOLD
    quantity: Decimal
    entry_price: Decimal
    current_price: Decimal
    unrealized_pnl: Decimal  # computed by caller at construction
    stop_loss: Decimal
    take_profit: Decimal
    opened_at: WallClockTime
    entry_fee: Decimal = Decimal("0")
    entry_confidence: Decimal = Decimal("0")
    entry_bar_index: BarIndex = BarIndex(0)
    strategy_id: str = ""
    original_quantity: Decimal = Decimal("0")
    original_stop_loss: Decimal = Decimal("0")
    partial_take_profit_price: Decimal | None = None
    partial_tp_taken: bool = False
    banked_realized_pnl: Decimal = Decimal("0")

    def __post_init__(self) -> None:
        if self.side not in (SignalType.LONG, SignalType.SHORT):
            raise PortfolioError(
                f"Position.side must be LONG or SHORT, got {self.side!r}",
            )
        if self.opened_at.tzinfo is None:
            raise PortfolioError("Position.opened_at must be timezone-aware (UTC)")

    @staticmethod
    def compute_unrealized_pnl(
        side: SignalType,
        entry_price: Decimal,
        current_price: Decimal,
        quantity: Decimal,
    ) -> Decimal:
        """Compute unrealized P&L for a position.

        For LONG:  (current_price - entry_price) * quantity
        For SHORT: (entry_price - current_price) * quantity
        """
        if side is SignalType.LONG:
            return (current_price - entry_price) * quantity
        # SHORT
        return (entry_price - current_price) * quantity


@dataclass(frozen=True)
class PortfolioSnapshot:
    """Point-in-time view of the entire portfolio."""

    positions: tuple[Position, ...]
    equity: Decimal  # cash + sum(unrealized_pnl for all positions)
    cash: Decimal
    total_unrealized_pnl: Decimal
    total_realized_pnl: Decimal
    open_position_count: int
    timestamp: datetime
    win_count: int = 0
    loss_count: int = 0
    avg_win: Decimal = Decimal("0")
    avg_loss: Decimal = Decimal("0")
    expectancy: Decimal = Decimal("0")
    exposure_by_symbol: dict[str, Decimal] = field(default_factory=dict)
    total_exposure_pct: Decimal = Decimal("0")

    def __post_init__(self) -> None:
        if self.timestamp.tzinfo is None:
            raise PortfolioError(
                "PortfolioSnapshot.timestamp must be timezone-aware (UTC)",
            )


class AccountSnapshotBuilder:
    """Maps a ``PortfolioSnapshot`` to an ``AccountSnapshot``."""

    @staticmethod
    def build(snapshot: PortfolioSnapshot) -> AccountSnapshot:
        """Convert a portfolio snapshot to the shared ``AccountSnapshot`` type.

        Never raises.  On mapping failure, returns a zero ``AccountSnapshot``
        and logs a warning via ``structlog``.
        """
        try:
            # AccountSnapshot uses: balance, equity, used_margin, free_margin
            # PortfolioSnapshot has cash + positions(no margin), so we map:
            #   balance   -> cash
            #   equity    -> snapshot.equity
            #   used_margin -> total notional value locked in positions
            used_margin = Decimal("0")
            for pos in snapshot.positions:
                used_margin += pos.current_price * pos.quantity

            return AccountSnapshot(
                balance=snapshot.cash,
                equity=snapshot.equity,
                used_margin=used_margin,
                free_margin=snapshot.cash,  # simplified: no margin-account model
                timestamp=snapshot.timestamp,
                win_count=snapshot.win_count,
                loss_count=snapshot.loss_count,
                avg_win=snapshot.avg_win,
                avg_loss=snapshot.avg_loss,
                expectancy=snapshot.expectancy,
                open_position_count=snapshot.open_position_count,
                exposure_by_symbol=snapshot.exposure_by_symbol,
                total_exposure_pct=snapshot.total_exposure_pct,
            )
        except (AttributeError, TypeError) as exc:  # noqa: BLE001 — defensive mapping guard
            logger.warning(
                "account_snapshot_build_failed",
                error=str(exc),
                fallback="returning zero AccountSnapshot",
            )
            return AccountSnapshot(
                balance=Decimal("0"),
                equity=Decimal("0"),
                used_margin=Decimal("0"),
                free_margin=Decimal("0"),
                timestamp=snapshot.timestamp,
            )
