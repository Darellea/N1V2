from __future__ import annotations

"""Performance metrics API endpoints.

Provides ``/performance`` for account snapshot (balance, PnL, win rate, expectancy)
and ``/performance/positions`` for open positions list.
"""

from datetime import UTC, datetime
from decimal import Decimal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict

from api.routes._shared import (
    AppState,
    _decimal_to_str,
    _get_app_state,
)
from infrastructure.types import WallClockTime

router = APIRouter(tags=["performance"])


class AccountSnapshotResponse(BaseModel):
    """Detailed account snapshot response."""
    balance: str
    equity: str
    used_margin: str
    free_margin: str
    win_count: int
    loss_count: int
    win_rate: str
    avg_win: str
    avg_loss: str
    expectancy: str
    open_position_count: int
    total_exposure_pct: str
    timestamp: datetime

    model_config = ConfigDict(from_attributes=True)


class PositionModel(BaseModel):
    """A single open position."""
    symbol: str
    side: str
    quantity: str
    entry_price: str
    current_price: str
    unrealized_pnl: str
    stop_loss: str
    take_profit: str
    opened_at: WallClockTime

    model_config = ConfigDict(from_attributes=True)


class PositionsListResponse(BaseModel):
    """Open positions response."""
    positions: list[PositionModel]
    total_unrealized_pnl: str
    equity: str
    timestamp: datetime

    model_config = ConfigDict(from_attributes=True)


@router.get("/performance", response_model=AccountSnapshotResponse)
async def performance(
    app_state: AppState = Depends(_get_app_state),
) -> AccountSnapshotResponse:
    """Return current account snapshot with balance, PnL, and performance metrics."""
    tracker = app_state.portfolio_tracker
    if tracker is None:
        raise HTTPException(status_code=503, detail="portfolio tracker not available")

    snapshot = await tracker.snapshot()
    total = snapshot.win_count + snapshot.loss_count
    win_rate = (
        _decimal_to_str(Decimal(snapshot.win_count) / Decimal(total), 4)
        if total > 0 else "0.0000"
    )

    return AccountSnapshotResponse(
        balance=_decimal_to_str(snapshot.balance),
        equity=_decimal_to_str(snapshot.equity),
        used_margin=_decimal_to_str(snapshot.used_margin),
        free_margin=_decimal_to_str(snapshot.free_margin),
        win_count=snapshot.win_count,
        loss_count=snapshot.loss_count,
        win_rate=win_rate,
        avg_win=_decimal_to_str(snapshot.avg_win),
        avg_loss=_decimal_to_str(snapshot.avg_loss),
        expectancy=_decimal_to_str(snapshot.expectancy),
        open_position_count=snapshot.open_position_count,
        total_exposure_pct=_decimal_to_str(snapshot.total_exposure_pct, 4),
        timestamp=datetime.now(UTC),
    )


@router.get("/performance/positions", response_model=PositionsListResponse)
async def performance_positions(
    app_state: AppState = Depends(_get_app_state),
) -> PositionsListResponse:
    """Return all open positions with P&L."""
    tracker = app_state.portfolio_tracker
    if tracker is None:
        raise HTTPException(status_code=503, detail="portfolio tracker not available")

    snapshot = await tracker.snapshot()
    # Access positions directly from the tracker since AccountSnapshot
    # does not include position details
    positions_dict = tracker._positions  # noqa: SLF001 — read-only access to private; no public getter exists

    pos_models: list[PositionModel] = []
    total_unrealized = Decimal("0")
    for pos in positions_dict.values():
        side_str = pos.side.value if hasattr(pos.side, "value") else str(pos.side)
        pos_models.append(PositionModel(
            symbol=pos.symbol,
            side=side_str,
            quantity=_decimal_to_str(pos.quantity),
            entry_price=_decimal_to_str(pos.entry_price),
            current_price=_decimal_to_str(pos.current_price),
            unrealized_pnl=_decimal_to_str(pos.unrealized_pnl),
            stop_loss=_decimal_to_str(pos.stop_loss),
            take_profit=_decimal_to_str(pos.take_profit),
            opened_at=pos.opened_at,
        ))
        total_unrealized += pos.unrealized_pnl

    return PositionsListResponse(
        positions=pos_models,
        total_unrealized_pnl=_decimal_to_str(total_unrealized),
        equity=_decimal_to_str(snapshot.equity),
        timestamp=datetime.now(UTC),
    )