from __future__ import annotations

"""FastAPI route handlers for the N1V2 trading API.

All routes are registered on a single ``APIRouter`` mounted in ``server.py``.
No endpoint mutates system state — this is a read-only API layer.
"""

from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict
from fastapi import APIRouter, Depends, Request

import structlog

from core.bot_engine import BotEngine
from infrastructure.observability.health import HealthRegistry
from portfolio.tracker import PortfolioTracker

logger = structlog.get_logger(__name__)

router = APIRouter()

# ---------------------------------------------------------------------------
# AppState — shared mutable state injected via app.state
# ---------------------------------------------------------------------------

@dataclass
class AppState:
    """Container for all shared components accessible to route handlers.

    Instantiated once in ``server.py`` lifespan, injected via ``app.state``.
    """

    portfolio_tracker: PortfolioTracker
    health_registry: HealthRegistry
    bot_engine: BotEngine
    start_time: datetime
    # Serialized signal dicts from event bus — Any is unavoidable
    signal_buffer: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=100))  # noqa: ANN401

# ---------------------------------------------------------------------------
# Pydantic response models
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    timestamp: datetime

    model_config = ConfigDict(from_attributes=True)

class ReadyResponse(BaseModel):
    ready: bool
    components: dict[str, str]

    model_config = ConfigDict(from_attributes=True)

class StatusResponse(BaseModel):
    mode: str
    uptime_seconds: float
    active_strategies: list[str]
    timestamp: datetime

    model_config = ConfigDict(from_attributes=True)

class PositionModel(BaseModel):
    symbol: str
    side: str
    quantity: str
    entry_price: str
    current_price: str
    unrealized_pnl: str
    stop_loss: str
    take_profit: str
    opened_at: datetime

    model_config = ConfigDict(from_attributes=True)

class PositionsResponse(BaseModel):
    positions: list[PositionModel]
    total_unrealized_pnl: str
    equity: str
    timestamp: datetime

    model_config = ConfigDict(from_attributes=True)

class SignalModel(BaseModel):
    signal_id: str
    symbol: str
    signal_type: str
    confidence: str
    bar_timestamp: datetime
    idempotency_key: str

    model_config = ConfigDict(from_attributes=True)

class SignalsResponse(BaseModel):
    signals: list[SignalModel]
    count: int
    timestamp: datetime

    model_config = ConfigDict(from_attributes=True)

class PerformanceResponse(BaseModel):
    total_trades: int | None = None
    win_rate: str | None = None
    total_return: str | None = None
    sharpe_ratio: str | None = None
    max_drawdown: str | None = None
    timestamp: datetime

    model_config = ConfigDict(from_attributes=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _decimal_to_str(value: Decimal, places: int = 6) -> str:
    """Serialize a ``Decimal`` to a fixed-width string."""
    fmt = f"{{:.{places}f}}"
    return fmt.format(value)

def _get_app_state(request: Request) -> AppState:
    """FastAPI dependency — extract ``AppState`` from ``request.app.state``."""
    state: AppState = request.app.state  # type: ignore[assignment]
    return state

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get("/health", response_model=HealthResponse)
async def health(
    app_state: AppState = Depends(_get_app_state),
) -> HealthResponse:
    """Simple liveness check."""
    status, _ = app_state.health_registry.liveness()
    return HealthResponse(
        status=status.value,
        timestamp=datetime.now(UTC),
    )

@router.get("/ready", response_model=ReadyResponse)
async def ready(
    app_state: AppState = Depends(_get_app_state),
) -> ReadyResponse:
    """Readiness probe — checks all component health statuses."""
    overall, components = app_state.health_registry.readiness()
    is_ready = overall.value == "healthy"
    return ReadyResponse(
        ready=is_ready,
        components={
            name: comp["status"] for name, comp in components.items()
        },
    )

@router.get("/status", response_model=StatusResponse)
async def status(
    app_state: AppState = Depends(_get_app_state),
) -> StatusResponse:
    """Return current system status."""
    engine = app_state.bot_engine
    strategies = [s.strategy_id for s in engine._strategies]  # noqa: SLF001 — read-only access to private; no public getter exists
    return StatusResponse(
        mode=engine._mode.value,  # noqa: SLF001 — read-only access to private; no public getter exists
        uptime_seconds=(datetime.now(UTC) - app_state.start_time).total_seconds(),
        active_strategies=strategies,
        timestamp=datetime.now(UTC),
    )

@router.get("/positions", response_model=PositionsResponse)
async def positions(
    app_state: AppState = Depends(_get_app_state),
) -> PositionsResponse:
    """Return all open positions with P&L."""
    tracker = app_state.portfolio_tracker
    snapshot = await tracker.snapshot()

    pos_models: list[PositionModel] = []
    for pos in snapshot.positions:
        pos_models.append(PositionModel(
            symbol=pos.symbol,
            side=pos.side.value,
            quantity=_decimal_to_str(pos.quantity),
            entry_price=_decimal_to_str(pos.entry_price),
            current_price=_decimal_to_str(pos.current_price),
            unrealized_pnl=_decimal_to_str(pos.unrealized_pnl),
            stop_loss=_decimal_to_str(pos.stop_loss),
            take_profit=_decimal_to_str(pos.take_profit),
            opened_at=pos.opened_at,
        ))

    return PositionsResponse(
        positions=pos_models,
        total_unrealized_pnl=_decimal_to_str(snapshot.total_unrealized_pnl),
        equity=_decimal_to_str(snapshot.equity),
        timestamp=datetime.now(UTC),
    )

@router.get("/signals", response_model=SignalsResponse)
async def signals(
    app_state: AppState = Depends(_get_app_state),
) -> SignalsResponse:
    """Return recent signals from the ring buffer."""
    buffer = app_state.signal_buffer
    signal_models: list[SignalModel] = []
    for entry in buffer:
        signal_models.append(SignalModel(
            signal_id=entry.get("signal_id", ""),
            symbol=entry.get("symbol", ""),
            signal_type=entry.get("signal_type", ""),
            confidence=entry.get("confidence", "0.0"),
            bar_timestamp=entry.get("bar_timestamp", datetime.now(UTC)),
            idempotency_key=entry.get("idempotency_key", ""),
        ))

    return SignalsResponse(
        signals=signal_models,
        count=len(signal_models),
        timestamp=datetime.now(UTC),
    )

@router.get("/performance", response_model=PerformanceResponse)
async def performance() -> PerformanceResponse:
    """Return last backtest report metrics if available."""
    # BacktestReport not yet wired; returns null fields for now.
    return PerformanceResponse(
        timestamp=datetime.now(UTC),
    )
