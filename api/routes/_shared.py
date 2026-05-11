from __future__ import annotations

"""Shared definitions for API route handlers.

Contains ``AppState``, Pydantic response models, and helper functions
used by the individual route modules.  Extracted to break circular imports.
"""

from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict
from fastapi import Depends, Request

from core.bot_engine import BotEngine
from infrastructure.observability.health import HealthRegistry
from portfolio.tracker import PortfolioTracker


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