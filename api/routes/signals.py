from __future__ import annotations

"""Signal-related API endpoints.

Provides ``/signals`` for recent signal history and ``/signals/{symbol}``
for symbol-filtered signal retrieval.
"""

from datetime import UTC, datetime

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict

from api.routes._shared import (
    AppState,
    _get_app_state,
)

router = APIRouter(tags=["signals"])


class SignalModel(BaseModel):
    """A single signal entry."""
    signal_id: str
    symbol: str
    signal_type: str
    confidence: str
    bar_timestamp: datetime
    idempotency_key: str

    model_config = ConfigDict(from_attributes=True)


class SignalsResponse(BaseModel):
    """Signal list response."""
    signals: list[SignalModel]
    count: int
    timestamp: datetime

    model_config = ConfigDict(from_attributes=True)


@router.get("/signals", response_model=SignalsResponse)
async def signals(
    app_state: AppState = Depends(_get_app_state),
) -> SignalsResponse:
    """Return recent signals from the ring buffer."""
    buffer = app_state.signal_buffer
    signal_models: list[SignalModel] = []
    for entry in buffer:
        bar_ts = entry.get("bar_timestamp", datetime.now(UTC))
        if isinstance(bar_ts, str):
            bar_ts = datetime.fromisoformat(bar_ts)
        signal_models.append(SignalModel(
            signal_id=entry.get("signal_id", ""),
            symbol=entry.get("symbol", ""),
            signal_type=entry.get("signal_type", ""),
            confidence=entry.get("confidence", "0.0"),
            bar_timestamp=bar_ts,
            idempotency_key=entry.get("idempotency_key", ""),
        ))

    return SignalsResponse(
        signals=signal_models,
        count=len(signal_models),
        timestamp=datetime.now(UTC),
    )


@router.get("/signals/{symbol}", response_model=SignalsResponse)
async def signals_by_symbol(
    symbol: str,
    app_state: AppState = Depends(_get_app_state),
) -> SignalsResponse:
    """Return recent signals filtered by symbol."""
    buffer = app_state.signal_buffer
    signal_models: list[SignalModel] = []
    for entry in buffer:
        if entry.get("symbol", "").upper() != symbol.upper():
            continue
        bar_ts = entry.get("bar_timestamp", datetime.now(UTC))
        if isinstance(bar_ts, str):
            bar_ts = datetime.fromisoformat(bar_ts)
        signal_models.append(SignalModel(
            signal_id=entry.get("signal_id", ""),
            symbol=entry.get("symbol", ""),
            signal_type=entry.get("signal_type", ""),
            confidence=entry.get("confidence", "0.0"),
            bar_timestamp=bar_ts,
            idempotency_key=entry.get("idempotency_key", ""),
        ))

    return SignalsResponse(
        signals=signal_models,
        count=len(signal_models),
        timestamp=datetime.now(UTC),
    )