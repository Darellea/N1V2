from __future__ import annotations

from datetime import datetime

import structlog

from infrastructure.enums import RegimeLabel, Timeframe
from infrastructure.exceptions import StrategyError
from infrastructure.types import MLPrediction, OHLCV, AccountSnapshot
from infrastructure.types import SignalContext  # noqa: F811 — import is used below

logger = structlog.get_logger(__name__)


class SignalContextBuilder:
    """Fluent builder for constructing immutable :class:`SignalContext` instances.

    Usage::

        ctx = (
            SignalContextBuilder()
            .with_bars(bars)
            .with_symbol(symbol)
            .with_timeframe(timeframe)
            .with_ml_prediction(prediction)
            .with_account(snapshot)
            .build()
        )
    """

    def __init__(self) -> None:
        self._bars: list[OHLCV] | None = None
        self._symbol: str | None = None
        self._timeframe: Timeframe | None = None
        self._ml_prediction: MLPrediction | None = None
        self._account: AccountSnapshot | None = None

    # -- chained setters ----------------------------------------------------

    def with_bars(self, bars: list[OHLCV]) -> SignalContextBuilder:
        """Set the OHLCV bar list."""
        self._bars = bars
        return self

    def with_symbol(self, symbol: str) -> SignalContextBuilder:
        """Set the trading symbol."""
        self._symbol = symbol
        return self

    def with_timeframe(self, timeframe: Timeframe) -> SignalContextBuilder:
        """Set the candle timeframe."""
        self._timeframe = timeframe
        return self

    def with_ml_prediction(self, prediction: MLPrediction) -> SignalContextBuilder:
        """Set the ML prediction for the current bar cycle."""
        self._ml_prediction = prediction
        return self

    def with_account(self, snapshot: AccountSnapshot) -> SignalContextBuilder:
        """Set the current account snapshot."""
        self._account = snapshot
        return self

    # -- build --------------------------------------------------------------

    def build(self) -> SignalContext:
        """Construct and return an immutable :class:`SignalContext`.

        Raises:
            StrategyError: If any required field is missing or invalid.
        """
        if self._bars is None:
            raise StrategyError("bars is required — call .with_bars() before .build()")
        if not self._bars:
            raise StrategyError("bars must be a non-empty list")

        # Ascending-timestamp validation
        self._validate_bar_order(self._bars)

        if self._symbol is None:
            raise StrategyError("symbol is required — call .with_symbol() before .build()")
        if self._timeframe is None:
            raise StrategyError(
                "timeframe is required — call .with_timeframe() before .build()"
            )
        if self._account is None:
            raise StrategyError(
                "account snapshot is required — call .with_account() before .build()"
            )
        if self._ml_prediction is None:
            raise StrategyError(
                "ml_prediction is required per Invariant 5 — "
                "call .with_ml_prediction() before .build()"
            )

        # Build the correlation_id from the prediction metadata
        correlation_id = (
            f"strategy-{self._symbol}-"
            f"{self._timeframe.value}-"
            f"{self._ml_prediction.feature_hash[:12]}"
        )

        return SignalContext(
            bars=tuple(self._bars),
            account=self._account,
            regime=RegimeLabel(self._ml_prediction.regime),
            ml_prediction=self._ml_prediction,
            correlation_id=correlation_id,
        )

    # -- internal helpers ---------------------------------------------------

    @staticmethod
    def _validate_bar_order(bars: list[OHLCV]) -> None:
        """Ensure bars are in strictly ascending timestamp order."""
        prev: datetime | None = None
        for idx, bar in enumerate(bars):
            if prev is not None and bar.timestamp <= prev:
                raise StrategyError(
                    f"bars must be in ascending timestamp order — "
                    f"bar[{idx}] timestamp {bar.timestamp.isoformat()} "
                    f"is not after previous {prev.isoformat()}"
                )
            prev = bar.timestamp