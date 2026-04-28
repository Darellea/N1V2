from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from infrastructure.enums import RegimeLabel, Timeframe
from infrastructure.exceptions import StrategyError
from infrastructure.types import MLPrediction, OHLCV, AccountSnapshot, SignalContext
from strategy.context import SignalContextBuilder
from tests.factories import OHLCVFactory, MLPredictionFactory, AccountSnapshotFactory


class TestSignalContextBuilder:
    def _build_bars(self, n: int = 5) -> list[OHLCV]:
        return OHLCVFactory.build_sequence(n=n)

    def _build_prediction(self) -> MLPrediction:
        return MLPredictionFactory.build()

    def _build_account(self) -> AccountSnapshot:
        return AccountSnapshotFactory.build()

    def test_build_with_all_fields_returns_valid_context(self) -> None:
        ctx = (
            SignalContextBuilder()
            .with_bars(self._build_bars())
            .with_symbol("BTC/USDT")
            .with_timeframe(Timeframe.H1)
            .with_ml_prediction(self._build_prediction())
            .with_account(self._build_account())
            .build()
        )
        assert isinstance(ctx, SignalContext)
        assert len(ctx.bars) == 5
        assert ctx.correlation_id.startswith("strategy-")

    def test_missing_bars_raises(self) -> None:
        with pytest.raises(StrategyError, match="bars"):
            (
                SignalContextBuilder()
                .with_symbol("BTC/USDT")
                .with_timeframe(Timeframe.H1)
                .with_ml_prediction(self._build_prediction())
                .with_account(self._build_account())
                .build()
            )

    def test_missing_symbol_raises(self) -> None:
        with pytest.raises(StrategyError, match="symbol"):
            (
                SignalContextBuilder()
                .with_bars(self._build_bars())
                .with_timeframe(Timeframe.H1)
                .with_ml_prediction(self._build_prediction())
                .with_account(self._build_account())
                .build()
            )

    def test_missing_ml_prediction_raises(self) -> None:
        with pytest.raises(StrategyError, match="ml_prediction"):
            (
                SignalContextBuilder()
                .with_bars(self._build_bars())
                .with_symbol("BTC/USDT")
                .with_timeframe(Timeframe.H1)
                .with_account(self._build_account())
                .build()
            )

    def test_empty_bars_list_raises(self) -> None:
        with pytest.raises(StrategyError, match="non-empty"):
            (
                SignalContextBuilder()
                .with_bars([])
                .with_symbol("BTC/USDT")
                .with_timeframe(Timeframe.H1)
                .with_ml_prediction(self._build_prediction())
                .with_account(self._build_account())
                .build()
            )

    def test_non_ascending_bars_raises(self) -> None:
        bars = self._build_bars(3)
        # Swap last two bars to break ascending order
        bars[-1], bars[-2] = bars[-2], bars[-1]
        with pytest.raises(StrategyError, match="ascending"):
            (
                SignalContextBuilder()
                .with_bars(bars)
                .with_symbol("BTC/USDT")
                .with_timeframe(Timeframe.H1)
                .with_ml_prediction(self._build_prediction())
                .with_account(self._build_account())
                .build()
            )

    def test_chained_setters_return_self(self) -> None:
        builder = SignalContextBuilder()
        result = (
            builder
            .with_bars(self._build_bars())
            .with_symbol("BTC/USDT")
            .with_timeframe(Timeframe.H1)
            .with_ml_prediction(self._build_prediction())
            .with_account(self._build_account())
        )
        assert result is builder

    def test_build_is_idempotent(self) -> None:
        builder = (
            SignalContextBuilder()
            .with_bars(self._build_bars())
            .with_symbol("BTC/USDT")
            .with_timeframe(Timeframe.H1)
            .with_ml_prediction(self._build_prediction())
            .with_account(self._build_account())
        )
        ctx1 = builder.build()
        ctx2 = builder.build()
        assert ctx1 == ctx2