from __future__ import annotations

"""Unit tests for the signal replacement feature in BotEngine."""

from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, PropertyMock

import pytest

from infrastructure.config.models import ExecutionConfig, N1V2Config
from infrastructure.enums import SignalType, Timeframe, TradingMode
from infrastructure.signals import TradingSignal
from portfolio.snapshot import Position


@pytest.fixture
def mock_config() -> MagicMock:
    """Return a mock N1V2Config with signal replacement enabled."""
    cfg = MagicMock(spec=N1V2Config)
    exec_cfg = MagicMock(spec=ExecutionConfig)
    exec_cfg.signal_replacement_enabled = True
    exec_cfg.signal_replacement_min_confidence_delta = Decimal("0.10")
    exec_cfg.signal_replacement_min_holding_bars = 4
    cfg.execution = exec_cfg
    return cfg


@pytest.fixture
def bot_engine(mock_config: MagicMock) -> MagicMock:
    """Return a partially-mocked BotEngine instance."""
    from core.bot_engine import BotEngine

    # We need to create a real BotEngine but with mocked dependencies
    # Use MagicMock for all constructor args
    engine = BotEngine(
        mode=TradingMode.BACKTEST,
        config=mock_config,
        event_bus=MagicMock(),
        strategies=[],
        risk_manager=MagicMock(),
        executor=MagicMock(),
        signal_combiner=MagicMock(),
        ml_confidence_filter=MagicMock(),
        ml_predictor=MagicMock(),
        data_loader=MagicMock(),
        data_cache=MagicMock(),
        live_feed=MagicMock(),
        watchdog=MagicMock(),
        health_registry=MagicMock(),
        portfolio_tracker=MagicMock(),
        circuit_breaker=MagicMock(),
        exchange_client=MagicMock(),
    )
    engine._current_bar_index = 10
    engine._current_per_symbol_bar_index = 10
    return engine


@pytest.fixture
def existing_position() -> Position:
    """Return a sample open position with entry_confidence=0.45."""
    return Position(
        symbol="BTC/USDT",
        side=SignalType.LONG,
        quantity=Decimal("0.5"),
        entry_price=Decimal("50000"),
        current_price=Decimal("51000"),
        unrealized_pnl=Decimal("500"),
        stop_loss=Decimal("49000"),
        take_profit=Decimal("55000"),
        opened_at=MagicMock(),
        entry_fee=Decimal("15"),
        entry_confidence=Decimal("0.45"),
        entry_bar_index=5,
        strategy_id="ema_cross",
    )


@pytest.fixture
def strong_signal() -> TradingSignal:
    """Return a signal with confidence=0.72 (> 0.45 + 0.10)."""
    from datetime import datetime, timezone
    bar_ts = datetime(2024, 1, 15, 12, 0, tzinfo=timezone.utc)
    created = datetime(2024, 1, 15, 12, 0, tzinfo=timezone.utc)
    key = TradingSignal.generate_idempotency_key(
        symbol="BTC/USDT",
        timeframe=Timeframe.H4,
        bar_timestamp=bar_ts,
        signal_type=SignalType.LONG,
        strategy_id="rsi",
    )
    return TradingSignal(
        symbol="BTC/USDT",
        timeframe=Timeframe.H4,
        signal_type=SignalType.LONG,
        strength=MagicMock(),
        bar_timestamp=bar_ts,
        created_at=created,
        strategy_id="rsi",
        idempotency_key=key,
        amount=Decimal("1"),
        current_price=Decimal("51000"),
        metadata={
            "ml_prediction": {
                "direction": 1,
                "confidence": 0.72,
                "regime": "trending_up",
                "model_version": "v2",
                "feature_hash": "abc123",
            }
        },
    )


@pytest.fixture
def weak_signal() -> TradingSignal:
    """Return a signal with confidence=0.50 (< 0.45 + 0.10)."""
    from datetime import datetime, timezone
    bar_ts = datetime(2024, 1, 15, 12, 0, tzinfo=timezone.utc)
    created = datetime(2024, 1, 15, 12, 0, tzinfo=timezone.utc)
    key = TradingSignal.generate_idempotency_key(
        symbol="BTC/USDT",
        timeframe=Timeframe.H4,
        bar_timestamp=bar_ts,
        signal_type=SignalType.LONG,
        strategy_id="rsi",
    )
    return TradingSignal(
        symbol="BTC/USDT",
        timeframe=Timeframe.H4,
        signal_type=SignalType.LONG,
        strength=MagicMock(),
        bar_timestamp=bar_ts,
        created_at=created,
        strategy_id="rsi",
        idempotency_key=key,
        amount=Decimal("1"),
        current_price=Decimal("51000"),
        metadata={
            "ml_prediction": {
                "direction": 1,
                "confidence": 0.50,
                "regime": "trending_up",
                "model_version": "v2",
                "feature_hash": "def456",
            }
        },
    )


@pytest.fixture
def no_ml_signal() -> TradingSignal:
    """Return a signal with no ml_prediction in metadata."""
    from datetime import datetime, timezone
    bar_ts = datetime(2024, 1, 15, 12, 0, tzinfo=timezone.utc)
    created = datetime(2024, 1, 15, 12, 0, tzinfo=timezone.utc)
    key = TradingSignal.generate_idempotency_key(
        symbol="BTC/USDT",
        timeframe=Timeframe.H4,
        bar_timestamp=bar_ts,
        signal_type=SignalType.LONG,
        strategy_id="rsi",
    )
    return TradingSignal(
        symbol="BTC/USDT",
        timeframe=Timeframe.H4,
        signal_type=SignalType.LONG,
        strength=MagicMock(),
        bar_timestamp=bar_ts,
        created_at=created,
        strategy_id="rsi",
        idempotency_key=key,
        amount=Decimal("1"),
        current_price=Decimal("51000"),
        metadata={
            "ml_prediction": {
                "direction": 0,
                "confidence": 0.0,
                "regime": "unknown",
                "model_version": "0",
                "feature_hash": "",
            }
        },
    )


# ------------------------------------------------------------------
# Tests for _extract_signal_confidence
# ------------------------------------------------------------------


class TestExtractSignalConfidence:
    """Tests for BotEngine._extract_signal_confidence()."""

    def test_extract_confidence_from_signal(self, bot_engine: MagicMock, strong_signal: TradingSignal) -> None:
        """Extract confidence from a signal with valid ml_prediction."""
        from core.bot_engine import BotEngine

        conf = BotEngine._extract_signal_confidence(strong_signal)
        assert conf == Decimal("0.72")

    def test_extract_confidence_missing_ml(self, bot_engine: MagicMock, no_ml_signal: TradingSignal) -> None:
        """Return Decimal("0") when ml_prediction is missing."""
        from core.bot_engine import BotEngine

        conf = BotEngine._extract_signal_confidence(no_ml_signal)
        assert conf == Decimal("0")


# ------------------------------------------------------------------
# Tests for _signal_qualifies_for_replacement
# ------------------------------------------------------------------


class TestSignalQualifiesForReplacement:
    """Tests for BotEngine._signal_qualifies_for_replacement()."""

    @pytest.mark.asyncio
    async def test_replacement_confidence_above_delta(
        self,
        bot_engine: MagicMock,
        existing_position: Position,
        strong_signal: TradingSignal,
    ) -> None:
        """Signal confidence > position confidence + delta → replace."""
        result = await bot_engine._signal_qualifies_for_replacement(strong_signal, existing_position)
        assert result is True

    @pytest.mark.asyncio
    async def test_replacement_confidence_below_delta(
        self,
        bot_engine: MagicMock,
        existing_position: Position,
        weak_signal: TradingSignal,
    ) -> None:
        """Signal confidence too close → skip."""
        result = await bot_engine._signal_qualifies_for_replacement(weak_signal, existing_position)
        assert result is False

    @pytest.mark.asyncio
    async def test_replacement_disabled_in_config(
        self,
        bot_engine: MagicMock,
        existing_position: Position,
        strong_signal: TradingSignal,
    ) -> None:
        """Replacement disabled in config → skip."""
        bot_engine._config.execution.signal_replacement_enabled = False
        result = await bot_engine._signal_qualifies_for_replacement(strong_signal, existing_position)
        assert result is False

    @pytest.mark.asyncio
    async def test_replacement_min_holding_bars_not_met(
        self,
        bot_engine: MagicMock,
        existing_position: Position,
        strong_signal: TradingSignal,
    ) -> None:
        """Position held fewer bars than minimum → skip."""
        # existing.entry_bar_index=5, current_per_symbol_bar_index=7 → bars_held=2 < 4
        bot_engine._current_per_symbol_bar_index = 7
        result = await bot_engine._signal_qualifies_for_replacement(strong_signal, existing_position)
        assert result is False

    @pytest.mark.asyncio
    async def test_replacement_min_holding_bars_met(
        self,
        bot_engine: MagicMock,
        existing_position: Position,
        strong_signal: TradingSignal,
    ) -> None:
        """Position held enough bars → replace."""
        # existing.entry_bar_index=5, current_per_symbol_bar_index=10 → bars_held=5 >= 4
        result = await bot_engine._signal_qualifies_for_replacement(strong_signal, existing_position)
        assert result is True

    @pytest.mark.asyncio
    async def test_replacement_live_mode_skips_bar_check(
        self,
        bot_engine: MagicMock,
        existing_position: Position,
        strong_signal: TradingSignal,
    ) -> None:
        """In LIVE/PAPER mode, bar index check is skipped."""
        bot_engine._mode = TradingMode.LIVE
        bot_engine._current_per_symbol_bar_index = None
        result = await bot_engine._signal_qualifies_for_replacement(strong_signal, existing_position)
        assert result is True
