from __future__ import annotations

"""Integration tests for signal replacement in BotEngine._process_signal()."""

from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest

from infrastructure.config.models import ExecutionConfig, N1V2Config
from infrastructure.enums import SignalType, Timeframe, TradingMode
from infrastructure.signals import TradingSignal
from infrastructure.types import ExecutionReport, StopLevels
from portfolio.snapshot import Position


@pytest.fixture
def mock_config() -> MagicMock:
    """Return a mock N1V2Config with signal replacement enabled."""
    cfg = MagicMock(spec=N1V2Config)
    exec_cfg = MagicMock(spec=ExecutionConfig)
    exec_cfg.signal_replacement_enabled = True
    exec_cfg.signal_replacement_min_confidence_delta = Decimal("0.10")
    exec_cfg.signal_replacement_min_holding_bars = 4
    exec_cfg.taker_fee_pct = Decimal("0.0006")
    cfg.execution = exec_cfg
    return cfg


@pytest.fixture
def bar_ts() -> datetime:
    return datetime(2024, 1, 15, 12, 0, tzinfo=timezone.utc)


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
        opened_at=datetime(2024, 1, 10, 8, 0, tzinfo=timezone.utc),
        entry_fee=Decimal("15"),
        entry_confidence=Decimal("0.45"),
        entry_bar_index=5,
        strategy_id="ema_cross",
    )


@pytest.fixture
def strong_signal(bar_ts: datetime) -> TradingSignal:
    """Return a signal with confidence=0.72 (> 0.45 + 0.10)."""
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
        created_at=bar_ts,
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
def weak_signal(bar_ts: datetime) -> TradingSignal:
    """Return a signal with confidence=0.50 (< 0.45 + 0.10)."""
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
        created_at=bar_ts,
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
def mock_bot_engine(mock_config: MagicMock) -> MagicMock:
    """Return a BotEngine with mocked dependencies and a pre-set open position."""
    from core.bot_engine import BotEngine

    portfolio_tracker = MagicMock()
    portfolio_tracker.open_position = AsyncMock()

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
        portfolio_tracker=portfolio_tracker,
        circuit_breaker=MagicMock(),
        exchange_client=MagicMock(),
    )
    engine._current_bar_index = 10
    return engine


# ------------------------------------------------------------------
# Integration tests
# ------------------------------------------------------------------


class TestBotEngineReplacement:
    """Integration tests for the replacement logic in _process_signal()."""

    @pytest.mark.asyncio
    async def test_stronger_signal_replaces_existing_position(
        self,
        mock_bot_engine: MagicMock,
        existing_position: Position,
        strong_signal: TradingSignal,
    ) -> None:
        """Stronger signal closes old position and opens new one."""
        mock_bot_engine._portfolio_tracker.get_open_positions = AsyncMock(
            return_value={"BTC/USDT": existing_position}
        )
        mock_bot_engine._portfolio_tracker.close_position = AsyncMock(
            return_value=Decimal("250")
        )
        mock_bot_engine._portfolio_tracker.snapshot = AsyncMock(
            return_value=MagicMock()
        )
        mock_bot_engine._risk_manager.compute_stops = AsyncMock(
            return_value=StopLevels(
                stop_loss=Decimal("50000"),
                take_profit=Decimal("55000"),
            )
        )
        mock_bot_engine._risk_manager.evaluate = AsyncMock(
            return_value=MagicMock(approved=True, max_position_size=Decimal("0.1"))
        )
        mock_bot_engine._risk_manager.size_position = AsyncMock(
            return_value=Decimal("0.3")
        )
        mock_bot_engine._executor.submit_order = AsyncMock(
            return_value=ExecutionReport(
                order_id="test-1",
                signal_idempotency_key=strong_signal.idempotency_key,
                symbol="BTC/USDT",
                side="buy",
                filled_quantity=Decimal("0.3"),
                filled_price=Decimal("51000"),
                fee=Decimal("9.18"),
                timestamp=datetime.now(timezone.utc),
                mode=TradingMode.BACKTEST,
            )
        )

        await mock_bot_engine._process_signal(strong_signal, [])

        # Verify close_position was called with correct params
        expected_fee = Decimal("0.0006") * Decimal("0.5") * Decimal("51000")
        mock_bot_engine._portfolio_tracker.close_position.assert_called_once_with(
            symbol="BTC/USDT",
            fill_price=Decimal("51000"),
            fee=expected_fee,
            reason="signal_replacement",
        )

        # Verify open_position was called (new position opened)
        mock_bot_engine._portfolio_tracker.open_position.assert_called_once()

    @pytest.mark.asyncio
    async def test_weaker_signal_skipped(
        self,
        mock_bot_engine: MagicMock,
        existing_position: Position,
        weak_signal: TradingSignal,
    ) -> None:
        """Weaker signal → position unchanged, no close/open."""
        mock_bot_engine._portfolio_tracker.get_open_positions = AsyncMock(
            return_value={"BTC/USDT": existing_position}
        )
        mock_bot_engine._portfolio_tracker.close_position = AsyncMock(
            return_value=Decimal("0")
        )
        mock_bot_engine._portfolio_tracker.snapshot = AsyncMock(
            return_value=MagicMock()
        )
        mock_bot_engine._risk_manager.compute_stops = AsyncMock(
            return_value=StopLevels(
                stop_loss=Decimal("50000"),
                take_profit=Decimal("55000"),
            )
        )
        mock_bot_engine._risk_manager.evaluate = AsyncMock(
            return_value=MagicMock(approved=True, max_position_size=Decimal("0.1"))
        )
        mock_bot_engine._risk_manager.size_position = AsyncMock(
            return_value=Decimal("0.3")
        )

        await mock_bot_engine._process_signal(weak_signal, [])

        mock_bot_engine._portfolio_tracker.close_position.assert_not_called()
        mock_bot_engine._portfolio_tracker.open_position.assert_not_called()

    @pytest.mark.asyncio
    async def test_replacement_disabled_in_config(
        self,
        mock_bot_engine: MagicMock,
        existing_position: Position,
        strong_signal: TradingSignal,
    ) -> None:
        """Replacement disabled → position unchanged."""
        mock_bot_engine._config.execution.signal_replacement_enabled = False
        mock_bot_engine._portfolio_tracker.get_open_positions = AsyncMock(
            return_value={"BTC/USDT": existing_position}
        )
        mock_bot_engine._portfolio_tracker.close_position = AsyncMock(
            return_value=Decimal("0")
        )
        mock_bot_engine._portfolio_tracker.snapshot = AsyncMock(
            return_value=MagicMock()
        )
        mock_bot_engine._risk_manager.compute_stops = AsyncMock(
            return_value=StopLevels(
                stop_loss=Decimal("50000"),
                take_profit=Decimal("55000"),
            )
        )
        mock_bot_engine._risk_manager.evaluate = AsyncMock(
            return_value=MagicMock(approved=True, max_position_size=Decimal("0.1"))
        )
        mock_bot_engine._risk_manager.size_position = AsyncMock(
            return_value=Decimal("0.3")
        )

        await mock_bot_engine._process_signal(strong_signal, [])

        mock_bot_engine._portfolio_tracker.close_position.assert_not_called()
        mock_bot_engine._portfolio_tracker.open_position.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_open_position_passes_through(
        self,
        mock_bot_engine: MagicMock,
        strong_signal: TradingSignal,
    ) -> None:
        """No open position → normal flow, open new position."""
        mock_bot_engine._portfolio_tracker.get_open_positions = AsyncMock(
            return_value={}
        )
        mock_bot_engine._portfolio_tracker.close_position = AsyncMock(
            return_value=Decimal("0")
        )
        mock_bot_engine._portfolio_tracker.snapshot = AsyncMock(
            return_value=MagicMock()
        )
        mock_bot_engine._risk_manager.compute_stops = AsyncMock(
            return_value=StopLevels(
                stop_loss=Decimal("50000"),
                take_profit=Decimal("55000"),
            )
        )
        mock_bot_engine._risk_manager.evaluate = AsyncMock(
            return_value=MagicMock(approved=True, max_position_size=Decimal("0.1"))
        )
        mock_bot_engine._risk_manager.size_position = AsyncMock(
            return_value=Decimal("0.3")
        )
        mock_bot_engine._executor.submit_order = AsyncMock(
            return_value=ExecutionReport(
                order_id="test-2",
                signal_idempotency_key=strong_signal.idempotency_key,
                symbol="BTC/USDT",
                side="buy",
                filled_quantity=Decimal("0.3"),
                filled_price=Decimal("51000"),
                fee=Decimal("9.18"),
                timestamp=datetime.now(timezone.utc),
                mode=TradingMode.BACKTEST,
            )
        )

        await mock_bot_engine._process_signal(strong_signal, [])

        mock_bot_engine._portfolio_tracker.close_position.assert_not_called()
        mock_bot_engine._portfolio_tracker.open_position.assert_called_once()

    @pytest.mark.asyncio
    async def test_replacement_closes_and_opens(
        self,
        mock_bot_engine: MagicMock,
        existing_position: Position,
        strong_signal: TradingSignal,
    ) -> None:
        """Replacement flow: close old, then open new."""
        mock_bot_engine._portfolio_tracker.get_open_positions = AsyncMock(
            return_value={"BTC/USDT": existing_position}
        )
        mock_bot_engine._portfolio_tracker.close_position = AsyncMock(
            return_value=Decimal("250")
        )
        mock_bot_engine._portfolio_tracker.snapshot = AsyncMock(
            return_value=MagicMock()
        )
        mock_bot_engine._risk_manager.compute_stops = AsyncMock(
            return_value=StopLevels(
                stop_loss=Decimal("50000"),
                take_profit=Decimal("55000"),
            )
        )
        mock_bot_engine._risk_manager.evaluate = AsyncMock(
            return_value=MagicMock(approved=True, max_position_size=Decimal("0.1"))
        )
        mock_bot_engine._risk_manager.size_position = AsyncMock(
            return_value=Decimal("0.3")
        )
        mock_bot_engine._executor.submit_order = AsyncMock(
            return_value=ExecutionReport(
                order_id="test-3",
                signal_idempotency_key=strong_signal.idempotency_key,
                symbol="BTC/USDT",
                side="buy",
                filled_quantity=Decimal("0.3"),
                filled_price=Decimal("51000"),
                fee=Decimal("9.18"),
                timestamp=datetime.now(timezone.utc),
                mode=TradingMode.BACKTEST,
            )
        )

        await mock_bot_engine._process_signal(strong_signal, [])

        # Both close and open should be called
        mock_bot_engine._portfolio_tracker.close_position.assert_called_once()
        mock_bot_engine._portfolio_tracker.open_position.assert_called_once()
