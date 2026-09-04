from __future__ import annotations

from collections import deque
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest

from core.position_lifecycle import PositionLifecycleCoordinator
from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, Timeframe, TradingMode
from infrastructure.types import OHLCV
from portfolio.snapshot import Position


def _make_config(
    mode: TradingMode = TradingMode.BACKTEST,
    *,
    partial_enabled: bool = False,
) -> N1V2Config:
    cfg = N1V2Config()
    cfg.trading.mode = mode
    cfg.strategy.symbols = ["BTC/USDT"]
    cfg.strategy.timeframes = [Timeframe.H4]
    cfg.execution.taker_fee_pct = Decimal("0.001")
    cfg.execution.maker_fee_pct = Decimal("0.0002")
    cfg.execution.backtest_slippage_atr_multiplier = Decimal("0.5")
    cfg.risk.partial_take_profit_enabled = partial_enabled
    cfg.risk.partial_take_profit_fraction = Decimal("0.5")
    cfg.exchange.base_url = "https://test.exchange"
    return cfg


def _make_ohlcv(
    symbol: str = "BTC/USDT",
    low: Decimal = Decimal("49000"),
    high: Decimal = Decimal("51000"),
    close: Decimal = Decimal("50000"),
) -> OHLCV:
    # Ensure OHLC validity: high >= max(open, close), low <= min(open, close)
    o = close
    h = max(high, o, close)
    lo = min(low, o, close)
    return OHLCV(
        symbol=symbol,
        timeframe=Timeframe.H4,
        timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        open=o,
        high=h,
        low=lo,
        close=close,
        volume=Decimal("100"),
    )


def _make_position(
    symbol: str = "BTC/USDT",
    side: SignalType = SignalType.LONG,
    entry_price: Decimal = Decimal("50000"),
    stop: Decimal = Decimal("49000"),
    tp: Decimal = Decimal("51000"),
    qty: Decimal = Decimal("1"),
    partial_price: Decimal | None = None,
    partial_taken: bool = False,
) -> Position:
    return Position(
        symbol=symbol,
        side=side,
        quantity=qty,
        entry_price=entry_price,
        current_price=entry_price,
        unrealized_pnl=Decimal("0"),
        stop_loss=stop,
        take_profit=tp,
        opened_at=datetime.now(UTC),
        entry_fee=Decimal("0"),
        entry_bar_index=0,
        original_quantity=qty,
        original_stop_loss=stop,
        partial_take_profit_price=partial_price,
        partial_tp_taken=partial_taken,
    )


def _make_coordinator(
    config: N1V2Config,
    tracker: MagicMock,
    executor: MagicMock | None = None,
) -> PositionLifecycleCoordinator:
    alerting = MagicMock()
    alerting.fire_paper_alert = MagicMock()
    return PositionLifecycleCoordinator(
        config=config,
        mode=config.trading.mode,
        portfolio_tracker=tracker,
        executor=executor or MagicMock(),
        alerting=alerting,
    )


class TestStopBeforeTP:
    async def test_gap_bar_triggers_stop_before_tp_long(self) -> None:
        """Gap bar hitting both SL and TP must close at stop (conservative)."""
        cfg = _make_config(TradingMode.BACKTEST)
        tracker = AsyncMock()
        pos = _make_position(side=SignalType.LONG, stop=Decimal("49000"), tp=Decimal("51000"))
        tracker.get_open_positions = AsyncMock(return_value={"BTC/USDT": pos})
        tracker.close_position = AsyncMock(return_value=Decimal("-100"))
        tracker.snapshot = AsyncMock(return_value=MagicMock(equity=Decimal("10000")))
        coord = _make_coordinator(cfg, tracker)

        # Bar low triggers stop, high also triggers TP — stop must win
        bar = _make_ohlcv(low=Decimal("48000"), high=Decimal("52000"))
        # No buffer => no slippage, fee check is taker
        await coord.evaluate_exits(bar, bar_buffers={})

        tracker.close_position.assert_awaited_once()
        assert tracker.close_position.call_args.kwargs["reason"] == "stop_loss"
        assert tracker.close_position.call_args.kwargs["fill_price"] == Decimal("49000")

    async def test_gap_bar_triggers_stop_before_tp_short(self) -> None:
        cfg = _make_config(TradingMode.BACKTEST)
        tracker = AsyncMock()
        pos = _make_position(side=SignalType.SHORT, stop=Decimal("51000"), tp=Decimal("49000"))
        tracker.get_open_positions = AsyncMock(return_value={"BTC/USDT": pos})
        tracker.close_position = AsyncMock(return_value=Decimal("-100"))
        tracker.snapshot = AsyncMock(return_value=MagicMock(equity=Decimal("10000")))
        coord = _make_coordinator(cfg, tracker)

        # Short: high >= stop triggers stop, low <= tp triggers TP — stop wins
        bar = _make_ohlcv(low=Decimal("48000"), high=Decimal("52000"))
        await coord.evaluate_exits(bar, bar_buffers={})

        assert tracker.close_position.call_args.kwargs["reason"] == "stop_loss"


class TestFeeAsymmetry:
    async def test_stop_uses_taker_fee_tp_uses_maker_fee(self) -> None:
        """Deliberate asymmetry: SL = taker, TP = maker."""
        cfg = _make_config(TradingMode.PAPER)
        # PAPER avoids ATR slippage while still exercising fee branch
        tracker = AsyncMock()
        pos_long = _make_position(side=SignalType.LONG, stop=Decimal("49000"), tp=Decimal("51000"))
        tracker.get_open_positions = AsyncMock(return_value={"BTC/USDT": pos_long})
        tracker.close_position = AsyncMock(return_value=Decimal("100"))
        tracker.snapshot = AsyncMock(return_value=MagicMock(equity=Decimal("10000")))
        coord = _make_coordinator(cfg, tracker)

        # Stop hit — fee should be taker (0.001)
        bar_stop = _make_ohlcv(low=Decimal("48000"), high=Decimal("49500"), close=Decimal("48500"))
        await coord.evaluate_exits(bar_stop, bar_buffers={})
        stop_fee = tracker.close_position.call_args.kwargs["fee"]
        expected_stop_fee = Decimal("0.001") * pos_long.quantity * Decimal("49000")
        assert stop_fee == expected_stop_fee

        # Reset for TP hit — fee should be maker (0.0002)
        tracker.close_position.reset_mock()
        bar_tp = _make_ohlcv(low=Decimal("50500"), high=Decimal("52000"), close=Decimal("51500"))
        await coord.evaluate_exits(bar_tp, bar_buffers={})
        tp_fee = tracker.close_position.call_args.kwargs["fee"]
        expected_tp_fee = Decimal("0.0002") * pos_long.quantity * Decimal("51000")
        assert tp_fee == expected_tp_fee
        # Taker fee must be larger than maker fee for equal notional (asymmetry check)
        assert stop_fee > tp_fee

    async def test_partial_tp_uses_maker_fee(self) -> None:
        cfg = _make_config(TradingMode.BACKTEST, partial_enabled=True)
        tracker = AsyncMock()
        pos = _make_position(
            side=SignalType.LONG,
            stop=Decimal("49000"),
            tp=Decimal("52000"),
            partial_price=Decimal("51000"),
            partial_taken=False,
        )
        tracker.get_open_positions = AsyncMock(return_value={"BTC/USDT": pos})
        tracker.reduce_position = AsyncMock(return_value=None)
        coord = _make_coordinator(cfg, tracker)

        # Bar hits partial but neither SL nor TP
        bar = _make_ohlcv(low=Decimal("50000"), high=Decimal("51500"))
        await coord.evaluate_exits(bar, bar_buffers={})

        tracker.reduce_position.assert_awaited_once()
        fee = tracker.reduce_position.call_args.kwargs["fee"]
        expected = Decimal("0.0002") * (pos.original_quantity * Decimal("0.5")) * Decimal("51000")
        assert fee == expected


class TestPartialTPBranch:
    async def test_partial_tp_does_not_fall_through_to_close(self) -> None:
        """Partial fire must not also trigger the full-close path."""
        cfg = _make_config(TradingMode.BACKTEST, partial_enabled=True)
        tracker = AsyncMock()
        pos = _make_position(
            side=SignalType.LONG,
            stop=Decimal("49000"),
            tp=Decimal("52000"),
            partial_price=Decimal("50500"),
            partial_taken=False,
        )
        tracker.get_open_positions = AsyncMock(return_value={"BTC/USDT": pos})
        tracker.reduce_position = AsyncMock()
        tracker.close_position = AsyncMock()
        coord = _make_coordinator(cfg, tracker)

        bar = _make_ohlcv(low=Decimal("50000"), high=Decimal("51000"))
        await coord.evaluate_exits(bar, bar_buffers={})

        tracker.reduce_position.assert_awaited_once()
        tracker.close_position.assert_not_awaited()

    async def test_partial_already_taken_skips_partial_and_hits_tp(self) -> None:
        cfg = _make_config(TradingMode.BACKTEST, partial_enabled=True)
        tracker = AsyncMock()
        pos = _make_position(
            side=SignalType.LONG,
            stop=Decimal("49000"),
            tp=Decimal("52000"),
            partial_price=Decimal("50500"),
            partial_taken=True,
        )
        tracker.get_open_positions = AsyncMock(return_value={"BTC/USDT": pos})
        tracker.reduce_position = AsyncMock()
        tracker.close_position = AsyncMock(return_value=Decimal("50"))
        tracker.snapshot = AsyncMock(return_value=MagicMock(equity=Decimal("10000")))
        coord = _make_coordinator(cfg, tracker)

        # High hits both partial (already taken) and TP — must go to TP close
        bar = _make_ohlcv(low=Decimal("50000"), high=Decimal("52500"))
        await coord.evaluate_exits(bar, bar_buffers={})

        tracker.reduce_position.assert_not_awaited()
        tracker.close_position.assert_awaited_once()
        assert tracker.close_position.call_args.kwargs["reason"] == "take_profit"


class TestTodayTrades:
    async def test_paper_appends_win_and_loss(self) -> None:
        cfg = _make_config(TradingMode.PAPER)
        tracker = AsyncMock()
        pos = _make_position(side=SignalType.LONG, stop=Decimal("49000"), tp=Decimal("51000"))
        tracker.get_open_positions = AsyncMock(return_value={"BTC/USDT": pos})
        tracker.snapshot = AsyncMock(return_value=MagicMock(equity=Decimal("10000")))
        # First close is a win, second is a loss
        tracker.close_position = AsyncMock(side_effect=[Decimal("100"), Decimal("-50")])
        coord = _make_coordinator(cfg, tracker)

        bar = _make_ohlcv(low=Decimal("48000"), high=Decimal("48500"))
        await coord.evaluate_exits(bar, bar_buffers={})
        assert coord.today_trades == [True]

        # Need to re-mock open positions for second bar
        tracker.get_open_positions = AsyncMock(return_value={"BTC/USDT": pos})
        await coord.evaluate_exits(bar, bar_buffers={})
        assert coord.today_trades == [True, False]

    async def test_backtest_does_not_append_today_trades(self) -> None:
        cfg = _make_config(TradingMode.BACKTEST)
        tracker = AsyncMock()
        pos = _make_position(side=SignalType.LONG, stop=Decimal("49000"), tp=Decimal("51000"))
        tracker.get_open_positions = AsyncMock(return_value={"BTC/USDT": pos})
        tracker.close_position = AsyncMock(return_value=Decimal("100"))
        tracker.snapshot = AsyncMock(return_value=MagicMock(equity=Decimal("10000")))
        coord = _make_coordinator(cfg, tracker)

        bar = _make_ohlcv(low=Decimal("48000"), high=Decimal("48500"))
        await coord.evaluate_exits(bar, bar_buffers={})
        assert coord.today_trades == []

    async def test_today_trades_is_live_list_reference(self) -> None:
        """The list object is live — caller sees mutations without re-fetch."""
        cfg = _make_config()
        tracker = AsyncMock()
        coord = _make_coordinator(cfg, tracker)
        ref = coord.today_trades
        coord.today_trades.append(True)
        assert ref is coord.today_trades
        assert ref == [True]

    async def test_bot_engine_proxy_sees_same_list(self) -> None:
        """BotEngine._today_trades proxy and BarOrchestrator getter share the live list."""
        from core.bot_engine import BotEngine
        from tests.conftest import FakeEventBus

        cfg = _make_config(TradingMode.PAPER)
        bus = FakeEventBus()
        tracker = AsyncMock()
        pos = _make_position(side=SignalType.LONG, stop=Decimal("49000"), tp=Decimal("51000"))
        tracker.get_open_positions = AsyncMock(return_value={"BTC/USDT": pos})
        tracker.snapshot = AsyncMock(return_value=MagicMock(equity=Decimal("10000")))
        tracker.close_position = AsyncMock(return_value=Decimal("10"))

        engine = BotEngine(
            mode=TradingMode.PAPER,
            config=cfg,
            event_bus=bus,
            strategies=[],
            risk_manager=AsyncMock(),
            executor=AsyncMock(),
            signal_combiner=MagicMock(),
            ml_confidence_filter=MagicMock(),
            ml_predictor=AsyncMock(),
            data_loader=None,
            data_cache=None,
            live_feed=None,
            watchdog=AsyncMock(),
            health_registry=MagicMock(),
            portfolio_tracker=tracker,
        )
        # Proxy must be same object as coordinator's list
        assert engine._today_trades is engine._position_lifecycle.today_trades
        # BarOrchestrator's getter must also return the same live object
        getter_list = engine._bar_orchestrator._get_today_trades()  # type: ignore[operator]
        assert getter_list is engine._position_lifecycle.today_trades

        # Mutating via coordinator must be visible through engine proxy and getter
        engine._position_lifecycle.today_trades.append(True)
        assert engine._today_trades == [True]
        assert getter_list == [True]

        # Replacing via engine proxy must mutate in place, not rebind
        before_id = id(engine._position_lifecycle.today_trades)
        engine._today_trades = [False, False]
        assert engine._position_lifecycle.today_trades == [False, False]
        assert id(engine._position_lifecycle.today_trades) == before_id
        # Getter still sees the same object
        getter_list2 = engine._bar_orchestrator._get_today_trades()  # type: ignore[operator]
        assert getter_list2 is engine._position_lifecycle.today_trades


class TestForceClose:
    async def test_force_close_closes_at_last_bar_and_appends_terminal_snapshot(self) -> None:
        """Phase 5: closes each open position at its buffer's last close, fee=taker, reason=backtest_end."""
        cfg = _make_config(TradingMode.BACKTEST)
        cfg.execution.taker_fee_pct = Decimal("0.001")
        tracker = AsyncMock()
        pos_btc = _make_position(symbol="BTC/USDT", qty=Decimal("1"))
        pos_eth = _make_position(symbol="ETH/USDT", qty=Decimal("2"))
        tracker.get_open_positions = AsyncMock(return_value={"BTC/USDT": pos_btc, "ETH/USDT": pos_eth})
        tracker.close_position = AsyncMock(return_value=Decimal("10"))
        terminal = MagicMock(equity=Decimal("10100"))
        tracker.snapshot = AsyncMock(return_value=terminal)
        coord = _make_coordinator(cfg, tracker)

        buf_btc = deque([_make_ohlcv(symbol="BTC/USDT", close=Decimal("50000")), _make_ohlcv(symbol="BTC/USDT", close=Decimal("51000"))])
        buf_eth = deque([_make_ohlcv(symbol="ETH/USDT", close=Decimal("3000"))])
        bar_buffers = {("BTC/USDT", "4h"): buf_btc, ("ETH/USDT", "4h"): buf_eth}
        snapshots: list[MagicMock] = [MagicMock(equity=Decimal("10000"))]

        await coord.force_close_positions(bar_buffers, snapshots)  # type: ignore[arg-type]

        assert tracker.close_position.await_count == 2
        # BTC closed at last close 51000, fee = 0.001*1*51000
        btc_call = [c for c in tracker.close_position.await_args_list if c.kwargs["symbol"] == "BTC/USDT"][0]
        assert btc_call.kwargs["fill_price"] == Decimal("51000")
        assert btc_call.kwargs["fee"] == Decimal("0.001") * Decimal("1") * Decimal("51000")
        assert btc_call.kwargs["reason"] == "backtest_end"
        # ETH closed at 3000, fee = 0.001*2*3000
        eth_call = [c for c in tracker.close_position.await_args_list if c.kwargs["symbol"] == "ETH/USDT"][0]
        assert eth_call.kwargs["fill_price"] == Decimal("3000")
        assert eth_call.kwargs["fee"] == Decimal("0.001") * Decimal("2") * Decimal("3000")
        # Terminal snapshot appended exactly once, after closes
        assert snapshots[-1] is terminal
        assert len(snapshots) == 2

    async def test_force_close_no_open_positions_no_snapshot_append(self) -> None:
        cfg = _make_config(TradingMode.BACKTEST)
        tracker = AsyncMock()
        tracker.get_open_positions = AsyncMock(return_value={})
        tracker.close_position = AsyncMock()
        tracker.snapshot = AsyncMock()
        coord = _make_coordinator(cfg, tracker)
        snapshots: list[MagicMock] = [MagicMock()]
        await coord.force_close_positions({}, snapshots)  # type: ignore[arg-type]
        tracker.close_position.assert_not_awaited()
        tracker.snapshot.assert_not_awaited()
        assert len(snapshots) == 1

    async def test_force_close_missing_buffer_skips_symbol(self) -> None:
        cfg = _make_config(TradingMode.BACKTEST)
        tracker = AsyncMock()
        pos = _make_position(symbol="BTC/USDT", qty=Decimal("1"))
        tracker.get_open_positions = AsyncMock(return_value={"BTC/USDT": pos})
        tracker.close_position = AsyncMock(return_value=Decimal("0"))
        terminal = MagicMock(equity=Decimal("10000"))
        tracker.snapshot = AsyncMock(return_value=terminal)
        coord = _make_coordinator(cfg, tracker)
        # No buffer for BTC/USDT -> should skip close but still append terminal snapshot
        snapshots: list[MagicMock] = [MagicMock()]
        await coord.force_close_positions({}, snapshots)  # type: ignore[arg-type]
        tracker.close_position.assert_not_awaited()
        assert snapshots[-1] is terminal
        assert len(snapshots) == 2
