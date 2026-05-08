#!/usr/bin/env python3
"""
N1V2 Paper Trading Smoke Test — Option A (Programmatic)

Runs exactly 3 signal-generation cycles against Binance testnet
in paper mode and prints a structured cycle summary.

Usage:
    python scripts/smoke_test_paper.py

Expected output:
    [SMOKE] Config loaded — mode=paper symbols=['BTC/USDT']
    [SMOKE] BotEngine built — strategies=1
    [SMOKE] Cycle 1 — bars=N signals=N decision=approved/rejected size=N
    [SMOKE] Cycle 2 — ...
    [SMOKE] Cycle 3 — ...
    [SMOKE] Final snapshot — equity=N open_positions=N win=N loss=N
    [SMOKE] PASS — 3 cycles completed cleanly
"""

from __future__ import annotations

import asyncio
import os
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

# Ensure the project root is on sys.path when running standalone
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import ccxt  # type: ignore[import-untyped]

from infrastructure.config.loader import load_config
from infrastructure.enums import Timeframe, TradingMode
from infrastructure.exceptions import ConfigurationError
from infrastructure.types import OHLCV

from core.factory import BotFactory
from portfolio.snapshot import AccountSnapshotBuilder


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_CCXT_TIMEFRAMES: dict[Timeframe, str] = {
    Timeframe.M1: "1m",
    Timeframe.M5: "5m",
    Timeframe.M15: "15m",
    Timeframe.M30: "30m",
    Timeframe.H1: "1h",
    Timeframe.H4: "4h",
    Timeframe.D1: "1d",
    Timeframe.W1: "1w",
}


def _raw_to_ohlcv(
    raw: dict[str, Any],
    symbol: str,
    timeframe: Timeframe,
) -> OHLCV:
    """Convert a raw ccxt OHLCV dict to an OHLCV frozen dataclass."""
    ts_ms: int = raw["timestamp"]  # type: ignore[assignment]
    return OHLCV(
        symbol=symbol,
        timeframe=timeframe,
        timestamp=datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC),
        open=Decimal(str(raw["open"])),
        high=Decimal(str(raw["high"])),
        low=Decimal(str(raw["low"])),
        close=Decimal(str(raw["close"])),
        volume=Decimal(str(raw["volume"])),
    )


def _print_cycle(
    cycle: int,
    bars: int,
    symbol: str,
    timeframe: str,
    prev_positions: int,
    prev_equity: Decimal,
    curr_positions: int,
    curr_equity: Decimal,
) -> None:
    """Print a structured cycle summary."""
    new_positions = curr_positions - prev_positions
    if new_positions > 0:
        decision = "approved"
        size = "~new_positions"  # Will be refined below
    elif prev_equity != curr_equity:
        decision = "rejected"
        size = "0"
    else:
        decision = "no_signal"
        size = "0"

    # Estimate size from equity change (positive = filled long/short PnL)
    equity_delta = curr_equity - prev_equity
    size_str = size if size != "~new_positions" else f"{abs(equity_delta):.6f}"

    print(f"[SMOKE] Cycle {cycle}:")
    print(f"  bars     : {bars}")
    print(f"  symbol   : {symbol}")
    print(f"  timeframe: {timeframe}")
    print(f"  positions: {prev_positions} -> {curr_positions} (+{new_positions})")
    print(f"  decision : {decision}")
    print(f"  size     : {size_str}")
    print(f"  portfolio: equity={curr_equity} open_positions={curr_positions}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main() -> int:
    # ------------------------------------------------------------------
    # Step 1 — Config
    # ------------------------------------------------------------------
    try:
        config = load_config(mode=TradingMode.PAPER)
    except ConfigurationError as exc:
        print(f"[SMOKE] FAIL — Config error: {exc}")
        return 1

    assert config.trading.mode == TradingMode.PAPER, (
        f"Config trading.mode is {config.trading.mode}, expected PAPER"
    )

    symbols = config.trading.symbols
    if not symbols:
        print("[SMOKE] FAIL — config.trading.symbols is empty")
        return 1
    if not config.strategy.enabled_strategies:
        print("[SMOKE] FAIL — config.strategy.enabled_strategies is empty")
        return 1

    print(f"[SMOKE] Config loaded — mode={config.trading.mode.value} symbols={symbols}")

    # ------------------------------------------------------------------
    # Step 2 — Build engine
    # ------------------------------------------------------------------
    factory = BotFactory()
    try:
        engine = await factory.create(mode=TradingMode.PAPER, config=config)
    except ConfigurationError as exc:
        print(f"[SMOKE] FAIL — ConfigurationError: {exc}")
        return 1

    if not engine._strategies:
        print("[SMOKE] FAIL — no strategies loaded")
        await engine.stop()
        return 1

    print(f"[SMOKE] BotEngine built — strategies={len(engine._strategies)}")

    # ------------------------------------------------------------------
    # Step 3 — Fetch bars from Binance testnet
    # ------------------------------------------------------------------
    symbol = symbols[0]
    raw_tf = config.trading.timeframe
    if isinstance(raw_tf, str):
        timeframe = Timeframe(raw_tf)
    else:
        timeframe = raw_tf
    ccxt_tf = _CCXT_TIMEFRAMES.get(timeframe, "1h")

    # Use a public ccxt Binance exchange (no API key needed for OHLCV)
    exchange = ccxt.binance({"enableRateLimit": True})

    def _fetch_sync() -> list[list[float | int]]:
        return exchange.fetch_ohlcv(symbol, ccxt_tf, limit=50)  # type: ignore[no-any-return]

    try:
        raw = await asyncio.wait_for(
            asyncio.to_thread(_fetch_sync),
            timeout=30.0,
        )
    except asyncio.TimeoutError:
        print("[SMOKE] FAIL — no bars received from testnet (timeout 30s)")
        await engine.stop()
        return 1
    except Exception as exc:
        print(f"[SMOKE] FAIL — bar fetch error: {exc}")
        await engine.stop()
        return 1

    if not raw:
        print("[SMOKE] FAIL — no bars received from testnet")
        await engine.stop()
        return 1

    bars = [
        _raw_to_ohlcv(
            {
                "timestamp": r[0],
                "open": r[1],
                "high": r[2],
                "low": r[3],
                "close": r[4],
                "volume": r[5],
            },
            symbol,
            timeframe,
        )
        for r in raw
    ]

    # Sanity: verify UTC-awareness
    for i, bar in enumerate(bars):
        if bar.timestamp.tzinfo is None:
            print(f"[SMOKE] FAIL — bar {i} timestamp is not UTC-aware")
            await engine.stop()
            return 1

    print(f"[SMOKE] Fetched {len(bars)} bars for {symbol} ({str(timeframe)})")

    # ------------------------------------------------------------------
    # Step 4 — Run 3 cycles
    # ------------------------------------------------------------------
    for cycle in range(1, 4):
        # Snapshot before
        try:
            pre_snap = await engine._portfolio_tracker.snapshot()
        except Exception as exc:
            print(f"[SMOKE] FAIL — pre-cycle snapshot {cycle} raised: {exc}")
            await engine.stop()
            return 1

        pre_positions = pre_snap.open_position_count
        pre_equity = pre_snap.equity

        # Run pipeline
        try:
            await engine._process_bars(bars)
        except Exception as exc:
            print(f"[SMOKE] FAIL — cycle {cycle} raised: {type(exc).__name__}: {exc}")
            await engine.stop()
            return 1

        # Snapshot after
        try:
            post_snap = await engine._portfolio_tracker.snapshot()
        except Exception as exc:
            print(f"[SMOKE] FAIL — post-cycle snapshot {cycle} raised: {exc}")
            await engine.stop()
            return 1

        post_positions = post_snap.open_position_count
        post_equity = post_snap.equity

        _print_cycle(
            cycle=cycle,
            bars=len(bars),
            symbol=symbol,
            timeframe=timeframe.value,
            prev_positions=pre_positions,
            prev_equity=pre_equity,
            curr_positions=post_positions,
            curr_equity=post_equity,
        )

    # ------------------------------------------------------------------
    # Step 5 — Final snapshot
    # ------------------------------------------------------------------
    final_snap = await engine._portfolio_tracker.snapshot()
    account = AccountSnapshotBuilder.build(final_snap)
    print(f"[SMOKE] Final snapshot — equity={account.equity} open_positions={account.open_position_count}")
    print(f"[SMOKE] Expectancy — win={account.win_count} loss={account.loss_count} expectancy={account.expectancy}")
    print("[SMOKE] PASS — 3 cycles completed cleanly")

    # ------------------------------------------------------------------
    # Step 6 — Cleanup
    # ------------------------------------------------------------------
    await engine.stop()
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    exit_code = 0
    try:
        exit_code = asyncio.run(main())
    except KeyboardInterrupt:
        print("[SMOKE] Interrupted — cleaning up")
        exit_code = 0
    sys.exit(exit_code)