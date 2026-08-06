from __future__ import annotations

"""Shared enumerations for the N1V2 cryptocurrency trading framework.

This module defines the canonical set of string-backed enumerations used
across all layers of the system.  It has zero internal dependencies and
must remain importable in isolation.

Exported enums:
    - Timeframe
    - TradingMode
    - SignalType
    - SignalStrength
    - RegimeLabel
"""

from enum import StrEnum


class Timeframe(StrEnum):
    """Candlestick granularity supported by data providers and strategies."""

    M1 = "1m"   # One-minute candles
    M5 = "5m"   # Five-minute candles
    M15 = "15m" # Fifteen-minute candles
    M30 = "30m" # Thirty-minute candles
    H1 = "1h"   # One-hour candles
    H4 = "4h"   # Four-hour candles
    D1 = "1d"   # Daily candles
    W1 = "1w"   # Weekly candles


class TradingMode(StrEnum):
    """Operational mode of the trading engine."""

    LIVE = "live"         # Real capital on a live exchange
    PAPER = "paper"       # Simulated trading with live market data
    BACKTEST = "backtest" # Historical bar replay without market interaction
    OPTIMIZE = "optimize" # Hyper-parameter optimisation via repeated backtests


class SignalType(StrEnum):
    """Directional bias produced by a strategy."""

    LONG = "long"       # Bullish entry / hold existing long
    SHORT = "short"     # Bearish entry / hold existing short
    NEUTRAL = "neutral" # No directional bias; flatten or hold


class SignalStrength(StrEnum):
    """Confidence tier assigned to a TradingSignal by the strategy layer."""

    STRONG = "strong"     # High-conviction signal; full risk allocation allowed
    MODERATE = "moderate" # Medium-conviction signal; reduced position size
    WEAK = "weak"         # Low-conviction signal; minimal or no allocation


class RegimeLabel(StrEnum):
    """Discrete market regime classification used by the ML subsystem."""

    TRENDING_UP = "trending_up"     # Sustained upward price movement
    TRENDING_DOWN = "trending_down" # Sustained downward price movement
    RANGING = "ranging"             # Sideways, mean-reverting price action
    VOLATILE = "volatile"           # High variance, directional or chop
    UNKNOWN = "unknown"             # Cold-start fallback; reduce size but do not suppress


class OrderStatus(StrEnum):
    """Lifecycle state of a tracked order (authoritative order manager).

    Normal flow: CREATED -> SUBMITTED -> PARTIALLY_FILLED -> FILLED -> CLOSED.
    ``CANCELLED`` and ``REJECTED`` are terminal states that bypass the fill path.
    """

    CREATED = "created"                # Record registered but not yet on the exchange
    SUBMITTED = "submitted"            # Accepted by the exchange, still working
    PARTIALLY_FILLED = "partially_filled"  # Partially filled, still open
    FILLED = "filled"                  # Fully filled
    CLOSED = "closed"                  # Position closed (terminal)
    CANCELLED = "cancelled"            # Canceled before full fill (terminal)
    REJECTED = "rejected"              # Rejected by the exchange (terminal)
