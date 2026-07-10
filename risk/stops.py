from __future__ import annotations

from abc import ABC, abstractmethod
from decimal import Decimal

from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType
from infrastructure.exceptions import RiskCalculationError
from infrastructure.signals import TradingSignal
from infrastructure.types import OHLCV, StopLevels

logger = __import__("structlog").get_logger()


def _compute_atr(bars: list[OHLCV], period: int = 14) -> Decimal:
    """Compute Average True Range over a list of OHLCV bars using Decimal."""
    if len(bars) < period + 1:
        raise RiskCalculationError(
            f"ATR requires at least {period + 1} bars, got {len(bars)}",
        )

    true_ranges: list[Decimal] = []
    for i in range(1, len(bars)):
        high = bars[i].high
        low = bars[i].low
        prev_close = bars[i - 1].close
        tr = max(
            high - low,
            abs(high - prev_close),
            abs(low - prev_close),
        )
        true_ranges.append(tr)

    # Seed with SMA of first `period` true ranges, then Wilder smoothing
    atr = sum(true_ranges[:period]) / Decimal(str(period))
    for tr in true_ranges[period:]:
        atr = (atr * Decimal(str(period - 1)) + tr) / Decimal(str(period))
    return atr


class BaseStopCalculator(ABC):
    """Abstract base for all stop-level calculators."""

    def __init__(self, config: N1V2Config) -> None:
        self._config = config

    @abstractmethod
    async def calculate(
        self,
        signal: TradingSignal,
        bars: list[OHLCV],
    ) -> StopLevels:
        """Return stop-loss / take-profit / trailing-stop levels."""
        ...


class ATRStopCalculator(BaseStopCalculator):
    """ATR-based stop calculator.

    stop_loss = entry ± (ATR × atr_multiplier)
    take_profit = entry ± (ATR × atr_multiplier × rr_ratio)
    """

    async def calculate(
        self,
        signal: TradingSignal,
        bars: list[OHLCV],
    ) -> StopLevels:
        if len(bars) < 15:  # need at least 15 bars for ATR(14)
            raise RiskCalculationError(
                f"ATRStopCalculator requires at least 15 bars, got {len(bars)}",
            )

        entry = signal.current_price
        atr = _compute_atr(bars, period=14)

        # ATR floor: prevent zero risk distance on early / low-volatility bars
        if atr <= Decimal("0"):
            atr_floor = entry * Decimal("0.005")
            logger.warning(
                "atr_floor_applied",
                symbol=signal.symbol,
                atr_raw=str(atr),
                atr_floor=str(atr_floor),
                entry_price=str(entry),
            )
            atr = atr_floor

        multiplier = self._config.risk.atr_multiplier
        # Fix 10: use min_reward_risk_ratio (the single source of truth) instead of
        # reward_risk_ratio, which was a dead field never populated by config JSON.
        # risk/manager.py already reads min_reward_risk_ratio — this unifies both
        # consumers on the same field.  The JSON key "min_reward_risk_ratio" in
        # default.json now correctly controls both signal-RR gating (manager.py)
        # and take-profit distance (stops.py).
        rr_ratio = self._config.risk.min_reward_risk_ratio

        is_long = signal.signal_type == SignalType.LONG
        is_short = signal.signal_type == SignalType.SHORT

        if is_long:
            stop_loss = entry - (atr * multiplier)
            take_profit = entry + (atr * multiplier * rr_ratio)
        elif is_short:
            stop_loss = entry + (atr * multiplier)
            take_profit = entry - (atr * multiplier * rr_ratio)
        else:
            stop_loss = entry * (Decimal("1") - Decimal("0.02"))
            take_profit = entry * (Decimal("1") + Decimal("0.02"))

        # Enforce minimum stop distance
        min_dist = self._config.risk.min_stop_distance_pct
        if is_long:
            min_stop = entry * (Decimal("1") - min_dist)
            if stop_loss > min_stop:
                logger.warning(
                    "stop_clamped_to_minimum",
                    symbol=signal.symbol,
                    entry=str(entry),
                    original_stop=str(stop_loss),
                    clamped_stop=str(min_stop),
                )
                stop_loss = min_stop
        elif is_short:
            max_stop = entry * (Decimal("1") + min_dist)
            if stop_loss < max_stop:
                logger.warning(
                    "stop_clamped_to_minimum",
                    symbol=signal.symbol,
                    entry=str(entry),
                    original_stop=str(stop_loss),
                    clamped_stop=str(max_stop),
                )
                stop_loss = max_stop

        fraction = self._config.risk.partial_take_profit_fraction
        partial_take_profit = (
            entry + (take_profit - entry) * fraction
            if is_long or is_short
            else None
        )

        return StopLevels(
            stop_loss=max(stop_loss, Decimal("0.00000001")),
            take_profit=max(take_profit, Decimal("0.00000001")),
            partial_take_profit=partial_take_profit,
        )


class FixedPctStopCalculator(BaseStopCalculator):
    """Fixed-percentage stop calculator.

    stop_loss = entry × (1 ± stop_pct)
    take_profit = entry × (1 ± stop_pct × rr_ratio)
    """

    async def calculate(
        self,
        signal: TradingSignal,
        bars: list[OHLCV],
    ) -> StopLevels:
        entry = signal.current_price
        stop_pct = self._config.risk.fixed_stop_pct
        rr_ratio = self._config.risk.min_reward_risk_ratio

        is_long = signal.signal_type == SignalType.LONG
        is_short = signal.signal_type == SignalType.SHORT

        if is_long:
            stop_loss = entry * (Decimal("1") - stop_pct)
            take_profit = entry * (Decimal("1") + stop_pct * rr_ratio)
        elif is_short:
            stop_loss = entry * (Decimal("1") + stop_pct)
            take_profit = entry * (Decimal("1") - stop_pct * rr_ratio)
        else:
            stop_loss = entry * (Decimal("1") - stop_pct)
            take_profit = entry * (Decimal("1") + stop_pct)

        fraction = self._config.risk.partial_take_profit_fraction
        partial_take_profit = (
            entry + (take_profit - entry) * fraction
            if is_long or is_short
            else None
        )

        return StopLevels(
            stop_loss=max(stop_loss, Decimal("0.00000001")),
            take_profit=max(take_profit, Decimal("0.00000001")),
            partial_take_profit=partial_take_profit,
        )


class TrailingStopCalculator(BaseStopCalculator):
    """Trailing stop calculator based on ATR.

    Identical to ATRStopCalculator for initial levels, but also sets
    ``trailing_distance`` so the execution layer can trail the stop.
    """

    async def calculate(
        self,
        signal: TradingSignal,
        bars: list[OHLCV],
    ) -> StopLevels:
        if len(bars) < 15:
            raise RiskCalculationError(
                f"TrailingStopCalculator requires at least 15 bars, got {len(bars)}",
            )

        entry = signal.current_price
        atr = _compute_atr(bars, period=14)
        multiplier = self._config.risk.atr_multiplier
        rr_ratio = self._config.risk.min_reward_risk_ratio

        trailing_distance = atr * multiplier

        is_long = signal.signal_type == SignalType.LONG
        is_short = signal.signal_type == SignalType.SHORT

        if is_long:
            stop_loss = entry - trailing_distance
            take_profit = entry + (atr * multiplier * rr_ratio)
        elif is_short:
            stop_loss = entry + trailing_distance
            take_profit = entry - (atr * multiplier * rr_ratio)
        else:
            stop_loss = entry * (Decimal("1") - Decimal("0.02"))
            take_profit = entry * (Decimal("1") + Decimal("0.02"))

        # Enforce minimum stop distance
        min_dist = self._config.risk.min_stop_distance_pct
        if is_long:
            min_stop = entry * (Decimal("1") - min_dist)
            if stop_loss > min_stop:
                logger.warning(
                    "stop_clamped_to_minimum",
                    symbol=signal.symbol,
                    entry=str(entry),
                    original_stop=str(stop_loss),
                    clamped_stop=str(min_stop),
                )
                stop_loss = min_stop
        elif is_short:
            max_stop = entry * (Decimal("1") + min_dist)
            if stop_loss < max_stop:
                logger.warning(
                    "stop_clamped_to_minimum",
                    symbol=signal.symbol,
                    entry=str(entry),
                    original_stop=str(stop_loss),
                    clamped_stop=str(max_stop),
                )
                stop_loss = max_stop

        fraction = self._config.risk.partial_take_profit_fraction
        partial_take_profit = (
            entry + (take_profit - entry) * fraction
            if is_long or is_short
            else None
        )

        return StopLevels(
            stop_loss=max(stop_loss, Decimal("0.00000001")),
            take_profit=max(take_profit, Decimal("0.00000001")),
            trailing_stop=trailing_distance,
            partial_take_profit=partial_take_profit,
        )
