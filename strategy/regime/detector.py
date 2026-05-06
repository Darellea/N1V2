from __future__ import annotations

import asyncio
from decimal import Decimal

import structlog

from infrastructure.enums import RegimeLabel
from infrastructure.exceptions import StrategyRegimeError
from infrastructure.types import OHLCV

logger = structlog.get_logger(__name__)


class RuleBasedRegimeDetector:
    """Pure-Python rule-based market regime detector.

    Uses SMA crossovers and ATR thresholds — no ML, no pandas/numpy.
    All arithmetic is performed in ``Decimal``.
    """

    def __init__(
        self,
        lookback: int = 50,
        fast_period: int = 20,
        slow_period: int = 50,
        atr_period: int = 14,
        volatility_threshold: Decimal = Decimal("0.03"),
    ) -> None:
        if lookback < 1:
            raise StrategyRegimeError("lookback must be >= 1")
        if fast_period < 1:
            raise StrategyRegimeError("fast_period must be >= 1")
        if slow_period < 1:
            raise StrategyRegimeError("slow_period must be >= 1")
        if atr_period < 1:
            raise StrategyRegimeError("atr_period must be >= 1")
        if volatility_threshold <= Decimal("0"):
            raise StrategyRegimeError("volatility_threshold must be > 0")

        self._lookback = lookback
        self._fast_period = fast_period
        self._slow_period = slow_period
        self._atr_period = atr_period
        self._volatility_threshold = volatility_threshold

    async def detect(self, bars: list[OHLCV]) -> RegimeLabel:
        """Classify the market regime from the most recent *bars*.

        Indicator computation is CPU-bound and is offloaded to a thread
        pool via ``asyncio.to_thread()``.
        """
        if len(bars) < self._slow_period:
            return RegimeLabel.UNKNOWN

        # Take only the last ``lookback`` bars
        window = bars[-self._lookback:]
        if len(window) < self._slow_period:
            return RegimeLabel.UNKNOWN

        # Offload indicator math to a thread
        label = await asyncio.to_thread(self._compute_regime, window)
        return label

    # -- synchronous indicator math (runs inside to_thread) ------------------

    def _compute_regime(self, window: list[OHLCV]) -> RegimeLabel:
        """Compute SMA crossover and ATR, then classify.

        This is the pure-Python synchronous entry point for
        ``asyncio.to_thread``.  All Decimal arithmetic, no numpy/pandas.
        """
        closes = [bar.close for bar in window]

        fast_sma = _simple_moving_average(closes, self._fast_period)
        slow_sma = _simple_moving_average(closes, self._slow_period)
        atr_val = _average_true_range(window, self._atr_period)

        # Latest close for ratio computations
        latest_close = window[-1].close

        # Volatility gate
        if latest_close > Decimal("0") and atr_val / latest_close > self._volatility_threshold:
            return RegimeLabel.VOLATILE

        # Trend classification
        if fast_sma > slow_sma:
            return RegimeLabel.TRENDING_UP
        if fast_sma < slow_sma:
            return RegimeLabel.TRENDING_DOWN

        return RegimeLabel.RANGING


# ---------------------------------------------------------------------------
# Pure-Python helper functions (no numpy/pandas, all Decimal)
# ---------------------------------------------------------------------------


def _simple_moving_average(values: list[Decimal], period: int) -> Decimal:
    """Return the SMA over the last *period* elements of *values*.

    Raises ``StrategyRegimeError`` if there are not enough values.
    """
    if len(values) < period:
        raise StrategyRegimeError(
            f"not enough values for SMA({period}): got {len(values)}"
        )
    tail = values[-period:]
    total = sum(tail, Decimal("0"))
    return total / Decimal(str(period))


def _average_true_range(bars: list[OHLCV], period: int) -> Decimal:
    """Return the ATR over the last *period* bars.

    True Range for bar *i* (0-indexed) is defined as::

        max(high_i - low_i, abs(high_i - close_{i-1}), abs(low_i - close_{i-1}))

    The ATR is the simple average of the last ``period`` true ranges.
    """
    if len(bars) < period + 1:
        raise StrategyRegimeError(
            f"not enough bars for ATR({period}): need at least {period + 1}, got {len(bars)}"
        )

    true_ranges: list[Decimal] = []
    for i in range(len(bars) - period, len(bars)):
        if i == 0:
            # First bar in the series — just use high - low
            tr = bars[i].high - bars[i].low
        else:
            h = bars[i].high
            lv = bars[i].low
            prev_close = bars[i - 1].close
            tr = max(
                h - lv,
                (h - prev_close) if h > prev_close else (prev_close - h),
                (lv - prev_close) if lv > prev_close else (prev_close - lv),
            )
        true_ranges.append(tr)

    return sum(true_ranges, Decimal("0")) / Decimal(str(period))