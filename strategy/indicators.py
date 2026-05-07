from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal


# ---------------------------------------------------------------------------
# Trend / Smoothing
# ---------------------------------------------------------------------------


def ema(values: Sequence[Decimal], period: int) -> list[Decimal]:
    """Exponential Moving Average.

    Multiplier: ``k = 2 / (period + 1)``.  First EMA value is seeded with
    the SMA of the first *period* values.

    Returns ``Decimal("0")`` for indices ``0`` … ``period - 2``.
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    n = len(values)
    result = [Decimal("0")] * n
    if n < period:
        return result
    if period == 1:
        return [v for v in values]  # copy — no sentinel

    # Seed: SMA of first `period` values
    seed = sum(values[:period], Decimal("0")) / Decimal(period)
    k = Decimal("2") / (Decimal(period) + Decimal("1"))
    result[period - 1] = seed
    for i in range(period, n):
        result[i] = values[i] * k + result[i - 1] * (Decimal("1") - k)
    return result


def sma(values: Sequence[Decimal], period: int) -> list[Decimal]:
    """Simple Moving Average.

    Returns ``Decimal("0")`` for indices ``0`` … ``period - 2``.
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    n = len(values)
    result = [Decimal("0")] * n
    if n < period:
        return result
    if period == 1:
        return [v for v in values]

    running = sum(values[:period], Decimal("0"))
    result[period - 1] = running / Decimal(period)
    for i in range(period, n):
        running = running - values[i - period] + values[i]
        result[i] = running / Decimal(period)
    return result


# ---------------------------------------------------------------------------
# Volatility
# ---------------------------------------------------------------------------


def std_dev(values: Sequence[Decimal], period: int) -> list[Decimal]:
    """Population standard deviation over a rolling window.

    Uses ``Decimal.sqrt()`` internally — never ``float`` or ``math.sqrt``.
    Returns ``Decimal("0")`` for indices ``0`` … ``period - 2``.
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    n = len(values)
    result = [Decimal("0")] * n
    if n < period:
        return result
    if period == 1:
        # std of a single value is 0 — all values already 0
        return result

    for i in range(period - 1, n):
        window = values[i - period + 1 : i + 1]
        mean = sum(window, Decimal("0")) / Decimal(period)
        variance = sum((x - mean) ** 2 for x in window) / Decimal(period)
        result[i] = variance.sqrt()
    return result


# ---------------------------------------------------------------------------
# Momentum / Oscillator
# ---------------------------------------------------------------------------


def rsi(values: Sequence[Decimal], period: int) -> list[Decimal]:
    """Relative Strength Index with Wilder smoothing.

    Step 1 — per-bar gain / loss.
    Step 2 — seed ``avg_gain`` and ``avg_loss`` with SMA of first ``period``
             differences.
    Step 3 — Wilder smooth thereafter.
    Step 4 — ``RS = avg_gain / avg_loss``; if ``avg_loss == 0``, RSI = 100.

    Returns ``Decimal("0")`` for indices ``0`` … ``period - 1``
    (needs ``period + 1`` bars for the first value).
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    n = len(values)
    result = [Decimal("0")] * n
    if n < period + 1:
        return result

    # --- gains / losses ----------------------------------------------------
    gains: list[Decimal] = []
    losses: list[Decimal] = []
    for i in range(1, n):
        diff = values[i] - values[i - 1]
        if diff > 0:
            gains.append(diff)
            losses.append(Decimal("0"))
        else:
            gains.append(Decimal("0"))
            losses.append(-diff)

    # --- seed ---------------------------------------------------------------
    avg_gain = sum(gains[:period], Decimal("0")) / Decimal(period)
    avg_loss = sum(losses[:period], Decimal("0")) / Decimal(period)

    def _calc_rsi(ag: Decimal, al: Decimal) -> Decimal:
        if al == Decimal("0"):
            return Decimal("100")
        rs = ag / al
        return Decimal("100") - (Decimal("100") / (Decimal("1") + rs))

    result[period] = _calc_rsi(avg_gain, avg_loss)

    # --- Wilder smooth ------------------------------------------------------
    for i in range(period + 1, n):
        avg_gain = (avg_gain * (Decimal(period) - Decimal("1")) + gains[i - 1]) / Decimal(period)
        avg_loss = (avg_loss * (Decimal(period) - Decimal("1")) + losses[i - 1]) / Decimal(period)
        result[i] = _calc_rsi(avg_gain, avg_loss)

    return result


# ---------------------------------------------------------------------------
# Volume-based
# ---------------------------------------------------------------------------


def obv(close: Sequence[Decimal], volume: Sequence[Decimal]) -> list[Decimal]:
    """On-Balance Volume.

    ``OBV[0] = 0``.
    ``OBV[i] = OBV[i-1] + volume[i]`` when ``close[i] > close[i-1]``,
    ``OBV[i] = OBV[i-1] - volume[i]`` when ``close[i] < close[i-1]``,
    ``OBV[i] = OBV[i-1]`` otherwise.

    Never returns sentinel values — always computes from bar 0.
    """
    n = len(close)
    if len(volume) != n:
        raise ValueError("close and volume must have the same length")

    if n == 0:
        return []

    result = [Decimal("0")] * n
    result[0] = Decimal("0")
    for i in range(1, n):
        if close[i] > close[i - 1]:
            result[i] = result[i - 1] + volume[i]
        elif close[i] < close[i - 1]:
            result[i] = result[i - 1] - volume[i]
        else:
            result[i] = result[i - 1]
    return result


def vwap(
    high: Sequence[Decimal],
    low: Sequence[Decimal],
    close: Sequence[Decimal],
    volume: Sequence[Decimal],
    period: int,
) -> list[Decimal]:
    """Rolling Volume-Weighted Average Price.

    ``typical_price = (high + low + close) / 3``.
    Zero-volume guard: if rolling volume sum is 0, falls back to
    ``typical_price[i]``.

    Returns ``Decimal("0")`` for indices ``0`` … ``period - 2``.
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    n = len(high)
    if len(low) != n or len(close) != n or len(volume) != n:
        raise ValueError("all input sequences must have the same length")

    result = [Decimal("0")] * n
    if n < period:
        return result

    # Pre-compute typical prices
    tp = [(high[i] + low[i] + close[i]) / Decimal("3") for i in range(n)]

    for i in range(period - 1, n):
        window_vol = sum(volume[i - period + 1 : i + 1], Decimal("0"))
        if window_vol == Decimal("0"):
            result[i] = tp[i]
        else:
            pv_sum = sum(
                tp[j] * volume[j] for j in range(i - period + 1, i + 1)
            )
            result[i] = pv_sum / window_vol
    return result


# ---------------------------------------------------------------------------
# ATR (Average True Range)
# ---------------------------------------------------------------------------


def atr(
    high: Sequence[Decimal],
    low: Sequence[Decimal],
    close: Sequence[Decimal],
    period: int,
) -> list[Decimal]:
    """Average True Range with Wilder smoothing.

    ``true_range[i] = max(high[i]-low[i], |high[i]-close[i-1]|, |low[i]-close[i-1]|)``.
    ``true_range[0] = high[0] - low[0]``.
    Seed: SMA of first ``period`` TR values.
    Wilder smooth thereafter.

    Returns ``Decimal("0")`` for indices ``0`` … ``period - 2``.
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    n = len(high)
    if len(low) != n or len(close) != n:
        raise ValueError("all input sequences must have the same length")

    result = [Decimal("0")] * n
    if n < period:
        return result

    # True Range
    tr: list[Decimal] = [Decimal("0")] * n
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )

    # Seed
    atr_val = sum(tr[:period], Decimal("0")) / Decimal(period)
    result[period - 1] = atr_val

    # Wilder smooth
    for i in range(period, n):
        atr_val = (atr_val * (Decimal(period) - Decimal("1")) + tr[i]) / Decimal(period)
        result[i] = atr_val

    return result


# ---------------------------------------------------------------------------
# Rolling window helpers
# ---------------------------------------------------------------------------


def rolling_max(values: Sequence[Decimal], period: int) -> list[Decimal]:
    """Rolling maximum over *period* bars.

    Returns ``Decimal("0")`` for indices ``0`` … ``period - 2``.
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    n = len(values)
    result = [Decimal("0")] * n
    if n < period:
        return result

    for i in range(period - 1, n):
        result[i] = max(values[i - period + 1 : i + 1])
    return result


def rolling_min(values: Sequence[Decimal], period: int) -> list[Decimal]:
    """Rolling minimum over *period* bars.

    Returns ``Decimal("0")`` for indices ``0`` … ``period - 2``.
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    n = len(values)
    result = [Decimal("0")] * n
    if n < period:
        return result

    for i in range(period - 1, n):
        result[i] = min(values[i - period + 1 : i + 1])
    return result