from __future__ import annotations

"""Feature engineering module for computing technical indicators as ML features.

All intermediate arithmetic uses ``float`` (numpy).  ``Decimal`` OHLCV values
are converted to ``float`` at the entry boundary only.
"""

import numpy as np

from infrastructure.types import OHLCV
from ml.interfaces import FeatureEngineerProtocol
from infrastructure.exceptions import MLError


class FeatureEngineer(FeatureEngineerProtocol):
    """Computes 21 technical-indicator features per OHLCV bar.

    Features are computed per bar using only data up to and including that bar
    (no lookahead).  Bars with insufficient history are filled with ``0.0``.
    """

    def __init__(self) -> None:
        super().__init__()
        self._cache_key: tuple | None = None
        self._cache_value: np.ndarray | None = None

    feature_names: list[str] = [
        "SMA_20", "SMA_50",
        "EMA_12", "EMA_26",
        "MACD_line", "MACD_signal",
        "RSI_14",
        "BB_upper", "BB_middle", "BB_lower", "BB_bandwidth", "BB_pct_B",
        "ATR_14",
        "Stoch_K", "Stoch_D",
        "ADX_14",
        "OBV",
        "VWAP",
        "volume_ratio",
        "log_return",
        "realized_volatility",
    ]

    def compute(self, bars: list[OHLCV]) -> np.ndarray:
        """Compute feature matrix.

        Args:
            bars: OHLCV bars sorted chronologically (ascending).

        Returns:
            ``float32`` array of shape ``(len(bars), 21)``.

        Raises:
            MLError: If ``len(bars) < 2``.
        """
        if len(bars) < 2:
            raise MLError(
                "FeatureEngineer.compute requires at least 2 bars",
                retryable=False,
            )

        # Single-slot rolling cache: same (symbol, last_bar_timestamp, buffer_length) = cache hit
        cache_key = (bars[-1].symbol, bars[-1].timestamp, len(bars))
        if self._cache_key == cache_key and self._cache_value is not None:
            return self._cache_value.copy()

        # Convert OHLCV to float arrays
        close = np.array([float(b.close) for b in bars], dtype=np.float64)
        high = np.array([float(b.high) for b in bars], dtype=np.float64)
        low = np.array([float(b.low) for b in bars], dtype=np.float64)
        volume = np.array([float(b.volume) for b in bars], dtype=np.float64)
        n = len(bars)

        out = np.zeros((n, 21), dtype=np.float32)

        # --- Helper: SMA ---
        def _sma(arr: np.ndarray, period: int) -> np.ndarray:
            result = np.zeros_like(arr)
            cumsum = np.cumsum(arr)
            result[:period] = 0.0
            result[period - 1] = cumsum[period - 1] / period
            result[period:] = (cumsum[period:] - cumsum[:-period]) / period
            return result

        # --- Helper: EMA ---
        def _ema(arr: np.ndarray, period: int) -> np.ndarray:
            alpha = 2.0 / (period + 1)
            result = np.zeros_like(arr)
            result[0] = arr[0]
            for i in range(1, n):
                result[i] = alpha * arr[i] + (1 - alpha) * result[i - 1]
            return result

        # SMA(20), SMA(50)
        sma20 = _sma(close, 20)
        sma50 = _sma(close, 50)
        out[:, 0] = sma20
        out[:, 1] = sma50

        # EMA(12), EMA(26) — zero-fill insufficient-history bars
        ema12 = _ema(close, 12)
        ema26 = _ema(close, 26)
        ema12[:11] = 0.0  # first 11 bars insufficient for period 12
        ema26[:25] = 0.0  # first 25 bars insufficient for period 26
        out[:, 2] = ema12
        out[:, 3] = ema26

        # MACD line, MACD signal — zero-fill until both EMAs + MACD signal period converge
        macd_line = ema12 - ema26
        macd_signal = _ema(macd_line, 9)
        macd_line[:25] = 0.0  # zero until both EMAs are valid
        macd_signal[:33] = 0.0  # zero until MACD line (25) + signal period (9)
        out[:, 4] = macd_line
        out[:, 5] = macd_signal

        # RSI(14)
        delta = np.diff(close, prepend=close[0])
        gain = np.where(delta > 0, delta, 0.0)
        loss = np.where(delta < 0, -delta, 0.0)
        avg_gain = _ema(gain, 14)
        avg_loss = _ema(loss, 14)
        avg_gain[:13] = 0.0  # insufficient history for period 14
        avg_loss[:13] = 0.0
        rs = np.divide(avg_gain, avg_loss, out=np.full(n, 50.0, dtype=np.float64), where=avg_loss != 0)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        out[:, 6] = rsi

        # Bollinger Bands(20)
        bb_middle = sma20
        bb_std = np.zeros(n, dtype=np.float64)
        for i in range(19, n):
            bb_std[i] = np.std(close[i - 19 : i + 1], ddof=0)
        bb_upper = bb_middle + 2.0 * bb_std
        bb_lower = bb_middle - 2.0 * bb_std
        bb_bandwidth = np.divide(
            bb_upper - bb_lower,
            bb_middle,
            out=np.zeros(n, dtype=np.float64),
            where=bb_middle != 0,
        )
        bb_pct_b = np.divide(
            close - bb_lower,
            bb_upper - bb_lower,
            out=np.full(n, 0.5, dtype=np.float64),
            where=(bb_upper - bb_lower) != 0,
        )
        out[:, 7] = bb_upper
        out[:, 8] = bb_middle
        out[:, 9] = bb_lower
        out[:, 10] = bb_bandwidth
        out[:, 11] = bb_pct_b

        # ATR(14) — zero-fill insufficient-history bars
        tr = np.maximum(
            high - low,
            np.maximum(
                np.abs(high - np.roll(close, 1)),
                np.abs(low - np.roll(close, 1)),
            ),
        )
        tr[0] = high[0] - low[0]
        atr = _ema(tr, 14)
        atr[:13] = 0.0  # first 13 bars insufficient for period 14
        out[:, 12] = atr

        # Stochastic(14): %K, %D
        stoch_high = np.zeros(n, dtype=np.float64)
        stoch_low = np.zeros(n, dtype=np.float64)
        for i in range(13, n):
            stoch_high[i] = np.max(high[i - 13 : i + 1])
            stoch_low[i] = np.min(low[i - 13 : i + 1])
        stoch_k = np.divide(
            close - stoch_low,
            stoch_high - stoch_low,
            out=np.zeros(n, dtype=np.float64),
            where=(stoch_high - stoch_low) != 0,
        )
        stoch_d = _ema(stoch_k, 3)
        out[:, 13] = stoch_k
        out[:, 14] = stoch_d

        # ADX(14)
        up_move = high - np.roll(high, 1)
        down_move = np.roll(low, 1) - low
        up_move[0] = 0.0
        down_move[0] = 0.0
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
        tr_smooth = _ema(tr, 14)
        plus_di = 100.0 * _ema(plus_dm, 14) / np.where(tr_smooth != 0, tr_smooth, 1.0)
        minus_di = 100.0 * _ema(minus_dm, 14) / np.where(tr_smooth != 0, tr_smooth, 1.0)
        dx = 100.0 * np.abs(plus_di - minus_di) / np.where(plus_di + minus_di != 0, plus_di + minus_di, 1.0)
        adx = _ema(dx, 14)
        out[:, 15] = adx

        # OBV (On-Balance Volume)
        obv = np.zeros(n, dtype=np.float64)
        price_diff = np.diff(close, prepend=close[0])
        for i in range(1, n):
            if price_diff[i] > 0:
                obv[i] = obv[i - 1] + volume[i]
            elif price_diff[i] < 0:
                obv[i] = obv[i - 1] - volume[i]
            else:
                obv[i] = obv[i - 1]
        out[:, 16] = obv

        # VWAP (rolling 24-bar)
        vwap = np.zeros(n, dtype=np.float64)
        typical_price = (high + low + close) / 3.0
        for i in range(n):
            window_start = max(0, i - 23)
            tpv = typical_price[window_start : i + 1] * volume[window_start : i + 1]
            vol_sum = np.sum(volume[window_start : i + 1])
            vwap[i] = np.sum(tpv) / vol_sum if vol_sum != 0 else 0.0
        out[:, 17] = vwap

        # Volume ratio: volume / SMA(20) of volume
        vol_sma20 = _sma(volume, 20)
        vol_ratio = np.divide(
            volume,
            vol_sma20,
            out=np.zeros(n, dtype=np.float64),
            where=vol_sma20 != 0,
        )
        out[:, 18] = vol_ratio

        # Log returns
        log_return = np.zeros(n, dtype=np.float64)
        log_return[1:] = np.log(close[1:] / close[:-1])
        out[:, 19] = log_return

        # Realized volatility: 14-period rolling std of log returns
        realized_vol = np.zeros(n, dtype=np.float64)
        for i in range(13, n):
            realized_vol[i] = np.std(log_return[i - 13 : i + 1], ddof=0)
        out[:, 20] = realized_vol

        result = out.astype(np.float32)
        self._cache_key = cache_key
        self._cache_value = result
        return result
