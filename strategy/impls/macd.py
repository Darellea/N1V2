from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from decimal import Decimal

import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.enums import RegimeLabel, SignalStrength, SignalType
from infrastructure.events import EventBus
from infrastructure.exceptions import StrategyError
from infrastructure.signals import TradingSignal
from infrastructure.types import MarketTime, SignalContext, WallClockTime
from strategy.base import BaseStrategy
from strategy.indicators import atr, ema


class MACDStrategy(BaseStrategy):
    """MACD trend-following strategy.

    Generates LONG signals when the MACD line crosses above the signal line and
    SHORT signals when the MACD line crosses below the signal line.
    """

    def __init__(
        self,
        strategy_id: str = "macd",
        config: N1V2Config = None,  # type: ignore[assignment]
        event_bus: EventBus = None,  # type: ignore[assignment]
    ) -> None:
        super().__init__(strategy_id=strategy_id, config=config, event_bus=event_bus)
        cfg = config.strategy.macd
        self._fast_period: int = cfg.fast_period
        self._slow_period: int = cfg.slow_period
        self._signal_period: int = cfg.signal_period
        self._ml_weight: Decimal = cfg.ml_weight
        self._logger = structlog.get_logger()

    # ------------------------------------------------------------------
    # Config validation
    # ------------------------------------------------------------------

    async def validate_config(self) -> None:
        """Validate MACD configuration parameters.

        Raises:
            StrategyError: On any invalid parameter combination.
        """
        if self._fast_period < 1:
            raise StrategyError("fast_period must be >= 1")
        if self._slow_period < 1:
            raise StrategyError("slow_period must be >= 1")
        if self._signal_period < 1:
            raise StrategyError("signal_period must be >= 1")
        if self._fast_period >= self._slow_period:
            raise StrategyError("fast_period must be < slow_period")
        if not (Decimal("0.0") <= self._ml_weight <= Decimal("1.0")):
            raise StrategyError("ml_weight must be in [0.0, 1.0]")
        await self._mark_validated()

    # ------------------------------------------------------------------
    # Signal generation
    # ------------------------------------------------------------------

    async def generate_signals(
        self,
        context: SignalContext,
    ) -> list[TradingSignal]:
        """Produce MACD crossover signals from *context*.

        Returns a list of length 0 or 1.  Never raises.
        """
        try:
            # -- minimum bars guard ------------------------------------------
            min_bars = self._slow_period + self._signal_period
            if len(context.bars) < min_bars:
                return []

            # -- regime check (before indicator computation) -----------------
            regime = context.regime
            regime_penalty = Decimal("1.0")
            if regime in (RegimeLabel.RANGING, RegimeLabel.VOLATILE):
                return []
            if regime == RegimeLabel.UNKNOWN:
                regime_penalty = Decimal("0.5")

            # -- extract price data -------------------------------------------
            highs = [bar.high for bar in context.bars]
            lows = [bar.low for bar in context.bars]
            closes = [bar.close for bar in context.bars]

            # -- compute EMAs for MACD line ----------------------------------
            fast_ema = ema(closes, self._fast_period)
            slow_ema = ema(closes, self._slow_period)

            # -- sentinel checks (on raw EMA values, not differences) --------
            if fast_ema[-1] == Decimal("0") or fast_ema[-2] == Decimal("0"):
                return []
            if slow_ema[-1] == Decimal("0") or slow_ema[-2] == Decimal("0"):
                return []

            # -- compute MACD line -------------------------------------------
            macd_line = [f - s for f, s in zip(fast_ema, slow_ema, strict=False)]

            # -- compute signal line -----------------------------------------
            signal_line = ema(macd_line, self._signal_period)

            # -- compute histogram -------------------------------------------
            histogram = [m - s for m, s in zip(macd_line, signal_line, strict=False)]

            macd_curr = macd_line[-1]
            macd_prev = macd_line[-2]
            sig_curr = signal_line[-1]
            sig_prev = signal_line[-2]

            # -- crossover detection -----------------------------------------
            is_long = macd_curr > sig_curr and macd_prev <= sig_prev
            is_short = macd_curr < sig_curr and macd_prev >= sig_prev

            if not is_long and not is_short:
                return []

            signal_type = SignalType.LONG if is_long else SignalType.SHORT

            # -- ML prediction helpers ---------------------------------------
            ml_pred_dict = context.ml_prediction.to_dict()
            ml_confidence = self._direction_aware_ml_confidence(
                signal_type,
                Decimal(str(context.ml_prediction.confidence)),
            )
            ml_direction = context.ml_prediction.direction

            # -- ML direction contradiction ----------------------------------
            if self._is_ml_contradicting(signal_type, ml_direction, ml_confidence, self._config.risk.ml_contradiction_threshold):
                return []

            # -- technical confidence ----------------------------------------
            hist_value = histogram[-1]
            price = context.bars[-1].close

            if price == Decimal("0"):
                return []

            atr_series = atr(highs, lows, closes, self._slow_period)
            atr_value = atr_series[-1]

            hist_magnitude = abs(hist_value)
            technical_confidence = (
                min(hist_magnitude * Decimal("4") / atr_value, Decimal("1.0"))
                if atr_value > Decimal("0")
                else Decimal("0")
            )

            # Apply regime penalty to technical confidence only
            technical_confidence *= regime_penalty

            # -- blend with ML confidence ------------------------------------
            confidence = (
                technical_confidence * (Decimal("1") - self._ml_weight)
                + ml_confidence * self._ml_weight
            )
            confidence = max(Decimal("0.0"), min(confidence, Decimal("1.0")))

            if confidence == Decimal("0.0"):
                return []

            # -- signal strength ---------------------------------------------
            if confidence < Decimal("0.40"):
                strength = SignalStrength.WEAK
            elif confidence < Decimal("0.70"):
                strength = SignalStrength.MODERATE
            else:
                strength = SignalStrength.STRONG

            # -- build signal ------------------------------------------------
            bar_timestamp = context.bars[-1].timestamp
            current_price = context.bars[-1].close

            idempotency_key = hashlib.sha256(
                f"{self.strategy_id}"
                f"|{context.bars[0].symbol}"
                f"|{signal_type.name}"
                f"|{bar_timestamp.isoformat()}".encode(),
            ).hexdigest()

            signal = TradingSignal(
                symbol=context.bars[0].symbol,
                timeframe=context.bars[0].timeframe,
                signal_type=signal_type,
                strength=strength,
                bar_timestamp=MarketTime(bar_timestamp),
                created_at=WallClockTime(datetime.now(timezone.utc)),
                strategy_id=self.strategy_id,
                idempotency_key=idempotency_key,
                amount=Decimal("1"),
                current_price=current_price,
                metadata={
                    "ml_prediction": ml_pred_dict,
                    "blended_confidence": str(confidence),
                    "indicators": {
                        "macd_line": str(macd_curr),
                        "signal_line": str(sig_curr),
                        "histogram": str(hist_value),
                    },
                },
            )

            return [signal]

        except Exception as exc:  # noqa: BLE001
            self._logger.error("macd_generate_failed", error=str(exc))
            return []