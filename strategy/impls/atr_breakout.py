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
from infrastructure.types import SignalContext
from strategy.base import BaseStrategy
from strategy.indicators import atr


class ATRBreakoutStrategy(BaseStrategy):
    """ATR Breakout strategy.

    Generates LONG signals when the close price breaks above a range high
    extended by ATR, and SHORT signals when the close breaks below a range
    low reduced by ATR.  The range is computed from the *lookback* bars
    immediately before the current bar (current bar excluded).
    """

    def __init__(
        self,
        strategy_id: str = "atr_breakout",
        config: N1V2Config = None,  # type: ignore[assignment]
        event_bus: EventBus = None,  # type: ignore[assignment]
    ) -> None:
        super().__init__(strategy_id=strategy_id, config=config, event_bus=event_bus)
        cfg = config.strategy.atr_breakout
        self._atr_period: int = cfg.atr_period
        self._lookback: int = cfg.lookback
        self._atr_multiplier: Decimal = cfg.atr_multiplier
        self._ml_weight: Decimal = cfg.ml_weight
        self._logger = structlog.get_logger()

    # ------------------------------------------------------------------
    # Config validation
    # ------------------------------------------------------------------

    async def validate_config(self) -> None:
        """Validate ATR Breakout configuration parameters.

        Raises:
            StrategyError: On any invalid parameter combination.
        """
        if self._atr_period < 1:
            raise StrategyError("atr_period must be >= 1")
        if self._lookback < self._atr_period:
            raise StrategyError("lookback must be >= atr_period")
        if self._atr_multiplier <= Decimal("0"):
            raise StrategyError("atr_multiplier must be > 0")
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
        """Produce ATR Breakout signals from *context*.

        Returns a list of length 0 or 1.  Never raises.
        """
        try:
            # -- minimum bars guard ------------------------------------------
            if len(context.bars) < self._atr_period + self._lookback + 1:
                return []

            # -- regime check (before indicator computation) -----------------
            regime = context.regime
            regime_penalty = Decimal("1.0")
            if regime == RegimeLabel.RANGING:
                return []
            if regime == RegimeLabel.UNKNOWN:
                regime_penalty = Decimal("0.5")

            # -- extract high / low / close ----------------------------------
            highs = [bar.high for bar in context.bars]
            lows = [bar.low for bar in context.bars]
            closes = [bar.close for bar in context.bars]

            # -- compute ATR -------------------------------------------------
            atr_series = atr(highs, lows, closes, self._atr_period)
            atr_value = atr_series[-1]

            # -- sentinel check for ATR --------------------------------------
            if atr_value == Decimal("0"):
                return []

            # -- compute range (excludes current bar) ------------------------
            # Slice of exactly *lookback* bars immediately before the current bar
            range_window = closes[-(self._lookback + 1) : -1]
            range_high = max(range_window)
            range_low = min(range_window)

            upper_threshold = range_high + atr_value * self._atr_multiplier
            lower_threshold = range_low - atr_value * self._atr_multiplier

            current_close = closes[-1]

            # -- sentinel checks for range values ----------------------------
            if range_high == Decimal("0") or range_low == Decimal("0"):
                return []

            # -- breakout detection ------------------------------------------
            is_long = current_close > upper_threshold
            is_short = current_close < lower_threshold

            if not is_long and not is_short:
                return []

            signal_type = SignalType.LONG if is_long else SignalType.SHORT

            # -- ML prediction helpers ---------------------------------------
            ml_pred_dict = context.ml_prediction.to_dict()
            ml_confidence = Decimal(str(context.ml_prediction.confidence))
            ml_direction = context.ml_prediction.direction

            # -- ML direction contradiction ----------------------------------
            if (
                signal_type == SignalType.LONG
                and ml_direction == -1
                and ml_confidence > Decimal("0.7")
            ):
                return []
            if (
                signal_type == SignalType.SHORT
                and ml_direction == 1
                and ml_confidence > Decimal("0.7")
            ):
                return []

            # -- technical confidence ----------------------------------------
            if signal_type == SignalType.LONG:
                excess = current_close - upper_threshold
            else:
                excess = lower_threshold - current_close
            excess = max(excess, Decimal("0"))

            technical_confidence = (
                min(excess / atr_value, Decimal("1.0"))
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
            current_price = current_close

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
                bar_timestamp=bar_timestamp,
                created_at=datetime.now(timezone.utc),
                strategy_id=self.strategy_id,
                idempotency_key=idempotency_key,
                amount=Decimal("1"),
                current_price=current_price,
                metadata={
                    "ml_prediction": ml_pred_dict,
                    "indicators": {
                        "atr": str(atr_value),
                        "range_high": str(range_high),
                        "range_low": str(range_low),
                        "upper_threshold": str(upper_threshold),
                        "lower_threshold": str(lower_threshold),
                    },
                },
            )

            return [signal]

        except Exception as exc:  # noqa: BLE001
            self._logger.error("atr_breakout_generate_failed", error=str(exc))
            return []