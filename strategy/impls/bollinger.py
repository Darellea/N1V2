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
from strategy.indicators import sma, std_dev


class BollingerStrategy(BaseStrategy):
    """Bollinger Bands mean-reversion strategy.

    Generates LONG signals when price crosses back above the lower band and
    SHORT signals when price crosses back below the upper band.
    """

    def __init__(
        self,
        strategy_id: str = "bollinger",
        config: N1V2Config = None,  # type: ignore[assignment]
        event_bus: EventBus = None,  # type: ignore[assignment]
    ) -> None:
        super().__init__(strategy_id=strategy_id, config=config, event_bus=event_bus)
        cfg = config.strategy.bollinger
        self._period: int = cfg.period
        self._num_std: Decimal = cfg.num_std
        self._ml_weight: Decimal = cfg.ml_weight
        self._logger = structlog.get_logger()

    # ------------------------------------------------------------------
    # Config validation
    # ------------------------------------------------------------------

    async def validate_config(self) -> None:
        """Validate Bollinger Bands configuration parameters.

        Raises:
            StrategyError: On any invalid parameter combination.
        """
        if self._period < 1:
            raise StrategyError("period must be >= 1")
        if not (self._num_std > Decimal("0")):
            raise StrategyError("num_std must be > 0")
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
        """Produce Bollinger Bands mean-reversion signals from *context*.

        Returns a list of length 0 or 1.  Never raises.
        """
        try:
            # -- minimum bars guard ------------------------------------------
            if len(context.bars) < self._period + 1:
                return []

            # -- regime check (before indicator computation) -----------------
            regime = context.regime
            regime_penalty = Decimal("1.0")
            if regime in (RegimeLabel.TRENDING_UP, RegimeLabel.TRENDING_DOWN, RegimeLabel.VOLATILE):
                return []
            if regime == RegimeLabel.UNKNOWN:
                regime_penalty = Decimal("0.5")

            # -- extract close prices ----------------------------------------
            closes = [bar.close for bar in context.bars]

            # -- compute Bollinger Bands -------------------------------------
            middle_series = sma(closes, self._period)
            std_series = std_dev(closes, self._period)

            middle_curr = middle_series[-1]
            middle_prev = middle_series[-2]
            std_curr = std_series[-1]
            std_prev = std_series[-2]

            upper_curr = middle_curr + (std_curr * self._num_std)
            upper_prev = middle_prev + (std_prev * self._num_std)
            lower_curr = middle_curr - (std_curr * self._num_std)
            lower_prev = middle_prev - (std_prev * self._num_std)

            # -- sentinel checks ---------------------------------------------
            if middle_curr == Decimal("0") or middle_prev == Decimal("0"):
                return []
            if upper_curr == Decimal("0") or lower_curr == Decimal("0"):
                return []

            # -- band_range guards -------------------------------------------
            band_range = upper_curr - lower_curr
            if band_range == Decimal("0"):
                return []

            # -- wide band filter --------------------------------------------
            band_width = band_range / middle_curr
            if band_width > Decimal("0.1"):
                return []

            # -- band crossing detection --------------------------------------
            close_prev = context.bars[-2].close
            close_curr = context.bars[-1].close

            is_long = close_prev <= lower_prev and close_curr > lower_curr
            is_short = close_prev >= upper_prev and close_curr < upper_curr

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
            half_range = band_range / Decimal("2")
            if signal_type == SignalType.LONG:
                distance = lower_curr - close_curr
                technical_confidence = max(Decimal("0.0"), abs(distance) / half_range)
            else:
                distance = close_curr - upper_curr
                technical_confidence = max(Decimal("0.0"), abs(distance) / half_range)
            technical_confidence = min(technical_confidence, Decimal("1.0"))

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
                bar_timestamp=bar_timestamp,
                created_at=datetime.now(timezone.utc),
                strategy_id=self.strategy_id,
                idempotency_key=idempotency_key,
                amount=Decimal("1"),
                current_price=current_price,
                metadata={
                    "ml_prediction": ml_pred_dict,
                    "indicators": {
                        "upper": str(upper_curr),
                        "middle": str(middle_curr),
                        "lower": str(lower_curr),
                        "band_width": str(band_width),
                    },
                },
            )

            return [signal]

        except Exception as exc:  # noqa: BLE001
            self._logger.error("bollinger_generate_failed", error=str(exc))
            return []