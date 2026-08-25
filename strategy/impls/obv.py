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
from strategy.indicators import ema, obv, std_dev


class OBVStrategy(BaseStrategy):
    """On-Balance Volume crossover strategy (volume-based).

    Generates LONG signals when OBV crosses above its EMA and SHORT signals
    when OBV crosses below its EMA.
    """

    def __init__(
        self,
        strategy_id: str = "obv",
        config: N1V2Config = None,  # type: ignore[assignment]
        event_bus: EventBus = None,  # type: ignore[assignment]
    ) -> None:
        super().__init__(strategy_id=strategy_id, config=config, event_bus=event_bus)
        cfg = config.strategy.obv
        self._obv_ema_period: int = cfg.obv_ema_period
        self._ml_weight: Decimal = cfg.ml_weight
        self._logger = structlog.get_logger()

    # ------------------------------------------------------------------
    # Config validation
    # ------------------------------------------------------------------

    async def validate_config(self) -> None:
        """Validate OBV configuration parameters.

        Raises:
            StrategyError: On any invalid parameter combination.
        """
        if self._obv_ema_period < 2:
            raise StrategyError("obv_ema_period must be >= 2")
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
        """Produce OBV crossover signals from *context*.

        Returns a list of length 0 or 1.  Never raises.
        """
        try:
            # -- minimum bars guard ------------------------------------------
            if len(context.bars) < self._obv_ema_period + 1:
                return []

            # -- regime check (before indicator computation) -----------------
            regime = context.regime
            regime_penalty = Decimal("1.0")
            if regime == RegimeLabel.VOLATILE:
                return []
            if regime == RegimeLabel.UNKNOWN:
                regime_penalty = Decimal("0.5")

            # -- extract prices and volume -----------------------------------
            closes = [bar.close for bar in context.bars]
            volumes = [bar.volume for bar in context.bars]

            # -- compute OBV and OBV EMA ------------------------------------
            obv_series = obv(closes, volumes)
            obv_ema_series = ema(obv_series, self._obv_ema_period)

            obv_curr = obv_series[-1]
            obv_prev = obv_series[-2]
            ema_curr = obv_ema_series[-1]
            ema_prev = obv_ema_series[-2]

            # -- sentinel checks ---------------------------------------------
            # OBV EMA can be Decimal("0") sentinel when insufficient warmup.
            # OBV itself is never sentinel — it accumulates from bar 0.
            if ema_curr == Decimal("0") or ema_prev == Decimal("0"):
                return []

            # -- crossover detection -----------------------------------------
            is_long = obv_curr > ema_curr and obv_prev <= ema_prev
            is_short = obv_curr < ema_curr and obv_prev >= ema_prev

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
            spread = abs(obv_curr - ema_curr)
            spread_series = [abs(o - e) for o, e in zip(obv_series, obv_ema_series)]
            spread_std_series = std_dev(spread_series, self._obv_ema_period)
            spread_std = spread_std_series[-1]
            technical_confidence = (
                min(spread / spread_std, Decimal("1.0"))
                if spread_std > Decimal("0")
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
                        "obv": str(obv_curr),
                        "obv_ema": str(ema_curr),
                        "obv_spread": str(obv_curr - ema_curr),
                    },
                },
            )

            return [signal]

        except Exception as exc:  # noqa: BLE001
            self._logger.error("obv_generate_failed", error=str(exc))
            return []