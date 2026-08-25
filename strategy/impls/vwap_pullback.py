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
from strategy.indicators import atr, vwap


class VWAPPullbackStrategy(BaseStrategy):
    """VWAP Pullback mean-reversion strategy.

    Generates LONG signals when price was extended below VWAP and pulls back
    toward it, and SHORT signals when price was extended above VWAP and pulls
    back toward it.
    """

    def __init__(
        self,
        strategy_id: str = "vwap_pullback",
        config: N1V2Config = None,  # type: ignore[assignment]
        event_bus: EventBus = None,  # type: ignore[assignment]
    ) -> None:
        super().__init__(strategy_id=strategy_id, config=config, event_bus=event_bus)
        cfg = config.strategy.vwap_pullback
        self._vwap_period: int = cfg.vwap_period
        self._pullback_threshold: Decimal = cfg.pullback_threshold
        self._extension_threshold: Decimal = cfg.extension_threshold
        self._ml_weight: Decimal = cfg.ml_weight
        self._logger = structlog.get_logger()

    # ------------------------------------------------------------------
    # Config validation
    # ------------------------------------------------------------------

    async def validate_config(self) -> None:
        """Validate VWAP Pullback configuration parameters.

        Raises:
            StrategyError: On any invalid parameter combination.
        """
        if self._vwap_period < 1:
            raise StrategyError("vwap_period must be >= 1")

        if self._pullback_threshold <= Decimal("0"):
            raise StrategyError("pullback_threshold must be > 0")

        if self._extension_threshold <= Decimal("0"):
            raise StrategyError("extension_threshold must be > 0")

        if not (self._pullback_threshold < self._extension_threshold):
            raise StrategyError("pullback_threshold must be < extension_threshold")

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
        """Produce VWAP Pullback mean-reversion signals from *context*.

        Returns a list of length 0 or 1.  Never raises.
        """
        try:
            # -- minimum bars guard ------------------------------------------
            if len(context.bars) < self._vwap_period + 1:
                return []

            # -- regime check (before indicator computation) -----------------
            regime = context.regime
            regime_penalty = Decimal("1.0")
            if regime == RegimeLabel.VOLATILE:
                return []
            if regime == RegimeLabel.UNKNOWN:
                regime_penalty = Decimal("0.5")

            # -- extract price vectors ---------------------------------------
            highs = [bar.high for bar in context.bars]
            lows = [bar.low for bar in context.bars]
            closes = [bar.close for bar in context.bars]
            volumes = [bar.volume for bar in context.bars]

            # -- compute VWAP & ATR -------------------------------------------
            vwap_series = vwap(highs, lows, closes, volumes, self._vwap_period)
            atr_series = atr(highs, lows, closes, self._vwap_period)

            vwap_curr = vwap_series[-1]
            atr_value = atr_series[-1]
            vwap_prev = vwap_series[-2]

            # -- sentinel checks ---------------------------------------------
            if vwap_curr == Decimal("0") or vwap_prev == Decimal("0"):
                return []
            if atr_value == Decimal("0"):
                return []

            # -- compute distance percentages --------------------------------
            def _distance_pct(close_val: Decimal, vwap_val: Decimal) -> Decimal:
                if vwap_val == Decimal("0"):
                    return Decimal("0")
                return (close_val - vwap_val) / vwap_val

            dist_curr = _distance_pct(closes[-1], vwap_curr)
            dist_prev = _distance_pct(closes[-2], vwap_prev)

            # -- threshold crossing detection --------------------------------
            # LONG: prior bar extended below VWAP, current pulls back
            is_long = (
                dist_prev < -self._extension_threshold
                and dist_curr > -self._pullback_threshold
            )

            # SHORT: prior bar extended above VWAP, current pulls back
            is_short = (
                dist_prev > self._extension_threshold
                and dist_curr < self._pullback_threshold
            )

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
            prior_extension = abs(dist_prev)
            excess_over_threshold = max(prior_extension - self._extension_threshold, Decimal("0"))
            atr_pct = atr_value / vwap_curr
            technical_confidence = (
                min(excess_over_threshold / atr_pct, Decimal("1.0"))
                if atr_pct > Decimal("0")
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
                        "vwap": str(vwap_curr),
                        "distance_pct": str(dist_curr),
                        "prior_distance_pct": str(dist_prev),
                    },
                },
            )

            return [signal]

        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "vwap_pullback_generate_failed",
                error=str(exc),
            )
            return []