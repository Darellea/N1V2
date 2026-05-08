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
from strategy.indicators import rsi


class RSIStrategy(BaseStrategy):
    """RSI mean-reversion strategy.

    Generates LONG signals when RSI crosses above the oversold threshold and
    SHORT signals when RSI crosses below the overbought threshold.
    """

    def __init__(
        self,
        strategy_id: str = "rsi",
        config: N1V2Config = None,  # type: ignore[assignment]
        event_bus: EventBus = None,  # type: ignore[assignment]
    ) -> None:
        super().__init__(strategy_id=strategy_id, config=config, event_bus=event_bus)
        cfg = config.strategy.rsi
        self._period: int = cfg.period
        self._oversold: Decimal = cfg.oversold
        self._overbought: Decimal = cfg.overbought
        self._ml_weight: Decimal = cfg.ml_weight
        self._logger = structlog.get_logger()

    # ------------------------------------------------------------------
    # Config validation
    # ------------------------------------------------------------------

    async def validate_config(self) -> None:
        """Validate RSI configuration parameters.

        Raises:
            StrategyError: On any invalid parameter combination.
        """
        if self._period < 1:
            raise StrategyError("period must be >= 1")
        if not (Decimal("0") < self._oversold < Decimal("100")):
            raise StrategyError("oversold must be in (0, 100)")
        if not (Decimal("0") < self._overbought < Decimal("100")):
            raise StrategyError("overbought must be in (0, 100)")
        if not (self._oversold < self._overbought):
            raise StrategyError("oversold must be < overbought")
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
        """Produce RSI mean-reversion signals from *context*.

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

            # -- compute RSI -------------------------------------------------
            rsi_series = rsi(closes, self._period)

            rsi_curr = rsi_series[-1]
            rsi_prev = rsi_series[-2]

            # -- sentinel checks ---------------------------------------------
            if rsi_curr == Decimal("0") or rsi_prev == Decimal("0"):
                return []

            # -- zero division guards ----------------------------------------
            if self._oversold == Decimal("0"):
                return []
            if self._overbought == Decimal("100"):
                return []

            # -- threshold crossing detection ---------------------------------
            is_long = rsi_prev <= self._oversold and rsi_curr > self._oversold
            is_short = rsi_prev >= self._overbought and rsi_curr < self._overbought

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
                distance = self._oversold - rsi_curr
                technical_confidence = max(Decimal("0.0"), distance / self._oversold)
            else:
                distance = rsi_curr - self._overbought
                technical_confidence = max(
                    Decimal("0.0"),
                    distance / (Decimal("100") - self._overbought),
                )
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
                        "rsi": str(rsi_curr),
                        "oversold": str(self._oversold),
                        "overbought": str(self._overbought),
                    },
                },
            )

            return [signal]

        except Exception as exc:  # noqa: BLE001
            self._logger.error("rsi_generate_failed", error=str(exc))
            return []