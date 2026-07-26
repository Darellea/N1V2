from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from decimal import Decimal

import structlog
from structlog.contextvars import bind_contextvars, unbind_contextvars

from infrastructure.config.models import N1V2Config
from infrastructure.enums import RegimeLabel, SignalStrength, SignalType
from infrastructure.events import EventBus
from infrastructure.exceptions import StrategyError
from infrastructure.signals import TradingSignal
from infrastructure.types import SignalContext
from strategy.base import BaseStrategy
from strategy.indicators import atr, rolling_max, rolling_min

# NOTE: Temporary tracing for exit-reason gate verification — will be reverted.


class DonchianStrategy(BaseStrategy):
    """Donchian Channel breakout strategy.

    Generates LONG signals when the close price breaks above the N-bar high
    and SHORT signals when the close price breaks below the N-bar low.
    The channel is computed from the *previous* bars only — the current bar
    is excluded from the lookback window.
    """

    def __init__(
        self,
        strategy_id: str = "donchian",
        config: N1V2Config = None,  # type: ignore[assignment]
        event_bus: EventBus = None,  # type: ignore[assignment]
    ) -> None:
        super().__init__(strategy_id=strategy_id, config=config, event_bus=event_bus)
        cfg = config.strategy.donchian
        self._period: int = cfg.period
        self._ml_weight: Decimal = cfg.ml_weight
        self._logger = structlog.get_logger()
        self._per_symbol_state: dict[str, dict[str, SignalType | bool | None]] = {}

    # ------------------------------------------------------------------
    # Config validation
    # ------------------------------------------------------------------

    async def validate_config(self) -> None:
        """Validate Donchian Channel configuration parameters.

        Raises:
            StrategyError: On any invalid parameter combination.
        """
        if self._period < 2:
            raise StrategyError("period must be >= 2")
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
        """Produce Donchian Channel breakout signals from *context*.

        Returns a list of length 0 or 1.  Never raises.
        """
        try:
            # -- minimum bars guard ------------------------------------------
            if len(context.bars) < self._period + 1:
                return []

            # -- regime check (before indicator computation) -----------------
            regime = context.regime
            regime_penalty = Decimal("1.0")
            symbol = context.bars[0].symbol
            if regime == RegimeLabel.RANGING:
                self._logger.debug("donchian_trace", action="REGIME_RANGING", symbol=symbol, bar_ts=context.bars[-1].timestamp.isoformat())
                return []
            if regime == RegimeLabel.UNKNOWN:
                regime_penalty = Decimal("0.5")

            # -- extract high / low / close ----------------------------------
            highs = [bar.high for bar in context.bars]
            lows = [bar.low for bar in context.bars]
            closes = [bar.close for bar in context.bars]

            # -- compute Donchian Channel (excludes current bar) -------------
            # Pass high[:-1] / low[:-1] so the channel uses only prior bars
            dc_upper_series = rolling_max(highs[:-1], self._period)
            dc_lower_series = rolling_min(lows[:-1], self._period)

            dc_upper = dc_upper_series[-1]
            dc_lower = dc_lower_series[-1]
            dc_mid = (dc_upper + dc_lower) / Decimal("2")
            channel_width = dc_upper - dc_lower

            # -- sentinel checks ---------------------------------------------
            if dc_upper == Decimal("0") or dc_lower == Decimal("0"):
                return []
            if channel_width == Decimal("0"):
                return []

            current_close = closes[-1]

            # -- breakout detection ------------------------------------------
            is_long = current_close > dc_upper
            is_short = current_close < dc_lower

            # -- channel-reset state machine ---------------------------------
            symbol = context.bars[0].symbol
            state = self._per_symbol_state.setdefault(symbol, {
                "last_signal_type": None,
                "has_seen_position": False,
                "awaiting_channel_reset": False,
            })

            if not is_long and not is_short:
                state["last_signal_type"] = None
                state["has_seen_position"] = False
                state["awaiting_channel_reset"] = False
                self._logger.debug("donchian_trace", action="NO_BREAKOUT", symbol=symbol, bar_ts=context.bars[-1].timestamp.isoformat(), close=str(current_close), dc_upper=str(dc_upper), dc_lower=str(dc_lower))
                return []

            current_signal_type = SignalType.LONG if is_long else SignalType.SHORT

            if state["last_signal_type"] is not None and current_signal_type != state["last_signal_type"]:
                state["has_seen_position"] = False
                state["awaiting_channel_reset"] = False

            current_exposure = context.account.exposure_by_symbol.get(symbol, Decimal("0"))
            last_reason = context.account.last_exit_reason_by_symbol.get(symbol, "")
            if state["has_seen_position"] and state["last_signal_type"] == current_signal_type:
                if current_exposure == Decimal("0"):
                    if last_reason == "stop_loss":
                        state["awaiting_channel_reset"] = True

            if current_exposure > Decimal("0"):
                state["has_seen_position"] = True

            gate_blocked = state["awaiting_channel_reset"] and state["last_signal_type"] == current_signal_type
            self._logger.debug("donchian_trace", action="BREAKOUT_EVAL", symbol=symbol, bar_ts=context.bars[-1].timestamp.isoformat(), close=str(current_close), dc_upper=str(dc_upper), dc_lower=str(dc_lower), is_long=str(is_long), is_short=str(is_short), exposure=str(current_exposure), last_reason=last_reason, last_signal_type=str(state["last_signal_type"]), has_seen_position=str(state["has_seen_position"]), awaiting_channel_reset=str(state["awaiting_channel_reset"]), gate_blocked=str(gate_blocked))

            if gate_blocked:
                self._logger.debug("donchian_trace", action="GATE_BLOCKED", symbol=symbol, bar_ts=context.bars[-1].timestamp.isoformat(), last_reason=last_reason)
                return []

            signal_type = current_signal_type

            # -- ML prediction helpers ---------------------------------------
            ml_pred_dict = context.ml_prediction.to_dict()
            ml_confidence = Decimal(str(context.ml_prediction.confidence))
            ml_direction = context.ml_prediction.direction

            # -- ML direction contradiction ----------------------------------
            if self._is_ml_contradicting(signal_type, ml_direction, ml_confidence, self._config.risk.ml_contradiction_threshold):
                return []

            # -- technical confidence ----------------------------------------
            if signal_type == SignalType.LONG:
                excess = current_close - dc_upper
            else:
                excess = dc_lower - current_close
            excess = max(excess, Decimal("0"))

            atr_series = atr(highs, lows, closes, self._period)
            atr_value = atr_series[-1]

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
                    "blended_confidence": str(confidence),
                    "indicators": {
                        "dc_upper": str(dc_upper),
                        "dc_lower": str(dc_lower),
                        "dc_mid": str(dc_mid),
                        "channel_width": str(channel_width),
                    },
                },
            )

            state["last_signal_type"] = signal_type
            state["has_seen_position"] = True

            self._logger.debug("donchian_trace", action="SIGNAL_GENERATED", symbol=symbol, bar_ts=bar_timestamp.isoformat(), signal_type=signal_type.name, strength=strength.name, confidence=str(confidence))
            return [signal]

        except Exception as exc:  # noqa: BLE001
            self._logger.error("donchian_generate_failed", error=str(exc))
            return []