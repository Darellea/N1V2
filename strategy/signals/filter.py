from __future__ import annotations

from decimal import Decimal
from typing import Any

import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalStrength
from infrastructure.exceptions import StrategyError
from infrastructure.signals import TradingSignal
from infrastructure.types import MLPrediction

logger = structlog.get_logger(__name__)


class MLConfidenceFilter:
    """Gates trading signals based on ML prediction confidence.

    Signals whose ML confidence is below the configured threshold, or
    whose ML direction is ``0`` (HOLD), are dropped and logged.
    """

    def __init__(
        self,
        min_confidence: Decimal,
        config: N1V2Config,
    ) -> None:
        if not (Decimal("0") <= min_confidence <= Decimal("1")):
            raise StrategyError("min_confidence must be in [0, 1]")
        self._min_confidence = min_confidence
        self._config = config

    def filter(self, signals: list[TradingSignal]) -> list[TradingSignal]:
        """Return signals that pass the ML confidence gate.

        Raises:
            StrategyError: If a signal's metadata is missing the
                ``ml_prediction`` key.
        """
        result: list[TradingSignal] = []

        for signal in signals:
            # --- 1. Extract ML prediction metadata -------------------------
            # metadata values are untyped dict payloads from TradingSignal — Any is unavoidable here
            ml_raw: Any = signal.metadata.get("ml_prediction")  # noqa: ANN401
            if ml_raw is None:
                raise StrategyError(
                    f"signal {signal.idempotency_key!r} has no "
                    f"\"ml_prediction\" in metadata — cannot filter"
                )

            # --- 2. Deserialize to MLPrediction ----------------------------
            if isinstance(ml_raw, MLPrediction):
                prediction = ml_raw
            elif isinstance(ml_raw, dict):
                prediction = MLPrediction.from_dict(ml_raw)
            else:
                raise StrategyError(
                    f"unexpected ml_prediction type: {type(ml_raw).__name__}"
                )

            # --- 3. Drop HOLD (direction=0) signals ------------------------
            if prediction.direction == 0:
                logger.debug(
                    "ml_hold_filtered",
                    symbol=signal.symbol,
                    signal_id=signal.idempotency_key,
                )
                continue

            # --- 4. Drop low-confidence signals ----------------------------
            confidence_decimal = Decimal(str(prediction.confidence))
            if confidence_decimal < self._min_confidence:
                # logger.debug(
                #     "DIAG_signal_dropped_ml_confidence",
                #     signal_id=signal.idempotency_key,
                #     symbol=signal.symbol,
                #     strategy_id=signal.strategy_id,
                #     confidence=prediction.confidence,
                #     min_confidence=str(self._min_confidence),
                # )
                continue

            # --- 5. Signal passed all gates --------------------------------
            result.append(signal)

        return result
