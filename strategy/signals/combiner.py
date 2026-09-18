from __future__ import annotations

from decimal import Decimal
from typing import Any

import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.signals import TradingSignal
from infrastructure.types import MLPrediction

logger = structlog.get_logger(__name__)


class SignalCombiner:
    """Merges signals from multiple strategies into a deduplicated,
    prioritised list.

    Deduplication uses ``(symbol, signal_type)`` as the key — when
    duplicates exist only the signal with the highest ML confidence
    is kept.  The final list is sorted by confidence descending and
    capped at ``config.strategy.max_signals_per_cycle`` (fallback: 10).
    """

    def __init__(self, config: N1V2Config) -> None:
        self._config = config

    def combine(self, signals: list[TradingSignal]) -> list[TradingSignal]:
        """Deduplicate, sort, and cap *signals*.

        Never mutates the input list — works on copies/references only.
        """
        if not signals:
            return []

        total_input = len(signals)

        # --- 1. Deduplicate by (symbol, signal_type) keeping highest confidence
        max_signals_per_cycle = self._resolve_max_signals()

        best_by_key: dict[tuple[str, str], TradingSignal] = {}
        duplicate_count = 0

        for signal in signals:
            key = (signal.symbol, signal.signal_type.value)

            confidence = self._extract_confidence(signal)

            existing = best_by_key.get(key)
            if existing is not None:
                duplicate_count += 1
                existing_conf = self._extract_confidence(existing)
                if confidence > existing_conf:
                    best_by_key[key] = signal
            else:
                best_by_key[key] = signal

        # --- 2. Sort by confidence descending ------------------------------
        deduplicated = list(best_by_key.values())
        deduplicated.sort(
            key=lambda s: self._extract_confidence(s),
            reverse=True,
        )

        # --- 3. Cap at configured limit ------------------------------------
        output = deduplicated[:max_signals_per_cycle]

        logger.debug(
            "signals_combined",
            total_input=total_input,
            duplicate_count=duplicate_count,
            output_count=len(output),
            max_signals_per_cycle=max_signals_per_cycle,
        )

        return output

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_confidence(signal: TradingSignal) -> Decimal:
        """Extract confidence for dedup/sorting from a signal's metadata."""
        # Prefer blended_confidence (strategy‑specific, differentiated per
        # strategy) over the shared raw ML prediction — the raw ML value is
        # identical across all strategies on the same bar, making the former
        # dedup a pure iteration‑order tiebreak.
        blended = signal.metadata.get("blended_confidence")
        if blended is not None:
            return Decimal(str(blended))

        # Fallback: raw ML prediction confidence (for backward compat with
        # tests / pre‑blended signal factories).
        # metadata values are untyped dict payloads from TradingSignal — Any is unavoidable here
        ml_raw: Any = signal.metadata.get("ml_prediction")  # noqa: ANN401
        if ml_raw is None:
            return Decimal("0")

        if isinstance(ml_raw, MLPrediction):
            return Decimal(str(ml_raw.confidence))

        if isinstance(ml_raw, dict):
            return Decimal(str(ml_raw.get("confidence", 0)))

        return Decimal("0")

    @staticmethod
    def _deserialize_ml_prediction(data: dict[str, Any]) -> MLPrediction:  # noqa: ANN401 — dict values are JSON-deserialized
        """Build an ``MLPrediction`` from a JSON-safe dictionary."""
        return MLPrediction(
            direction=int(data["direction"]),
            confidence=float(data["confidence"]),
            regime=str(data["regime"]),
            model_version=str(data["model_version"]),
            feature_hash=str(data["feature_hash"]),
        )

    def _resolve_max_signals(self) -> int:
        """Resolve ``config.strategy.max_signals_per_cycle`` with fallback."""
        try:
            strategy_cfg = getattr(self._config, "strategy", None)
            if strategy_cfg is not None:
                return int(
                    getattr(strategy_cfg, "max_signals_per_cycle", 10)
                )
        except (AttributeError, ValueError, TypeError):
            pass
        return 10


def tied_signal_keys(signals: list[TradingSignal]) -> frozenset[str]:
    """OQ-4 instrumentation: keys of signals in an exact-confidence tie.

    Returns the ``idempotency_key`` of every signal whose combiner
    confidence (``SignalCombiner._extract_confidence``, exact ``Decimal``
    equality) occurs more than once in *signals*. Pure function —
    no effect on combining, sorting, or capping.
    """
    by_confidence: dict[Decimal, list[str]] = {}
    for signal in signals:
        confidence = SignalCombiner._extract_confidence(signal)
        by_confidence.setdefault(confidence, []).append(
            signal.idempotency_key
        )
    return frozenset(
        key
        for keys in by_confidence.values()
        if len(keys) > 1
        for key in keys
    )