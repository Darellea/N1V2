from __future__ import annotations

"""Central inference entry point for ML predictions, used by the strategy layer."""

import asyncio
import dataclasses
import hashlib
from datetime import datetime, timezone
from decimal import Decimal

import numpy as np
import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.enums import RegimeLabel, SignalStrength, SignalType
from infrastructure.exceptions import MLError
from infrastructure.signals import TradingSignal
from infrastructure.types import MarketTime, MLPrediction, OHLCV, WallClockTime
from ml.features.engineer import FeatureEngineer
from ml.models.regime import RegimeClassifier
from ml.models.signal_filter import SignalFilterModel
from ml.serving.cache import PredictionCache

logger = structlog.get_logger(__name__)


class MLPredictor:
    """Central inference entry point used by ``strategy/``.

    Flow:
        1. Compute feature vector from bars.
        2. Compute ``feature_hash`` (SHA-256).
        3. Check prediction cache — return on hit.
        4. Run regime detection and signal filtering with timeout.
        5. On timeout, fall back to cached prediction or construct default.
        6. Cache and return ``MLPrediction``.
    """

    def __init__(
        self,
        regime_classifier: RegimeClassifier,
        signal_filter: SignalFilterModel,
        prediction_cache: PredictionCache,
        engineer: FeatureEngineer,
        config: N1V2Config,
    ) -> None:
        self._regime_classifier = regime_classifier
        self._signal_filter = signal_filter
        self._prediction_cache = prediction_cache
        self._engineer = engineer
        self._config = config
        self._inference_semaphore = asyncio.Semaphore(4)

    async def predict(self, bars: list[OHLCV], signal: TradingSignal) -> MLPrediction:
        """Produce an ``MLPrediction`` for the given bars and signal.

        Args:
            bars: OHLCV bars sorted chronologically (ascending).
            signal: The trading signal being evaluated.

        Returns:
            An ``MLPrediction`` with regime, confidence, and direction.
        """
        # 1. Compute feature vector
        features = await asyncio.to_thread(self._engineer.compute, bars)
        last_features = features[-1, :] if features.shape[0] > 0 else features

        # 2. Feature hash — byte-stable contract: raw float32 bytes, not
        # ``str()`` repr, so the key is independent of float formatting.
        feature_hash = hashlib.sha256(
            np.ascontiguousarray(last_features, dtype=np.float32).tobytes()
        ).hexdigest()

        # 3. Check cache
        cached = await self._prediction_cache.get(feature_hash)
        if cached is not None:
            logger.info(
                "ml_prediction_cache_hit",
                symbol=getattr(bars[-1], "symbol", "unknown") if bars else "unknown",
                feature_hash=feature_hash,
                regime=cached.regime,
                confidence=cached.confidence,
                cache_hit=True,
            )
            return cached

        fallback_prediction = MLPrediction(
            direction=0,
            confidence=0.0,
            regime=RegimeLabel.UNKNOWN.value,
            model_version=self._regime_classifier.model_version,
            feature_hash=feature_hash,
        )

        try:
            async with self._inference_semaphore:
                regime, confidence = await self._run_inference(bars, signal, features)
        except asyncio.TimeoutError:
            logger.warning(
                "ml_prediction_timeout",
                feature_hash=feature_hash,
                max_inference_ms=self._config.ml.max_inference_ms,
            )
            # Fall back to cached if available
            cached = await self._prediction_cache.get(feature_hash)
            if cached is not None:
                return cached
            fallback = fallback_prediction
            await self._prediction_cache.put(feature_hash, fallback)
            return fallback
        except (MLError, asyncio.TimeoutError) as exc:
            raise MLError(
                f"ML prediction failed: {exc}",
                retryable=False,
            ) from exc

        # 5. Direction is NOT a model prediction. The signal filter is a quality
        #    classifier (it scores P(up) only), so direction is derived from the
        #    *triggering* signal's type, not from any model. In the engine the
        #    triggering signal is a NEUTRAL dummy (core/bot_engine.py), which pins
        #    direction to -1 — this would make the LONG branch of the contradiction
        #    veto fire spuriously on model confidence alone. That veto
        #    (BaseStrategy._is_ml_contradicting) is intentionally disabled pending
        #    a real directional model — see that method.
        direction = 1 if signal.signal_type == SignalType.LONG else -1

        prediction = MLPrediction(
            direction=direction,
            confidence=confidence,
            regime=regime.value if isinstance(regime, RegimeLabel) else str(regime),
            model_version=self._regime_classifier.model_version,
            feature_hash=feature_hash,
        )

        # 6. Cache
        await self._prediction_cache.put(feature_hash, prediction)

        # Structured log
        symbol = bars[-1].symbol if bars else "unknown"
        logger.info(
            "ml_prediction",
            symbol=symbol,
            feature_hash=feature_hash,
            regime=prediction.regime,
            confidence=prediction.confidence,
            cache_hit=False,
        )

        return prediction

    def build_dummy_signal(self, bars: list[OHLCV]) -> TradingSignal:
        """Build the NEUTRAL trigger signal used to run inference for a bar set.

        ``predict`` scores signal quality (P(up)) rather than direction, so the
        pipeline feeds it a directionless placeholder derived from ``bars[-1]``.
        Relocated verbatim from ``core/signal_decision.py`` — the coordinator
        calls this instead of constructing the dummy inline.
        """
        bar = bars[-1]
        return TradingSignal(
            symbol=bar.symbol,
            timeframe=bar.timeframe,
            signal_type=SignalType.NEUTRAL,
            strength=SignalStrength.WEAK,
            bar_timestamp=MarketTime(bar.timestamp),
            created_at=WallClockTime(datetime.now(timezone.utc)),
            strategy_id="_predictor",
            idempotency_key=TradingSignal.generate_idempotency_key(
                symbol=bar.symbol,
                timeframe=bar.timeframe,
                bar_timestamp=bar.timestamp,
                signal_type=SignalType.NEUTRAL,
                strategy_id="_predictor",
            ),
            amount=Decimal("1"),
            current_price=bar.close,
            metadata={"ml_prediction": {"direction": 0, "confidence": 0.0, "regime": "unknown", "model_version": "0", "feature_hash": ""}},
        )

    async def _run_inference(
        self, bars: list[OHLCV], signal: TradingSignal, features: np.ndarray
    ) -> tuple[RegimeLabel, float]:
        """Run regime detection and signal filtering with per-step timeout."""
        timeout_s = self._config.ml.max_inference_ms / 1000.0
        regime = await asyncio.wait_for(self._regime_classifier.detect(bars, features), timeout=timeout_s)

        # Inject the 21-column feature vector into signal metadata for the signal filter.
        # This is the only use of the enriched signal — the original signal is unchanged.
        if features.shape[0] > 0:
            feature_list: list[float] = features[-1, :].tolist()
            signal = dataclasses.replace(
                signal,
                metadata={**signal.metadata, "features": feature_list},
            )

        confidence = await asyncio.wait_for(self._signal_filter.filter(signal), timeout=timeout_s)

        # Clamp confidence to [0.0, 1.0]
        confidence = max(0.0, min(1.0, confidence))

        return regime, confidence
