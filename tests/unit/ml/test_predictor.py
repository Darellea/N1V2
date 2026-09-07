from __future__ import annotations

import asyncio
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import numpy as np

from infrastructure.config.models import N1V2Config
from infrastructure.enums import RegimeLabel, SignalType, SignalStrength, Timeframe
from infrastructure.signals import TradingSignal
from infrastructure.types import MLPrediction
from ml.features.engineer import FeatureEngineer
from ml.models.regime import RULE_MODEL_VERSION, RegimeClassifier
from ml.models.signal_filter import SignalFilterModel
from ml.serving.cache import PredictionCache
from ml.serving.predictor import MLPredictor
from tests.factories import OHLCVFactory, MLPredictionFactory
from decimal import Decimal


class TestMLPredictor:
    @pytest.fixture
    def config(self) -> N1V2Config:
        cfg = N1V2Config()
        cfg.ml.prediction_cache_ttl_seconds = 60
        cfg.ml.max_inference_ms = 5000
        return cfg

    @pytest.fixture
    def engineer(self) -> FeatureEngineer:
        return FeatureEngineer()

    @pytest.fixture
    def prediction_cache(self, config: N1V2Config) -> PredictionCache:
        return PredictionCache(config)

    @pytest.fixture
    def regime_classifier(
        self, engineer: FeatureEngineer, config: N1V2Config
    ) -> RegimeClassifier:
        # Rule-based regime detector: no model artifact is loaded.
        return RegimeClassifier(engineer, config)

    @pytest.fixture
    def signal_filter(self, config: N1V2Config) -> SignalFilterModel:
        sf = SignalFilterModel(config)
        mock_model = MagicMock()
        mock_model.predict_proba.return_value = __import__("numpy").array([[0.2, 0.8]])
        mock_artifact = {"model": mock_model, "model_version": "v2.0"}
        with patch("joblib.load", return_value=mock_artifact):
            asyncio.run(sf.load_model(Path("/fake/filter.joblib")))
        return sf

    @pytest.fixture
    def predictor(
        self,
        regime_classifier: RegimeClassifier,
        signal_filter: SignalFilterModel,
        prediction_cache: PredictionCache,
        engineer: FeatureEngineer,
        config: N1V2Config,
    ) -> MLPredictor:
        return MLPredictor(
            regime_classifier=regime_classifier,
            signal_filter=signal_filter,
            prediction_cache=prediction_cache,
            engineer=engineer,
            config=config,
        )

    @staticmethod
    def _signal() -> TradingSignal:
        return TradingSignal(
            symbol="BTC/USDT", timeframe=Timeframe.H1, signal_type=SignalType.LONG,
            strength=SignalStrength.STRONG,
            bar_timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
            strategy_id="test",
            idempotency_key=TradingSignal.generate_idempotency_key(
                symbol="BTC/USDT", timeframe=Timeframe.H1,
                bar_timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
                signal_type=SignalType.LONG, strategy_id="test",
            ),
            amount=Decimal("0.01"), current_price=Decimal("50000"),
            metadata={"ml_prediction": {"direction": 0, "confidence": 0.0, "regime": "unknown", "model_version": "0", "feature_hash": ""}},
        )

    async def test_cache_hit_returns_cached_prediction_no_inference(self, predictor: MLPredictor, prediction_cache: PredictionCache) -> None:
        bars = OHLCVFactory.build_sequence(n=50)
        features = predictor._engineer.compute(bars)
        last_features = features[-1, :]
        feature_hash = hashlib.sha256(np.ascontiguousarray(last_features, dtype=np.float32).tobytes()).hexdigest()
        cached = MLPrediction(direction=1, confidence=0.95, regime="trending_up", model_version="v3.0", feature_hash=feature_hash)
        await prediction_cache.put(feature_hash, cached)
        result = await predictor.predict(bars, self._signal())
        assert result.direction == 1 and result.confidence == 0.95 and result.regime == "trending_up"

    async def test_cache_miss_runs_regime_and_signal_filter(self, predictor: MLPredictor) -> None:
        bars = OHLCVFactory.build_sequence(n=50)
        with patch.object(predictor._regime_classifier, "detect", new_callable=AsyncMock) as mock_detect, \
             patch.object(predictor._signal_filter, "filter", new_callable=AsyncMock) as mock_filter:
            mock_detect.return_value = RegimeLabel.TRENDING_UP
            mock_filter.return_value = 0.8
            result = await predictor.predict(bars, self._signal())
            assert result.regime == "trending_up" and result.confidence == 0.8
            mock_detect.assert_awaited_once()
            mock_filter.assert_awaited_once()

    async def test_feature_hash_computed_as_sha256(self, predictor: MLPredictor) -> None:
        bars = OHLCVFactory.build_sequence(n=50)
        features = predictor._engineer.compute(bars)
        last_features = features[-1, :]
        expected_hash = hashlib.sha256(np.ascontiguousarray(last_features, dtype=np.float32).tobytes()).hexdigest()
        with patch.object(predictor._regime_classifier, "detect", new_callable=AsyncMock), \
             patch.object(predictor._signal_filter, "filter", new_callable=AsyncMock):
            predictor._regime_classifier.detect.return_value = RegimeLabel.TRENDING_UP
            predictor._signal_filter.filter.return_value = 0.8
            result = await predictor.predict(bars, self._signal())
            assert result.feature_hash == expected_hash

    async def test_feature_hash_stable_across_dtype_and_repr(self, predictor: MLPredictor) -> None:
        """Byte contract: float64 copy of the same values must key identically (no repr dependence)."""
        bars = OHLCVFactory.build_sequence(n=50)
        features = predictor._engineer.compute(bars)
        f64_copy = np.array(features[-1, :], dtype=np.float64)
        pinned = hashlib.sha256(np.ascontiguousarray(f64_copy, dtype=np.float32).tobytes()).hexdigest()
        with patch.object(predictor._regime_classifier, "detect", new_callable=AsyncMock), \
             patch.object(predictor._signal_filter, "filter", new_callable=AsyncMock):
            predictor._regime_classifier.detect.return_value = RegimeLabel.TRENDING_UP
            predictor._signal_filter.filter.return_value = 0.8
            result = await predictor.predict(bars, self._signal())
            assert result.feature_hash == pinned

    async def test_timeout_on_regime_classifier_falls_back_to_cached(self, predictor: MLPredictor, prediction_cache: PredictionCache) -> None:
        bars = OHLCVFactory.build_sequence(n=50)
        features = predictor._engineer.compute(bars)
        last_features = features[-1, :]
        fh = hashlib.sha256(np.ascontiguousarray(last_features, dtype=np.float32).tobytes()).hexdigest()
        cached = MLPrediction(direction=0, confidence=0.5, regime="ranging", model_version="v3.0", feature_hash=fh)
        await prediction_cache.put(fh, cached)
        with patch.object(predictor._regime_classifier, "detect", side_effect=asyncio.TimeoutError()):
            result = await predictor.predict(bars, self._signal())
            assert result.regime == "ranging" and result.confidence == 0.5

    async def test_timeout_with_no_cache_returns_default(self, predictor: MLPredictor) -> None:
        bars = OHLCVFactory.build_sequence(n=50)
        with patch.object(predictor._regime_classifier, "detect", side_effect=asyncio.TimeoutError()):
            result = await predictor.predict(bars, self._signal())
            assert result.regime == "unknown" and result.confidence == 0.0 and result.direction == 0

    async def test_mlprediction_model_version_from_regime_classifier(self, predictor: MLPredictor) -> None:
        bars = OHLCVFactory.build_sequence(n=50)
        with patch.object(predictor._regime_classifier, "detect", new_callable=AsyncMock), \
             patch.object(predictor._signal_filter, "filter", new_callable=AsyncMock):
            predictor._regime_classifier.detect.return_value = RegimeLabel.TRENDING_UP
            predictor._signal_filter.filter.return_value = 0.8
            result = await predictor.predict(bars, self._signal())
            assert result.model_version == RULE_MODEL_VERSION

    async def test_cache_checked_before_model_call_ap12(self, predictor: MLPredictor, prediction_cache: PredictionCache) -> None:
        bars = OHLCVFactory.build_sequence(n=50)
        features = predictor._engineer.compute(bars)
        last_features = features[-1, :]
        fh = hashlib.sha256(np.ascontiguousarray(last_features, dtype=np.float32).tobytes()).hexdigest()
        cached = MLPrediction(direction=1, confidence=0.9, regime="trending_up", model_version="v3.0", feature_hash=fh)
        await prediction_cache.put(fh, cached)
        with patch.object(predictor._regime_classifier, "detect", new_callable=AsyncMock) as mock_detect, \
             patch.object(predictor._signal_filter, "filter", new_callable=AsyncMock) as mock_filter:
            result = await predictor.predict(bars, self._signal())
            assert result.direction == 1
            mock_detect.assert_not_awaited()
            mock_filter.assert_not_awaited()

    async def test_structured_log_emitted(self, predictor: MLPredictor) -> None:
        bars = OHLCVFactory.build_sequence(n=50)
        with patch.object(predictor._regime_classifier, "detect", new_callable=AsyncMock), \
             patch.object(predictor._signal_filter, "filter", new_callable=AsyncMock):
            predictor._regime_classifier.detect.return_value = RegimeLabel.TRENDING_UP
            predictor._signal_filter.filter.return_value = 0.8
            from tests.conftest import configure_logging, capture_logs
            configure_logging(log_level="DEBUG")
            with capture_logs() as logs:
                await predictor.predict(bars, self._signal())
            ml_logs = [l for l in logs if l.get("event") == "ml_prediction"]
            assert len(ml_logs) >= 1
            log = ml_logs[0]
            assert log["symbol"] == "BTC/USDT"
            assert "feature_hash" in log
            assert log["regime"] == "trending_up"
            assert log["confidence"] == 0.8
            assert log["cache_hit"] is False

    async def test_predict_injects_features_into_signal_metadata(self, predictor: MLPredictor) -> None:
        """Assert that _run_inference enriches the signal with metadata['features'] before filter call."""
        bars = OHLCVFactory.build_sequence(n=50)
        features = predictor._engineer.compute(bars)
        assert features.shape[1] == 21, "Expected 21-column feature vector"

        with patch.object(predictor._regime_classifier, "detect", new_callable=AsyncMock), \
             patch.object(predictor._signal_filter, "filter", new_callable=AsyncMock) as mock_filter:
            predictor._regime_classifier.detect.return_value = RegimeLabel.TRENDING_UP
            mock_filter.return_value = 0.8

            await predictor.predict(bars, self._signal())

            # The filter should have been called with a signal that has metadata["features"]
            call_args, _ = mock_filter.call_args
            filtered_signal = call_args[0]
            injected_features = filtered_signal.metadata.get("features")
            assert injected_features is not None, "metadata['features'] should be injected"
            assert isinstance(injected_features, list), "features must be a list"
            assert all(isinstance(f, float) for f in injected_features), "all elements must be float"
            assert len(injected_features) == 21, f"expected 21 features, got {len(injected_features)}"

    def test_build_dummy_signal_derives_fields_from_last_bar(self, predictor: MLPredictor) -> None:
        bars = OHLCVFactory.build_sequence(n=5)
        dummy = predictor.build_dummy_signal(bars)
        last = bars[-1]
        assert dummy.symbol == last.symbol
        assert dummy.timeframe == last.timeframe
        assert dummy.signal_type == SignalType.NEUTRAL
        assert dummy.strength == SignalStrength.WEAK
        assert dummy.strategy_id == "_predictor"
        assert dummy.current_price == last.close
        assert dummy.amount == Decimal("1")

    def test_build_dummy_signal_carries_zeroed_ml_metadata_and_valid_key(self, predictor: MLPredictor) -> None:
        bars = OHLCVFactory.build_sequence(n=5)
        dummy = predictor.build_dummy_signal(bars)
        assert dummy.metadata["ml_prediction"] == {"direction": 0, "confidence": 0.0, "regime": "unknown", "model_version": "0", "feature_hash": ""}
        expected_key = TradingSignal.generate_idempotency_key(
            symbol=bars[-1].symbol, timeframe=bars[-1].timeframe,
            bar_timestamp=bars[-1].timestamp,
            signal_type=SignalType.NEUTRAL, strategy_id="_predictor",
        )
        assert dummy.idempotency_key == expected_key

    async def test_dummy_signal_pins_predict_direction_to_minus_one(self, predictor: MLPredictor) -> None:
        """NEUTRAL dummy takes the else branch in predict → direction -1 (existing engine behavior)."""
        bars = OHLCVFactory.build_sequence(n=50)
        with patch.object(predictor._regime_classifier, "detect", new_callable=AsyncMock) as mock_detect, \
             patch.object(predictor._signal_filter, "filter", new_callable=AsyncMock) as mock_filter:
            mock_detect.return_value = RegimeLabel.TRENDING_UP
            mock_filter.return_value = 0.8
            result = await predictor.predict(bars, predictor.build_dummy_signal(bars))
            assert result.direction == -1 and result.confidence == 0.8
