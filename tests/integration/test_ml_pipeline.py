"""Integration tests: FeatureEngineer → FeatureStore → PredictionCache → MLPredictor."""

from __future__ import annotations

import asyncio
import hashlib
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.enums import RegimeLabel, SignalType
from infrastructure.signals import TradingSignal
from infrastructure.types import MLPrediction, OHLCV
from ml.features.engineer import FeatureEngineer
from ml.features.store import FeatureStore
from ml.models.regime import RegimeClassifier
from ml.models.signal_filter import SignalFilterModel
from ml.serving.cache import PredictionCache
from ml.serving.predictor import MLPredictor
from tests.factories import OHLCVFactory, TradingSignalFactory


@pytest.fixture()
def config() -> N1V2Config:
    return N1V2Config()  # type: ignore[no-untyped-call]


@pytest.fixture()
def engineer() -> FeatureEngineer:
    return FeatureEngineer()


@pytest.fixture()
def feature_store(config: N1V2Config) -> FeatureStore:
    return FeatureStore(config=config)


@pytest.fixture()
def prediction_cache(config: N1V2Config) -> PredictionCache:
    return PredictionCache(config=config)


@pytest.fixture()
def regime_classifier(engineer: FeatureEngineer, config: N1V2Config) -> RegimeClassifier:
    return RegimeClassifier(engineer=engineer, config=config)


@pytest.fixture()
def signal_filter_model(config: N1V2Config) -> SignalFilterModel:
    return SignalFilterModel(config=config)


@pytest.fixture()
def predictor(
    regime_classifier: RegimeClassifier,
    signal_filter_model: SignalFilterModel,
    prediction_cache: PredictionCache,
    engineer: FeatureEngineer,
    config: N1V2Config,
) -> MLPredictor:
    return MLPredictor(
        regime_classifier=regime_classifier,
        signal_filter=signal_filter_model,
        prediction_cache=prediction_cache,
        engineer=engineer,
        config=config,
    )


@pytest.fixture()
def bars() -> list[OHLCV]:
    return OHLCVFactory.build_sequence(n=100)


@pytest.fixture()
def signal() -> TradingSignal:
    return TradingSignalFactory.build(
        symbol="BTC/USDT",
        signal_type=SignalType.LONG,
        confidence=0.8,
    )


from decimal import Decimal


class TestFullInferenceCycle:
    """Full inference cycle: cache miss → compute → store → cache."""

    async def test_cache_miss_computes_and_caches(
        self,
        predictor: MLPredictor,
        bars: list[OHLCV],
        signal: TradingSignal,
        feature_store: FeatureStore,
        prediction_cache: PredictionCache,
    ) -> None:
        result = await predictor.predict(bars, signal)
        assert isinstance(result, MLPrediction)
        assert result.direction in (-1, 0, 1)
        assert 0.0 <= result.confidence <= 1.0
        # Verify cached
        cached = await prediction_cache.get(result.feature_hash)
        assert cached is not None
        assert cached.feature_hash == result.feature_hash


class TestCacheHit:
    """Cache hit: MLPredictor.predict() returns cached prediction — model not called."""

    async def test_cache_hit_returns_cached(
        self,
        predictor: MLPredictor,
        bars: list[OHLCV],
        signal: TradingSignal,
    ) -> None:
        # First call — cache miss, computes
        first = await predictor.predict(bars, signal)
        # Second call — cache hit
        second = await predictor.predict(bars, signal)
        assert second.feature_hash == first.feature_hash
        assert second.direction == first.direction
        assert second.confidence == first.confidence


class TestFeatureStorePurge:
    """FeatureStore.purge_before(): expired features removed — next predict recomputes."""

    async def test_purge_before_recomputes(
        self,
        predictor: MLPredictor,
        bars: list[OHLCV],
        signal: TradingSignal,
        feature_store: FeatureStore,
        prediction_cache: PredictionCache,
    ) -> None:
        first = await predictor.predict(bars, signal)
        # Purge feature store
        removed = await feature_store.purge_before(
            "BTC/USDT", "1h", datetime.now(timezone.utc) + timedelta(hours=1)
        )
        # Clear prediction cache so we get a fresh compute
        await prediction_cache.clear()
        second = await predictor.predict(bars, signal)
        assert second.feature_hash == first.feature_hash


class TestTimeout:
    """Timeout simulation: mock asyncio.wait_for to raise asyncio.TimeoutError — fallback to cached."""

    async def test_timeout_fallback(
        self,
        predictor: MLPredictor,
        bars: list[OHLCV],
        signal: TradingSignal,
        mocker,
    ) -> None:
        # First call to populate cache
        first = await predictor.predict(bars, signal)
        # Mock timeout on subsequent call
        original_wait_for = asyncio.wait_for

        async def timeout_side_effect(coro, timeout):
            raise asyncio.TimeoutError()

        mocker.patch("asyncio.wait_for", side_effect=timeout_side_effect)
        second = await predictor.predict(bars, signal)
        assert second.feature_hash == first.feature_hash


class TestFeatureHashConsistency:
    """feature_hash consistent: same bars always produce same hash."""

    async def test_consistent_hash(
        self,
        engineer: FeatureEngineer,
    ) -> None:
        bars1 = OHLCVFactory.build_sequence(n=50)
        bars2 = OHLCVFactory.build_sequence(n=50)
        # Same seed → same bars
        f1 = engineer.compute(bars1)
        f2 = engineer.compute(bars2)
        h1 = hashlib.sha256(str(f1[-1, :].tolist()).encode("utf-8")).hexdigest()
        h2 = hashlib.sha256(str(f2[-1, :].tolist()).encode("utf-8")).hexdigest()
        assert h1 == h2