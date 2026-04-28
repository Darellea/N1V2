from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.exceptions import MLError
from infrastructure.signals import TradingSignal
from infrastructure.enums import SignalType, SignalStrength, Timeframe
from datetime import datetime, timezone
from decimal import Decimal
from ml.models.signal_filter import SignalFilterModel


def _make_signal(features: list[float] | None = None) -> TradingSignal:
    metadata: dict = {"ml_prediction": {"direction": 0, "confidence": 0.0, "regime": "unknown", "model_version": "0", "feature_hash": ""}}
    if features is not None:
        metadata["features"] = features
    return TradingSignal(
        symbol="BTC/USDT",
        timeframe=Timeframe.H1,
        signal_type=SignalType.LONG,
        strength=SignalStrength.STRONG,
        bar_timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        strategy_id="test",
        idempotency_key=TradingSignal.generate_idempotency_key(
            symbol="BTC/USDT", timeframe=Timeframe.H1,
            bar_timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            signal_type=SignalType.LONG, strategy_id="test",
        ),
        amount=Decimal("0.01"),
        current_price=Decimal("50000"),
        metadata=metadata,
    )


class TestSignalFilterModel:
    @pytest.fixture
    def config(self) -> N1V2Config:
        return N1V2Config()

    @pytest.fixture
    def filter_model(self, config: N1V2Config) -> SignalFilterModel:
        return SignalFilterModel(config)

    async def test_filter_before_load_returns_zero(
        self, filter_model: SignalFilterModel
    ) -> None:
        signal = _make_signal(features=[1.0, 2.0])
        result = await filter_model.filter(signal)
        assert result == 0.0

    async def test_after_load_filter_calls_predict_proba(
        self, filter_model: SignalFilterModel
    ) -> None:
        mock_model = MagicMock()
        mock_artifact = {"model": mock_model, "model_version": "v1.0"}
        with patch("joblib.load", return_value=mock_artifact):
            await filter_model.load_model(Path("/fake/model.joblib"))

        signal = _make_signal(features=[1.0, 2.0, 3.0])
        mock_model.predict_proba.return_value = np.array([[0.3, 0.7]])
        # The load_model already used joblib.load, but filter() uses asyncio.to_thread
        with patch("asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
            mock_thread.return_value = np.array([[0.3, 0.7]])
            result = await filter_model.filter(signal)
            assert isinstance(result, float)
            assert result == pytest.approx(0.7)

    async def test_returns_confidence_for_positive_class(
        self, filter_model: SignalFilterModel
    ) -> None:
        mock_model = MagicMock()
        with patch("joblib.load", return_value={"model": mock_model, "model_version": "v1.0"}):
            await filter_model.load_model(Path("/fake/model.joblib"))

        signal = _make_signal(features=[1.0, 2.0, 3.0])
        with patch("asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
            mock_thread.return_value = np.array([[0.1, 0.9]])
            result = await filter_model.filter(signal)
            assert result == 0.9

    async def test_missing_features_key_raises_mlerror(
        self, filter_model: SignalFilterModel
    ) -> None:
        with patch("joblib.load", return_value={"model": MagicMock(), "model_version": "v1.0"}):
            await filter_model.load_model(Path("/fake/model.joblib"))

        signal = _make_signal(features=None)
        with pytest.raises(MLError) as excinfo:
            await filter_model.filter(signal)
        assert excinfo.value.retryable is False

    async def test_malformed_feature_vector_raises_mlerror(
        self, filter_model: SignalFilterModel
    ) -> None:
        with patch("joblib.load", return_value={"model": MagicMock(), "model_version": "v1.0"}):
            await filter_model.load_model(Path("/fake/model.joblib"))

        signal = _make_signal(features=["not", "numeric"])
        with pytest.raises(MLError) as excinfo:
            await filter_model.filter(signal)
        assert excinfo.value.retryable is False
