from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.enums import RegimeLabel
from infrastructure.exceptions import MLError
from ml.features.engineer import FeatureEngineer
from ml.models.regime import RegimeClassifier
from tests.factories import OHLCVFactory


class TestRegimeClassifier:
    @pytest.fixture
    def config(self) -> N1V2Config:
        return N1V2Config()

    @pytest.fixture
    def engineer(self) -> FeatureEngineer:
        return FeatureEngineer()

    @pytest.fixture
    def classifier(self, engineer: FeatureEngineer, config: N1V2Config) -> RegimeClassifier:
        return RegimeClassifier(engineer, config)

    async def test_detect_before_load_returns_unknown(
        self, classifier: RegimeClassifier
    ) -> None:
        bars = OHLCVFactory.build_sequence(n=50)
        result = await classifier.detect(bars)
        assert result == RegimeLabel.UNKNOWN

    async def test_model_version_returns_unloaded_before_load(
        self, classifier: RegimeClassifier
    ) -> None:
        assert classifier.model_version == "unloaded"

    async def test_model_version_returns_version_after_load(
        self, classifier: RegimeClassifier
    ) -> None:
        mock_artifact = {"model": MagicMock(), "model_version": "v2.0"}
        with patch("joblib.load", return_value=mock_artifact):
            await classifier.load_model(Path("/fake/model.joblib"))
        assert classifier.model_version == "v2.0"

    async def test_load_model_uses_asyncio_to_thread(
        self, classifier: RegimeClassifier
    ) -> None:
        mock_artifact = {"model": MagicMock(), "model_version": "v1.0"}
        with patch("asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
            mock_thread.return_value = mock_artifact
            await classifier.load_model(Path("/fake/model.joblib"))
            mock_thread.assert_awaited_once()

    async def test_detect_after_load_calls_model_predict(
        self, classifier: RegimeClassifier
    ) -> None:
        mock_model = MagicMock()
        mock_artifact = {"model": mock_model, "model_version": "v1.0"}
        with patch("joblib.load", return_value=mock_artifact):
            await classifier.load_model(Path("/fake/model.joblib"))

        bars = OHLCVFactory.build_sequence(n=50)
        with patch("asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
            mock_thread.return_value = np.array([1])
            result = await classifier.detect(bars)
            assert result == RegimeLabel.TRENDING_UP
            mock_thread.assert_called()

    async def test_detect_maps_int_correctly(
        self, classifier: RegimeClassifier
    ) -> None:
        mock_model = MagicMock()
        with patch("joblib.load", return_value={"model": mock_model, "model_version": "v1.0"}):
            await classifier.load_model(Path("/fake/model.joblib"))

        bars = OHLCVFactory.build_sequence(n=50)
        label_map = {
            0: RegimeLabel.RANGING,
            1: RegimeLabel.TRENDING_UP,
            2: RegimeLabel.TRENDING_DOWN,
            3: RegimeLabel.VOLATILE,
        }
        for int_label, expected in label_map.items():
            with patch("asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
                mock_thread.return_value = np.array([int_label])
                result = await classifier.detect(bars)
                assert result == expected, f"int {int_label} should map to {expected}"

    async def test_len_bars_less_than_2_propagates_mlerror(
        self, classifier: RegimeClassifier
    ) -> None:
        """With model loaded, 1 bar should fail in engineer.compute."""
        mock_model = MagicMock()
        with patch("joblib.load", return_value={"model": mock_model, "model_version": "v1.0"}):
            await classifier.load_model(Path("/fake/model.joblib"))

        bars = OHLCVFactory.build_sequence(n=1)
        with pytest.raises((MLError, IndexError)):
            await classifier.detect(bars)
