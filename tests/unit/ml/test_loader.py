from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest

from infrastructure.exceptions import MLError
from infrastructure.types import OHLCV
from ml.features.loader import MLDatasetLoader


class TestMLDatasetLoader:
    @pytest.fixture
    def loader(self) -> MLDatasetLoader:
        return MLDatasetLoader()

    def _mock_df(self, n: int = 10) -> pd.DataFrame:
        rows = []
        base = datetime(2024, 1, 1, tzinfo=timezone.utc)
        for i in range(n):
            rows.append({
                "timestamp": pd.Timestamp(base).as_unit("ns"),
                "open": 50000.0 + i * 10.0,
                "high": 50100.0 + i * 10.0,
                "low": 49900.0 + i * 10.0,
                "close": 50050.0 + i * 10.0,
                "volume": 100.0 + i,
            })
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df

    async def test_load_returns_x_and_y_tuple(self, loader: MLDatasetLoader) -> None:
        df = self._mock_df(n=100)
        with (
            patch.object(Path, "exists", return_value=True),
            patch("pandas.read_parquet", return_value=df),
        ):
            X, y = await loader.load("BTC/USDT", "1h", Path("/fake"))
        assert isinstance(X, np.ndarray)
        assert isinstance(y, np.ndarray)
        assert X.shape[0] == y.shape[0]

    async def test_load_x_shape_has_21_features(self, loader: MLDatasetLoader) -> None:
        df = self._mock_df(n=100)
        with (
            patch.object(Path, "exists", return_value=True),
            patch("pandas.read_parquet", return_value=df),
        ):
            X, y = await loader.load("BTC/USDT", "1h", Path("/fake"))
        assert X.shape[1] == 21

    async def test_y_values_are_subset_of_0_1_2_3(self, loader: MLDatasetLoader) -> None:
        df = self._mock_df(n=100)
        with (
            patch.object(Path, "exists", return_value=True),
            patch("pandas.read_parquet", return_value=df),
        ):
            X, y = await loader.load("BTC/USDT", "1h", Path("/fake"))
        unique_labels = set(y.tolist())
        assert unique_labels.issubset({0, 1, 2, 3})

    async def test_no_label_4_after_filtering(self, loader: MLDatasetLoader) -> None:
        df = self._mock_df(n=100)
        with (
            patch.object(Path, "exists", return_value=True),
            patch("pandas.read_parquet", return_value=df),
        ):
            X, y = await loader.load("BTC/USDT", "1h", Path("/fake"))
        assert 4 not in y

    async def test_file_not_found_raises_mlerror_non_retryable(self, loader: MLDatasetLoader) -> None:
        with patch.object(Path, "exists", return_value=False):
            with pytest.raises(MLError) as excinfo:
                await loader.load("BTC/USDT", "1h", Path("/fake"))
            assert excinfo.value.retryable is False

    async def test_io_error_raises_mlerror_retryable(self, loader: MLDatasetLoader) -> None:
        with (
            patch.object(Path, "exists", return_value=True),
            patch("pandas.read_parquet", side_effect=OSError("disk failure")),
        ):
            with pytest.raises(MLError) as excinfo:
                await loader.load("BTC/USDT", "1h", Path("/fake"))
            assert excinfo.value.retryable is True

    async def test_pd_read_parquet_is_mocked(self, loader: MLDatasetLoader) -> None:
        with (
            patch.object(Path, "exists", return_value=True),
            patch("pandas.read_parquet") as mock_read,
        ):
            mock_read.return_value = self._mock_df(n=50)
            await loader.load("BTC/USDT", "1h", Path("/fake"))
            mock_read.assert_called_once()
