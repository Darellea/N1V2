from __future__ import annotations

from decimal import Decimal

import numpy as np
import pytest

from infrastructure.exceptions import MLError
from infrastructure.types import OHLCV
from ml.features.engineer import FeatureEngineer
from tests.factories import OHLCVFactory


class TestFeatureEngineer:
    @pytest.fixture
    def engineer(self) -> FeatureEngineer:
        return FeatureEngineer()

    def test_feature_names_length(self, engineer: FeatureEngineer) -> None:
        assert len(engineer.feature_names) == 21

    def test_feature_names_is_list_of_strings(self, engineer: FeatureEngineer) -> None:
        assert isinstance(engineer.feature_names, list)
        assert all(isinstance(n, str) for n in engineer.feature_names)

    def test_compute_returns_float32(self, engineer: FeatureEngineer) -> None:
        bars = OHLCVFactory.build_sequence(n=50)
        result = engineer.compute(bars)
        assert result.dtype == np.float32

    def test_compute_shape_with_50_bars(self, engineer: FeatureEngineer) -> None:
        bars = OHLCVFactory.build_sequence(n=50)
        result = engineer.compute(bars)
        assert result.shape == (50, 21)

    def test_compute_no_nan_in_output(self, engineer: FeatureEngineer) -> None:
        bars = OHLCVFactory.build_sequence(n=50)
        result = engineer.compute(bars)
        assert not np.any(np.isnan(result))

    def test_compute_less_than_2_bars_raises(self, engineer: FeatureEngineer) -> None:
        bars = OHLCVFactory.build_sequence(n=1)
        with pytest.raises(MLError):
            engineer.compute(bars)

    def test_compute_no_decimal_in_output(self, engineer: FeatureEngineer) -> None:
        bars = OHLCVFactory.build_sequence(n=50)
        result = engineer.compute(bars)
        assert result.dtype == np.float32
        first_row = result[0].tolist()
        assert not any(isinstance(v, Decimal) for v in first_row)

    def test_compute_no_lookahead(self, engineer: FeatureEngineer) -> None:
        """Feature at index i should only depend on bars[0..i]."""
        bars = OHLCVFactory.build_sequence(n=70)
        result = engineer.compute(bars)
        for cutoff in range(50, 70):
            truncated = bars[:cutoff]
            partial = engineer.compute(truncated)
            assert np.allclose(result[:cutoff], partial, equal_nan=True), (
                f"Lookahead detected at cutoff {cutoff}"
            )

    def test_compute_50_bars_all_features_nonzero_for_last_bar(
        self, engineer: FeatureEngineer
    ) -> None:
        bars = OHLCVFactory.build_sequence(n=50)
        result = engineer.compute(bars)
        last_row = result[-1]
        assert np.all(last_row != 0.0), "Last bar features should be non-zero"

    def test_compute_2_bars_raises(self, engineer: FeatureEngineer) -> None:
        """2 bars is insufficient for period-based features."""
        bars = OHLCVFactory.build_sequence(n=2)
        with pytest.raises((MLError, IndexError)):
            engineer.compute(bars)
