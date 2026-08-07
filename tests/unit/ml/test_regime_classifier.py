from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import patch

import numpy as np
import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.enums import RegimeLabel, Timeframe
from infrastructure.types import OHLCV
from ml.features.engineer import FeatureEngineer
from ml.models.regime import RULE_MODEL_VERSION, RegimeClassifier
from ml.training.dataset import DatasetBuilder
from tests.factories import OHLCVFactory


def _bars(n: int = 30) -> list[OHLCV]:
    """A flat 30-bar series with a controllable last 20-bar pct change."""
    ts = datetime(2024, 1, 1, tzinfo=timezone.utc)
    bars: list[OHLCV] = []
    for i in range(n):
        if i == n - 1:
            close = Decimal("110.0")  # last close up vs close[-21]
        elif i == n - 21:
            close = Decimal("100.0")  # reference 20 bars back
        else:
            close = Decimal("100.0")
        bars.append(
            OHLCV(
                symbol="BTC/USDT",
                timeframe=Timeframe.H1,
                timestamp=ts,
                open=Decimal("100"),
                high=Decimal("200"),
                low=Decimal("90"),
                close=close,
                volume=Decimal("1000"),
            )
        )
    return bars


def _crafted_features(n: int, adx: float, vol: float) -> np.ndarray:
    """A feature matrix whose last row carries the requested ADX/vol columns."""
    feats = np.zeros((n, 21), dtype=np.float32)
    feats[-1, 15] = adx  # ADX_14
    feats[-1, 20] = vol  # realized_volatility
    return feats


class TestRuleRegimeClassifier:
    @pytest.fixture
    def config(self) -> N1V2Config:
        return N1V2Config()

    @pytest.fixture
    def engineer(self) -> FeatureEngineer:
        return FeatureEngineer()

    @pytest.fixture
    def classifier(self, engineer: FeatureEngineer, config: N1V2Config) -> RegimeClassifier:
        return RegimeClassifier(engineer, config)

    async def test_model_version_is_rule_version(self, classifier: RegimeClassifier) -> None:
        assert classifier.model_version == RULE_MODEL_VERSION

    async def test_detect_empty_features_returns_unknown(
        self, classifier: RegimeClassifier
    ) -> None:
        bars = _bars()
        with patch.object(classifier._engineer, "compute", return_value=np.zeros((0, 21))):
            assert await classifier.detect(bars) == RegimeLabel.UNKNOWN

    async def test_detect_trending_up(self, classifier: RegimeClassifier) -> None:
        bars = _bars()  # last close (110) > close[-21] (100) -> pct > 0
        with patch.object(
            classifier._engineer, "compute", return_value=_crafted_features(30, adx=30.0, vol=0.01)
        ):
            assert await classifier.detect(bars) == RegimeLabel.TRENDING_UP

    async def test_detect_trending_down(self, classifier: RegimeClassifier) -> None:
        bars = _bars()
        # Flip last close below the 20-bar-back reference for a negative pct.
        bars[-1] = bars[-1].__class__(
            **{**vars(bars[-1]), "close": Decimal("90.0")}  # type: ignore[arg-type]
        )
        with patch.object(
            classifier._engineer, "compute", return_value=_crafted_features(30, adx=30.0, vol=0.01)
        ):
            assert await classifier.detect(bars) == RegimeLabel.TRENDING_DOWN

    async def test_detect_volatile_not_trending(self, classifier: RegimeClassifier) -> None:
        bars = _bars()
        # ADX below threshold -> not trending; vol above threshold -> VOLATILE.
        with patch.object(
            classifier._engineer, "compute", return_value=_crafted_features(30, adx=10.0, vol=0.05)
        ):
            assert await classifier.detect(bars) == RegimeLabel.VOLATILE

    async def test_detect_ranging(self, classifier: RegimeClassifier) -> None:
        bars = _bars()
        # Both below thresholds -> RANGING.
        with patch.object(
            classifier._engineer, "compute", return_value=_crafted_features(30, adx=10.0, vol=0.01)
        ):
            assert await classifier.detect(bars) == RegimeLabel.RANGING

    async def test_detect_trending_takes_priority_over_volatile(
        self, classifier: RegimeClassifier
    ) -> None:
        bars = _bars()  # pct > 0
        # High ADX and high vol -> TRENDING_UP wins (ADX takes priority over VOLATILE).
        with patch.object(
            classifier._engineer, "compute", return_value=_crafted_features(30, adx=30.0, vol=0.05)
        ):
            assert await classifier.detect(bars) == RegimeLabel.TRENDING_UP

    async def test_detect_insufficient_history_is_not_trending(
        self, classifier: RegimeClassifier
    ) -> None:
        # Fewer than 21 bars -> pct forced to 0 and adx zeroed regardless of the
        # crafted column, so high ADX must NOT yield a trending label.
        bars = _bars(n=15)
        with patch.object(
            classifier._engineer, "compute", return_value=_crafted_features(15, adx=30.0, vol=0.01)
        ):
            assert await classifier.detect(bars) == RegimeLabel.RANGING

    async def test_detect_matches_label_regime_rule(
        self, config: N1V2Config, engineer: FeatureEngineer
    ) -> None:
        """The served rule equals `DatasetBuilder._label_regime` on the last bar.

        This is the equivalence the RF->rule substitution was measured against
        (0 differing trades across the primary + Q1-2026 windows): the deployed
        rule must reproduce the training rule exactly on real engineered bars.
        """
        classifier = RegimeClassifier(engineer, config)
        labeler = DatasetBuilder(data_dir="historical_data", config=config)
        bars = OHLCVFactory.build_sequence(n=80)
        feats = engineer.compute(bars)
        close = np.array([float(b.close) for b in bars], dtype=np.float64)
        rule_int = int(labeler._label_regime(feats, close)[-1])
        expected = {
            0: RegimeLabel.RANGING,
            1: RegimeLabel.TRENDING_UP,
            2: RegimeLabel.TRENDING_DOWN,
            3: RegimeLabel.VOLATILE,
        }[rule_int]
        assert await classifier.detect(bars) == expected
