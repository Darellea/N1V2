"""Fixtures for integration and e2e tests — parquet files and model stubs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from tests.factories import OHLCVFactory


@pytest.fixture(scope="session")
def fixture_parquet_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Session-scoped fixture: generates a parquet file with 200 bars for BTC/USDT, 1h."""
    bars = OHLCVFactory.build_sequence(n=200)
    records = [
        {
            "timestamp": b.timestamp,
            "open": float(b.open),
            "high": float(b.high),
            "low": float(b.low),
            "close": float(b.close),
            "volume": float(b.volume),
        }
        for b in bars
    ]
    df = pd.DataFrame(records)
    tmp_dir = tmp_path_factory.mktemp("fixture_parquet")
    path = tmp_dir / "BTC_USDT_1h.parquet"
    df.to_parquet(path, index=False)
    return path


@pytest.fixture()
def fixture_model_stub(mocker):
    """Function-scoped fixture: patches joblib.load to return a minimal RandomForestClassifier stub."""
    rng = np.random.RandomState(42)
    X = rng.rand(10, 5)
    y = (rng.rand(10) > 0.5).astype(int)
    stub = RandomForestClassifier(n_estimators=1, random_state=42)
    stub.fit(X, y)
    mocker.patch("joblib.load", return_value=stub)
    return stub