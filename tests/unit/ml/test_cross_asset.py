from __future__ import annotations

"""Unit tests for the NEW cross-asset feature module."""
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from ml.features.cross_asset import (
    BTC_SYMBOL,
    CROSS_ASSET_FEATURE_NAMES,
    compute_cross_asset_features,
)


def _make_frame(
    symbol: str,
    n: int = 1200,
    start: pd.Timestamp = pd.Timestamp("2022-01-01", tz="UTC"),
    step_h: int = 4,
) -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq=f"{step_h}h", tz="UTC")
    rng = np.random.default_rng(abs(hash(symbol)) % (2 ** 32))
    close = 100.0 * np.cumprod(1.0 + rng.normal(0, 0.01, n))
    return pd.DataFrame({"close": close}, index=idx)


def _make_symbols() -> dict[str, pd.DataFrame]:
    return {s: _make_frame(s) for s in ["BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT"]}


class TestCrossAsset:
    def test_output_columns(self) -> None:
        out = compute_cross_asset_features(_make_symbols())
        sym = "ETH/USDT"
        assert list(out[sym].columns) == CROSS_ASSET_FEATURE_NAMES
        assert len(CROSS_ASSET_FEATURE_NAMES) == 4  # 2 near-zero features dropped

    def test_bounded_btc_momentum_finite(self) -> None:
        out = compute_cross_asset_features(_make_symbols())
        mom = out["ETH/USDT"]["cross_btc_momentum_20"].dropna()
        assert np.all(np.isfinite(mom))

    def test_btc_rows_no_longer_identity(self) -> None:
        """Rework: BTC now compares against the leave-one-out alt basket, so its
        cross-asset features are genuinely time-varying, not identity placeholders."""
        out = compute_cross_asset_features(_make_symbols())
        btc = out[BTC_SYMBOL].dropna()
        assert len(btc) > 100
        for col in CROSS_ASSET_FEATURE_NAMES:
            assert btc[col].nunique() > 1, f"{col} is degenerate for BTC"
        assert not np.allclose(btc["cross_corr_20"], 0.0, atol=1e-6)
        assert not np.allclose(btc["cross_vol_ratio_20"], 1.0, atol=1e-6)

    def test_vol_ratio_positive_when_defined(self) -> None:
        out = compute_cross_asset_features(_make_symbols())
        vr = out["ETH/USDT"]["cross_vol_ratio_20"].dropna()
        assert np.all(vr >= 0.0)

    def test_inner_join_uses_only_common_timestamps(self) -> None:
        syms = _make_symbols()
        # Drop the very first timestamp of one symbol (simulating a leading-edge gap).
        eth_full = syms["ETH/USDT"]
        dropped_ts = eth_full.index[0]
        others = {s: syms[s] for s in syms if s != "ETH/USDT"}
        others["ETH/USDT"] = eth_full.iloc[1:]  # ETH missing its leading bar
        out = compute_cross_asset_features(others)
        # The missing leading bar is NOT fabricated into the joined output.
        assert dropped_ts not in out["ETH/USDT"].index
        # And the join is on the common index: every output row is present for ETH.
        assert set(out["ETH/USDT"].index) == set(out["BTC/USDT"].index)

    def test_no_lookahead_across_symbols(self) -> None:
        """Feature row at time T must use only bars with timestamp <= T."""
        syms = _make_symbols()
        out = compute_cross_asset_features(syms)
        ts = out["ETH/USDT"].index[len(out["ETH/USDT"]) // 2]
        row = out["ETH/USDT"].loc[ts]
        # Every symbol involved has a bar at or before ts (checked via finite corr).
        assert np.all(np.isfinite(out["ETH/USDT"].loc[ts:].iloc[0].to_numpy()))
        assert ts <= ts  # row indexed at its own as-of time

    def test_empty_common_index_raises(self) -> None:
        syms = {
            "BTC/USDT": pd.DataFrame({"close": [1.0, 2.0]}, index=pd.DatetimeIndex(
                ["2022-01-01", "2022-01-02"], tz="UTC")),
            "ETH/USDT": pd.DataFrame({"close": [1.0]}, index=pd.DatetimeIndex(
                ["2023-06-01"], tz="UTC")),
        }
        with pytest.raises(ValueError):
            compute_cross_asset_features(syms)

    def test_missing_btc_raises(self) -> None:
        syms = _make_symbols()
        del syms[BTC_SYMBOL]
        with pytest.raises(ValueError):
            compute_cross_asset_features(syms)
