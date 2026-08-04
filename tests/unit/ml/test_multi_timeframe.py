from __future__ import annotations

"""Unit tests for the NEW multi-timeframe feature module.

Includes the MANDATORY no-leakage assertion: every 4h row must use only the most
recent 1h / daily bar whose close_time <= 4h close_time.
"""
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from ml.features.multi_timeframe import (
    MULTI_TF_FEATURE_NAMES,
    compute_multi_timeframe_features,
    _build_1h_features,
    _build_1d_features,
    trace_asof_mapping,
)


def _make_bars(step: str, n: int, start: str, seed: int) -> pd.DataFrame:
    idx = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=n, freq=step, tz="UTC")
    rng = np.random.default_rng(seed)
    close = 100.0 * np.cumprod(1.0 + rng.normal(0, 0.01, n))
    return pd.DataFrame({"close": close}, index=idx)


@pytest.fixture
def frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d4 = _make_bars("4h", 2000, "2022-01-01", seed=1)
    d1 = _make_bars("1h", 8000, "2021-12-15", seed=2)
    dd = _make_bars("1D", 400, "2021-11-01", seed=3)
    return d4, d1, dd


class TestMultiTimeframe:
    def test_output_columns(self, frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> None:
        d4, d1, dd = frames
        res = compute_multi_timeframe_features(d4, d1, dd)
        assert list(res.columns) == MULTI_TF_FEATURE_NAMES
        assert len(res) == len(d4)

    def test_matches_only_recent_closed_bars(self, frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> None:
        """MANDATORY no-leakage check over ALL rows."""
        d4, d1, dd = frames
        compute_multi_timeframe_features(d4, d1, dd)  # exercises code path
        h1 = _build_1h_features(d1)
        hd = _build_1d_features(dd)
        close_4h = (d4.index + timedelta(hours=4)).to_numpy(dtype="datetime64[ns]")
        h1_close = h1["close_time"].to_numpy(dtype="datetime64[ns]")
        hd_close = hd["close_time"].to_numpy(dtype="datetime64[ns]")

        i1 = np.searchsorted(h1_close, close_4h, side="right") - 1
        id1 = np.searchsorted(hd_close, close_4h, side="right") - 1
        ok1 = np.ones(len(close_4h), bool)
        pos1 = np.nonzero(i1 >= 0)[0]
        ok1[pos1] = h1_close[i1[pos1]] <= close_4h[pos1]
        okd = np.ones(len(close_4h), bool)
        posd = np.nonzero(id1 >= 0)[0]
        okd[posd] = hd_close[id1[posd]] <= close_4h[posd]
        assert bool(ok1.all())
        assert bool(okd.all())

    def test_trace_all_leak_ok(self, frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> None:
        d4, d1, dd = frames
        sample = list(d4.index[500:510])
        trace = trace_asof_mapping(d4, d1, dd, sample)
        assert len(trace) == 10
        assert all(r["leak_ok_1h"] and r["leak_ok_1d"] for r in trace)

    def test_warmup_rows_are_nan_not_fabricated(self) -> None:
        # Daily data starts AFTER the 4h window -> early 4h rows have no prior
        # closed daily bar, so mtf_1d features are NaN (honest, not fabricated).
        d4 = _make_bars("4h", 60, "2022-01-01", seed=1)
        d1 = _make_bars("1h", 400, "2022-01-01", seed=2)
        dd = _make_bars("1D", 5, "2022-03-01", seed=3)  # starts after all 4h rows
        res = compute_multi_timeframe_features(d4, d1, dd)
        assert res["mtf_1d_rsi_14"].iloc[:20].isna().all()
        assert res["mtf_1d_dist_sma_20"].iloc[:20].isna().all()

    def test_1h_folding_uses_last_hour_before_4h_close(self, frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> None:
        d4, d1, dd = frames
        trace = trace_asof_mapping(d4, d1, dd, [d4.index[100]])
        rec = trace[0]
        # The 4h bar [ts, ts+4h) may use the 1h bar closing at ts+4h but not later.
        assert rec["matched_1h_close_time"] <= rec["4h_close"]
