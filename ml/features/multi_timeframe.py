from __future__ import annotations

"""Multi-timeframe momentum features.

Folds 1h and 1d trend/momentum context onto each 4h bar without look-ahead,
using close-time as-of merging. Each 4h row uses only the most recent 1h/daily
bar whose close_time <= 4h close_time (see verify script + report).
"""

import numpy as np
import pandas as pd
from datetime import timedelta


MULTI_TF_FEATURE_NAMES: list[str] = [
    "mtf_1h_return_24",
    "mtf_1h_sma_slope_20",
    "mtf_1h_rsi_14",
    "mtf_1d_return",
    "mtf_1d_sma_slope_14",
    "mtf_1d_rsi_14",
    "mtf_1d_dist_sma_20",
]


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.where(avg_loss != 0)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.where(avg_loss != 0, 100.0)
    rsi[avg_gain.isna() | avg_loss.isna()] = np.nan
    return rsi


def _sma(close: pd.Series, period: int) -> pd.Series:
    return close.rolling(period).mean()


def _sma_slope(close: pd.Series, period: int, lag: int) -> pd.Series:
    sma = _sma(close, period)
    return sma / sma.shift(lag) - 1.0


def _build_1h_features(df_1h: pd.DataFrame) -> pd.DataFrame:
    close = df_1h["close"]
    log_ret = np.log(close / close.shift(1))
    out = pd.DataFrame(index=df_1h.index)
    out["close_time"] = df_1h.index + timedelta(hours=1)
    out["mtf_1h_return_24"] = log_ret.rolling(24).sum()
    out["mtf_1h_sma_slope_20"] = _sma_slope(close, 20, 20)
    out["mtf_1h_rsi_14"] = _rsi(close, 14)
    return out


def _build_1d_features(df_1d: pd.DataFrame) -> pd.DataFrame:
    close = df_1d["close"]
    log_ret = np.log(close / close.shift(1))
    out = pd.DataFrame(index=df_1d.index)
    out["close_time"] = df_1d.index + timedelta(days=1)
    out["mtf_1d_return"] = log_ret
    out["mtf_1d_sma_slope_14"] = _sma_slope(close, 14, 14)
    out["mtf_1d_rsi_14"] = _rsi(close, 14)
    out["mtf_1d_dist_sma_20"] = close / _sma(close, 20) - 1.0
    return out


def _fold_asof(left: pd.DataFrame, right: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    cols = ["close_time"] + feature_cols
    # Normalize the as-of key to a common resolution (ns, UTC) on BOTH frames.
    # left comes from Python-datetime indices (us) and right from to_datetime (ns);
    # merge_asof requires matching dtype resolutions.
    left_k = left.assign(**{"__k": left["close_time"].astype("datetime64[ns, UTC]")})
    right_k = right[cols].assign(**{"__k": right["close_time"].astype("datetime64[ns, UTC]")})
    out = pd.merge_asof(
        left_k, right_k,
        left_on="__k", right_on="__k", direction="backward", allow_exact_matches=True,
    )
    return out.set_index(left.index)[feature_cols]


def compute_multi_timeframe_features(
    df_4h: pd.DataFrame, df_1h: pd.DataFrame, df_1d: pd.DataFrame,
) -> pd.DataFrame:
    feats_1h = _build_1h_features(df_1h)
    feats_1d = _build_1d_features(df_1d)
    left = pd.DataFrame(index=df_4h.index)
    left["close_time"] = df_4h.index + timedelta(hours=4)
    folded_1h = _fold_asof(left, feats_1h, MULTI_TF_FEATURE_NAMES[:3])
    folded_1d = _fold_asof(left, feats_1d, MULTI_TF_FEATURE_NAMES[3:])
    result = folded_1h.join(folded_1d)
    return result[list(MULTI_TF_FEATURE_NAMES)]


def trace_asof_mapping(
    df_4h: pd.DataFrame, df_1h: pd.DataFrame, df_1d: pd.DataFrame,
    sample_4h_timestamps: list[pd.Timestamp],
) -> list[dict]:
    feats_1h = _build_1h_features(df_1h)
    feats_1d = _build_1d_features(df_1d)
    records: list[dict] = []
    for ts in sample_4h_timestamps:
        ts = pd.Timestamp(ts)
        close_4h = ts + timedelta(hours=4)
        mask_1h = feats_1h["close_time"] <= close_4h
        if mask_1h.any():
            m1h = feats_1h[mask_1h].iloc[-1]
            c1h, o1h = m1h["close_time"], m1h.name
        else:
            c1h, o1h = None, None
        mask_1d = feats_1d["close_time"] <= close_4h
        if mask_1d.any():
            m1d = feats_1d[mask_1d].iloc[-1]
            c1d, o1d = m1d["close_time"], m1d.name
        else:
            c1d, o1d = None, None
        records.append({
            "4h_open": ts, "4h_close": close_4h,
            "matched_1h_bar_open": o1h, "matched_1h_close_time": c1h,
            "matched_1d_bar_open": o1d, "matched_1d_close_time": c1d,
            "leak_ok_1h": c1h is None or c1h <= close_4h,
            "leak_ok_1d": c1d is None or c1d <= close_4h,
        })
    return records
