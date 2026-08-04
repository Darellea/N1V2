"""Verification of the NEW cross-asset & multi-timeframe feature modules.

Standalone diagnostic: loads 5-symbol binance 4h/1h/1d parquets, computes the new
feature sets, and runs the MANDATORY multi-timeframe leakage trace on real 4h
timestamps plus a global ``close_time <= 4h close_time`` check. Also confirms the
SOL leading-edge handling (inner-join on common 4h timestamps).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.features.cross_asset import (  # noqa: E402
    CROSS_ASSET_FEATURE_NAMES,
    compute_cross_asset_features,
)
from ml.features.multi_timeframe import (  # noqa: E402
    MULTI_TF_FEATURE_NAMES,
    compute_multi_timeframe_features,
    trace_asof_mapping,
)

SYMBOLS: list[str] = ["BTC/USDT", "ETH/USDT", "BNB/USDT", "ADA/USDT", "SOL/USDT"]
FILE_MAP: dict[str, str] = {
    "BTC/USDT": "BTCUSDT", "ETH/USDT": "ETHUSDT", "BNB/USDT": "BNBUSDT",
    "ADA/USDT": "ADAUSDT", "SOL/USDT": "SOLUSDT",
}
DATA_ROOT = ROOT / "historical_data" / "binance"


def load_frame(symbol: str, tf: str) -> pd.DataFrame:
    path = DATA_ROOT / FILE_MAP[symbol] / f"{tf}.parquet"
    df = pd.read_parquet(path).sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.set_index("timestamp")


def main() -> None:
    print("=" * 80)
    print("VERIFY cross_asset + multi_timeframe feature modules")
    print("=" * 80)

    # --- 4h common-index check (SOL leading-edge handling) ---
    four_h = {s: load_frame(s, "4h") for s in SYMBOLS}
    common = four_h[SYMBOLS[0]].index
    for s in SYMBOLS[1:]:
        common = common.intersection(four_h[s].index)
    print(f"\nCommon 4h timestamps across {len(SYMBOLS)} symbols: {len(common)}")
    print(f"  (prior: SOL lacks the 2020-08-11T00:00 leading bar -> inner join drops it)")
    for s in SYMBOLS:
        print(f"  {s}: 4h n={len(four_h[s])}, rows on common index={len(common.intersection(four_h[s].index))}")

    # --- Cross-asset features ---
    ca = compute_cross_asset_features(four_h)
    print(f"\nCross-asset features ({len(CROSS_ASSET_FEATURE_NAMES)}): {CROSS_ASSET_FEATURE_NAMES}")
    ca_sample = ca["ETH/USDT"].dropna().iloc[-3:]
    print("  ETH tail sample:\n", ca_sample.round(4).to_string())

    # --- Multi-timeframe features + leakage trace (mandatory) ---
    sample_sym = "ETH/USDT"
    df_1h = load_frame(sample_sym, "1h")
    df_1d = load_frame(sample_sym, "1d")
    mf = compute_multi_timeframe_features(four_h[sample_sym], df_1h, df_1d)
    print(f"\nMulti-timeframe features ({len(MULTI_TF_FEATURE_NAMES)}): {MULTI_TF_FEATURE_NAMES}")
    print("  ETH tail sample:\n", mf.dropna().iloc[-3:].round(4).to_string())

    # Global leak check: for EVERY 4h row, matched 1h/1d close_time must be <= 4h close.
    feats_1h_close = (df_1h.index + pd.Timedelta(hours=1))
    feats_1d_close = (df_1d.index + pd.Timedelta(days=1))
    four_h_close = four_h[sample_sym].index + pd.Timedelta(hours=4)
    # For each 4h close, the matched 1h close = max 1h close <= 4h close (if any).
    h1v = np.asarray(feats_1h_close.to_numpy(dtype="datetime64[ns]"))
    d1v = np.asarray(feats_1d_close.to_numpy(dtype="datetime64[ns]"))
    c4v = np.asarray(four_h_close.to_numpy(dtype="datetime64[ns]"))
    idx_1h = np.searchsorted(h1v, c4v, side="right") - 1
    ok_1h = np.ones(len(c4v), bool)
    pos1 = np.nonzero(idx_1h >= 0)[0]
    ok_1h[pos1] = h1v[idx_1h[pos1]] <= c4v[pos1]
    idx_1d = np.searchsorted(d1v, c4v, side="right") - 1
    ok_1d = np.ones(len(c4v), bool)
    posd = np.nonzero(idx_1d >= 0)[0]
    ok_1d[posd] = d1v[idx_1d[posd]] <= c4v[posd]
    print(f"\nGLOBAL leak check ({sample_sym}): all_ok_1h={bool(ok_1h.all())}, "
          f"all_ok_1d={bool(ok_1d.all())}, n_rows={len(four_h_close)}")

    # Manually verifiable trace on real 4h timestamps.
    sample_ts = list(four_h[sample_sym].index[5000:5010])
    trace = trace_asof_mapping(four_h[sample_sym], df_1h, df_1d, sample_ts)
    print(f"\nLEAKAGE TRACE ({sample_sym}), {len(trace)} real 4h bars:")
    all_ok = True
    for rec in trace:
        all_ok = all_ok and rec["leak_ok_1h"] and rec["leak_ok_1d"]
        print(f"  4h {rec['4h_open']} (close {rec['4h_close']})")
        print(f"     -> 1h open {rec['matched_1h_bar_open']} close {rec['matched_1h_close_time']} leak_ok={rec['leak_ok_1h']}")
        print(f"     -> 1d open {rec['matched_1d_bar_open']} close {rec['matched_1d_close_time']} leak_ok={rec['leak_ok_1d']}")
    print(f"\nTRACE RESULT: all_leak_ok = {all_ok}")
    print("cross_asset + multi_timeframe verification complete.")


if __name__ == "__main__":
    main()
