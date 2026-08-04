from __future__ import annotations

"""Cross-asset divergence features — NEW, separate from the existing FeatureEngineer.

Purpose
-------
The existing ``ml.features.engineer.FeatureEngineer`` computes 21 single-symbol /
single-timeframe technical features and is intentionally NOT modified. This module
provides an independent computation path that JOINS multiple parquet files across
all 5 symbols at 4h to produce *cross-asset divergence* features (alt-vs-BTC):
relative strength, rolling return correlation, return spreads and a relative
volatility ratio.

Leakage guarantee
-----------------
All features are computed per 4h timestamp using ONLY same-or-earlier *closed*
bars across all symbols. In particular:
  - The 5 symbols are joined on their COMMON 4h timestamp set (intersection), so a
    feature row at timestamp ``T`` exists only if every symbol has a bar that
    closed at ``T``. No bar from after ``T`` is ever used.
  - Rolling windows use only bars with timestamp ``<= T`` (trailing, backward-looking).
  - Repeat: inner-join on common timestamps — never forward-fill, never
    backfill, never interpolate a missing bar.
"""

import numpy as np
import pandas as pd

# BTC symbol string used as the cross-asset reference (matches SYMBOLS in the
# triple-barrier experiment).
BTC_SYMBOL: str = "BTC/USDT"

CROSS_ASSET_FEATURE_NAMES: list[str] = [
    "cross_corr_20",          # rolling 20-bar Pearson corr(target log_ret, BTC log_ret)
    "cross_rel_strength_20",  # rolling sum target log_ret - rolling sum BTC log_ret (20-bar)
    "cross_return_spread_4",  # (rolling sum target log_ret, 4) - (rolling sum BTC log_ret, 4)
    "cross_return_spread_20",  # same as above at 20 bars
    "cross_vol_ratio_20",     # realized_vol_14(target) / realized_vol_14(BTC) (relative vol)
    "cross_btc_momentum_20",  # BTC rolling 20-bar log return (shared market/beta context)
]


def compute_cross_asset_features(
    per_symbol_close: dict[str, pd.DataFrame],
    btc_symbol: str = BTC_SYMBOL,
    corr_window: int = 20,
    spread_short: int = 4,
    spread_long: int = 20,
    vol_window: int = 14,
) -> dict[str, pd.DataFrame]:
    """Compute cross-asset divergence features on the COMMON 4h timestamp index.

    Args:
        per_symbol_close: mapping ``symbol -> DataFrame`` indexed by an ascending
            UTC-aware DatetimeIndex (the symbol's full 4h bar open timestamps),
            containing at least a ``close`` column. All dataFrames share the same
            timeframe (4h).
        btc_symbol: the reference symbol used for the cross-asset comparison.
        corr_window: rolling window (bars) for return correlation.
        spread_short / spread_long: rolling windows (bars) for return spreads.
        vol_window: rolling window (bars) for realized volatility.

    Returns:
        dict mapping each symbol to a DataFrame on the COMMON timestamp index with
        ``CROSS_ASSET_FEATURE_NAMES`` columns. For the reference BTC symbol, the
        alt-vs-BTC features are set to neutral/identity values (corr=0, spreads=0,
        rel_strength=0, vol_ratio=1) because "target vs itself" is undefined; only
        ``cross_btc_momentum_20`` carries the real BTC context for every symbol.

    Raises:
        ValueError: if any symbol is missing from ``per_symbol_close`` or if the
            common timestamp index is empty.
    """
    if btc_symbol not in per_symbol_close:
        raise ValueError(f"BTC reference symbol {btc_symbol!r} missing from input")

    # Align all symbols on the common set of 4h timestamps (inner join).
    common_idx = per_symbol_close[btc_symbol].index
    for sym, df in per_symbol_close.items():
        if df.empty:
            raise ValueError(f"symbol {sym!r} has empty data")
        common_idx = common_idx.intersection(df.index)
    if len(common_idx) == 0:
        raise ValueError("No common 4h timestamps across the provided symbols")

    btc_close = per_symbol_close[btc_symbol]["close"].reindex(common_idx)
    btc_log_ret = np.log(btc_close / btc_close.shift(1))
    btc_mom20 = btc_log_ret.rolling(spread_long).sum()
    btc_rvol = btc_log_ret.rolling(vol_window).std(ddof=0)

    out: dict[str, pd.DataFrame] = {}
    for sym in per_symbol_close:
        close = per_symbol_close[sym]["close"].reindex(common_idx)
        sym_log_ret = np.log(close / close.shift(1))

        if sym == btc_symbol:
            # Target == BTC: undefined self-comparison -> neutral/identity values.
            cols = {
                "cross_corr_20": pd.Series(0.0, index=common_idx),
                "cross_rel_strength_20": pd.Series(0.0, index=common_idx),
                "cross_return_spread_4": pd.Series(0.0, index=common_idx),
                "cross_return_spread_20": pd.Series(0.0, index=common_idx),
                "cross_vol_ratio_20": pd.Series(1.0, index=common_idx),
                "cross_btc_momentum_20": btc_mom20,
            }
        else:
            corr = sym_log_ret.rolling(corr_window).corr(btc_log_ret)
            sym_rvol = sym_log_ret.rolling(vol_window).std(ddof=0)
            vol_ratio = sym_rvol / btc_rvol.where(btc_rvol != 0)
            cols = {
                "cross_corr_20": corr,
                "cross_rel_strength_20": (
                    sym_log_ret.rolling(spread_long).sum()
                    - btc_log_ret.rolling(spread_long).sum()
                ),
                "cross_return_spread_4": (
                    sym_log_ret.rolling(spread_short).sum()
                    - btc_log_ret.rolling(spread_short).sum()
                ),
                "cross_return_spread_20": (
                    sym_log_ret.rolling(spread_long).sum()
                    - btc_log_ret.rolling(spread_long).sum()
                ),
                "cross_vol_ratio_20": vol_ratio,
                "cross_btc_momentum_20": btc_mom20,
            }

        frame = pd.DataFrame(cols, index=common_idx)
        out[sym] = frame[CROSS_ASSET_FEATURE_NAMES]
    return out
