from __future__ import annotations

"""Cross-asset divergence features — reworked with a leave-one-out basket reference.

Purpose
-------
The existing ``ml.features.engineer.FeatureEngineer`` computes 21 single-symbol /
single-timeframe technical features and is intentionally NOT modified. This module
provides an independent computation path that JOINS multiple parquet files across
all 5 symbols at 4h to produce *cross-asset divergence* features.

Rework (decisive-pass change, prior investigation finding 1)
------------------------------------------------------------
The original implementation anchored every non-BTC symbol against BTC, which gave
BTC's own rows degenerate "identity" values (correlation=1, spread=0, vol-ratio=1
were replaced by 0/0/1 placeholders for BTC — near-constant inputs). Those
degenerate BTC rows were shown to inflate the combined config's apparent
advantage (BTC-excluded robustness check collapsed the win from 4/4 to 1/4 folds).

New reference: for EACH symbol at each timestamp, divergence features are computed
against the equal-weighted average of the OTHER 4 symbols (leave-one-out basket).
Every symbol's features — including BTC's — are therefore genuinely time-varying.

Two near-zero-importance features (prior finding 2) were dropped:
  ``cross_return_spread_4``  (permutation rank 29/34)
  ``cross_return_spread_20`` (rank 33/34; was also a literal duplicate of
                              ``cross_rel_strength_20``).
The 4 remaining cross-asset features are kept (renamed semantics below).

Leakage guarantee (unchanged)
-----------------------------
All features are computed per 4h timestamp using ONLY same-or-earlier *closed*
bars across all symbols. In particular:
  - The 5 symbols are joined on their COMMON 4h timestamp set (intersection), so a
    feature row at timestamp ``T`` exists only if every symbol has a bar that
    closed at ``T``. No bar from after ``T`` is ever used.
  - The leave-one-out basket at ``T`` uses each other symbol's bar that closed at
    ``T`` (same already-closed bar — backward-looking by construction).
  - Rolling windows use only bars with timestamp ``<= T`` (trailing, backward-looking).
  - Repeat: inner-join on common timestamps — never forward-fill, never
    backfill, never interpolate a missing bar.
"""

import numpy as np
import pandas as pd

# Retained for backward compatibility with existing diagnostic callers; the
# reference symbol is no longer a fixed anchor — each symbol compares against the
# leave-one-out basket of the OTHER symbols.
BTC_SYMBOL: str = "BTC/USDT"

CROSS_ASSET_FEATURE_NAMES: list[str] = [
    "cross_corr_20",           # rolling 20-bar Pearson corr(target log_ret, basket log_ret)
    "cross_rel_strength_20",   # rolling sum target log_ret - rolling sum basket log_ret (20-bar)
    "cross_vol_ratio_20",      # realized_vol_14(target) / realized_vol_14(basket) (relative vol)
    "cross_btc_momentum_20",   # rolling 20-bar sum of the basket log_ret (rest-of-market context)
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

    For each symbol ``s``, the reference is the equal-weighted average of the
    OTHER symbols' log returns (leave-one-out basket), so every symbol — including
    BTC — gets genuinely time-varying divergence features.

    Args:
        per_symbol_close: mapping ``symbol -> DataFrame`` indexed by an ascending
            UTC-aware DatetimeIndex (the symbol's full 4h bar open timestamps),
            containing at least a ``close`` column. All dataFrames share the same
            timeframe (4h). At least 2 symbols are required to form a basket.
        btc_symbol: retained for backward compatibility only; no longer used as a
            fixed anchor (the reference is the leave-one-out basket of the other
            symbols). Must still be present in ``per_symbol_close``.
        corr_window: rolling window (bars) for return correlation.
        spread_short / spread_long: rolling windows (bars) for return spreads
            (``spread_short`` is unused by the current 4-feature set but retained
            for signature compatibility).
        vol_window: rolling window (bars) for realized volatility.

    Returns:
        dict mapping each symbol to a DataFrame on the COMMON timestamp index with
        ``CROSS_ASSET_FEATURE_NAMES`` columns. No symbol receives identity/neutral
        placeholder values — every feature is computed against the basket.

    Raises:
        ValueError: if fewer than 2 symbols are provided, or if the common
            timestamp index is empty.
    """
    if len(per_symbol_close) < 2:
        raise ValueError("need at least 2 symbols to form a leave-one-out basket")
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

    log_ret: dict[str, pd.Series] = {}
    for sym, df in per_symbol_close.items():
        close = df["close"].reindex(common_idx)
        log_ret[sym] = np.log(close / close.shift(1))

    out: dict[str, pd.DataFrame] = {}
    for sym in per_symbol_close:
        others = [s for s in per_symbol_close if s != sym]
        basket_log_ret = pd.concat(
            [log_ret[s] for s in others], axis=1
        ).mean(axis=1)

        sym_log_ret = log_ret[sym]
        corr = sym_log_ret.rolling(corr_window).corr(basket_log_ret)
        sym_rvol = sym_log_ret.rolling(vol_window).std(ddof=0)
        basket_rvol = basket_log_ret.rolling(vol_window).std(ddof=0)
        vol_ratio = sym_rvol / basket_rvol.where(basket_rvol != 0)
        cols = {
            "cross_corr_20": corr,
            "cross_rel_strength_20": (
                sym_log_ret.rolling(spread_long).sum()
                - basket_log_ret.rolling(spread_long).sum()
            ),
            "cross_vol_ratio_20": vol_ratio,
            "cross_btc_momentum_20": basket_log_ret.rolling(spread_long).sum(),
        }
        frame = pd.DataFrame(cols, index=common_idx)
        out[sym] = frame[CROSS_ASSET_FEATURE_NAMES]
    return out
