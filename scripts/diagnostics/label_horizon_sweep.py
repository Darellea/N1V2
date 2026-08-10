"""label_horizon_sweep.py
Sweep label_forward_bars / label_return_threshold on existing Binance 4h data.
Computes binary AUC for the production 21-feature set under each config.
Strictly pre-holdout: never touches the embargo or holdout region.

Output: scripts/diagnostics/output/label_horizon_sweep.json + stdout table.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.features.engineer import FeatureEngineer  # noqa: E402
from ml.training.dataset import DatasetBuilder  # noqa: E402
from infrastructure.enums import Timeframe  # noqa: E402
from infrastructure.types import OHLCV  # noqa: E402

# Holdout geometry — mirrored from triple_barrier_experiment.py
HOLDOUT_FRACTION = 0.20
EMBARGO_BARS = 20
WARMUP_DROP = 50
RANDOM_SEED = 42

# Sweep grid
# NOTE: forward_bars < 3 is excluded because the production _label_signal
# references close[i+2] and close[i+3] for directional consistency; the
# slice arithmetic assumes forward_bars >= 3 (production default is 5).
FORWARD_BARS_GRID = [3, 5, 10, 15, 20]
THRESHOLD_GRID = [0.004, 0.008, 0.012, 0.02]

# Throwaway model hyperparams (matches production signal_filter.joblib)
N_ESTIMATORS = 100
MAX_DEPTH = 8
N_SPLITS = 3


@dataclass
class _MLCfg:
    label_forward_bars: int
    label_return_threshold: float


@dataclass
class _Cfg:
    ml: _MLCfg


def _make_config(forward_bars: int, threshold: float) -> _Cfg:
    return _Cfg(ml=_MLCfg(label_forward_bars=forward_bars, label_return_threshold=threshold))


def _make_ohlcv(row: pd.Series, symbol: str) -> OHLCV:
    return OHLCV(
        symbol=symbol,
        timeframe=Timeframe(row["timeframe"]),
        timestamp=row["timestamp"].to_pydatetime(),
        open=Decimal(str(row["open"])),
        high=Decimal(str(row["high"])),
        low=Decimal(str(row["low"])),
        close=Decimal(str(row["close"])),
        volume=Decimal(str(row["volume"])),
    )


def _load_binance_4h(data_dir: Path) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for p in sorted((data_dir / "binance").glob("*/4h.parquet")):
        sym = p.parent.name
        out[sym] = pd.read_parquet(p)
    return out


def _build_pre_holdout(
    dfs: dict[str, pd.DataFrame],
    total_bars: int,
    config: _Cfg,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute pooled (X, y) over all symbols, strictly pre-holdout."""
    holdout_start = int(total_bars * (1.0 - HOLDOUT_FRACTION))
    usable_end = holdout_start - EMBARGO_BARS  # first embargo bar
    pre_cutoff = usable_end - WARMUP_DROP  # warmup-trimmed pre-holdout length

    builder = DatasetBuilder(str(ROOT / "historical_data"), config=config)
    engineer = builder._engineer

    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []

    for sym in sorted(dfs):
        df = dfs[sym]
        bars = [_make_ohlcv(row, sym) for _, row in df.iterrows()]
        feats = engineer.compute(bars)

        # Warmup trim (features + bars)
        feats = feats[WARMUP_DROP:]
        bars = bars[WARMUP_DROP:]

        close = np.array([float(b.close) for b in bars], dtype=np.float64)
        volume = np.array([float(b.volume) for b in bars], dtype=np.float64)

        labels, usable_len = builder._label_signal(close, volume)

        n_take = min(usable_len, pre_cutoff)
        if n_take < 100:
            continue

        X_parts.append(feats[:n_take])
        y_parts.append(labels[:n_take])

    X = np.vstack(X_parts).astype(np.float32)
    y = np.concatenate(y_parts).astype(np.int32)
    return X, y, pre_cutoff


def _cv_auc(X: np.ndarray, y: np.ndarray) -> tuple[float | None, str]:
    """TimeSeriesSplit CV AUC. Returns (auc, note)."""
    if len(np.unique(y)) < 2:
        return None, "single_class_all"
    tss = TimeSeriesSplit(n_splits=N_SPLITS)
    aucs: list[float] = []
    for train_idx, test_idx in tss.split(X):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        if len(np.unique(y_te)) < 2:
            continue
        clf = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            class_weight="balanced",
        )
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)[:, 1]
        aucs.append(roc_auc_score(y_te, proba))
    if not aucs:
        return None, "no_fold_had_both_classes"
    return float(np.mean(aucs)), f"{len(aucs)}_folds"


def main() -> None:
    data_dir = ROOT / "historical_data"
    output_dir = ROOT / "scripts" / "diagnostics" / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    dfs = _load_binance_4h(data_dir)
    total_bars = min(len(df) for df in dfs.values())
    holdout_start = int(total_bars * (1.0 - HOLDOUT_FRACTION))
    usable_end = holdout_start - EMBARGO_BARS

    print("=" * 72)
    print("LABEL HORIZON SWEEP — production 21-feature set, Binance 4h")
    print(f"  symbols={sorted(dfs.keys())}  total_bars={total_bars}")
    print(f"  holdout_start={holdout_start}  usable_end={usable_end}  pre_cutoff={usable_end - WARMUP_DROP}")
    print(f"  model=RandomForest(n_estimators={N_ESTIMATORS}, max_depth={MAX_DEPTH})")
    print(f"  cv=TimeSeriesSplit(n_splits={N_SPLITS})  seed={RANDOM_SEED}")
    print("=" * 72)

    rows: list[dict] = []
    for fb in FORWARD_BARS_GRID:
        for thr in THRESHOLD_GRID:
            cfg = _make_config(fb, thr)
            X, y, pre_cutoff = _build_pre_holdout(dfs, total_bars, cfg)

            n_samples = len(y)
            pos_rate = float(np.mean(y))
            auc, note = _cv_auc(X, y)

            row = {
                "label_forward_bars": fb,
                "label_return_threshold": thr,
                "auc": round(auc, 4) if auc is not None else None,
                "n_samples": n_samples,
                "class_balance_pos_rate": round(pos_rate, 4),
                "note": note,
            }
            rows.append(row)

            auc_s = f"{auc:.4f}" if auc is not None else "N/A"
            print(
                f"  fb={fb:2d}  thr={thr:.3f}  AUC={auc_s:>7}  "
                f"n={n_samples:6d}  pos_rate={pos_rate:.3f}  [{note}]"
            )

    # Write JSON
    out = {
        "created_at": datetime.now(UTC).isoformat(),
        "data_source": "binance_4h",
        "symbols": sorted(dfs.keys()),
        "total_bars": total_bars,
        "holdout_start_bar": holdout_start,
        "usable_end_bar": usable_end,
        "pre_holdout_cutoff_warmup_trimmed": usable_end - WARMUP_DROP,
        "warmup_drop": WARMUP_DROP,
        "model": f"RandomForest(n_estimators={N_ESTIMATORS}, max_depth={MAX_DEPTH})",
        "cv": f"TimeSeriesSplit(n_splits={N_SPLITS})",
        "random_seed": RANDOM_SEED,
        "holdout_untouched": True,
        "rows": rows,
    }
    out_path = output_dir / "label_horizon_sweep.json"
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote: {out_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
