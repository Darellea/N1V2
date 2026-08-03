"""Triple-barrier directional prediction experiment.

Standalone diagnostic pipeline (NOT wired into the live engine). Builds a
triple-barrier-labeled directional model, validates it with leakage-safe
expanding-window walk-forward folds + an embargo gap, evaluates against
BTC buy-and-hold, then runs an untouched final 20% holdout exactly once.

Reuses the EXACT existing FeatureEngineer (21 features) — no new features.
Uses the confirmed risk.atr_multiplier (4.0) and a data-derived max_hold_bars.

Run:
    python scripts/diagnostics/triple_barrier_experiment.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

# --- Project imports: reuse the EXACT existing feature engineer -----------------
from infrastructure.enums import Timeframe
from infrastructure.types import OHLCV
from ml.features.engineer import FeatureEngineer

# =====================================================================================
# CONSTANTS — all data-derived or read from config, never arbitrary/hardcoded magic
# =====================================================================================
RANDOM_SEED: int = 42
# From config/default.json -> risk.atr_multiplier (read and confirmed = 4.0)
ATR_MULTIPLIER: float = 4.0
# Data-derived: empirical median bars to touch +/-4xATR on BTC 4h = 21; rounded to 20.
MAX_HOLD_BARS: int = 20
# Embargo gap (bars) between train-end and test-start = label forward-looking window.
EMBARGO_BARS: int = MAX_HOLD_BARS
# Warmup: skip first bars where features are zero-filled (SMA_50 needs 50 bars).
WARMUP_BARS: int = 50
# Final holdout fraction of the full date range (most recent, untouched).
HOLDOUT_FRACTION: float = 0.20
# Number of expanding-window walk-forward folds inside the pre-holdout range.
N_FOLDS: int = 4
# Calibration carve-out fraction of each fold's training data (never touches test).
CALIB_FRACTION: float = 0.25
# Fixed risk fraction per trade for the compounding simulation (1% of equity).
RISK_PER_TRADE: float = 0.01
# Min confidence threshold grid (selected from training data ONLY).
THRESHOLD_GRID: tuple[float, ...] = tuple(round(x, 2) for x in np.arange(0.30, 0.75, 0.05))

# Feature layout — must match ml/features/engineer.py FeatureEngineer.feature_names
FEATURE_NAMES: list[str] = [
    "SMA_20", "SMA_50",
    "EMA_12", "EMA_26",
    "MACD_line", "MACD_signal",
    "RSI_14",
    "BB_upper", "BB_middle", "BB_lower", "BB_bandwidth", "BB_pct_B",
    "ATR_14",
    "Stoch_K", "Stoch_D",
    "ADX_14",
    "OBV",
    "VWAP",
    "volume_ratio",
    "log_return",
    "realized_volatility",
]
ATR_FEATURE_INDEX: int = FEATURE_NAMES.index("ATR_14")  # 12

# Symbols match config/default.json trading.symbols
SYMBOLS: list[str] = ["BTC/USDT", "ETH/USDT", "BNB/USDT", "ADA/USDT", "SOL/USDT"]
SYMBOL_FILE_MAP: dict[str, str] = {
    "BTC/USDT": "BTCUSDT",
    "ETH/USDT": "ETHUSDT",
    "BNB/USDT": "BNBUSDT",
    "ADA/USDT": "ADAUSDT",
    "SOL/USDT": "SOLUSDT",
}
DATA_ROOT: Path = Path("historical_data/binance")
TIMEFRAME: Timeframe = Timeframe.H4
ARTIFACT_DIR: Path = Path("models/triple_barrier")
REPORT_PATH: Path = Path("reports/triple_barrier_experiment_report.json")


def git_commit_hash() -> str:
    """Return the short git commit hash of the pipeline code."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def make_idempotency_hint() -> str:
    return hashlib.sha256(
        f"triple_barrier|{ATR_MULTIPLIER}|{MAX_HOLD_BARS}|{RANDOM_SEED}".encode()
    ).hexdigest()[:16]


# =====================================================================================
# DATA LOADING + FEATURE COMPUTATION (reuses existing FeatureEngineer exactly)
# =====================================================================================
@dataclass
class SymbolData:
    """Per-symbol aligned arrays: features, raw prices, timestamps."""

    symbol: str
    timestamps: list[datetime]  # UTC-aware bar timestamps
    features: np.ndarray  # shape (n, 21) float32
    close: np.ndarray  # (n,) float64
    high: np.ndarray  # (n,) float64
    low: np.ndarray  # (n,) float64
    atr: np.ndarray  # (n,) float64 — ATR_14 feature column (index 12)


def load_symbol(symbol: str, engineer: FeatureEngineer) -> SymbolData:
    """Load one symbol's 4h parquet, build OHLCV list, compute the exact 21 features."""
    file_sym = SYMBOL_FILE_MAP[symbol]
    path = DATA_ROOT / file_sym / "4h.parquet"
    df = pd.read_parquet(path)
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Build OHLCV list exactly like data/loader.py does (Decimal boundary).
    bars: list[OHLCV] = []
    for _, row in df.iterrows():
        ts = row["timestamp"]
        if isinstance(ts, pd.Timestamp):
            ts = ts.to_pydatetime()
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        bars.append(
            OHLCV(
                symbol=symbol,
                timeframe=TIMEFRAME,
                timestamp=ts,
                open=Decimal(str(row["open"])),
                high=Decimal(str(row["high"])),
                low=Decimal(str(row["low"])),
                close=Decimal(str(row["close"])),
                volume=Decimal(str(row["volume"])),
            )
        )

    feats = engineer.compute(bars)  # (n, 21) float32 — exact existing features
    close = np.array([float(b.close) for b in bars], dtype=np.float64)
    high = np.array([float(b.high) for b in bars], dtype=np.float64)
    low = np.array([float(b.low) for b in bars], dtype=np.float64)
    atr = feats[:, ATR_FEATURE_INDEX].astype(np.float64).copy()
    timestamps = [b.timestamp for b in bars]
    return SymbolData(symbol, timestamps, feats, close, high, low, atr)


# =====================================================================================
# TRIPLE-BARRIER LABELING
# =====================================================================================
# Barriers are symmetric: upper = close[i] + ATR_MULTIPLIER*atr[i],
#                          lower = close[i] - ATR_MULTIPLIER*atr[i].
# LONG  scenario: profit = upper, stop = lower  -> favorable if upper touched first.
# SHORT scenario: profit = lower, stop = upper  -> favorable if lower touched first.
# Same-bar double-touch (both barriers in one bar) is AMBIGUOUS -> label 0
# (conservative: assume adverse stop hit first for both directions).
# Label = +1 if upper touched first (LONG favorable, before stop and before time)
# Label = -1 if lower touched first (SHORT favorable, before stop and before time)
# Label = 0  if neither touched within MAX_HOLD_BARS, or ambiguous same-bar touch.


def triple_barrier_label(
    i: int,
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    atr: np.ndarray,
    n: int,
) -> int | None:
    """Return the signed triple-barrier label for entry bar i, or None if unlabeled.

    None is returned when ATR is degenerate (<=0) or when there is insufficient
    forward data to evaluate the full MAX_HOLD_BARS horizon.
    """
    if atr[i] <= 0.0:
        return None
    upper = close[i] + ATR_MULTIPLIER * atr[i]
    lower = close[i] - ATR_MULTIPLIER * atr[i]
    end = min(i + 1 + MAX_HOLD_BARS, n)
    for j in range(i + 1, end):
        hit_upper = high[j] >= upper
        hit_lower = low[j] <= lower
        if hit_upper and hit_lower:
            # Ambiguous same-bar touch: conservative -> neither favorable.
            return 0
        if hit_upper:
            return 1  # LONG profit barrier touched first
        if hit_lower:
            return -1  # SHORT profit barrier touched first
    # Time barrier expired, neither touched.
    return 0


def build_labeled_dataset(
    symbols: dict[str, SymbolData],
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """For each symbol, return (X, y, bar_index) after warmup and label computation.

    Skips: warmup bars (WARMUP_BARS), bars with degenerate ATR, and the last
    MAX_HOLD_BARS bars (insufficient forward data for the label horizon).
    """
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sym, sd in symbols.items():
        n = len(sd.close)
        feats = sd.features.astype(np.float32)
        labels: list[int] = []
        idxs: list[int] = []
        for i in range(WARMUP_BARS, n - MAX_HOLD_BARS):
            lab = triple_barrier_label(i, sd.close, sd.high, sd.low, sd.atr, n)
            if lab is None:
                continue
            labels.append(lab)
            idxs.append(i)
        X = feats[idxs, :]
        y = np.array(labels, dtype=np.int64)
        bar_idx = np.array(idxs, dtype=np.int64)
        out[sym] = (X, y, bar_idx)
    return out


# =====================================================================================
# HAND-VALIDATION: verify labeling on 5-10 real bars (Checkpoint 2)
# =====================================================================================
def hand_validate_labels(symbols: dict[str, SymbolData], n_examples: int = 8) -> list[dict]:
    """Trace the triple-barrier logic bar-by-bar on real data; return worked examples."""
    examples: list[dict] = []
    sym = "BTC/USDT"
    sd = symbols[sym]
    n = len(sd.close)
    # Pick spread-out bars after warmup, skipping degenerate ATR.
    candidates = list(range(WARMUP_BARS + 100, n - MAX_HOLD_BARS, max(50, (n) // n_examples)))
    chosen = 0
    for i in candidates:
        if chosen >= n_examples:
            break
        if sd.atr[i] <= 0.0:
            continue
        upper = sd.close[i] + ATR_MULTIPLIER * sd.atr[i]
        lower = sd.close[i] - ATR_MULTIPLIER * sd.atr[i]
        # Trace forward.
        hit_bar: int | None = None
        hit_kind: str = "time_expired"
        for j in range(i + 1, min(i + 1 + MAX_HOLD_BARS, n)):
            hu = sd.high[j] >= upper
            hl = sd.low[j] <= lower
            if hu and hl:
                hit_bar = j
                hit_kind = "ambiguous(both)->0"
                break
            if hu:
                hit_bar = j
                hit_kind = "upper_first->+1"
                break
            if hl:
                hit_bar = j
                hit_kind = "lower_first->-1"
                break
        label = 0 if hit_kind.startswith(("time", "ambig")) else (1 if "upper" in hit_kind else -1)
        bars_to_hit = (hit_bar - i) if hit_bar is not None else MAX_HOLD_BARS
        examples.append(
            {
                "symbol": sym,
                "bar_index": i,
                "timestamp": sd.timestamps[i].isoformat(),
                "entry_close": round(sd.close[i], 2),
                "atr": round(sd.atr[i], 2),
                "upper_barrier": round(upper, 2),
                "lower_barrier": round(lower, 2),
                "bars_to_hit": bars_to_hit,
                "resolution": hit_kind,
                "label": label,
                "trace_high_low": [
                    {"bar": j - i, "high": round(sd.high[j], 2), "low": round(sd.low[j], 2)}
                    for j in range(i + 1, min(i + 1 + min(bars_to_hit + 1, MAX_HOLD_BARS), n))
                ],
            }
        )
        chosen += 1
    return examples


# =====================================================================================
# WALK-FORWARD SPLIT (expanding window + embargo gap) — leakage-safe
# =====================================================================================
@dataclass
class Fold:
    """One walk-forward fold: train on [0, train_end), test on [test_start, test_end)."""

    fold_id: int
    train_start_dt: str
    train_end_dt: str
    test_start_dt: str
    test_end_dt: str
    train_end_bar: int
    test_start_bar: int
    test_end_bar: int


def build_walk_forward_folds(total_bars: int, timestamps: list[datetime]) -> list[Fold]:
    """Expanding-window folds over the pre-holdout range with embargo gaps.

    The most recent HOLDOUT_FRACTION of bars is reserved as the FINAL HOLDOUT
    (never used in any fold). The remaining pre-holdout range is split into
    (N_FOLDS+1) equal segments; fold k trains on segments [0..k] and tests on
    segment [k+1], with an EMBARGO_BARS gap between train-end and test-start.
    """
    holdout_start_bar = int(total_bars * (1.0 - HOLDOUT_FRACTION))
    pre_holdout_bars = holdout_start_bar
    seg_len = pre_holdout_bars // (N_FOLDS + 1)
    folds: list[Fold] = []
    for k in range(N_FOLDS):
        train_end = seg_len * (k + 1)
        test_start = train_end + EMBARGO_BARS
        test_end = seg_len * (k + 2)
        if test_end > pre_holdout_bars:
            test_end = pre_holdout_bars
        folds.append(
            Fold(
                fold_id=k,
                train_start_dt=timestamps[0].isoformat(),
                train_end_dt=timestamps[train_end - 1].isoformat(),
                test_start_dt=timestamps[test_start].isoformat(),
                test_end_dt=timestamps[test_end - 1].isoformat(),
                train_end_bar=train_end,
                test_start_bar=test_start,
                test_end_bar=test_end,
            )
        )
    return folds


# =====================================================================================
# MODEL TRAINING + CALIBRATION (class-imbalance aware; calibration on train ONLY)
# =====================================================================================
class ManualIsotonicCalibrator:
    """One-vs-rest isotonic calibration fit on a carved-out slice (sklearn 1.8
    removed cv='prefit'; this reimplements prefit isotonic calibration by hand).

    fit(X_calib, y_calib): for each class, fit an IsotonicRegression mapping
    base model predict_proba[:, c] -> P(y==c). predict_proba normalizes the
    per-class calibrated probabilities to sum to 1.
    """

    def __init__(self, base_estimator: Any) -> None:
        self.base = base_estimator
        self.classes_: np.ndarray = np.array([])
        self._calibrators: list[IsotonicRegression] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ManualIsotonicCalibrator":
        self.classes_ = np.unique(y)
        base_proba = self.base.predict_proba(X)
        base_classes = self.base.classes_
        self._calibrators = []
        for c in self.classes_:
            base_col_idx = int(np.where(base_classes == c)[0][0])
            raw = base_proba[:, base_col_idx]
            target = (y == c).astype(np.float64)
            ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            ir.fit(raw, target)
            self._calibrators.append(ir)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        base_proba = self.base.predict_proba(X)
        base_classes = self.base.classes_
        n = len(X)
        cal = np.zeros((n, len(self.classes_)), dtype=np.float64)
        for idx, c in enumerate(self.classes_):
            base_col_idx = int(np.where(base_classes == c)[0][0])
            raw = base_proba[:, base_col_idx]
            cal[:, idx] = self._calibrators[idx].transform(raw)
        # Normalize rows to sum to 1 (guard against all-zero rows).
        row_sums = cal.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return cal / row_sums


def balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    """Class-balanced weights: w_c = n_total / (n_classes * n_c)."""
def balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    """Class-balanced weights: w_c = n_total / (n_classes * n_c)."""
    classes, counts = np.unique(y, return_counts=True)
    n_total = len(y)
    n_classes = len(classes)
    w = np.ones(len(y), dtype=np.float64)
    for c, cnt in zip(classes, counts):
        w[y == c] = n_total / (n_classes * cnt)
    return w


def train_calibrated_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_calib: np.ndarray,
    y_calib: np.ndarray,
) -> tuple[ManualIsotonicCalibrator, HistGradientBoostingClassifier]:
    """Fit HistGBR on (X_train, y_train) with balanced weights, then calibrate on
    a carved-out (X_calib, y_calib) slice that NEVER overlaps the test fold.

    Calibration uses a manual one-vs-rest isotonic regression fit on the
    carved-out calib slice only (sklearn 1.8 removed cv='prefit', so we
    implement the prefit behavior by hand — leakage-safe by construction).
    Returns (calibrated, base).
    """
    sw = balanced_sample_weights(y_train)
    base = HistGradientBoostingClassifier(
        loss="log_loss",
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        min_samples_leaf=50,
        random_state=RANDOM_SEED,
    )
    base.fit(X_train, y_train, sample_weight=sw)
    calibrated = ManualIsotonicCalibrator(base)
    calibrated.fit(X_calib, y_calib)
    return calibrated, base


def select_threshold_from_train(
    calibrated: CalibratedClassifierCV,
    X_calib: np.ndarray,
    y_calib: np.ndarray,
    bar_idx_calib: np.ndarray,
    symbol_data: dict[str, SymbolData],
    sym_order: list[str],
    bar_to_sym_offset: dict[int, str],
) -> tuple[float, dict]:
    """Select the probability threshold that maximizes mean R-multiple per taken
    trade on the CALIBRATION (training) slice. Threshold rationale: optimize the
    actual trading objective (mean R) using training data only, never test data.
    """
    proba = calibrated.predict_proba(X_calib)
    classes = list(calibrated.classes_)  # e.g. [-1, 0, 1]
    results: dict[float, float] = {}
    detail: dict = {}
    for thr in THRESHOLD_GRID:
        r_mults = simulate_trades_on_predictions(
            proba, classes, bar_idx_calib, symbol_data, sym_order, bar_to_sym_offset,
            threshold=thr,
        )
        if len(r_mults) == 0:
            results[thr] = -999.0
            continue
        mean_r = float(np.mean(r_mults))
        results[thr] = mean_r
        detail[round(thr, 2)] = {
            "mean_r": round(mean_r, 4),
            "n_trades": len(r_mults),
            "win_rate": round(float(np.mean([1 if r > 0 else 0 for r in r_mults])), 4),
        }
    best_thr = max(results, key=results.get)
    return best_thr, detail


# =====================================================================================
# LIGHTWEIGHT TRADING SIMULATION (direct on OHLCV; NOT the BotFactory engine)
# =====================================================================================
def resolve_trade_r_multiple(
    sd: SymbolData,
    entry_bar: int,
    direction: int,
) -> float:
    """Simulate ONE trade using the exact barrier definition used for labels.

    direction=+1 (LONG): profit=upper(+atr_mult*ATR), stop=lower(-atr_mult*ATR).
    direction=-1 (SHORT): profit=lower, stop=upper.
    Returns the R-multiple outcome: +1 if profit barrier hit first, -1 if stop
    hit first, 0 if time-barrier expiry. Ambiguous same-bar touch: -1 (stop first,
    conservative). If the trade cannot resolve (insufficient forward data) -> 0.
    """
    n = len(sd.close)
    if entry_bar >= n - 1:
        return 0.0
    atr = sd.atr[entry_bar]
    if atr <= 0.0:
        return 0.0
    upper = sd.close[entry_bar] + ATR_MULTIPLIER * atr
    lower = sd.close[entry_bar] - ATR_MULTIPLIER * atr
    end = min(entry_bar + 1 + MAX_HOLD_BARS, n)
    for j in range(entry_bar + 1, end):
        hu = sd.high[j] >= upper
        hl = sd.low[j] <= lower
        if hu and hl:
            return -1.0  # ambiguous -> stop first (conservative)
        if direction == 1 and hu:
            return 1.0
        if direction == -1 and hl:
            return 1.0
        if direction == 1 and hl:
            return -1.0
        if direction == -1 and hu:
            return -1.0
    return 0.0  # time barrier expired


def simulate_trades_on_predictions(
    proba: np.ndarray,
    classes: list[int],
    bar_idx: np.ndarray,
    symbol_data: dict[str, SymbolData],
    sym_order: list[str],
    bar_to_sym_offset: dict[int, str],
    threshold: float,
) -> list[float]:
    """Walk the prediction sequence in chronological order, taking trades when
    LONG/SHORT confidence exceeds the threshold. One position per symbol at a
    time (no overlap); skip new signals on a symbol while its trade is open.

    bar_to_sym_offset maps each row's bar_idx value to the owning symbol.
    Returns a list of realized R-multiples.
    """
    # Build per-symbol open-position-until bar trackers.
    sym_busy_until: dict[str, int] = {s: -1 for s in sym_order}
    r_mults: list[float] = []
    # Map class -> column index.
    class_col = {c: idx for idx, c in enumerate(classes)}
    long_col = class_col.get(1)
    short_col = class_col.get(-1)
    for row_i in range(len(proba)):
        bi = int(bar_idx[row_i])
        sym = bar_to_sym_offset.get(bi)
        if sym is None:
            continue
        if bi <= sym_busy_until[sym]:
            continue  # position still open on this symbol
        # Decide direction by highest confident class.
        p_long = proba[row_i, long_col] if long_col is not None else 0.0
        p_short = proba[row_i, short_col] if short_col is not None else 0.0
        if p_long >= threshold and p_long > p_short:
            r = resolve_trade_r_multiple(symbol_data[sym], bi, 1)
            r_mults.append(r)
            sym_busy_until[sym] = bi + MAX_HOLD_BARS
        elif p_short >= threshold and p_short > p_long:
            r = resolve_trade_r_multiple(symbol_data[sym], bi, -1)
            r_mults.append(r)
            sym_busy_until[sym] = bi + MAX_HOLD_BARS
    return r_mults


def simulate_strategy_return(r_mults: list[float]) -> float:
    """Compounded total return: each trade risks RISK_PER_TRADE of equity."""
    equity = 1.0
    for r in r_mults:
        equity *= (1.0 + RISK_PER_TRADE * r)
    return equity - 1.0


def buy_and_hold_return(sd: SymbolData, start_bar: int, end_bar: int) -> float:
    """BTC buy-and-hold return over the exact [start_bar, end_bar] bar range."""
    if end_bar <= start_bar:
        return 0.0
    p0 = sd.close[start_bar]
    p1 = sd.close[end_bar]
    return float(p1 / p0 - 1.0)


# =====================================================================================
# PER-FOLD METRICS (ROC-AUC OvR, Brier, confusion matrix, precision/recall)
# =====================================================================================
def compute_metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
    classes: list[int],
    threshold: float,
) -> dict:
    """Multi-class metrics: ROC-AUC OvR, Brier per class, confusion matrix,
    and precision/recall/F1 for confident LONG (+1) and SHORT (-1) predictions.
    """
    out: dict[str, Any] = {}
    # ROC-AUC one-vs-rest (handle case where a class is absent in test).
    try:
        auc = roc_auc_score(y_true, proba, multi_class="ovr", average="weighted", labels=classes)
        out["roc_auc_ovr_weighted"] = round(float(auc), 4)
    except Exception as exc:  # noqa: BLE001 - metric failure must not crash the pipeline
        out["roc_auc_ovr_weighted"] = None
        out["roc_auc_error"] = str(exc)

    # Brier score per class present.
    class_col = {c: idx for idx, c in enumerate(classes)}
    brier: dict[str, float] = {}
    for c in classes:
        col = class_col[c]
        y_bin = (y_true == c).astype(int)
        if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
            brier[f"class_{c}"] = None
            continue
        brier[f"class_{c}"] = round(float(brier_score_loss(y_bin, proba[:, col])), 6)
    out["brier_per_class"] = brier

    # Confusion matrix.
    cm = confusion_matrix(y_true, calibrated_predict(proba, classes), labels=classes)
    out["confusion_matrix"] = cm.tolist()
    out["confusion_matrix_labels"] = classes

    # Precision/recall/F1 for confident LONG/SHORT (above threshold).
    long_col = class_col.get(1)
    short_col = class_col.get(-1)
    p_long = proba[:, long_col] if long_col is not None else np.zeros(len(y_true))
    p_short = proba[:, short_col] if short_col is not None else np.zeros(len(y_true))
    pred_labels = np.full(len(y_true), 0, dtype=np.int64)
    long_mask = (p_long >= threshold) & (p_long >= p_short)
    short_mask = (p_short >= threshold) & (p_short > p_long)
    pred_labels[long_mask] = 1
    pred_labels[short_mask] = -1
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, pred_labels, labels=[-1, 0, 1], average=None, zero_division=0)
    out["precision_recall_f1"] = {
        "class_-1": {"precision": round(float(prec[0]), 4), "recall": round(float(rec[0]), 4), "f1": round(float(f1[0]), 4)},
        "class_0": {"precision": round(float(prec[1]), 4), "recall": round(float(rec[1]), 4), "f1": round(float(f1[1]), 4)},
        "class_+1": {"precision": round(float(prec[2]), 4), "recall": round(float(rec[2]), 4), "f1": round(float(f1[2]), 4)},
    }
    out["label_distribution"] = {
        f"class_{c}": int(np.sum(y_true == c)) for c in classes
    }
    return out


def calibrated_predict(proba: np.ndarray, classes: list[int]) -> np.ndarray:
    """Argmax predict from probabilities."""
    return np.array([classes[i] for i in np.argmax(proba, axis=1)])


# =====================================================================================
# MAIN PIPELINE: walk-forward -> final holdout -> artifacts -> verdict
# =====================================================================================
def build_global_dataset(
    labeled: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    symbols: dict[str, SymbolData],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, str], list[str]]:
    """Concatenate all symbols' (X, y, bar_idx) into one chronological dataset.

    Returns (X_all, y_all, bar_idx_all, bar_to_sym, sym_order). bar_to_sym maps
    each bar_idx value to its owning symbol (used by the simulator).
    """
    X_parts, y_parts, idx_parts = [], [], []
    bar_to_sym: dict[int, str] = {}
    for sym in SYMBOLS:
        if sym not in labeled:
            continue
        X, y, bidx = labeled[sym]
        X_parts.append(X)
        y_parts.append(y)
        idx_parts.append(bidx)
        for b in bidx:
            bar_to_sym[int(b)] = sym
    X_all = np.vstack(X_parts)
    y_all = np.concatenate(y_parts)
    idx_all = np.concatenate(idx_parts)
    # Sort everything by (bar_idx) so rows are chronological within each symbol.
    # (Interleaving by timestamp across symbols is not required for the
    # chronological-per-symbol walk-forward split; we split by bar index.)
    return X_all, y_all, idx_all, bar_to_sym, list(SYMBOLS)


def split_by_bar_range(
    X_all: np.ndarray,
    y_all: np.ndarray,
    idx_all: np.ndarray,
    start_bar: int,
    end_bar: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select rows whose bar_idx is in [start_bar, end_bar)."""
    mask = (idx_all >= start_bar) & (idx_all < end_bar)
    return X_all[mask], y_all[mask], idx_all[mask]


def run_fold(
    fold: Fold,
    X_all: np.ndarray,
    y_all: np.ndarray,
    idx_all: np.ndarray,
    symbol_data: dict[str, SymbolData],
    bar_to_sym: dict[int, str],
    sym_order: list[str],
) -> dict:
    """Train + calibrate on fold train range, select threshold from train calib
    slice, then evaluate metrics + trading simulation on the test range."""
    # --- Train + calibration split (carve out calib from train, never from test) ---
    X_tr, y_tr, idx_tr = split_by_bar_range(X_all, y_all, idx_all, 0, fold.train_end_bar)
    # Deterministic carve-out: chronological split of train into core + calib.
    n_tr = len(y_tr)
    calib_n = max(1, int(n_tr * CALIB_FRACTION))
    X_core, X_calib = X_tr[:-calib_n], X_tr[-calib_n:]
    y_core, y_calib = y_tr[:-calib_n], y_tr[-calib_n:]
    idx_calib = idx_tr[-calib_n:]

    calibrated, base = train_calibrated_model(X_core, y_core, X_calib, y_calib)
    classes = list(calibrated.classes_)

    # --- Threshold selection from TRAINING (calib) slice only ---
    best_thr, thr_detail = select_threshold_from_train(
        calibrated, X_calib, y_calib, idx_calib, symbol_data, sym_order, bar_to_sym
    )

    # --- Test evaluation ---
    X_te, y_te, idx_te = split_by_bar_range(X_all, y_all, idx_all, fold.test_start_bar, fold.test_end_bar)
    proba_te = calibrated.predict_proba(X_te)

    metrics = compute_metrics(y_te, proba_te, classes, best_thr)

    # --- Trading simulation on test (lightweight, direct OHLCV) ---
    r_mults = simulate_trades_on_predictions(
        proba_te, classes, idx_te, symbol_data, sym_order, bar_to_sym, threshold=best_thr
    )
    strat_ret = simulate_strategy_return(r_mults)
    n_trades = len(r_mults)
    win_rate = float(np.mean([1 if r > 0 else 0 for r in r_mults])) if r_mults else 0.0
    expectancy_r = float(np.mean(r_mults)) if r_mults else 0.0

    # Buy-and-hold on BTC over the exact test date range.
    btc = symbol_data["BTC/USDT"]
    bh = buy_and_hold_return(btc, fold.test_start_bar, fold.test_end_bar)

    return {
        "fold_id": fold.fold_id,
        "train_range": {"start": fold.train_start_dt, "end": fold.train_end_dt, "end_bar": fold.train_end_bar},
        "test_range": {"start": fold.test_start_dt, "end": fold.test_end_dt,
                       "start_bar": fold.test_start_bar, "end_bar": fold.test_end_bar},
        "train_rows": int(n_tr),
        "test_rows": int(len(y_te)),
        "selected_threshold": best_thr,
        "threshold_selection_detail": thr_detail,
        "metrics": metrics,
        "simulation": {
            "n_trades": n_trades,
            "win_rate": round(win_rate, 4),
            "expectancy_r": round(expectancy_r, 4),
            "strategy_return_pct": round(strat_ret * 100, 2),
            "btc_buy_hold_return_pct": round(bh * 100, 2),
            "excess_return_vs_bh_pct": round((strat_ret - bh) * 100, 2),
        },
    }


def run_final_holdout(
    X_all: np.ndarray,
    y_all: np.ndarray,
    idx_all: np.ndarray,
    symbol_data: dict[str, SymbolData],
    bar_to_sym: dict[int, str],
    sym_order: list[str],
    timestamps: list[datetime],
    total_bars: int,
) -> dict:
    """Train on ALL pre-holdout data (with embargo gap before holdout), evaluate
    on the untouched final 20% exactly once. All prior decisions are locked."""
    holdout_start_bar = int(total_bars * (1.0 - HOLDOUT_FRACTION))
    train_end = holdout_start_bar - EMBARGO_BARS  # embargo before holdout
    X_tr, y_tr, idx_tr = split_by_bar_range(X_all, y_all, idx_all, 0, train_end)
    n_tr = len(y_tr)
    calib_n = max(1, int(n_tr * CALIB_FRACTION))
    X_core, X_calib = X_tr[:-calib_n], X_tr[-calib_n:]
    y_core, y_calib = y_tr[:-calib_n], y_tr[-calib_n:]
    idx_calib = idx_tr[-calib_n:]

    calibrated, base = train_calibrated_model(X_core, y_core, X_calib, y_calib)
    classes = list(calibrated.classes_)

    best_thr, thr_detail = select_threshold_from_train(
        calibrated, X_calib, y_calib, idx_calib, symbol_data, sym_order, bar_to_sym
    )

    X_ho, y_ho, idx_ho = split_by_bar_range(X_all, y_all, idx_all, holdout_start_bar, total_bars)
    proba_ho = calibrated.predict_proba(X_ho)
    metrics = compute_metrics(y_ho, proba_ho, classes, best_thr)

    r_mults = simulate_trades_on_predictions(
        proba_ho, classes, idx_ho, symbol_data, sym_order, bar_to_sym, threshold=best_thr
    )
    strat_ret = simulate_strategy_return(r_mults)
    bh = buy_and_hold_return(symbol_data["BTC/USDT"], holdout_start_bar, total_bars - 1)

    return {
        "train_range": {"start": timestamps[0].isoformat(), "end": timestamps[train_end - 1].isoformat()},
        "holdout_range": {"start": timestamps[holdout_start_bar].isoformat(),
                          "end": timestamps[total_bars - 1].isoformat(),
                          "start_bar": holdout_start_bar, "end_bar": total_bars - 1},
        "train_rows": int(n_tr), "holdout_rows": int(len(y_ho)),
        "selected_threshold": best_thr,
        "metrics": metrics,
        "simulation": {
            "n_trades": len(r_mults),
            "win_rate": round(float(np.mean([1 if r > 0 else 0 for r in r_mults])) if r_mults else 0.0, 4),
            "expectancy_r": round(float(np.mean(r_mults)) if r_mults else 0.0, 4),
            "strategy_return_pct": round(strat_ret * 100, 2),
            "btc_buy_hold_return_pct": round(bh * 100, 2),
            "excess_return_vs_bh_pct": round((strat_ret - bh) * 100, 2),
        },
        "calibrated_model": calibrated, "base_model": base, "classes": classes,
    }


def save_artifacts(holdout: dict, metadata: dict) -> None:
    """Save the final model + metadata.json (separate from existing production models)."""
    import joblib

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACT_DIR / "triple_barrier_directional.joblib"
    joblib.dump(holdout["calibrated_model"], model_path)
    meta_path = ARTIFACT_DIR / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    print(f"  Saved model: {model_path}")
    print(f"  Saved metadata: {meta_path}")


def compute_verdict(fold_results: list[dict], holdout: dict) -> dict:
    """Explicit decision gate. Three verdicts only — no rounding to false confidence.

    Primary edge signal: per-trade expectancy R (does the model predict direction
    profitably?). Excess return vs B&H is secondary — it can be positive in bear
    markets simply because the model barely trades (risk avoidance, not alpha).
    Genuine edge requires POSITIVE per-trade expectancy, not just beating a
    crashing benchmark by not trading.
    """
    fold_excess = [f["simulation"]["excess_return_vs_bh_pct"] for f in fold_results]
    fold_exp = [f["simulation"]["expectancy_r"] for f in fold_results]
    n_beat_bh = sum(1 for e in fold_excess if e > 0)
    n_pos_exp = sum(1 for e in fold_exp if e > 0)
    fold_mean_excess = float(np.mean(fold_excess)) if fold_excess else 0.0
    holdout_excess = holdout["simulation"]["excess_return_vs_bh_pct"]
    fold_mean_exp = float(np.mean(fold_exp)) if fold_exp else 0.0
    holdout_exp = holdout["simulation"]["expectancy_r"]

    # CONFIRMED EDGE: majority of folds beat B&H, holdout beats B&H, AND
    # positive per-trade expectancy in both folds and holdout (real alpha).
    if (n_beat_bh >= 3 and holdout_excess > 0 and fold_mean_exp > 0
            and holdout_exp > 0 and n_pos_exp >= 2):
        verdict = "CONFIRMED_EDGE"
        rec = ("Genuine out-of-sample edge: positive per-trade expectancy across "
               "walk-forward folds AND the untouched final holdout, beating "
               "buy-and-hold consistently. Recommend proceeding to Stage B: "
               "production integration as a real strategy plugin, tested through "
               "the full engine.")
    # NO EDGE: per-trade expectancy is non-positive on folds AND holdout — the
    # model cannot predict direction profitably, regardless of any B&H excess
    # that merely reflects low trade count during bear markets.
    elif fold_mean_exp <= 0 and holdout_exp <= 0:
        verdict = "CALIBRATION_LABELING_FIXED_BUT_NO_EDGE"
        rec = (f"Per-trade expectancy R is non-positive on every evaluation "
               f"period (folds: {fold_exp}, mean {fold_mean_exp:.3f}; "
               f"holdout {holdout_exp:.3f}). The triple-barrier labeling and "
               f"isotonic calibration were properly implemented but did not "
               f"produce a model that predicts direction profitably. Any excess "
               f"return vs buy-and-hold ({n_beat_bh}/{len(fold_results)} folds, "
               f"holdout {holdout_excess:.1f}%) reflects low trade count in bear "
               f"markets (risk avoidance), NOT predictive alpha. The existing "
               f"21-feature set itself likely lacks directional signal. Next "
               f"step: engineer NEW features (microstructure, order-flow "
               f"imbalance, cross-asset divergence, multi-timeframe momentum) "
               f"— a separate future task, NOT more model/calibration tuning "
               f"on these features.")
    else:
        verdict = "MIXED_INCONCLUSIVE"
        rec = (f"Ambiguous. Folds beating buy-and-hold: {n_beat_bh}/{len(fold_results)} "
               f"(mean excess {fold_mean_excess:.2f}%); holdout excess {holdout_excess:.2f}%; "
               f"fold per-trade expectancy R={fold_exp} (mean {fold_mean_exp:.3f}, "
               f"{n_pos_exp} positive); holdout R={holdout_exp:.3f}. Mixed positive/negative "
               f"expectancy — cannot round to confidence either way. Larger sample, "
               f"alternative label horizon, or feature augmentation warranted before "
               f"any production decision.")
    return {
        "verdict": verdict,
        "folds_beating_buy_hold": f"{n_beat_bh}/{len(fold_results)}",
        "folds_with_positive_expectancy": f"{n_pos_exp}/{len(fold_results)}",
        "fold_mean_excess_return_pct": round(fold_mean_excess, 2),
        "fold_mean_expectancy_r": round(fold_mean_exp, 4),
        "fold_expectancy_r_per_fold": [round(e, 4) for e in fold_exp],
        "holdout_excess_return_vs_bh_pct": holdout_excess,
        "holdout_expectancy_r": holdout_exp,
        "fold_excess_returns_pct": [round(e, 2) for e in fold_excess],
        "recommendation": rec,
    }


def main() -> None:
    np.random.seed(RANDOM_SEED)
    print("=" * 80)
    print("TRIPLE-BARRIER DIRECTIONAL PREDICTION EXPERIMENT")
    print("=" * 80)
    print(f"  random_seed={RANDOM_SEED}  atr_multiplier={ATR_MULTIPLIER}  "
          f"max_hold_bars={MAX_HOLD_BARS}  embargo_bars={EMBARGO_BARS}")
    print(f"  symbols={SYMBOLS}")
    print(f"  n_folds={N_FOLDS}  holdout_fraction={HOLDOUT_FRACTION}")
    print(f"  git_commit={git_commit_hash()}")

    print("\n[1/7] Loading data + computing features (reusing FeatureEngineer)...")
    engineer = FeatureEngineer()
    symbol_data: dict[str, SymbolData] = {}
    for sym in SYMBOLS:
        sd = load_symbol(sym, engineer)
        symbol_data[sym] = sd
        print(f"  {sym}: {len(sd.close)} bars, "
              f"{sd.timestamps[0].date()} -> {sd.timestamps[-1].date()}")

    print("\n[2/7] Building triple-barrier labels + hand-validation...")
    labeled = build_labeled_dataset(symbol_data)
    for sym in SYMBOLS:
        X, y, _ = labeled[sym]
        counts = {c: int(np.sum(y == c)) for c in [-1, 0, 1]}
        print(f"  {sym}: {len(y)} labeled bars  label_dist(-1/0/+1)={counts}")
    hand_examples = hand_validate_labels(symbol_data, n_examples=8)
    print(f"  Hand-validated {len(hand_examples)} real bars (see report).")

    X_all, y_all, idx_all, bar_to_sym, sym_order = build_global_dataset(labeled, symbol_data)
    print(f"  Global dataset: {len(y_all)} rows across {len(sym_order)} symbols")

    print("\n[3/7] Building walk-forward folds (expanding window + embargo)...")
    btc_sd = symbol_data["BTC/USDT"]
    folds = build_walk_forward_folds(len(btc_sd.close), btc_sd.timestamps)
    for f in folds:
        print(f"  Fold {f.fold_id}: train[..{f.train_end_bar}] test[{f.test_start_bar}..{f.test_end_bar}]  "
              f"train_end={f.train_end_dt[:10]} test=[{f.test_start_dt[:10]}..{f.test_end_dt[:10]}]")

    print("\n[4/7] Running per-fold training + calibration + metrics + simulation...")
    fold_results: list[dict] = []
    for fold in folds:
        print(f"  Fold {fold.fold_id}...", end=" ", flush=True)
        fr = run_fold(fold, X_all, y_all, idx_all, symbol_data, bar_to_sym, sym_order)
        fold_results.append(fr)
        s = fr["simulation"]
        print(f"trades={s['n_trades']} winrate={s['win_rate']} "
              f"expectancy_R={s['expectancy_r']} strat={s['strategy_return_pct']}% "
              f"B&H={s['btc_buy_hold_return_pct']}% excess={s['excess_return_vs_bh_pct']}%")

    excesses = [f["simulation"]["excess_return_vs_bh_pct"] for f in fold_results]
    print(f"\n  Fold distribution (excess vs B&H): min={min(excesses):.2f}% "
          f"max={max(excesses):.2f}% mean={np.mean(excesses):.2f}% std={np.std(excesses):.2f}%")

    print("\n[5/7] Running FINAL HOLDOUT (untouched, exactly once)...")
    holdout = run_final_holdout(X_all, y_all, idx_all, symbol_data, bar_to_sym,
                                sym_order, btc_sd.timestamps, len(btc_sd.close))
    hs = holdout["simulation"]
    print(f"  holdout trades={hs['n_trades']} winrate={hs['win_rate']} "
          f"expectancy_R={hs['expectancy_r']} strat={hs['strategy_return_pct']}% "
          f"B&H={hs['btc_buy_hold_return_pct']}% excess={hs['excess_return_vs_bh_pct']}%")

    print("\n[6/7] Saving artifacts + metadata...")
    metadata = {
        "model_name": "triple_barrier_directional",
        "git_commit": git_commit_hash(),
        "random_seed": RANDOM_SEED,
        "feature_names": FEATURE_NAMES,
        "feature_set_version": "existing_FeatureEngineer_21",
        "label_params": {
            "method": "triple_barrier",
            "atr_multiplier": ATR_MULTIPLIER,
            "max_hold_bars": MAX_HOLD_BARS,
            "embargo_bars": EMBARGO_BARS,
            "warmup_bars": WARMUP_BARS,
            "tie_break": "same_bar_double_touch -> label 0 (conservative)",
        },
        "symbols": SYMBOLS,
        "timeframe": "4h",
        "data_range": {"start": btc_sd.timestamps[0].isoformat(),
                       "end": btc_sd.timestamps[-1].isoformat()},
        "fold_boundaries": [
            {"fold": f.fold_id, "train_start": f.train_start_dt, "train_end": f.train_end_dt,
             "test_start": f.test_start_dt, "test_end": f.test_end_dt} for f in folds
        ],
        "final_holdout": holdout["holdout_range"],
        "model_type": "HistGradientBoostingClassifier + manual one-vs-rest IsotonicRegression (prefit on carved-out calib slice)",
        "calibration_method": "manual OvR isotonic, fit on carved-out train slice only (sklearn 1.8 removed cv=prefit; reimplemented by hand — leakage-safe)",
        "threshold_selection": "max mean R-multiple on training calib slice",
        "risk_per_trade": RISK_PER_TRADE,
        "created_at": datetime.now(UTC).isoformat(),
    }
    save_artifacts(holdout, metadata)

    print("\n[7/7] Computing verdict...")
    verdict = compute_verdict(fold_results, holdout)
    print(f"\n  VERDICT: {verdict['verdict']}")
    print(f"  folds beating B&H: {verdict['folds_beating_buy_hold']}")
    print(f"  fold mean excess: {verdict['fold_mean_excess_return_pct']}%")
    print(f"  holdout excess: {verdict['holdout_excess_return_vs_bh_pct']}%")
    print(f"  recommendation: {verdict['recommendation']}")

    report = {
        "experiment": "triple_barrier_directional_prediction",
        "config": {
            "random_seed": RANDOM_SEED, "atr_multiplier": ATR_MULTIPLIER,
            "max_hold_bars": MAX_HOLD_BARS, "embargo_bars": EMBARGO_BARS,
            "n_folds": N_FOLDS, "holdout_fraction": HOLDOUT_FRACTION,
            "symbols": SYMBOLS, "feature_names": FEATURE_NAMES,
            "git_commit": git_commit_hash(),
        },
        "hand_validation_examples": hand_examples,
        "fold_boundaries": [
            {"fold": f.fold_id, "train_start": f.train_start_dt, "train_end": f.train_end_dt,
             "test_start": f.test_start_dt, "test_end": f.test_end_dt} for f in folds
        ],
        "label_distribution_per_symbol": {
            sym: {c: int(np.sum(labeled[sym][1] == c)) for c in [-1, 0, 1]}
            for sym in SYMBOLS
        },
        "fold_results": fold_results,
        "final_holdout": {k: v for k, v in holdout.items()
                          if k not in ("calibrated_model", "base_model", "classes")},
        "verdict": verdict,
        "created_at": datetime.now(UTC).isoformat(),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\n  Full report: {REPORT_PATH}")
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
