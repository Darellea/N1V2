"""Decisive rework pass: leave-one-out cross-asset features + non-overlapping folds
+ bootstrapped median-threshold selection + three-way comparison + decision gate.

PURPOSE
-------
Implements the three previously-recommended fixes together and re-evaluates under a
stricter methodology than any prior pass:

  1. BTC-identity rework (ml/features/cross_asset.py): every symbol, including BTC,
     now computes cross-asset divergence features against the equal-weighted
     leave-one-out basket of the OTHER 4 symbols (no more degenerate self-reference).
  2. Dropped the two near-zero-importance features (cross_return_spread_4 / _20);
     cross-asset set is now 4 features, combined config = 21+4+7 = 32.
  3. Non-overlapping rolling-origin folds (fixed-size train windows, embargo gap,
     no fold's train/test data overlaps another fold's) — replaces the 4 expanding-
     window folds so per-fold wins are independent trials.
  4. Bootstrapped median-threshold selection (threshold-robust operating point) plus
     a full per-fold threshold-sweep curve cross-check.
  5. Three-way comparison (old-21 / reworked-combined-32 / reworked-new-11) and the
     fixed decision gate (a)/(b)/(c) evaluated with real numbers.

The FINAL HOLDOUT (last 20%) is never touched, loaded, or evaluated here.

Reuses the EXACT labeling / embargo / calibration / simulation logic from
triple_barrier_experiment.py (imported, not reimplemented).

Run: python scripts/diagnostics/feature_rework_decisive.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "diagnostics"))

import triple_barrier_experiment as tbe  # noqa: E402
import feature_set_comparison as fsc  # noqa: E402

from ml.features.cross_asset import CROSS_ASSET_FEATURE_NAMES  # noqa: E402
from ml.features.multi_timeframe import MULTI_TF_FEATURE_NAMES  # noqa: E402

REPORT_MD: Path = Path("reports/feature_rework_non_overlapping_folds_report.md")

# --- Fold design (rolling-origin, NON-OVERLAPPING slots) -----------------------
# Pre-holdout range is partitioned into N_FOLDS contiguous slots. Each fold =
# [train of TRAIN_BARS] + [EMBARGO_BARS gap] + [remaining bars of slot = test].
# No fold's train or test data overlaps another fold's (slots are disjoint and
# train/test of different folds never share a bar range).
N_FOLDS: int = 6
TRAIN_BARS: int = 700
# --- Bootstrapped threshold selection ------------------------------------------
N_BOOTSTRAP: int = 25
MIN_TRADES_RESAMPLE: int = 3   # a resample must produce >= this many trades to nominate a threshold
MIN_TRADES_FOLD: int = 15      # adequacy bar per fold per config (as in prior passes)
# --- Configs -------------------------------------------------------------------
CONFIGS: tuple[str, ...] = ("old_21", "reworked_combined_32", "reworked_new_11")


def parse_cli() -> tuple[int, int]:
    """Minimal CLI: --n_folds N --train_bars N  (defaults above)."""
    args = sys.argv[1:]
    n_folds = N_FOLDS
    train_bars = TRAIN_BARS
    if "--n_folds" in args:
        n_folds = int(args[args.index("--n_folds") + 1])
    if "--train_bars" in args:
        train_bars = int(args[args.index("--train_bars") + 1])
    return n_folds, train_bars


@dataclass
class Fold:
    fold_id: int
    train_start_dt: str
    train_end_dt: str
    test_start_dt: str
    test_end_dt: str
    train_start_bar: int
    train_end_bar: int
    test_start_bar: int
    test_end_bar: int


def build_non_overlapping_folds(
    total_bars: int,
    timestamps: list[datetime],
    n_folds: int = N_FOLDS,
    train_bars: int = TRAIN_BARS,
) -> list[Fold]:
    """Rolling-origin, non-overlapping folds over the pre-holdout range.

    Layout (all bar ranges are half-open [start, end)):
      - holdout_start = last HOLDOUT_FRACTION of bars (reserved, untouched).
      - usable_end = holdout_start - EMBARGO_BARS so the last fold's test rows'
        triple-barrier labels never look into the holdout.
      - pre-holdout [0, usable_end) is split into n_folds contiguous slots of
        slot = usable_end // n_folds bars.
      - fold k: train = [k*slot, k*slot + train_bars),
                test  = [k*slot + train_bars + EMBARGO_BARS, (k+1)*slot).
      - The EMBARGO_BARS gap sits between train-end and test-start (labels of the
        last train row at train_end-1 extend only to test_start-1).
      - Slots are disjoint, so no fold's train or test overlaps another fold's.
    """
    holdout_start = int(total_bars * (1.0 - tbe.HOLDOUT_FRACTION))
    usable_end = holdout_start - tbe.EMBARGO_BARS
    slot = usable_end // n_folds
    if train_bars + tbe.EMBARGO_BARS > slot:
        raise ValueError(
            f"train_bars({train_bars}) + embargo({tbe.EMBARGO_BARS}) exceeds slot({slot}); "
            "reduce train_bars or n_folds"
        )
    folds: list[Fold] = []
    for k in range(n_folds):
        train_start = k * slot
        train_end = train_start + train_bars
        test_start = train_end + tbe.EMBARGO_BARS
        test_end = (k + 1) * slot
        folds.append(
            Fold(
                fold_id=k,
                train_start_dt=timestamps[train_start].isoformat(),
                train_end_dt=timestamps[train_end - 1].isoformat(),
                test_start_dt=timestamps[test_start].isoformat(),
                test_end_dt=timestamps[test_end - 1].isoformat(),
                train_start_bar=train_start,
                train_end_bar=train_end,
                test_start_bar=test_start,
                test_end_bar=test_end,
            )
        )
    return folds


def select_threshold_bootstrap(
    calibrated: tbe.ManualIsotonicCalibrator,
    X_calib: np.ndarray,
    y_calib: np.ndarray,
    bar_idx_calib: np.ndarray,
    symbol_data: dict[str, tbe.SymbolData],
    sym_order: list[str],
    bar_to_sym: dict[int, str],
    n_resamples: int = N_BOOTSTRAP,
    min_trades: int = MIN_TRADES_RESAMPLE,
) -> tuple[float | None, dict]:
    """Bootstrap the training (calib) data to pick a threshold-robust operating point.

    For each of n_resamples: draw a bootstrap sample (with replacement) of the calib
    rows, predict calibrated probabilities on it, sweep THRESHOLD_GRID, and record the
    threshold with the best mean R-multiple that still produced >= min_trades trades.
    The fold's operating threshold is the MEDIAN of the nominated thresholds. If no
    resample nominates a threshold, returns (None, ...) — caller reports instability.
    """
    rng = np.random.default_rng(tbe.RANDOM_SEED)
    classes = list(calibrated.classes_)
    n = len(y_calib)
    nominees: list[float] = []
    detail: dict = {}
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        proba = calibrated.predict_proba(X_calib[idx])
        bidx = bar_idx_calib[idx]
        best_thr: float | None = None
        best_r = -999.0
        for thr in tbe.THRESHOLD_GRID:
            r_mults = tbe.simulate_trades_on_predictions(
                proba, classes, bidx, symbol_data, sym_order, bar_to_sym, threshold=float(thr)
            )
            if len(r_mults) < min_trades:
                continue
            mr = float(np.mean(r_mults))
            if mr > best_r:
                best_r = mr
                best_thr = float(thr)
        if best_thr is not None:
            nominees.append(best_thr)
            detail[b] = {"nominated_threshold": best_thr, "best_mean_r": round(best_r, 4)}
        else:
            detail[b] = {"nominated_threshold": None, "reason": f"<{min_trades} trades at all thresholds"}
    if not nominees:
        return None, {"nominees": [], "n_nominated": 0, "detail": detail}
    med = float(np.median(nominees))
    return med, {
        "nominees": [round(t, 4) for t in nominees],
        "n_nominated": len(nominees),
        "median_threshold": round(med, 4),
        "min_threshold": round(float(np.min(nominees)), 4),
        "max_threshold": round(float(np.max(nominees)), 4),
        "detail": detail,
    }


def run_fold_new(
    fold: Fold,
    X_all: np.ndarray,
    y_all: np.ndarray,
    idx_all: np.ndarray,
    symbol_data: dict[str, tbe.SymbolData],
    bar_to_sym: dict[int, str],
    sym_order: list[str],
) -> dict:
    """Train + calibrate on the fold's FIXED train window, bootstrap-select the
    threshold, then evaluate AUC + trading simulation on the fold's test window."""
    X_tr, y_tr, idx_tr = tbe.split_by_bar_range(X_all, y_all, idx_all, fold.train_start_bar, fold.train_end_bar)
    n_tr = len(y_tr)
    calib_n = max(1, int(n_tr * tbe.CALIB_FRACTION))
    X_core, X_calib = X_tr[:-calib_n], X_tr[-calib_n:]
    y_core, y_calib = y_tr[:-calib_n], y_tr[-calib_n:]
    idx_calib = idx_tr[-calib_n:]

    calibrated, base = tbe.train_calibrated_model(X_core, y_core, X_calib, y_calib)
    classes = list(calibrated.classes_)

    med_thr, boot_detail = select_threshold_bootstrap(
        calibrated, X_calib, y_calib, idx_calib, symbol_data, sym_order, bar_to_sym
    )
    if med_thr is not None:
        threshold = med_thr
        threshold_source = "bootstrap_median"
    else:
        # No resample produced enough trades: fall back to the ORIGINAL single-point
        # selection on the calib slice (defensible, flagged as a fallback).
        threshold, _detail = tbe.select_threshold_from_train(
            calibrated, X_calib, y_calib, idx_calib, symbol_data, sym_order, bar_to_sym
        )
        threshold_source = "fallback_single_point"

    X_te, y_te, idx_te = tbe.split_by_bar_range(X_all, y_all, idx_all, fold.test_start_bar, fold.test_end_bar)
    proba_te = calibrated.predict_proba(X_te)
    metrics = tbe.compute_metrics(y_te, proba_te, classes, threshold)
    r_mults = tbe.simulate_trades_on_predictions(
        proba_te, classes, idx_te, symbol_data, sym_order, bar_to_sym, threshold=threshold
    )
    strat_ret = tbe.simulate_strategy_return(r_mults)
    n_trades = len(r_mults)
    win_rate = float(np.mean([1 if r > 0 else 0 for r in r_mults])) if r_mults else 0.0
    expectancy_r = float(np.mean(r_mults)) if r_mults else 0.0

    # Robustness cross-check: full threshold-sweep curve on the TEST window.
    sweep = []
    for thr in tbe.THRESHOLD_GRID:
        rm = tbe.simulate_trades_on_predictions(proba_te, classes, idx_te, symbol_data, sym_order, bar_to_sym, threshold=float(thr))
        sweep.append({
            "threshold": round(float(thr), 4),
            "n_trades": len(rm),
            "win_rate": round(float(np.mean([1 if r > 0 else 0 for r in rm])) if rm else 0.0, 4),
            "expectancy_r": round(float(np.mean(rm)) if rm else 0.0, 4),
            "strategy_return_pct": round(tbe.simulate_strategy_return(rm) * 100, 2),
        })

    btc = symbol_data["BTC/USDT"]
    bh = tbe.buy_and_hold_return(btc, fold.test_start_bar, fold.test_end_bar)

    return {
        "fold_id": fold.fold_id,
        "train_range": {"start": fold.train_start_dt, "end": fold.train_end_dt,
                        "start_bar": fold.train_start_bar, "end_bar": fold.train_end_bar},
        "test_range": {"start": fold.test_start_dt, "end": fold.test_end_dt,
                       "start_bar": fold.test_start_bar, "end_bar": fold.test_end_bar},
        "train_rows": int(n_tr),
        "test_rows": int(len(y_te)),
        "auc": metrics.get("roc_auc_ovr_weighted"),
        "selected_threshold": round(threshold, 4),
        "threshold_source": threshold_source,
        "bootstrap_detail": boot_detail,
        "sweep_curve": sweep,
        "simulation": {
            "n_trades": n_trades,
            "win_rate": round(win_rate, 4),
            "expectancy_r": round(expectancy_r, 4),
            "strategy_return_pct": round(strat_ret * 100, 2),
            "btc_buy_hold_return_pct": round(bh * 100, 2),
            "excess_return_vs_bh_pct": round((strat_ret - bh) * 100, 2),
        },
    }


def run_config(fold, X_all, y_all, idx_all, symbol_data, bar_to_sym, sym_order) -> dict:
    return run_fold_new(fold, X_all, y_all, idx_all, symbol_data, bar_to_sym, sym_order)


def summarize(results: list[dict], name: str) -> dict:
    aucs = [r["auc"] for r in results]
    exps = [r["simulation"]["expectancy_r"] for r in results]
    trades = [r["simulation"]["n_trades"] for r in results]
    returns = [r["simulation"]["strategy_return_pct"] for r in results]
    return {
        "config": name,
        "per_fold_auc": [round(float(a), 4) if a is not None else None for a in aucs],
        "mean_auc": round(float(np.nanmean([a for a in aucs if a is not None])), 4) if any(a is not None for a in aucs) else None,
        "per_fold_expectancy_r": [round(float(e), 4) for e in exps],
        "mean_expectancy_r": round(float(np.mean(exps)), 4) if exps else 0.0,
        "per_fold_trades": trades,
        "total_trades": int(sum(trades)),
        "per_fold_return_pct": returns,
        "mean_return_pct": round(float(np.mean(returns)), 2) if returns else 0.0,
        "per_fold_thresholds": [r["selected_threshold"] for r in results],
    }


def evaluate_gate(res_b: dict, res_a: dict, n_folds: int) -> dict:
    """Decision gate (a)/(b)/(c), thresholds FIXED before running."""
    majority = max(int(np.ceil(0.60 * n_folds)), 0)
    # (a) combined AUC > old AUC on >=60% of folds
    comb_auc = res_b["per_fold_auc"]
    old_auc = res_a["per_fold_auc"]
    auc_wins = 0
    pairs_a = []
    for c, o in zip(comb_auc, old_auc):
        if c is not None and o is not None:
            pairs_a.append(c > o)
            if c > o:
                auc_wins += 1
        else:
            pairs_a.append(None)
    gate_a = auc_wins >= majority
    # (b) no single fold >40% of combined config's total trades
    comb_trades = res_b["per_fold_trades"]
    total_trades = sum(comb_trades)
    max_share_b = max(comb_trades) / total_trades if total_trades > 0 else 0.0
    gate_b = max_share_b <= 0.40
    # (c) mean expectancy improvement positive AND no single fold >50% of total delta
    comb_exp = res_b["per_fold_expectancy_r"]
    old_exp = res_a["per_fold_expectancy_r"]
    deltas = [c - o for c, o in zip(comb_exp, old_exp)]
    total_delta = sum(deltas)
    mean_imp = float(np.mean(comb_exp)) - float(np.mean(old_exp))
    max_share_c = (max(abs(d) for d in deltas) / abs(total_delta)) if total_delta != 0 else 0.0
    gate_c = mean_imp > 0 and max_share_c <= 0.50
    return {
        "majority_needed_for_a": majority,
        "auc_wins_combined_vs_old": auc_wins,
        "auc_win_mask": pairs_a,
        "gate_a": bool(gate_a),
        "combined_total_trades": total_trades,
        "max_single_fold_trade_share": round(max_share_b, 4),
        "max_single_fold_trade_count": max(comb_trades),
        "gate_b": bool(gate_b),
        "mean_expectancy_improvement": round(mean_imp, 4),
        "total_expectancy_delta": round(total_delta, 4),
        "per_fold_expectancy_delta": [round(d, 4) for d in deltas],
        "max_single_fold_delta_share": round(max_share_c, 4),
        "gate_c": bool(gate_c),
        "all_gates_pass": bool(gate_a and gate_b and gate_c),
    }


def build_context(n_folds: int = N_FOLDS, train_bars: int = TRAIN_BARS):
    np.random.seed(tbe.RANDOM_SEED)
    engineer = tbe.FeatureEngineer()
    symbol_data = {sym: tbe.load_symbol(sym, engineer) for sym in tbe.SYMBOLS}
    labeled = tbe.build_labeled_dataset(symbol_data)

    new_full = fsc.build_new_feature_matrix_per_symbol(symbol_data)
    new_label = {sym: new_full[sym].iloc[labeled[sym][2]].to_numpy(dtype=np.float32) for sym in tbe.SYMBOLS}

    X_old_all, y_all, idx_all, bar_to_sym, sym_order = tbe.build_global_dataset(labeled, symbol_data)
    X_new_all, _, _, _, _ = fsc.build_global_X(new_label, labeled, tbe.SYMBOLS)
    comb_label = {sym: np.hstack([labeled[sym][0], new_label[sym]]) for sym in tbe.SYMBOLS}
    X_comb_all, _, _, _, _ = fsc.build_global_X(comb_label, labeled, tbe.SYMBOLS)

    btc = symbol_data["BTC/USDT"]
    folds = build_non_overlapping_folds(len(btc.close), btc.timestamps, n_folds, train_bars)
    return symbol_data, labeled, X_old_all, X_comb_all, X_new_all, y_all, idx_all, bar_to_sym, sym_order, folds


def main() -> None:
    np.random.seed(tbe.RANDOM_SEED)
    n_folds, train_bars = parse_cli()
    report_suffix = f"f{n_folds}_t{train_bars}"
    report_json = Path(f"reports/feature_rework_non_overlapping_folds_{report_suffix}.json")
    print("=" * 80)
    print("DECISIVE REWORK PASS — leave-one-out cross-asset / non-overlapping folds")
    print("  / bootstrapped median threshold / three-way comparison / decision gate")
    print(f"  git_commit={tbe.git_commit_hash()}  n_folds={n_folds}  train_bars={train_bars}")
    print(f"  cross_asset({len(CROSS_ASSET_FEATURE_NAMES)}): {CROSS_ASSET_FEATURE_NAMES}")
    print(f"  multi_tf({len(MULTI_TF_FEATURE_NAMES)}): {MULTI_TF_FEATURE_NAMES}")
    print("  holdout untouched (last ~20% reserved)")

    symbol_data, labeled, X_old_all, X_comb_all, X_new_all, y_all, idx_all, bar_to_sym, sym_order, folds = build_context(n_folds, train_bars)
    print(f"\n[1] Data loaded. Global rows={len(y_all)} across {len(sym_order)} symbols.")

    btc_4h = pd.DataFrame({"close": symbol_data["ETH/USDT"].close},
                          index=pd.DatetimeIndex(symbol_data["ETH/USDT"].timestamps))
    sample_ts = list(pd.DatetimeIndex(symbol_data["ETH/USDT"].timestamps)[5000:5010])
    trace = fsc.trace_asof_mapping(btc_4h, fsc.load_frame("ETH/USDT", "1h"), fsc.load_frame("ETH/USDT", "1d"), sample_ts)
    leak_ok = all(r["leak_ok_1h"] and r["leak_ok_1d"] for r in trace)
    print(f"[2] MTF leakage trace: all_leak_ok={leak_ok}")
    if not leak_ok:
        raise SystemExit("STOP: multi-timeframe folding leaked a not-yet-closed bar.")

    print(f"\n[3] Fold structure ({n_folds} non-overlapping rolling-origin folds):")
    for f in folds:
        print(f"  fold {f.fold_id}: train=[{f.train_start_dt[:10]}..{f.train_end_dt[:10]}] "
              f"({f.train_end_bar - f.train_start_bar} bars)  embargo  "
              f"test=[{f.test_start_dt[:10]}..{f.test_end_dt[:10]}] ({f.test_end_bar - f.test_start_bar} bars)")

    configs_X = {"old_21": X_old_all, "reworked_combined_32": X_comb_all, "reworked_new_11": X_new_all}
    results: dict[str, list[dict]] = {c: [] for c in CONFIGS}
    print("\n[4] Running per-fold train/calib/bootstrap/eval for all three configs...")
    for fi, fold in enumerate(folds):
        print(f"  fold {fold.fold_id}:")
        for cfg in CONFIGS:
            fr = run_config(fold, configs_X[cfg], y_all, idx_all, symbol_data, bar_to_sym, sym_order)
            results[cfg].append(fr)
            s = fr["simulation"]
            bt = fr["bootstrap_detail"]
            nom = bt.get("n_nominated", 0) if isinstance(bt, dict) else 0
            print(f"    {cfg:<20} auc={fr['auc']} thr={fr['selected_threshold']} "
                  f"[{fr['threshold_source']}] (boot nom={nom}) trades={s['n_trades']} win={s['win_rate']} "
                  f"expR={s['expectancy_r']} ret={s['strategy_return_pct']}%")

    sums = {cfg: summarize(results[cfg], cfg) for cfg in CONFIGS}
    print("\n[5] Summary (per config):")
    for cfg in CONFIGS:
        s = sums[cfg]
        print(f"  {cfg:<20} mean_auc={s['mean_auc']} mean_expR={s['mean_expectancy_r']} "
              f"total_trades={s['total_trades']} mean_ret={s['mean_return_pct']}%")

    gate = evaluate_gate(sums["reworked_combined_32"], sums["old_21"], n_folds)
    print("\n[6] DECISION GATE (thresholds fixed before running):")
    print(f"  (a) combined AUC > old AUC on >= {gate['majority_needed_for_a']}/{n_folds} folds: "
          f"{gate['auc_wins_combined_vs_old']} wins -> {'PASS' if gate['gate_a'] else 'FAIL'}")
    print(f"  (b) max single-fold share of combined trades <= 40%: "
          f"{gate['max_single_fold_trade_share']:.3f} ({gate['max_single_fold_trade_count']}/{gate['combined_total_trades']}) "
          f"-> {'PASS' if gate['gate_b'] else 'FAIL'}")
    print(f"  (c) mean exp improvement {gate['mean_expectancy_improvement']:+.4f} R, max delta share "
          f"{gate['max_single_fold_delta_share']:.3f} <= 0.5 -> {'PASS' if gate['gate_c'] else 'FAIL'}")
    verdict = "PROCEED (holdout proposal, awaiting explicit confirmation)" if gate["all_gates_pass"] else "SHELVE"
    print(f"\n  FINAL VERDICT: {verdict}")

    report = {
        "experiment": "feature_rework_decisive_non_overlapping_folds",
        "git_commit": tbe.git_commit_hash(),
        "created_at": datetime.now(UTC).isoformat(),
        "config": {
            "random_seed": tbe.RANDOM_SEED, "atr_multiplier": tbe.ATR_MULTIPLIER,
            "max_hold_bars": tbe.MAX_HOLD_BARS, "embargo_bars": tbe.EMBARGO_BARS,
            "n_folds": n_folds, "train_bars": train_bars, "n_bootstrap": N_BOOTSTRAP,
            "min_trades_resample": MIN_TRADES_RESAMPLE, "min_trades_fold": MIN_TRADES_FOLD,
            "holdout_untouched": True,
            "cross_asset_features": CROSS_ASSET_FEATURE_NAMES,
            "multi_tf_features": MULTI_TF_FEATURE_NAMES,
        },
        "fold_boundaries": [
            {"fold": f.fold_id,
             "train_start": f.train_start_dt, "train_end": f.train_end_dt,
             "test_start": f.test_start_dt, "test_end": f.test_end_dt,
             "train_start_bar": f.train_start_bar, "train_end_bar": f.train_end_bar,
             "test_start_bar": f.test_start_bar, "test_end_bar": f.test_end_bar}
            for f in folds
        ],
        "leakage_trace": {"all_leak_ok": leak_ok},
        "configs": {cfg: {"summary": sums[cfg], "per_fold": results[cfg]} for cfg in CONFIGS},
        "decision_gate": gate,
        "verdict": verdict,
    }
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\n  Full report: {report_json}")
    print("=" * 80)


if __name__ == "__main__":
    main()
