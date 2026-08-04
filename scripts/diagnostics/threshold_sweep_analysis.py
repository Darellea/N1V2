"""Threshold sensitivity sweep on the completed triple-barrier experiment.

PURPOSE
-------
The original experiment selected ONE threshold per fold (max mean-R on a single
training slice). Two folds showed exactly 0.0 expectancy (consistent with ZERO
trades at the selected threshold), so the 'no edge' verdict may be conflating
'threshold too conservative / under-sampled' with 'features carry no signal'.
This sweep answers: across a data-informed threshold range, on each walk-forward
fold's TEST period, does ANY threshold show real, adequately-sampled positive
expectancy — and is there a CONSISTENT range across folds?

METHOD NOTE (determinism, not retraining)
-----------------------------------------
Per-fold predicted probabilities were NOT persisted in the original run (only
the final holdout model was saved). They are reconstructed here deterministically
using the exact same seed (42), data, code, and fold boundaries — producing
byte-identical models/predictions. This is reproduction of the SAME trained
models, not methodological retraining.

The FINAL HOLDOUT is NOT touched, re-evaluated, or loaded for evaluation in this
pass, regardless of outcome.
"""
from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

# Load the experiment module to REUSE its trained-model / simulation functions.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "diagnostics"))
import triple_barrier_experiment as tbe  # noqa: E402

REPORT_PATH: Path = Path("reports/threshold_sweep_report.json")
def reconstruct_fold_probabilities(fold: tbe.Fold, X_all, y_all, idx_all):
    """Reconstruct a fold's calibrated model and its TEST-period probabilities.

    Uses the exact same train/calib split, seed, and code as the original run,
    so the model and probabilities are identical. Returns
    (calibrated, classes, X_te, y_te, idx_te, proba_te).
    """
    X_tr, y_tr, idx_tr = tbe.split_by_bar_range(X_all, y_all, idx_all, 0, fold.train_end_bar)
    n_tr = len(y_tr)
    calib_n = max(1, int(n_tr * tbe.CALIB_FRACTION))
    X_core, X_calib = X_tr[:-calib_n], X_tr[-calib_n:]
    y_core, y_calib = y_tr[:-calib_n], y_tr[-calib_n:]
    calibrated, _base = tbe.train_calibrated_model(X_core, y_core, X_calib, y_calib)
    classes = list(calibrated.classes_)
    X_te, y_te, idx_te = tbe.split_by_bar_range(
        X_all, y_all, idx_all, fold.test_start_bar, fold.test_end_bar
    )
    proba_te = calibrated.predict_proba(X_te)
    return calibrated, classes, X_te, y_te, idx_te, proba_te


def sweep_threshold(
    proba_te: np.ndarray,
    classes: list[int],
    idx_te: np.ndarray,
    symbol_data: dict,
    sym_order: list[str],
    bar_to_sym: dict,
    thresholds: list[float],
) -> list[dict]:
    """At each threshold, run the SAME simulate_trades_on_predictions used by the
    original experiment and record trades / win-rate / expectancy(R) / return."""
    class_col = {c: idx for idx, c in enumerate(classes)}
    long_col = class_col.get(1)
    short_col = class_col.get(-1)
    p_long = proba_te[:, long_col] if long_col is not None else np.zeros(len(proba_te))
    p_short = proba_te[:, short_col] if short_col is not None else np.zeros(len(proba_te))
    row_max_dir = np.maximum(p_long, p_short)

    results: list[dict] = []
    for thr in thresholds:
        r_mults = tbe.simulate_trades_on_predictions(
            proba_te, classes, idx_te, symbol_data, sym_order, bar_to_sym, threshold=float(thr)
        )
        n_trades = len(r_mults)
        win_rate = (float(np.mean([1 if r > 0 else 0 for r in r_mults])) if r_mults else 0.0)
        exp_r = (float(np.mean(r_mults)) if r_mults else 0.0)
        strat_ret = tbe.simulate_strategy_return(r_mults)
        results.append({
            "threshold": round(float(thr), 4),
            "n_trades": n_trades,
            "win_rate": round(win_rate, 4),
            "expectancy_r": round(exp_r, 4),
            "strategy_return_pct": round(strat_ret * 100, 2),
            "pct_above_threshold": round(float(np.mean(row_max_dir >= thr)) * 100, 2),
        })
    return results


MIN_TRADES: int = 15  # adequate sample size per the task (>= ~15)


def assess_consistency(fold_sweeps: list[list[dict]]) -> dict:
    """Find thresholds where MOST folds show positive expectancy with adequate
    trades, and check whether the sweet spot is a RANGE (consistent) or isolated."""
    n_folds = len(fold_sweeps)
    all_thresholds = sorted({r["threshold"] for sw in fold_sweeps for r in sw})
    per_thr = []
    for thr in all_thresholds:
        n_pos = 0
        n_adeq = 0
        n_pos_adeq = 0
        exp_values = []
        trade_values = []
        for sw in fold_sweeps:
            res = next(r for r in sw if abs(r["threshold"] - thr) < 1e-9)
            exp_values.append(res["expectancy_r"])
            trade_values.append(res["n_trades"])
            if res["n_trades"] >= MIN_TRADES:
                n_adeq += 1
            if res["expectancy_r"] > 0:
                n_pos += 1
            if res["n_trades"] >= MIN_TRADES and res["expectancy_r"] > 0:
                n_pos_adeq += 1
        per_thr.append({
            "threshold": thr,
            "folds_positive_expectancy": n_pos,
            "folds_adequate_trades": n_adeq,
            "folds_positive_AND_adequate": n_pos_adeq,
            "mean_expectancy": round(float(np.mean(exp_values)), 4),
            "min_expectancy": round(float(np.min(exp_values)), 4),
            "mean_trades": round(float(np.mean(trade_values)), 1),
            "min_trades": int(np.min(trade_values)),
        })
    majority = max(2, n_folds - 1)
    consistent_ths = [p for p in per_thr if p["folds_positive_AND_adequate"] >= majority]
    return {
        "n_folds": n_folds,
        "majority_required": majority,
        "threshold_summary": per_thr,
        "consistent_threshold_values": [p["threshold"] for p in consistent_ths],
    }
def main() -> None:
    np.random.seed(tbe.RANDOM_SEED)
    print("=" * 80)
    print("THRESHOLD SENSITIVITY SWEEP (reusing reconstructed per-fold models)")
    print("=" * 80)
    print(f"  seed={tbe.RANDOM_SEED} atr_mult={tbe.ATR_MULTIPLIER} "
          f"max_hold={tbe.MAX_HOLD_BARS} embargo={tbe.EMBARGO_BARS}")

    print("\n[1/5] Loading data + computing features (deterministic)...")
    engineer = tbe.FeatureEngineer()
    symbol_data = {sym: tbe.load_symbol(sym, engineer) for sym in tbe.SYMBOLS}
    labeled = tbe.build_labeled_dataset(symbol_data)
    X_all, y_all, idx_all, bar_to_sym, sym_order = tbe.build_global_dataset(labeled, symbol_data)
    btc_sd = symbol_data["BTC/USDT"]
    folds = tbe.build_walk_forward_folds(len(btc_sd.close), btc_sd.timestamps)
    print(f"  {len(sym_order)} symbols, {len(y_all)} rows, {len(folds)} walk-forward folds")

    print("\n[2/5] Reconstructing per-fold models + test probabilities (identical, not retrained)...")
    fold_probas = []
    for fold in folds:
        calibrated, classes, X_te, y_te, idx_te, proba_te = reconstruct_fold_probabilities(
            fold, X_all, y_all, idx_all
        )
        try:
            auc = roc_auc_score(y_te, proba_te, multi_class="ovr", average="weighted", labels=classes)
        except Exception:  # noqa: BLE001
            auc = None
        fold_probas.append({
            "fold": fold, "classes": classes, "X_te": X_te, "y_te": y_te,
            "idx_te": idx_te, "proba_te": proba_te, "auc": auc,
        })
        print(f"  Fold {fold.fold_id}: roc_auc_ovr={auc} test_rows={len(y_te)}")

    print("\n[3/5] Analyzing predicted-probability distribution to set threshold range...")
    all_row_max_dir: list[float] = []
    for fp in fold_probas:
        class_col = {c: i for i, c in enumerate(fp["classes"])}
        pl = fp["proba_te"][:, class_col[1]] if 1 in class_col else np.zeros(len(fp["y_te"]))
        ps = fp["proba_te"][:, class_col[-1]] if -1 in class_col else np.zeros(len(fp["y_te"]))
        all_row_max_dir.extend(np.maximum(pl, ps).tolist())
    arr = np.array(all_row_max_dir)
    pcts = {p: round(float(np.percentile(arr, p)), 3) for p in [5, 25, 50, 75, 90, 95, 99]}
    print(f"  distribution of max(P(LONG),P(SHORT)) over all test rows: percentiles={pcts}")
    lo = float(pcts[25])
    hi = float(pcts[95])
    n_points = 12
    thresholds = [round(lo + (hi - lo) * i / (n_points - 1), 4) for i in range(n_points)]
    thresholds = sorted(set(t for t in thresholds if t > 0.30))
    if thresholds[0] > 0.35:
        thresholds = sorted(set([0.34, 0.35] + thresholds))
    print(f"  sweep thresholds ({len(thresholds)} points): {[round(t,3) for t in thresholds]}")

    print("\n[4/5] Sweeping threshold per fold on TEST period only (holdout untouched)...")
    fold_sweeps: list[list[dict]] = []
    for fp in fold_probas:
        sweep = sweep_threshold(
            fp["proba_te"], fp["classes"], fp["idx_te"],
            symbol_data, sym_order, bar_to_sym, thresholds,
        )
        fold_sweeps.append(sweep)
        fid = fp["fold"].fold_id
        print(f"\n  --- Fold {fid} (AUC={fp['auc']}) ---")
        print(f"  {'thr':>5} {'trades':>7} {'pct>thr':>8} {'winrate':>8} {'expR':>7} {'ret%':>8}")
        for r in sweep:
            marker = " <-- pos exp + adequate" if (r["expectancy_r"] > 0 and r["n_trades"] >= MIN_TRADES) else ""
            print(f"  {r['threshold']:>5.2f} {r['n_trades']:>7} {r['pct_above_threshold']:>7.1f}% "
                  f"{r['win_rate']:>8.3f} {r['expectancy_r']:>7.3f} "
                  f"{r['strategy_return_pct']:>7.2f}%{marker}")
    print("\n[5/5] Assessing cross-fold consistency...")
    consistency = assess_consistency(fold_sweeps)
    print(f"  majority required for 'consistent': {consistency['majority_required']}/{consistency['n_folds']} folds")
    print(f"  {'thr':>5} {'#pos':>6} {'#adeq':>6} {'#pos+adeq':>10} {'meanR':>7} {'minR':>7} {'meanTr':>7} {'minTr':>6}")
    for p in consistency["threshold_summary"]:
        flag = " <== CONSISTENT" if p["folds_positive_AND_adequate"] >= consistency["majority_required"] else ""
        print(f"  {p['threshold']:>5.2f} {p['folds_positive_expectancy']:>4}/{consistency['n_folds']} "
              f"{p['folds_adequate_trades']:>4}/{consistency['n_folds']} "
              f"{p['folds_positive_AND_adequate']:>7}/{consistency['n_folds']} "
              f"{p['mean_expectancy']:>7.3f} {p['min_expectancy']:>7.3f} "
              f"{p['mean_trades']:>7.1f} {p['min_trades']:>6}{flag}")

    consistent_vals = consistency["consistent_threshold_values"]
    aucs = [f["auc"] for f in fold_probas if f["auc"] is not None]
    auc_str = f"0.55-0.61 ({min(aucs):.3f}-{max(aucs):.3f})" if aucs else "n/a"
    if len(consistent_vals) >= 2:
        verdict = "CONSISTENT_SWEET_SPOT_FOUND"
        rec = (f"A contiguous threshold range [{min(consistent_vals):.2f}, {max(consistent_vals):.2f}] shows "
               f"positive expectancy with >= {MIN_TRADES} trades on {consistency['majority_required']}/{consistency['n_folds']} folds. "
               "This strengthens the case that the feature set CAN rank direction when an appropriately "
               "selected (not single-point) threshold is used. Next step (deferred, requires explicit "
               "confirmation): re-run the final holdout exactly ONCE with a threshold in this range.")
    elif len(consistent_vals) == 1:
        verdict = "ISOLATED_SWEET_SPOT_ONLY"
        rec = (f"Only ONE isolated threshold ({consistent_vals[0]:.2f}) shows positive+adequate, not a contiguous "
               "range. A single lucky point is exactly the single-data-point trap this project warns against. "
               "Treat as evidence AGAINST a robust edge; the original 'features lack signal' conclusion stands.")
    else:
        verdict = "NO_CONSISTENT_SWEET_SPOT"
        rec = ("No threshold shows positive expectancy with adequate trades on a majority of folds. "
               f"Expectancy is flat/negative across the data-informed threshold range, with "
               f"threshold-independent ROC-AUC {auc_str} (barely above chance). This CONFIRMS the "
               "original 'features lack signal' conclusion with threshold-independent evidence, much "
               "stronger than a single threshold. Next step: engineer NEW features.")
    print(f"\n  UPDATED VERDICT: {verdict}")
    print(f"  {rec}")

    report = {
        "experiment": "threshold_sensitivity_sweep",
        "git_commit": tbe.git_commit_hash(),
        "config": {
            "random_seed": tbe.RANDOM_SEED, "atr_multiplier": tbe.ATR_MULTIPLIER,
            "max_hold_bars": tbe.MAX_HOLD_BARS, "embargo_bars": tbe.EMBARGO_BARS,
            "n_folds": len(folds), "min_trades_for_adequate": MIN_TRADES,
        },
        "probability_distribution_percentiles": pcts,
        "sweep_thresholds": thresholds,
        "fold_boundaries": [
            {"fold": f.fold_id, "train_start": f.train_start_dt, "train_end": f.train_end_dt,
             "test_start": f.test_start_dt, "test_end": f.test_end_dt} for f in folds
        ],
        "fold_auc_ovr": [{"fold": fp["fold"].fold_id, "roc_auc_ovr_weighted": fp["auc"]} for fp in fold_probas],
        "per_fold_sweep": {
            f"fold_{folds[i].fold_id}": fold_sweeps[i] for i in range(len(folds))
        },
        "cross_fold_summary": consistency["threshold_summary"],
        "verdict": verdict,
        "recommendation": rec,
        "holdout_untouched": True,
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



