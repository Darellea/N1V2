"""Fold-3 threshold sweep: old (21) vs combined (21+13) configs.

PURPOSE
-------
The feature-set comparison showed combined-config fold 3 exploding from 3 trades
(old, threshold 0.5) to 63 trades (combined, threshold 0.3) — 61% of the combined
config's 103 total trades. The question: is that explosion genuine added signal,
or is it the same single-point-threshold-selection fragility seen earlier on the
OLD config (where fold 3 had near-zero trades because a single-point-optimized
threshold landed in an overly CONSERVATIVE region), this time landing in an
unusually PERMISSIVE region?

This script sweeps the classification threshold across a fine grid on fold 3's
TEST period for BOTH configs, reports trades / win-rate / expectancy(R) /
total-return at each point, marks where each config's actually-used (single-point
optimized) threshold falls, and runs a fixed-shared-threshold comparison.

METHOD NOTE (determinism, not retraining)
-----------------------------------------
Per-fold models/predictions were never persisted (only the final holdout model
was saved). They are reconstructed here deterministically with the exact same
seed (42), data, code, and fold boundaries used by
feature_set_comparison.py / triple_barrier_experiment.py — producing byte-identical
models/predictions (verified against the recorded report: combined fold3 AUC
0.5955 / 63 trades @0.3, old fold3 AUC 0.5888 / 3 trades @0.5).

The FINAL HOLDOUT is NOT touched, re-evaluated, or loaded in this pass.
"""
from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "diagnostics"))

import triple_barrier_experiment as tbe  # noqa: E402
import feature_set_comparison as fsc  # noqa: E402

REPORT_PATH: Path = Path("reports/fold3_threshold_sweep_report.json")
MIN_TRADES: int = 15  # adequate sample per earlier sweep convention
OPT_THRESHOLDS: dict[str, float] = {"old_21_features": 0.5, "combined_21_plus_new": 0.3}


def build_context():
    np.random.seed(tbe.RANDOM_SEED)
    engineer = tbe.FeatureEngineer()
    symbol_data = {sym: tbe.load_symbol(sym, engineer) for sym in tbe.SYMBOLS}
    labeled = tbe.build_labeled_dataset(symbol_data)

    new_full = fsc.build_new_feature_matrix_per_symbol(symbol_data)
    new_label = {sym: new_full[sym].iloc[labeled[sym][2]].to_numpy(dtype=np.float32) for sym in tbe.SYMBOLS}

    X_old, y_all, idx_all, bar_to_sym, sym_order = tbe.build_global_dataset(labeled, symbol_data)
    comb_label = {sym: np.hstack([labeled[sym][0], new_label[sym]]) for sym in tbe.SYMBOLS}
    X_comb, _, _, _, _ = fsc.build_global_X(comb_label, labeled, tbe.SYMBOLS)

    btc = symbol_data["BTC/USDT"]
    folds = tbe.build_walk_forward_folds(len(btc.close), btc.timestamps)
    fold3 = folds[3]
    return symbol_data, labeled, X_old, X_comb, y_all, idx_all, bar_to_sym, sym_order, fold3


def reconstruct_fold3(config_X, y_all, idx_all, fold3):
    proba_te, classes = fsc.reconstruct_fold_probabilities(fold3, config_X, y_all, idx_all)
    _, y_te, idx_te = tbe.split_by_bar_range(config_X, y_all, idx_all, fold3.test_start_bar, fold3.test_end_bar)
    try:
        auc = roc_auc_score(y_te, proba_te, multi_class="ovr", average="weighted", labels=classes)
    except Exception:  # noqa: BLE001
        auc = None
    return proba_te, classes, idx_te, y_te, auc


def max_dir_probs(proba_te, classes) -> np.ndarray:
    class_col = {c: i for i, c in enumerate(classes)}
    pl = proba_te[:, class_col[1]] if 1 in class_col else np.zeros(len(proba_te))
    ps = proba_te[:, class_col[-1]] if -1 in class_col else np.zeros(len(proba_te))
    return np.maximum(pl, ps)


def sweep_one(proba_te, classes, idx_te, symbol_data, sym_order, bar_to_sym, thresholds) -> list[dict]:
    results: list[dict] = []
    for thr in thresholds:
        r_mults = tbe.simulate_trades_on_predictions(
            proba_te, classes, idx_te, symbol_data, sym_order, bar_to_sym, threshold=float(thr)
        )
        n_trades = len(r_mults)
        win_rate = float(np.mean([1 if r > 0 else 0 for r in r_mults])) if r_mults else 0.0
        exp_r = float(np.mean(r_mults)) if r_mults else 0.0
        strat_ret = tbe.simulate_strategy_return(r_mults)
        results.append({
            "threshold": round(float(thr), 4),
            "n_trades": n_trades,
            "win_rate": round(win_rate, 4),
            "expectancy_r": round(exp_r, 4),
            "strategy_return_pct": round(strat_ret * 100, 2),
        })
    return results


def stability_analysis(sweep: list[dict], opt_thr: float) -> dict:
    """Characterize the threshold region around each config's optimized threshold."""
    opt_row = next(r for r in sweep if abs(r["threshold"] - opt_thr) < 1e-9)
    idx = sweep.index(opt_row)
    lo, hi = max(0, idx - 3), min(len(sweep), idx + 4)
    neighborhood = sweep[lo:hi]
    deltas = []
    for a, b in zip(neighborhood, neighborhood[1:]):
        if b["n_trades"] >= 0:
            deltas.append(b["n_trades"] - a["n_trades"])
    max_swing = max(abs(d) for d in deltas) if deltas else 0
    # Trade-count ratio over a symmetric +/-0.05 threshold window (or as wide as available)
    up_row = sweep[min(len(sweep) - 1, idx + 2)]
    down_row = sweep[max(0, idx - 2)]
    ratio_hi = (up_row["n_trades"] / opt_row["n_trades"]) if opt_row["n_trades"] else None
    ratio_lo = (down_row["n_trades"] / opt_row["n_trades"]) if opt_row["n_trades"] else None
    return {
        "optimized_threshold": opt_thr,
        "optimized_trades": opt_row["n_trades"],
        "optimized_expectancy_r": opt_row["expectancy_r"],
        "max_neighbor_trade_swing": max_swing,
        "trades_at_thr_plus_0.05": up_row["n_trades"],
        "trades_at_thr_minus_0.05": down_row["n_trades"],
        "trade_ratio_hi": round(ratio_hi, 3) if ratio_hi is not None else None,
        "trade_ratio_lo": round(ratio_lo, 3) if ratio_lo is not None else None,
        "is_grid_boundary": opt_row is sweep[0],
    }


def fixed_threshold_comparison(old_sweep, comb_sweep) -> list[dict]:
    """Compare configs at every SHARED threshold value in both sweeps."""
    shared = sorted({r["threshold"] for r in old_sweep} & {r["threshold"] for r in comb_sweep})
    rows = []
    for thr in shared:
        o = next(r for r in old_sweep if r["threshold"] == thr)
        c = next(r for r in comb_sweep if r["threshold"] == thr)
        rows.append({
            "threshold": thr,
            "old_trades": o["n_trades"], "old_expectancy_r": o["expectancy_r"],
            "old_return_pct": o["strategy_return_pct"],
            "comb_trades": c["n_trades"], "comb_expectancy_r": c["expectancy_r"],
            "comb_return_pct": c["strategy_return_pct"],
            "trades_delta": c["n_trades"] - o["n_trades"],
            "expectancy_delta": round(c["expectancy_r"] - o["expectancy_r"], 4),
        })
    return rows


def build_threshold_grid(pcts_old: np.ndarray, pcts_comb: np.ndarray) -> list[float]:
    """Data-informed fine grid spanning both configs' fold-3 max-dir distributions.

    p25 of the lower config to p95 of the higher config, in 0.02 steps, plus the
    THRESHOLD_GRID points (0.30..0.70 step 0.05) and both optimized thresholds.
    """
    lo = min(float(np.percentile(pcts_old, 25)), float(np.percentile(pcts_comb, 25)))
    hi = max(float(np.percentile(pcts_old, 99)), float(np.percentile(pcts_comb, 99)))
    lo = min(lo, 0.20)
    hi = max(hi, 0.70)
    grid = sorted(set(np.round(np.arange(lo, hi + 1e-9, 0.02), 4).tolist()))
    grid = sorted(set(grid + list(tbe.THRESHOLD_GRID) + [0.5, 0.3]))
    return [round(t, 4) for t in grid if t > 0.0]


def main() -> None:
    print("=" * 80)
    print("FOLD-3 THRESHOLD SENSITIVITY SWEEP (old 21 vs combined 21+13)")
    print(f"  seed={tbe.RANDOM_SEED} holdout untouched")
    print("=" * 80)

    symbol_data, labeled, X_old, X_comb, y_all, idx_all, bar_to_sym, sym_order, fold3 = build_context()
    print(f"\n[1/5] Fold 3: train_end_bar={fold3.train_end_bar} "
          f"test=[{fold3.test_start_bar}..{fold3.test_end_bar}] ({fold3.test_start_dt[:10]}..{fold3.test_end_dt[:10]})")

    print("\n[2/5] Reconstructing fold-3 models (old + combined) — deterministic, not retrained...")
    proba_old, classes_old, idx_te_old, y_te, auc_old = reconstruct_fold3(X_old, y_all, idx_all, fold3)
    proba_comb, classes_comb, idx_te_comb, _, auc_comb = reconstruct_fold3(X_comb, y_all, idx_all, fold3)
    print(f"  old      : AUC={auc_old} test_rows={len(y_te)}")
    print(f"  combined : AUC={auc_comb} test_rows={len(y_te)}")

    # Sanity check against recorded report before sweeping.
    rm_old = tbe.simulate_trades_on_predictions(proba_old, classes_old, idx_te_old, symbol_data, sym_order, bar_to_sym, threshold=0.5)
    rm_comb = tbe.simulate_trades_on_predictions(proba_comb, classes_comb, idx_te_comb, symbol_data, sym_order, bar_to_sym, threshold=0.3)
    assert len(rm_old) == 3, f"old fold3 @0.5 trades={len(rm_old)} != recorded 3"
    assert len(rm_comb) == 63, f"combined fold3 @0.3 trades={len(rm_comb)} != recorded 63"
    print("  reconstruction verified: old@0.5=3 trades, combined@0.3=63 trades (matches report)")

    print("\n[3/5] Analyzing fold-3 max-dir probability distributions...")
    md_old = max_dir_probs(proba_old, classes_old)
    md_comb = max_dir_probs(proba_comb, classes_comb)
    for name, arr in [("old", md_old), ("combined", md_comb)]:
        pcts = {p: round(float(np.percentile(arr, p)), 4) for p in [5, 25, 50, 75, 95, 99]}
        print(f"  {name:<10} max-dir pcts: {pcts}")
    thresholds = build_threshold_grid(md_old, md_comb)
    print(f"  sweep thresholds ({len(thresholds)} points): "
          f"{[round(t,3) for t in thresholds]}")

    print("\n[4/5] Sweeping threshold on fold-3 TEST period for both configs...")
    old_sweep = sweep_one(proba_old, classes_old, idx_te_old, symbol_data, sym_order, bar_to_sym, thresholds)
    comb_sweep = sweep_one(proba_comb, classes_comb, idx_te_comb, symbol_data, sym_order, bar_to_sym, thresholds)

    for name, sw, opt in [("OLD-21", old_sweep, OPT_THRESHOLDS["old_21_features"]),
                          ("COMBINED-34", comb_sweep, OPT_THRESHOLDS["combined_21_plus_new"])]:
        print(f"\n  --- {name} (optimized threshold = {opt}) ---")
        print(f"  {'thr':>5} {'trades':>7} {'winrate':>8} {'expR':>7} {'ret%':>8}   marker")
        for r in sw:
            marker = " <== OPTIMIZED" if abs(r["threshold"] - opt) < 1e-9 else ""
            adequate = " (>=15)" if r["n_trades"] >= MIN_TRADES else ""
            print(f"  {r['threshold']:>5.2f} {r['n_trades']:>7} {r['win_rate']:>8.3f} "
                  f"{r['expectancy_r']:>7.3f} {r['strategy_return_pct']:>7.2f}%{marker}{adequate}")

    print("\n[5/5] Stability + fixed-shared-threshold comparison...")
    st_old = stability_analysis(old_sweep, OPT_THRESHOLDS["old_21_features"])
    st_comb = stability_analysis(comb_sweep, OPT_THRESHOLDS["combined_21_plus_new"])
    for name, st in [("old-21", st_old), ("combined-34", st_comb)]:
        print(f"  {name}: opt_thr={st['optimized_threshold']} trades={st['optimized_trades']} "
              f"expR={st['optimized_expectancy_r']} max_neighbor_swing={st['max_neighbor_trade_swing']} "
              f"trades@+0.05={st['trades_at_thr_plus_0.05']} trades@-0.05={st['trades_at_thr_minus_0.05']} "
              f"is_grid_boundary={st['is_grid_boundary']}")

    fixed = fixed_threshold_comparison(old_sweep, comb_sweep)
    print(f"\n  Fixed shared-threshold comparison ({len(fixed)} shared points):")
    print(f"  {'thr':>5} {'oldTr':>6} {'combTr':>6} {'dTr':>5} {'oldExp':>7} {'combExp':>7} {'dExp':>7}")
    for r in fixed:
        print(f"  {r['threshold']:>5.2f} {r['old_trades']:>6} {r['comb_trades']:>6} "
              f"{r['trades_delta']:>5} {r['old_expectancy_r']:>7.3f} {r['comb_expectancy_r']:>7.3f} "
              f"{r['expectancy_delta']:>7.3f}")

    # Verdict computation.
    opt_old_row = next(r for r in old_sweep if r["threshold"] == OPT_THRESHOLDS["old_21_features"])
    opt_comb_row = next(r for r in comb_sweep if r["threshold"] == OPT_THRESHOLDS["combined_21_plus_new"])
    # Choose a fair shared threshold: lowest shared threshold where old has >= MIN_TRADES
    fair_rows = [r for r in fixed if r["old_trades"] >= MIN_TRADES and r["comb_trades"] >= MIN_TRADES]
    fair = fair_rows[0] if fair_rows else (fixed[-1] if fixed else None)
    # Primary fair comparison: the combined config's own optimized threshold (0.30),
    # held constant for both — the natural "at the same cutoff the combined config
    # actually used, what does the old config do?" test.
    primary = next((r for r in fixed if abs(r["threshold"] - OPT_THRESHOLDS["combined_21_plus_new"]) < 1e-9), None)

    report = {
        "experiment": "fold3_threshold_sweep_old_vs_combined",
        "git_commit": tbe.git_commit_hash(),
        "config": {
            "random_seed": tbe.RANDOM_SEED, "atr_multiplier": tbe.ATR_MULTIPLIER,
            "max_hold_bars": tbe.MAX_HOLD_BARS, "embargo_bars": tbe.EMBARGO_BARS,
            "min_trades_for_adequate": MIN_TRADES, "holdout_untouched": True,
            "fold3": {"fold_id": fold3.fold_id, "train_end_bar": fold3.train_end_bar,
                      "test_start_bar": fold3.test_start_bar, "test_end_bar": fold3.test_end_bar,
                      "test_start_dt": fold3.test_start_dt, "test_end_dt": fold3.test_end_dt},
        },
        "fold3_auc_ovr": {"old": auc_old, "combined": auc_comb},
        "max_dir_prob_percentiles": {
            "old": {p: round(float(np.percentile(md_old, p)), 4) for p in [5, 25, 50, 75, 95, 99]},
            "combined": {p: round(float(np.percentile(md_comb, p)), 4) for p in [5, 25, 50, 75, 95, 99]},
        },
        "sweep_thresholds": thresholds,
        "optimized_thresholds": OPT_THRESHOLDS,
        "per_config_sweep": {
            "old_21_features": old_sweep,
            "combined_21_plus_new": comb_sweep,
        },
        "optimized_point_rows": {
            "old": opt_old_row,
            "combined": opt_comb_row,
        },
        "stability": {"old": st_old, "combined": st_comb},
        "fixed_shared_threshold_comparison": fixed,
        "fair_shared_threshold": fair,
        "primary_fair_comparison_at_combined_opt": primary,
        "created_at": datetime.now(UTC).isoformat(),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\n  Full report: {REPORT_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    main()
