"""Cross-fold replication check for the fold-3 high-confidence-tail pattern.

PURPOSE
-------
Fold 3's threshold sweep surfaced a distinct finding: the COMBINED (21+13) config
produces 15-19 trades with +0.16..+0.40 expectancy(R) in the 0.5-0.7 confidence
band, where the OLD (21) config is essentially silent (its fold-3 99th-percentile
max-directional confidence is only 0.340). That was observed on fold 3 alone.

This script checks whether the pattern replicates on folds 0, 1, 2 using the
EXACT same deterministic-reconstruction + threshold-sweep methodology as fold 3:
per fold, reconstruct both configs' TEST probabilities from saved metadata (seed
42, same code/folds; verified byte-identical against the recorded report), sweep
the classification threshold on a data-informed grid, isolate the [0.5, 0.7)
confidence band for each config, and report old-config p99 (the "silence above
0.5" probe).

The final holdout is NOT touched, loaded, or evaluated in this pass.
"""
from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "diagnostics"))

import triple_barrier_experiment as tbe  # noqa: E402
import fold3_threshold_sweep as f3s  # noqa: E402

REPORT_PATH: Path = Path("reports/cross_fold_high_confidence_replication.json")
BAND_LO: float = 0.5
BAND_HI: float = 0.7
MIN_TRADES: int = 15  # same adequacy threshold as the fold-3 sweep

# Optimized (single-point-selected) thresholds per fold per config, from the
# recorded feature_set_comparison_report.json (selected on TRAIN calib slice).
OPT_THRESHOLDS: dict[int, dict[str, float]] = {
    0: {"old": 0.4, "combined": 0.45},
    1: {"old": 0.3, "combined": 0.7},
    2: {"old": 0.55, "combined": 0.65},
    3: {"old": 0.5, "combined": 0.3},
}
# Recorded fold-level metrics used to verify deterministic reconstruction.
RECORDED_AUC: dict[int, dict[str, float]] = {
    0: {"old": 0.5491, "combined": 0.5808},
    1: {"old": 0.5755, "combined": 0.5842},
    2: {"old": 0.6068, "combined": 0.6107},
    3: {"old": 0.5888, "combined": 0.5955},
}
RECORDED_TRADES_AT_OPT: dict[int, dict[str, int]] = {
    0: {"old": 15, "combined": 11},
    1: {"old": 49, "combined": 6},
    2: {"old": 27, "combined": 23},
    3: {"old": 3, "combined": 63},
}


def simulate_trades_tagged(
    proba: np.ndarray,
    classes: list[int],
    bar_idx: np.ndarray,
    symbol_data: dict[str, tbe.SymbolData],
    sym_order: list[str],
    bar_to_sym: dict[int, str],
    threshold: float,
) -> list[tuple[float, float]]:
    """Mirror of tbe.simulate_trades_on_predictions that also records each trade's
    max-directional confidence (max(P(LONG), P(SHORT))) at the entry row.

    Diagnostic copy of the simulator so band stats can be computed exactly on the
    [BAND_LO, BAND_HI) subset without disturbing the committed experiment code.
    """
    sym_busy_until: dict[str, int] = {s: -1 for s in sym_order}
    class_col: dict[int, int] = {c: idx for idx, c in enumerate(classes)}
    long_col = class_col.get(1)
    short_col = class_col.get(-1)
    trades: list[tuple[float, float]] = []
    for row_i in range(len(proba)):
        bi = int(bar_idx[row_i])
        sym = bar_to_sym.get(bi)
        if sym is None:
            continue
        if bi <= sym_busy_until[sym]:
            continue
        p_long = proba[row_i, long_col] if long_col is not None else 0.0
        p_short = proba[row_i, short_col] if short_col is not None else 0.0
        if p_long >= threshold and p_long > p_short:
            r = tbe.resolve_trade_r_multiple(symbol_data[sym], bi, 1)
            trades.append((r, float(p_long)))
            sym_busy_until[sym] = bi + tbe.MAX_HOLD_BARS
        elif p_short >= threshold and p_short > p_long:
            r = tbe.resolve_trade_r_multiple(symbol_data[sym], bi, -1)
            trades.append((r, float(p_short)))
            sym_busy_until[sym] = bi + tbe.MAX_HOLD_BARS
    return trades


def band_stats(trades: list[tuple[float, float]], lo: float, hi: float) -> dict:
    """Stats over the trades whose max-directional confidence is in [lo, hi)."""
    band = [(r, c) for r, c in trades if lo <= c < hi]
    if not band:
        return {"band": [lo, hi], "n_trades": 0, "win_rate": 0.0,
                "expectancy_r": 0.0, "strategy_return_pct": 0.0}
    r_mults = [r for r, _ in band]
    return {
        "band": [lo, hi],
        "n_trades": len(band),
        "win_rate": round(float(np.mean([1 if r > 0 else 0 for r in r_mults])), 4),
        "expectancy_r": round(float(np.mean(r_mults)), 4),
        "strategy_return_pct": round(tbe.simulate_strategy_return(r_mults) * 100, 2),
    }


def sweep_fold(
    fold: tbe.Fold,
    X_old: np.ndarray,
    X_comb: np.ndarray,
    y_all: np.ndarray,
    idx_all: np.ndarray,
    symbol_data: dict[str, tbe.SymbolData],
    bar_to_sym: dict[int, str],
    sym_order: list[str],
) -> dict:
    fid = fold.fold_id
    proba_old, classes_old, idx_te_old, _, auc_old = f3s.reconstruct_fold3(X_old, y_all, idx_all, fold)
    proba_comb, classes_comb, idx_te_comb, _, auc_comb = f3s.reconstruct_fold3(X_comb, y_all, idx_all, fold)

    # --- Verify deterministic reconstruction against the recorded report ---
    assert abs(auc_old - RECORDED_AUC[fid]["old"]) < 0.001, f"fold {fid} old AUC {auc_old} != {RECORDED_AUC[fid]['old']}"
    assert abs(auc_comb - RECORDED_AUC[fid]["combined"]) < 0.001, f"fold {fid} combined AUC {auc_comb} != {RECORDED_AUC[fid]['combined']}"
    n_old_opt = len(tbe.simulate_trades_on_predictions(
        proba_old, classes_old, idx_te_old, symbol_data, sym_order, bar_to_sym, OPT_THRESHOLDS[fid]["old"]))
    n_comb_opt = len(tbe.simulate_trades_on_predictions(
        proba_comb, classes_comb, idx_te_comb, symbol_data, sym_order, bar_to_sym, OPT_THRESHOLDS[fid]["combined"]))
    assert n_old_opt == RECORDED_TRADES_AT_OPT[fid]["old"], (
        f"fold {fid} old @{OPT_THRESHOLDS[fid]['old']} trades={n_old_opt} != recorded {RECORDED_TRADES_AT_OPT[fid]['old']}")
    assert n_comb_opt == RECORDED_TRADES_AT_OPT[fid]["combined"], (
        f"fold {fid} combined @{OPT_THRESHOLDS[fid]['combined']} trades={n_comb_opt} != recorded {RECORDED_TRADES_AT_OPT[fid]['combined']}")

    # --- Max-directional confidence distributions (the "silence above 0.5" probe) ---
    md_old = f3s.max_dir_probs(proba_old, classes_old)
    md_comb = f3s.max_dir_probs(proba_comb, classes_comb)
    pcts = lambda arr: {p: round(float(np.percentile(arr, p)), 4) for p in [50, 95, 99]}  # noqa: E731

    # --- Threshold sweep on this fold's TEST period, data-informed grid ---
    thresholds = f3s.build_threshold_grid(md_old, md_comb)
    old_sweep = f3s.sweep_one(proba_old, classes_old, idx_te_old, symbol_data, sym_order, bar_to_sym, thresholds)
    comb_sweep = f3s.sweep_one(proba_comb, classes_comb, idx_te_comb, symbol_data, sym_order, bar_to_sym, thresholds)

    # --- Isolate the [BAND_LO, BAND_HI) confidence band via the tagged simulator ---
    old_tag = simulate_trades_tagged(proba_old, classes_old, idx_te_old, symbol_data, sym_order, bar_to_sym, BAND_LO)
    comb_tag = simulate_trades_tagged(proba_comb, classes_comb, idx_te_comb, symbol_data, sym_order, bar_to_sym, BAND_LO)
    # Sanity: tagged simulator must agree with the sweep at the same threshold.
    assert len(old_tag) == next(r["n_trades"] for r in old_sweep if r["threshold"] == BAND_LO)
    assert len(comb_tag) == next(r["n_trades"] for r in comb_sweep if r["threshold"] == BAND_LO)
    old_band = band_stats(old_tag, BAND_LO, BAND_HI)
    comb_band = band_stats(comb_tag, BAND_LO, BAND_HI)
    old_above_half = band_stats(old_tag, BAND_LO, 1.0)  # old config anywhere above 0.5

    return {
        "fold_id": fid,
        "test_range": {"start": fold.test_start_dt, "end": fold.test_end_dt},
        "auc": {"old": round(float(auc_old), 4), "combined": round(float(auc_comb), 4)},
        "max_dir_prob_percentiles": {
            "old": pcts(md_old),
            "combined": pcts(md_comb),
        },
        "old_p99": round(float(np.percentile(md_old, 99)), 4),
        "combined_p99": round(float(np.percentile(md_comb, 99)), 4),
        "sweep_thresholds": thresholds,
        "per_config_sweep": {
            "old_21_features": old_sweep,
            "combined_21_plus_new": comb_sweep,
        },
        "band_0_5_to_0_7": {
            "old_21_features": old_band,
            "combined_21_plus_new": comb_band,
        },
        "old_above_0_5": old_above_half,
    }


def main() -> None:
    print("=" * 80)
    print("CROSS-FOLD HIGH-CONFIDENCE-TAIL REPLICATION (old 21 vs combined 21+13)")
    print(f"  seed={tbe.RANDOM_SEED}  holdout untouched  band=[{BAND_LO},{BAND_HI})  min_trades={MIN_TRADES}")
    print("=" * 80)

    symbol_data, labeled, X_old, X_comb, y_all, idx_all, bar_to_sym, sym_order, _ = f3s.build_context()
    btc = symbol_data["BTC/USDT"]
    folds = tbe.build_walk_forward_folds(len(btc.close), btc.timestamps)

    per_fold: dict[int, dict] = {}
    for fold in folds:
        fid = fold.fold_id
        print(f"\n[Fold {fid}] test=[{fold.test_start_dt[:10]}..{fold.test_end_dt[:10]}]")
        res = sweep_fold(fold, X_old, X_comb, y_all, idx_all, symbol_data, bar_to_sym, sym_order)
        per_fold[fid] = res
        cb = res["band_0_5_to_0_7"]["combined_21_plus_new"]
        ob = res["band_0_5_to_0_7"]["old_21_features"]
        print(f"  reconstruction verified: old AUC={res['auc']['old']} @opt={OPT_THRESHOLDS[fid]['old']} trades="
              f"{RECORDED_TRADES_AT_OPT[fid]['old']}; combined AUC={res['auc']['combined']}")
        print(f"  old p99={res['old_p99']}  combined p99={res['combined_p99']}")
        print(f"  band[{BAND_LO},{BAND_HI}) COMBINED: n={cb['n_trades']} win={cb['win_rate']} "
              f"expR={cb['expectancy_r']} ret%={cb['strategy_return_pct']}")
        print(f"  band[{BAND_LO},{BAND_HI}) OLD    : n={ob['n_trades']} win={ob['win_rate']} "
              f"expR={ob['expectancy_r']}  (old >=0.5 total: n={res['old_above_0_5']['n_trades']})")

    print("\n" + "=" * 80)
    print("CROSS-FOLD COMPARISON (combined config's 0.5-0.7 band)")
    print("=" * 80)
    header = (f"  {'fold':>4} {'combTrades':>10} {'win':>6} {'expR':>7} {'ret%':>7} "
              f"{'oldTrades':>9} {'oldExpR':>7} {'oldP99':>6} {'combP99':>7}")
    print(header)
    for fid in range(len(folds)):
        r = per_fold[fid]
        cb = r["band_0_5_to_0_7"]["combined_21_plus_new"]
        ob = r["band_0_5_to_0_7"]["old_21_features"]
        print(f"  {fid:>4} {cb['n_trades']:>10} {cb['win_rate']:>6} {cb['expectancy_r']:>7} "
              f"{cb['strategy_return_pct']:>7} {ob['n_trades']:>9} {ob['expectancy_r']:>7} "
              f"{r['old_p99']:>6} {r['combined_p99']:>7}")

    replicated_folds = [
        fid for fid in range(len(folds))
        if per_fold[fid]["band_0_5_to_0_7"]["combined_21_plus_new"]["n_trades"] >= MIN_TRADES
        and per_fold[fid]["band_0_5_to_0_7"]["combined_21_plus_new"]["expectancy_r"] > 0
    ]
    majority = (len(folds) // 2) + 1
    print(f"\n  Folds where combined band >= {MIN_TRADES} trades AND positive expR: {replicated_folds} "
          f"({len(replicated_folds)}/{len(folds)}, need {majority}/{len(folds)} for confirmation)")

    verdict = {
        "pattern_replicates": len(replicated_folds) >= majority,
        "replicated_folds": replicated_folds,
        "majority_needed": majority,
        "verdict": (
            "REPLICATED" if len(replicated_folds) >= majority
            else "NOT REPLICATED — fold 3 is an outlier"
        ),
    }
    print(f"  VERDICT: {verdict['verdict']}")

    report = {
        "experiment": "cross_fold_high_confidence_tail_replication",
        "git_commit": tbe.git_commit_hash(),
        "created_at": datetime.now(UTC).isoformat(),
        "config": {
            "random_seed": tbe.RANDOM_SEED,
            "band": [BAND_LO, BAND_HI],
            "min_trades_for_adequate": MIN_TRADES,
            "replication_requires_folds": majority,
            "n_folds": len(folds),
            "holdout_untouched": True,
            "method": "deterministic fold-model reconstruction (seed 42) + data-informed threshold sweep, identical to fold3_threshold_sweep.py",
        },
        "per_fold": per_fold,
        "cross_fold_band_summary": {
            str(fid): {
                "combined_n_trades": per_fold[fid]["band_0_5_to_0_7"]["combined_21_plus_new"]["n_trades"],
                "combined_expectancy_r": per_fold[fid]["band_0_5_to_0_7"]["combined_21_plus_new"]["expectancy_r"],
                "combined_win_rate": per_fold[fid]["band_0_5_to_0_7"]["combined_21_plus_new"]["win_rate"],
                "combined_return_pct": per_fold[fid]["band_0_5_to_0_7"]["combined_21_plus_new"]["strategy_return_pct"],
                "old_n_trades": per_fold[fid]["band_0_5_to_0_7"]["old_21_features"]["n_trades"],
                "old_expectancy_r": per_fold[fid]["band_0_5_to_0_7"]["old_21_features"]["expectancy_r"],
                "old_p99": per_fold[fid]["old_p99"],
                "combined_p99": per_fold[fid]["combined_p99"],
            }
            for fid in range(len(folds))
        },
        "verdict": verdict,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\n  Full report: {REPORT_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    main()
