"""Three-way feature-set comparison: old-only / old+new / new-only.

Reuses the EXACT triple-barrier walk-forward methodology from
``triple_barrier_experiment.py`` (imported, not reimplemented). Compares three
feature configurations on the SAME folds (final holdout untouched):
  (a) old-only : the existing 21 features (prior result reused from the recorded
      report; per-fold confidence percentiles reconstructed deterministically)
  (b) combined : 21 + cross-asset(6) + multi-timeframe(7)
  (c) new-only : cross-asset(6) + multi-timeframe(7) alone

Run: python scripts/diagnostics/feature_set_comparison.py
"""
from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "diagnostics"))

import triple_barrier_experiment as tbe  # noqa: E402

from ml.features.cross_asset import CROSS_ASSET_FEATURE_NAMES, compute_cross_asset_features  # noqa: E402
from ml.features.multi_timeframe import (  # noqa: E402
    MULTI_TF_FEATURE_NAMES,
    compute_multi_timeframe_features,
    trace_asof_mapping,
)

REPORT_PATH: Path = Path("reports/feature_set_comparison_report.json")
PRIOR_REPORT_PATH: Path = Path("reports/triple_barrier_experiment_report.json")


def load_frame(symbol: str, tf: str) -> pd.DataFrame:
    file_sym = tbe.SYMBOL_FILE_MAP[symbol]
    path = tbe.DATA_ROOT / file_sym / f"{tf}.parquet"
    df = pd.read_parquet(path).sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.set_index("timestamp")


def build_new_feature_matrix_per_symbol(symbol_data):
    """Compute cross-asset + multi-TF features on each symbol's full 4h series.

    Returns dict symbol -> DataFrame indexed by the symbol's FULL 4h timestamps
    with 13 new feature columns (6 cross-asset + 7 multi-timeframe). Rows with
    insufficient lookback are NaN (never fabricated).
    """
    four_h = {
        sym: pd.DataFrame({"close": sd.close}, index=pd.DatetimeIndex(sd.timestamps))
        for sym, sd in symbol_data.items()
    }
    ca = compute_cross_asset_features(four_h)  # on common 4h index
    mtf = {}
    for sym in symbol_data:
        mtf[sym] = compute_multi_timeframe_features(four_h[sym], load_frame(sym, "1h"), load_frame(sym, "1d"))
    out = {}
    for sym in symbol_data:
        full_idx = pd.DatetimeIndex(symbol_data[sym].timestamps)
        out[sym] = pd.concat([ca[sym].reindex(full_idx), mtf[sym]], axis=1)
    return out


def build_global_X(label_matrix, labeled, symbols):
    """Stack per-symbol feature matrices in the SAME order as tbe.build_global_dataset.

    Mirrors tbe.build_global_dataset exactly so row order and bar_to_sym semantics
    are identical to the original experiment.
    """
    X_parts, y_parts, idx_parts = [], [], []
    bar_to_sym = {}
    for sym in symbols:
        if sym not in label_matrix:
            continue
        X, y, bidx = label_matrix[sym], labeled[sym][1], labeled[sym][2]
        X_parts.append(X)
        y_parts.append(y)
        idx_parts.append(bidx)
        for b in bidx:
            bar_to_sym[int(b)] = sym
    X_all = np.vstack(X_parts)
    y_all = np.concatenate(y_parts)
    idx_all = np.concatenate(idx_parts)
    return X_all, y_all, idx_all, bar_to_sym, list(symbols)


def reconstruct_fold_probabilities(fold, X_all, y_all, idx_all):
    """Deterministically reconstruct a fold's TEST calibrated probabilities.

    Uses the exact same seed/split/code as the original run, so the model is
    byte-identical (reconstruction, not methodological retraining — the same
    approach the threshold-sweep pass documented).
    """
    X_tr, y_tr, _ = tbe.split_by_bar_range(X_all, y_all, idx_all, 0, fold.train_end_bar)
    n_tr = len(y_tr)
    calib_n = max(1, int(n_tr * tbe.CALIB_FRACTION))
    calibrated, _base = tbe.train_calibrated_model(
        X_tr[:-calib_n], y_tr[:-calib_n], X_tr[-calib_n:], y_tr[-calib_n:])
    classes = list(calibrated.classes_)
    X_te, _, _ = tbe.split_by_bar_range(X_all, y_all, idx_all, fold.test_start_bar, fold.test_end_bar)
    return calibrated.predict_proba(X_te), classes


def proba_percentiles(proba_te, classes):
    """Directional max probability: max(P(LONG), P(SHORT)) per row.

    This matches the prior baseline definition (threshold-sweep report: median
    max directional confidence = 0.236), EXCLUDING the HOLD(class 0) probability,
    so the three configurations are directly comparable to the recorded baseline.
    """
    class_col = {c: i for i, c in enumerate(classes)}
    pl = proba_te[:, class_col[1]] if 1 in class_col else np.zeros(len(proba_te))
    ps = proba_te[:, class_col[-1]] if -1 in class_col else np.zeros(len(proba_te))
    dir_max = np.maximum(pl, ps)
    pcts = {p: round(float(np.percentile(dir_max, p)), 4) for p in [50, 95]}
    return {"max_dir_prob_median": pcts[50], "max_dir_prob_p95": pcts[95],
            "n_test_rows": int(len(proba_te))}


def run_config_folds(config_name, X_all, y_all, idx_all, symbol_data,
                     bar_to_sym, sym_order, folds, honor_reuse=False, prior_fold_results=None):
    """Run run_fold + confidence percentiles for every fold of a configuration.

    If honor_reuse (old-only config), the fold simulation/metrics are taken
    verbatim from the recorded prior experiment (reusing the already-computed
    baseline per the task); confidence percentiles are reconstructed deterministically.
    """
    results = []
    for fi, fold in enumerate(folds):
        if honor_reuse and prior_fold_results is not None:
            prior = prior_fold_results[fi]
            fr_entry = {
                "fold_id": fold.fold_id,
                "train_range": prior["train_range"], "test_range": prior["test_range"],
                "train_rows": prior["train_rows"], "test_rows": prior["test_rows"],
                "selected_threshold": prior["selected_threshold"],
                "metrics": prior["metrics"],
                "simulation": prior["simulation"],
            }
        else:
            fr_entry = tbe.run_fold(fold, X_all, y_all, idx_all, symbol_data, bar_to_sym, sym_order)
        proba_te, classes = reconstruct_fold_probabilities(fold, X_all, y_all, idx_all)
        fr_entry["confidence"] = proba_percentiles(proba_te, classes)
        results.append(fr_entry)
        s = fr_entry["simulation"]
        c = fr_entry["confidence"]
        print(f"    fold {fold.fold_id}: auc={fr_entry['metrics'].get('roc_auc_ovr_weighted')} "
              f"trades={s['n_trades']} expR={s['expectancy_r']} "
              f"dir_p50={c['max_dir_prob_median']} dir_p95={c['max_dir_prob_p95']}")
    return results


def summarize_config(results, name):
    aucs = [r["metrics"].get("roc_auc_ovr_weighted") for r in results]
    exps = [r["simulation"]["expectancy_r"] for r in results]
    trades = [r["simulation"]["n_trades"] for r in results]
    p50 = [r["confidence"]["max_dir_prob_median"] for r in results]
    return {
        "config": name,
        "per_fold_auc": [round(float(a), 4) for a in aucs],
        "mean_auc": round(float(np.mean(aucs)), 4) if aucs else 0.0,
        "per_fold_expectancy_r": [round(float(e), 4) for e in exps],
        "mean_expectancy_r": round(float(np.mean(exps)), 4) if exps else 0.0,
        "per_fold_trades": trades,
        "total_trades": int(sum(trades)),
        "per_fold_max_dir_prob_median": p50,
        "mean_max_dir_prob_median": round(float(np.mean(p50)), 4) if p50 else 0.0,
    }


def build_report():
    """Load data, build the three feature sets, run all folds, return context."""
    np.random.seed(tbe.RANDOM_SEED)
    print("=" * 80)
    print("THREE-WAY FEATURE-SET COMPARISON (fold-level only; holdout untouched)")
    print(f"  git_commit={tbe.git_commit_hash()}  n_folds={tbe.N_FOLDS}")
    print(f"  cross_asset({len(CROSS_ASSET_FEATURE_NAMES)}): {CROSS_ASSET_FEATURE_NAMES}")
    print(f"  multi_tf({len(MULTI_TF_FEATURE_NAMES)}): {MULTI_TF_FEATURE_NAMES}")

    engineer = tbe.FeatureEngineer()
    symbol_data = {}
    for sym in tbe.SYMBOLS:
        symbol_data[sym] = tbe.load_symbol(sym, engineer)
    labeled = tbe.build_labeled_dataset(symbol_data)
    print(f"\n[1] Labeled rows per symbol: { {sym: int(len(labeled[sym][1])) for sym in tbe.SYMBOLS} }")

    print("\n[2] Computing new cross-asset + multi-TF features...")
    new_full = build_new_feature_matrix_per_symbol(symbol_data)
    new_label = {sym: new_full[sym].iloc[labeled[sym][2]].to_numpy(dtype=np.float32) for sym in tbe.SYMBOLS}

    X_old_all, y_all, idx_all, bar_to_sym, sym_order = tbe.build_global_dataset(labeled, symbol_data)
    X_new_all, _, _, _, _ = build_global_X(new_label, labeled, tbe.SYMBOLS)
    comb_label = {sym: np.hstack([labeled[sym][0], new_label[sym]]) for sym in tbe.SYMBOLS}
    X_comb_all, _, _, _, _ = build_global_X(comb_label, labeled, tbe.SYMBOLS)
    print(f"  old X: {X_old_all.shape} | combined X: {X_comb_all.shape} | new X: {X_new_all.shape}")
    print(f"  new-only rows with >=1 NaN: {int(np.isnan(X_new_all).any(axis=1).sum())} / {len(X_new_all)}")

    btc = symbol_data["BTC/USDT"]
    folds = tbe.build_walk_forward_folds(len(btc.close), btc.timestamps)
    prior = json.loads(PRIOR_REPORT_PATH.read_text(encoding="utf-8"))["fold_results"]

    eth_4h = pd.DataFrame({"close": symbol_data["ETH/USDT"].close},
                          index=pd.DatetimeIndex(symbol_data["ETH/USDT"].timestamps))
    sample_ts = list(pd.DatetimeIndex(symbol_data["ETH/USDT"].timestamps)[5000:5010])
    trace = trace_asof_mapping(eth_4h, load_frame("ETH/USDT", "1h"), load_frame("ETH/USDT", "1d"), sample_ts)
    leak_ok = all(r["leak_ok_1h"] and r["leak_ok_1d"] for r in trace)
    print(f"\n[3] Leakage trace: {len(trace)} real 4h bars, all_leak_ok={leak_ok}")
    if not leak_ok:
        raise SystemExit("STOP: multi-timeframe folding leaked a not-yet-closed bar.")

    print("\n[4] Running per-fold evaluation for all three configs...")
    conf_a = run_config_folds("old", X_old_all, y_all, idx_all, symbol_data,
                              bar_to_sym, sym_order, folds, honor_reuse=True, prior_fold_results=prior)
    conf_b = run_config_folds("combined", X_comb_all, y_all, idx_all, symbol_data,
                              bar_to_sym, sym_order, folds)
    conf_c = run_config_folds("new", X_new_all, y_all, idx_all, symbol_data,
                              bar_to_sym, sym_order, folds)

    sum_a = summarize_config(conf_a, "old_21_features")
    sum_b = summarize_config(conf_b, "combined_21_plus_new")
    sum_c = summarize_config(conf_c, "new_only")

    n_folds = len(folds)
    majority = (n_folds // 2) + 1
    per_f_a, per_f_b, per_f_c = sum_a["per_fold_auc"], sum_b["per_fold_auc"], sum_c["per_fold_auc"]
    per_e_b, per_e_c, per_e_a = sum_b["per_fold_expectancy_r"], sum_c["per_fold_expectancy_r"], sum_a["per_fold_expectancy_r"]
    auc_b_vs_a = sum(1 for b, a in zip(per_f_b, per_f_a) if b > a)
    auc_c_vs_a = sum(1 for c, a in zip(per_f_c, per_f_a) if c > a)
    auc_b_vs_c = sum(1 for b, c in zip(per_f_b, per_f_c) if b > c)
    auc_c_vs_b = sum(1 for c, b in zip(per_f_c, per_f_b) if c > b)
    exp_b_vs_a = sum(1 for b, a in zip(per_e_b, per_e_a) if b > a)
    exp_c_vs_a = sum(1 for c, a in zip(per_e_c, per_e_a) if c > a)

    return {
        "n_folds": n_folds, "majority": majority,
        "sum_a": sum_a, "sum_b": sum_b, "sum_c": sum_c,
        "conf_a": conf_a, "conf_b": conf_b, "conf_c": conf_c,
        "auc_b_vs_a": auc_b_vs_a, "auc_c_vs_a": auc_c_vs_a,
        "auc_b_vs_c": auc_b_vs_c, "auc_c_vs_b": auc_c_vs_b,
        "exp_b_vs_a": exp_b_vs_a, "exp_c_vs_a": exp_c_vs_a,
        "leak_ok": leak_ok, "trace": trace, "folds": folds,
    }


def finalize_and_write(ctx):
    """Cross-config summary, honest verdict, persist report JSON."""
    sum_a, sum_b, sum_c = ctx["sum_a"], ctx["sum_b"], ctx["sum_c"]
    n_folds, majority = ctx["n_folds"], ctx["majority"]
    auc_b_vs_a, auc_c_vs_a = ctx["auc_b_vs_a"], ctx["auc_c_vs_a"]
    auc_b_vs_c, auc_c_vs_b = ctx["auc_b_vs_c"], ctx["auc_c_vs_b"]
    exp_b_vs_a, exp_c_vs_a = ctx["exp_b_vs_a"], ctx["exp_c_vs_a"]

    print("\n[5] Cross-config summary:")
    for s in (sum_a, sum_b, sum_c):
        print(f"  {s['config']:<22} mean_auc={s['mean_auc']} mean_expectR={s['mean_expectancy_r']} "
              f"total_trades={s['total_trades']} dir_p50={s['mean_max_dir_prob_median']}")

    verdicts = [
        "combined vs old: " + ("IMPROVES old consistently (AUC+expectancy, majority of folds)"
                               if auc_b_vs_a >= majority and exp_b_vs_a >= majority else
                               "improves old on ONE axis only (partial)"
                               if auc_b_vs_a >= majority or exp_b_vs_a >= majority else
                               "does NOT consistently improve old"),
        "new-alone vs old: " + ("IMPROVES old consistently"
                                if auc_c_vs_a >= majority and exp_c_vs_a >= majority else
                                "partial improvement only"
                                if auc_c_vs_a >= majority or exp_c_vs_a >= majority else
                                "does NOT improve old"),
        "combined vs new-alone: " + ("combined > new-alone (old features appear complementary)"
                                     if auc_b_vs_c >= majority else
                                     "new-alone > combined (old features may add noise)"
                                     if auc_c_vs_b >= majority else
                                     "no consistent AUC difference"),
    ]
    print("\n" + "\n".join(f"  * {v}" for v in verdicts))

    report = {
        "experiment": "feature_set_comparison",
        "git_commit": tbe.git_commit_hash(),
        "created_at": datetime.now(UTC).isoformat(),
        "config": {"random_seed": tbe.RANDOM_SEED, "atr_multiplier": tbe.ATR_MULTIPLIER,
                   "max_hold_bars": tbe.MAX_HOLD_BARS, "embargo_bars": tbe.EMBARGO_BARS,
                   "n_folds": n_folds, "holdout_untouched": True,
                   "cross_asset_features": CROSS_ASSET_FEATURE_NAMES,
                   "multi_tf_features": MULTI_TF_FEATURE_NAMES},
        "sol_gap": {
            "summary": ("SOL lacks only the leading 2020-08-11T00:00 4h bar (and the "
                        "00:00-05:00 1h bars) that the other 4 symbols have; SOL 1d is "
                        "perfectly aligned. Zero mid-series gaps, zero duplicates. Likely "
                        "SOLUSDT new-listing / fetch-boundary artifact at the leading edge. "
                        "Handled by inner-joining cross-asset features on common 4h "
                        "timestamps (drops one pre-warmup bar); SOL never fabricates a value."),
        },
        "leakage_trace": {"all_leak_ok": ctx["leak_ok"],
                          "sample": [{k: (str(v) if v is not None else None) for k, v in r.items()}
                                     for r in ctx["trace"]]},
        "fold_boundaries": [{"fold": f.fold_id, "train_end": f.train_end_dt,
                             "test_start": f.test_start_dt, "test_end": f.test_end_dt}
                            for f in ctx["folds"]],
        "configs": {
            "old_21_features": {"summary": sum_a, "per_fold": ctx["conf_a"]},
            "combined_21_plus_new": {"summary": sum_b, "per_fold": ctx["conf_b"]},
            "new_only": {"summary": sum_c, "per_fold": ctx["conf_c"]},
        },
        "comparison": {
            "auc_combined_beats_old_folds": auc_b_vs_a,
            "auc_new_beats_old_folds": auc_c_vs_a,
            "auc_combined_beats_new_folds": auc_b_vs_c,
            "expectancy_combined_beats_old_folds": exp_b_vs_a,
            "expectancy_new_beats_old_folds": exp_c_vs_a,
            "verdicts": verdicts,
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\n  Full report: {REPORT_PATH}")
    print("=" * 80)
    return report


if __name__ == "__main__":
    finalize_and_write(build_report())
