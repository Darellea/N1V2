"""Check 3 variant: combined config with BTC rows EXCLUDED from training.

Tests whether the combined (21+new) feature set still beats the old-21 baseline
when the near-constant-identity BTC cross-asset rows are dropped, and reports
the rank of the 6 cross-asset features among all 34 (21+13) features from the
freshly-trained combined fold models.

New training runs ONLY (per task): the original BTC-included per-fold models
and predictions were NOT saved, so they are not reused here; the original
direction-only fold metrics come from the saved comparison report.

Run: python scripts/diagnostics/btc_excluded_variant.py
"""
from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

try:
    import scripts.diagnostics.feature_set_comparison as fsc  # type: ignore
    import triple_barrier_experiment as tbe  # type: ignore
except ImportError:
    sys.path.insert(0, str(ROOT / 'scripts' / 'diagnostics'))
    import feature_set_comparison as fsc  # type: ignore
    import triple_barrier_experiment as tbe  # type: ignore

# 4 altcoins (BTC excluded). Order kept so SOL is last -> bar_to_sym quirk
# (simulation on the last symbol) is identical to the original comparison.
ALTS = ["ETH/USDT", "BNB/USDT", "ADA/USDT", "SOL/USDT"]

REPORT_PATH = Path("scripts/diagnostics/btc_excluded_variant_report.json")

# 34 combined feature names: 21 existing + 6 cross-asset + 7 multi-timeframe
FULL_FEATURE_NAMES = list(tbe.FEATURE_NAMES) + list(fsc.CROSS_ASSET_FEATURE_NAMES) + list(fsc.MULTI_TF_FEATURE_NAMES)


def main() -> None:
    np.random.seed(tbe.RANDOM_SEED)
    print("=" * 80)
    print("CHECK 3 — BTC-EXCLUDED VARIANT (train on 4 altcoins only)")
    print("=" * 80)

    engineer = tbe.FeatureEngineer()
    symbol_data = {sym: tbe.load_symbol(sym, engineer) for sym in tbe.SYMBOLS}
    labeled = tbe.build_labeled_dataset(symbol_data)
    new_full = fsc.build_new_feature_matrix_per_symbol(symbol_data)
    new_label = {sym: new_full[sym].iloc[labeled[sym][2]].to_numpy(dtype=np.float32) for sym in tbe.SYMBOLS}

    folds = tbe.build_walk_forward_folds(len(symbol_data["BTC/USDT"].close),
                                         symbol_data["BTC/USDT"].timestamps)

    def build_alts(combine: bool):
        lm = {}
        for sym in ALTS:
            lm[sym] = np.hstack([labeled[sym][0], new_label[sym]]) if combine else labeled[sym][0]
        return fsc.build_global_X(lm, labeled, ALTS)

    print("\n[1] Building 4-altcoin datasets (BTC excluded from training)...")
    X_old, y_old, idx_old, bts_old, order_old = build_alts(False)
    X_comb, y_comb, idx_comb, bts_comb, order_comb = build_alts(True)
    print(f"  old-4alt X: {X_old.shape} | combined-4alt X: {X_comb.shape}")

    def run(name: str, X, y, idx, bts, order) -> list[dict]:
        rs = []
        for fold in folds:
            fr = tbe.run_fold(fold, X, y, idx, symbol_data, bts, order)
            rs.append(fr)
            s = fr["simulation"]
            print(f"  {name} fold {fold.fold_id}: auc={fr['metrics'].get('roc_auc_ovr_weighted'):.4f} "
                  f"trades={s['n_trades']} expR={s['expectancy_r']:.4f}")
        return rs

    print("\n[2] Running 4 folds — old-21 (BTC excluded)...")
    res_old = run("old-4alt", X_old, y_old, idx_old, bts_old, order_old)
    print("\n[3] Running 4 folds — combined (BTC excluded)...")
    res_comb = run("comb-4alt", X_comb, y_comb, idx_comb, bts_comb, order_comb)

    # Permutation importances from freshly trained combined-4alt fold models.
    # (HistGradientBoosting has no feature_importances_; permutation importance is
    # computed on the training-core slice — leakage-free, model-global.)
    from sklearn.inspection import permutation_importance

    print("\n[4] Permutation importances from combined-4alt fold models...")
    imp_matrix = []
    for fold in folds:
        X_tr, y_tr, _ = tbe.split_by_bar_range(X_comb, y_comb, idx_comb, 0, fold.train_end_bar)
        n_tr = len(y_tr)
        calib_n = max(1, int(n_tr * tbe.CALIB_FRACTION))
        X_core, y_core = X_tr[:-calib_n], y_tr[:-calib_n]
        _cal, base = tbe.train_calibrated_model(X_core, y_core, X_tr[-calib_n:], y_tr[-calib_n:])
        pi = permutation_importance(
            base, X_core, y_core, scoring="roc_auc_ovr",
            n_repeats=3, random_state=tbe.RANDOM_SEED, n_jobs=1)
        imp_matrix.append(pi.importances_mean)
    imp = np.mean(np.vstack(imp_matrix), axis=0)
    order = np.argsort(imp)[::-1]
    ranked = [(i, FULL_FEATURE_NAMES[i], float(imp[i])) for i in order]
    ca_indices = [i for i, n in enumerate(FULL_FEATURE_NAMES) if n in fsc.CROSS_ASSET_FEATURE_NAMES]
    ca_ranks = {FULL_FEATURE_NAMES[i]: ranked.index(next(r for r in ranked if r[0] == i)) + 1 for i in ca_indices}

    print("\n  Cross-asset feature ranks (of 34) by mean importance:")
    for name in fsc.CROSS_ASSET_FEATURE_NAMES:
        print(f"    {name:<22} rank {ca_ranks[name]:>2}/34  imp {imp[FULL_FEATURE_NAMES.index(name)]:.4f}")
    print("\n  Top 12 features (mean importance across 4 folds):")
    for r in ranked[:12]:
        tag = " <-- cross-asset" if r[1] in fsc.CROSS_ASSET_FEATURE_NAMES else (" <-- mtf" if r[1] in fsc.MULTI_TF_FEATURE_NAMES else "")
        print(f"    rank {ranked.index(r)+1:>2}/34  {r[1]:<22} {r[2]:.4f}{tag}")

    def summ(rs):
        aucs = [r['metrics'].get('roc_auc_ovr_weighted') for r in rs]
        exps = [r['simulation']['expectancy_r'] for r in rs]
        trs = [r['simulation']['n_trades'] for r in rs]
        return {"auc": [round(a,4) for a in aucs], "mean_auc": round(float(np.mean(aucs)),4),
                "expR": [round(e,4) for e in exps], "mean_expR": round(float(np.mean(exps)),4),
                "trades": trs, "total_trades": int(sum(trs))}
    s_old = summ(res_old)
    s_comb = summ(res_comb)
    bracketed = []
    for fold in folds:
        fo = next(r for r in res_old if r['fold_id']==fold.fold_id)
        fc = next(r for r in res_comb if r['fold_id']==fold.fold_id)
        bracketed.append({"fold": fold.fold_id,
                          "old_auc": round(fo['metrics']['roc_auc_ovr_weighted'],4),
                          "comb_auc": round(fc['metrics']['roc_auc_ovr_weighted'],4),
                          "old_expR": round(fo['simulation']['expectancy_r'],4),
                          "comb_expR": round(fc['simulation']['expectancy_r'],4)})

    print("\n[5] BTC-EXCLUDED fold-level summary:")
    print(f"  old-4alt : add auc={s_old['auc']} mean={s_old['mean_auc']} expR={s_old['expR']} mean={s_old['mean_expR']} trades={s_old['total_trades']}")
    print(f"  comb-4alt: auc={s_comb['auc']} mean={s_comb['mean_auc']} expR={s_comb['expR']} mean={s_comb['mean_expR']} trades={s_comb['total_trades']}")
    auc_beats = sum(1 for b, o in zip(s_comb['auc'], s_old['auc']) if b > o)
    exp_beats = sum(1 for c, o in zip(s_comb['expR'], s_old['expR']) if c > o)
    print(f"  combined beats old on AUC in {auc_beats}/{len(folds)} folds, on expR in {exp_beats}/{len(folds)}")
    print(f"  delta mean AUC: {s_comb['mean_auc']-s_old['mean_auc']:+.4f} | delta mean expR: {s_comb['mean_expR']-s_old['mean_expR']:+.4f}")

    report = {
        "experiment": "btc_excluded_variant", "git_commit": tbe.git_commit_hash(),
        "created_at": datetime.now(UTC).isoformat(),
        "note": "BTC rows excluded from TRAINING; new scoped training only; original BTC-included per-fold models/predictions were NOT saved and are not reused here.",
        "alts": ALTS, "n_folds": len(folds), "holdout_untouched": True,
        "old_4alt": s_old, "combined_4alt": s_comb,
        "per_fold": bracketed,
        "combined_beats_old_on_auc_folds": auc_beats,
        "combined_beats_old_on_expectancy_folds": exp_beats,
        "delta_mean_auc": round(s_comb['mean_auc']-s_old['mean_auc'],4),
        "delta_mean_expectancy_r": round(s_comb['mean_expR']-s_old['mean_expR'],4),
        "cross_asset_feature_ranks_of_34": {k: v for k, v in ca_ranks.items()},
        "top12_feature_ranks": [{"rank": i+1, "name": r[1], "importance": round(r[2],4)} for i,r in enumerate(ranked[:12])],
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\n  Saved: {REPORT_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    main()
