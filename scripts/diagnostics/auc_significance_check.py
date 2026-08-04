"""Check 1: significance of the combined-vs-old AUC improvement.

The original per-fold predictions were NOT persisted (the prior comparison
report only saved aggregate per-fold metrics). They are reconstructed
DETERMINISTICALLY using the exact same seed, data, code, and fold boundaries
-- byte-identical reproduction of the same trained models, the same approach
the prior threshold-sweep pass documented (not methodological retraining).

Method: paired bootstrap by resampling test rows WITHIN each fold (rows are
the unit of independence within a fold), computing AUC for old vs combined on
each bootstrap resample, then averaging the per-fold AUC-deltas across folds
and forming a 95% CI from the bootstrap distribution. This is paired (same
resampled rows feed both models) and folds are treated as the 4 strata.

Because the 4 folds are an EXPANDING WINDOW (not independent trials), this is
framed honestly as an upper-bound on the evidence, not a clean significance
statement.

Run: python scripts/diagnostics/auc_significance_check.py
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
try:
    import triple_barrier_experiment as tbe  # type: ignore
    import feature_set_comparison as fsc  # type: ignore
except ImportError:
    sys.path.insert(0, str(ROOT / "scripts" / "diagnostics"))
    import triple_barrier_experiment as tbe  # type: ignore
    import feature_set_comparison as fsc  # type: ignore

REPORT_PATH = Path("scripts/diagnostics/auc_significance_check_report.json")
N_BOOT = 2000
RNG_SEED = 2026


def _auc(y, proba, classes):
    try:
        return float(roc_auc_score(y, proba, multi_class="ovr", average="weighted", labels=classes))
    except Exception:
        return np.nan


def main() -> None:
    np.random.seed(tbe.RANDOM_SEED)
    print("=" * 80)
    print("CHECK 1 — AUC-delta significance (paired within-fold bootstrap)")
    print(f"  n_bootstrap={N_BOOT}  rng_seed={RNG_SEED}")
    print("=" * 80)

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

    print("\n[1] Reconstructing per-fold TEST predictions (byte-identical)...")
    fold_data = []
    for fold in folds:
        proba_old, cls_old = fsc.reconstruct_fold_probabilities(fold, X_old, y_all, idx_all)
        proba_comb, cls_comb = fsc.reconstruct_fold_probabilities(fold, X_comb, y_all, idx_all)
        _, y_te, _ = tbe.split_by_bar_range(X_old, y_all, idx_all, fold.test_start_bar, fold.test_end_bar)
        a_old = _auc(y_te, proba_old, cls_old)
        a_comb = _auc(y_te, proba_comb, cls_comb)
        fold_data.append({"fold": fold.fold_id, "y_te": y_te, "proba_old": proba_old,
                          "cls_old": cls_old, "proba_comb": proba_comb, "cls_comb": cls_comb,
                          "auc_old": a_old, "auc_comb": a_comb})
        print(f"  fold {fold.fold_id}: old_auc={a_old:.4f} comb_auc={a_comb:.4f} delta={a_comb-a_old:+.4f} n_test={len(y_te)}")

    print(f"\n[2] Paired within-fold bootstrap ({N_BOOT} resamples, same rows feed both models)...")
    rng = np.random.default_rng(RNG_SEED)
    n_folds = len(folds)
    # Pre-pool: per-fold AUC-delta on each bootstrap, then average across folds.
    boot_mean_deltas = np.empty(N_BOOT)
    boot_fold_deltas = np.empty((N_BOOT, n_folds))
    for b in range(N_BOOT):
        deltas = []
        for fi, fd in enumerate(fold_data):
            n = len(fd["y_te"])
            idx = rng.integers(0, n, size=n)
            ao = _auc(fd["y_te"][idx], fd["proba_old"][idx], fd["cls_old"])
            ac = _auc(fd["y_te"][idx], fd["proba_comb"][idx], fd["cls_comb"])
            d = ac - ao if not (np.isnan(ao) or np.isnan(ac)) else 0.0
            deltas.append(d)
            boot_fold_deltas[b, fi] = d
        boot_mean_deltas[b] = float(np.mean(deltas))

    obs_mean_delta = float(np.mean([fd["auc_comb"] - fd["auc_old"] for fd in fold_data]))
    ci_lo, ci_hi = np.percentile(boot_mean_deltas, [2.5, 97.5])
    p_pos = float(np.mean(boot_mean_deltas > 0))

    print(f"  observed mean AUC delta (combined - old): {obs_mean_delta:+.4f}")
    print(f"  95% bootstrap CI on mean delta: [{ci_lo:+.4f}, {ci_hi:+.4f}]")
    print(f"  P(bootstrap mean delta > 0): {p_pos:.3f}")
    print(f"  per-fold bootstrap mean delta: {[round(float(np.mean(boot_fold_deltas[:, i])),4) for i in range(n_folds)]}")
    print("  per-fold bootstrap 2.5%/97.5% on delta:")
    for i in range(n_folds):
        lo, hi = np.percentile(boot_fold_deltas[:, i], [2.5, 97.5])
        obs_d = fold_data[i]["auc_comb"] - fold_data[i]["auc_old"]
        print(f"    fold {i}: [{lo:+.4f}, {hi:+.4f}]  (observed delta {obs_d:+.4f})")

    significant = ci_lo > 0
    if significant:
        interp = ("The 95% bootstrap CI on the mean AUC delta EXCLUDES 0 (combined > old).")
    elif ci_hi > 0 and ci_lo <= 0:
        interp = ("The 95% bootstrap CI on the mean AUC delta STRADDLES 0 -- the improvement is directional but NOT statistically significant at this sample size.")
    else:
        interp = ("The 95% bootstrap CI on the mean AUC delta is at/below 0.")

    # Honest framing about non-independence (expanding window).
    caveat = ("Caveat: the 4 folds are an EXPANDING WINDOW (fold N training is a superset of "
              "fold N-1), so they are NOT 4 independent confirmations. The within-fold bootstrap "
              "treats test rows as independent within a fold (reasonable) but averaging across "
              "non-independent folds inflates apparent confidence. Treat the CI as an optimistic "
              "upper bound on the evidence, not a clean significance statement.")
    print("\n  INTERPRETATION:")
    print(f"    {interp}")
    print(f"    {caveat}")

    report = {
        "experiment": "auc_significance_check", "git_commit": tbe.git_commit_hash(),
        "created_at": datetime.now(UTC).isoformat(), "n_bootstrap": N_BOOT, "rng_seed": RNG_SEED,
        "holdout_untouched": True,
        "method": "paired within-fold bootstrap: resample test rows within each fold, compute AUC for both models on the same resampled rows, average the per-fold AUC-deltas; 95% CI from the bootstrap distribution.",
        "observed_per_fold": [{"fold": fd["fold"], "auc_old": round(fd["auc_old"],4),
                               "auc_comb": round(fd["auc_comb"],4), "delta": round(fd["auc_comb"]-fd["auc_old"],4),
                               "n_test": len(fd["y_te"])} for fd in fold_data],
        "observed_mean_delta": round(obs_mean_delta, 4),
        "ci_95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "p_mean_delta_positive": round(p_pos, 4),
        "significant_at_0.05": bool(significant),
        "interpretation": interp,
        "caveat_expanding_window_nonindependence": caveat,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\n  Saved: {REPORT_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    main()
