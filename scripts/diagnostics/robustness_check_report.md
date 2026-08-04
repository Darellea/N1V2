# Feature-Set Comparison: Robustness Check Report

> Commit: 8dad450 | Date: 2026-08-04 | Holdout: untouched

## Objective

Resolve three concerns about the prior combined-feature result (mean AUC 0.5928 vs 0.5800, mean expectancy +0.101R vs -0.027R, 4/4 folds AUC improvement):

1. AUC significance: Is the +0.0128 mean AUC delta statistically real, or within noise?
2. Per-fold expectancy: Is the +0.101R improvement broad-based or driven by one fold?
3. BTC-identity leakage: Is the gain partly a BTC-vs-altcoin symbol-identity artifact?

---

## Check 1: AUC-delta significance (paired within-fold bootstrap)

Method: Per-fold predictions reconstructed deterministically (byte-identical, same seed/code/folds). Paired bootstrap: resample test rows within each fold (2000 iterations), compute AUC for both models on the same resampled rows, average the per-fold deltas, 95% CI from the bootstrap distribution.

| Fold | Old AUC | Combined AUC | Delta | Bootstrap 95% CI on delta |
|------|---------|-------------|-------|---------------------------|
| 0 | 0.5491 | 0.5808 | +0.0317 | [+0.0219, +0.0417] |
| 1 | 0.5755 | 0.5842 | +0.0087 | [+0.0012, +0.0163] |
| 2 | 0.6068 | 0.6107 | +0.0039 | [-0.0029, +0.0105] |
| 3 | 0.5888 | 0.5955 | +0.0067 | [-0.0011, +0.0146] |

- Observed mean delta: +0.0128
- 95% bootstrap CI on mean delta: [+0.0088, +0.0168] -- excludes 0
- P(bootstrap mean delta > 0): 1.000

Interpretation: The mean AUC delta is positive across 2000 bootstrap resamples, with the 95% CI excluding zero. However, only fold 0 has a per-fold CI that excludes zero (+0.0219 to +0.0417); folds 2 and 3 have CIs that straddle zero. The aggregate CI excludes zero primarily because fold 0 large delta (+0.032) anchors the mean.

Critical caveat: The 4 folds are an expanding window (fold N training is a superset of fold N-1), NOT 4 independent trials. The within-fold bootstrap treats test rows as independent (reasonable), but averaging across non-independent folds inflates apparent confidence. The CI should be treated as an optimistic upper bound, not a clean significance statement.

---

## Check 2: Per-fold expectancy breakdown (from saved report, no retrain)

| Fold | Old expR | Old trades | Combined expR | Combined trades | Delta expR |
|------|----------|-----------|---------------|-----------------|------------|
| 0 | -0.0667 | 15 | +0.2727 | 11 | +0.3394 |
| 1 | -0.0408 | 49 | 0.0000 | 6 | +0.0408 |
| 2 | 0.0000 | 27 | -0.0435 | 23 | -0.0435 |
| 3 | 0.0000 | 3 | +0.1746 | 63 | +0.1746 |
| Mean | -0.0269 | 94 | +0.1009 | 103 | +0.1278 |

Verdict: The expectancy improvement is NOT broad-based -- it is concentrated in fold 0 (+0.339, which alone exceeds the total mean delta) and fold 3 (+0.175). Fold 2 regresses (-0.044). Fold 1 improves only marginally. The mean of +0.101R is not a reliable estimator when 1 fold contributes 3.4x the total and another fold goes negative.

---

## Check 3a: Feature importance ranking (permutation importance, 4-fold mean)

Permutation importances from the BTC-excluded combined-4alt models (34 features, lower rank = more important):

| Cross-asset feature | Rank (of 34) | Mean importance |
|---------------------|:---:|:---:|
| cross_vol_ratio_20 | 8 | 0.0045 |
| cross_corr_20 | 10 | 0.0039 |
| cross_btc_momentum_20 | 11 | 0.0034 |
| cross_rel_strength_20 | 19 | 0.0011 |
| cross_return_spread_4 | 29 | 0.0005 |
| cross_return_spread_20 | 33 | 0.0000 |

Top 12 features: OBV (1), mtf_1d_sma_slope_14 (2), ATR_14 (3), realized_volatility (4), mtf_1d_rsi_14 (5), mtf_1d_dist_sma_20 (6), SMA_50 (7), cross_vol_ratio_20 (8), BB_bandwidth (9), cross_corr_20 (10), cross_btc_momentum_20 (11), BB_lower (12).

Interpretation: The three best cross-asset features (vol_ratio, corr, btc_momentum) rank 8-11/34 -- present in the top third but not dominant. Two cross-asset features (return_spread_4, return_spread_20) rank near the bottom (29, 33/34) with ~zero importance. The multi-timeframe features rank higher (2, 5, 6) than most cross-asset features. No cross-asset feature is a top-3 driver, which argues against a pure symbol-identity artifact -- but also shows the cross-asset signal is modest, not dominant.

---

## Check 3b: BTC-excluded retraining variant

Setup: Train combined (21+13) and old (21) on 4 altcoins only (BTC rows excluded from training), same 4 folds, same methodology.

| Fold | Old-4alt AUC | Comb-4alt AUC | AUC delta | Old-4alt expR | Comb-4alt expR | expR delta |
|------|:---:|:---:|:---:|:---:|:---:|:---:|
| 0 | 0.5292 | 0.5847 | +0.0555 | -0.2500 | +1.0000 | +1.2500 |
| 1 | 0.5913 | 0.5864 | -0.0049 | -0.0435 | -0.2857 | -0.2422 |
| 2 | 0.6165 | 0.6111 | -0.0054 | +0.1071 | 0.0000 | -0.1071 |
| 3 | 0.6117 | 0.5988 | -0.0129 | +0.4615 | +0.3125 | -0.1490 |
| Mean | 0.5872 | 0.5953 | +0.0081 | +0.0688 | +0.2567 | +0.1879 |

- Combined beats old on AUC in only 1/4 folds (fold 0 only)
- Combined beats old on expectancy in only 1/4 folds (fold 0 only)
- Folds 1, 2, 3: combined is worse on both AUC and expectancy
- The mean AUC delta (+0.0081) < BTC-included delta (+0.0128), driven entirely by fold 0 anomalous +0.0555 swing (where old-4alt AUC collapsed to 0.529)

Critical observations:
- Old-4alt mean AUC (0.5872) is higher than old-included (0.5800) -- removing BTC from training improved the baseline, meaning BTC rows were adding noise to the old config.
- Combined-4alt mean AUC (0.5953) is only marginally above old-4alt (0.5872), and the advantage is entirely concentrated in fold 0 (which has only 1 trade in combined-4alt -- a single winning trade giving +1.0R expectancy).
- Combined-4alt expR (+0.2567) looks impressive but is driven by fold 0 single-trade +1.0R and fold 3 16-trade +0.3125R. With only 33 total trades (vs 68 for old-4alt), the sample is too thin to trust.

---

## Consolidated Verdict

| Check | Finding | Supports combined improvement? |
|-------|---------|:---:|
| 1. AUC significance | Bootstrap CI excludes 0, BUT only fold 0 per-fold CI excludes 0; expanding-window non-independence inflates confidence | Ambiguous |
| 2. Per-fold expectancy | Concentrated in fold 0 (+0.339 alone); fold 2 regresses; not broad-based | No |
| 3a. Feature importance | Cross-asset features rank 8-11/34 (modest, not dominant); 2 features near-zero importance | Weak yes |
| 3b. BTC-excluded variant | Combined advantage collapses to 1/4 folds; folds 1-3 worse; fold 0 win is 1 trade | No |

### Final verdict: (b) -- Directionally real but not confirmed; do NOT proceed to holdout.

The combined feature set shows a directionally positive AUC improvement that is statistically marginal (the bootstrap CI excludes 0, but only because fold 0 large delta anchors the mean, and the expanding-window non-independence makes this an optimistic upper bound). The expectancy improvement is concentrated in one fold (fold 0: +0.339R alone, while fold 2 regresses). When BTC near-constant-identity rows are excluded from training, the combined advantage mostly disappears -- combined beats old on AUC in only 1/4 folds, and that one fold win is a single trade (+1.0R from 1 trade is not a reliable signal).

The improvement is partly attributable to the BTC-identity artifact (concern 3 confirmed): the combined config AUC edge shrinks from +0.0128 (BTC-included) to +0.0081 (BTC-excluded), and the BTC-excluded advantage is entirely fold-0-driven with a 1-trade sample. The cross-asset features do carry some genuine signal (they rank 8-11/34 in permutation importance, not at the bottom), but it is modest and does not produce broad-based, consistent out-of-sample improvement.

### Recommended next steps (before touching the holdout):

1. Remove or rework the BTC-identity features: BTC own cross-asset rows use near-constant identity values (corr=0, spread=0, vol_ratio=1). Either drop BTC from the cross-asset feature computation entirely (compute divergence only among altcoins), or replace BTC identity values with genuinely time-varying alternatives (e.g., BTC vs ETH as the reference pair, so every symbol has real time-varying features).
2. Drop the near-zero-importance features: cross_return_spread_4 (rank 29/34) and cross_return_spread_20 (rank 33/34) carry ~zero signal -- remove them to reduce noise.
3. Gather more independent folds: 4 expanding-window folds with 1 fold driving the result is insufficient. Consider rolling-origin folds with non-overlapping training windows (true independence) or a longer backhistory with more fold segments.
4. Re-run the comparison after these fixes, then re-evaluate whether the improvement is broad-based and BTC-exclusion-robust before authorizing a single holdout evaluation.

The final holdout remains untouched. The original combined result is not yet confirmed as a robust, non-artifactual improvement.
