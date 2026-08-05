# Decisive Rework Pass — Leave-One-Out Cross-Asset Features, Non-Overlapping Folds, Bootstrapped Threshold

**Verdict: SHELVE** — the reworked feature generation does **not** justify a holdout evaluation.

- Experiment: `feature_rework_decisive` (decisive pass on the 21+13 feature generation)
- git commit: `00fdd62` (+ uncommitted rework in this task)
- Generated: 2026-08-05, seed 42, holdout untouched (last ~20% of the full date range reserved)
- Machine-readable results: `reports/feature_rework_non_overlapping_folds_f6_t700.json`
- Reproduce: `python scripts/diagnostics/feature_rework_decisive.py`

---

## 1. Objective

Implement the three previously-recommended fixes **together** and re-evaluate under a
stricter methodology, to reach **one decisive verdict** on the 21+13 feature generation:

1. **BTC-identity rework** — cross-asset features no longer anchor to BTC (BTC's rows were
   degenerate identity placeholders). Every symbol now computes divergence features against
   the equal-weighted leave-one-out basket of the *other 4* symbols.
2. **Drop near-zero-importance features** — `cross_return_spread_4` and
   `cross_return_spread_20` removed (permutation ranks 29/34 and 33/34; the 20-bar one was a
   literal duplicate of `cross_rel_strength_20`).
3. **Non-overlapping fold redesign** — 4 expanding-window folds (which share training data,
   so per-fold wins were not independent trials) replaced by 6 rolling-origin,
   **non-overlapping** folds with the established 20-bar embargo.

Methodological upgrade: **bootstrapped median-threshold selection** (addresses the fold-3
single-point-threshold artifact) + a full per-fold threshold-sweep cross-check.

## 2. Feature changes (`ml/features/cross_asset.py`)

New cross-asset set (4 features, was 6):

| Feature | New definition (leave-one-out basket) |
|---|---|
| `cross_corr_20` | rolling 20-bar Pearson corr(target log-return, **basket** log-return) |
| `cross_rel_strength_20` | rolling 20-bar sum(target log-return) − sum(**basket** log-return) |
| `cross_vol_ratio_20` | realized vol(14, target) / realized vol(14, **basket**) |
| `cross_btc_momentum_20` | rolling 20-bar sum of the **basket** log-return (rest-of-market context) |

where **basket** = equal-weighted average of the other 4 symbols' log-returns at the same
closed 4h bar. No symbol — including BTC — receives identity/neutral placeholder values.
Leakage guarantees unchanged: inner-join on common timestamps, backward-looking windows only
(the leave-one-out basket at time T uses each other symbol's bar that closed at T).

Verified: all 4 features are genuinely time-varying for all 5 symbols (≥500 distinct values
over any 500-row window, including BTC), and the only NaN region is the pre-warmup leading
edge (never in the labeled range). Combined config size: **21 + 4 + 7 = 32** features.

## 3. Fold design (rolling-origin, non-overlapping)

Pre-holdout range `[0, 10315)`; holdout starts at bar 10,315 (2025-04-22). The last fold's
test is capped at `holdout_start − 20` so no fold-test label ever looks into the holdout.
Remaining `[0, 10295)` is split into **6 contiguous slots** of 1,715 bars. Each fold:
`[train 700 bars] + [20-bar embargo] + [test 995 bars]`. Slots are disjoint, so no fold's
train or test data overlaps another fold's.

| Fold | Train start | Train end | Test start | Test end | Train bars | Test bars |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 2020-08-11 | 2020-12-05 | 2020-12-09 | 2021-05-23 | 700 | 995 |
| 1 | 2021-05-23 | 2021-09-17 | 2021-09-20 | 2022-03-05 | 700 | 995 |
| 2 | 2022-03-05 | 2022-06-30 | 2022-07-03 | 2022-12-16 | 700 | 995 |
| 3 | 2022-12-16 | 2023-04-12 | 2023-04-15 | 2023-09-28 | 700 | 995 |
| 4 | 2023-09-28 | 2024-01-22 | 2024-01-26 | 2024-07-10 | 700 | 995 |
| 5 | 2024-07-10 | 2024-11-03 | 2024-11-07 | 2025-04-21 | 700 | 995 |

Each test window = 4,975 labeled rows (995 bars × 5 symbols). Trade counts per fold per
config: 12–47 (14/18 fold-config combinations ≥ the 15-trade adequacy bar; the 4 below are
12–14, worst case fold 0 old-21 at 12 — see adequacy note in §7).

Design calibration: 6/t700 was chosen as the final design because it maximizes trade
adequacy among the non-overlapping designs measured. Variants 6/t600 and 5/t800 were also
run; **all three give the identical verdict** (SHELVE), so the conclusion does not depend on
this calibration.

## 4. Threshold selection (bootstrapped median + sweep cross-check)

Per fold and config: the model is trained on the fixed train window, calibrated on a carved
out 25% calib slice (chronological tail of train, never test). The operating threshold is the
**median of 25 bootstrap resamples** of the calib slice — each resample nominates the
THRESHOLD_GRID point (0.30–0.70, step 0.05) with best mean R-multiple among those producing
≥3 trades. If no resample nominates (calib slice too trade-poor), the fold falls back to the
original single-point selection (flagged; only fold 0 old-21).

Per-fold operating thresholds and nomination counts:

| Fold | old-21 thr (nom) | combined-32 thr (nom) | new-11 thr (nom) |
|---|---|---|---|
| 0 | 0.30 (0/25, fallback) | 0.30 (10/25) | 0.375 (12/25) |
| 1 | 0.40 (24/25) | 0.40 (22/25) | 0.30 (18/25) |
| 2 | 0.30 (21/25) | 0.35 (15/25) | 0.30 (22/25) |
| 3 | 0.30 (5/25) | 0.475 (22/25) | 0.55 (25/25) |
| 4 | 0.30 (17/25) | 0.30 (19/25) | 0.35 (21/25) |
| 5 | 0.30 (19/25) | 0.40 (23/25) | 0.35 (19/25) |

Nominee distributions show clear central tendency (e.g. combined fold 3: median 0.475, range
0.30–0.70; combined fold 5: median 0.40, range 0.30–0.70) — the stop-condition 2 check for
"no central tendency" does **not** trigger. Each fold's full threshold-sweep curve on the
test window is recorded in the JSON (all 9 grid points), providing the robustness cross-check.

## 5. Results — three-way comparison (operating = bootstrapped median threshold)

### old-21 (21 features)

| Fold | AUC | Trades | WinRate | Expectancy(R) | Return % |
|---|---:|---:|---:|---:|---:|
| 0 | 0.5154 | 12 | 0.417 | +0.167 | +1.98 |
| 1 | 0.6080 | 14 | 0.214 | +0.143 | +2.00 |
| 2 | 0.5752 | 28 | 0.286 | +0.071 | +1.95 |
| 3 | 0.5749 | 42 | 0.167 | 0.000 | −0.07 |
| 4 | 0.5829 | 42 | 0.143 | −0.048 | −2.05 |
| 5 | 0.5904 | 25 | 0.120 | −0.240 | −5.88 |
| **mean** | **0.5745** | **163 total** | | **+0.0156** | **−0.35** |

### reworked-combined-32 (21 + 4 cross-asset + 7 multi-TF)

| Fold | AUC | Trades | WinRate | Expectancy(R) | Return % |
|---|---:|---:|---:|---:|---:|
| 0 | 0.5592 | 14 | 0.000 | −0.143 | −1.99 |
| 1 | 0.6320 | 21 | 0.238 | +0.190 | +4.05 |
| 2 | 0.5612 | 12 | 0.250 | +0.083 | +0.98 |
| 3 | 0.5842 | 33 | 0.182 | −0.030 | −1.06 |
| 4 | 0.6091 | 38 | 0.132 | −0.132 | −4.95 |
| 5 | 0.6140 | 21 | 0.286 | −0.048 | −1.06 |
| **mean** | **0.5933** | **139 total** | | **−0.0131** | **−0.67** |

### reworked-new-11 (4 cross-asset + 7 multi-TF alone)

| Fold | AUC | Trades | WinRate | Expectancy(R) | Return % |
|---|---:|---:|---:|---:|---:|
| 0 | 0.5465 | 23 | 0.130 | −0.087 | −2.02 |
| 1 | 0.5796 | 26 | 0.269 | +0.077 | +1.96 |
| 2 | 0.5222 | 39 | 0.128 | −0.179 | −6.84 |
| 3 | 0.5324 | 22 | 0.136 | −0.045 | −1.03 |
| 4 | 0.5641 | 42 | 0.167 | −0.024 | −1.07 |
| 5 | 0.5745 | 20 | 0.250 | −0.050 | −1.05 |
| **mean** | **0.5532** | **172 total** | | **−0.0515** | **−1.68** |

## 6. Decision gate — evaluated with real numbers

Gate thresholds fixed before any run:

**(a) Combined AUC beats old-21 on a majority (≥60%) of new folds — PASS (5/6).**
Combined beats old on AUC in folds 0, 1, 3, 4, 5 (loses only fold 2: 0.5612 vs 0.5752).
Mean AUC 0.5933 vs 0.5745 (+0.0188). AUC is threshold-independent, so this comparison is
inherently threshold-robust. This is the first time the combined feature set shows a
*broad-based* AUC advantage under independent (non-overlapping) trials — the rework fixed
the fold-3-dominance and BTC-identity artifacts.

**(b) No single fold >40% of combined total trades — PASS (27.3%).**
Combined trades per fold: [14, 21, 12, 33, 38, 21], total 139. Largest share = 38/139 =
**27.3%** ≤ 40%. The fold-3-dominance failure mode (previously 61% from one fold) is closed.

**(c) Mean expectancy improvement positive AND no single fold >50% of the total delta — FAIL.**
- Mean expectancy improvement = **−0.0287 R** (combined −0.0131 vs old +0.0156). Negative.
- Total expectancy delta = −0.172 R; per-fold deltas [−0.310, +0.048, +0.012, −0.030, −0.084, +0.192];
  largest single-fold |delta| share = **1.80** (> 0.5).

| Gate | Criterion | Result | Status |
|---|---|---|---|
| (a) | combined AUC > old on ≥ 4/6 folds | 5/6 wins, +0.019 mean AUC | **PASS** |
| (b) | max single-fold trade share ≤ 40% | 27.3% (38/139) | **PASS** |
| (c) | positive mean exp improvement, no fold >50% of delta | −0.029 R; 180% single-fold delta share | **FAIL** |

**All gates pass required for PROCEED. Gate (c) fails → SHELVE.**

## 7. Interpretation

- **The rework succeeded at what it targeted.** Gate (b) is clean (no fold dominance) and the
  combined config's AUC advantage is now broad-based (5/6 independent folds), versus the
  original 4-fold expanding design where one fold produced 61% of trades and the advantage
  collapsed to 1/4 folds once BTC was excluded. The two methodology artifacts are demonstrably
  gone.
- **The AUC edge does not convert into trading edge.** The combined config's per-trade
  expectancy is negative overall (−0.0131 R) and *worse* than old-21 (+0.0156 R); its
  mean return is −0.67%. The reworked-new-only config (the features themselves) is clearly
  worse (−0.0515 R, mean AUC 0.5532) — the new features are only useful in combination, and
  even then produce no edge.
- This is consistent with the entire investigation: the 4h triple-barrier label
  (±4×ATR over ≤20 bars) has an AUC ceiling ≈0.60, and raising AUC from ~0.57 to ~0.59 on a
  noise-dominated label does not create profitable directional prediction. Both configs'
  absolute expectancy is near zero or negative across folds.
- **Adequacy note (transparency, not a gate failure):** 14/18 fold-config combinations meet
  the ≥15-trade adequacy bar; the 4 below are 12–14 (fold 0 old-21 = 12, fold 0 combined = 14,
  fold 1 old-21 = 14, fold 2 combined = 12). These are inherent to genuinely non-overlapping
  folds with fixed total data (test windows are necessarily smaller than the old expanding
  design's 2,063-bar segments) combined with honest bootstrapped thresholds. The estimates on
  these folds are noisier but not degenerate.

## 8. Verdict & recommendation

**SHELVE this feature generation.** The reworked combined feature set does not meet the
pre-registered decision gate (c) — the broad-based AUC improvement (now real and robust) does
not translate into positive per-trade expectancy. **Do not run the holdout.** Do **not**
propose a fourth round of patching on this exact feature set.

The next signal-quality lever should be **structurally different**, e.g.:
1. **A different label horizon / definition** — the fixed ±4×ATR-over-20-bars label is
   noise-dominated (AUC ceiling ≈0.60 regardless of features). Volatility-normalized forward
   returns, a shorter or adaptive horizon, or meta-labeling (predict win-rate of a concrete
   strategy signal) would be a genuinely different label space.
2. **A different data granularity** — e.g. 1h or lower, where the same feature families may
   carry more signal than at 4h.
3. **A different data source** — order-flow / microstructure features, funding rates, or
   on-chain data rather than more rolling transformations of the same OHLCV.

## 9. Reproducibility & files

- Script: `scripts/diagnostics/feature_rework_decisive.py` (new; imports the exact labeling /
  embargo / calibration / simulation logic from `triple_barrier_experiment.py`).
- Feature rework: `ml/features/cross_asset.py` (leave-one-out basket, 4 features).
- Tests: `tests/unit/ml/test_cross_asset.py` (updated for the new feature set + non-identity BTC).
- Results: `reports/feature_rework_non_overlapping_folds_f6_t700.json` (all per-fold rows,
  bootstrap details, sweep curves, gate evaluation). Holdout untouched.
- Full unit suite: 951 passed, 1 skipped, coverage 91.71%.
- Deterministic: seed 42 throughout; re-running the script reproduces this report.
