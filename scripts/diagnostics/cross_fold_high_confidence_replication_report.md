# Cross-Fold High-Confidence-Tail Replication — Verdict: NOT REPLICATED

> Commit: current HEAD | Date: 2026-08-05 | Holdout: untouched | Method: identical to fold 3 (deterministic reconstruction, seed 42, data-informed threshold sweep)

## Question

Fold 3 showed the COMBINED (21+13) config producing real positive-expectancy trades in the 0.5–0.7 confidence band (19 @0.5, +0.158 → 15 @0.7, +0.40) where the OLD (21) config was silent (p99 = 0.340). Is that a genuine cross-fold capability of the 13 new features, or a fold-3-specific artifact?

## Method

Reconstructed both configs' fold models for folds 0–3 deterministically (same seed 42, code, folds as `feature_set_comparison.py`), verified byte-identical against the recorded report (AUC + trade counts at each fold's optimized threshold all match to 4 decimals), swept the threshold on each fold's TEST period, and isolated the [0.5, 0.7) band via a confidence-tagged simulator. Holdout untouched.

## Result 1: Old-config "silence above 0.5" is fold-3-specific

| Fold | old p99 | combined p99 | old trades ≥0.5 |
|-----:|:---:|:---:|:---:|
| 0 | 0.460 | 0.526 | 4 |
| 1 | **0.589** | **0.633** | 13 |
| 2 | **0.756** | **0.868** | 30 |
| 3 | 0.340 | 0.548 | 3 |

The old config **does** reach high confidence on folds 1 and 2 (p99 0.59, 0.76) and trades above 0.5 on every fold except in meaningful number it is only genuinely silent on fold 3. The "old structurally cannot produce ≥0.5 confidence" hypothesis does not generalize — it was a fold-3 property.

## Result 2: The 0.5–0.7 band, all four folds

| Fold | comb trades | comb win | comb expR | comb ret% | old trades | old expR |
|-----:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0 | 10 | .300 | **+0.300** | +3.03 | 4 | 0.0 |
| 1 | 15 | .333 | +0.067 | +0.96 | **12** | **+0.167** |
| 2 | 40 | .050 | **−0.225** | −8.67 | 15 | +0.133 |
| 3 | 13 | .308 | +0.231 | +3.02 | 3 | 0.0 |

(Sweep-level check confirms: fold 1 old@0.5 = 13 trades +0.077 vs combined 15 +0.067; fold 2 combined@0.5 = 49 trades −0.204 — the band is broad and negative, not a thin profitable tail.)

## Result 3: Verdict — fold 3 is an outlier

- **Fold 0**: band has only 10 combined trades (below the 15 adequacy threshold). Thin, non-informative.
- **Fold 1**: combined meets 15 trades but expectancy is barely positive (+0.067) — and the old config is *present in the band* with better expectancy (+0.167). Fails the "old largely absent / combined-only capability" signature.
- **Fold 2**: combined band is broad (40 trades) and clearly **negative** (−0.225). Active contradiction of the pattern.
- **Fold 3**: only fold showing the full signature (positive expectancy, old near-silent).

Combined expectancy sign in the band across folds: **+0.30, +0.07, −0.23, +0.23** — inconsistent. Adequately-sampled replicates of the fold-3 signature: **1 of 4** (fold 1, and even that one lacks the combined-only signature). Required for confirmation: 3 of 4.

## Recommendation: do NOT build a high-confidence-only strategy variant

The 13 new features do shift the confidence distribution right on every fold (combined p99 > old p99 on all 4), but a longer tail is not the same as a profitable tail. The profitable, old-free high-confidence tail is fold-3-specific; on folds 1–2 the old config reaches the same region and on fold 2 the combined tail is actively unprofitable. Building a model that only trades above ~0.5 would, per this evidence, be betting on one fold's realization. No high-confidence-only variant should be designed on this evidence.

## Constraints honored

- Holdout untouched (not loaded).
- No retraining beyond deterministic reconstruction (verified byte-identical per fold: AUC + opt-threshold trade counts match recorded report).
- No modification to `ml/features/cross_asset.py`, `multi_timeframe.py`, `engineer.py`.
- All 4 folds reported — no subset selection.
- Band never lowered to manufacture a result; folds with <5 combined band trades (none here; fold 0 at 10) are reported plainly as thin.
