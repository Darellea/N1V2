# Fold-3 Threshold Sweep: Old (21) vs Combined (21+13) — Verdict

> Commit: current HEAD | Date: 2026-08-05 | Holdout: untouched

## Question

Is the combined config's fold-3 result (63 trades, 61% of its 103 total) a genuine
additional signal, or the same single-point threshold-selection fragility seen
earlier on the OLD config — this time landing in a permissive instead of
conservative region?

## Method

Deterministically reconstructed both fold-3 models (seed 42, same code/folds —
byte-identical, verified: combined AUC 0.5955 / 63 trades @0.3; old AUC 0.5888 /
3 trades @0.5, matching the recorded `feature_set_comparison_report.json`), then
swept threshold across a fine data-informed grid (0.20–0.70, step 0.02 plus grid
points) on fold-3's TEST period. Holdout untouched.

## Result 1: The optimized thresholds sit at opposite extremes

| Config | Optimized thr | Trades | expR | Where it lands |
|--------|:---:|:---:|:---:|---|
| old (21) | **0.50** | 3 | 0.0 | far right of its own prob distribution (p99 = 0.34) |
| combined (34) | **0.30** | 63 | +0.175 | grid **floor** (THRESHOLD_GRID min), far left |

The combined config's optimized threshold is literally the lowest grid point —
the most permissive cutoff available. The old config's is high-conservative.
Both are products of the same fragile "max mean-R on training calib slice"
selector, in opposite directions.

## Result 2: Full sweep (fold-3 test) — trades / winrate / expR / return

### old (21)

| thr | trades | win | expR | ret% |
|----:|:---:|:---:|:---:|:---:|
| 0.24 | 82 | .244 | +0.085 | +7.07 |
| 0.26 | 68 | .235 | +0.044 | +2.90 |
| 0.28 | 60 | .317 | +0.183 | +11.48 |
| 0.30 | 47 | .319 | +0.192 | +9.30 |
| 0.32 | 46 | .239 | +0.065 | +2.95 |
| 0.34 | 42 | .262 | +0.095 | +3.99 |
| 0.40 | 10 | .300 | +0.200 | +2.00 |
| 0.50 | 3 | .000 | 0.000 | 0.00  ← optimized |
| 0.60 | 3 | .000 | 0.000 | 0.00 |

### combined (34)

| thr | trades | win | expR | ret% |
|----:|:---:|:---:|:---:|:---:|
| 0.24 | 86 | .233 | +0.070 | +6.00 |
| 0.26 | 86 | .233 | +0.070 | +6.00 |
| 0.28 | 79 | .215 | +0.063 | +4.97 |
| 0.30 | 63 | .302 | +0.175 | +11.48  ← optimized |
| 0.32 | 54 | .315 | +0.167 | +9.28 |
| 0.34 | 44 | .364 | +0.182 | +8.20 |
| 0.40 | 25 | .200 | +0.040 | +0.96 |
| 0.50 | 19 | .316 | +0.158 | +3.00 |
| 0.60 | 17 | .412 | +0.294 | +5.08 |
| 0.70 | 15 | .533 | +0.400 | +6.13 |

**The old config is NOT threshold-dead on fold 3.** At any threshold in
0.24–0.34 the old config produces 42–82 trades with positive expectancy
(+0.04 to +0.19). Its reported "3 trades / 0.0 expR" was a single-point
threshold landing at 0.50 — far beyond its own p99 (0.34). That is the exact
conservative-selection artifact identified in the earlier threshold-sweep
investigation, now re-confirmed.

## Result 3: Stability of the combined config's optimized point

At threshold 0.30 (combined's opt): moving +0.05 → 44 trades (−30%), moving
−0.05 → 86 trades (+37%). Max neighbor swing = 16. The point is on a steep,
smoothly-sloping section — **a continuous but steep gradient, not a cliff**.
It is also the grid floor: the selector was *clipped* at 0.30 (THRESHOLD_GRID
starts at 0.30), so "more permissive" was not even an available choice.

## Result 4: Fixed-shared-threshold comparison (fair, held-constant cutoff)

| thr | oldTr | combTr | ΔTr | oldExp | combExp | ΔExp |
|----:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.28 | 60 | 79 | +19 | +0.183 | +0.063 | −0.120 |
| 0.30 | 47 | 63 | +16 | +0.192 | +0.175 | −0.017 |
| 0.32 | 46 | 54 | +8 | +0.065 | +0.167 | +0.102 |
| 0.34 | 42 | 44 | +2 | +0.095 | +0.182 | +0.087 |
| 0.36 | 12 | 43 | +31 | +0.167 | +0.186 | +0.019 |
| 0.38 | 11 | 35 | +24 | +0.182 | +0.229 | +0.047 |
| 0.40 | 10 | 25 | +15 | +0.200 | +0.040 | −0.160 |
| 0.50 | 3 | 19 | +16 | 0.000 | +0.158 | +0.158 |

At the SAME threshold, the combined config's advantage is **real but modest**:
trade count 44–79 (vs 42–60 for old) and expectancy typically +0.10 to +0.23.
Notable: at the combined config's own optimized threshold (0.30), old would have
made **47 trades at +0.192 expR** — nearly identical expectancy. The
"3 → 63 explosion" is largely an artifact of comparing old@0.5 against
combined@0.3, two different points on the same underlying curve.

**The single genuine structural difference is the probability tail:** combined's
p99 = 0.548 vs old's 0.340. The 13 added features produce a real long tail of
high-confidence predictions, letting combined trade at 0.50–0.70 where old is
silent (15–19 trades, +0.16 to +0.40 expR). This is genuine added signal — but
it is a small subset of fold 3's trades, not the bulk of the 63.

## Verdict: (c) MIXED — real tail signal, but the trade-count jump is disproportionately threshold-driven

1. **The "explosion" itself is an artifact.** At any fair shared threshold the
   old config also trades 42–60 times with positive expectancy. The 3-trade old
   result was the conservative-selection artifact; the 63-trade combined result
   is the permissive-selection artifact (grid floor). Comparing the two optimized
   points (0.5 vs 0.3) manufactures a 21× jump that a held-constant threshold
   does not reproduce (Δ trades at a fixed cutoff: +8 to +31, not +60).

2. **A modest genuine component exists.** The combined config's high-confidence
   tail (p99 0.55 vs 0.34) is real and yields 15–19 adequately-sampled trades at
   0.5–0.7 with positive expectancy where the old config produces nothing. This
   is the 13 features' genuine contribution on fold 3 — but it is a minority of
   the 63 trades and a minority of the expectancy.

3. **Weighting recommendation:** fold 3 should be **heavily discounted** in the
   combined-vs-old aggregate. It contributes 61% of combined total trades but the
   bulk of that count is threshold placement, not signal. The fair fixed-threshold
   delta (expectancy −0.017 to +0.16 depending on cutoff) and the tail-only source
   of the real gain mean fold 3 should not be the basis for declaring the combined
   config "better" — consistent with the robustness check's finding that the
   combined advantage is not broad-based (folds 0/3 concentrated).

## Constraints honored

- Holdout untouched (not loaded).
- No retraining beyond deterministic fold-3 reconstruction (verified byte-identical).
- No modification to `ml/features/cross_asset.py`, `multi_timeframe.py`, or `engineer.py`.
- No feature rework proposed in this pass.
- Full sweep + fixed-threshold comparison both reported (not just optimized points).
