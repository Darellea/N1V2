# N1V2 Roadmap v1 (2026-12-04)

## Endpoint
N1V2 runs unattended on Binance testnet (paper mode) for 4 consecutive weeks with no manual intervention, no unhandled crash, and a daily report. That run is the out-of-sample test. No live money and no real exchange keys are in scope.

## Starting position (verified 2026-11-10 scan)
- HEAD tests: 1120 passed, 0 failed, coverage 93%. Canonical backtest in `refactor-baseline-manifest.json` is the regression anchor.
- No statistically distinguishable edge in the 8-strategy suite. Partial-TP-only (fraction 0.5) is the only variant rated TUNE; nothing is rated keep.
- Symbol list order in config can shift full-window return materially (OQ-4); order-robustness of significance claims is untested.
- The post-2025-04-22 data window has been exposed (11 backtests through 2026-04-01; triple-barrier experiment evaluated through 2026-06-29). It is not a clean holdout.
- Live/paper gaps: no data-freshness gate, no market/precision normalization in order submission, no operator kill-switch, sizing fixed to `initial_cash`, PAPER cannot start from tracked config alone.

## Milestones (one step per prompt, one commit per step, gate after each)
- M0 Hygiene: smoke script commit, `_fire_alert` recursion fix (P03), 0-byte stub deletion. Gate: tests pass, canonical backtest identical to manifest.
- M1 Cleanup: remove DIAG logging from the risk/sizing path, remove dead modules (`infrastructure/observability/{metrics,tracing,alerting}`, `infrastructure/security/sanitizer`, `infrastructure/cache`, `strategy/regime/{detector,rules}`), delete temp files and `config/_tmp_*.json`, fix README drift and the hardcoded `version="1.0.0"` in main.py. Frozen areas (see Non-goals) are NOT touched. Gate: same as M0.
- M2 Paper readiness: (a) data-freshness gate (bar age, gap, duplicate, out-of-order; halt on breach); (b) market loading, symbol normalization and precision rounding in order submission; (c) equity-based position sizing, with the legacy fixed-`initial_cash` mode reachable via config; (d) operator kill-switch (halt and flatten via API and CLI); (e) a tracked paper config that starts from tracked files plus documented env vars. Gate: tests pass; legacy-sizing config reproduces the canonical baseline exactly; smoke suite extended to cover (a), (b), (d).
- M3 Evidence: commit decision records and analysis scripts that justify current conclusions (whitelist them in .gitignore); fetch fresh bars from 2026-06-30 to the freeze date; freeze them as the holdout behind a hard loader date cap; pre-register ONE hypothesis (partial-TP-only, fraction 0.5) and run it ONCE on the holdout under both default and reversed symbol order. A result counts only if it is robust to symbol order. Gate: cap enforced by a test that fails if the loader returns bars past the cap.
- M4 Unattended run: 4 weeks on testnet. The go/no-go checklist is written and committed before M4 starts, at the end of M2.

## Non-goals (frozen until M4 ends)
- No new strategies or indicators.
- ML track stays closed (NO_SKILL): `ml/training`, `ml/features/*`, `signal_filter`, and trained model artifacts are not modified or extended.
- Optimizer work is frozen: `optimizer/`, `config/optimized.json`, and the optuna/deap extra are left untouched (Pillar III groundwork).
- No live trading, no real keys, no new subsystems (hedger, DCA, TWAP, allocator).

## Process rules
- Exactly one step per prompt and one commit per step. Every step ends with a verification gate (full test suite plus canonical backtest, until M2 intentionally changes sizing).
- Ideas that surface mid-step go in `docs/parking_lot.md` and are never implemented in the same step.
- A milestone is done only when its gate passes. A described diff or commit is never accepted as proof; behavior is verified by running checks.
- Evidence that justifies a decision must be in version control.

## Open decisions (resolve at the start of the named milestone)
- D1 (M2): venue contract for PAPER, spot vs derivatives symbols on testnet, because it determines the normalization rules.
- D2 (M2): kill-switch semantics, flatten at market vs cancel-only.
- D3 (M2 end): M4 go/no-go criteria.

## Mapping to the earlier four-pillar plan
M1 and M2 are Pillar I (Efficiency/Readiness). M3 closes Pillar II (order-robustness of the partial-TP-only verdict). Pillar III (Adaptability) is frozen. 
