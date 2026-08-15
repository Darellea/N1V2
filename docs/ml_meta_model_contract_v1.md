# ML Meta-Model Contract — V1

> **Status:** DRAFT — for Kira's review. Not approved, not implemented, not committed.
> **Scope of this document:** the *contract* only. No label formula, no dataset-build code, no model, no training.
> This file is the design/inputs/outputs agreement for the V1 meta-model. Phase 2 (label spec) and all later phases are explicitly gated on approval of this contract plus a separate label spec.

---

## 1. Objective Statement

The V1 meta-model is a **trade-quality gate** that sits between strategy signal output and the existing risk/sizing/execution path. Its single decision is: given a candidate trade (a strategy signal that has already produced `LONG`/`SHORT` with its own direction and confidence), **accept or reject it** as a trade worth taking. The pipeline becomes:

`strategy signal → candidate trade → META-MODEL (accept/reject) → existing risk/Kelly sizing → execution`

It **replaces no other component** and **does not touch sizing, stop placement, take-profit, exit timing, or signal-replacement logic in V1** — those remain entirely governed by the existing risk manager, sizer, and strategy replacement machinery. The meta-model is an *additional*, *front-door* accept/reject filter whose output feeds, but does not override, the downstream risk layer. In V1 its output is a score used to accept/reject a candidate before risk/sizing, and it is never allowed to modify a position once opened.

---

## 2. Input Scope (V1)

This section lists only what is **genuinely available today** at signal-bar close **without any new production code**. Anything not confirmed available is marked `OUT OF SCOPE (V1)` rather than assumed.

### 2.1 OHLCV-bar-derived (recomputable retroactively, not persisted)

The 21 production features from `ml/features/engineer.py::compute()` are **not** attached to the signal at signal time and are **not** persisted in the trade record. They are computable from historical OHLCV on disk at any *known* historical bar index. Availability is therefore conditional on knowing the entry bar index (see §7, §8a):

- Feature list and fixed order: `ml/features/engineer.py:28-42` (SMA_20, SMA_50, EMA_12, EMA_26, MACD_line, MACD_signal, RSI_14, BB_upper, BB_middle, BB_lower, BB_bandwidth, BB_pct_B, ATR_14, Stoch_K, Stoch_D, ADX_14, OBV, VWAP, volume_ratio, log_return, realized_volatility).
- Column assignment order: `ml/features/engineer.py:97-237` (matches the name order exactly — verified index-for-index).
- **Caveat:** `volume_ratio` is a **tautological** feature for the production `_label_signal` label (and a stale signal-filter model) — it directly encodes the label's volume-confirmation condition and must be **excluded** from the meta-model feature set unless the Phase 2 label is independently shown not to correlate with it. See N1V2_label_horizon_investigation_summary.md.


### 2.2 Strategy / signal metadata — available on the `TradingSignal` at signal time

The frozen `TradingSignal` contract (`infrastructure/signals.py:40-53`) carries these pre-entry:

| Field | Source (file:line) | Available at signal time? |
|---|---|---|
| `symbol` | signals.py:43 | YES — signal field |
| `strategy_id` | signals.py:49 | YES — signal field |
| `signal_type` (LONG/SHORT) | signals.py:45 | YES — signal field; becomes `side` on entry |
| `bar_timestamp` | signals.py:47 | YES — signal field (from data bar) |
| `current_price` | signals.py:52 | YES — signal field |
| `strength` (WEAK/MOD/STRONG) | signals.py:46 | YES — signal field |
| `ml_prediction` (direction, confidence, regime, model_version, feature_hash) | signals.py:83-84; per-strategy e.g. `vwap_pullback.py:205` | YES — signal metadata (mandatory) |
| `blended_confidence` | per-strategy e.g. `vwap_pullback.py:206` | YES — signal metadata (strategy-specific, NOT a uniform field across all strategies) |
| per-strategy indicator snapshots (`"indicators": {vwap, distance_pct, ...}`) | e.g. `vwap_pullback.py:207-211` | YES but **non-uniform** — each strategy emits a different `indicators` dict; not a shared schema |

**Important nuances (do not treat as clean):**
- `blended_confidence` and the `indicators` dict are **strategy-specific** and not guaranteed present or identically shaped across the 8 strategies' `metadata` dicts (compare `atr_breakout.py:192`, `bollinger.py:192`, `donchian.py:189`, `ema_cross.py:171`, `macd.py:198`, `obv.py:173`, `rsi.py:182`, `vwap_pullback.py:204`). A V1 feature set that assumes a uniform presence of any one of these would be wrong; either the contract mandates a normalized extraction or these fields are out of scope.
- The **21 production features are NOT on the signal** — no strategy emits them into `metadata`. They were flagged in the audit as "transient in `signal.metadata["features"]`," but the strategies inspected here do **not** write a `features` key; only `ml_prediction`, `blended_confidence`, and strategy-specific `indicators` are present. Treat the 21 features as **recomputed from OHLCV**, not as signal metadata.

### 2.3 Trade-setup fields (SL / TP / R:R / ATR) — availability at signal time vs. post-entry

| Field | Computed at signal time? | Where |
|---|---|---|
| `stop_loss` | **YES** — computed *during* signal processing via `bot_engine.py:1309` (`compute_stops`), injected into signal metadata at `bot_engine.py:1334` (`stop_price`) | Signal metadata (post-`compute_stops`); open `Position.stop_loss` (`snapshot.py:26`) |
| `take_profit` | **YES** — same `compute_stops`, injected at `bot_engine.py:1335` (`take_profit_price`) | Signal metadata (post-`compute_stops`); open `Position.take_profit` (`snapshot.py:27`) |
| `R:R` (risk:reward implied) | **Derivable at signal time** from injected SL/TP + entry price (not stored as a named field in metadata; risk manager computes an R:R gate internally — rejection reason `"rr"` at `bot_engine.py:1316-1317`) | Not a persisted field; derivable |
| `ATR_14` | **YES** — one of the 21 features; re-computable from OHLCV at entry bar | recomputed |

**Confirmed:** SL and TP **exist at signal time** (injected into metadata at `bot_engine.py:1334-1335` before sizing). `Position.entry_bar_index` and `Position.opened_at` exist on the live object (`snapshot.py:31,28`) but are **not** persisted into the closed-trades export (see §7).

### 2.4 Portfolio-state fields (pre-trade)

Available pre-trade via account snapshot (`bot_engine.py:1308`, `snapshot()`): `AccountSnapshot` is accessible at signal time (`strategy/context.py:60-63` wires it into the `SignalContext`), exposing cash/equity. Whether any should be model inputs is a design decision. Default V1 is to **exclude** portfolio-state fields from model inputs except where the Phase 2 label requires context. Marked `DEFERRED/optional`.

---

## 3. Output & Responsibility

- **Single output form (chosen):** a **calibrated probability `p ∈ [0,1]`** that this candidate trade will be a **favorable outcome** under the Phase 2-defined label (the exact WIN/LOSS/R definition is a Phase 2 open question, §8c). Rationale: (a) a probability is directly threshold-tunable for the accept/reject gate (choose a cutoff, calibrate to realized frequency), (b) it composes cleanly with the existing downstream risk/sizing layer without forcing a hard binary at model time, and (c) it is the natural unit for the Phase 6 walk-forward separation check.
- **Single responsibility:** **accept/reject only.** Given a candidate trade, emit `p`; the caller applies a threshold to accept or reject before risk/sizing/execution (V1 = entered trades only, §4).
- **Explicitly does NOT do (V1):** position sizing / Kelly fraction (remains risk layer); stop-loss or take-profit placement/adjustment (remains risk layer); exit timing / close decisions (remains portfolio/execution); signal replacement / combiner behavior (remains strategy/combiner); portfolio-level allocation/optimization (remains out of scope).

---

## 4. V1 Dataset Scope Decision — HARD BOUNDARY

**V1 uses ENTERED trades only.** The label is the **realized outcome of trades the system actually took** (as recorded in the closed-trades log, §7), NOT a counterfactual. **Rejected signals / counterfactual ("what would have happened to a signal we never took") simulation is OUT OF SCOPE for V1 and requires a separately-scoped leakage review before it may ever be added.** Rationale (agreed this session): re-running entry/exit logic on signals never taken reintroduces the leakage-bug class already caught on this project (a synthetic fill/evaluation path given more data than a live agent would have had). This is a **hard boundary**, not a preference: no V1 dataset, training, or validation may include a row whose label came from a position the system did not actually open.

---

## 5. Gate 0 — Sample-Size Feasibility (pre-implementation gate)

**Gate 0 is the first checkpoint of the V1 roadmap (§11). It runs BEFORE:**
1. **minimal entry-anchor tracker instrumentation** (the `entry_bar_index`/`opened_at` export change, §8a),
2. **feature persistence / feature-snapshot logging** (none is planned for V1, §8a),
3. **the representative V1 dataset backtest** (the authoritative closed-trades log regeneration, §12.3),
4. **Phase 2 (label spec)**,
5. **dataset construction, model implementation, and any training.**

**Gate 0 has two distinct components (§12.2):**

- **Gate 0 DESIGN** — the read-only existing-artifact audit: inventory, provenance, date-range coverage, config lineage (§5.4). No backtest, no code change.
- **Gate 0 EVIDENCE** — the **disposable Gate 0 feasibility backtest**, run **only if** the DESIGN audit establishes that no qualifying existing artifact exists (§5.5). One run on current HEAD + current config + full intended pre-holdout range; its only purpose is to measure current-config entered-trade volume and distribution. It is **not** the representative V1 dataset run (§12.3): no instrumentation, no `entry_bar_index`, no label, no model, no training.

No production code change, no model, no training occurs anywhere in Gate 0. Its purpose is to answer whether the **entered-trade sample** that a V1 dataset could be built from is large enough and representative enough to make the planned evaluation meaningful.

### 5.1 Why it exists

The V1 dataset is **entered-trades-only** (§4). It is therefore inherently limited to the trades the current system actually opens. Before spending effort on instrumentation, a fresh backtest, and a label spec, Gate 0 establishes the empirical sample-size reality. The questions below are answered from **existing reports first** (§5.4); the disposable feasibility backtest (§5.5) is run only after the audit shows the existing artifacts cannot establish current-config feasibility.

### 5.2 Gate 0 questions

1. How many entered trades exist in the widest relevant pre-holdout run?
2. Does a report exist that covers the full intended pre-holdout period (§7) under the full current config? (Answer as of the 2026-08-10 record: **no** — §5.4; therefore the disposable feasibility backtest was **required** — §5.5.)
3. Was the feasibility run made under current production configuration (exact HEAD + config identity, §5.5)?
4. How are trades distributed across strategy, symbol, and LONG/SHORT?
5. What is the smallest strategy subgroup?
6. What is the smallest symbol subgroup?
7. How many trades fall into each intended walk-forward temporal fold, if determinable from the report?
8. Is the planned Phase 6 design structurally capable of producing useful estimates from the observed sample?

### 5.3 No arbitrary universal minimum

**No universal minimum (e.g. "1,000 trades") is imposed here.** The gate first surfaces the empirical sample size and subgroup distribution. Statistical power thresholds are defined later, once class balance, fold structure, expected effect size, desired minimum detectable AUC, and trade dependence are known. Gate 0's deliverable is the factual evidence record; it does not invent a go/no-go number.

### 5.4 Gate 0 DESIGN — existing-artifact audit (2026-08-10, read-only)

This is **historical contextual evidence** — useful context, but **not** a current-config sample-size estimate. It established that **no qualifying existing artifact existed**, which is why the Gate 0 feasibility backtest (§5.5) was required.

- **Inventory:** 443 `reports/backtest_*.json` files; 15 are `*_data_manifest.json` (all single-day, single-symbol BTC/USDT 1h smoke tests with **0 closed trades**); 428 are report candidates, of which **311 contain ≥1 closed trade** and **117 contain 0**.
- **Date-range coverage:** **no report covers the full intended pre-holdout period** (`2020-08-11 → 2025-04-22`, §7). The widest relevant pre-holdout window in any report is `2022-06-01 → 2024-06-01` (5 symbols, 4h). Reports at `config/default.json` assume the same `2022-06-01 → 2024-06-01` backtest window.
- **Provenance / config lineage:** no report embeds its git commit; the 15 manifests exist only for the 0-trade smoke runs. So provenance for trade-bearing reports is **`PROVENANCE UNKNOWN`** strictly, and is **inferred** here from `result.created_at` vs. commit timestamps (labeled as inference, not recorded):
  - Required fixes by commit time (UTC): `6f4a372` Kelly fix (07-29) → `94b1d7f`/`00fdd62` contradiction-veto disable + volume-confirmation docs (08-05 00:58) → `e30971f` regime swap (08-07 00:45) → `a3cc13c` Donchian veto removal (08-08 03:22). Current HEAD additionally carries `c180d25` config cleanup and `385d4ad` Kelly blend.
  - `backtest_20260802_101202.json` (176 trades, created 08-02 10:12 UTC): predates `94b1d7f`/`00fdd62` → **1/5 core fixes.**
  - `backtest_20260806_141751.json` and `_144806.json` (208 trades, created 08-06 14:17/14:48 UTC): post `94b1d7f`/`00fdd62`, **pre `e30971f`** → **3/5 core fixes.**
  - `backtest_20260808_014529.json` (190 trades, created 08-08 01:45 UTC): post `e30971f`, **pre `a3cc13c`**, and is **Donchian-only** (1 strategy) → **4/5 core fixes**, not multi-strategy.
  - **No trade-bearing report existed under the full current config** (all core fixes + `385d4ad` Kelly blend) — this is the gap that made §5.5 necessary.
- **`close_time` is not a bar timestamp** (§7): it is the run wall-clock close time. Example: `backtest_20260806_144806.json` close_times span `2026-08-06T14:21:41 → 14:48:06`, i.e. the run's own wall-clock duration. **No entry bar index / entry timestamp exists in any closed-trade record**, so **temporal fold distribution cannot be derived** from existing artifacts.
- **Largest raw sample:** **208 entered trades** in `backtest_20260806_141751` / `_144806` (7 strategies with ≥1 trade; RSIStrategy absent from closed trades).

### 5.5 Gate 0 EVIDENCE — disposable feasibility backtest (executed 2026-08-10)

**Why required:** §5.4 found no report that (a) covers the full intended pre-holdout range (`2020-08-11 → 2025-04-22`) AND (b) runs the current production config (all core fixes + `385d4ad` Kelly blend). The widest existing window (`2022-06-01 → 2024-06-01`, 208 trades) predates the `e30971f` regime swap and `a3cc13c` Donchian veto removal, so its counts are not a trustworthy current-config population estimate. A qualifying existing artifact did not exist → **one** disposable backtest was **required** and executed.

- **Git HEAD:** `ee15d5b89f6e8774e3f29b607e2d6286f068f8fe` (recorded before the run; includes `a3cc13c` Donchian veto removal, `e30971f` regime swap, `c180d25` config cleanup, `385d4ad` Kelly blend).
- **Config identity:** `config/default.json` — SHA-256 `2ded8ae03cd80edd8648e90aaffb869cf92c9fa1421ecabd478308fe53a491c4` (exact state, no edits made).
- **Invocation:** `python main.py --mode backtest --start 2020-08-11 --end 2025-04-22` (standard backtest CLI; dates override the config's default window, which is the documented mechanism).
- **Scope:** date range `2020-08-11T00:00:00Z → 2025-04-22T00:00:00Z` (full intended pre-holdout range; holdout boundary `bar 10315 = 2025-04-26` **not touched** — run ends 4 days earlier). Symbols (authoritative production roster from `config/default.json`): **BTC/USDT, ETH/USDT, BNB/USDT, ADA/USDT, SOL/USDT** (5, not 7 — data dir contains 7 but production config trades 5). Timeframe: **4h**. Strategies: all 8 enabled in `config/default.json` (`rsi, ema_cross, macd, bollinger, atr_breakout, donchian, vwap_pullback, obv`). No source/config change; existing strategy/risk/execution machinery; no instrumentation; no `entry_bar_index` export; no feature persistence; no label; no model; no training.
- **Runtime:** started 19:12:01, completed 20:26:51 local (≈ **1 h 15 min**, wall clock) for **51,454 bars** (5 symbols × 4h × ~4.7 yr). Non-linear vs. the 30–42 min 2-yr baseline, as warned.
- **Report artifact (unchanged, unmodified):** `reports/backtest_20260810_132651.json` (+ `.csv`, `.html`, and data-versioning manifest `reports/backtest_20260810_132651_data_manifest.json`, written by the standard mechanism). Not committed.

**Results — current-config entered-trade population:**

| Metric | Value |
|---|---|
| **Total entered/closed trades** | **770** (report contains only closed trades — all entries closed) |
| Strategy: DonchianStrategy | 368 |
| Strategy: OBVStrategy | 173 |
| Strategy: VWAPPullbackStrategy | 103 |
| Strategy: MACDStrategy | 65 |
| Strategy: ATRBreakoutStrategy | 41 |
| Strategy: EMACrossStrategy | 18 |
| Strategy: BollingerStrategy | 2 |
| Strategy: RSIStrategy | **0** |
| Symbol: ETH/USDT | 233 |
| Symbol: BTC/USDT | 193 |
| Symbol: BNB/USDT | 177 |
| Symbol: SOL/USDT | 107 |
| Symbol: ADA/USDT | 60 |
| LONG | 362 |
| SHORT | 408 |
| Outcome proxy (`r_multiple`): positive | 334 |
| Outcome proxy (`r_multiple`): ≤ 0 | 436 |
| Exit reasons: stop_loss / take_profit / signal_replacement / backtest_end | 270 / 142 / 353 / 5 |

**Temporal distribution: NOT DETERMINABLE.** The trade schema has no entry timestamp or entry bar index (fields = `close_time, entry_price, exit_price, quantity, r_multiple, pnl, total_fee, reason, partial_take_profit_applied, strategy_id, side, symbol`); `close_time` is run wall-clock (`2026-08-10T12:13 → 13:26`), not a market bar close. Per §8.5, `close_time` is **not** used as an entry timestamp. This is a noted limitation of the report format, not a fixable retroactively (§7).

### 5.6 Gate 0 outcome

The Gate 0 evidence record (§5.4 DESIGN + §5.5 EVIDENCE) is the deliverable. The contract proceeds to §8a instrumentation (and thereafter the representative backtest, Phase 2, and dataset construction) **only after** the Gate 0 evidence is accepted at approval (§12). If the evidence shows the sample is too small, too concentrated, or non-representative under current config, the project proceeds to one of the three distinct dispositions defined in §6.1 (`INSUFFICIENT_SAMPLE`, `NO_SKILL`, `INCONCLUSIVE`) — it does **not** silently proceed.

**Current standing (2026-08-10):** total N = 770 under exact current config over the full pre-holdout range is the **current-config feasibility evidence**. The 208-trade historical reports (§5.4) remain **contextual only**. Structural caveats are flagged in §5.5 / §10: severe strategy imbalance (Donchian 368 = 48% of trades; RSI = 0, Bollinger = 2), symbol imbalance (ADA = 60), and temporal distribution not determinable from the report format.

### 5.7 Gate 0 EVIDENCE refresh & population-shift isolation (2026-08-12)

> **This subsection supersedes the §5.5 population count as the current-config feasibility number.** §5.5 and §5.6 remain untouched above as the historical record of the original evidence. This subsection records (a) a refresh of the §5.5 evidence at current HEAD, and (b) a strict single-variable isolation investigation that fully explains why the two population counts differ. All refresh numbers below were verified directly from the cited report artifacts.

#### 5.7.1 Refresh evidence (current HEAD `abcad87`)

**Why re-run:** §5.5's evidence was captured at HEAD `ee15d5b`. One strategy-behavior change (`8bcd5b7` — Bollinger regime-veto removal, previously measured HARMFUL via the standard 3-window methodology) landed since; its Gate 0 population effect was unknown and needed measuring under the same exact methodology.

- **Git HEAD:** `abcad879cf779932806c1a68d219aaed3b9bcb2c` (recorded before the run).
- **Scope — byte-identical to §5.5:** same `config/default.json` (SHA-256 `2ded8ae03cd80edd8648e90aaffb869cf92c9fa1421ecabd478308fe53a491c4`, identical to the hash recorded in §5.5), same invocation `python main.py --mode backtest --start 2020-08-11 --end 2025-04-22`, same date range `2020-08-11T00:00:00Z → 2025-04-22T00:00:00Z`, same symbols (BTC/USDT, ETH/USDT, BNB/USDT, ADA/USDT, SOL/USDT), same timeframe (4h), same 51,454 bars. Only the Bollinger veto state differs (via `8bcd5b7`). No other source/config change; no instrumentation.
- **Report artifact (unchanged, unmodified):** `reports/backtest_20260812_030122.json` (created 2026-08-12 03:01:22 UTC). Not committed.

**Refresh results — current-config entered-trade population:**

| Metric | Value |
|---|---|
| **Total entered/closed trades** | **605** (report contains only closed trades — all entries closed) |
| Strategy: DonchianStrategy | 293 |
| Strategy: OBVStrategy | 112 |
| Strategy: VWAPPullbackStrategy | 63 |
| Strategy: MACDStrategy | 43 |
| Strategy: ATRBreakoutStrategy | 40 |
| Strategy: BollingerStrategy | 34 |
| Strategy: EMACrossStrategy | 20 |
| Strategy: RSIStrategy | **0** |
| Symbol: ETH/USDT | 164 |
| Symbol: BNB/USDT | 134 |
| Symbol: BTC/USDT | 128 |
| Symbol: SOL/USDT | 94 |
| Symbol: ADA/USDT | 85 |
| LONG | 284 |
| SHORT | 321 |
| Outcome proxy (`r_multiple`): positive | 241 |
| Outcome proxy (`r_multiple`): ≤ 0 | 364 |
| Exit reasons: stop_loss / take_profit / signal_replacement / backtest_end | 288 / 146 / 169 / 2 |

Temporal distribution remains **NOT DETERMINABLE** for the same reason as §5.5 (no entry timestamp / entry bar index in the trade schema).

#### 5.7.2 Population shift vs. the original evidence — fully explained, zero residual

The refresh population (605) is **165 trades smaller** than the original §5.5 population (770). This delta is **fully explained and quantified** — it is not residual or unexplained:

- **Bit-exact reproduction check:** temporarily reinstating the Bollinger regime-veto (exactly reverting `8bcd5b7`) and re-running the identical scope reproduced the original 770-trade population **bit-for-bit** (verified: per-strategy and per-symbol counts in `reports/backtest_20260812_051035.json` match §5.5's table exactly — Donchian 368, OBV 173, VWAPPullback 103, MACD 65, ATRBreakout 41, EMACross 18, Bollinger 2, RSI 0; ETH 233 / BTC 193 / BNB 177 / SOL 107 / ADA 60; 362 LONG / 408 SHORT). This confirms strict single-variable isolation: the veto change alone accounts for the entire population difference.
- **Trade-by-trade classification:** **5 DIRECT displacements** — Bollinger winning a symbol+bar slot another strategy held in the 770 baseline — propagating to **192 CASCADE-driven divergences** downstream through shared portfolio state. **5 + 192 = 197, zero residual unexplained.**

#### 5.7.3 General system property (durable, not specific to Bollinger)

**This is a standing characteristic of the architecture, not a one-off explanation.** Because the 8 strategies compete for shared capital through common portfolio state — the shared Kelly R-history, exposure caps, and signal-replacement gating — **a single strategy's behavior change can reshape a large fraction of the full portfolio's trade population even when direct trade-selection competition between strategies is minimal.** The calibrating example above: of the 197 divergent trades caused by removing one strategy's veto, only **5 (~2.5%) were direct slot displacements**; the other **192 (~97.5%) were cascade-driven** — trades a *different* strategy would have taken changed because shared state shifted, not because Bollinger directly took their slot.

Consequence for every future measurement: **every Gate 0-style population measurement is valid only as of its own commit.** A population is **not** a durable baseline that survives future strategy-affecting changes; any such change (not just Bollinger's veto) should be expected to reshape the population through this cascade mechanism. A population count must therefore always be recorded with its exact commit, and any later strategy change invalidates it — no exception, no assumption of stability.

### 5.8 Gate 0 revised standing (2026-08-12) — current but provisional

- **Revised status: PASS (provisional), current as of `abcad87`** — pooled model only; Donchian still dominant (**293/605 = 48.4%**); RSI still **0**; Bollinger now **non-trivial (34)** but still thin (MACD 43 / ATR 40 / EMA 20 also thin). Population confirmed stable under no-further-change conditions but **NOT durable** against any future strategy-behavior change (the §5.7.3 property).
- **Dependency flag (information for the sequencing decision-maker — not resolved by this document):** a separate, currently-**undecided** track — a bear-regime / LONG-vs-SHORT directional filter, at "design proposal commissioning" stage per the synthesis memo, **not yet approved** — would, **if approved and implemented**, constitute exactly the kind of strategy-affecting change documented in §5.7: it would reshape the 605-trade population through the same cascade mechanism. **Gate 0's population evidence should therefore be considered provisional pending the resolution of that separate decision**, not merely pending "no further changes." As a note for whoever makes the sequencing call: the representative V1 dataset backtest (§12.3, planned post-Gate-0-approval per §11) should ideally be sequenced **after** that other decision resolves, to avoid needing to regenerate the dataset if the filter is later approved. This is information for the sequencing decision, **not** a rule this document imposes and **not** a decision made here.
- **Non-authorization (unchanged by this update):** nothing in §5.7–§5.8 authorizes **tracker instrumentation**, the **`entry_bar_index`/`opened_at` export change** (§8a), or a **fresh representative backtest for dataset purposes** (§12.3). Those remain gated on Kira's separate approval per §12 and are **unaffected** by this evidence update. Gate 0 remains a read-only feasibility record; no production code change, no model, no training.

---

## 6. Kill Criteria — Walk-Forward Bail-Out Checkpoint (Phase 6)

Defined **now**, so that before any economic backtest (Phase 7) runs, the walk-forward stage must demonstrate the meta-model separates from chance. Falsifiable stop rule:

**STOP (do NOT proceed to economic backtest) if BOTH hold:**
1. **Mean out-of-sample walk-forward AUC ≤ 0.55**, AND
2. **Every** walk-forward fold's AUC 95% confidence interval (normal-approximation or bootstrap over test rows) **contains 0.50** — i.e., no single fold individually separates from chance at the 95% level.

If either condition is false but the mean is still marginal (< 0.60), treat as `INCONCLUSIVE` — report both the mean and per-fold intervals and do **not** proceed to Phase 7 without explicit approval.

This gives a concrete, falsifiable bar: a meta-model whose walk-forward AUC is indistinguishable from 0.50 (all folds' CIs overlapping chance) is killed before any economic capital question is asked. Identical in spirit to the discipline applied when the signal-filter AUC line went no-progress: an AUC that does not separate from chance is not a valid basis for an economic test, regardless of what any single backtest number says.

### 6.1 Three distinct failure outcomes (do not conflate)

Three different conclusions must stay distinct in every report and gate disposition:

- **`INSUFFICIENT_SAMPLE`** — there are too few eligible **entered** trades to support the planned evaluation design with meaningful statistical power (established at **Gate 0**, §5, and re-checked before Phase 6).
- **`NO_SKILL`** — there are enough observations for the planned evaluation, but the meta-model fails to separate outcomes (walk-forward AUC indistinguishable from 0.50 under §6).
- **`INCONCLUSIVE`** — the available data permits analysis, but the result cannot confidently distinguish useful skill from noise (e.g., mean AUC marginal, per-fold intervals overlapping chance).

The three are **not interchangeable** and each has a different remedy and re-entry point. Reporting "no skill" when the truth is "insufficient sample" is a methodology error; reporting "insufficient sample" when the truth is "no skill" is an excuse.

### 6.2 Kill criteria are not a substitute for sample-size feasibility

**The Phase 6 AUC kill criterion is a *separation-skill* gate — it is NOT a protection against insufficient sample size.** Sample feasibility is established at **Gate 0 (§5)** before instrumentation, a fresh backtest, Phase 2, and dataset construction. Phase 6 is **not** the first place where sample-size feasibility is discovered. A dataset too small to support Phase 6 was a Gate 0 failure, not a Phase 6 failure.

### 6.3 Phase 6A walk-forward evaluation — EXECUTED 2026-08-15, disposition **`NO_SKILL`** (track stopped)

Phase 6A evaluated the frozen Phase 4 baseline meta-model (`RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42)`, 21 features, binary label `y = 1 if r_multiple > 0 else 0`) on the corrected, leak-free Phase 3 dataset (`reports/ml_meta_model/v1_dataset.parquet` — 604 entered trades, 239 WIN / 365 LOSS), via 4 chronological, non-overlapping, bar-index-grouped folds (single shared axis; no `entry_bar_index` value split across folds; no embargo gap required — feature vectors verified invariant to fold membership). Full results and artifacts: `reports/ml_meta_model/phase6a_walkforward/` (`phase6a_report.md`, `methodology.md`, `fold_results.json`/`.csv`, `summary.json`, `feature_importance.json`/`.csv`).

| fold | test (W/L) | model AUC | 95% CI | CI ∋ 0.50? |
|---|---|---|---|---|
| 0 | 23/29 | 0.556 | [0.402, 0.719] | YES |
| 1 | 13/19 | 0.439 | [0.240, 0.663] | YES |
| 2 | 21/37 | 0.597 | [0.444, 0.748] | YES |
| 3 | 11/32 | 0.433 | [0.258, 0.621] | YES |

Aggregate (185 test rows): mean fold AUC **0.506**, median **0.498**, SD across folds **0.083**; mean model accuracy **0.510** — **below** Baseline A (constant prior) mean accuracy **0.633** and Baseline B (strategy-conditioned prior) mean accuracy **0.596**. The model did not outperform either working baseline.

**Persistent inverse ranking (flagged, not dismissed):** **two of four folds rank inversely** (fold 1 AUC 0.439, fold 3 AUC 0.433) while two rank positively (fold 0 AUC 0.556, fold 2 AUC 0.597). The per-fold vector `[0.556, 0.439, 0.597, 0.433]` is therefore **bimodal / direction-unstable across market periods** — the mean ≈ 0.50 is an average of opposing signs, not noise-centered stability. Every fold's 95% bootstrap AUC CI contains 0.50, including the strongest fold (fold 2, CI [0.444, 0.748]).

**Baseline comparison:** the model did not beat Baseline A or Baseline B. **Baseline C** (side-conditioned prior — `P(WIN | LONG)` vs `P(WIN | SHORT)`) was **NOT COMPUTABLE**: `v1_dataset.parquet` carries no `side` / `signal_type` / `direction` column at all (§8f). Phase 6A could therefore not directly test whether the model's behavior was independent of, or simply re-deriving, the known LONG/SHORT trend-alignment asymmetry (§8e) — a Phase 3 metadata-capture gap, recorded for the historical record.

**Disposition — both §6 STOP conditions hold:**
1. Mean out-of-sample walk-forward AUC **0.506 ≤ 0.55** — TRUE.
2. **Every** fold's 95% CI contains 0.50 (table above) — TRUE.

**Final classification: `NO_SKILL`** (§6.1). Not `INSUFFICIENT_SAMPLE` — the sample supports the design (185 aggregate test rows; every test fold ≥10 of both classes, no reliability flags). Not `INCONCLUSIVE` — the failure to separate from chance is the direct finding. Per §6.2 this is a separation-skill kill, not a sample-size failure. **The track stops: Phase 5 (calibration) and Phase 7 (economic backtest) are NOT ENTERED** (§11); track closure recorded in §12.4.

---

## 7. Feasibility Answer — Can a V1 Pilot Dataset Be Built From Data On Disk?

**Short answer:** a closed-trades log **exists on disk with sufficient trade count and most required fields**, but it is **missing the entry bar index / entry timestamp**, which is the join key required to recompute entry-time features retroactively. A clean V1 pilot cannot be built purely from the current on-disk log without either (a) persisting the entry-time anchor, or (b) a fresh backtest that adds it.

### Evidence (read-only inspection this session)

- **Backtest reports exist with populated `closed_trades`:** e.g. `reports/backtest_20260806_144806.json` = **208 closed trades**; `reports/backtest_20260808_014529.json` = 190; `reports/backtest_20260802_101202.json` = 176. Companion data-versioning manifests present: `reports/backtest_<ts>_data_manifest.json` (note: the 15 manifests on disk are all for single-day BTC/USDT 1h smoke runs with 0 closed trades — no trade-bearing report has a manifest, §5.4).
- **Field set of a closed-trade record** (`backtest_20260806_144806.json` record 0, and identical across the union of all reports):
  `symbol, side, entry_price, exit_price, quantity, r_multiple, pnl, total_fee, close_time, reason, partial_take_profit_applied, strategy_id` — corresponding to what `portfolio/tracker.py:318-331` writes.
- **Required fields present:** symbol, strategy_id, side, entry_price, exit_price, r_multiple, pnl, reason, close_time. ✅ 208 trades is sufficient for a *pilot correlation* check (a first-look at whether realized `r_multiple` varies with any feature).
- **CRITICAL MISSING FIELD:** **no `entry_bar_index`, no `opened_at`/entry timestamp, no `entry_time`** in any closed-trade record (confirmed: union of keys across **all** reports = the 12 fields above and nothing more). `Position.entry_bar_index` and `Position.opened_at` exist on the live object (`snapshot.py:31,28`) but are **not** written to `_closed_trades` (`tracker.py:318-331`). The per-trade CSV in a report is only the equity curve (`bar_index, equity, drawdown_pct`), not trades.

### Why this blocks retroactive feature recomputation

To recompute the 21 features at a trade's entry, you must know which historical bar the trade entered on and then index the symbol's OHLCV at that bar (`engineer.compute()` on existing parquet is straightforward given a bar index). The export has `entry_price` and `close_time` but **not** the entry bar index or entry timestamp. `entry_price` alone is ambiguous (a price is crossed many times; with only `close_time` you know when it *exited*, not when it entered, and the hold could span many bars). So the join key is **not recoverable from the current record set.**

### Conclusion for scope

- A trade log with enough rows and the **outcome** fields **exists** → a first-look pilot on *outcomes only* (e.g., r_multiple distribution by strategy/symbol) is possible today. The Gate 0 feasibility run (§5.5) now provides the **current-config** version of that outcome-only log: **770 entered trades** over the full pre-holdout range.
- A pilot that needs **entry-time features** cannot be built from the current on-disk log alone. It requires **adding `entry_bar_index` (and `opened_at`) to the closed-trades export** (small production change) **and** a fresh representative backtest to regenerate the log. The Gate 0 feasibility run (§5.5) is the **disposable evidence** run — it deliberately carries **no** entry-anchor instrumentation, so it does **not** produce the entry-time-feature dataset (this is the explicit two-backtest distinction, §12.3). No economic evaluation is performed on it.
- Therefore the realistic V1 path is: **Gate 0 (§5) → add the entry-anchor export field → run the representative backtest to produce the log → recompute entry-time features retroactively.** Not buildable purely from current artifacts; not runnable with entry-time features until the instrumentation lands.

---

## 8. Named Open Prerequisites (documented, not built)

### 8a. Feature-snapshot persistence — NOT required if entry anchor is added (answer: retroactive recomputation is the preferred path)
- **Answer:** feature-snapshot-at-signal-time persistence is **not** required for V1, **provided** the closed-trades export persists `entry_bar_index`/`opened_at`. Recomputing the 21 features for a known historical bar index with the existing `engineer.compute()` on existing parquet is straightforward (region-confined to pre-holdout bars; same method already proven leak-free this session). **Nothing blocks retroactive recomputation once the entry anchor exists.** Persisting feature snapshots would be a *heavier* alternative (new production logging on every signal) and is **not** needed; it should only be reconsidered if a future V2 needs features at *rejected-signal* times that never entered (which is itself out of V1 scope per §4). Decision: **use retroactive recomputation; do not add feature-snapshot logging for V1.**
- **Remaining blocker (must be resolved before Phase 2):** the `entry_bar_index`/`opened_at` export gap in §7. This is a small production change to `portfolio/tracker.py:318-331` (add the two fields to the persisted record) plus a fresh backtest to regenerate a log that carries them. **This instrumentation is explicitly gated on Gate 0 (§5) approval — it is not performed before Gate 0 evidence is accepted.** Flagged for approval as a prerequisite, not built here.

### 8b. Rejected-signal leakage review — DEFERRED (hard boundary per §4)
- Not designed, not built. Adding any rejected/counterfactual rows later requires a separately-scoped leakage review (the synthetic-fill counterfactual path carries the leak shape already caught on this project). Explicitly deferred.

### 8c. Meta-label formula — DECIDED 2026-08-13 (Phase 2 label spec finalized, Kira sign-off)
- **Primary label: binary, `y = 1 if r_multiple > 0 else 0`.** Threshold-R and continuous-R-regression were explicitly considered and rejected; adopting either would reopen the probability-output decision locked in §3, which is out of scope. A favorable outcome is therefore defined by the sign of the realized `r_multiple` on an entered trade.
- **`signal_replacement`-exited trades are INCLUDED**, labeled identically to every other trade by realized `r_multiple` sign. No special-casing, no exclusion — consistent with §4's entered-trades-only boundary. (This resolves §8d's open question in the "labeled identically / pooled" direction; §8d remains the record of that now-resolved analysis.)
- **`exit_reason` is EXPLICITLY EXCLUDED as a model input feature.** It is only known at trade close (a trade's exit reason — stop_loss / take_profit / signal_replacement / backtest_end — cannot be known at signal time), so using it as a feature would be direct label-adjacent leakage — the same class of problem already found and fixed twice on this project (the `volume_ratio` label tautology; the counterfactual-signal exclusion in §4). `exit_reason` MAY be retained as **post-hoc metadata only**, for stratified evaluation (e.g., whether the model performs differently on replacement-exited vs. SL/TP-exited trades) — never as a training input.
- **`backtest_end`-exited trades are EXCLUDED from the label dataset.** These are trades force-closed only because the backtest window ended, not because of any genuine market or system decision; their `r_multiple` is an artifact of where the data stops, not a real economic outcome. **Verified count (2026-08-13, direct count against `reports/backtest_20260813_054343.json`): 4** of 608 total closed trades — neither provisional figure ("3" per the 605-trade reconciliation, nor "5" from an earlier reference) was correct. Full verified `reason` distribution across all 608 trades: `stop_loss` 289, `take_profit` 146, `signal_replacement` 169, `backtest_end` 4 (sum = 608).
- **Phase 2 label dataset size (after excluding `backtest_end`): N = 604.** Class balance within the final 604 (binary `r_multiple > 0`): WIN (`r_multiple > 0`) = **239 / 39.57%**; LOSS (`r_multiple <= 0`) = **365 / 60.43%**. This is the starting figure for Phase 3 (dataset construction).
- **Note:** the exit-reason field in the canonical trade-log artifact is named `reason` (not `exit_reason`); it carries the four exit-reason values above and is used as post-hoc stratified metadata only.
- **Constraint carried forward from the prior version of this section:** the label is derived from **entered-trade realized outcomes** (overlapping §4), and any Phase 2 label must be screened for the same output-feature tautology class that invalidated the prior signal label (e.g., any feature that literally encodes one of the label's conditions must be excluded).

### 8d. `signal_replacement` exit-reason handling in the label spec — OPEN (Phase 2, not resolved by this task)
- **Evidence:** in the Gate 0 feasibility backtest (`reports/backtest_20260810_132651.json`, pre-holdout 2020-08-11→2025-04-22, 5 symbols × 8 strategies), `signal_replacement` accounts for **353/770 (46%)** of closed-trade exits — the single largest exit reason (stop_loss 270, take_profit 142, signal_replacement 353, backtest_end 5).
- **Open question (Phase 2 label spec):** must explicitly decide whether replacement-exited trades are labeled **identically** to SL/TP-exited trades, or **treated/stratified separately** in the meta-label. Rationale: a replacement exit's outcome is *partly determined by the existing ML confidence-delta gate* (the incoming signal's blended confidence must beat the incumbent by the configured delta, see `execution` signal-replacement logic) rather than purely by price action — so replacement-exited labels are not drawn from the same clean SL/TP-outcome distribution as the other two exit classes, and a label that pools all exits may absorb the ML gate's own selection behavior as label noise. A stratified treatment (e.g., separate label per exit-reason class, or a co-variate flag on replacement exits) would let Phase 2 isolate whether the meta-model's target quality differs by exit path.
- **Status:** OPEN. Documented here so the Phase 2 label-spec work item picks it up; intentionally not resolved by this task.

### 8e. Regime/trend-alignment as a candidate INPUT FEATURE — OPEN (Phase 2 label/feature spec, informational only)
- **Evidence:** bull-window (2020-10-01→2021-11-01) and bear-window control measurements across all 8 strategies found a strong, consistent trend-alignment effect: trades aligned with the prevailing regime trend (LONG in bull, SHORT in bear) outperform counter-trend trades by a wide, consistent margin across all 8 strategies in both windows. This is a candidate **input feature** for the Phase 2 label/feature spec — a regime/trend-alignment signal computed at signal time — **not** a rule-based filter (the originally-proposed directional filter was explicitly decided against; the LONG-vs-SHORT asymmetry is trend-alignment-driven, not bear-specific, so the filter's premise does not hold as scoped).
- **Status:** OPEN, **undesigned** — flagged for the Phase 2 label/feature spec to consider as a candidate feature; no design or implementation was performed by this task.

### 8f. Dataset gap: no `side` / `signal_type` / `direction` metadata column — RECORDED 2026-08-15 (historical record; track closed)

- **Observation (Phase 6A, 2026-08-15):** `v1_dataset.parquet`'s metadata columns include **no `side` / `signal_type` / `direction` field at all** — confirmed absent from the dataset schema (Phase 3 builder `build_dataset_corrected.py:183-191` carries only symbol / strategy / bar indices / `reason` / `r_multiple` / `label` + the 21 features), not merely excluded from the feature matrix. Consequently **Baseline C** (side-conditioned prior — `P(WIN | LONG)` vs `P(WIN | SHORT)`) was **NOT COMPUTABLE** in Phase 6A (§6.3); recovering side would require a cross-file join onto the source backtest report (outside the allowed read scope) or fabricating side labels — both rejected.
- **Consequence:** Phase 6A could not directly test whether the model's behavior was independent of, or simply re-deriving, the known LONG/SHORT trend-alignment asymmetry (§8e).
- **Status:** RECORDED — for the historical record, **not an active TODO**: the V1 track is closed (§12.4), so this gap does not change the Phase 6A outcome. Any future revival of this work would need `side`/`direction` captured at dataset-build time.

---

## 9. Explicit Feature Decisions (final, this contract — not dataset-implementer choices)

### 9.1 `blended_confidence` — **EXCLUDE from the V1 feature set**

Decision: `blended_confidence` is **excluded from the V1 meta-model feature set** unless and until (a) an explicit normalized schema covering all 8 strategies is justified before training, AND (b) independence from the Phase 2 label is demonstrated. **The default is exclusion.**

Rationale: `blended_confidence` is produced by only **6 of 8** strategies (EMACross, MACD, ATRBreakout, Donchian, VWAPPullback, OBV) and is **absent** from RSI and Bollinger. A V1 dataset is entered-trades-only across all 8 strategies, so this field is structurally missing for a subset of rows. Silent inclusion because "some strategies provide it" is prohibited. This is a **contract decision**, not a dataset-implementer choice.

### 9.2 Strategy-specific indicators (`metadata["indicators"]`) — **EXCLUDE from the V1 feature set**

Decision: the per-strategy `metadata["indicators"]` dicts are **excluded from the V1 feature set**. They are **non-uniform** (each strategy emits a different dict shape — `vwap_pullback.py:207-211` vs. `macd.py:198` vs. `bollinger.py:192`, etc.), not a shared schema, and a V1 feature set that assumes uniform presence would be wrong. If any indicator is proposed for inclusion, it requires an explicit normalized cross-strategy schema added to this contract **before** implementation. **The default is exclusion.** This is a **contract decision**, not a dataset-implementer choice.

### 9.3 Relationship to §2.2

§2.2 documents the *raw availability* of these fields at signal time. §9.1–§9.2 record the *decision* about whether they enter the V1 feature set. Availability ≠ inclusion.

---

## 10. Agent Handoff Notes (for whoever implements Phase 2+)

- Reuse, unmodified, the proven-safe splitting pattern (`build_non_overlapping_folds` + `split_by_bar_range` from `scripts/diagnostics/triple_barrier_experiment.py`) and the symbol roster (BTC/ETH/BNB/ADA/XRP row-identical; SOL offset −1 absorbed by any `forward_bars ≥ 3` embargo; AVAX excluded — offset too large). Holdout boundary = `bar 10315` (2025-04-26), embargo scaled per the label's forward window.
- **Exclude `volume_ratio`** (and screen the momentum/stochastic family) from the meta-model feature set unless the Phase 2 label provably does not share its tautology.
- **Exclude `blended_confidence` and `metadata["indicators"]`** from the V1 feature set (§9.1–§9.2) unless re-approved with a normalized cross-strategy schema and label-independence evidence.
- V1 = entered trades only; no counterfactual; kill criteria (§6) gate Phase 7; sample feasibility is a Gate 0 (§5) matter, not a Phase 6 matter.
- This document is the scope agreement; Phase 2 (label spec) and implementation do not begin until both this contract AND a label spec are approved.

---

## 11. Revised Roadmap — Gate 0 precedes instrumentation

The V1 execution sequence:

```text
Gate 0 — sample-size feasibility                                    §5
   ├── DESIGN  — existing-artifact audit (read-only)                §5.4
   └── EVIDENCE — disposable feasibility backtest
         (current HEAD + full pre-holdout range, 1 run)            §5.5
    ↓
Contract approval, including Gate 0 evidence                       §12
    ↓
Minimal entry-anchor tracker instrumentation
    (entry_bar_index, opened_at — §8a, only after Gate 0)
    ↓
REPRESENTATIVE V1 dataset backtest (current config lineage)
    — authoritative dataset-generation run; NOT the Gate 0 run     §12.3
    ↓
Phase 2 — label specification [COMPLETE 2026-08-13, §8c]             §8c
    ↓
Phase 3 — entered-trade dataset construction (entered-trades-only, §4)
    ↓
Dedicated dataset / leakage audit
    ↓
Phase 4 — meta-model implementation
    ↓
Phase 5 — calibration / baseline comparison  [NOT ENTERED — gated on Phase 6 → NO_SKILL (§6.3)]
    ↓
Phase 6 — walk-forward validation [COMPLETE 2026-08-15 — NO_SKILL, track stopped (§6.3)]                                 §6
    ↓   ├── insufficient sample → STOP / INSUFFICIENT_SAMPLE (§6.1)
    |   ├── no separation       → STOP / NO_SKILL (§6.1) ← TAKEN 2026-08-15 (Phase 6A)
    |   └── marginal            → STOP / INCONCLUSIVE (§6.1), approval required
    ↓   └── sufficient separation
Phase 7 — economic backtest (downstream of all gates)  [NOT ENTERED — gated on Phase 6 → NO_SKILL (§6.3)]
```

Constraints on this sequence:

- **Gate 0 must occur before production instrumentation.** No `portfolio/tracker.py` export change, no feature persistence, no representative backtest, and no Phase 2 work begins until Gate 0 evidence is accepted (§5.6). The Gate 0 EVIDENCE backtest (§5.5) is the **one exception** — it is a disposable, already-executed run with **no** instrumentation.
- **Gate 0 feasibility backtest ≠ representative V1 dataset backtest (§12.3).** The former is disposable evidence (§5.5, already executed, 770 trades, no entry anchor). The latter is the authoritative closed-trade artifact produced **after** instrumentation and approval — it alone carries `entry_bar_index`/`opened_at` and is the dataset source. Do not confuse the two runs.
- **Phase 7 is downstream of:** Gate 0 → contract approval → label approval → dataset validation → model validation → Phase 6 walk-forward separation.
- **No economic backtest is permitted simply because a model can be trained.** A model that passes Phase 6 but has no track record over sufficient entered trades does not by itself unlock Phase 7.

---

## 12. Approval

Contract status: **DRAFT** — not approved, uncommitted. Approval is a two-step decision: (1) acceptance of this contract as the V1 scope agreement, and (2) acceptance of the **Gate 0 evidence record (§5.4 DESIGN + §5.5 EVIDENCE)** as sufficient basis to proceed to instrumentation. Neither has occurred.

### 12.1 Gate 0 ordering (design)

Gate 0 runs before: tracker instrumentation, feature persistence, the representative backtest, Phase 2, dataset construction, model implementation, and training. Recorded in §5, §11.

### 12.2 Gate 0 DESIGN vs. Gate 0 EVIDENCE

Two distinct artifacts, kept separate throughout:

- **Gate 0 DESIGN** (§5.4) — the read-only existing-artifact audit. Established that **no current-config full-range report existed**, which is why the feasibility run was required.
- **Gate 0 EVIDENCE** (§5.5) — the executed disposable backtest. Records exact HEAD `ee15d5b89f6e8774e3f29b607e2d6286f068f8fe`, config SHA-256 `2ded8ae03cd80edd8648e90aaffb869cf92c9fa1421ecabd478308fe53a491c4`, invocation, scope, runtime, and the 770-trade population.

### 12.3 Two-backtest distinction

```text
Gate 0 feasibility backtest (executed 2026-08-10, §5.5)
    = disposable evidence-generation run (770 trades, no entry anchor,
      no instrumentation, no label, no model). Its only purpose: measure
      current-config entered-trade volume and distribution.

≠

Representative V1 dataset backtest (NOT run)
    = authoritative dataset-generation run AFTER instrumentation and
      approval. Carries entry_bar_index / opened_at; feeds Phase 2+
      dataset construction.
```

Both runs use the same current HEAD + `config/default.json`. The Gate 0 run's report must never be used as the V1 dataset. Tracker instrumentation (§8a) remains NOT RUN and is a separate approval decision.

### 12.4 V1 track closure — CLOSED 2026-08-15, disposition `NO_SKILL`

**The V1 meta-model track is CLOSED as of 2026-08-15, disposition `NO_SKILL`.** Phase 6A (walk-forward validation, §6.3) evaluated the frozen Phase 4 baseline meta-model on the corrected Phase 3 dataset and found it did **not** demonstrate repeatable out-of-sample discrimination across chronological market periods: mean fold AUC **0.506** (median 0.498, SD 0.083), **two of four folds ranking inversely**, every fold's 95% CI containing 0.50, and mean accuracy (0.510) below Baseline A (0.633) and Baseline B (0.596). Per §6.1/§6.2 the `NO_SKILL` disposition stops the track: **Phase 5 (calibration) and Phase 7 (economic backtest) are NOT ENTERED** (§11), and nothing in this contract authorizes resuming the track from this state.

Any future ML meta-model work should be a **new, separately-scoped effort** — potentially informed by this V1 attempt's record and artifacts (this contract, the Phase 2 label spec, and `reports/ml_meta_model/`), but **not a continuation** of it — governed by its own fresh contract and gates. This closure statement does not design or scope that effort.
