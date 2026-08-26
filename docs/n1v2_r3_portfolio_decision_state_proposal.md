# R3 Step 1 — `PortfolioDecisionState` Contract Proposal

> **Status:** DESIGN PROPOSAL for project-owner review. **Not approved for implementation.** This document proposes a contract; it wires nothing, changes no runtime code, and does not begin R1 (coordinator extraction). It is the input artifact the roadmap requires R1's coordinators to operate against.
>
> **Sole state source:** `docs/n1v2_portfolio_state_map.md` (commit `44e174b`, derived at `d23a478`). All of its claims were spot-checked against current HEAD `11e38a5` before being relied on here — see §0 and Appendix A.
>
> **Conventions:** all money/percentage quantities are `Decimal`; all datetimes are UTC-aware; "RS/WS/EO" refer to the map's Part 4.2 classification (Read-shared / Write-shared / Exclusively-owned).

---

## 0. Verification basis (spot-check at HEAD `11e38a5`)

HEAD is two commits past the map's base `d23a478`, and **both intervening commits (`44e174b`, `11e38a5`) touch only this documentation**. Production code is byte-identical to the map's derivation base. Spot-check results:

- **Verified exact** (structure + line numbers): PortfolioTracker's 14 domain fields (`portfolio/tracker.py:48-69`) and lock discipline (e.g. `open_position` :110, `snapshot` :522); `peak_equity` property :82-84; snapshot per-symbol/pooled stats :549-576; exposure computation :538-547; CircuitBreaker fields :27-30, locked interior mutators (:38, :61, :94, :112), unlocked `sync_peak_equity` :66-78 ("callers must hold `self._lock`") and unlocked `_reset_daily_counters` :120-149; `_check_all` :154-230; RiskManager CB check at `risk/manager.py:49` and exposure/open-position gates :67/:89/:112-113; KellySizer statelessness (`risk/sizing.py`: only `_config`, blend :51-84, `_kelly_size` reads only `AccountSnapshot`); BotEngine's 23 EO fields (`core/bot_engine.py:244-287`); backtest symbols from config :694; per-tick loop :802-803; per-bar sequence :825-859 → :861-862 → :863-883 → :894; tick-end snapshot :897-898; force-close snapshot :939; CB external writes :1162-1165 and :1172-1175; sequential signal loop :1272-1275; position-open guard :1397; replacement close :1408; `_on_position_closed` :1713-1723; replacement veto fill-bar basis :2036-2046; `EventBus.publish` handler semantics (`infrastructure/events.py:170-208`).
- **Three citations in the map are mis-transcribed but structurally correct** (mechanism verifies; only the number is wrong). Listed in Appendix A; not corrected in the map (out of scope for this task).
- The known Part 2.1 `:124`→`:114` citation nit was re-confirmed (`api/routes/performance.py:114` is the private `_positions` read) and deliberately left untouched.
- **One observation the postdates-map work made load-bearing:** `EventBus.publish` invokes handlers concurrently via `asyncio.gather` but awaits them inline inside the publisher's coroutine (no fire-and-forget tasks). Combined with the LIVE-mode order-poll task and the tracker reconciliation task, this means multiple asyncio tasks can legitimately touch shared state — the per-component locks are structural, not decorative. See §4.

No claim in the map was found stale in substance. No ordering dependency conflicts with another (§3 handles all seven without contradiction), so no hard stop was triggered.

---

## 1. Problem statement

Today the decision-relevant portfolio state lives as 41 attributes across five classes with three different sharing disciplines (EO / RS / WS), one contingent-safety gap (map §4.3: the four WS `CircuitBreaker` fields are mutated under two different lock disciplines and are safe only because no second concurrent writer exists yet), and seven implicit ordering/timing dependencies that any refactor must reproduce exactly.

R1 will split `BotEngine` into coordinators. Coordinators need **one explicit, well-owned decision-state surface** so that:

1. Every cross-component read goes through a named, typed field instead of a private attribute or an ad-hoc accessor chain.
2. The four WS fields have exactly **one** mutation discipline (structural, not contingent).
3. The seven ordering dependencies are stated as contract obligations rather than tribal knowledge.

## 2. Design principles (derived from the map)

- **P1 — EO stays put.** The 25 exclusively-owned attrs stay owned by their current classes unless there is a specific reason (none was found; see §3.3 for three *flagged* engine fields that R1 may regroup later).
- **P2 — RS becomes an explicit read surface, not relocation.** The 12 RS tracker attrs keep `PortfolioTracker` as sole writer; they surface through typed read-only projections.
- **P3 — WS gets one lock discipline and named commands.** The four CB fields remain CB-owned; every external write becomes a public, internally-locked command. BotEngine stops touching CB privates entirely.
- **P4 — Snapshots are values.** Decision consumers receive immutable snapshots; mutation happens only through owner methods that return fresh projections. Readers never lock.
- **P5 — Behavior-preserving default.** The contract reproduces today's sequencing exactly (§3). Anything that would change trading outcomes is an Open Question, not a silent choice.

---

## 3. Proposed shape

### 3.1 Type sketch (illustrative, not final code)

```python
@dataclass(frozen=True)
class SizingStats:
    """Derived sizing inputs over the R-history accumulators."""
    scope: Literal["pooled", "per_symbol"]
    symbol: str | None          # set iff scope == "per_symbol"
    win_count: int
    loss_count: int
    avg_win: Decimal            # mean positive R
    avg_loss: Decimal           # mean |non-positive R|
    expectancy: Decimal


@dataclass(frozen=True)
class CircuitBreakerProjection:
    """Read-only view of the four WS fields at a point in time."""
    peak_equity: Decimal | None
    consecutive_losses: int
    daily_loss_usdt: Decimal
    last_reset_date: datetime | None   # UTC-aware


@dataclass(frozen=True)
class PortfolioDecisionState:
    account: AccountSnapshot                  # existing infrastructure type
    peak_equity: Decimal                      # tracker all-time peak
    sizing_pooled: SizingStats                # pooled Kelly stats
    total_fees_paid: Decimal
    breaker: CircuitBreakerProjection
    as_of: datetime                           # UTC-aware decision provenance:
                                              #   BACKTEST -> current bar's timestamp
                                              #   PAPER/LIVE -> wall-clock processing time
    # Per-symbol views are requested explicitly, see 3.2:
    #   state.sizing_for(symbol) -> SizingStats  (per_symbol scope)
    #   state.positions()        -> tuple[Position, ...]  (backed by the approved
    #                                public tracker getter, see §3.2 row 1)
```

Notes:

- `AccountSnapshot` already carries what RS #1–#3 feed to consumers (positions count/tuple, cash, realized PnL, equity, exposure-by-symbol, total exposure, open-position count) — it is reused, not duplicated.
- Raw histories (`_r_history`, `_r_history_by_symbol`, `_closed_trades`) stay in the tracker behind their existing copy-returning accessors (`get_r_history()`, `get_closed_trades()`); report/export consumers keep calling those directly. They are *not* copied into every snapshot (O(n) per bar for zero decision value).
- `sizing_for(symbol)` is derived from the same locked snapshot operation that produces `account` (tracker `snapshot(symbol)` already computes exactly these stats, `tracker.py:549-564`). Under the resolved layered shape it stays a derived accessor on the contract surface rather than duplicating per-symbol stats into every pooled snapshot.

### 3.2 Field mapping — all 41 catalogued attributes

| Map # | Field (owner, class.) | Fate in contract |
|---|---|---|
| 1 | `_positions` (Tracker, RS) | Wrapped — `AccountSnapshot.positions` / open-count / exposure; plus an approved public positions getter on the tracker (in scope for this contract — fixes the `performance.py:114` private read and backs `state.positions()`). Tracker remains sole writer. |
| 2 | `_cash` (Tracker, RS) | Wrapped — `AccountSnapshot.cash`. |
| 3 | `_realized_pnl` (Tracker, RS) | Wrapped — `AccountSnapshot.total_realized_pnl`. |
| 4 | `_peak_equity` (Tracker, RS) | Field — `PortfolioDecisionState.peak_equity` (existing property promoted onto the contract). |
| 5 | `_r_history` (Tracker, RS) | Consolidated — source for `SizingStats(pooled)`; raw list stays behind `get_r_history()` for reports. |
| 6 | `_r_history_by_symbol` (Tracker, RS) | Consolidated — source for `SizingStats(per_symbol)` via `sizing_for(symbol)`; preserves dep §5.5 timing (see §3). |
| 7–10 | `_win_count/_loss_count/_total_win_r/_total_loss_r` (Tracker, RS) | Consolidated — consumed only as derived stats inside `SizingStats` (win/loss counts, avg win/loss, expectancy). Raw accumulators become private implementation detail of the tracker. |
| 11 | `_closed_trades` (Tracker, RS) | Not carried per-snapshot — stays behind `get_closed_trades()` (report/export only, never a decision input). |
| 12 | `_total_fees_paid` (Tracker, RS) | Field — `total_fees_paid` (report-facing; cheap scalar). |
| 13 | `_last_reconciliation` (Tracker, EO) | Stays put (recon-loop internal). |
| 14 | `_trailing_watermarks` (Tracker, EO) | Stays put (trailing-stop internals, tracker-locked). |
| 15–18 | CB `_peak_equity/_consecutive_losses/_daily_loss_usdt/_last_reset_date` (CB, WS) | Owned by `CircuitBreaker`, surfaced read-only as `CircuitBreakerProjection`; **all writes via locked public commands** (§3.3 model below). |
| 19+ | 23 × `BotEngine.*` state attrs (EO) | Stay put in `BotEngine` (or its R1 successor coordinators). Three flagged for R1 attention: `_current_bar_timestamp`, `_current_per_symbol_bar_index`, `_backtest_fill_bar_by_symbol` participate in decision logic; the contract **reserves `FillBarRegistry`** as their future home and pins the dependency-#7 obligation on them (see §3.4). Flagged only, not moved by this contract. |

**Reconciliation:** 41 catalogued = **25 stay put** (23 BotEngine EO + tracker #13/#14) + **16 absorbed by the contract surface** (12 RS wrapped/consolidated into 5 top-level PDS fields + 4 WS projected behind 1 field). Top-level `PortfolioDecisionState` field count: **7** (`account`, `peak_equity`, `sizing_pooled`, `total_fees_paid`, `breaker`, `as_of`).

### 3.3 Ownership & mutation model

**Writers — exactly one per field family:**

| State family | Sole writer | Mechanism |
|---|---|---|
| Ledger + projections (RS #1–12) | `PortfolioTracker` | Existing public async methods, each under `self._lock`; each returns immutable projections. |
| Breaker quartet (WS #15–18) | `CircuitBreaker` | Public commands, each acquiring `self._lock` internally: `check()`, `record_win()`, `record_loss()`, `sync_peak_equity()` (**made locking**), `reset_daily_counters()` (**promoted from private to public, made locking**, renamed e.g. `reset_daily_state()`). |
| Engine-private timing/lifecycle (EO 19+) | `BotEngine` / successor coordinator | Unshared; no contract surface. |

**Constructor:** the composition root (`core/factory.py`) constructs tracker, breaker, and engine exactly as today; `PortfolioDecisionState` instances are not long-lived components — they are **values produced by tracker/CB calls** at defined decision points (below). Nobody "holds" a mutable PDS.

**Readers:** `RiskManager` (receives `AccountSnapshot` + `CircuitBreakerResult` as parameters — unchanged), sizers (receive `AccountSnapshot` — unchanged), coordinators (consume PDS values), reports/API (copy-returning accessors).

**Decision points where PDS values are produced** (reproduces current call order exactly):

```
Per bar/pair (coordinator-owned sequence — see §3):
  1. cb.reset_daily_state(current_time=bar_ts, reset_peak=(mode == BACKTEST))   # was bot_engine.py:1162-1165
  2. if mode != BACKTEST: cb.sync_peak_equity(tracker.peak_equity)              # was :1172-1175, now under lock
  3. pds      = tracker.snapshot()            # ledger projection               # was :1179
  4. cb_result = cb.check(pds.account, current_time=bar_ts)                     # was :1180
Per signal:
  5. per_symbol_pds = tracker.snapshot(signal.symbol)                           # was :1372
  6. size = risk_manager.size_position(signal, per_symbol_pds.account, decision)
```

**How this resolves the §4.3 contingent gap:** after this contract, there is **no unlocked write path into any CB field**. The two external entry points that today bypass `self._lock` (`sync_peak_equity`, direct `_reset_daily_counters`) become locked public commands; the "callers must hold the lock" docstring obligation disappears because callers cannot forget it. A future second writer (kill switch, API-triggered manual close, management endpoint) is safe by construction: it can only mutate through the same locked commands. This converts §4.3's *contingent* safety into *structural* safety rather than papering over it.

### 3.4 Reserved: `FillBarRegistry` (OQ-8 resolution — name only, no design)

The contract reserves the name **`FillBarRegistry`** as the future home for the three flagged engine fields (`_current_bar_timestamp`, `_current_per_symbol_bar_index`, `_backtest_fill_bar_by_symbol`). The name describes what the grouping actually is — fill-bar tracking for the replacement veto — and follows the codebase's existing `*Registry` naming convention (`IdempotencyRegistry`, `execution/idempotency.py:28`) rather than inventing new terminology; it also avoids colliding in spirit with R6's already-reserved `MarketTime` NewType. All three fields are set by the same driving loop at defined points in the tick and consumed by the same decision logic (risk evaluation's `current_time`; the signal-replacement veto), so one ownership boundary is coherent — R1 will place them there or justify a split.

**This document does not design `FillBarRegistry`.** No API, methods, mutability policy, or type shape is proposed here; that is R1's work under review.

**Pinned contract obligation (must survive wherever these fields land):** the signal-replacement min-holding veto counts bars held from the **FILL bar**, never the SIGNAL bar (`bot_engine.py:2036-2046`; `Position.entry_bar_index` records the SIGNAL bar for ML-leakage safety). Any future refactor that moves, renames, or re-derives these fields must preserve this anchoring exactly and must carry this written obligation with them — it may no longer rely on institutional memory. This class of implicit invariant has already caused two real bugs in this project's history; it stays pinned in writing here so R1 cannot lose it.

---

## 4. Concurrency / threading model (explicit statement)

- **Execution model:** single asyncio event loop, cooperative concurrency. No threads or processes in the trading path.
- **Task census (current reality, all modes):** BACKTEST runs effectively one logical driver; PAPER/LIVE have ≥3 concurrent tasks — the main bar-processing loop, the tracker's reconciliation task (`_recon_task`), and the live executor's order-poll task (which can publish `EVENT_ORDER_FILLED`, handled by `BotEngine._on_order_filled`, which opens positions through the tracker). Additionally `EventBus.publish` runs multiple handlers of one event **concurrently** via `asyncio.gather` (`infrastructure/events.py:193-196`).
- **Therefore:** "single-writer-per-tick" describes the *decision* pipeline (exactly one coroutine drives signal evaluation and order submission), but it is **not** a sufficient safety argument for shared state, because non-decision tasks exist. The contract mandates: **every mutation of shared state occurs inside the owning component's `asyncio.Lock`; every cross-component read receives an immutable value.** Locks protect against task interleaving; immutability protects readers from torn views.
- **Single-discipline rule:** no component may expose a mutator whose correctness depends on the caller holding a lock (this codifies the §4.3 lesson).
- Event-handler writes (the H-10 late-fill path) are legitimate under this model precisely because they go through tracker locked methods; the contract adds no new event-driven write paths.

---

## 5. Preservation of the seven ordering/timing dependencies (map §5)

| # | Dependency | How the contract preserves it |
|---|---|---|
| 1 | Backtest symbol iteration order = config order (`bot_engine.py:694`, `:802-803`) | Iteration order is a property of the driving coordinator, not of state. `PortfolioDecisionState` is order-free (it is a value, not a collection over symbols). Contract obligation: the coordinator iterates `config.strategy.symbols` in listed order; the state object never reorders or batches. |
| 2 | First-come-first-served exposure budget per timestamp (`risk/manager.py:67, :89`) | Preserved by construction: each symbol's risk evaluation consumes a freshly produced PDS value that reflects all prior commits in the same tick (sequential evaluate → approve → open). The FCFS bias is explicitly retained as decided semantics (§6, OQ-4): atomic per-tick exposure reservation is rejected for this contract because it would change trade sequences and invalidate the R0 baseline. |
| 3 | Exactly one snapshot per timestamp after all pairs, plus one after force-close (`:897-898`, `:939`) | Codified as named snapshot points in the coordinator protocol: `TICK_END_SNAPSHOT` (after all pairs at the timestamp) and `TERMINAL_SNAPSHOT` (after force-close). The contract defines these as the only places equity-curve samples are taken. |
| 4 | Per-bar order: fills → exits → trailing/update_prices → signals (`:825-859` → `:861-862` → `:863-883` → `:894`) | Mandated as the coordinator's fixed pipeline stage order in this document. Exit-before-entry is declared load-bearing (replacement-vs-new-open depends on it); the contract forbids reordering stages without a design review. State plays no role in ordering — this is a sequencing obligation the state contract records so R1 cannot lose it. |
| 5 | Per-symbol Kelly snapshot immediately before sizing, after any same-tick earlier closes (`:1372`, sequential loop `:1272`) | Preserved literally: step 5 in §3.3 produces `sizing_for(symbol)` from `tracker.snapshot(signal.symbol)` at the same position in the sequence (after prior signals' closes have committed). The per-symbol scope flag on `SizingStats` makes the pooled-vs-per-symbol distinction explicit instead of implicit in which snapshot overload was called. |
| 6 | Mode-dependent daily peak reset (`:1162-1165` vs `:1172-1175`) | Encoded as the explicit `reset_peak=(mode == TradingMode.BACKTEST)` parameter on the (now public, locked) daily-reset command, invoked in the same position (step 1–2 in §3.3). The mode policy stays caller-supplied so `CircuitBreaker` remains mode-blind (decided, §6 OQ-5). |
| 7 | Replacement min-holding counted from FILL bar, not SIGNAL bar (`:2036-2046`) | No change: `_backtest_fill_bar_by_symbol` and `_current_per_symbol_bar_index` remain engine-EO (P1) and keep feeding `_signal_qualifies_for_replacement`. `Position.entry_bar_index` keeps recording the SIGNAL bar (ML-leakage safety). The invariant — veto anchored to fill bar — is **pinned as a written contract obligation** (§3.4) that must survive wherever R1 places these fields. |

**Conflict check:** none of the seven conflicts with another under this design (all seven reduce to "sequential coordinator + snapshot at named points + explicit CB commands"). No stop-condition triggered.

---

## 6. Resolved Decisions (owner review — all 8 closed)

The owner reviewed and decided every Open Question from the original draft. Decisions are final for this document; they are recorded here compactly with rationale, not re-argued.

**OQ-1 — CLOSED: snapshots-per-decision-point.** `PortfolioDecisionState` values are immutable snapshots produced at defined decision points; no mutable shared state object. Rationale: eliminates shared-mutable reasoning and reader locking entirely (P4), and avoids creating a second lock discipline adjacent to the gap the map's §4.3 warns about.

**OQ-2 — CLOSED: frozen dataclass.** Not Pydantic. Rationale: hot-path construction, producers are typed internal components, and validation already happened at boundaries — matching the existing frozen `MLPrediction` pattern.

**OQ-3 — CLOSED: layered composition.** `PDS` composes `AccountSnapshot` + `SizingStats` + `CircuitBreakerProjection` rather than a flat scalar list. Rationale: layers map 1:1 to owners, which is what makes P2/P3 ownership enforcement possible.

**OQ-4 — CLOSED: preserve sequential FCFS as-is.** Sequential first-come-first-served exposure allocation is retained exactly as today. Atomic per-tick exposure reservation is **explicitly rejected for this contract**: it would change trade sequences and invalidate the R0 behavioral baseline.
*Constraint on future work:* this decision is final for R3/R1 — fairness in exposure allocation may never be bundled into architecture/refactor work. If it is worth pursuing later, it lives only in a separate, explicitly-scoped Pillar II (Profitability) investigation with its own significance testing against baseline.

**OQ-5 — CLOSED: caller-supplied mode flag.** `CircuitBreaker` stays mode-blind; the coordinator passes `reset_peak=` explicitly on the daily-reset command. Rationale: consistent with `RiskManager`/sizers being stateless-by-DI risk primitives.

**OQ-6 — CLOSED: approved.** The public positions getter on the tracker is approved and is an in-scope element of this contract (§3.2 row 1). It fixes the `performance.py:114` private read (`SLF001`) and backs `state.positions()`.

**OQ-7 — CLOSED: include `as_of`.** Promoted to a real, non-optional field on `PortfolioDecisionState` (UTC-aware): bar timestamp in BACKTEST per Invariant 3, wall-clock processing time in PAPER/LIVE. Field-count reconciliation updated accordingly (§3.2: 7 top-level fields).

**OQ-8 — CLOSED: name reserved, not designed.** The placeholder name **`FillBarRegistry`** is reserved for the three flagged engine fields; its API/type shape is deliberately not designed here. See §3.4.
*Constraint on future work:* dependency #7 (replacement veto anchored to the FILL bar, never the SIGNAL bar) is **pinned as a written contract obligation** in §3.4 that must travel with those fields wherever R1 places them — it may no longer live only in institutional memory, since this exact class of implicit invariant has already caused two real bugs in this project.

---

## 7. Not in this document

Step 1 explicitly excludes:

- **No runtime wiring** — nothing imports or constructs anything proposed here.
- **No `BotEngine` changes** — including no movement of the 23 EO fields and no change to the CB call sites as they exist today.
- **No R1 coordinator extraction** — neither plan nor ordering; R1 is a separate, later effort that will consume this contract.
- **No production-code edits of any kind** (this includes not fixing the known `performance.py` `:124`→`:114` citation nit in the state map).
- **No config schema changes** — the resolved decisions (§6) imply none: FCFS is preserved (OQ-4) and the mode flag is caller-supplied (OQ-5).
- **No changes to ML/training, notifier, or strategy-layer surfaces** — they are outside the state map's scope.
- **No performance engineering** — allocation costs of snapshot-per-decision-point are acknowledged (§6 OQ-1) but not benchmarked here.

---

## Appendix A — Spot-check log (map vs HEAD `11e38a5`)

Code byte-identical to the map's base `d23a478` (intervening commits are docs-only). Findings:

**Confirmed exact (sample):** `tracker.py:48-69` init block quoted verbatim in map matches source; `circuit_breaker.py:66-78` `sync_peak_equity` unlocked with hold-lock docstring; `circuit_breaker.py:120-149` `_reset_daily_counters` takes no lock; `bot_engine.py:1162-1165` external daily-reset call incl. `reset_peak_equity=self._mode == TradingMode.BACKTEST`; `bot_engine.py:1172-1175` live/paper-only peak sync; `bot_engine.py:1713-1723` `_on_position_closed` record_win/record_loss pair; `bot_engine.py:2036-2046` fill-bar-based min-holding veto; per-bar stage order `:825/:861/:863/:894`; tick-end/terminal snapshots `:897-898`/`:939`.

**Mis-transcribed in the map (mechanism verified correct at neighboring lines; map not edited per task constraints):**

| Map citation | Actual at HEAD | Note |
|---|---|---|
| `size_position` dispatch `bot_engine.py:1353` (§2.3, §5 item 5) | `:1373` | Map itself places `snapshot(signal.symbol)` at `:1372` — the true immediate predecessor of the sizing call, consistent with its own narrative. |
| `compute_stops` call `bot_engine.py:1330` (§2.3) | `:1341` | `:1330` lands inside `_submit_order_with_retry`'s retry loop. Order-of-operations claim (stops before evaluate) verified correct at `:1341`→`:1342`. |
| `_evaluate_exits` close_position `bot_engine.py:1642` (§3.2 chain 1) | `:1632` | Close call verified in `_evaluate_exits`' helper; `:1640-1641` is the C-02 paper-mode trade recorder immediately after. |

None of these affect the classification table (Part 4), the write-shared analysis (§4.3), or any of the seven dependencies (Part 5) relied on above.

**Additional verification performed beyond the map:** `EventBus.publish` handler concurrency semantics (`infrastructure/events.py:181-196` — gather, awaited inline, exceptions swallowed per handler); `close_position` publishes `EVENT_POSITION_CLOSED` outside its lock with a pre-taken snapshot (`tracker.py:354-364`, deadlock-avoidance comment) — both folded into the §4 concurrency statement.
