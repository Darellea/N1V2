# N1V2 Portfolio/Decision State Map — R3 Step 0 (Inspect)

> **Status:** input artifact for the future R3 `PortfolioDecisionState` design decision. **Catalog-only — no design, no ownership proposal, no extraction order.** This document re-derives every claim directly from current HEAD (`d23a478`, main branch) — it does **not** copy the architecture map (`docs/n1v2_architecture_map.md`, dated 2026-08-15 at HEAD `21b946f`), which predates commits `87740a7`, `079da0d`, `d861e4e`/`9a8b010`, `d5ad665`/`eb3c897`, `e43c61b`, `426c6d7`, `d23a478`. Cross-references to that map are shown as `[map §N]`; where the map's claims could not be re-verified at HEAD they are corrected inline.
>
> **Scope:** literal state distributed across `PortfolioTracker`, `RiskManager`, `KellySizer` (+ sibling sizers), `CircuitBreaker`, and `BotEngine`, plus the symbol/order/timing dependencies a future shared-state design must reproduce. Read-only; no production file is changed.

---

## 0. Evidence conventions

- Citations use `file.py:line`, exact at HEAD `d23a478`; tags **ACTIVE** (feeds a trading outcome) vs **INERT** (dead/diagnostic/derived-only).
- "Owned by" = the class whose method mutates the attribute. Cross-component reads/writes are the coupling evidence for R3.

### HEAD re-verification notes (map vs current code)

- Every line number in the map's §10/§12 has shifted. Re-cited literally below.
- **The map's `backtest/engine.py` (`BacktestEngine`) no longer exists at HEAD.** `backtest/` contains only `data_manifest.py`, `metrics.py`, `regime_report.py`, `report.py`, `__init__.py`. The wrapper that read/wrote `BotEngine._config/_shutdown_event/_running/_watchdog` exists only in the stale `.kilo/worktrees/guiltless-syrup` clone. At HEAD the backtest path is `BotEngine._backtest_loop()` directly (`bot_engine.py:672-977`) then `backtest/report.py` generation (`:956-960`). **No component at HEAD reads or writes `BotEngine`'s private trading state.**
- §12.2 blend now spans `sizing.py:51-84`; `_kelly_size` at `:86-167`. Circuit-breaker `_check_all` now at `circuit_breaker.py:154-230` (map cites `:171-223`).

---

## Part 1 — The five components' own state

### 1.1 `PortfolioTracker` — `portfolio/tracker.py:31`

Injected deps: `_config` (:44), `_event_bus` (:45), `_client` (:46). Lifecycle: `_lock` (:73), `_recon_task` (:74), `_running` (:75).

`__init__` core (quoted, `tracker.py:48-69`):

```python
self._positions: dict[str, Position] = {}
self._cash: Decimal = Decimal(str(config.portfolio.initial_cash))
self._realized_pnl: Decimal = Decimal("0")
self._peak_equity: Decimal = Decimal(str(config.portfolio.initial_cash))
self._last_reconciliation: datetime = datetime.now(UTC)
# R-multiple tracking for expectancy
self._r_history: list[Decimal] = []
self._r_history_by_symbol: dict[str, list[Decimal]] = {}
self._win_count: int = 0
self._loss_count: int = 0
self._total_win_r: Decimal = Decimal("0")
self._total_loss_r: Decimal = Decimal("0")
self._closed_trades: list[dict] = []
self._trailing_watermarks: dict[str, Decimal] = {}
self._total_fees_paid: Decimal = Decimal("0")
```
| Field | Type | Init | ACTIVE/INERT | Only mutator |
|---|---|---|---|---|
| `_positions` | `dict[str, Position]` | :48 | ACTIVE | `PortfolioTracker` |
| `_cash` | `Decimal` | :49 | ACTIVE | `PortfolioTracker` |
| `_realized_pnl` | `Decimal` | :50 | ACTIVE | `PortfolioTracker` |
| `_peak_equity` | `Decimal` | :51 | ACTIVE | `PortfolioTracker` |
| `_last_reconciliation` | `datetime` | :52 | INERT (live reconcile loop only) | `PortfolioTracker` |
| `_r_history` | `list[Decimal]` | :55 | ACTIVE (expectancy) | `PortfolioTracker` |
| `_r_history_by_symbol` | `dict[str, list[Decimal]]` | :56 | ACTIVE (per-symbol Kelly) | `PortfolioTracker` |
| `_win_count` | `int` | :57 | ACTIVE | `PortfolioTracker` |
| `_loss_count` | `int` | :58 | ACTIVE | `PortfolioTracker` |
| `_total_win_r` | `Decimal` | :59 | ACTIVE | `PortfolioTracker` |
| `_total_loss_r` | `Decimal` | :60 | ACTIVE | `PortfolioTracker` |
| `_closed_trades` | `list[dict]` | :63 | ACTIVE (report/export) | `PortfolioTracker` |
| `_trailing_watermarks` | `dict[str, Decimal]` | :66 | ACTIVE (trailing stops) | `PortfolioTracker` |
| `_total_fees_paid` | `Decimal` | :69 | ACTIVE | `PortfolioTracker` |

Mutating sites inside the owner: `_positions` `:116/:174-175/:253/:425/:497/:381`; `_cash` `:140/:146/:289/:291/:382`; `_realized_pnl` `:283/:383`; `_r_history` `:307/:386`; `_r_history_by_symbol` `:308/:387`; `_win_count`/`_loss_count` `:310/:314/:388-389`; `_total_win_r`/`_total_loss_r` `:311/:315/:390-391`; `_closed_trades` `:318/:392`; `_trailing_watermarks` `:459/:468/:513/:393`; `_total_fees_paid` `:127/:292/:394`; `_peak_equity` `:209/:384`; `_last_reconciliation` `:385/:638`.

### 1.2 `CircuitBreaker` — `risk/circuit_breaker.py:13`

```python
def __init__(self, config: N1V2Config) -> None:    # :22
    self._config = config                           # :23
    self._lock = asyncio.Lock()                     # :24
    self._peak_equity: Decimal | None = None        # :27
    self._consecutive_losses: int = 0               # :28
    self._daily_loss_usdt: Decimal = Decimal("0")   # :29
    self._last_reset_date: datetime | None = None   # :30
```

| Field | Init | ACTIVE/INERT | Mutators |
|---|---|---|---|
| `_peak_equity` | :27 | ACTIVE | **CB** `_update_peak_equity` :150-152 (via `check`/`record_loss`/`record_win`) **and BotEngine** `sync_peak_equity` `bot_engine.py:1173` + `_reset_daily_counters(reset_peak_equity=True)` `:1162-1164` |
| `_consecutive_losses` | :28 | ACTIVE | CB :40/:67/:76/:145; external trigger via `BotEngine._process_bars:1162-1164` |
| `_daily_loss_usdt` | :29 | ACTIVE | CB :41/:66/:91/:144; external trigger via `BotEngine._process_bars:1162-1164` |
| `_last_reset_date` | :30 | ACTIVE | CB :42/:92/:148; external trigger via `BotEngine._process_bars:1162-1164` |

### 1.3 `RiskManager` — `risk/manager.py:20`

All four instance fields are injected singletons; **stateless (contract-frozen)**:

```python
self._sizer = sizer                       # :35
self._stop_calculator = stop_calculator   # :36
self._circuit_breaker = circuit_breaker   # :37
self._config = config                     # :38
```

No domain state held. Reads `AccountSnapshot` fields and `CircuitBreakerResult`; never mutates another component's domain state (Part 3).

### 1.4 Sizers — `risk/sizing.py`

- `BasePositionSizer.__init__` :17-18 sets only `self._config`.
- `KellySizer` (:31), `FixedFractionalSizer` (:170), `VolatilityAdjustedSizer` (:246) add **no** instance state — stateless between `calculate()` calls.
- Wired via `core/factory.py:174/_build_sizer` (dispatch on `config.risk.sizing_algorithm`, shipped default **kelly**).

### 1.5 `BotEngine` — `core/bot_engine.py:194`

Injected deps (`__init__` :202-240): `_mode, _config, _event_bus, _strategies, _risk_manager, _executor, _signal_combiner, _ml_confidence_filter, _ml_predictor, _data_loader, _data_cache, _live_feed, _watchdog, _health_registry, _portfolio_tracker, _circuit_breaker, _exchange_client, _notifier`.

| Field | Init | ACTIVE/INERT |
|---|---|---|
| `_drawdown_warn_emitted` | :244 | ACTIVE (latch :1896-1921) |
| `_warmup_complete` | :245 | ACTIVE (paper gate :592-594) |
| `_last_processed_bar_ts` | :246 | ACTIVE (paper dedup :626-630) |
| `_shutdown_event` | :248 | lifecycle |
| `_running` | :249 | lifecycle |
| `_bar_poll_task` | :250 | lifecycle |
| `_current_bar_timestamp` | :251 | ACTIVE (set :795; read :1342, :1721/:1723) |
| `_current_bar_index` | :252 | INERT (set :800, read :470) |
| `_current_per_symbol_bar_index` | :253 | ACTIVE (:892; :1470/:1477; :2036-2046) |
| `_backtest_fill_bar_by_symbol` | :261 | ACTIVE (set :851-853; read :2044-2046) |
| `_bar_buffers` | :263 / :818 | ACTIVE (ATR source only :1607-1618) |
| `_diag_*` (7 counters) | :266-272 | INERT (diagnostic traces) |
| `_last_report` | :262 | INERT (optimizer/main `.last_report`) |
| `_consecutive_poll_failures` | :278 | ACTIVE (live/paper :1106-1116) |
| `_is_disconnected` | :279 | ACTIVE (latch :1079-1111) |
| `_last_daily_summary_date` | :283 | ACTIVE (paper gate :1937-1948) |
| `_today_trades` | :287 | ACTIVE (paper daily :1641/:1953/:1969-1970) |

**No component at HEAD reads or writes any `BotEngine` state field** (the stale map's `BacktestEngine` did; it is not at HEAD).

---

## Part 2 — Cross-component reads

For each field cataloged in Part 1, every read site outside the owning class. "Read" includes direct field access and reads through accessors (`get_*`, `peak_equity`, `snapshot()`-derived fields) when the external site consumes the stored value.

### 2.1 `PortfolioTracker` state read externally

| Field (owner) | Reader | Site | Note |
|---|---|---|---|
| `_positions` | `BotEngine` | `_backtest_loop`: `get_open_positions()` :867 (hold check for trailing update), :906 (force-close); `_process_signal`: :1397 (position-open guard); `_evaluate_exits`: :1544 (open position per bar); `_maybe_fire_daily_summary`: :1958 (open count) | position-open guard + exit evaluation + daily alert |
| `_positions` (direct, **not via accessor**) | `api/routes/performance.py` | `:124` (`tracker._positions` — private read, no public getter exists) | position table endpoint |
| `_cash` / `_realized_pnl` / `_positions`-derived | `BotEngine` | via `snapshot()` :1179, :1205, :1340, :1372, :1888, :1956 → `.equity/.balance/.total_realized_pnl/.total_exposure_pct` | CB check input, exposure gate input, drawdown/summary alerts |
| `_peak_equity` | `BotEngine` | via `.peak_equity` property (`tracker.py:82-84`): `bot_engine.py:1174` (CB sync), :1889 (drawdown warn), :1957 (daily summary) | all-time peak → CB / alerts |
| `_r_history` | `BotEngine` | `get_r_history()` :1967 (daily summary total trades) | alert only |
| `_r_history` | `backtest/report.py` | :188 (`self._tracker.get_r_history()`) → expectancy/return stats | **feeds report metrics only, not sizing** |
| `_r_history_by_symbol` | `BotEngine` → `KellySizer` | `_process_signal` :1372 `snapshot(signal.symbol)` → per-symbol win/loss/avg computed at `tracker.py:551-561` → KellySizer `_kelly_size` `sizing.py:96-99` | **crosses the portfolio→sizer boundary** — PER-SYMBOL Kelly fraction |
| `_win_count/_loss_count/_total_win_r/_total_loss_r` | `BotEngine` → `KellySizer` | pooled stats via `snapshot()` (`tracker.py:566-576`) consumed by `KellySizer.calculate` `sizing.py:57` and `_kelly_size` :96-99 | environment-independent but shared into sizing |
| `_closed_trades` | `backtest/report.py` | :228, :293, :489 (`get_closed_trades()`) | per-strategy / export |
| `_total_fees_paid` | `backtest/report.py` | :175 (`get_total_fees_paid()`) | report |
| `_total_fees_paid` | `BotEngine` | `bot_engine.py:520` (`get_total_fees_paid()`) in report construction | report (backtest only) |

### 2.2 `CircuitBreaker` reads

| Field | Reader | Location | Notes |
|---|---|---|---|
| `_peak_equity`, `_consecutive_losses`, `_daily_loss_usdt`, `_last_reset_date` | `RiskManager` | via `self._circuit_breaker.check(account, current_time=...)` at `risk/manager.py:49` | RiskManager consumes `CircuitBreakerResult.size_multiplier` (:191) — the only sanctioned read channel |
| `_peak_equity` (write path also a read source) | `BotEngine` | `sync_peak_equity(tracker.peak_equity)` :1173; `_reset_daily_counters` :1162 | write/latch, see Part 3 |

### 2.3 `RiskManager` / sizers — what they read

| Field (owned) | External reader | Location | Note |
|---|---|---|---|
| RiskManager `_sizer` | `BotEngine` | `size_position` call :1353 | dispatch only |
| RiskManager `_stop_calculator` | `BotEngine` | `compute_stops` call :1330 | dispatch only |
| Sizer `_config` | RiskManager | `size_position` → `_sizer.calculate` :219 | config injection |
| `AccountSnapshot` fields (NOT component-attrs but the coupling surface) | `RiskManager.evaluate` | `account.total_exposure_pct` :67, `account.open_position_count` :89, `account.exposure_by_symbol` :114 | gate decisions |

### 2.4 `BotEngine` — external reads

None at HEAD. `main.py:293/:304` reads `bot_engine._event_bus` / `bot_engine._portfolio_tracker` (injected deps, not engine state). Optimizer reads the public `.last_report` property.

---

## Part 3 — Cross-component writes / causal mutation chains

No component at HEAD writes another component's private field directly **except** the BotEngine → CircuitBreaker writes below. All other state changes inside PortfolioTracker are driven through its public methods called by BotEngine and the executors (owner-internal mutations).

### 3.1 Direct cross-component field writes

| Field | Writer (external) | Site | Mechanism |
|---|---|---|---|
| `CircuitBreaker._peak_equity` | `BotEngine` | `_process_bars:1173` calls `circuit_breaker.sync_peak_equity(self._portfolio_tracker.peak_equity)` which mutates `self._peak_equity` (`circuit_breaker.py:77`); also `_reset_daily_counters(reset_peak_equity=True)` sets it to `None` at `circuit_breaker.py:146-147` when invoked externally | direct private-method write |
| `CircuitBreaker._consecutive_losses` | `BotEngine` | `bot_engine.py:1162-1164` calls `circuit_breaker._reset_daily_counters(...)` directly every bar — zeros `_consecutive_losses` (`cb:145`) | external invocation of a private mutator |
| `CircuitBreaker._daily_loss_usdt` | `BotEngine` | same external call — zeroes `_daily_loss_usdt` (`cb:144`) | private mutator |
| `CircuitBreaker._last_reset_date` | `BotEngine` | same external call — updates `_last_reset_date` (`cb:148`) | private mutator |

Lock-discipline note: `_reset_daily_counters` (`circuit_breaker.py:120-149`) does not acquire `self._lock`, and `BotEngine._process_bars` calls it without holding the lock; `sync_peak_equity` (:66-78) declares "callers must hold `self._lock`" but `bot_engine:1173` does not. The CB's own interior writes run under `self._lock`, so **the same four CB fields are mutated under two different lock disciplines** — a latent concurrency hazard for R3.

### 3.2 Causal mutation chains (the population-cascade mechanism)

1. **Close → R-history → next per-symbol Kelly size.**
   `BotEngine._evaluate_exits` (:1642) or replacement (:1408) → `tracker.close_position()` mutates `_cash` (:289/:291), `_realized_pnl` (:283), `_r_history` (:307), `_r_history_by_symbol` (:308), `_win_count`/`_loss_count` (:310/:314), `_total_win_r`/`_total_loss_r` (:311/:315), `_closed_trades` (:318), `_total_fees_paid` (:292), clears `_trailing_watermarks` (:259), then publishes `EVENT_POSITION_CLOSED` (:354-365). The next signal for that symbol re-snapshots `snapshot(symbol)` (`:1372`) whose `_r_history_by_symbol`-derived stats (`:551-561`) now differ → `KellySizer._kelly_size` (`sizing.py:96-99`) yields a different fraction → **every later trade sizes differently**. This is the empirical population cascade the map's §10.3 described; re-derived here to exact line pairs.

2. **Open/close → exposure → RiskManager gate.**
   `tracker.open_position` (:174) / `close_position` (:253) change `_positions`/`_cash`. Next `snapshot()` recomputes `open_position_count`/`total_exposure_pct`/`exposure_by_symbol` (:539-547); `RiskManager.evaluate` gates (:67, :89, :112) approve or reject the next signal. Sequential per-symbol processing means an earlier symbol's open can reject a later symbol's signal from the shared budget `[map §10.2 item 1]`.

3. **Closed trade → CB trip state.**
   `close_position` publishes `PositionClosed` (:354-365) → `BotEngine._on_position_closed` (:1713-1723) → `cb.record_loss`/`record_win` (:1721/:1723) → mutates `_consecutive_losses`/`_daily_loss_usdt`/`_peak_equity` → changes `size_multiplier` on the next `risk:49` call → changes future sizing cap (:184).

4. **Tracker peak → CB peak (live/paper only).**
   `BotEngine._process_bars` (:1172) pushes `tracker.peak_equity` into `cb.sync_peak_equity`. In BACKTEST this path is skipped (:1172 condition) and `_reset_daily_counters(reset_peak_equity=True)` (:1162-1164) nulls the CB peak each bar so drawdown is measured per simulated day.

### 3.3 Read-modify-write granularity (who holds the lock)

- All `PortfolioTracker` mutators acquire `self._lock` (`tracker.py:78/:118/:177/:210/:391/:413`); all `CircuitBreaker` mutators except `_reset_daily_counters` acquire `self._lock` (`circuit_breaker.py:38/:61/:94/:101`).
- The exposure budget is **not** atomic across symbols within a bar: each `snapshot()`/`open_position`/`close_position` independently acquires the tracker lock, but the sequential per-symbol pipeline orders the check-then-commit. R3 will need to decide whether the exposure check-and-commit should be one atomic decision.

---

## Part 4 — Genuinely shared vs falsely shared state

Classification over the trading/decision-state attrs from Part 1 (constructor-injected deps and locking primitives excluded from the tallies).

- **Exclusively owned (EO)** — only the defining class ever reads/writes; safe where it is.
- **Read-shared (RS)** — multiple components read it, only the owner writes it (candidate for an explicit accessor, not relocation).
- **Write-shared (WS)** — multiple components can cause mutation, directly or via a causal chain (design-critical).

### 4.1 Classification table

| # | Field (owner) | Category | Cross-component consumers | Notes |
|---|---|---|---|---|
| 1 | `PortfolioTracker._positions` | **RS** | BotEngine (`get_open_positions`, `snapshot`); `api/routes/performance.py:114` (direct private read) | widest read surface; owner writes only |
| 2 | `PortfolioTracker._cash` | **RS** | BotEngine via `snapshot().equity/.balance` | equity/exposure denominator |
| 3 | `PortfolioTracker._realized_pnl` | **RS** | BotEngine, API via snapshot | reporting |
| 4 | `PortfolioTracker._peak_equity` | **RS** | BotEngine via `.peak_equity` (:1174, :1889, :1957) | feeds CB + alerts |
| 5 | `PortfolioTracker._r_history` | **RS** | `backtest/report.py:188`, BotEngine daily :1967 | expectancy/report |
| 6 | `PortfolioTracker._r_history_by_symbol` | **RS** | BotEngine → KellySizer via `snapshot(symbol)` (:1372) | **portfolio→sizer coupling** |
| 7–10 | `_win_count/_loss_count/_total_win_r/_total_loss_r` | **RS** | BotEngine → KellySizer (pooled stats) | sizing input |
| 11 | `_closed_trades` | **RS** | `backtest/report.py:228, :293, :489` | export/report |
| 12 | `_total_fees_paid` | **RS** | `report.py:175`, `bot_engine:520` | fees |
| 13 | `PortfolioTracker._last_reconciliation` | **EO** | none external | — |
| 14 | `PortfolioTracker._trailing_watermarks` | **EO** | internal only | — |
| 15–18 | `CircuitBreaker._peak_equity`, `_consecutive_losses`, `_daily_loss_usdt`, `_last_reset_date` | **WS** | RiskManager reads (via `check()` risk:49); BotEngine writes (:1173, :1162) | **the design-critical set** |
| 19+ | `BotEngine.*` state attrs | **EO** | none at HEAD | — |
| — | `RiskManager.*`, sizer `_config` | **EO** | injected singleton / stateless | — |

### 4.2 Counts

41 cataloged domain-state attributes across the five components:

- **Exclusively owned:** 25 (BotEngine 23 + PortfolioTracker 2). Dependency/locking refs (PortfolioTracker deps/locks, CB `_config`/`_lock`, RiskManager 4, sizer `_config`) excluded.
- **Read-shared:** 12 — all 12 from `PortfolioTracker` (`_positions` plus the R/cash/accounting accumulators).
- **Write-shared:** 4 — all four mutable `CircuitBreaker` fields.

### 4.3 The write-shared set (explicit)

1. `CircuitBreaker._peak_equity` — written by CB `_update_peak_equity` (via `check`/`record_loss`/`record_win`) **and** by BotEngine `sync_peak_equity` (`bot_engine.py:1173`) **and** by BotEngine `_reset_daily_counters(reset_peak_equity=True)` (`cb:146-147`).
2. `CircuitBreaker._consecutive_losses` — written by CB `record_loss`/`record_win`/`reset`/`_reset_daily_counters`; reset externally via `BotEngine._process_bars:1162`.
3. `CircuitBreaker._daily_loss_usdt` — written by CB `record_loss`/`_reset_daily_counters`; zeroed externally via the same `bot_engine:1162` path.
4. `CircuitBreaker._last_reset_date` — written by CB `_reset_daily_counters`; timestamp set externally via the same path.

**Verified safe only under current conditions (investigated separately, not re-derived here):** `sync_peak_equity()` and `_reset_daily_counters()` run unlocked, but this is not currently racy — no second concurrent writer touches any CB field in any mode at HEAD `44e174b` (traced: `_bar_poll_task`, `_recon_task`, and the LIVE exchange poll task never call a CB method or publish `EVENT_POSITION_CLOSED`). **This safety is contingent, not structural.** Any future feature that closes positions or mutates CB state outside the main-loop coroutine stack (e.g., a kill switch, an API-triggered manual close, a management endpoint) must acquire `self._lock` explicitly before touching `_peak_equity`, `_consecutive_losses`, `_daily_loss_usdt`, or `_last_reset_date` — do not assume the current unlocked paths remain safe once a second writer exists.

R3 must get this set right: two writers with different lock disciplines — BotEngine writes the trip state between bars, RiskManager reads it for the per-signal size cap.

---

## Part 5 — Symbol-iteration-order and timing dependencies

Ordering/timing that influences outcomes independent of any single field; a future `PortfolioDecisionState` design must reproduce all of these.

1. **Backtest symbol iteration order (config order).** `_backtest_loop` reads `symbols = self._config.strategy.symbols` (`bot_engine.py:694`); per timestamp tick the inner loop runs `for symbol in symbols: for timeframe in timeframes:` (`:802-803`). `config/default.json:5-10` fixes the order `BTC/USDT, ETH/USDT, BNB/USDT, ADA/USDT, SOL/USDT`. `[map §10.2 item 6]`.
2. **First-come-first-served exposure, per timestamp.** Symbols are evaluated sequentially; the first symbol's approvals consume the shared `max_total_exposure_pct` (0.6) / `max_open_positions` (10) budget, so later symbols can be rejected by the `RiskManager.evaluate` gates (`risk/manager.py:67, :89`). Mechanism unchanged from `[map §10.2 item 1]`; the historical reject counts there are not re-verified.
3. **One snapshot per timestamp, after all pairs.** The backtest loop takes exactly one `tracker.snapshot()` after all pairs at that timestamp (`:897-898`), and one more after force-close (`:939`).
4. **Per-bar order inside each (symbol, timeframe) pair.** `process_pending` fill (`:825-859`) → `_evaluate_exits` (`:861-862`) → trailing-stop update + `update_prices` (`:863-883`) → `_process_bars` signal pipeline (`:894`). Exit-before-entry is load-bearing (determines replacement vs new open).
5. **Per-symbol Kelly snapshot timing.** `_process_signal` takes `snapshot(signal.symbol)` at `:1372` just before `size_position` at `:1353`. Signals are processed sequentially (`:1272` loop over `combined`, in combiner/blended-confidence order); an earlier symbol's replacement close in the same tick updates its own `_r_history_by_symbol`, which the per-symbol snapshot then includes. `[map §12.2]`.
6. **Daily-peak reset is mode-dependent.** CB `_peak_equity` is reset per-bar only in BACKTEST (`_reset_daily_counters(reset_peak_equity=True)`, `:1162-1164`); live/paper pushes the all-time tracker peak at `:1172-1175`. Changes how drawdown is measured.
7. **Signal-replacement min-holding counts from the FILL bar, not the SIGNAL bar.** `_signal_qualifies_for_replacement` reads `_backtest_fill_bar_by_symbol` (`:2044-2046`) and `_current_per_symbol_bar_index` (`:2036`); the veto stays anchored to when the position opened.

**Count: 7 ordering/timing dependencies, each with file:line citations.**

---

## Part 6 — Assembly and commit

This catalog is committed as `docs/n1v2_portfolio_state_map.md` — a standalone, low-risk documentation addition. No production code was modified; every file cited (PortfolioTracker, RiskManager, sizing.py, CircuitBreaker, BotEngine, config/default.json, backtest/report.py, api/routes/performance.py, core/factory.py, main.py) is unchanged. `docs/n1v2_architecture_map.md` is untouched and remains the historical baseline.

Commit message: `R3 Step 0 (inspect): portfolio/decision state map — literal field/cross-read/cross-write/classification/ordering catalog` on `main` at HEAD `d23a478`.