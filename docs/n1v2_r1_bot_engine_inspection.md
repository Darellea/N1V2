# R1 Step 0 — BotEngine Inspection (Method & Responsibility Catalog)

> **Status:** DESIGN INPUT for the future R1 coordinator extraction. **Catalog-only — no extraction, no code changes.** This document inventories every method in `core/bot_engine.py` at HEAD `0c22d69`, proposes natural coordinator boundaries, and states how the 7 ordering dependencies must be preserved across those boundaries. It is the counterpart to the R3 Step 0 state map (`docs/n1v2_portfolio_state_map.md`, `44e174b`) but covers *behavior* rather than *state*. Like that map, it is read-only and low-risk.

> **Sources re-derived literally from current HEAD `0c22d69`:**
> - `core/bot_engine.py` (2085 lines) — every `BotEngine` method and the 3 module-level helpers.
> - `docs/n1v2_portfolio_state_map.md` Part 1.5 / §5 — the 23 EO fields and 7 ordering dependencies (raw field catalog, not responsibility grouping).
> - `docs/n1v2_r3_portfolio_decision_state_proposal.md` + implemented R1 Step 0 (`infrastructure/types.py`: `SizingStats`, `CircuitBreakerProjection`, `PortfolioDecisionState`; `risk/circuit_breaker.py` locked commands; `portfolio/tracker.py` `sizing_stats()`/`decision_state()` + `FillBarRegistry` placeholder).

> **Conventions:** line citations are `bot_engine.py:<line>` at `0c22d69`. EO = the 23 exclusively-owned `BotEngine` fields from the state map (listed in §1.1). RS/WS refer to the cross-component state categories; they are not re-catalogued here.

---

## 0. Scope & method

- Read `core/bot_engine.py` directly. No reliance on `docs/n1v2_architecture_map.md` (known stale in places, noted in the state map's §0) or on the roadmap's suggested coordinator names — verification first, naming second.
- Every `BotEngine` method is listed, including private helpers and the 3 module-level functions that support it (`_write_json_atomic`, `_read_json`, `install_signal_handlers`). The 2 small `TYPE_CHECKING` helpers (`_config_error_code`, `_config_strategy_signal_type`, `_config_strategy_strength`) are included for completeness.
- "Touches EO" means the method reads or writes the field (directly or via a helper it calls unconditionally on that path). Helpers called only on specific `TradingMode` branches are noted.

---

## 1. The 23 EO fields (reference — from state map Part 1.5)

| # | Field | Init | Lifecycle / trading |
|---|---|---|---|
| 1 | `_drawdown_warn_emitted` | :244 `False` | latch for `_check_drawdown_warning` |
| 2 | `_warmup_complete` | :245 `False` | PAPER gate in `_live_paper_loop` |
| 3 | `_last_processed_bar_ts` | :246 `{}` | PAPER dedup in `_live_paper_loop` |
| 4 | `_shutdown_event` | :248 `asyncio.Event()` | lifecycle |
| 5 | `_running` | :249 `False` | lifecycle |
| 6 | `_bar_poll_task` | :250 `None` | lifecycle (only in LIVE/PAPER) |
| 7 | `_current_bar_timestamp` | :251 `None` | **FillBarRegistry** — set per tick in `_backtest_loop:795`; read in `_process_signal:1342` (`RiskManager.evaluate current_time`) and `_on_position_closed:1721` |
| 8 | `_current_bar_index` | :252 `None` | INERT — global tick `ts_idx` in backtest `:800`; read as fallback at `:1470` |
| 9 | `_current_per_symbol_bar_index` | :253 `None` | **FillBarRegistry** — per-pair `idx` in backtest `:892`; read in `_signal_qualifies_for_replacement:2036` + `_process_signal:1457/1470` |
| 10 | `_backtest_fill_bar_by_symbol` | :261 `{}` | **FillBarRegistry** — write at `:851-853` (pending fill bar); read at `:2044` (replacement veto) |
| 11 | `_last_report` | :262 `None` | INERT — set at `:961`, read via `.last_report` property |
| 12 | `_bar_buffers` | :263 `{}` / `:818` | per-pair `deque[OHLCV]` buffer (`maxlen=200`); ATR source in `_evaluate_exits:1606` |
| 13 | `_diag_signals_generated` | :266 `0` | INERT diagnostic |
| 14 | `_diag_dropped_ml_confidence` | :267 `0` | INERT |
| 15 | `_diag_dropped_rr_ratio` | :268 `0` | INERT |
| 16 | `_diag_dropped_cb_tripped` | :269 `0` | INERT |
| 17 | `_diag_dropped_exposure` | :270 `0` | INERT |
| 18 | `_diag_dropped_zero_size` | :271 `0` | INERT |
| 19 | `_diag_dropped_existing_position` | :272 `0` | INERT |
| 20 | `_consecutive_poll_failures` | :278 `0` | LIVE/PAPER disconnect tracking `:1098/1106` |
| 21 | `_is_disconnected` | :279 `False` | latch `:1079-1111` |
| 22 | `_last_daily_summary_date` | :283 `None` | PAPER daily gate `:1937-1948` |
| 23 | `_today_trades` | :287 `[]` | PAPER daily win/loss list `:1641/:1953/:1969` |

> Fields 7/9/10 are the 3 flagged for `FillBarRegistry` (R3 proposal §3.4, now reserved — not yet implemented). Field 8 is inert scaffolding around that group but shares their tick context.

---

## 2. Full method inventory

> Outside the class, 3 module helpers support `BotEngine` but own no EO state:
> - `_write_json_atomic` (`:126`) — atomic JSON write via `os.replace`; called by `_save_paper_state`.
> - `_read_json` (`:136`) — parsed JSON read; called by `_load_paper_state`.
> - `install_signal_handlers` (`:142`) — registers `SIGTERM`/`SIGINT` with POSIX `loop.add_signal_handler` and a Windows `signal.signal` → `call_soon_threadsafe` bridge.

| # | Method | Line | Rough responsibility | EO fields touched |
|---|---|---|---|---|
| 0 | `__init__` | :202 | Composition-root wiring; sets all 23 EO defaults; stores 16 injected deps (`_mode`, `_config`, `_event_bus`, `_strategies`, `_risk_manager`, `_executor`, `_signal_combiner`, `_ml_confidence_filter`, `_ml_predictor`, `_data_loader`, `_data_cache`, `_live_feed`, `_watchdog`, `_health_registry`, `_portfolio_tracker`, `_circuit_breaker`, `_exchange_client`, `_notifier`). | **writes all 23** |
| 1 | `start` | :293 | Lifecycle entry: validates `config` for mode, binds `structlog` context, clears `_shutdown_event` / sets `_running`, subscribes to `BotShutdownRequested` + `PositionClosed` (if CB) + `OrderFilled`, installs OS signal handlers, starts `watchdog` + `tracker`, spawns `_bar_poll_task` (non-backtest), then dispatches to `_backtest_loop` or `_live_paper_loop`; `finally: _shutdown`. | `w: _shutdown_event, _running, _bar_poll_task` · `r: _mode, _config, _event_bus, _watchdog, _portfolio_tracker, _circuit_breaker` |
| 2 | `stop` | :353 | External graceful-shutdown trigger. | `r/w: _shutdown_event` (early-return if already set, else `set()`) |
| 3 | `last_report` (property) | :360 | Read-only view of optimizer/`main` report. | `r: _last_report` |
| 4 | `_save_paper_state` | :369 | PAPER-only: snapshots `tracker` equity/cash + open positions, serializes to `state/paper_state.json` via `asyncio.to_thread(_write_json_atomic)`. | `r: _mode` (early-return) · snapshot read-only |
| 5 | `_load_paper_state` | :415 | PAPER-only restore: reads `paper_state.json` via `to_thread(_read_json)`, reconstructs `Position`s (`WallClockTime(now)` for `opened_at`, `BarIndex(bars_held or 0)` for legacy nulls), calls `tracker.restore_state`. | `r: _mode`; writes tracker state (not BotEngine EO). Errors for unknown symbols are warned and skipped, not re-raised. |
| 6 | `_write_paper_report` | :477 | PAPER end-of-run diagnostics: if any `r_history`, builds a single-snapshot `BacktestResult` and delegates to `BacktestReportGenerator` (single equity point → sharpe/sortino = 0 by construction). Writes `reports/paper_report_*.json`. | `r: _mode, _portfolio_tracker.get_r_history/read_total_fees, _config.strategy.timeframes` |
| 7 | `_live_paper_loop` | :562 | Event-driven loop for LIVE/PAPER. Sequence on each `NewBarEvent` payload `bars: list[OHLCV]`: load-persisted state (once), queue consumer (1 s `wait_for`), warmup gate, `set_bars`, `_evaluate_exits(bars[-1])`, trailing-stop ATR update (+ still-OPEN check), `update_prices`, dedup via `_last_processed_bar_ts`, `_process_bars`, `_save_paper_state`, `_check_drawdown_warning`, `_maybe_fire_daily_summary`; domain-error branch fires a PAPER alert but does not re-raise; unexpected branch re-raises after alerting. | `w: _warmup_complete (:593-594), _last_processed_bar_ts (:631)` · `r: _mode (throughout), _shutdown_event (:580), BACKTEST_WARMUP_BARS`; calls into position lifecycle + alerts which touch `_today_trades`, `_last_daily_summary_date`, `_drawdown_warn_emitted` |
| 8 | `_backtest_loop` | :672 | Time-synchronised backtest simulation (Fix 4): pre-fetch all `(symbol,timeframe)` bars, build `all_timestamps` union + `bar_index` map, then `for timestamp in all_timestamps: for symbol in symbols: for timeframe in timeframes:` if bar exists → buffer append + warmup skip → `process_pending` fill → `_evaluate_exits` → trailing+`update_prices` → `_process_bars` → then **one** `snapshot()` per timestamp tick + force-close + report. | `w: _current_bar_timestamp:795, _current_bar_index:800, _bar_buffers:818, _backtest_fill_bar_by_symbol:786/851, _current_per_symbol_bar_index:892, _last_report:961, _diag_*×7:711-717`; `r/w: _shutdown_event:792`, `r: _config.strategy.symbols/timeframes, _data_loader, _circuit_breaker.reset` |
| 9 | `_bar_polling_loop` | :983 | Background task (LIVE/PAPER only) that polls `exchange_client.fetch_ohlcv` per symbol through the **same** `exchange_client` execution uses (C-10 venue consistency), with bounded retry on `retryable` `ExecutionError`, then publishes `EVENT_NEW_BAR`. Tracks disconnect state: resets `_consecutive_poll_failures/_is_disconnected` on success, increments + latches + fires alerts on threshold breach (`_POLL_FAILURE_THRESHOLD=3`). | `w: _consecutive_poll_failures (:1081-82/1098/1106), _is_disconnected (:1082/1111), _bar_poll_task` (created by `start`, consumed by `_shutdown`) · `r: _shutdown_event:1004, _live_feed, _exchange_client, _config.execution/ws_poll + trading.symbols/timeframe` |
| 10 | `_process_bars` | :1142 | Per-bar pipeline for one `bars: list[OHLCV]` whose last element is the newest bar. **Order-critical** (deps 4/6): `cb.reset_daily_state` → (paper/live) `cb.sync_peak_equity` → `cb.check` (trip → early return) → `snapshot()` → dummy `TradingSignal` → `ml_predictor.predict` → `SignalContextBuilder` → fan-out `generate_signals_guarded` concurrently → filter → combine → sequential `for signal in combined: _process_signal`. | `w: _diag_signals_generated:1261, _diag_dropped_ml_confidence:1262` · `r: _circuit_breaker (locked commands, dep 6), _portfolio_tracker.snapshot, _mode, _config, _shutdown_event` (via per-signal check inside loop) |
| 11 | `_submit_order_with_retry` | :1285 | Bounded retry wrapper (C-04): reuses the same idempotency key; retries only `ExecutionError(retryable=True)` with `1s/2s/4s`; `DuplicateOrderError` (non-retryable) fails fast via registry. Forwards optional `entry_bar_index: BarIndex` to backtest's executor. | no EO (pure `execution/interfaces.BaseExecutor` delegation) |
| 12 | `_process_signal` | :1332 | Per-signal trade decision: `snapshot()` → `compute_stops` → `evaluate(signal, account, stops, current_time=_current_bar_timestamp)` → diag counters on rejection (cb/rr/exposure/ml) → inject stop prices into signal metadata → `snapshot(signal.symbol)` per-symbol Kelly view → `size_position` → zero-size guard → position-open guard/replacement (`_signal_qualifies_for_replacement`) → `submit_order_with_retry` → `open_position` (if not PENDING) → PAPER alerts. **This is where deps 5 and 7 are consumed.** | `w: _diag_dropped_* (6 counters: :1346-1352/1385/1443)` · `r: _current_bar_timestamp:1342, _current_per_symbol_bar_index:1457/1470, _current_bar_index:1470(fallback), _mode, _config` · call to `_signal_qualifies_for_replacement` reads FillBarRegistry fields |
| 13 | `_evaluate_exits` | :1522 | Per-bar exit evaluation (backtest: **before** `_process_bars`, dep 4): stop checked before TP (gap-bar conservatism), then partial-TP check; stop fills apply ATR slippage + taker fee, TP/partial fills use maker fee (deliberate asymmetry documented). Delegates to `tracker.reduce_position`/`close_position`. | `w: _today_trades:1641` (PAPER — `realized_pnl>0` appended) · `r: _bar_buffers:1607 (ATR), _mode:1605, _config.execution.maker/taker + slippage` |
| 14 | `_shutdown` | :1666 | Graceful shutdown: `cancel_open_orders` (H-05), cancel `_bar_poll_task`, publish `BotShutdown`, write paper report, stop tracker + watchdog, `clear_contextvars`. | `r/w: _running:1668-1670` · `w: _bar_poll_task:1684-1687` · `r: _executor, _event_bus, _portfolio_tracker, _watchdog` |
| 15 | `_on_position_closed` | :1713 | `EVENT_POSITION_CLOSED` handler → `cb.record_win` / `record_loss` (`abs(pnl)`) with `current_time=_current_bar_timestamp`. | `r: _current_bar_timestamp:1721/1723, _circuit_breaker` |
| 16 | `_on_order_filled` | :1725 | H-10 late-fill reconciliation: if executor has `process_pending`, drain `process_pending([], symbol)` and `open_position` once (already-open guard). | no EO (tracker open guarded) |
| 17 | `_on_shutdown_requested` | :1761 | Watchdog `BotShutdownRequested` → `set(_shutdown_event)`. | `w: _shutdown_event` |
| 18 | `_signal_handler` | :1770 | OS signal → `stop()`. | via `stop()` → `_shutdown_event` |
| 19 | `_build_alert_embed` | :1783 | Pure builder for Discord embed dict (`event_type`, `symbol`, `equity`, optional fields). | none |
| 20 | `_fire_paper_alert` | :1812 | Fire-and-forget PAPER alert (4 guards: PAPER mode, notifier wired, webhook URL, `enabled`). Schedules `notifier.send` via `create_task`. | `r: _mode:1833, _notifier:1836, _config.notifier.*:1839/1843` |
| 21 | `_check_drawdown_warning` | :1873 | PAPER drawdown warning when `(peak - equity)/peak*100 >= 0.5*max_drawdown_pct`; one-shot latch `_drawdown_warn_emitted` (set on exceed, cleared on retreat). | `r/w: _drawdown_warn_emitted:1897(set)/1921(clear)` · `r: _config.risk.max_drawdown_pct, _portfolio_tracker.snapshot/peak_equity` |
| 22 | `_maybe_fire_daily_summary` | :1925 | PAPER once-per-UTC-day summary: date-gates on `_last_daily_summary_date` (set **immediately** at :1938 before PAPER guard — paper to the later guard order; C-02 resets `_today_trades` at :1953), then snapshot/peak/open-positions/r_history → PAPER alert. | `w: _last_daily_summary_date:1938 (unconditionally, before `if PAPER: return`), _today_trades:1953(=[])` · `r: _portfolio_tracker.*, _today_trades:1969-1970` · note: **always mutates `_last_daily_summary_date` even in BACKTEST** — see §4.7 note |
| 23 | `_extract_signal_confidence` | :2011 | `staticmethod`: `metadata["ml_prediction"]["confidence"] → Decimal`. | none |
| 24 | `_signal_qualifies_for_replacement` | :2019 | 3-gate replacement veto: `signal_replacement_enabled` → `entry_confidence + min_delta` → BACKTEST min-holding-bars (FillBarRegistry). Uses `_backtest_fill_bar_by_symbol.get(symbol, entry_bar_index)` (fill-bar basis) vs `_current_per_symbol_bar_index`. | `r: _config.execution.signal_replacement_*, _current_per_symbol_bar_index:2036, _backtest_fill_bar_by_symbol:2044, _mode` |
| 25 | `_config_error_code` | :2069 | `staticmethod`, lazy `ErrorCode.CONFIGURATION_ERROR`. | none |
| 26 | `_config_strategy_signal_type` | :2075 | `staticmethod`, `SignalType.NEUTRAL` for dummy predictor signal. | none |
| 27 | `_config_strategy_strength` | :2082 | `staticmethod`, `SignalStrength.WEAK`. | none |

> `_diag_*` counters are bumped only inside the signal pipeline (`_backtest_loop` reset + `_process_bars` tally + `_process_signal` rejection classifiers). No other path writes them.

---

## 3. Proposed coordinator groupings

> Principles (from R3 lessons): EO stays with its natural owner unless there's a sharing reason; RS/WS surfaces are already owned (`PortfolioTracker` ledger, `CircuitBreaker` trip state) and are surfaced via the R1 Step 0 contract (`PortfolioDecisionState` 7 fields, `CircuitBreakerProjection`, `SizingStats`). The coordinators below are **sequencers and owners of BotEngine-private sequencing state**, not new owners of portfolio or risk state.

### 3.1 At a glance

| # | Coordinator | Owns (EO fields) | Depends on (typed) | Needs FillBarRegistry? |
|---|---|---|---|---|
| A | **RuntimeCoordinator** | `_running`, `_shutdown_event`, `_bar_poll_task`, `_last_report` + signal-handler wiring + `EventBus` subscriptions | injected `HealthRegistry`, `ComponentWatchdog`, `EventBus` contracts | no |
| B | **BarOrchestrator** | `_current_bar_timestamp`, `_current_bar_index`, `_current_per_symbol_bar_index`, `_backtest_fill_bar_by_symbol`, `_bar_buffers`, `_warmup_complete`, `_last_processed_bar_ts`, `_consecutive_poll_failures`, `_is_disconnected` | `N1V2Config` (loop symbols/timeframes, poll interval, warmup=50), `LiveDataFeed`/`BaseExchangeClient` (bar source), `PortfolioDecisionState.as_of`/`CircuitBreakerProjection` produced per tick | **owns** `FillBarRegistry` (the 3 flagged + `bar_buffers` adjacency) |
| C | **PositionLifecycleCoordinator** | `_today_trades` (+ the daily-lifecycle coupling with `_last_daily_summary_date` — see §4.7), trailing watermarks are tracker-owned (EO of tracker) but this coordinator *drives* trailing updates | `PortfolioTracker` (open/close/reduce + `PortfolioDecisionState`/`SizingStats` reads), `StopLevels` from risk | reads `FillBarRegistry._current_per_symbol_bar_index` for per-signal entry `BarIndex` choice at `:1470/1477` (read-only) |
| D | **SignalDecisionCoordinator** | `_diag_*`×7 + the sequential signal loop itself (fan-out → filter → combine → per-signal pipeline) + replacement veto state | `BaseStrategy[]`, `MLPredictor`, `MLConfidenceFilter`, `SignalCombiner`, `RiskManager` (`evaluate`/`size_position`/`compute_stops`), `PortfolioDecisionState` (pooled vs per-symbol `SizingStats`), `CircuitBreakerProjection.size_multiplier` (via `RiskDecision`), `FillBarRegistry` read-only | **read-only**: `_current_bar_timestamp` (as `MarketTime current_time` for `evaluate`), `_current_per_symbol_bar_index` + `_backtest_fill_bar_by_symbol` (replacement min-holding) |
| E | **AlertingCoordinator** | `_drawdown_warn_emitted`, `_last_daily_summary_date` | `PortfolioTracker.peak_equity/snapshot`, `N1V2Config.risk/notifier/watchdog`, `DiscordWebhookNotifier` (fire-and-forget) | no |

> CB trip-state fields (`_peak_equity`, `_consecutive_losses`, `_daily_loss_usdt`, `_last_reset_date`) are **not** owned by any coordinator — they are owned by `CircuitBreaker` under its own `asyncio.Lock`, exposed only as `CircuitBreakerProjection`/`CircuitBreakerResult.size_multiplier` per R1 Step 0. `Position` ledger fields remain `PortfolioTracker`-owned and exposed via `PortfolioDecisionState`.

> **Why 5, not 3?** The roadmap's 3-name sketch (`RiskCoordinator`/`ExecutionCoordinator`/`PositionLifecycleCoordinator`) groups *risk* and *sizing* with *execution* and leaves the two loops and alerting homeless. The actual code's dominant shape is a **sequential pipeline whose ordering guarantees decide outcomes** (§5). Preserving those guarantees forces at least two distinct loop owners (B for bar time, D for signal sequencing) and makes alerting/lifecycle separable without sharing more state than the one reliable primitive that already exists: a single sequential driver that calls coordinators in order (see §4).

### 3.2 Coordinator details

#### A — RuntimeCoordinator

- **Owns:** `_running`, `_shutdown_event`, `_bar_poll_task` container, `_last_report` (INERT result surface), OS signal registration (`install_signal_handlers`) + `EventBus` subscription lifecycle (`BotShutdownRequested` → `_on_shutdown_requested`, plus late-fill/position-closed subscriptions owned elsewhere but registered here).
- **Exposes:** `start() / stop() / last_report` lifecycle; owns `_shutdown()` shutdown sequencing (cancel `bar_poll_task`, publish `BotShutdown`, `write_paper_report`, stop tracker/watchdog) after delegating to the other coordinators' teardown hooks.
- **Depends on:** `N1V2Config.validate_for_mode`, `HealthRegistry`, `ComponentWatchdog`, `EventBus`, `OHLCVCache`/`ParquetDataLoader` (only to pass through).
- **FillBarRegistry:** not needed.
- **Risk if extracted naively:** `_bar_poll_task` liveness must not outlive `_running`; the `CancelledError` path in `start()` must still reach `_shutdown()` — the runtime coordinator is the only place that sees both branches.

#### B — BarOrchestrator

- **Owns the clock.** This is the `FillBarRegistry` owner: the 3 flagged fields plus `_current_bar_index` and `_bar_buffers`, and the two deduplication/disconnect fields that are also bar-timing state.
  - `_current_bar_timestamp: MarketTime|None` — tick provenance (BACKTEST: union timestamp at `:795`; LIVE/PAPER: **may legitimately be `None` by design** — `_process_signal:1342` and `_on_position_closed:1721` fall back to wall-clock when this is `None`, and `BarOrchestrator`'s contract is to allow that. This is stated explicitly because implicit time-semantics assumptions (`entry_bar_index` confusion, paper-restart bug) have caused real bugs before.)
  - `_current_per_symbol_bar_index: int|None` — per-pair `idx` at `:892`.
  - `_backtest_fill_bar_by_symbol: dict[str,int]` — fill-bar anchor at `:851` (read at `:2044`).
  - `_current_bar_index: int|None` — global `ts_idx` at `:800` (INERT fallback at `:1470`).
  - `_bar_buffers: dict[tuple[str,str], list[OHLCV]]` — `maxlen=200` ring per pair; ATR source for both `_evaluate_exits:1606` and `_live_paper_loop` trailing at `:609`.
  - `_warmup_complete: bool` + `_last_processed_bar_ts: dict[str,datetime]` — PAPER dedup/warmup gates in `_live_paper_loop:589-631`.
  - `_consecutive_poll_failures: int` + `_is_disconnected: bool` — poll-state latch in `_bar_polling_loop:1098-1111`.
- **Owns the iteration order:** reads `config.strategy.symbols` at `:694` / `:1005` and drives `for symbol in symbols: for timeframe in timeframes:` (dep 1); owns snapshot cadence `TICK_END_SNAPSHOT` + `TERMINAL_SNAPSHOT` (dep 3); owns bar-polling retry/backoff and disconnect alerting.
- **Depends on:** `PortfolioDecisionState`/`AccountSnapshot` for downstream calls' inputs, but *produces* the time-context they need (not the other way round). Its successor methods (`_live_paper_loop`, `_backtest_loop`, `_bar_polling_loop`) are currently the sequential driver that calls coordinators C and D in the right order (dep 4).
- **Why one owner for all five time fields:** the state map's §5 items 1/3/4/6/7 all mutate or read these fields together on the same tick; splitting them would scatter one logical "where on the bar timeline are we" concept across coordinators with no independent invariant to enforce between them.

#### C — PositionLifecycleCoordinator

- **Owns the position lifecycle that the decision pipeline must see as committed state before the next decision.**
  - `process_pending` fill at `:825-859` (backtest: re-opens via `open_position` + records fill-bar),
  - `_evaluate_exits` at `:861-862`/`:601` (stop-before-TP conservatism, ATR slippage vs maker asymmetry, partial-TP branch),
  - trailing-stop drive at `:863-883`/`:602-616` + `update_prices`,
  - force-close at `:902-940`.
- **Owns EO:** `_today_trades: list[bool]` — appended at `:1641` inside `_evaluate_exits` (PAPER), read at `:1953/1969-1970` inside daily summary; the **coupling between this write and `_last_daily_summary_date`'s write** is addressed in OQ-3/§4.7. No other BotEngine EO.
- **Depends on:** `PortfolioTracker` (all ledger mutations), `PortfolioDecisionState` exposure/balance reads (for `RiskManager` downstream, not for its own decisions), `N1V2Config.execution.{maker,taker}_fee_pct + backtest_slippage`, `FillBarRegistry._current_per_symbol_bar_index` read-only at `:1470/1477` for the per-signal `entry_bar_index` choice (whether to write `BarIndex(0)` or `BarIndex(per_sym_idx)`).
- **Late-fill path `_on_order_filled:1725`** is also position-lifecycle but arrived via `EVENT_ORDER_FILLED` from a different task (`LiveExecutor` poll) — it belongs with this coordinator even though the *caller* is event-driven rather than tick-driven.

#### D — SignalDecisionCoordinator

- **Owns the decision pipeline whose sequential order decides who gets filled:**
  - `_process_bars:1142` stages (1a `cb.reset_daily_state` → 1b `cb.sync_peak_equity` → 1c `cb.check` → snapshot → dummy signal → `ml_predictor.predict` → context build → `generate_signals_guarded` concurrently → filter → combine → `for signal in combined: _process_signal`),
  - `_process_signal:1332` per-signal gates ( `compute_stops` → `evaluate(current_time=_current_bar_timestamp)` → RR/diag classifiers → enrichment → `snapshot(symbol)` per-symbol Kelly view → `size_position` via `KellySizer._kelly_size` → replacement guard → `submit_order_with_retry` → `open_position` → alert),
  - `_submit_order_with_retry:1285` bounded retry (C-04),
  - `_signal_qualifies_for_replacement:2019` (config gate → confidence delta → BACKTEST min-holding via `FillBarRegistry`),
  - plus the 7 DIAG counters.
- **Owns EO:** `_diag_*`×7 (`:711-717` reset + per-signal classifiers in `_process_bars/_process_signal`).
- **Depends on:** every decision-surface type from R1 Step 0 — `PortfolioDecisionState` (ledger + `SizingStats` scoped pooled/per-symbol), `CircuitBreakerProjection`/`CircuitBreakerResult.size_multiplier` (CB trip), `SizingStats` per-symbol vs pooled distinction, `FillBarRegistry` read-only (3 fields above). Also `BaseStrategy[]`, `MLPredictor`, `MLConfidenceFilter`, `SignalCombiner`, `RiskManager`, `BaseExecutor`, `HealthRegistry` (injected).
- **Why it doesn't own FillBarRegistry:** at most it would write one of the three fields; the tick context is mutated before this coordinator is called, then consumed read-only.

#### E — AlertingCoordinator

- **Owns:** `_drawdown_warn_emitted: bool` + `_last_daily_summary_date: date|None` — both are alert deduplication latches, not trading state.
- **Reads:** `_today_trades` (via `sum/len`), `snapshot()/peak_equity/open_positions/get_r_history`, `config.risk/notifier/watchdog` thresholds.
- **Drives:** `_check_drawdown_warning:1873` (50%-of-limit one-shot), `_maybe_fire_daily_summary:1925` (once-per-UTC-day + `today_trades = []` reset), plus the 4-guard `_fire_paper_alert/_build_alert_embed` transport (PAPER-only, never blocks the loop). Also owns `_save_paper_state/_load_paper_state/_write_paper_report` persistence (PAPER-only file I/O via `asyncio.to_thread` — wrapping these as alerting/persistence responsibilities is cleaner than scattering them across lifecycle/position owners).
- **Dependency note:** `_maybe_fire_daily_summary` currently **always** writes `_last_daily_summary_date = today` at `:1938` *before* the `if PAPER: return` guard — so a BACKTEST tick mutates a PAPER-gated EO field via the shared `today_trades/reset` coupling (see OQ-3). Extracting alerting without fixing that ordering would preserve the bug as a feature unless explicitly decided.

---

## 4. The 7 ordering/timing dependencies — who must jointly enforce each

> Splitting a sequential class that currently guarantees sequencing by being *one method* risks silently losing that sequencing across coordinator boundaries. No dependency is "owned" by one coordinator alone — each is a **shared invariant of the tick**. The table states which coordinator(s) must be invoked in which order by the driver that replaces the current single sequential method.

| # | Dependency (state-map §5 citation) | R1 joint-enforcement requirement |
|---|---|---|
| 1 | **Backtest symbol iteration order = config order** (`:694`, `:802-803`; `config/default.json:5-10` → `BTC, ETH, BNB, ADA, SOL`) | **B** owns iteration. D and C are called *inside* `for symbol in symbols: for timeframe in timeframes:` so they never choose order. Extracting must not introduce a set/dict reordering or parallel fan-out over symbols. |
| 2 | **FCFS exposure budget per timestamp** (`risk/manager.py:67,89`) — earlier symbols can reject later ones | **B + D** must remain sequential *within* the timestamp. B drives the `for symbol` loop; D's `RiskManager.evaluate` consumes the `snapshot()` that C's preceding `open_position`/`close_position` just mutated. Parallelizing `for symbol` would silently change who gets filled (OQ-4 closed → sequential FCFS preserved by contract; do not "fair-queue" here). |
| 3 | **One snapshot per timestamp after all pairs, plus one after force-close** (`:897-898`, `:939`) | **B** owns the `TICK_END_SNAPSHOT` / `TERMINAL_SNAPSHOT` cadence. No coordinator may take an extra snapshot mid-tick for convenience (e.g., inside a per-pair utility) without creating a second equity-curve sample. |
| 4 | **Per-bar order inside each (symbol,timeframe) pair** — `process_pending` fill (`:825-859`) → `_evaluate_exits` (`:861-862`) → trailing + `update_prices` (`:863-883`) → `_process_bars` (`:894`) — exit-before-entry is load-bearing (replacement vs new open) | **C → C → D** sequential. B is the driver that calls C then D in this order inside each pair's pipeline slot. C owns the first three stages; D owns the fourth. No coordinator may reorder "fill before exit" or "exit before entry" without a design review. |
| 5 | **Per-symbol Kelly snapshot timing** — `snapshot(signal.symbol)` at `:1372` just before `size_position` at `:1373`; sequentially over `combined` (`:1272`, combiner/confidence order); an earlier symbol's replacement close in same tick updates that symbol's `_r_history_by_symbol` which the next symbol's per-symbol snapshot includes | **D-internal** but *after* C committed. D must snapshot per symbol **inside** the `for signal in combined:` loop, not once before the loop. Batching sizes before any closes would silently reuse a stale Kelly fraction (population cascade from state-map §3.2 chain 1). |
| 6 | **Daily-peak reset is mode-dependent** — `cb.reset_daily_state(reset_peak=BACKTEST)` at `:1162-1164` every bar + `cb.sync_peak_equity(peak_equity)` at `:1172-1175` only in live/paper (now-locked per R1 Step 0) | **D** (via CB locked commands) + **B**'s mode flag. D calls `reset_daily_state(current_time=bar.timestamp, reset_peak=(mode==BACKTEST))` at pipeline stage 1a then conditionally `sync_peak_equity` at 1b, *before* `cb.check` at 1c — same three-step prologue. Changing to a CB-self-policing mode branch would reintroduce coupling that OQ-5 closed. |
| 7 | **Replacement min-holding counts from the FILL bar, not the SIGNAL bar** — veto reads `_backtest_fill_bar_by_symbol` (`:2044-2046`) vs `_current_per_symbol_bar_index` (`:2036`) while `Position.entry_bar_index` holds the SIGNAL bar (ML-leakage fix) | **B owns, D reads.** B writes `_backtest_fill_bar_by_symbol[idx]` at `:851` and `_current_per_symbol_bar_index=idx` at `:892`; D's `_signal_qualifies_for_replacement` reads both at `:2044/2036` to compute `bars_held`. This is the contract pinned in R3 proposal §3.4 — any extraction that moves these fields must preserve the fill-bar anchoring and must carry the written obligation with them (already caused two real bugs at `ad0499f`). |

> **The driver that makes this safe** is the same one reliable primitive that already exists: one sequential coordinator (today `BarOrchestrator`) drives the tick. No `asyncio.to_thread`, no parallel `gather` over symbols, no opportunistic concurrency may be added without a separate design review. Each of the 7 rows above is a reason that primitive must be kept.

---

## 5. Resolved Decisions

> All 5 Open Questions from the draft were reviewed and decided by the project owner. Outcomes are recorded compactly with rationale, not re-argued. OQ-R1-2 is a known, deliberately-deferred fix — see §5.1.

- **OQ-R1-1 — CLOSED: Option A.** `BarOrchestrator` owns all 9 bar-timing fields (the 3 `FillBarRegistry` fields + `_current_bar_index`, `_bar_buffers`, `_warmup_complete`, `_last_processed_bar_ts`, `_consecutive_poll_failures`, `_is_disconnected`). No split to `RuntimeCoordinator` unless a future need forces it. *Rationale: all 9 are co-mutated on the same tick with no independent invariant to enforce between them.*

- **OQ-R1-3 — CLOSED: Option A.** `AlertingCoordinator` stays a separate coordinator. *Rationale: alert-dedup latches are not trading state; merging them into a trading coordinator would reintroduce the coupling R3 existed to remove.*

- **OQ-R1-4 — CLOSED: pin as intentional, no code change.** `_current_bar_timestamp` may legitimately be `None` in LIVE/PAPER; `_process_signal:1342` and `_on_position_closed:1721` fall back to wall-clock in that case, by design. See the explicit contract statement now in §3.2 BarOrchestrator and in §5.1's note about unstated "maybe None" history.

- **OQ-R1-5 — CLOSED: Runtime.** `_last_report` stays with `RuntimeCoordinator`. *Rationale: optimizer/reporting surface, not bar-timeline state; keeping it off `BarOrchestrator` keeps that coordinator's contract purely about time.*

### 5.1 OQ-R1-2 — Known deferred fix (not an open question)

- **Inconsistency:** `_maybe_fire_daily_summary` always executes `self._last_daily_summary_date = today` at `:1938` **before** the `if PAPER: return` guard. Therefore even a BACKTEST tick mutates a PAPER-labeled EO field, while the `today_trades = []` reset at `:1953` is inside the PAPER-guarded block — so `_today_trades` and `_last_daily_summary_date` are updated on different branches of the same method.
- **Inertness proof:** In BACKTEST, `_today_trades` is only ever appended inside the PAPER-guarded branch of `_evaluate_exits:1641` (`if _mode == PAPER`), so `_today_trades` stays `[]` for the entire backtest run. No reader in BACKTEST consults `_last_daily_summary_date` for a trading decision; it is purely an alert-dedup latch. The stray write therefore has no effect on trading outcomes.
- **Decision:** Fix it (write `_last_daily_summary_date` only inside the PAPER branch, when actually emitting) **when `AlertingCoordinator` is actually built** — not as a standalone `bot_engine.py` change now. Recorded here as a known, deliberately-deferred fix, not a contested boundary.

---

## 6. Not in this document

- No coordinator code, no file creation beyond this one, no change to `core/bot_engine.py` or any other production file.
- No wiring, no `BotFactory` changes, no DI container changes.
- No change to the 7 ordering dependencies, the R3 `PortfolioDecisionState`/`FillBarRegistry` contracts, or the 3 flagged fields' fill-bar anchoring (R3 §3.4 pinned obligation).
- No change to OQ-4's closed FCFS exposure policy (remains sequential; a fairness variant stays a separate Pillar II investigation by explicit decision) or OQ-8's `FillBarRegistry` placeholder (remains unimplemented — this doc names who would own it, not how it works).
- No config, ML, notifier, or strategy-layer redesign.
- No sequencing-code extraction plan or ordering — that is the next step after this design is reviewed.

