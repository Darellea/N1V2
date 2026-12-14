# N1V2 Architecture Map

> **Read-only, literal-code-derived architecture map of N1V2.**
> Status: **DRAFT / UNCOMMITTED.**
> Source baseline: git HEAD `21b946f` on `main` (2026-08-15).
> No source, config, test, dataset, model, or documentation file was modified
> while producing this map. The only repository change is this file itself.

## 0. Evidence conventions

| Tag | Meaning |
|---|---|
| `file.py:line` | literal call-site / definition reference |
| `commit XXXXXX` | git history reference (short hash) |
| **ACTIVE** | reachable and consequential under current config |
| **INERT** | present but not reachable / not consumed in current wiring |
| **OFFLINE** | intentionally excluded from the trading path by design |
| **HISTORICAL** | describes a past state, documented, no longer current |

Where a claim is inference rather than literal code it is explicitly labelled `[inference]`.

---

## 1. Executive System Map

### 1.1 Entry points

`main.py` is the only top-level entry (`asyncio.run(main())`, `main.py:353`).

| Mode | Wiring | Runtime loop |
|---|---|---|
| `backtest` | `BotFactory.create(BACKTEST)` (`core/factory.py:71`) | `BotEngine.start()` → `_backtest_loop()` directly (`main.py:274-284`, `bot_engine.py:344-345`) |
| `optimize` | `BotFactory.create(OPTIMIZE)` → `OptimizerEngine` repeats `BacktestEngine.run` trials (`optimizer/engine.py:60`, `main.py:250-267`) | same `_backtest_loop()` per trial |
| `paper` / `live` | `BotFactory.create` → `BotEngine.start()` + FastAPI server concurrently (`main.py:286-350`) | `_bar_polling_loop()` (`core/bot_engine.py:980`) + `_live_paper_loop()` (`core/bot_engine.py:559`) |

`BacktestEngine.run()` (`backtest/engine.py:41-133`) is a **thin wrapper** used
by the optimizer/API paths; `python main.py --mode backtest` bypasses it and
calls `BotEngine._backtest_loop()` directly.

### 1.2 Component wiring (BotFactory)

`BotFactory.create` (`core/factory.py:71-299`) builds the whole graph in order:
`EventBus` → `HealthRegistry` → `RateLimiter` → exchange client (Bybit LIVE /
Binance PAPER, `:115-122`) → `IdempotencyRegistry` (`:112`) → `FeatureEngineer`
→ `PredictionCache` → `RegimeClassifier` → `SignalFilterModel` → `MLPredictor`
(`:124-149`) → load `models/signal_filter.joblib` if present (regime artifact
**not** loaded, `:151-167`) → `CircuitBreaker` → sizer/stop-calculator (via
`_build_sizer`/`_build_stop_calculator`) → `RiskManager` → `MLConfidenceFilter`
→ `SignalCombiner` → data loader/cache/feed → executor → `PortfolioTracker` →
`ComponentWatchdog` → `BotEngine` (`:276-294`).

`_build_sizer` (`:306-318`): `config.risk.sizing_algorithm` in
`{kelly, fixed_fractional, volatility_adjusted}` — default **`kelly`**.
`_build_stop_calculator` (`:321-335`): `{atr, fixed_pct, trailing}` — default **`atr`**.
`_build_executor` (`:338-360`): BACKTEST/OPTIMIZE → `BacktestExecutor`; PAPER →
`PaperExecutor`; LIVE → `LiveExecutor` (requires exchange client).
`_load_strategies` (`:363-417`): dynamically imports FQCNs from
`config.strategy.enabled_strategies` and calls `validate_config()`.

### 1.3 Top-level runtime graph (current, production path)

```mermaid
flowchart TD
    DATA["Historical bars: historical_data/&lt;ex&gt;/&lt;SYM&gt;/4h.parquet (backtest)<br/>OR exchange fetch_ohlcv (live/paper)"]
    DATA --> LOOP
    LOOP["BotEngine loop<br/>backtest: _backtest_loop timestamp-union 822-896<br/>live/paper: _bar_polling_loop → EVENT_NEW_BAR → _live_paper_loop"]
    LOOP -->|"0. fill queued entries at next-bar open"| FILL["BacktestExecutor.process_pending (maker-fee)"]
    FILL --> POSOPEN["PortfolioTracker.open_position"]
    LOOP -->|"1. exits first"| EXIT["_evaluate_exits (SL before TP, ATR slip on SL)"]
    LOOP -->|"2. mark-to-market + trailing"| MARK["update_prices / update_trailing_stop"]
    LOOP -->|"3. signals"| PROCESS["_process_bars"]
    PROCESS --> CB["CircuitBreaker.check (per-bar)"]
    PROCESS --> ML["MLPredictor.predict<br/>21 features → feature_hash → cache<br/>→ RegimeClassifier (direct rule) + SignalFilterModel (RF) P(win)"]
    ML --> CTX["SignalContextBuilder.build"]
    CTX --> STRATS["8 strategies (asyncio.gather)"]
    STRATS --> SIG["TradingSignal (frozen, ml_prediction in metadata)"]
    SIG --> FILTER["MLConfidenceFilter (min_ml_confidence)"]
    FILTER --> COMB["SignalCombiner (dedup, sort by blended_confidence)"]
    COMB --> PS["_process_signal per approved signal"]
    PS --> STOPS["RiskManager.compute_stops (ATR)"]
    PS --> RISK["RiskManager.evaluate (CB / exposure / max-open / R:R)"]
    PS --> SIZE["RiskManager.size_position (KellySizer, per-symbol R-history)"]
    PS --> REPL["existing-position gate / signal_replacement"]
    PS --> ORD["_submit_order_with_retry (bot_engine.py:1282-1328)"]
    ORD --> EXEC["Backtest/Paper/Live executor"]
    EXEC -->|"backtest: PENDING queued"| PEND["BacktestExecutor._pending_orders"]
    PEND --> FILL
    EXEC -->|"instant fill"| POSOPEN
    POSOPEN --> MARK
    MARK --> EXIT
    EXIT -->|closure| CLOSE["PortfolioTracker.close_position<br/>→ R-multiple, _closed_trades"]
    CLOSE --> REPORT["BacktestReportGenerator → JSON/CSV/HTML + data manifest"]
    CLOSE --> KELLY["_r_history_by_symbol → next sizing"]
```

Section 2 walks this per-signal; section 3 walks the backtest subtleties;
section 6 isolates the ML path.

---

## 2. End-to-End Runtime Pipeline (per candidate trade)

Complete lifecycle of one candidate trade. "Active?" refers to current config.

| # | Stage | File / Function | Key input → output | State mutation | Active? | Economic effect |
|---|---|---|---|---|---|---|
| 1 | Bar ingested | `data/loader.py:52` fetch (backtest) / `bot_engine.py:1022` fetch_ohlcv (live/paper) | symbol×timeframe, [start,end] → ascending `List[OHLCV]` UTC | none (pure read) | YES | defines bar window |
| 2 | Bar buffer / warmup | `bot_engine.py:720` deque(maxlen=200); `BACKTEST_WARMUP_BARS=50` (`:95`) | OHLCV → buffered list | `_bar_buffers` | YES; warmup bars skip pipeline | no trades in first ~50 bars/pair |
| 3 | Fill queued entries (backtest) | `bot_engine.py:822-856` + `backtest.py:211-264` | pending + bars → `ExecutionReport` FILLED @ `bars[-1].open` | `_pending_orders` pop | YES (backtest) | **entry price = next-bar open**; fee = open×size×maker (0.02%) |
| 4 | Exit eval | `bot_engine.py:1514-1653` `_evaluate_exits` | position + bar OHLC → exit flag + fill price | via tracker close/reduce | YES | SL at stop+ATR-slip (taker); TP at exact price (maker) |
| 5 | Mark-to-market / trailing | `tracker.py:408-429`; `update_trailing_stop` `:435-505` | price map / ATR → unrealised PnL | `_positions` (replace) | trailing INERT (stop_calculator="atr") | equity path → CB/drawdown |
| 6 | Circuit breaker per-bar | `risk/circuit_breaker.py:44-63` | `AccountSnapshot` → `CircuitBreakerResult` | CB state | YES | hard trip blocks; 0.5/0.25 size multipliers |
| 7 | ML inference (once per bar via dummy NEUTRAL signal) | `ml/serving/predictor.py:53-147` | bars + dummy signal → `MLPrediction` | prediction cache | YES | confidence/regime feed stages 8-16 |
| 8 | Signal context | `strategy/context.py:15-125` | bars + snapshot + MLPrediction → `SignalContext` | none | YES | correlation_id = `strategy-{sym}-{tf}-{feature_hash[:12]}` |
| 9 | Strategy signal generation | `strategy/base.py:79-127` → 8 impls (§4) | `SignalContext` → `TradingSignal` | EVENT_SIGNAL_GENERATED | YES | — |
| 10 | ML-confidence filter | `strategy/signals/filter.py:34-88` | signals → signals (gate) | drops | YES but **INERT at min_ml_confidence=0.0**; direction==0 check never fires | none today |
| 11 | Combiner (dedup) | `strategy/signals/combiner.py:28-76` | filtered → dedup `(symbol, signal_type)` keep max `blended_confidence`, sort desc, cap 10 | none | YES | **priority = blended_confidence desc wins exposure budget** |

| 12 | Stop calculation | `risk/manager.py:245-269` `compute_stops` → `risk/stops.py:52-123` `ATRStopCalculator` | signal + bars → `StopLevels`: SL = entry ± ATR×`atr_multiplier`; TP = entry ± ATR×mult×`min_reward_risk_ratio` | none | YES (`stop_calculator="atr"`) | stop distance drives sizing; ATR floor 0.5% if ATR=0 (`stops.py:73-82`) |
| 13 | Risk evaluation | `risk/manager.py:40-203` `evaluate` | signal + `AccountSnapshot` + stops → `RiskDecision` | CB state (via `CircuitBreaker.check`) | YES | gates: CB trip, `total_exposure_pct >= max_total_exposure_pct` (0.6), `open_position_count >= max_open_positions` (10), R:R gate via `min_reward_risk_ratio` (2.0) |
| 14 | Enrich metadata with stop prices | `bot_engine.py:1360-1365` `dataclasses.replace` | signal → `metadata["stop_price"]`, `["take_profit_price"]` (str) | none (new signal copy) | YES — required by sizers (`sizing.py:149-154, 192-197`) | — |
| 15 | Position sizing | `risk/manager.py:205-243` → `risk/sizing.py:31-167` `KellySizer` | signal + **per-symbol** `AccountSnapshot(symbol)` (`bot_engine.py:1369`) + decision → Decimal units | none | YES (`sizing_algorithm="kelly"`) | size = risk_amount / risk_distance, capped by `max_position_size_pct × initial_cash` (`sizing.py:145-167`) |
| 16 | Existing-position gate / replacement | `bot_engine.py:1393-1447`; `_signal_qualifies_for_replacement` `:2011-2059` | signal + `Position` → keep/replace | close old position (reason `signal_replacement`) | YES (config on, delta 0.03, min-hold 2 bars) | replaces position; see §11 |
| 17 | Order submission | `bot_engine.py:1282-1328` `_submit_order_with_retry` | signal, size, stops, entry_bar_index → `ExecutionReport` | idempotency registry, executor state | YES (retry 1s/2s/4s on retryable `ExecutionError` only) | — |
| 18 | Track position or queue | `bot_engine.py:1449-1477` + `tracker.py:98-183` `open_position` | report + signal + stops + entry_bar_index → `Position` | `_positions`, cash side-aware (LONG debit, SHORT credit, `tracker.py:129-143`) | YES; backtest PENDING queued instead | — |
| 19 | Fill (backtest pending → next bar) | `_backtest_loop` `process_pending` (`:823-850`) | `ExecutionReport` FILLED @ next open | `_positions`; `_backtest_fill_bar_by_symbol[sym]=idx` | YES | entry price = next-bar open |
| 20 | Per-bar exit evaluation | `bot_engine.py:1514-1653` (backtest) / `:598` (live/paper newest bar) | position + bar OHLC | close/reduce | YES | see §13 |
| 21 | Close / realise R | `tracker.py:241-368` `close_position` | reason ∈ {stop_loss, take_profit, partial_take_profit, signal_replacement, backtest_end} → realized PnL + R-multiple | `_r_history`, `_r_history_by_symbol`, `_closed_trades`, `_cash` | YES | **R-multiple feeds Kelly sizing of future trades** (§12) |

Note on stage 13 ordering: `compute_stops` is called **before** `evaluate` so the
R:R gate can use the computed stops (`bot_engine.py:1336-1339`).

---

## 3. Backtest Execution Pipeline

### 3.1 Loop structure

`_backtest_loop()` (`core/bot_engine.py:669-974`) is the real backtest path:

1. **Pre-fetch** all bars for every (symbol, timeframe) (`:726-754`).
2. **Sorted union** of distinct timestamps — one global tick axis (`:766-768`).
3. **Per-pair timestamp → bar** index, O(1) lookup (`:773-775`).
4. **Main loop** — for each timestamp, for each symbol (**config order**), for
   each timeframe:
   - append bar to `bar_buffers[key]` (deque, maxlen=200) (`:814-815`)
   - `process_pending(bars[:idx+1], symbol)` — fill queued entries at the
     current bar's **open** (`:823-850`); on fill open the position with
     `entry_bar_index = signal_bar_index` (`:840-843`) and store the fill bar
     in `_backtest_fill_bar_by_symbol[symbol] = idx` (`:844-850`)
   - `_evaluate_exits(bar)` — SL/TP against bar OHLC **before** new signals (`:859`)
   - trailing stop update (gated on `stop_calculator == "trailing"`) (`:864-877`)
   - `update_prices` — mark-to-market (`:878-880`)
   - `executor.set_bars(all_bars[key][: idx + 1])` — no look-ahead (`:883-884`)
   - `self._current_per_symbol_bar_index = idx` (`:889`)
   - `_process_bars(list(bar_buffers[key]))` (`:891`)
5. One `AccountSnapshot` after all pairs at the timestamp (`:894-896`).
6. End of window: force-close open positions at last bar `close`, reason
   `backtest_end` (`:901-929`), final snapshot, report (`:942-967`).

### 3.2 Fill-price / fee matrix (entry vs exit asymmetry)

| Path | Price | Fee | Evidence |
|---|---|---|---|
| Entry (queued, backtest) | **next-bar `open`** | `maker_fee_pct` (0.02%) | `backtest.py:241-243, 248` |
| Stop-loss exit | SL trigger price **minus ATR(14)×`backtest_slippage_atr_multiplier`** (adverse) | `taker_fee_pct` (0.06%) | `bot_engine.py:1597-1611, 1618-1622` |
| Take-profit exit | **exact trigger price**, no adverse slippage (limit-like) | `maker_fee_pct` | `bot_engine.py:1613-1622` |
| Partial take-profit | exact trigger price | maker | `bot_engine.py:1582-1588`; `tracker.py:184-239` |
| Replacement close | `signal.current_price` (signal-bar close) | taker | `bot_engine.py:1399-1410` |
| Force-close at end | last bar `close` | taker | `bot_engine.py:918-929` |
| Live/paper entry (PaperExecutor) | current close ± ATR×mult (adverse) | taker | `paper.py:57-80` |

The asymmetry is documented in both `backtest.py:3-24` and
`bot_engine.py:1521-1534`: entries are patient limit orders (next open, maker,
no adverse selection), stop-losses are market orders (adverse slippage +
taker), take-profits are limit orders (exact price + maker).

### 3.3 Signal bar vs fill bar vs wall-clock anchors

| Element | Meaning | Set where |
|---|---|---|
| `Position.entry_bar_index` (exported) | **SIGNAL bar** — per-symbol bar counter at which the strategy fired | `bot_engine.py:1454-1457, 1466-1469`; pending path carries `pending.entry_bar_index` (`backtest.py:261`) → `bot_engine.py:833-843` |
| `_backtest_fill_bar_by_symbol` | per-symbol **FILL bar** — used only by the replacement min-holding veto | `bot_engine.py:844-850, 2036-2038` |
| `_current_bar_index` | global tick index over the timestamp union | `bot_engine.py:797` |
| `_current_per_symbol_bar_index` | per-pair bar counter at last `_process_bars` call | `bot_engine.py:889` |
| `Position.opened_at` | **simulated wall-clock** (`report.timestamp = datetime.now(UTC)`) — NOT the entry bar's market time | `tracker.py:161`; warning note `tracker.py:332-336` |
| closed-trade `close_time` | `datetime.now(UTC)` — run-time at close | `tracker.py:327` |
| `ExecutionReport.timestamp` | `datetime.now(UTC)` | `backtest.py:257`; `paper.py:105` |

> The tracker carries an explicit warning (`tracker.py:332-336`, commit `031e806`):
> *"in backtest mode, opened_at is SIMULATED WALL-CLOCK time … Do NOT use it for
> temporal ordering or retroactive analysis — entry_bar_index is the correct
> field for that."* This is the current corrected state after commit `ad0499f`
> ("record SIGNAL bar (not fill bar) in Position.entry_bar_index").

### 3.4 Pending-order mechanics (backtest)

- Pending orders live in `BacktestExecutor._pending_orders` (`backtest.py`),
  keyed by `signal.idempotency_key`, storing `(signal, size, stops, entry_bar_index)`.
- `process_pending(bars, symbol)` (`backtest.py:211-264`) fills only the given
  symbol's orders at `bars[-1].open`, creates the FILLED report, pops the entry,
  returns `(report, signal, stops, signal_bar_index)` for the engine to open.
- `clear_pending()` runs once before the backtest loop (`bot_engine.py:780-782`)
  so optimizer trials start clean.
- In live mode, `LiveExecutor.process_pending` (`live.py:222-243`) drains
  late-filled entries after `submit_order` timed out (H-10); `bot_engine._on_order_filled`
  (`:1717-1751`) reconciles them into positions with `entry_bar_index=0`.

### 3.5 Backtest wall-clock metadata

Backtest reports do **not** carry a simulated clock: `BacktestResult.created_at`
(`simulator.py:44`) and every `AccountSnapshot.timestamp`
(`tracker.py:592`) are `datetime.now(UTC)` **run-time**. The only market-time
anchor in a trade record is `entry_bar_index` (signal bar) and the
`bar_timestamp` on the original `TradingSignal` (not persisted in the closed
trade record). This is the single largest temporal-semantics hazard for any
research dataset built from closed trades (§9, §18).

---

## 4. Strategy Architecture

All 8 strategies extend `BaseStrategy` (`strategy/base.py:20`) and share the
same skeleton inside `generate_signals`:

```
context → indicator computation → regime check → entry condition
→ ml_confidence = direction-aware (1−P(up) for SHORT) → blended confidence
→ SignalStrength bands → TradingSignal(metadata={ml_prediction, blended_confidence, indicators})
```

All compute `blended_confidence = technical_confidence × (1 − ml_weight) + ml_confidence × ml_weight`
(ml_weight default 0.3). `technical_confidence` is capped to [0,1]; strength is
WEAK < 0.40 ≤ MODERATE < 0.70 ≤ STRONG. Regime `UNKNOWN` applies a 0.5
confidence penalty everywhere (except no trade at all in some veto states).

### 4.1 Strategy table

| Strategy | File | Entry signal | Directions | Technical confidence formula | Regime veto (current code) | ML interaction | Notes |
|---|---|---|---|---|---|---|---|
| **ATRBreakout** | `strategy/impls/atr_breakout.py` | close breaks above/below lookback range ± ATR (`:110-125`) | LONG/SHORT | `min(excess / ATR, 1)` (`:143-147`) | hard veto `RANGING` (`:82-83`); UNKNOWN → 0.5 | `_is_ml_contradicting` (inert) + blend | metadata: `{atr, range_high/low, upper/lower_threshold}` |
| **Bollinger** | `strategy/impls/bollinger.py` | price crosses back inside bands (`:92-125`) | LONG/SHORT | `min(\|distance\| / half_range, 1)` (`:137-148`) | **no veto** — only UNKNOWN→0.5 (RANGING veto removed, commit `8bcd5b7`) | blend | metadata: `{upper, middle, lower, band_width}` |
| **Donchian** | `strategy/impls/donchian.py` | close breaks N-bar high/low (current bar excluded) (`:110-121`) | LONG/SHORT | `min(excess / ATR, 1)` (`:140-144`) | **no veto** — only UNKNOWN→0.5 (RANGING veto removed, commit `a3cc13c`) | blend | metadata: `{dc_upper, dc_lower, dc_mid, channel_width}` |
| **EMACross** | `strategy/impls/ema_cross.py` | fast EMA crosses slow EMA (`:103-104`) | LONG/SHORT | `min(pct_spread × 10, 1)` (`:124-126`) | hard veto `RANGING`, `VOLATILE` (`:79-80`) | blend | metadata: `{ema_fast, ema_slow, spread_pct}` |
| **MACD** | `strategy/impls/macd.py` | MACD line crosses signal line (`:118-124`) | LONG/SHORT | `min(hist_magnitude × 4 / ATR, 1)` (`:149-153`) | hard veto `RANGING`, `VOLATILE` (`:83-84`) | blend | metadata: `{macd_line, signal_line, histogram}` |
| **OBV** | `strategy/impls/obv.py` | OBV crosses its EMA (`:103-105`) | LONG/SHORT | `min(spread / spread_std, 1)` (20-window std of OBV-EMA spread, `:120-128`) | hard veto `VOLATILE` (`:74-75`) | blend | metadata: `{obv, obv_ema, obv_spread}` |
| **RSI** | `strategy/impls/rsi.py` | RSI crosses above oversold / below overbought (`:100-114`) | LONG/SHORT | `max(distance/oversold, 0)` or `distance/(100−overbought)`, capped (`:128-137`) | hard veto `TRENDING_UP`, `TRENDING_DOWN`, `VOLATILE` (`:82-83`) | blend | metadata: `{rsi, oversold, overbought}`; confidence-sign defect fixed in commit `fcba66c` |
| **VWAPPullback** | `strategy/impls/vwap_pullback.py` | price was extended beyond VWAP then pulls back (`:110-137`) | LONG/SHORT | `min(excess_over_threshold / (ATR/VWAP), 1)` (`:155-159`) | hard veto `VOLATILE` (`:87-88`) | blend | metadata: `{vwap, distance_pct, prior_distance_pct}` |

### 4.2 Common signal construction

Every strategy builds its own `idempotency_key` with
`sha256(f"{strategy_id}|{symbol}|{signal_type.name}|{bar_timestamp.isoformat()}")`
matching `TradingSignal.generate_idempotency_key` (`infrastructure/signals.py:90-100`).
`bar_timestamp = context.bars[-1].timestamp` (data-derived, never wall-clock);
`created_at = datetime.now(UTC)`. `amount = Decimal("1")` (placeholder — actual
size comes from the sizer). All catch exceptions and return `[]` (never raise).

### 4.3 Strategy lifecycle

`validate_config()` is called by `BotFactory._load_strategies` at wiring time
(`factory.py:393`); `generate_signals_guarded` raises `StrategyError` if not
validated (`base.py:90-94`) and publishes `EVENT_SIGNAL_GENERATED` after every
cycle (`base.py:113-125`).

### 4.4 Shared-state note

Strategies are **stateless across bars** — all state lives in
`PortfolioTracker` (positions, R-history, equity) and `CircuitBreaker`. The
only per-strategy runtime state is the config object. Strategy decisions are
therefore coupled **only through shared portfolio/risk state** (§10).

---

## 5. Regime Architecture

### 5.1 Current production regime source

Regime comes exclusively from `MLPrediction.regime`, produced by
`ml/models/regime.py:44-98` `RegimeClassifier.detect()` — a **direct rule**, not
a model (commit `e30971f` replaced the regime RandomForest for the serving path):

```
features = FeatureEngineer.compute(bars)          # 21 cols, float32
adx = last[col 15]  (ADX_14)                       # engineer.py:36, 182-194
vol = last[col 20]  (realized_volatility)          # engineer.py:41, 233-237
pct = (close[-1] − close[-21]) / close[-21]        # regime.py:75-78

if adx > regime_adx_threshold (25.0):
    trending_up/down by sign of pct                 # regime.py:87-91
elif vol > regime_volatility_threshold (0.03):
    VOLATILE                                        # regime.py:93-94
else: RANGING
```

`model_version = "direct-rule-v1"` (`regime.py:41`). It mirrors the *training*
label rule in `ml/training/dataset.py:363-404`. It never returns UNKNOWN for a
non-empty feature matrix (only for empty input, `regime.py:66-67`).

The rule's thresholds are configurable: `config.ml.regime_adx_threshold`
(default 25.0, `models.py:204`) and `config.ml.regime_volatility_threshold`
(default 0.03, `models.py:205`).

**Dead alternative:** `strategy/regime/detector.py` `RuleBasedRegimeDetector`
(SMA20/50 cross + ATR gate) and `strategy/regime/rules.py`
`RegimeRuleClassifier` exist but are **never imported by the runtime** — only by
tests. INERT.

### 5.2 Where regime is attached

```
RegimeClassifier.detect(bars) ──► MLPrediction.regime (string)
      │
      ▼
MLPredictor.predict ──► SignalContextBuilder.build
      │                 context.regime = RegimeLabel(ml_prediction.regime)  (context.py:107)
      ▼
All 8 strategies read context.regime
```

### 5.3 Regime → strategy behavior (current code)

| Regime state | ATRBreakout | Bollinger | Donchian | EMACross | MACD | OBV | RSI | VWAPPullback |
|---|---|---|---|---|---|---|---|---|
| TRENDING_UP | trade | trade | trade | trade | trade | trade | **veto** | trade |
| TRENDING_DOWN | trade | trade | trade | trade | trade | trade | **veto** | trade |
| RANGING | **veto** | trade | trade | **veto** | **veto** | trade | trade | trade |
| VOLATILE | trade | trade | trade | **veto** | **veto** | **veto** | **veto** | **veto** |
| UNKNOWN | 0.5 penalty | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |

Veto status: **active** = hard `return []` in the listed cells. The ML
contradiction veto `_is_ml_contradicting` (`base.py:132-150`) is **intentionally
inert** (always returns False; docstring explains direction is fake — §6).
Historical veto experiments (Donchian `a3cc13c`, Bollinger `8bcd5b7`) removed
RANGING vetoes after measurement; the current code reflects that decision.
RSI is the only strategy with an up/down veto, making it a strict mean-reversion
regime player.

---

## 6. Current ML Architecture

### 6.1 Production inference path

```mermaid
flowchart LR
    BARS["bars (symbol, timeframe)"] --> ENG["FeatureEngineer.compute → (n,21) float32"]
    ENG --> HASH["feature_hash = sha256(last feature row as str) — predictor.py:68-70"]
    HASH --> CACHE{"PredictionCache.get(feature_hash)"}
    CACHE -->|hit| DONE["MLPrediction (cached)"]
    CACHE -->|miss| INFER["_run_inference (predictor.py:149-170)"]
    INFER --> REG["RegimeClassifier.detect — direct ADX/vol rule (ml/models/regime.py)"]
    INFER --> SF["SignalFilterModel.filter — predict_proba P(class 1) (ml/models/signal_filter.py:75-112)"]
    REG --> PRED["MLPrediction(direction, confidence, regime, model_version, feature_hash)"]
    SF --> PRED
    PRED --> CACHEPUT["PredictionCache.put (TTL 3600s, LRU 1000)"]
    PRED --> CTX["SignalContext.ml_prediction → strategies"]
```

### 6.2 What the current model is

- **Artifact loaded at startup:** `models/signal_filter.joblib` if present
  (`factory.py:156-167`). **Verified contents** (read-only joblib inspection,
  2026-08-15): `RandomForestClassifier`, 21 features, classes `[0,1]`,
  `model_version = "2026-07-03T06:33:10Z"`.
- **What it predicts:** a binary signal-quality score — `P(class 1)` where
  class 1 is "strong forward return + directional consistency + volume
  confirmation" from the training label (`ml/training/dataset.py:406-472`).
  It scores **every bar** (not only strategy-triggered bars).
- **Where `predict_proba` is called:** `ml/models/signal_filter.py:103`
  (via `_predict_proba_safe`, `:21-36`), inside `asyncio.to_thread`.
- **What the probability becomes:** `SignalFilterModel.filter` returns
  `float(proba[0][-1])` clamped to [0,1] (`predictor.py:168`). This is
  `MLPrediction.confidence`.

### 6.3 The `direction` field is NOT a model output

`predictor.py:123`: `direction = 1 if signal.signal_type == SignalType.LONG else -1`.
The engine passes a **NEUTRAL dummy signal** (`bot_engine.py:1205-1224`) →
`direction` is pinned to **-1** for every bar. Consequences:

- The `MLConfidenceFilter` drop for `direction == 0` (`filter.py:63-70`) can
  never fire in production.
- The contradiction veto `_is_ml_contradicting` is intentionally disabled
  (`base.py:141-149`) — re-enabling it would need a real directional model.

### 6.4 Who consumes ML values (economic vs metadata)

| Value | Consumer | Effect | Economically consequential? |
|---|---|---|---|
| `confidence` (raw) | `Position.entry_confidence` (`tracker.py:163-165`) → replacement delta (`bot_engine.py:2024`) | raises replacement bar | **YES** (§11) |
| `confidence` (raw) | `MLConfidenceFilter` gate | no-op at `min_ml_confidence=0.0` | no today |
| `confidence` (direction-aware) | strategies → `blended_confidence` | combiner priority + signal existence (blend = 0 drops signal) | **YES** (dedup/priority) |
| `regime` | `context.regime` → strategy vetoes + UNKNOWN penalty | blocks/reduces signals | **YES** (§5) |
| `direction` | filter + contradiction veto | inert | no |
| `model_version` | log/metadata only | — | no |
| `feature_hash` | cache key + `correlation_id` | — | no |

### 6.5 What does NOT affect trading (inert ML pathways)

- `regime_classifier.joblib` + `.bak` on disk (`models/`) — **not loaded** by
  factory (`factory.py:152-154` comment).
- `ml/features/multi_timeframe.py`, `cross_asset.py`, `store.py`, `loader.py` —
  **diagnostics/tests only**.
- `ml/training/*` — **OFFLINE** by design (never imported in LIVE/PAPER).
- `min_ml_confidence` config — currently 0.0.
- `regime` used for sizing multiplier only inside `VolatilityAdjustedSizer`
  (`sizing.py:290-302`) which is **not the default sizer** (INERT).

### 6.6 Model provenance / reproducibility gap

The artifact's `model_version` is the **save timestamp** (`trainer.py:214`),
not a hash of data/config. No training-provenance manifest exists for
`signal_filter.joblib` beyond the timestamp. The training script
(`scripts/train_models.py`) trains RandomForests for **both** regime and signal
filter, but only the signal filter is served — so the committed trainer and the
served regime classifier (direct rule) are now **out of sync** with the
training pipeline (a documented contradiction, §16).

---

## 7. Planned V1 Meta-Model Architecture (CLOSED — NO_SKILL)

**Do not conflate with §6.** The V1 meta-model is a separate research track,
governed by `docs/ml_meta_model_contract_v1.md` (53KB), whose Phase 6A
evaluation ran 2026-08-15 and returned **`NO_SKILL`**; the track is **closed**
at HEAD (`commit 21b946f`, "close ML meta-model V1 track — Phase 6A NO_SKILL").

```mermaid
flowchart TD
    SIGNAL["Strategy candidate (entered trade)"] --> X["Feature vector X (21 recomputed OHLCV features at entry_bar_index)"]
    STATE["Entry-time state"] --> X
    X --> META["V1 meta-model (frozen: RF n_est=100, depth=8, balanced, seed 42)"]
    META --> PROB["P(WIN) = P(r_multiple > 0)"]
    PROB --> GATE["Accept / Reject (kill-criteria AUC gate)"]
    GATE --> RISK["Existing risk / Kelly (OUT of V1 scope)"]
```

### 7.1 Contract decisions (frozen)

| Item | Decision | Evidence |
|---|---|---|
| Dataset scope | **Entered trades only**; counterfactual/rejected-signal rows are a HARD BOUNDARY (out of scope) | contract §4 (`ml_meta_model_contract_v1.md:77-79`) |
| Label | binary `y = 1 if r_multiple > 0 else 0` | contract §6.3; `phase4_baseline_report.md:52` |
| Features | 21 recomputed OHLCV features at-or-before `entry_bar_index` | contract §2.1, `:23-29` |
| `blended_confidence` | **EXCLUDED** (absent in 2/8 strategies) | contract §9.1, `:347-351` |
| per-strategy `indicators` | **EXCLUDED** (non-uniform schema) | contract §9.2, `:353-355` |
| `volume_ratio` | kept in the 21 (corr 0.0266 gate passed) but flagged tautological vs the training label | contract §2.1 caveat `:29`; `phase4_baseline_report.md:37` |
| Forbidden responsibilities | sizing, stops, targets, exits, signal replacement, portfolio optimization | contract §3, `:70-74` |
| Kill criteria | mean walk-forward AUC ≤ 0.55 AND every fold CI ∋ 0.50 → STOP | contract §6, `:239-243` |

### 7.2 Execution history (evidence, current)

| Phase | Outcome | Artifact |
|---|---|---|
| Phase 3 (corrected dataset) | 604 entered trades, 239 WIN / 365 LOSS; `backtest_end` rows excluded; reasons: stop_loss 289, signal_replacement 169, take_profit 146 | `reports/ml_meta_model/v1_dataset.parquet` (corrected) vs `v1_dataset_LEAKED.parquet` (pre-`ad0499f` fill-bar bug) |
| Phase 4 baseline | single grouped chronological split (train 470 / test 134, cutoff entry_bar_index 7777); test **AUC 0.4433** (informational only) | `phase4_baseline_model.py`, `phase4_baseline_report.md`, `v1_baseline_model.joblib` |
| Phase 6A walk-forward | 4 chronological non-overlapping folds on the shared entry_bar_index axis; mean AUC **0.506**, median 0.498; every fold CI ∋ 0.50; **NO_SKILL** → Phase 7 not unlocked | `reports/ml_meta_model/phase6a_walkforward/` (`phase6a_report.md:183-205`) |

The corrected dataset was verified leak-free: features computed strictly at-or-
before each entry bar; every `(symbol, entry_bar_index)` maps to exactly one
feature vector; no holdout-region bars touched (max entry_bar_index 10290 <
holdout boundary 10315). (`phase6a_report.md:10-34`.)

---

## 8. Entry-Time Information Boundary

What is genuinely available at each lifecycle point, and what is commonly
confused:

| Field | SIGNAL time | FILL time | DURING position | EXIT time | REPORT time |
|---|---|---|---|---|---|
| 21 features (recomputed) | ✓ (bars ≤ signal bar) | ✓ | ✓ | ✓ | ✓ (needs entry_bar_index) |
| `TradingSignal.bar_timestamp` | ✓ (data) | carried on signal | carried | carried | carried (not persisted in closed trades) |
| `blended_confidence` | ✓ | ✓ | ✓ (entry value only) | ✓ | only via original signal, **not** in closed trades |
| `MLPrediction` (confidence/regime/hash) | ✓ | ✓ | ✓ (entry value only) | — | `entry_confidence` (raw ml confidence) only |
| `Position.entry_bar_index` | — | set | ✓ | ✓ | ✓ (closed trades) |
| fill bar (`_backtest_fill_bar_by_symbol`) | ✗ (future) | ✓ | — | — | not exported |
| `Position.opened_at` | ✗ | ✓ (simulated wall-clock) | ✓ | ✓ | ✓ (closed trades) |
| actual fill price / entry fee | ✗ | ✓ | ✓ | ✓ | ✓ (`entry_price`, `quantity`) |
| exit price / realized R / `reason` | ✗ | ✗ | ✗ | ✓ | ✓ |
| post-entry ML confidence | ✗ | ✗ | ✗ | ✗ | ✗ (no re-prediction at exit) |
| `close_time` | ✗ | ✗ | ✗ | ✓ (run-time wall-clock) | ✓ |

### 8.1 Commonly confused fields (explicit)

- **`opened_at`** = simulated wall-clock in backtest (`report.timestamp`),
  NOT the fill bar's market time (`tracker.py:161`, warning `:332-336`).
- **`close_time`** = `datetime.now(UTC)` at close — run-time, unsuitable for
  temporal ordering.
- **`entry_bar_index`** = per-symbol **signal** bar (since `ad0499f`), not fill
  bar; the fill bar is tracked separately but never exported.
- **`TradingSignal.created_at`** = `datetime.now(UTC)` (wall-clock), distinct
  from `bar_timestamp` (market time).
- **`reason`** is an exit label, never an ML input (contract §8d keeps
  `signal_replacement` handling open in the label spec).

---

## 9. Dataset / ML Research Pipeline

### 9.1 Conceptual flow → literal implementation

```
historical trades (closed-trades log) ──► entry_bar_index (signal bar) ──► historical OHLCV
    ──► entry-time feature reconstruction (21 features) ──► X + realized R
    ──► binary label y = 1(r_multiple > 0) ──► chronological walk-forward folds
    ──► train / predict / evaluate (AUC) ──► verdict
```

### 9.2 Committed research infrastructure (OFFLINE by design)

| Module | Purpose | Referenced by |
|---|---|---|
| `ml/training/dataset.py` | `DatasetBuilder` → per-symbol 80/20 temporal split, 21 features, `_label_regime` (`:363-404`), `_label_signal` (`:406-472`, forward 5 bars, threshold 0.008, directional consistency, volume confirmation — the **tautology** source) | `scripts/train_models.py`, tests |
| `ml/training/trainer.py` | `ModelTrainer` → RF for regime + signal filter, saves `{model, model_version=timestamp}` | `scripts/train_models.py`, tests |
| `ml/training/evaluator.py` | `ModelEvaluator` → accuracy + ROC-AUC | `scripts/train_models.py`, tests |
| `scripts/train_models.py` | CLI: build dataset → train → evaluate | — |
| `scripts/build_dataset.py` | Standalone parquet fetch from exchange (no N1V2 imports) | — |
| `ml/features/multi_timeframe.py` (7 features), `ml/features/cross_asset.py` (4 features, leave-one-out basket rework) | experimental feature generation | diagnostics scripts + tests only |
| `ml/features/store.py`, `ml/features/loader.py` | feature cache / dataset loader | tests only |

### 9.3 Experimental diagnostics (`scripts/diagnostics/`)

| Script | Purpose | Status |
|---|---|---|
| `triple_barrier_experiment.py` | HistGradientBoosting + manual isotonic calibration; expanding folds + 20% untouched holdout | experiment (base for others) |
| `feature_set_comparison.py` | 3-way old(21) / combined(21+13) / new(13) on same folds | committed report |
| `feature_rework_decisive.py` | 6 non-overlapping folds, BTC rework, gate a/b/c → **SHELVE** (mean exp −0.0287R) | committed report; no holdout run |
| `cross_fold_high_confidence_replication.py` | combined high-confidence band across folds → **NOT REPLICATED** | committed report |
| `fold3_threshold_sweep.py` | fold-3 trade-count explosion → threshold-placement artifact | committed report |
| `label_horizon_sweep(_v2).py`, `label_ablation_check.py`, `label_horizon_autocorr_check.py` | label-horizon research | output JSONs |
| `threshold_sweep_analysis.py`, `train_test_wfo_probe.py` | threshold / WFO probes | — |
| `regime_tag_analysis.py`, `regime_veto_batch/frequency/run.py`, `verify_claim5_regime_concordance.py` | regime veto experiments | HISTORICAL (vetoes since removed) |
| `btc_excluded_variant.py`, `auc_significance_check.py` | robustness checks for combined features | committed reports |
| `verify_claim4_mlweight_backtest.py` | ml_weight claim check | — |

### 9.4 The fill-bar / signal-bar indexing issue and current corrected path

- **Bug (HISTORICAL):** before `ad0499f`, `Position.entry_bar_index` recorded
  the **fill** bar. The V1 dataset built on that field therefore anchored
  features at the fill bar — misaligning entry-time features with the actual
  signal time and leaking up to (fill − signal) bars of forward information.
- **Fix (`ad0499f`):** `entry_bar_index` now records the **signal** bar
  (`bot_engine.py:1454-1469`); the fill bar is kept separately for the
  replacement veto (`:844-850`, `:2036-2038`).
- **Current corrected dataset:** `reports/ml_meta_model/v1_dataset.parquet`
  (604 rows, 239W/365L), built by `reports/ml_meta_model/build_dataset_corrected.py`
  (schema at `:183-191`: symbol, strategy, entry/fill bar indices, reason,
  r_multiple, label + 21 features). The leaked predecessor
  `v1_dataset_LEAKED.parquet` is retained only as a historical record.
- The current `ml/training/dataset.py` builder is the **older** pipeline (per-
  symbol 80/20 split, no entered-trade anchoring); it is not the V1 dataset
  source. The V1 dataset pipeline lives under `reports/ml_meta_model/`.

### 9.5 Boundary notes

- `ml/training/` is never imported during LIVE/PAPER (enforced by layer rules
  and by construction).
- Research scripts import each other (`feature_set_comparison.py` imports
  `triple_barrier_experiment as tbe`) and are **force-added** to git per
  `commit 2a1f865` — they are part of the committed record, not ephemeral.

---

## 10. Shared State and Coupling

### 10.1 Causal graph

```mermaid
flowchart TD
    A["Strategy A trade"] --> K["Kelly R-history (_r_history_by_symbol)"]
    A --> E["Equity / cash"]
    A --> X["Exposure (total_exposure_pct)"]
    A --> P["Open positions (per symbol)"]
    K --> B["Future Strategy B sizing (KellySizer)"]
    E --> B
    X --> B["Future Strategy B approval"]
    P --> B
    B --> RESULT["Different future population"]
```

### 10.2 The coupling channels (all literal)

1. **Exposure budget — first-come-first-served.** `RiskManager.evaluate` hard-
   rejects when `account.total_exposure_pct >= max_total_exposure_pct` (0.6)
   (`risk/manager.py:67-86`). Signals are processed in combiner order
   (blended_confidence desc) and symbol order (config order). Earlier signals
   consume the budget; later ones are rejected. Documented in
   `COMBINED_PORTFOLIO_INVESTIGATION.md`: 4,134 exposure rejections vs 156
   executed trades, OBV alone 2,142 rejections (51.8%) — a **HISTORICAL**
   measurement under an earlier confidence regime, but the mechanism is
   unchanged in current code.
2. **Kelly sizing depends on R-history.** `KellySizer` reads
   `account.win_count/loss_count/avg_win/avg_loss` (`sizing.py:57-98`) which
   come from closed trades (`tracker.py:54-60, 307-315`). Sizing is run on a
   **per-symbol** snapshot (`bot_engine.py:1369`) to reduce cross-symbol
   infection, but within a symbol every trade changes every later trade's size.
3. **Equity path.** Equity/mark-to-market affects `CircuitBreaker` peak/drawdown
   (`circuit_breaker.py:150-152`) and the exposure percentage denominator.
4. **Max-open-positions.** `account.open_position_count` (`risk/manager.py:89`)
   is a portfolio-wide cap of 10.
5. **Signal replacement.** One strategy's open position can be closed and
   replaced by another's signal (§11), changing `_r_history` and freeing /
   consuming exposure.
6. **Symbol iteration order.** `_backtest_loop` iterates symbols in config order
   (`config/default.json` order BTC, ETH, BNB, ADA, SOL); at each timestamp the
   first symbol's approvals consume the exposure pool first.

### 10.3 Population cascade

The documented phenomenon (`COMBINED_PORTFOLIO_INVESTIGATION.md`): a small
direct displacement (e.g., one strategy losing a trade to exposure rejection)
changes equity/R-history, which changes later sizings, which changes which
trades exist at all — a large downstream population shift. Current code still
has this property; the specific numbers in that report predate the confidence
formula fixes (Phase 2) and are not re-verified here (`[inference]` that the
magnitude changed with the new confidence distributions).

### 10.4 Account snapshots

`PortfolioTracker.snapshot()` (`tracker.py:515-595`) is the single source for
`AccountSnapshot`; `snapshot(symbol=...)` (`:536-547`) computes per-symbol
win/loss stats for the Kelly diagnostic. Snapshot timestamp is
`datetime.now(UTC)` (`:592`) — wall-clock, not bar time.

---

## 11. Position Replacement Architecture

```
new signal → existing position for symbol? → risk/sizing already done →
_signal_qualifies_for_replacement (bot_engine.py:2011-2059) →
  [1] config.signal_replacement_enabled (true)
  [2] new_conf >= existing.entry_confidence + min_confidence_delta (0.03)
  [3] backtest only: bars_held = current_per_symbol_bar_index − fill_bar >= min_holding_bars (2)
→ close existing at signal.current_price + taker fee (reason="signal_replacement")
→ fall through to open the new position
```

- **`entry_confidence`** is the raw `ml_prediction.confidence` captured at open
  (`tracker.py:163-165`). So the replacement gate compares the *current bar's*
  raw RF confidence against the *entry bar's* raw RF confidence — **ML is
  directly involved** in replacement.
- **Min-holding bars** are counted from the **fill** bar via
  `_backtest_fill_bar_by_symbol` (`bot_engine.py:2036-2038`), falling back to
  `existing.entry_bar_index`. This veto is **backtest-only** (`:2028`).
- The replacement close pays **taker** fee and uses `signal.current_price`
  (signal-bar close) as the fill price (`bot_engine.py:1399-1410`).
- If the new signal does not qualify, the signal is dropped
  (`_diag_dropped_existing_position`, `:1440`).

Economic note (HISTORICAL): `DIAGNOSTIC_REPORT.md` measured signal replacement
as Donchian's most profitable exit mechanism (90%+ of its profit, replacement
win rate ~90.9%, −$2,132 without replacements vs actual −$47). Those numbers
are from an earlier confidence/config state and are **not** re-verified here.
`exit_reason="signal_replacement"` must never be used as an ML input (contract
§8d keeps its label handling open).

---

## 12. Risk / Kelly / Sizing

### 12.1 Flow

```
signal → compute_stops (ATR) → evaluate (CB/exposure/max-open/R:R) →
size_position (KellySizer) → order
```

### 12.2 Kelly implementation (`risk/sizing.py:31-167`)

- **Blend**: linearly transitions from pure `FixedFractional` below
  `kelly_transition_start` (15 trades) to pure half-Kelly at/above
  `kelly_transition_end` (25 trades); inside the window it is
  `fixed×(1−w) + kelly×w` (`:61-84`). This replaced a bootstrap cliff
  (commit `385d4ad`).
- **Kelly fraction**: `f = (W×W_avg − (1−W)×L_avg) / (W_avg × L_avg)`; **half-Kelly**
  = `f × 0.5` (`:122-123`); capped to `[0, max_position_size_pct]` (`:125-126`).
- **Risk amount** = `position_fraction × portfolio.initial_cash` — **fixed
  capital base**, not account equity (`:145`, `:166`). This decouples sizing from
  path-dependence by design (comment: revisit before live).
- **Units** = `risk_amount / |entry − stop|` (`:162`); notional cap =
  `max_position_size_pct × initial_cash / entry` (`:165`).
- Fallbacks to FixedFractional if `avg_win`/`avg_loss` = 0 or fraction ≤ 0
  (`:102-117, 127-137`).

### 12.3 FixedFractional sizer (blend component, and standalone option)

`risk_amount = initial_cash × risk_per_trade_pct × size_multiplier`
(`:185-188`), units = risk_amount / risk_distance (`:224`), notional cap
(`:227`). `risk_per_trade_pct` default 0.02 (`defaults.py:40`).

### 12.4 VolatilityAdjusted sizer (INERT — not default)

Scales FixedFractional by `target_vol / realized_vol` and, only when
`config.ml.use_regime_scaling` is true, by a regime multiplier map
(trending 1.0, ranging 0.75, volatile/unknown 0.5) (`sizing.py:290-302`).
Selected only if `risk.sizing_algorithm == "volatility_adjusted"`.

### 12.5 Exposure / gates (active)

| Gate | Config | Manager line |
|---|---|---|
| Total exposure | `max_total_exposure_pct` 0.6 | `risk/manager.py:67-86` |
| Max open positions | `max_open_positions` 10 | `risk/manager.py:89` |
| Min R:R | `min_reward_risk_ratio` 2.0 (consumed by both manager gate and stop TP distance) | `manager.py` / `stops.py:91` |
| Max position size | `max_position_size_pct` 0.3 (sizer cap) | `sizing.py:165, 227` |
| Circuit breaker | `max_drawdown_pct` 0.1, `circuit_breaker_loss_streak` 3, `max_daily_loss_usdt` 1000 | `circuit_breaker.py:171-223` |

### 12.6 Circuit breaker (graduated)

`check()` (`circuit_breaker.py:44-63`) → `_check_all` (`:154-230`): daily-loss
hard trip → drawdown at 100% trips, 75% → multiplier 0.25, 50% → 0.5; loss
streak hard trip. `CircuitBreakerResult.size_multiplier` flows into the sizer
through `RiskDecision.size_multiplier` (`manager.py:...`, `sizing.py:183-186`).

### 12.7 Circular / stateful dependencies

`R-history → Kelly size → position PnL → R-history` (per symbol). The fixed
`initial_cash` base deliberately removes the equity leg (`[inference]` design
intent, per code comments `sizing.py:146,166,188,228,309`). Exposure gate
depends on current open positions, itself a function of prior sizing and
replacement decisions.

---

## 13. Exit Architecture

All exits route through `PortfolioTracker.close_position` / `reduce_position`,
which produce the **canonical closed-trade record** (`tracker.py:318-337`).

| Exit | Trigger | Price | Fees | Slippage | R effect | Active? |
|---|---|---|---|---|---|---|
| `stop_loss` | bar `low ≤ SL` (LONG) / `high ≥ SL` (SHORT); SL checked **before** TP (`bot_engine.py:1545-1552`) | SL price **minus ATR-slippage** (LONG) | taker | ATR(14)×mult adverse | realized loss ≈ −1R (minus slippage/fees) | YES |
| `take_profit` | bar `high ≥ TP` (LONG) / `low ≤ TP` (SHORT) | **exact TP price** | maker | none (limit-like) | ≈ +RR R | YES |
| `partial_take_profit` | bar high/low crosses `partial_take_profit_price` and not yet taken (`:1564-1577`) | exact price | maker | none | banks `fraction × realized`; remaining position continues | **INERT by default** (`partial_take_profit_enabled=false`, `defaults.py:56`) |
| `signal_replacement` | new signal qualifies (§11) | `signal.current_price` | taker | none | any R; closes + immediately reopens | YES (config on) |
| `backtest_end` | end of window force-close | last bar `close` | taker | none | R at final price | YES (backtest) |
| trailing stop | ratchet on `update_trailing_stop` — only when `stop_calculator=="trailing"` | watermark − ATR×mult | — | — | — | **INERT by default** (`stop_calculator="atr"`; gate `tracker.py:447`) |
| risk liquidation | none | — | — | — | — | not implemented |
| shutdown cancel | `cancel_open_orders()` on graceful shutdown (live) | — | — | — | no R record | LIVE/PAPER only (`bot_engine.py:1666-1673`, `live.py:192-220`) |

Partial TP specifics: `reduce_position` (`tracker.py:184-239`) reduces quantity,
ratchets the stop to breakeven (`:218-223`), banks `banked_realized_pnl`; the
R-multiple at final close uses `original_quantity × original_stop_loss`
(`:297-303`) with `combined_net = banked + final` (`:282`).

Every exit **except** risk liquidation produces a canonical closed-trade record
with `reason`; `backtest_end` rows are excluded from the V1 research dataset by
design (`phase6a_report.md:21`).

---

## 14. Reporting / Persistence

### 14.1 Closed-trade schema (`tracker.py:318-337`)

| Field | Source | Time semantics |
|---|---|---|
| `symbol`, `side`, `entry_price`, `exit_price`, `quantity` | position / fill | market price |
| `r_multiple` | `combined_net / (risk_amount + entry_fee)` (`:297-305`) | outcome |
| `pnl` | `banked_realized_pnl + realized − fees` | outcome |
| `total_fee` | entry + exit fees | outcome |
| `close_time` | `datetime.now(UTC)` | **run-time wall-clock** — unsuitable for temporal ordering |
| `reason` | exit label | — |
| `partial_take_profit_applied` | position flag | — |
| `strategy_id` | position.strategy_id | — |
| `entry_bar_index` | **signal bar** (per-symbol) | **market-time** — the research anchor |
| `opened_at` | `position.opened_at` | **simulated wall-clock** (backtest) |

### 14.2 Export pipeline

```
execution → Position → close_position → _closed_trades (in-memory)
  → BacktestReportGenerator.generate (backtest/report.py:122-...)
  → reports/backtest_{timestamp}.json / .csv / .html
  → reports/backtest_{timestamp}_data_manifest.json (data hashes + git commit)
```

- `BacktestReportGenerator` computes total return / max drawdown / Sharpe /
  Sortino from the **equity curve** (`report.py:346-...`), and trade stats from
  `get_closed_trades()` (`report.py:188-222`). Sharpe annualization uses
  `sqrt(bars_per_day × 365)` from the **first timeframe** (`report.py:41-66`).
- Per-strategy / per-symbol breakdowns key on `strategy_id` / `symbol`
  (`report.py:273-339`).
- The **data manifest** (`backtest/data_manifest.py`) records per-file SHA-256,
  row counts, min/max timestamps, consumed slice, and the short git commit hash
  — the existing reproducibility net for backtests.
- Paper mode writes `reports/paper_report_{timestamp}.json` on shutdown
  (`bot_engine.py:474-553`) with a single snapshot (Sharpe/Sortino = 0).
- The `reports/` directory contains many backtest artifacts; the V1 research
  artifacts live under `reports/ml_meta_model/` (§7, §9).

### 14.3 Field semantics classification

| Kind | Fields |
|---|---|
| Market-time | `entry_bar_index`, `bar_timestamp` (signal, not persisted), features at entry |
| Simulated wall-clock | `opened_at` (backtest) |
| Run-time wall-clock | `close_time`, `created_at`, snapshot `timestamp`, `ExecutionReport.timestamp` |
| Outcome-time | `r_multiple`, `pnl`, `reason`, `win/loss counts` |

> **Research rule of thumb:** only `entry_bar_index` (+ the parquet bar
> timestamps it maps to) is safe for temporal ordering; everything else with a
> timestamp is either run-time or simulated wall-clock.

---

## 15. Current Configuration Surface

### 15.1 Load chain

`CLI args (--mode/--config/--start/--end) > N1V2_* env vars > JSON file > defaults`
(`infrastructure/config/loader.py`; env var schema `env_var_schema.py`).
`N1V2Config` (`models.py:472-491`) holds 14 namespace sub-models;
`validate_for_mode` (`:493-546`) enforces: PAPER requires
`N1V2_EXCHANGE_API_KEY`/`SECRET` env vars + `exchange.base_url`; LIVE requires
exchange keys; BACKTEST/OPTIMIZE require `backtest.start_date < end_date`.

### 15.2 Config → behavior map (current defaults)

| Config key | Value | Controls | Consumer |
|---|---|---|---|
| `trading.symbols` / `strategy.symbols` | BTC, ETH, BNB, ADA, SOL | roster + iteration order | `bot_engine.py:691, 799` |
| `trading.timeframe` / `strategy.timeframes` | 4h | bar granularity | feed/loader, report annualization |
| `strategy.enabled_strategies` | 8 FQCNs | which strategies run | `factory.py:374` |
| `strategy.{strat}.ml_weight` | 0.3 | blend weight | each impl |
| `strategy.max_signals_per_cycle` | 10 | combiner cap | `combiner.py:66` |
| `risk.min_ml_confidence` | 0.0 | ML filter gate (INERT) | `filter.py:73-83` |
| `risk.ml_contradiction_threshold` | 0.40 | contradiction veto (INERT) | `base.py:133` |
| `risk.max_total_exposure_pct` | 0.6 | exposure gate | `manager.py:67` |
| `trading.max_open_positions` | 10 | max-open gate | `manager.py:89` |
| `risk.max_position_size_pct` | 0.3 | sizer notional cap | `sizing.py:165, 227` |
| `risk.min_reward_risk_ratio` | 2.0 | R:R gate **and** TP distance | `manager.py`, `stops.py:91` |
| `risk.atr_multiplier` | 4.0 | SL distance | `stops.py:84` |
| `risk.kelly_transition_start/end` | 15/25 | Kelly blend window | `sizing.py:58-68` |
| `risk.sizing_algorithm` | kelly (default) | sizer selection | `factory.py:306-318` |
| `risk.stop_calculator` | atr (default) | stop calculator + trailing gate | `factory.py:321-335`, `tracker.py:447` |
| `risk.partial_take_profit_enabled` | false | partial TP (INERT) | `bot_engine.py:1566` |
| `risk.circuit_breaker_loss_streak` | 3 | CB loss streak | `circuit_breaker.py:215` |
| `risk.max_drawdown_pct` | 0.1 | CB drawdown | `circuit_breaker.py:182` |
| `risk.max_daily_loss_usdt` | 1000 | CB daily loss | `circuit_breaker.py:172` |
| `risk.risk_per_trade_pct` | 0.02 | fixed-fractional risk | `sizing.py:185-186` |

| `ml.model_dir` | models/ | artifact path | `factory.py:155-159` |
| `ml.max_inference_ms` | 2000 | inference timeout | `predictor.py:153` |
| `ml.regime_adx_threshold` / `regime_volatility_threshold` | 25.0 / 0.03 | regime rule | `regime.py:84-85` |
| `ml.use_regime_scaling` | true | regime size multiplier (INERT — only VolAdj sizer) | `sizing.py:290` |
| `execution.signal_replacement_*` | true / 0.03 / 2 | replacement gate | `bot_engine.py:2018-2037` |
| `execution.taker/maker_fee_pct` | 0.0006 / 0.0002 | fees | exits/entries |
| `execution.backtest_slippage_atr_multiplier` | 0.1 | SL slippage | `bot_engine.py:1606` |
| `execution.ws_poll_interval_seconds` | 30 | live poll cadence | `bot_engine.py:995` |
| `backtest.start/end_date` | 2022-06-01 → 2024-06-01 | window | `bot_engine.py:693-694` |
| `backtest.initial_capital` / `portfolio.initial_cash` | 10000.00 | capital base (fixed, non-compounding) | tracker/sizers |

**Config ambiguity:** `min_ml_confidence`, `ml_contradiction_threshold`,
`use_regime_scaling`, and `partial_take_profit_*` all exist in config but are
inert under current wiring (see §16-17). `portfolio.initial_cash` vs
`backtest.initial_capital` vs `execution.paper_initial_balance` are three
different capital fields — the sizer uses `portfolio.initial_cash`.

---

## 16. Design-Debt Inventory

| # | Area | Current state | Known finding | Risk | Status |
|---|---|---|---|---|---|
| 1 | ML label tautology | `_label_signal` uses volume confirmation; `volume_ratio` feature encodes it | signal-filter model can learn the label shortcut | medium (train/valid only) | documented (contract §2.1); not fixed |
| 2 | Production RF provenance | `signal_filter.joblib` version = save timestamp | no training manifest; docstring claims GradientBoosting but artifact is RandomForest (`signal_filter.py:3` vs verified artifact) | reproducibility | documented (this map §6.2) |
| 3 | Fill-bar/signal-bar bug | fixed at `ad0499f`; leaked dataset retained | pre-fix datasets misanchor features at fill bar | resolved for new builds; old datasets unsafe | **fixed** |
| 4 | Regime veto decisions | Donchian/Bollinger RANGING vetoes removed; RSI keeps trend vetoes | documented measurements; current veto matrix stable | low | **fixed** (commits `a3cc13c`, `8bcd5b7`) |
| 5 | RSI technical-confidence sign | corrected (`fcba66c`) | — | — | **fixed** |
| 6 | `signal_replacement` | active; ML confidence directly in the gate | model was never trained for replacement; replacement historically profitable (`DIAGNOSTIC_REPORT.md`, HISTORICAL) | responsibility leakage | active / documented |
| 7 | Shared-state population cascade | first-come-first-served exposure + per-symbol Kelly + symbol order | 4,134 rejections / OBV 51.8% (HISTORICAL measurement) | evaluation instability | documented; mechanism active |
| 8 | Backtest wall-clock timestamps | `opened_at`/`close_time`/snapshot are run-time | temporal-ordering hazard | high for research | documented (`tracker.py:332-336`); not fixed (by design note) |
| 9 | Report/harness file-selection bug | multiple backtest artifacts; manifest added (`5362616`) | stale/duplicate report files make selection ambiguous | low | mitigated by data manifest; selection still manual |
| 10 | Meta-model contract | frozen, entered-trades-only, kill criteria | Phase 6A NO_SKILL; track CLOSED (`21b946f`) | — | closed (documented) |
| 11 | Current corrected dataset | `v1_dataset.parquet` (604 rows) | leaked version retained as record | low | **fixed** |
| 12 | Phase 4 AUC 0.4433 | single-split baseline, informational only | 6A mean AUC 0.506 — consistent no-skill | — | resolved (NO_SKILL) |
| 13 | Trainer/serving divergence | trainer trains regime RF; serving uses direct rule | artifacts `models/regime_classifier.joblib(+.bak)` unused | low | documented |
| 14 | `direction` semantics | fake (dummy NEUTRAL → -1); contradiction veto disabled | direction metadata misleading | low | documented |
| 15 | `opened_at` in paper restore | restored positions get `opened_at=datetime.now(UTC)` (`bot_engine.py:447`) | — | low | documented |
| 16 | Sharpe on single snapshot | paper report Sharpe=0 | — | low | documented |

---

## 17. Known Dead / Inert Paths

Verified by call-site grep (2026-08-15) — presence in source is not presence in
the running system:

| Component | Location | Fate |
|---|---|---|
| `LiveDataFeed` (subscriber registry) | `data/feed.py:17-104` | wired + `push` called (`bot_engine.py:1066-1068`) but **no subscriber ever subscribes** — bars flow via EVENT_NEW_BAR on the event bus, not the feed. `subscribe()` never called in runtime. INERT. |
| `OHLCVCache` | `data/cache.py:20-73` | created in factory, stored as `_data_cache`, **never read/written** in bot_engine. INERT. |
| `RuleBasedRegimeDetector` / `RegimeRuleClassifier` | `strategy/regime/detector.py:15-92`, `rules.py:30-65` | **tests only**; runtime regime = `ml/models/regime.py` direct rule. INERT. |
| `ml/features/store.py` (`FeatureStore`), `ml/features/loader.py` (`MLDatasetLoader`) | — | tests only. INERT. |
| `ml/features/multi_timeframe.py`, `ml/features/cross_asset.py` | — | diagnostics scripts + tests only. OFFLINE. |
| `models/regime_classifier.joblib` (+ `.bak`, `scalping/`, `triple_barrier/`) | — | **not loaded** by factory (`factory.py:152-154`). INERT. |
| `VolatilityAdjustedSizer` (and `use_regime_scaling`) | `risk/sizing.py:246-310` | not selected by default (`sizing_algorithm="kelly"`). INERT. |
| Trailing stop | `tracker.py:435-505` | no-op unless `stop_calculator == "trailing"`. INERT by default. |
| Partial take-profit | `bot_engine.py:1564-1588` | no-op unless `partial_take_profit_enabled`. INERT by default. |
| `MLConfidenceFilter` confidence gate | `filter.py:73-83` | `min_ml_confidence=0.0` → no-op; `direction==0` drop can never fire (direction pinned -1). INERT. |
| Contradiction veto | `base.py:132-150` | always returns False (documented). INERT. |
| `optimizer/wfo.py`, `optimizer/search.py` | — | used only in OPTIMIZE mode; not part of default runs. OFFLINE. |
| `api/` server | `api/server.py:32-...` | active only in LIVE/PAPER run; read-only routes. OFFLINE in backtest/optimize. |
| `portfolio/reconcile()` / reconciliation loop | `tracker.py:597-644` | needs an exchange `client`; **client is None in BACKTEST/OPTIMIZE** (`factory.py:253-257`). INERT in backtest. |

---

## 18. Reproducibility / Provenance Gaps

| Gap | Evidence | Severity |
|---|---|---|
| Model artifact without complete provenance | `model_version` = save timestamp (`trainer.py:214`); no data/config hash manifest for `signal_filter.joblib` | medium |
| Dataset without persistent feature snapshot | 21 features recomputed from OHLCV at `entry_bar_index`; no persisted feature vector on the signal | medium (mitigated by deterministic recomputation) |
| Pre-fix datasets still on disk | `v1_dataset_LEAKED.parquet`, `v1_correlation_report_LEAKED.md`, `regime_classifier.joblib.bak` | low (labelled `_LEAKED`/`.bak`; must not be used for new research) |
| Report commit manifests | **present** for backtests via `backtest/data_manifest.py` (per-file SHA-256 + git commit); research reports carry git commit in their JSON | resolved |
| Research scripts force-added | `commit 2a1f865` documents force-add policy; scripts import each other (`feature_set_comparison.py → triple_barrier_experiment`) — reproducibility depends on repo state | low |
| Wall-clock fields in trade records | `opened_at`/`close_time` not market-time (see §8, §14) | high for any temporal research using them |
| Trainer/serving mismatch | committed trainer produces a regime RF that serving no longer uses | low (no behavioural impact) |

---

## 19. Architectural Questions for Future Redesign

Questions only — **no fixes proposed** (per task scope):

1. Should ML confidence influence **replacement** and **combiner priority** at
   all, given the model was trained as a per-bar P(up) quality scorer, not a
   trade-level meta-model?
2. Is the **first-come-first-served exposure budget** the right allocation
   primitive, given its coupling with combiner ordering and symbol iteration
   order?
3. Should backtest timestamps be made **market-time** end-to-end (e.g. a
   simulated clock) instead of run-time wall-clock?
4. Is `direction` worth keeping in `MLPrediction` while it is derived from a
   dummy signal rather than any model?
5. Is the per-symbol Kelly isolation sufficient, or is the remaining
   within-symbol path-dependence economically material?
6. Should `entry_bar_index` be joined with a persistent feature snapshot at
   signal time, or is deterministic recomputation the intended long-term path?
7. The `min_ml_confidence` (0.0) and `ml_contradiction_threshold` (0.40) config
   keys are inert — should the config surface be trimmed or the gates
   re-enabled deliberately?

---

## 20. Evidence Index

### 20.1 Primary source files (all read literally)

| File | Key spans |
|---|---|
| `core/bot_engine.py` | start `:293-351`; `_backtest_loop` `:669-974`; `_bar_polling_loop` `:980-1133`; `_live_paper_loop` `:559-667`; `_process_bars` `:1139-1280`; `_submit_order_with_retry` `:1282-1328`; `_process_signal` `:1329-1508`; `_evaluate_exits` `:1514-1653`; replacement `:2011-2059`; shutdown `:1658-1703`; late fill `:1717-1751` |
| `core/factory.py` | create `:71-299`; `_build_sizer` `:306-318`; `_build_stop_calculator` `:321-335`; `_build_executor` `:338-360`; `_load_strategies` `:363-417` |
| `backtest/engine.py`, `backtest/simulator.py` | wrapper `:41-133`; replay `:71-141` |
| `backtest/report.py`, `backtest/data_manifest.py` | report `:69-345`; manifest `:34-127` |
| `execution/executors/backtest.py` | fill simulator + pending `:77-269` |
| `execution/executors/paper.py` | `:49-117` |
| `execution/executors/live.py` | `_PendingEntry` `:45-54`; submit `:72-183`; `_on_fill` `:245-267`; cancel sweep `:192-220` |
| `execution/idempotency.py`, `execution/order_manager.py` | registry `:28-101`; order state machine `:64-221` |
| `portfolio/tracker.py` | open `:98-183`; reduce `:184-239`; close + schema `:241-368`; trailing `:435-505`; snapshot `:515-595`; expectancy `:682-696` |
| `portfolio/snapshot.py` | Position `:16-62`; AccountSnapshotBuilder `:91-137` |
| `risk/manager.py`, `risk/sizing.py`, `risk/stops.py`, `risk/circuit_breaker.py` | gates `:40-203`; Kelly `:31-167`; ATR stops `:52-123`; CB `:13-230` |
| `strategy/base.py`, `context.py`, `signals/filter.py`, `signals/combiner.py` | guarded gen `:79-127`; inert veto `:132-150`; builder `:15-125`; filter `:17-88`; combiner `:15-129` |
| `strategy/impls/*.py` | 8 files (see §4) |
| `ml/serving/predictor.py`, `cache.py` | predict `:53-147`; direction `:123`; cache `:16-73` |
| `ml/models/regime.py`, `ml/models/signal_filter.py` | direct rule `:44-98`; RF wrapper `:39-112` |
| `ml/features/engineer.py` | 21 features `:28-42`, computation `:44-242` |
| `ml/training/dataset.py`, `trainer.py`, `evaluator.py` | labels `:363-472`; RF trainer `:143-191`; evaluator `:59-185` |
| `data/loader.py`, `data/feed.py`, `data/cache.py` | fetch `:52-191`; feed `:17-104`; cache `:20-73` |
| `infrastructure/signals.py`, `types.py`, `enums.py`, `events.py` | contract `:39-116`; types; enums; event names `:16-32` |
| `infrastructure/config/models.py`, `defaults.py` | N1V2Config `:472-546`; RiskConfig `:139-187`; MLConfig `:189-208`; ExecutionConfig `:300-319`; defaults |
| `main.py` | entry + mode routing `:52-354` |
| `docs/ml_meta_model_contract_v1.md` | §2-§9 (V1 contract) |
| `reports/ml_meta_model/*` | corrected/leaked datasets, Phase 4 baseline, Phase 6A walk-forward |

### 20.2 Git history consulted

`ad0499f` (signal-bar fix), `9626bb9` + `21b946f` (V1 contract + NO_SKILL
closure), `031e806` (opened_at wall-clock note), `2fd45f7` (persist
entry_bar_index/opened_at), `fcba66c` (RSI confidence sign), `8bcd5b7` /
`a3cc13c` (Bollinger/Donchian RANGING veto removal), `e30971f` (regime direct
rule), `385d4ad` (Kelly linear blend), `5362616` (data manifest), `c761d6d`
(H-10 fill fix), `555ecab` (C-04 retry), `cd9ab94` (H-05 cancel sweep).

### 20.3 Artifacts

`models/signal_filter.joblib` (RF, 21 features, verified by joblib inspection),
`models/regime_classifier.joblib(+.bak)`,
`reports/ml_meta_model/v1_dataset.parquet` and `_LEAKED`,
`reports/ml_meta_model/phase6a_walkforward/*`,
`scripts/diagnostics/*.{py,md,json}`, `COMBINED_PORTFOLIO_INVESTIGATION.md`,
`DIAGNOSTIC_REPORT.md`.

---

## Final Checkpoint

```
ARCHITECTURE MAP COMPLETE

Document:
docs/n1v2_architecture_map.md

Status:
DRAFT / UNCOMMITTED

Runtime pipeline mapped:
YES

Backtest pipeline mapped:
YES

Current ML placement mapped:
YES

V1 ML placement mapped:
YES

Signal/fill temporal boundary mapped:
YES

Shared-state coupling mapped:
YES

Risk/Kelly flow mapped:
YES

Exit flow mapped:
YES

Research/data pipeline mapped:
YES

Design-debt inventory:
COMPLETE

Source modifications:
NONE

Backtests:
NONE

Training:
NONE

Commits:
NONE
```
