# R10 Dead-Path Audit — 7 §17 Leads Re-verified at HEAD

> **Status:** READ-ONLY RECONNAISSANCE — no source modified.
> **Date:** 2026-09-05
> **Baseline:** HEAD `fefb86b` (carry-forward states HEAD `fefb86b`; map baseline `21b946f` on `main` 2026-08-15).
> **Method:** Literal re-derive, not trust. Each item re-checked by `Grep` for callers + `Read` of current factory wiring, runtime consumer, and config defaults. Old §17 line citations treated as leads only — R1 extraction moved trailing/partial-TP to `PositionLifecycleCoordinator` (`core/position_lifecycle.py`) and the ML-confidence filter into `SignalDecisionCoordinator` (`core/signal_decision.py`), so current locations are cited directly.
> **Test suite at HEAD:** 1137 passed / 0 failed (carry-forward, not re-run in this audit except where noted).

---

## 1. LiveDataFeed — subscriber registry

**Original map claim (§17 `data/feed.py:17-104`):** `LiveDataFeed` wired + `push` called (`bot_engine.py:1066-1068` at that baseline) but `subscribe()` never called in runtime — bars flow via `EVENT_NEW_BAR` on the event bus, not the feed. Flagged INERT.

**Current truth at `fefb86b` (verified):**

* **Construction:** `core/factory.py:212-216` — `LiveDataFeed()` created only for `LIVE`/`PAPER` (`if mode in (LIVE, PAPER)`), registered as `live_feed`, injected into `BotEngine` (`:288`) → `BarOrchestrator` (`core/bar_orchestrator.py:60,81` stores `self._live_feed`).
* **The `push` half is LIVE:** `core/bar_orchestrator.py:645-647` — after publishing `EVENT_NEW_BAR` on every `fetch_ohlcv` poll, `await self._live_feed.push(ohlcv_list)` is called (try/except). This is the only prod caller of the feed. `BarOrchestrator.bar_polling_loop:558-650` is the current live location (map's `bot_engine.py:1066` is stale after R1 extraction).
* **The `subscribe`/`unsubscribe` half is DEAD in production:** `Grep` for `\.subscribe\(` hits only `data/feed.py:30` definition, `tests/unit/data/test_feed.py` (8 hits), `tests/integration/test_data_pipeline.py:120,135,152`, and unrelated `EventBus.subscribe` calls (`api/server.py`, `portfolio/tracker.py:728`, `core/bar_orchestrator.py:167`, `notifier/dispatcher.py`, `core/runtime.py`). Zero production callers of `LiveDataFeed.subscribe` / `LiveDataFeed.unsubscribe` exist in `core/`, `data/`, `execution/`, `portfolio/`, `strategy/`, `infrastructure/`. The protocol is `data/interfaces.py:45-71` `ILiveDataProvider.subscribe` (runtime_checkable), but no runtime code satisfies it.
* **Current event path:** `BarOrchestrator.bar_polling_loop` publishes `EVENT_NEW_BAR` (`:637-642`) → `BarOrchestrator.live_paper_loop:167` subscribes via `EventBus.subscribe(EVENT_NEW_BAR, _on_new_bar)` and drains via `bar_queue`. The feed's internal `self._subscriptions: Dict[Tuple[str, Timeframe], Callback]` (`data/feed.py:27`) is always empty at runtime, so `push` groups bars (`:85-88`) but hits `callback is not None` == false and returns without delivering (`:91-93`), after the event-bus publish already succeeded. In other words, `push` at runtime is a no-op ( iterates groups, finds no subscriber, skips ).

**Classification:** **CONFIRMED INERT — split.** The `LiveDataFeed` *object* is LIVE-constructed and `push` is LIVE-called, but the *subscriber registry* (`subscribe`/`unsubscribe` + `_subscriptions` dict) is **CONFIRMED DEAD** (zero prod callers/never subscribed). The `push` call is LIVE but inert in effect (always no-op due to empty registry).

**Cleanup note:** **Non-trivial — needs its own scoped task.** The feed is half-dead: removing `subscribe`/`unsubscribe`/ `_subscriptions`/_lock while keeping `push` as a pass-through would break `ILiveDataProvider` protocol and the `data/feed.py:17` `ILiveDataProvider` implementation contract. Wiring choice is either (a) delete the subscriber registry and make `LiveDataFeed` a push-only adapter, or (b) delete `LiveDataFeed` entirely and publish `EVENT_NEW_BAR` only. Either touches `data/interfaces.py`, `data/feed.py`, `core/factory.py:212-216`, `core/bar_orchestrator.py:60,564-650`, `data/__init__.py:5,12`, and tests.

---

## 2. OHLCVCache

**Original map claim:** `data/cache.py:20-73` — created in factory, stored as `_data_cache`, never read/written in `bot_engine`. INERT.

**Current truth at `fefb86b` (verified):**

* **Construction:** `core/factory.py:197-209` — `OHLCVCache(config)` created for `BACKTEST`/`PAPER`/`OPTIMIZE` (via `if mode in (BACKTEST, PAPER, OPTIMIZE)`), registered as `data_cache`, injected into `BotEngine` (`core/bot_engine.py:172,191` stores `self._data_cache`). `data/cache.py:20-76` still wraps `infrastructure.cache.InProcessCache` with `put`/`get`/`invalidate` + `_cache_key` (`:15-17`).
* **Zero production consumers:** `Grep` for `OHLCVCache|_data_cache|data_cache` across `core/`, `data/`, `execution/`, `portfolio/`, `risk/`, `strategy/`, `infrastructure/` — hits are only: factory construction/registration, `BotEngine.__init__` store, `data/__init__.py` re-export, `data/cache.py` definition, `data/README.md` doc, `tests/unit/data/test_cache.py`, `tests/integration/test_data_pipeline.py`, and test mocks (`tests/unit/core/test_*.py: data_cache=None` fixtures). No `await self._data_cache.get`, `.put`, `.invalidate`, or `.delete` call exists in any production file. `core/bar_orchestrator.py` (which now owns the backtest/live loops) does not receive `data_cache` at all (`__init__:54-86` signature has `data_loader`/`exchange_client`/`live_feed` but no `data_cache`). `Grep` for `_data_cache\.` returns **no files** — the field is written but never read.
* **Historical note:** The cache was presumably intended for `ParquetDataLoader` + `LiveDataFeed` hot path, but the current `data/loader.py:40-192` `ParquetDataLoader.fetch` reads parquet directly via `asyncio.to_thread(pd.read_parquet)` with no cache layer, and the live path polls `exchange_client.fetch_ohlcv` directly.

**Classification:** **CONFIRMED DEAD** — wired but zero prod callers. Formally constructed (so not "never constructed"), but the DEAD/INERT distinction per spec is "zero callers" → DEAD; the map's INERT label is semantically equivalent and still correct in effect, but at this HEAD no prod code ever calls `get`/`put`/`invalidate`.

**Cleanup note:** **Safe-and-small candidate for a future cleanup batch (same treatment as R9's dead-key batch).** Deletion touches exactly 4 production files: `core/factory.py:15,197-209,287`, `core/bot_engine.py:75,172,191`, `data/cache.py` (whole file if no other consumer), `data/__init__.py:6,13`. No cross-layer logic; import-linter already isolates `data/` to depend only on `infrastructure/`. Tests `tests/unit/data/test_cache.py` + `tests/integration/test_data_pipeline.py` would be retired or kept as documentation of the removed cache.

---

## 3. VolatilityAdjustedSizer (and `use_regime_scaling`)

**Original map claim:** `risk/sizing.py:246-310` — not selected by default (`sizing_algorithm="kelly"`). INERT. `use_regime_scaling` only matters inside it.

**Current truth at `fefb86b` (verified):**

* **Definition:** `risk/sizing.py:246-310` — `class VolatilityAdjustedSizer(FixedFractionalSizer)` (`:246`), `calculate` at `:252-310` does `base = await super().calculate(...)` (`:258`) then requires `signal.metadata["recent_returns"]` (`:262`), needs ≥14 entries (`:271-273`), computes `realized_vol`/`scale = target_vol / realized_vol` capped `[0.5, 2.0]` (`:284-288`), then optionally regime-scaled (`:290-302` reads `self._config.ml.use_regime_scaling` and `signal.metadata["ml_prediction"]["regime"]`).
* **Factory gate:** `core/factory.py:306-318` `_build_sizer` — `if algo == "kelly": return KellySizer` (`:309-310`), `elif fixed_fractional` (`:311-312`), `elif volatility_adjusted: return VolatilityAdjustedSizer(config)` (`:313-314`). At current defaults, `RiskConfig.sizing_algorithm` hardcodes `"kelly"` (`infrastructure/config/models.py:142`), and `config/default.json` omits the key entirely (no `sizing_algorithm` entry), so factory always returns `KellySizer`. `VolatilityAdjustedSizer` is **never instantiated** at defaults.
* **Regime-scaling leaf:** `risk/sizing.py:290` `if self._config.ml.use_regime_scaling:` — `infrastructure/config/models.py:183` defaults `True` (`DEFAULT_ML_USE_REGIME_SCALING=True`, `defaults.py:67`), and `config/default.json:92` `"use_regime_scaling": true`. The leaf is LIVE-configured, but unreachable because its parent sizer is never selected. Removing/re-enabling `VolatilityAdjustedSizer` must consider this leaf.
* **Production callers:** `Grep` `VolatilityAdjustedSizer` hits only `risk/sizing.py:246`, `core/factory.py:37,313`, `tests/unit/risk/test_sizing.py`, `risk/README.md`. No production path constructs it at defaults.
* **Config surface:** `RiskConfig` has no `sizing_algorithm` env-var override; it's file-only (see `docs/n1v2_r9_config_ownership_map.md:299` — 15 risk leaves including `sizing_algorithm` are not env-overridable).

**Classification:** **CONFIRMED INERT** — constructed/callable (selectable via `risk.sizing_algorithm = "volatility_adjusted"` in JSON), but the condition to instantiate it never fires at current `kelly` default. The code inside is reachable and tested, just not wired.

**Cleanup note:** **Safe-and-small candidate for a future cleanup batch *if* the team decides the sizer is permanently unwanted; otherwise non-trivial if re-enabling.** Removal is mechanical: delete `risk/sizing.py:246-310`, `core/factory.py:37,313-314`, and the `use_regime_scaling` branching (or keep the flag for other consumers). Re-enabling correctly is non-trivial: `recent_returns` metadata is currently never populated by any strategy/signal builder (sizer would raise `RiskCalculationError` at `:262-273` on every call), so wiring would require a metadata producer plus regime-key plumbing.

---

## 4. Trailing stop

**Original map claim:** `portfolio/tracker.py:435-505` no-op unless `stop_calculator == "trailing"`. INERT by default (`stop_calculator="atr"`). Note in this session's handoff: the exit logic now lives in `PositionLifecycleCoordinator` — re-derive.

**Current truth at `fefb86b` (verified):**

* **Current locations (not the map's old `tracker.py:435-505`/`bot_engine.py:864-877`):**
  * **Stop calculator:** `risk/stops.py:188-262` `TrailingStopCalculator` — ATR-based, sets `trailing_distance = atr * multiplier` (`:210`), returns `StopLevels(..., trailing_stop=trailing_distance, ...)` (`:257-261`). Requires ≥15 bars (`:200-203`).
  * **Per-bar trailing update:** `portfolio/tracker.py:441-522` `update_trailing_stop` (`:444`) — **Gate 1 at `:456`** `if self._config.risk.stop_calculator != "trailing": return` (no-op), Gate 2 watermark init (`:467-477`), activation threshold `move_pct < trailing_stop_activation_pct` (`:485-486`), ratchet logic (`:496-506`), log `trailing_stop_updated` (`:509`). State `self._trailing_watermarks: dict[str, Decimal]` (`:75`) cleared on close (`:268`, `portfolio/tracker.py:402`) and `clear_trailing_watermark` (`:516-522`).
  * **Driver:** `core/position_lifecycle.py:138-217` `handle_trailing_and_prices` (`:138`) — live path computes ATR from `bars` (`:165-176`) and calls `portfolio_tracker.update_trailing_stop` (`:172`), backtest path uses `bar_buffers[key]` (`:184-202`). Called unconditionally every bar from `core/bar_orchestrator.py:191-206` (live) and `core/bar_orchestrator.py:442-463` (backtest) via the injected `update_trailing_and_prices` callable wired in `core/bot_engine.py:268-277`.
* **Factory gate:** `core/factory.py:320-335` `_build_stop_calculator` — `if name == "trailing": return TrailingStopCalculator(config)` (`:330-331`), else `atr`/`fixed_pct`. `RiskConfig.stop_calculator` defaults to `"atr"` (`infrastructure/config/models.py:143`), and `config/default.json` omits the key (so `"atr"`). At defaults, `ATRStopCalculator` is wired, `TrailingStopCalculator` never instantiated, and `PortfolioTracker.update_trailing_stop` early-returns every bar at `:456`.
* **StopLevels field:** `infrastructure/types.py:251` `trailing_stop: Decimal | None = None`, clamped in `risk/stops.py:260`.
* **Production call frequency:** The driver is called every bar (not gated), but the tracker gate makes each call a no-op at defaults. Changing `stop_calculator` to `"trailing"` would make the already-LIVE driver and calculator active with no wiring change.

**Classification:** **CONFIRMED INERT** — constructed/callable (selectable via `risk.stop_calculator = "trailing"`), and the per-bar driver is LIVE-called, but the tracker gate `:456` prevents any mutation at current `"atr"` default.

**Cleanup note:** **Non-trivial — needs its own scoped task if removing.** Touches 6 files across 3 layers: `risk/stops.py:188-262` (calculator), `portfolio/tracker.py:74-75,266-268,402,441-522` (state + gate), `core/position_lifecycle.py:138-217` (driver), `core/factory.py:42,323-331` (selection), `infrastructure/config/models.py:143-146` (config + trailing params `trailing_stop_activation_pct`/`trailing_stop_atr_multiplier`), `infrastructure/types.py:251` (`StopLevels.trailing_stop`). The two trailing config leaves (`defaults.py:50-51`) are themselves inert at defaults (`docs/n1v2_r9_config_ownership_map.md:89-90`). Safe removal is not a one-line delete.

---

## 5. Partial take-profit

**Original map claim:** `core/bot_engine.py:1564-1588` (old location) no-op unless `partial_take_profit_enabled`. INERT by default (`false`).

**Current truth at `fefb86b` (verified):**

* **Current locations (moved from `bot_engine.py:_evaluate_exits`):**
  * **Exit trigger:** `core/position_lifecycle.py:274-301` — inside `evaluate_exits` (`:223`), after SL/TP checks (`:258-272`), the partial-TP branch is `if fill_price is None and reason is None:` (`:277`) then `if self._config.risk.partial_take_profit_enabled and not position.partial_tp_taken and position.partial_take_profit_price is not None:` (`:278-281`), then `bar.high >= partial_take_profit_price` (LONG) / `bar.low <=` (SHORT) (`:283-290`), and on `reason == "partial_take_profit"` delegates to `portfolio_tracker.reduce_position` with `maker_fee_pct` (`:295-301`).
  * **Position reduction:** `portfolio/tracker.py:193-248` `reduce_position` (`:193`) — Guard at `:202` `if not self._config.risk.partial_take_profit_enabled: return` (no-op), then `partial_tp_taken` guard (`:207`), computes `closed_qty = original_quantity * partial_take_profit_fraction` (`:210`), banks `partial_net` (`:218-219`), ratchets stop to breakeven (`:226-231`), sets `partial_tp_taken=True` (`:237`). Original quantity via `portfolio/snapshot.py:34-35` `partial_take_profit_price: Decimal | None`, `partial_tp_taken: bool`.
  * **Stop-level field:** All 3 calculators always compute `partial_take_profit = entry + (take_profit - entry) * fraction` (`risk/stops.py:131-136` ATR, `:174-179` fixed_pct, `:250-255` trailing) — the *computation* is LIVE (always written to `StopLevels.partial_take_profit`, `infrastructure/types.py:252`), but the *consumption* (exit trigger + reduction) is gated.
* **Config gate:** `infrastructure/config/models.py:147-148` `partial_take_profit_enabled: bool = False` (`DEFAULT_RISK_PARTIAL_TAKE_PROFIT_ENABLED = False`, `defaults.py:52`), `partial_take_profit_fraction = Decimal("0.5")` (`defaults.py:53`). `config/default.json` omits the key, so `False`. At defaults, `reduce_position` returns immediately at `:202` and the `position_lifecycle` branch at `:279` never enters.
* **Production call frequency:** `evaluate_exits` is called every bar (live + backtest), but the partial-TP branch is dead at defaults. Enabling `partial_take_profit_enabled=true` in JSON would activate both the lifecycle trigger and the tracker reduction with no wiring change (fraction defaults to `0.5`).

**Classification:** **CONFIRMED INERT** — constructed/callable, driver is LIVE-called every bar, but the `partial_take_profit_enabled` gate (`core/position_lifecycle.py:279` + `portfolio/tracker.py:202`) prevents any mutation at current `false` default.

**Cleanup note:** **Non-trivial — needs its own scoped task if removing.** Touches `core/position_lifecycle.py:274-301`, `portfolio/tracker.py:179-180,193-248,338`, `risk/stops.py:131-136,174-179,250-255`, `portfolio/snapshot.py:34-35`, `infrastructure/config/models.py:147-148`, `infrastructure/types.py:252`, `infrastructure/config/defaults.py:52-53`. The `StopLevels.partial_take_profit` field is *always computed* even when the feature is off — removal would either keep the computation harmless or delete a field from a shared type (cross-layer).

---

## 6. ML confidence filter (`MLConfidenceFilter`)

**Original map claim:** `strategy/signals/filter.py:34-88` — `min_ml_confidence=0.0` → no-op; `direction==0` drop can never fire (direction pinned -1). INERT.

**Current truth at `fefb86b` (verified):**

* **Current location (moved from `BotEngine._process_bars`):** `core/signal_decision.py:218-219` inside `SignalDecisionCoordinator.process_bars` (`:103-245`) — `filtered = self._ml_confidence_filter.filter(all_signals)` then `combined = self._signal_combiner.combine(filtered)` (filter-before-combine, F-03). This is the **current** production caller; the map's `bot_engine.py:1139-1280` is stale. The delegation from `BotEngine._process_bars:593-595` → `SignalDecisionCoordinator.process_bars` is wired at `core/bot_engine.py:268-278` via `process_signals=lambda bars: self._signal_decision.process_bars(bars)` into `BarOrchestrator`.
* **Construction:** `core/factory.py:232-240` — `MLConfidenceFilter(min_confidence=config.risk.min_ml_confidence, config=config)` (`:232-234`) registered as `ml_confidence_filter`, injected into `SignalDecisionCoordinator` (`core/signal_decision.py:51,61`) and `BotEngine` (`core/bot_engine.py:169,188`).
* **The filter itself:** `strategy/signals/filter.py:17-88` — two gates:
  1. `if prediction.direction == 0: continue` (`:64-70`, `ml_hold_filtered`) — direction==0 is the HOLD veto.
  2. `if confidence_decimal < self._min_confidence: continue` (`:73-83`, `DIAG_signal_dropped_ml_confidence`).
* **Why both gates are inert at defaults:**
  * **Gate 1 (direction):** Never fires in production. `ml/serving/predictor.py:115-123` derives `direction = 1 if signal.signal_type == SignalType.LONG else -1` (`:123`) — the model is a quality classifier `P(up)` only, so direction is *fake* and sourced from the triggering signal's type. In the engine, `SignalDecisionCoordinator.process_bars:169-187` builds a **NEUTRAL dummy** `TradingSignal` (`signal_type=SignalType.NEUTRAL`, `amount=Decimal("1")`, `metadata={"ml_prediction": {direction:0,...}}` with `direction:0` dummy) to call `MLPredictor.predict(bars, dummy_signal)`. The predictor's `else -1` branch then pins `prediction.direction = -1` for every bar (NEUTRAL ≠ LONG → -1). No real strategy trigger ever reaches the predictor, so `direction==0` is impossible in production; the filter's HOLD drop is dead. The fallback `fallback_prediction` at `predictor.py:85-91` with `direction=0` is only for inference timeout/cache-miss.
  * **Gate 2 (confidence):** `config/default.json:11` `"min_ml_confidence": 0.0` and `infrastructure/config/defaults.py:42` `Decimal("0.0")` (comment notes `0.6` would create a dead zone with `ml_contradiction_threshold=0.40`). `infrastructure/config/models.py:134` `min_ml_confidence: Decimal = DEFAULT_RISK_MIN_ML_CONFIDENCE`. Confidence is clamped `[0.0, 1.0]` in `predictor.py:168` (`max(0.0, min(1.0, confidence))`), so `confidence < 0.0` never holds — the gate passes all signals at defaults.
* **It is still LIVE-called:** Unlike the other INERT items, the filter is called **every bar that produces any signal** (`core/signal_decision.py:218`), and `RiskManager.evaluate` duplicates the exposure/max-open/R:R gating inside `process_signal` (`:311-329`). At defaults the filter returns its input list unchanged (no drops), but it is not dead code.

**Classification:** **CONFIRMED INERT** — LIVE-constructed and LIVE-called every signal-bearing bar, but both filter conditions are never satisfied at current `0.0` + pinned `-1` defaults (identical to the map's verdict, but at a new call site `core/signal_decision.py:218` instead of `core/bot_engine.py:_process_bars`).

**Cleanup note:** **Safe-and-small candidate for a future cleanup batch *if* the gate is intentionally permanent; otherwise non-trivial if re-enabling.** The filter's wiring is 4 files; removal is deleting `strategy/signals/filter.py:17-88`, `core/factory.py:47,232-240`, `core/signal_decision.py:51,61,218` (replace with `filtered = all_signals` passthrough), and the `RiskConfig.min_ml_confidence` leaf (`models.py:134`, `defaults.py:42`, `config/default.json:11`, `config/README.md:27`). Re-enabling meaningfully requires a threshold >0 **and** either a real directional model or removal of the direction==0 gate (since it is fake — see predictor `predictor.py:115-123` comment).

---

## 7. Contradiction veto (`_is_ml_contradicting`)

**Original map claim:** `strategy/base.py:132-150` always returns `False` (documented). INERT.

**Current truth at `fefb86b` (verified):**

* **Definition:** `strategy/base.py:131-150` `def _is_ml_contradicting(cls, signal_type, ml_direction, ml_confidence, threshold) -> bool:` (`:132`) — docstring (`:139-149`) explicitly states *"Intentionally inert. MLPrediction.direction is not a real prediction ... In the engine that triggering signal is a NEUTRAL dummy, which pins direction to -1 and makes the LONG branch below fire whenever the model scores P(up) > threshold — a fake veto on noise, not model intent. Disabled pending a real directional model."* then `return False` (`:150`). The method is `@classmethod`, takes `threshold: Decimal` but ignores all args.
* **Callers:** `Grep` hits exactly 8 strategy impls, each guarded:
  `strategy/impls/rsi.py:124`, `ema_cross.py:120`, `macd.py:135`, `bollinger.py:134`, `atr_breakout.py:133`, `donchian.py:127`, `vwap_pullback.py:148`, `obv.py:116` — all pattern `if self._is_ml_contradicting(signal_type, ml_direction, ml_confidence, self._config.risk.ml_contradiction_threshold): return []`. The threshold config is `infrastructure/config/models.py:135` `ml_contradiction_threshold: Decimal = Decimal("0.40")` (`DEFAULT_RISK_ML_CONTRADICTION_THRESHOLD`, `defaults.py:43`), and `config/default.json:12` `"ml_contradiction_threshold": "0.40"` — but the value is never read meaningfully because the function unconditionally returns `False`.
* **No other callers:** `Grep` `ml_contradiction_threshold|_is_ml_contradicting` has no other prod hits beyond those 8 + the definition + `config/default.json`/`models.py`/`defaults.py`/`docs/n1v2_r9_config_ownership_map.md:79,387` doc. Tests: `tests/unit/strategy/test_base.py:133` `test_is_ml_contradicting_inert` asserts the always-False behavior.
* **The same root cause as the ML filter direction gate:** `ml/serving/predictor.py:115-123` pins direction to `-1` for the NEUTRAL dummy, so the "contradiction" would be `LONG vs -1` whenever `confidence > 0.40` — a spurious veto on model quality-score noise, not directional intent. This is why the method is intentionally disabled.

**Classification:** **CONFIRMED INERT** — LIVE-callable (called in every strategy that generates a signal), but the condition to reach `return True` never fires because the function body is hardcoded `return False` (intentionally, not accidentally).

**Cleanup note:** **Safe-and-small candidate for a future cleanup batch *if* the team decides a directional model will never be built; otherwise keep as intentional stub — removal is non-trivial if a directional model is planned.** Deletion touches 9 files: `strategy/base.py:131-150` (method) + 8 impls' `if self._is_ml_contradicting(...): return []` guards. Keeping it is also safe — the docstring, the predictor comment, and the test make the intentional inertness explicit. If a real directional `SignalFilterModel` is ever built, the fix is to derive `direction` from the model in `predictor.py:123` and implement the veto body (non-trivial, needs its own scoped task).

---

## Summary Table (7 rows)

| # | Item | Original §17 fate | Current HEAD verdict | Current key location(s) | Gate / reason | Effort if cleaned |
|---|------|-------------------|----------------------|-------------------------|---------------|-------------------|
| 1 | **LiveDataFeed subscriber registry** | INERT (push called, subscribe never) | **CONFIRMED INERT — split** (object LIVE, registry DEAD) | `core/factory.py:212-216` (construct) → `core/bar_orchestrator.py:645-647` (push LIVE), `data/feed.py:27-54` (registry dead) | `subscribe()` zero prod callers; `push` finds empty `_subscriptions` and no-ops after `EVENT_NEW_BAR` publish | Non-trivial — scoped task (protocol + interface) |
| 2 | **OHLCVCache** | INERT (created, never read/written) | **CONFIRMED DEAD** (wired, zero prod callers) | `core/factory.py:197-209` (construct) → `core/bot_engine.py:172,191` (stored, never read); `data/cache.py:20-76` | `get`/`put`/`invalidate` zero prod callers; no `_data_cache.` read anywhere | Safe-and-small — cleanup batch candidate |
| 3 | **VolatilityAdjustedSizer** (+ `use_regime_scaling`) | INERT (not selected, default `kelly`) | **CONFIRMED INERT** | `risk/sizing.py:246-310` (class) ← `core/factory.py:313-314` (gate `sizing_algorithm=="volatility_adjusted"`); `models.py:142` default `"kelly"` | `sizing_algorithm` default `"kelly"` → `VolatilityAdjustedSizer` never instantiated; `use_regime_scaling` (`:290`) unreachable without it | Safe-and-small if removing; non-trivial if correctly wiring (needs `recent_returns` producer) |
| 4 | **Trailing stop** | INERT (`stop_calculator="atr"`) | **CONFIRMED INERT** | `risk/stops.py:188-262` (calculator) + `portfolio/tracker.py:444-522` (gate `:456`) ← `core/position_lifecycle.py:138-217` (driver) ← `core/bar_orchestrator.py:191-206,442-463`; `core/factory.py:330-331`, `models.py:143` | `stop_calculator` default `"atr"` → `update_trailing_stop` early-returns at `tracker.py:456`; driver called every bar but no-ops | Non-trivial — scoped task (3 layers + config) |
| 5 | **Partial take-profit** | INERT (`partial_take_profit_enabled=false`) | **CONFIRMED INERT** | `core/position_lifecycle.py:278-301` (trigger) + `portfolio/tracker.py:193-248` (reduce, gate `:202`); `risk/stops.py:131-136,174-179,250-255` (always computed); `models.py:147-148`, `defaults.py:52` | `partial_take_profit_enabled` default `false` → trigger (`:279`) + reduction (`:202`) never enter | Non-trivial — scoped task (3 layers + `StopLevels` type) |
| 6 | **ML confidence filter** (`MLConfidenceFilter`) | INERT (`min_ml_confidence=0.0`, direction pinned) | **CONFIRMED INERT** — LIVE-called, never filters | `strategy/signals/filter.py:17-88` ← `core/signal_decision.py:218-219` (current caller, not `bot_engine`) ← `core/factory.py:232-234`; `ml/serving/predictor.py:123` (direction pinned `-1`); `models.py:134`, `defaults.py:42`, `config/default.json:11` | `min_ml_confidence` `0.0` → `confidence < 0.0` never true; `direction==0` never true (dummy NEUTRAL → `-1`) | Safe-and-small if deleting gate; non-trivial if re-enabling with real directional model |
| 7 | **Contradiction veto** (`_is_ml_contradicting`) | INERT (always `return False`) | **CONFIRMED INERT** — LIVE-called, always `False` | `strategy/base.py:131-150` ← 8 impls (`rsi.py:124`, `ema_cross.py:120`, `macd.py:135`, `bollinger.py:134`, `atr_breakout.py:133`, `donchian.py:127`, `vwap_pullback.py:148`, `obv.py:116`); `predictor.py:115-123` | Method body hardcoded `return False` (intentional, documented) | Safe-and-small if removing stub; non-trivial if building real directional veto |

### Aggregate

* **LIVE:** 0 — none of the 7 is economically consequential at current defaults (no surprise given §17 was a curated dead/inert list).
* **CONFIRMED INERT:** 5 — VolatilityAdjustedSizer, trailing stop, partial TP, ML filter, contradiction veto. All are constructed/callable but gated by a config default or hardcoded `return False` that prevents any mutation at `fefb86b` defaults. The INERT pattern is intentional for 4 of 5 (trailing/partial are opt-in features; ML gates await a directional model).
* **CONFIRMED DEAD (split):** 2 — LiveDataFeed subscriber registry (half-dead: object LIVE, registry DEAD), OHLCVCache (wired but zero prod callers — DEAD in the spec's "zero callers" sense, INERT in the map's "created but never used" phrasing; same effect).
* **UNCLEAR:** 0 — all 7 were resolvable by literal `Grep` + `Read`; no dedicated follow-up needed to classify.

The 7 map claims are **all still correct at HEAD**, modulo two location shifts that the map warned about: trailing/partial now live in `PositionLifecycleCoordinator` (`core/position_lifecycle.py:138-301`) and the ML filter now in `SignalDecisionCoordinator` (`core/signal_decision.py:218`), not in `BotEngine._evaluate_exits`/`BotEngine._process_bars`.

---

## Recommended Follow-ups

Same shape as R9 — no fixes in this audit; each is a candidate for a future batch or a scoped task:

| ID | Follow-up | Trigger if | Effort |
|----|-----------|------------|--------|
| **R10-FU-01** | **Delete `OHLCVCache` wiring** — remove `data/cache.py` (or keep file), `data/__init__.py:6,13` re-export, `core/factory.py:15,197-209,287`, `core/bot_engine.py:75,172,191`, and `CacheConfig` if orphaned. **CLOSED: `CacheConfig` confirmed orphaned (0 production reads, direct grep) and removed** — `models.py` class + root field, `DEFAULT_CACHE_*`, `N1V2_CACHE_*` env vars, `default.json` `cache` block. | Team confirms no near-term plan to cache `ParquetDataLoader` or `LiveDataFeed` bars. | Safe-and-small — cleanup batch (4 files, no logic) |
| **R10-FU-02** | **Resolve `LiveDataFeed` half-dead design** — either (a) delete subscriber registry (`subscribe`/`unsubscribe`/`_subscriptions`/`_lock`) and keep `LiveDataFeed` as a push-only `EVENT_NEW_BAR` helper, or (b) delete the class and publish `EVENT_NEW_BAR` directly from `BarOrchestrator.bar_polling_loop`. Update `data/interfaces.py:45-71` `ILiveDataProvider` protocol accordingly. | Team decides bars will stay on `EventBus` (current) and feed pub/sub will not be restored. | Non-trivial — scoped task (protocol + 3 core files + tests) |
| **R10-FU-03** | **Decide `VolatilityAdjustedSizer` fate** — either delete `risk/sizing.py:246-310` + factory branch + `use_regime_scaling` plumbing, or wire it correctly by populating `signal.metadata["recent_returns"]` and documenting the regime-scaling interaction. | No volatility-adjusted sizing is planned, or the feature is wanted but currently broken (missing metadata). | Delete: safe-and-small batch. Wire: scoped task (metadata producer + tests) |
| **R10-FU-04** | **Trailing stop — keep or remove** — if `stop_calculator="trailing"` will never be used, delete `risk/stops.py:188-262`, `portfolio/tracker.py:74-75,441-522`, `core/position_lifecycle.py:138-217` trailing half, and trailing config leaves (`models.py:143-146`, `defaults.py:50-51`); if it *is* wanted, add a paper/live integration test proving the ratchet. | Team has no intent to enable trailing stops, or wants to validate them before live. | Non-trivial — scoped task (risk + portfolio + core + config + `StopLevels`) |
| **R10-FU-05** | **Partial take-profit — keep or remove** — same as trailing: delete `core/position_lifecycle.py:278-301`, `portfolio/tracker.py:193-248`, `Snapshot` fields `portfolio/snapshot.py:34-35`, and always-computed `StopLevels.partial_take_profit` (`risk/stops.py:131,174,250`, `types.py:252`) if feature is abandoned; or add a backtest proving the `reduce_position` → breakeven-ratchet → final `close_position` R-multiple (`tracker.py:306-315`) path. | Team has no intent to enable partial TP. | Non-trivial — scoped task (3 layers + shared type) |
| **R10-FU-06** | **ML filter threshold decision** — either remove the gate (delete `strategy/signals/filter.py:17-88` + factory wiring + `RiskConfig.min_ml_confidence` leaf, make `SignalDecisionCoordinator` passthrough `filtered=all_signals`), or set a principled `min_ml_confidence` > 0 and measure (requires a calibrated `P(win)` — see V1 `NO_SKILL` closure `docs/ml_meta_model_contract_v1.md`). | Team wants either a clean config surface (delete) or a real confidence gate (tune). | Delete: safe-and-small batch (4 files). Tune: scoped research task (not a code batch) |
| **R10-FU-07** | **Contradiction veto — keep stub or delete** — if no directional model is planned, delete `strategy/base.py:131-150` + 8 impl guards; if a directional `SignalFilterModel` is planned, derive `direction` from the model in `ml/serving/predictor.py:123` and implement `_is_ml_contradicting` properly (separate scoped task, not a cleanup). | Permanent "no directional model" vs. future directional work. | Delete: safe-and-small batch (9 files). Re-enable: non-trivial task (model + predictor + base + 8 impls) |

**Batching suggestion (mirrors R9's advice):** `R10-FU-01` + `R10-FU-03(delete)` + `R10-FU-06(delete)` + `R10-FU-07(delete)` are all safe-and-small deletions that could ship as one cleanup batch with a single `import-linter lint` + `pytest tests.unit -q` gate. `R10-FU-02`/`R10-FU-04`/`R10-FU-05` are non-trivial and deserve their own scoped tasks.
