# N1V2 R9 — Config Ownership Map (read-only reconnaissance)

> **Status:** DRAFT / UNCOMMITTED — read-only inspection, no fix applied.  
> **Baseline:** HEAD `c24c059` (2026-09-04). No source, config, test, dataset, model, or documentation file was modified while producing this map; the only new file is this one (`docs/n1v2_r9_config_ownership_map.md`).  
> **Method:** literal reads of `config/default.json`, `infrastructure/config/models.py`, `infrastructure/config/defaults.py`, `infrastructure/config/env_var_schema.py`, `infrastructure/config/loader.py`, plus grep for every `config.` access and `os.environ` / `N1V2_` site across 519 prod `.py` files (717 `config.` hits total). Consumers listed are prod only (`tests/`, `scripts/`, `.venv` excluded). `file:line` refs are literal.

---

## 0. Summary counts

| Metric | Count | Detail |
|---|---|---|
| **Total schema leaf keys** (dotted `namespace.field`, excluding root `N1V2Config` and 8 `StrategyConfig` object wrappers) | **126** | 5 exchange + 4 trading + 25 risk + 14 ml + 5 backtest + 5 observability + 5 notifier + 6 api + 2 security + 4 portfolio + 13 execution + 6 optimizer + 4 strategy scalars + 26 strategy sub-leaves (8 strategies) + 2 core (`cache` 2 leaves removed as orphaned — see §2.10) |
| **Leaves explicit in `config/default.json`** | **57** | 45% of schema; remaining 69 rely purely on `defaults.py` / `ENV_VAR_MAP` |
| **Leaves with `ENV_VAR_MAP` override** (`N1V2_*`) | **78** | 62% mappable via env; **48 leaves have no ENV var** (see §3.3) |
| **Namespaces entirely absent from `default.json`** | 4 | `notifier` (5), `api` (6), `security` (2), `core` (2); `exchange` present but empty `{}` |
| **Exactly one runtime consumer** | **~63** | Per-strategy leaf params (26 leaves each read by exactly one `strategy/impls/*.py`) + narrow coordinators |
| **Legitimate multi-consumer sharing** | **~12** | Single semantic value read in multiple places that *should* agree (capital, fees, exposure limits) — not drift |
| **Dead / inert / orphan** (0 prod consumers, or consumer code path itself dead at default config) | **~17** | 13% — see §4 |
| **Drift-risk duplication patterns** (capital-field pattern) | **4 active + 1 historical/closed** | Symbols, timeframes, slippage triple, confidence double; capital triple is CLOSED (fixed `d5ad665`/`eb3c897`) |
| **Direct `os.environ` bypass in prod** (`N1V2_` keys read without going through `N1V2Config`) | **1 instance** | `infrastructure/config/models.py:525,529` `N1V2_EXCHANGE_API_KEY/SECRET` in `validate_for_mode(PAPER)` — the only `N1V2_` bypass; all other env reads funnel via `parse_env_overrides()` |

**One-line verdict:** the schema is **not** drifting today — the capital triple is closed and fees/maker-taker are single-sourced — but **4 live duplication hazards** remain (symbols/timeframe/slippage/confidence) that are the same *shape* as the capital bug, plus **~17 dead/inert leaves** that should be wired or deleted.

---

## 1. How to read this document

* **Status taxonomy** (per leaf, §2):
  * `single owner` — exactly one prod call-site reads it; clear ownership.
  * `shared — legitimate` — multiple call-sites read the same semantic value and must agree (fees, capital, exposure caps). Not drift.
  * `shared — drift risk` — multiple keys appear to serve the same purpose, or one key's value diverges from a hardcoded fallback / stale default actually used elsewhere. Flagged in §3.
  * `dead` — 0 prod `config.<path>` hits (grep `config.` + manual verification per key, §4).
  * `inert` — key is read, but the reading code path is itself dead at default config (e.g., `risk_per_trade_pct` only matters when `sizing_algorithm != "kelly"`; `partial_take_profit_*` only when `partial_take_profit_enabled=true`).
  * `orphan` — constant defined in `defaults.py` but never imported by `models.py`.
* **Evidence tags:** `file:line` is literal; `—` means `∅` (not present).
* **Load chain** (authoritative): CLI `--mode/--config/--start/--end` > `N1V2_*` env vars (`env_var_schema.py:197-210` → `loader.py:127-129`) > `config/{mode}.json` > `config/default.json` > `defaults.py` via `N1V2Config(**merged)` (`loader.py:132-133`). All sub-models `extra="forbid"` — stray keys fail validation.

---

## 2. Full ownership table — every leaf `namespace.field`

> Type = Pydantic annotation in `models.py`. Default = `defaults.py` constant or hardcoded inline. `default.json` value = literal JSON (coerced by Pydantic to Decimal/Path/Timeframe). Consumer = prod `config.<path>` hit with file:line (first 2 shown; full grep hits available). ENV = `ENV_VAR_MAP` key or `∅`.

### 2.1 `exchange` (5 leaves) — `ExchangeConfig` `models.py:114-124`

| Config path | Type | Default (`defaults.py`) | `default.json` | ENV var | Consumer(s) `file:line` | Status | Notes |
|---|---|---|---|---|---|---|---|
| `exchange.api_key` | `str` | `DEFAULT_EXCHANGE_API_KEY=""` | ∅ (empty `{}`) | `N1V2_EXCHANGE_API_KEY` | `execution/exchange/client.py:119` (`conf = _config.exchange`), `models.py:503-504` validate LIVE | single owner (exchange client) | Creds must come via env; loader warns on credential-shaped JSON keys (`loader.py:47-67`) |
| `exchange.api_secret` | `str` | `DEFAULT_EXCHANGE_API_SECRET=""` | ∅ | `N1V2_EXCHANGE_API_SECRET` | `execution/exchange/client.py:119`, `models.py:505-506` validate LIVE | single owner | — |
| `exchange.base_url` | `str` | `DEFAULT_EXCHANGE_BASE_URL=""` | ∅ | `N1V2_EXCHANGE_BASE_URL` | `execution/exchange/client.py:119` (Bybit/Paper client base_url), `models.py:523` validate PAPER | single owner | PAPER requires non-empty base_url |
| `exchange.timeout_ms` | `int` | `DEFAULT_EXCHANGE_TIMEOUT_MS=30000` | ∅ | `N1V2_EXCHANGE_TIMEOUT_MS` | **0 prod hits** | **dead** | Defined + env-mappable but never read; exchange client uses hardcoded retry constants |
| `exchange.max_retries` | `int` | `DEFAULT_EXCHANGE_MAX_RETRIES=3` | ∅ | `N1V2_EXCHANGE_MAX_RETRIES` | **0 prod hits** (only `notifier.max_retries` hit) | **dead** | Same — never read in prod |

### 2.2 `trading` (4 leaves) — `TradingConfig` `models.py:126-134`

| Config path | Type | Default | `default.json` | ENV var | Consumer(s) | Status | Notes |
|---|---|---|---|---|---|---|---|
| `trading.mode` | `TradingMode` | `DEFAULT_TRADING_MODE="paper"` | `"paper"` | `N1V2_TRADING_MODE` | `core/factory.py:84` validate, `main.py:205` parse, `core/runtime.py:144` gate | single owner (factory/runtime) | Canonical mode |
| `trading.symbols` | `list[str]` | `DEFAULT_TRADING_SYMBOLS=["BTC/USDT"]` | `["BTC/USDT","ETH/USDT","BNB/USDT","ADA/USDT","SOL/USDT"]` | `N1V2_TRADING_SYMBOLS` | `core/bot_engine.py:506` (`Runtime.start(symbols=)`), `core/bar_orchestrator.py:579` poll loop, `_solo_bt.py:26` | **shared — drift risk** | **DUPLICATE** with `strategy.symbols` (§3.1) |
| `trading.timeframe` | `Timeframe` | `DEFAULT_TRADING_TIMEFRAME="1h"` | `"4h"` | `N1V2_TRADING_TIMEFRAME` | `core/bar_orchestrator.py:574` (`float(ws_poll)`, `trading.timeframe`), `core/alerting.py:384` annualization | **shared — drift risk** | **DUPLICATE** with `strategy.timeframes` (§3.1) |
| `trading.max_open_positions` | `int` | `DEFAULT_TRADING_MAX_OPEN_POSITIONS=5` | `10` | `N1V2_TRADING_MAX_OPEN_POSITIONS` | `risk/manager.py:89,96,103` exposure gate | single owner (risk) | Drives `max_open_positions` gate |

### 2.3 `risk` (25 leaves) — `RiskConfig` `models.py:137-184`

| Config path | Type | Default | `default.json` | ENV var | Consumer(s) | Status | Notes |
|---|---|---|---|---|---|---|---|
| `risk.max_drawdown_pct` | `Decimal` | `DEFAULT_RISK_MAX_DRAWDOWN_PCT=Decimal("0.05")` | `0.1` (float→Decimal) | `N1V2_RISK_MAX_DRAWDOWN_PCT` | `risk/circuit_breaker.py:222`, `core/alerting.py:143` (`0.5*max_dd` warn) | shared — legitimate | CB trip + alert |
| `risk.max_position_size_pct` | `Decimal` | `Decimal("0.20")` | `0.3` | `N1V2_RISK_MAX_POSITION_SIZE_PCT` | `risk/manager.py:184` sizer cap, `risk/sizing.py:125-126,165,227` | single owner (risk/sizing) | Kelly/Fixed cap |
| `risk.circuit_breaker_loss_streak` | `int` | `3` | ∅ | `N1V2_RISK_CIRCUIT_BREAKER_LOSS_STREAK` | `risk/circuit_breaker.py:255`, `models.py:507` LIVE >0 | single owner (CB) | — |
| `risk.circuit_breaker_drawdown_pct` | `Decimal` | `Decimal("0.10")` | ∅ | `N1V2_RISK_CIRCUIT_BREAKER_DRAWDOWN_PCT` | `risk/circuit_breaker.py:222` (drawdown calc) | single owner | — |
| `risk.risk_per_trade_pct` | `Decimal` | `Decimal("0.02")` | ∅ | ∅ | `risk/sizing.py:184` (`FixedFractional`), `optimizer/engine.py:355` translated param | **inert** at default | Only matters when `sizing_algorithm != "kelly"` |
| `risk.target_volatility` | `Decimal` | `Decimal("0.02")` | ∅ | ∅ | `risk/sizing.py:283` (`VolatilityAdjustedSizer`) | **inert** | Only `volatility_adjusted` sizer |
| `risk.atr_multiplier` | `Decimal` | `Decimal("2.0")` | `4.0` | ∅ | `risk/stops.py:84,207`, `core/position_lifecycle.py:320`, `portfolio/tracker.py:489` | shared — legitimate | Stop distance (SL = entry ± ATR×mult) |
| `risk.reward_risk_ratio` | `Decimal` | `Decimal("2.0")` | ∅ | ∅ | **0 prod hits** (all prod uses `min_reward_risk_ratio`) | **dead** | Never read; `min_reward_risk_ratio` is live gate |
| `risk.fixed_stop_pct` | `Decimal` | `Decimal("0.02")` | ∅ | ∅ | `risk/stops.py:158` (`FixedPctStopCalculator`) | **inert** | Only `stop_calculator=="fixed_pct"` |
| `risk.max_daily_loss_usdt` | `Decimal` | `Decimal("1000.00")` | ∅ | ∅ | `risk/circuit_breaker.py:212` | single owner (CB) | Daily-loss hard trip |
| `risk.min_ml_confidence` | `Decimal` | `Decimal("0.0")` | `0.0` | ∅ | `core/factory.py:233` (`MLConfidenceFilter`), `strategy/signals/filter.py:34` | single owner (filter) | Gate currently 0.0 → inert (passes all) |
| `risk.ml_contradiction_threshold` | `Decimal` | `Decimal("0.40")` | `"0.40"` | ∅ | `strategy/base.py:132` `_is_ml_contradicting`, each `strategy/impls/*.py:127` | **inert** (always returns False; direction is fake — `predictor.py:123` dummy NEUTRAL) | Docstring explains intentional disable |
| `risk.kelly_transition_start` | `int` | `15` | `15` | `N1V2_RISK_KELLY_TRANSITION_START` | `risk/sizing.py:58-59,61` | single owner (Kelly) | Blend window |
| `risk.kelly_transition_end` | `int` | `25` | `25` | `N1V2_RISK_KELLY_TRANSITION_END` | `risk/sizing.py:58-59,61` | single owner (Kelly) | Validator `end > start` |
| `risk.max_symbol_exposure_pct` | `Decimal` | `Decimal("0.20")` | `0.2` | `N1V2_RISK_MAX_SYMBOL_EXPOSURE_PCT` | `risk/manager.py:113` | single owner (risk) | Per-symbol cap |
| `risk.max_total_exposure_pct` | `Decimal` | `Decimal("0.80")` | `0.6` | `N1V2_RISK_MAX_TOTAL_EXPOSURE_PCT` | `risk/manager.py:67,77` gate | single owner (risk) | Portfolio cap 0.6 |
| `risk.min_reward_risk_ratio` | `Decimal` | `Decimal("1.5")` | `"2.0"` | `N1V2_RISK_MIN_REWARD_RISK_RATIO` | `risk/manager.py:142` gate, `risk/stops.py:91,159,208` TP calc | shared — legitimate | Gate + TP distance |
| `risk.rr_tolerance` | `Decimal` | `Decimal("0.05")` | `0.05` | `N1V2_RISK_RR_TOLERANCE` | `risk/manager.py:143` | single owner (risk) | — |
| `risk.sizing_algorithm` | `str` | **hardcoded** `"kelly"` (no `DEFAULT_*`) | ∅ | ∅ | `core/factory.py:308` `_build_sizer` dispatch | single owner (factory) | Promote to `defaults.py` (§5) |
| `risk.stop_calculator` | `str` | **hardcoded** `"atr"` | ∅ | ∅ | `core/factory.py:325`, `portfolio/tracker.py:456` (`!="trailing"` gate) | shared — legitimate | ATR vs fixed_pct vs trailing |
| `risk.min_stop_distance_pct` | `Decimal` | **hardcoded** `Decimal("0.005")` | ∅ | ∅ | `risk/stops.py:107,226` floor | single owner (stops) | Promote to `defaults.py` |
| `risk.trailing_stop_activation_pct` | `Decimal` | `Decimal("0.01")` | ∅ | ∅ | `portfolio/tracker.py:485` | **inert** | Only trailing stop |
| `risk.trailing_stop_atr_multiplier` | `Decimal` | `Decimal("2.0")` | ∅ | ∅ | `portfolio/tracker.py:489` | **inert** | Only trailing stop |
| `risk.partial_take_profit_enabled` | `bool` | `False` | ∅ | ∅ | `core/position_lifecycle.py:279`, `portfolio/tracker.py:202` | **inert** at default | Feature off |
| `risk.partial_take_profit_fraction` | `Decimal` | `Decimal("0.5")` | ∅ | ∅ | `core/position_lifecycle.py:299`, `portfolio/tracker.py:210`, `risk/stops.py:131,174,250` | **inert** | Only when enabled |

### 2.4 `ml` (14 leaves) — `MLConfig` `models.py:187-206`

| Config path | Type | Default | `default.json` | ENV var | Consumer(s) | Status | Notes |
|---|---|---|---|---|---|---|---|
| `ml.data_path` | `str` | `DEFAULT_ML_DATA_PATH="data/ml"` | ∅ | `N1V2_ML_DATA_PATH` | `core/factory.py:202` (non-backtest `data_root`), `ml/training/*` offline | **inert** in prod (live path uses `backtest.data_path` via factory branch) | Training-only semantic |
| `ml.model_path` | `str` | `DEFAULT_ML_MODEL_PATH="models"` | ∅ | `N1V2_ML_MODEL_PATH` | **0 prod hits** (prod uses `ml.model_dir:Path`) | **dead** | Shadowed by `model_dir` |
| `ml.max_inference_ms` | `int` | `DEFAULT_ML_MAX_INFERENCE_MS=2000` | `2000` | `N1V2_ML_MAX_INFERENCE_MS` | `ml/serving/predictor.py:100,153` | single owner (predictor) | Timeout |
| `ml.confidence_threshold` | `float` | `DEFAULT_ML_CONFIDENCE_THRESHOLD=0.6` | ∅ | `N1V2_ML_CONFIDENCE_THRESHOLD` | **0 prod hits** (prod uses `risk.min_ml_confidence`) | **dead** | Semantic duplicate (§3.1) |
| `ml.regime_confidence_threshold` | `float` | `0.6` | ∅ | `N1V2_ML_REGIME_CONFIDENCE_THRESHOLD` | **0 prod hits** | **dead** | Never read in prod |
| `ml.feature_store_ttl_seconds` | `int` | `3600` | ∅ | ∅ | `ml/features/store.py:47` | single owner (feature store) | Diagnostics/tests only today |
| `ml.prediction_cache_ttl_seconds` | `int` | `3600` | `3600` | ∅ | `ml/serving/cache.py:36,43,65` | single owner (cache) | TTL 3600 |
| `ml.prediction_cache_max_size` | `int` | `1000` | `1000` | ∅ | `ml/serving/cache.py:30` (`getattr(...,1000)` fallback) | single owner (cache) | LRU 1000 |
| `ml.model_dir` | `Path` | `Path(DEFAULT_ML_MODEL_DIR="models/")` | ∅ | ∅ | `core/factory.py:155` (`signal_filter.joblib` load) | single owner (factory) | Prod model path |
| `ml.use_regime_scaling` | `bool` | `True` | `true` | `N1V2_ML_USE_REGIME_SCALING` | `risk/sizing.py:290` (`VolatilityAdjustedSizer` regime map) | **inert** | Only volatility_adjusted sizer |
| `ml.regime_adx_threshold` | `float` | **hardcoded** `25.0` | ∅ | ∅ | `ml/models/regime.py:84`, `ml/training/dataset.py:388` | single owner (regime rule) | Direct-rule-v1 threshold |
| `ml.regime_volatility_threshold` | `float` | **hardcoded** `0.03` | ∅ | ∅ | `ml/models/regime.py:85`, `ml/training/dataset.py:389` | single owner (regime rule) | — |
| `ml.label_forward_bars` | `int` | **hardcoded** `5` | ∅ | ∅ | `ml/training/dataset.py:430` (`if config else 5`) | **inert** (training offline) | Offline label |
| `ml.label_return_threshold` | `float` | **hardcoded** `0.008` | ∅ | ∅ | `ml/training/dataset.py:431` | **inert** | Offline label |

### 2.5 `backtest` (5 leaves) — `BacktestConfig` `models.py:208-229`

| Config path | Type | Default | `default.json` | ENV var | Consumer(s) | Status | Notes |
|---|---|---|---|---|---|---|---|
| `backtest.start_date` | `datetime\|None` UTC | `None` | `"2022-06-01T00:00:00Z"` | `N1V2_BACKTEST_START_DATE` | `core/bar_orchestrator.py:298-299` pre-fetch, `main.py:244` CLI override, `models.py:512-514` validate BACKTEST/OPTIMIZE | single owner (orchestrator/backtest) | Required for BACKTEST/OPTIMIZE |
| `backtest.end_date` | `datetime\|None` UTC | `None` | `"2024-06-01T00:00:00Z"` | `N1V2_BACKTEST_END_DATE` | same | single owner | `start < end` validated |
| `backtest.slippage_pct` | `Decimal` | `"0.001"` str→Decimal | `"0.001"` | `N1V2_BACKTEST_SLIPPAGE_PCT` | **0 prod hits** (BacktestExecutor uses `execution.backtest_slippage_atr_multiplier`; only doc refs) | **dead** | Stale key; ATR slippage supersedes (§3.1) |
| `backtest.data_path` | `str` | `"historical_data"` | `"historical_data"` | `N1V2_BACKTEST_DATA_PATH` | `core/factory.py:200`, `backtest/data_manifest.py:99` | shared — legitimate | Parquet root |
| `backtest.reports_dir` | `str` | `"reports"` | `"reports"` | `N1V2_BACKTEST_REPORTS_DIR` | `backtest/report.py:128`, `main.py:149` | shared — legitimate | Output dir |

### 2.6 `observability` (5 leaves) — `ObservabilityConfig` `models.py:231-240`

| Config path | Type | Default | `default.json` | ENV var | Consumer(s) | Status | Notes |
|---|---|---|---|---|---|---|---|
| `observability.log_level` | `str` | `DEFAULT_OBSERVABILITY_LOG_LEVEL="INFO"` | `"WARNING"` | `N1V2_OBSERVABILITY_LOG_LEVEL` | `main.py:216` `configure_logging`, `infrastructure/observability/logger.py:12` | single owner (main/logger) | — |
| `observability.prometheus_enabled` | `bool` | `False` | ∅ | `N1V2_OBSERVABILITY_PROMETHEUS_ENABLED` | **0 prod `config.` hits** (metrics module is no-op proxy; callers never guard on `prometheus_enabled` — `infrastructure/observability/metrics.py:107`) | **dead** | Module exists but flag unread |
| `observability.prometheus_port` | `int` | `9090` | ∅ | `N1V2_OBSERVABILITY_PROMETHEUS_PORT` | **0 prod hits** | **dead** | — |
| `observability.otel_enabled` | `bool` | `False` | ∅ | `N1V2_OBSERVABILITY_OTEL_ENABLED` | **0 prod `config.` hits** (tracing module returns no-op tracer regardless) | **dead** | — |
| `observability.otel_endpoint` | `str` | `""` | ∅ | `N1V2_OBSERVABILITY_OTEL_ENDPOINT` | **0 prod hits** | **dead** | — |

### 2.7 `notifier` (5 leaves) — `NotifierConfig` `models.py:243-252` — **absent from `default.json`**

| Config path | Type | Default | `default.json` | ENV var | Consumer(s) | Status | Notes |
|---|---|---|---|---|---|---|---|
| `notifier.discord_webhook_url` | `str` | `""` | ∅ | `N1V2_NOTIFIER_DISCORD_WEBHOOK_URL` | `core/alerting.py:101`, `notifier/discord.py:42` | shared — legitimate | Must be env-provided; loader warns on credential-shaped JSON |
| `notifier.cooldown_seconds` | `int` | `60` | ∅ | `N1V2_NOTIFIER_COOLDOWN_SECONDS` | `notifier/discord.py:175,180` | single owner (notifier) | — |
| `notifier.enabled` | `bool` | `True` | ∅ | `N1V2_NOTIFIER_ENABLED` | `core/alerting.py:104` | single owner | — |
| `notifier.max_retries` | `int` | `3` | ∅ | `N1V2_NOTIFIER_MAX_RETRIES` | `notifier/discord.py:186` | single owner | — |
| `notifier.retry_base_delay_seconds` | `float` | `1.0` | ∅ | `N1V2_NOTIFIER_RETRY_BASE_DELAY_SECONDS` | `notifier/discord.py:187` | single owner | — |

### 2.8 `api` (6 leaves) — `ApiConfig` `models.py:255-265` — **absent from `default.json`**

| Config path | Type | Default | `default.json` | ENV var | Consumer(s) | Status | Notes |
|---|---|---|---|---|---|---|---|
| `api.api_key` | `str` | `""` | ∅ | `N1V2_API_API_KEY` | `api/middleware.py:49` auth, `models.py:496-497` validate LIVE/PAPER requires non-empty | single owner (middleware) | — |
| `api.host` | `str` | `"0.0.0.0"` | ∅ | `N1V2_API_HOST` | `api/server.py:84,118` | single owner (server) | — |
| `api.port` | `int` | `8080` | ∅ | `N1V2_API_PORT` | `api/server.py:84,119` | single owner | — |
| `api.enabled` | `bool` | `True` | ∅ | `N1V2_API_ENABLED` | **0 prod `config.api.enabled` hits** (server always started in PAPER/LIVE `main.py:344`; no gate) | **dead** | Flag defined but never checked |
| `api.enable_docs` | `bool` | `False` | ∅ | ∅ (no ENV) | `api/server.py:52-53` | single owner (server) | — |
| `api.signal_buffer_size` | `int` | `100` | ∅ | ∅ | `api/server.py:56` | single owner | — |

### 2.9 `security` (2 leaves) — `SecurityConfig` `models.py:268-274` — **absent from `default.json`**

| Config path | Type | Default | `default.json` | ENV var | Consumer(s) | Status | Notes |
|---|---|---|---|---|---|---|---|
| `security.sanitize_inputs` | `bool` | `True` | ∅ | `N1V2_SECURITY_SANITIZE_INPUTS` | **0 prod `config.security.*` hits** (sanitizer `infrastructure/security/sanitizer.py:28` uses hardcoded `max_length=1024` per call; no `config` wiring) | **dead** | Flag defined + env-mappable but never read |
| `security.max_input_length` | `int` | `1024` | ∅ | `N1V2_SECURITY_MAX_INPUT_LENGTH` | **0 prod hits** | **dead** | Hardcoded 1024/20/2048 in sanitizer, not `config` |

### 2.10 `cache` (2 leaves) — REMOVED (orphaned `CacheConfig` deleted; 0 production reads)

> **Removal record:** `CacheConfig` (`models.py`), `DEFAULT_CACHE_TTL_SECONDS`/`DEFAULT_CACHE_MAX_SIZE` (`defaults.py`), `N1V2_CACHE_*` (`env_var_schema.py`), and the `default.json` `cache` block were deleted after direct-grep verification of 0 production reads (`data/cache.py` was already gone since `b8587d5`). The table below is the historical audit record.

| Config path | Type | Default | `default.json` | ENV var | Consumer(s) | Status | Notes |
|---|---|---|---|---|---|---|---|
| `cache.ttl_seconds` | `int` | `300` | `300` | `N1V2_CACHE_TTL_SECONDS` | `data/cache.py:29` (`OHLCVCache`), `execution/idempotency.py:37` doc default, `ml/features/store.py:17` unrelated (own TTL) | single owner (data cache) | TTL is shared-name but `ml.feature_store_ttl_seconds` is separate |
| `cache.max_size` | `int` | `1000` | ∅ | `N1V2_CACHE_MAX_SIZE` | `data/cache.py:30`, `ml/serving/cache.py:30` (`getattr(...,1000)` fallback) | shared — legitimate (different caches use own `max_size`) | Note `ml.prediction_cache_max_size` is separate |

### 2.11 `portfolio` (4 leaves) — `PortfolioConfig` `models.py:286-294`

| Config path | Type | Default | `default.json` | ENV var | Consumer(s) | Status | Notes |
|---|---|---|---|---|---|---|---|
| `portfolio.tracking_enabled` | `bool` | `True` | ∅ | `N1V2_PORTFOLIO_TRACKING_ENABLED` | **0 prod `config.portfolio.tracking_enabled` hits** | **dead** | Tracker always active; flag never checked |
| `portfolio.snapshot_interval_seconds` | `int` | `60` | ∅ | `N1V2_PORTFOLIO_SNAPSHOT_INTERVAL_SECONDS` | **0 prod hits** | **dead** | Defined but never read |
| `portfolio.initial_cash` | `Decimal` | `Decimal("10000")` | `"10000.00"` | ∅ (no ENV) | `portfolio/tracker.py:58,60` (`_cash/_peak_equity`), `risk/sizing.py:145,164,187,227,308` (Kelly/Fixed/Vol caps), `execution/executors/paper.py:41` (`_simulated_balance`) | **shared — legitimate, SINGLE CAPITAL SOURCE** | **Canonical capital** post `d5ad665`/`eb3c897`; `paper_initial_balance`/`initial_capital` grep hits only historical docs/tests (see §3.2) |
| `portfolio.reconciliation_interval_seconds` | `int` | `60` | ∅ | ∅ | `portfolio/tracker.py:731` | single owner (tracker) | — |

### 2.12 `execution` (13 leaves) — `ExecutionConfig` `models.py:297-314`

| Config path | Type | Default | `default.json` | ENV var | Consumer(s) | Status | Notes |
|---|---|---|---|---|---|---|---|
| `execution.order_rate_limit` | `int` | `10` | ∅ | ∅ (no ENV) | `execution/exchange/rate_limiter.py:48` (`_Bucket(order_rate_limit)`) via `config.execution` | **single owner** (rate limiter) but **ENV gap** | Factory passes whole `config` → `RateLimiter(config)`; ENV not mapped (intentional? flagged §5) |
| `execution.read_rate_limit` | `int` | `50` | ∅ | ∅ | `rate_limiter.py:49` | single owner | Same |
| `execution.rate_limit_timeout_seconds` | `int` | `30` | ∅ | ∅ | `rate_limiter.py:47` (bucket timeout) | single owner | Same |
| `execution.ws_poll_interval_seconds` | `int` | `2` | `30` | ∅ | `core/bar_orchestrator.py:573` (`float(ws_poll)`), `execution/exchange/client.py:375,565` fetch_ohlcv fallback | shared — legitimate | 2→30 override in `default.json` |
| `execution.backtest_slippage_atr_multiplier` | `Decimal` | `Decimal("0.1")` | `"0.1"` | ∅ | `execution/executors/backtest.py:107`, `execution/executors/paper.py:64` (`<15 bars` fallback threshold), `core/position_lifecycle.py:320` SL slippage, `portfolio/tracker.py:489` | shared — legitimate | Single ATR slippage source |
| `execution.taker_fee_pct` | `Decimal` | `Decimal("0.0006")` | `"0.0006"` | ∅ | `core/bar_orchestrator.py:500`, `core/signal_decision.py:373`, `core/position_lifecycle.py:333,335,417`, `execution/executors/paper.py:79`, `execution/executors/backtest.py:115` | shared — legitimate | Single taker source |
| `execution.maker_fee_pct` | `Decimal` | `Decimal("0.0002")` | `"0.0002"` | ∅ | `core/position_lifecycle.py:298`, `execution/executors/backtest.py:117,244` (maker vs taker branch) | shared — legitimate | Single maker source |
| `execution.paper_slippage_pct` | `Decimal` | `Decimal("0.0005")` | `"0.0005"` | ∅ | `execution/executors/paper.py:72` (fallback when `<15 bars`) | single owner (paper executor) | ATR fallback |
| `execution.fill_timeout_seconds` | `int` | `30` | ∅ | ∅ | `execution/executors/live.py:97` | single owner (live) | — |
| `execution.idempotency_ttl_seconds` | `int` | `300` | ∅ | `N1V2_EXECUTION_IDEMPOTENCY_TTL_SECONDS` | `core/factory.py:112` (`IdempotencyRegistry`), `execution/idempotency.py:37` doc | single owner (idempotency) | Only execution field with ENV coverage |
| `execution.signal_replacement_enabled` | `bool` | `True` | `true` | ∅ | `core/signal_decision.py:519` gate | single owner (signal decision) | — |
| `execution.signal_replacement_min_confidence_delta` | `Decimal` | `"0.10"` str→Decimal | `"0.03"` | ∅ | `core/signal_decision.py:524` (`new_conf >= existing + delta`) | single owner | 0.10→0.03 override |
| `execution.signal_replacement_min_holding_bars` | `int` | `4` | `2` | ∅ | `core/signal_decision.py:531` (backtest-only `bars_held >=`) | single owner | 4→2 override |

### 2.13 `optimizer` (6 leaves) — `OptimizerConfig` `models.py:317-332`

| Config path | Type | Default | `default.json` | ENV var | Consumer(s) | Status | Notes |
|---|---|---|---|---|---|---|---|
| `optimizer.enabled` | `bool` | `False` | ∅ | `N1V2_OPTIMIZER_ENABLED` | **0 prod `config.optimizer.enabled` hits** (mode is CLI `--mode optimize`, not config flag) | **dead** | Flag never checked; `main.py:267` checks `mode==OPTIMIZE` |
| `optimizer.max_iterations` | `int` | `50` | `250` | `N1V2_OPTIMIZER_MAX_ITERATIONS` | `main.py:139` (`_populate_search_space` not, but `optimizer/engine.py:79` `max_iterations`) | single owner (optimizer) | 50→250 override |
| `optimizer.random_seed` | `int` | `42` | `13` | `N1V2_OPTIMIZER_RANDOM_SEED` | `optimizer/engine.py:80` | single owner | 42→13 |
| `optimizer.target_metric` | `str` | `"sharpe_ratio"` | `"profit_factor"` | `N1V2_OPTIMIZER_TARGET_METRIC` | `optimizer/engine.py:81` | single owner | sharpe→profit_factor |
| `optimizer.search_strategy` | `str` | `"random"` | ∅ | `N1V2_OPTIMIZER_SEARCH_STRATEGY` | **0 prod `config.optimizer.search_strategy` hits** (search strategy hardcoded `random` in `main.py: _populate_search_space`; `optimizer/search.py` has strategy but not wired to config) | **dead** | Defined + env-mappable but unread |
| `optimizer.max_parallel_trials` | `int` | `1` (`ge=1 le=16`) | `4` | ∅ (no ENV) | `optimizer/engine.py:112,124` | single owner | 1→4 override; ENV gap flagged §5 |

### 2.14 `strategy` scalars (4) + sub-leaves (26) — `StrategyConfig` `models.py:416-457` + leaf configs `334-413`

| Config path | Type | Default | `default.json` | ENV var | Consumer(s) | Status | Notes |
|---|---|---|---|---|---|---|---|
| `strategy.enabled_strategies` | `list[str]` | `[]` (factory) | 8 FQCNs | ∅ | `core/factory.py:374` dynamic import, `backtest/report.py:288` header | single owner (factory) | — |
| `strategy.symbols` | `list[str]` | `DEFAULT_TRADING_SYMBOLS=["BTC/USDT"]` | 5 symbols | ∅ | `core/bar_orchestrator.py:296` pre-fetch + union (strategy symbols), but `bot_engine.py:506` uses `trading.symbols` | **drift risk duplicate** with `trading.symbols` (§3.1) | Same roster, two keys |
| `strategy.timeframes` | `list[Timeframe]` | `[DEFAULT_TRADING_TIMEFRAME="1h"]` | `["4h"]` | ∅ | `core/bar_orchestrator.py:297`, `core/alerting.py:384` annualization | **drift risk duplicate** with `trading.timeframe` | Singular vs plural |
| `strategy.max_signals_per_cycle` | `int` | `10` | `10` | ∅ | `strategy/signals/combiner.py:22,120` (fallback 10) | single owner (combiner) | — |
| `strategy.ema_cross.fast_period` | `int` | `12` | `12` | `N1V2_STRATEGY_EMA_CROSS_FAST_PERIOD` | `strategy/impls/ema_cross.py:33-34` | single owner | — |
| `strategy.ema_cross.slow_period` | `int` | `26` | `26` | `N1V2_STRATEGY_EMA_CROSS_SLOW_PERIOD` | `strategy/impls/ema_cross.py:33` | single owner | — |
| `strategy.ema_cross.ml_weight` | `Decimal` | `Decimal("0.3")` | `0.3` | `N1V2_STRATEGY_EMA_CROSS_ML_WEIGHT` | `strategy/impls/ema_cross.py:127` (`ml_contradiction`) + blend | single owner | — |
| `strategy.rsi.period` | `int` | `14` | `14` | `N1V2_STRATEGY_RSI_PERIOD` | `strategy/impls/rsi.py:33` | single owner | — |
| `strategy.rsi.oversold` | `Decimal` | `Decimal("30")` | `30` | `N1V2_STRATEGY_RSI_OVERSOLD` | `strategy/impls/rsi.py:33` | single owner | — |
| `strategy.rsi.overbought` | `Decimal` | `Decimal("70")` | `70` | `N1V2_STRATEGY_RSI_OVERBOUGHT` | `strategy/impls/rsi.py:33` | single owner | — |
| `strategy.rsi.ml_weight` | `Decimal` | `Decimal("0.3")` | `0.3` | `N1V2_STRATEGY_RSI_ML_WEIGHT` | `strategy/impls/rsi.py` | single owner | — |
| `strategy.macd.fast_period` | `int` | `12` | `12` | `N1V2_STRATEGY_MACD_FAST_PERIOD` | `strategy/impls/macd.py:33` | single owner | — |
| `strategy.macd.slow_period` | `int` | `26` | `26` | `N1V2_STRATEGY_MACD_SLOW_PERIOD` | `strategy/impls/macd.py` | single owner | — |
| `strategy.macd.signal_period` | `int` | `9` | `9` | `N1V2_STRATEGY_MACD_SIGNAL_PERIOD` | `strategy/impls/macd.py` | single owner | — |
| `strategy.macd.ml_weight` | `Decimal` | `Decimal("0.3")` | `0.3` | `N1V2_STRATEGY_MACD_ML_WEIGHT` | `strategy/impls/macd.py` | single owner | — |
| `strategy.bollinger.period` | `int` | `20` | `20` | `N1V2_STRATEGY_BOLLINGER_PERIOD` | `strategy/impls/bollinger.py` | single owner | — |
| `strategy.bollinger.num_std` | `Decimal` | `Decimal("2.0")` | `2.0` | `N1V2_STRATEGY_BOLLINGER_NUM_STD` | `strategy/impls/bollinger.py` | single owner | — |
| `strategy.bollinger.ml_weight` | `Decimal` | `Decimal("0.3")` | `0.3` | `N1V2_STRATEGY_BOLLINGER_ML_WEIGHT` | `strategy/impls/bollinger.py` | single owner | — |
| `strategy.atr_breakout.atr_period` | `int` | `14` | `14` | `N1V2_STRATEGY_ATR_BREAKOUT_ATR_PERIOD` | `strategy/impls/atr_breakout.py` | single owner | — |
| `strategy.atr_breakout.lookback` | `int` | `20` | `20` | `N1V2_STRATEGY_ATR_BREAKOUT_LOOKBACK` | `strategy/impls/atr_breakout.py` | single owner | — |
| `strategy.atr_breakout.atr_multiplier` | `Decimal` | `Decimal("1.5")` | `1.5` | `N1V2_STRATEGY_ATR_BREAKOUT_ATR_MULTIPLIER` | `strategy/impls/atr_breakout.py` | single owner | **Naming collision** with `risk.atr_multiplier` (§3) but distinct semantics |
| `strategy.atr_breakout.ml_weight` | `Decimal` | `Decimal("0.3")` | `0.3` | `N1V2_STRATEGY_ATR_BREAKOUT_ML_WEIGHT` | `strategy/impls/atr_breakout.py` | single owner | — |
| `strategy.donchian.period` | `int` | `20` | `20` | `N1V2_STRATEGY_DONCHIAN_PERIOD` | `strategy/impls/donchian.py` | single owner | — |
| `strategy.donchian.ml_weight` | `Decimal` | `Decimal("0.3")` | `0.3` | `N1V2_STRATEGY_DONCHIAN_ML_WEIGHT` | `strategy/impls/donchian.py` | single owner | — |
| `strategy.vwap_pullback.vwap_period` | `int` | `20` | `20` | `N1V2_STRATEGY_VWAP_PULLBACK_VWAP_PERIOD` | `strategy/impls/vwap_pullback.py` | single owner | — |
| `strategy.vwap_pullback.pullback_threshold` | `Decimal` | `Decimal("0.005")` | `0.005` | `N1V2_STRATEGY_VWAP_PULLBACK_PULLBACK_THRESHOLD` | `strategy/impls/vwap_pullback.py` | single owner | — |
| `strategy.vwap_pullback.extension_threshold` | `Decimal` | `Decimal("0.01")` | `0.01` | `N1V2_STRATEGY_VWAP_PULLBACK_EXTENSION_THRESHOLD` | `strategy/impls/vwap_pullback.py` | single owner | — |
| `strategy.vwap_pullback.ml_weight` | `Decimal` | `Decimal("0.3")` | `0.3` | `N1V2_STRATEGY_VWAP_PULLBACK_ML_WEIGHT` | `strategy/impls/vwap_pullback.py` | single owner | — |
| `strategy.obv.obv_ema_period` | `int` | `20` | `20` | `N1V2_STRATEGY_OBV_OBV_EMA_PERIOD` | `strategy/impls/obv.py` | single owner | — |
| `strategy.obv.ml_weight` | `Decimal` | `Decimal("0.3")` | `0.3` | `N1V2_STRATEGY_OBV_ML_WEIGHT` | `strategy/impls/obv.py` | single owner | — |

### 2.15 `core` (2 leaves) — `CoreConfig` `models.py:459-465` — **absent from `default.json`**

| Config path | Type | Default | `default.json` | ENV var | Consumer(s) | Status | Notes |
|---|---|---|---|---|---|---|---|
| `core.watchdog_interval_seconds` | `int` | `30` | ∅ | ∅ (no ENV) | `core/watchdog.py:106` health loop interval | single owner (watchdog) | **ENV gap** — entire `core` namespace has no `ENV_VAR_MAP` |
| `core.max_restart_attempts` | `int` | `3` | ∅ | ∅ | `core/watchdog.py:40,147` failure latch | single owner | Same |

---

## 3. Drift / duplication flags — the capital-field pattern

### 3.1 Active duplication (same purpose, two keys — drift will re-occur)

#### (a) `trading.symbols` ∥ `strategy.symbols` — **HIGH**

* **Shape:** identical roster, both `list[str]`, both default `["BTC/USDT"]` (`defaults.py:29` vs `StrategyConfig.symbols = DEFAULT_TRADING_SYMBOLS`), both 5 symbols in `default.json:5-11` and `39-44`. Both env? Only `trading.symbols` has `N1V2_TRADING_SYMBOLS`; `strategy.symbols` has no ENV.
* **Consumers:** `trading.symbols` → `core/bot_engine.py:506` (owns `Runtime.start(symbols=)` iteration order), `core/bar_orchestrator.py:579` (poll loop); `strategy.symbols` → `core/bar_orchestrator.py:296` (pre-fetch `config.strategy.symbols` + `timeframes` union loop). At present both are 5 identical symbols so no divergence, but **two sources of truth for roster** is the exact capital-field shape.
* **Why drift risk:** a future edit to one without the other (or an env override that only covers `trading.symbols`) silently diverges the universe used for iteration vs the universe used for pre-fetch. No cross-validation in `models.py` or `loader.py`.
* **Historical proof this shape bites:** `portfolio.initial_cash` vs `execution.paper_initial_balance` vs `backtest.initial_capital` was the same: three keys for one capital, diverging silently.

#### (b) `trading.timeframe` (singular) ∥ `strategy.timeframes` (plural array) — **MEDIUM**

* **Shape:** singular `Timeframe` (`models.py:133`) vs `list[Timeframe]` (`models.py:426-429` with `coerce_timeframes` validator). Defaults `1h` vs `[1h]`, `default.json` `4h` vs `["4h"]`. Only `trading.timeframe` has ENV (`N1V2_TRADING_TIMEFRAME`); `strategy.timeframes` has no ENV.
* **Consumers:** `trading.timeframe` → `core/bar_orchestrator.py:574` (`trading.timeframe` for poll interval), `core/alerting.py:384` annualization; `strategy.timeframes` → `core/bar_orchestrator.py:297` (`strategy.timeframes` union), `core/alerting.py:384` same.
* **Why drift risk:** multi-TF was intended (`strategy.timeframes` is the extensible key), but `trading.timeframe` is the legacy singular. They can disagree (e.g., override one via CLI/env, forget the other). No sync check.

#### (c) Slippage triple — `backtest.slippage_pct` vs `execution.backtest_slippage_atr_multiplier` vs `execution.paper_slippage_pct` — **MEDIUM (dead key retained)**

* **Shape:** three slippage leaves with overlapping names but distinct semantics.
  * `backtest.slippage_pct:Decimal("0.001")` — percentage slippage (stale).
  * `execution.backtest_slippage_atr_multiplier:Decimal("0.1")` — adverse ATR slippage on SL (`core/position_lifecycle.py:320`).
  * `execution.paper_slippage_pct:Decimal("0.0005")` — fallback when `len(bars)<15` (`execution/executors/paper.py:72`).
* **Evidence:** `backtest.slippage_pct` has **0 prod `config.` hits** (only `paper.py:11` doc comment says paper slippage is superseded by ATR). `BacktestExecutor` (`execution/executors/backtest.py:107`) reads only `backtest_slippage_atr_multiplier`. The stale `backtest.slippage_pct` is kept in `default.json:"0.001"` and schema for compat but never consumed — identical to the retained `paper_initial_balance` before its removal.
* **Why drift risk:** a future dev could set `backtest.slippage_pct` expecting it to affect backtest, see no effect, and be confused. The name collision masks the live knob.

#### (d) Confidence double — `risk.min_ml_confidence` vs `ml.confidence_threshold` / `ml.regime_confidence_threshold` — **LOW (semantic duplication)**

* **Shape:** `risk.min_ml_confidence:Decimal("0.0")` (live gate, `core/factory.py:233` → `MLConfidenceFilter`) vs `ml.confidence_threshold:float(0.6)` / `regime_confidence_threshold:float(0.6)` (never read in prod — 0 hits). Separate namespaces, same concept (confidence gate), different defaults and types (Decimal vs float).
* **Why drift risk:** a doc or experiment could refer to "confidence threshold" and set the wrong one.

#### (e) Naming collision — `risk.atr_multiplier:Decimal("2.0"→"4.0")` vs `strategy.atr_breakout.atr_multiplier:Decimal("1.5")` — **LOW (not a duplicate, but collision)**

* **Shape:** same leaf name `atr_multiplier`, different namespace, distinct semantics (stop distance vs breakout band offset). Both live (`risk/stops.py:84` vs `strategy/impls/atr_breakout.py`). Not drift today, but flagged as the kind of name sharing that enables future confusion (same pattern as `trading.symbols`/`strategy.symbols` but intentional here).

### 3.2 Historical duplication — CLOSED

#### `portfolio.initial_cash` vs `execution.paper_initial_balance` vs `backtest.initial_capital` — **FIXED** `d5ad665`/`eb3c897`

* **What it was:** three keys for one capital. Fixed by removing `execution.paper_initial_balance` and `backtest.initial_capital` from schema/defaults/env/json; canonical is now `portfolio.initial_cash:Decimal("10000")` (`defaults.py:127`, `models.py:293`, `config/default.json:110:"10000.00"`). Consumers unified to `portfolio/tracker.py:58,60`, `risk/sizing.py:145,164,187,227,308`, `execution/executors/paper.py:41` (retired `500K paper_initial_balance` comment still at `test_paper_executor.py:85` as guard).
* **Grep proof:** `paper_initial_balance|initial_capital` hits only `refactor-baseline-manifest.json:30` (commit message), `docs/n1v2_architecture_map.md:856,861` (historical table), `tests/unit/execution/test_paper_executor.py:85` comment. Zero hits in `infrastructure/config/*` or `config/default.json`.
* **Why it matters here:** proof this drift shape is real, not hypothetical.

### 3.3 ENV-coverage gaps (file-only leaves — intentional or drift?)

48 of 128 leaves have **no `ENV_VAR_MAP` entry** — must be set via `config/default.json` or rely on `defaults.py`. Most are intentional (fees, slippage, stop math), but some are surprising:

| Leaves with no ENV var | Why surprising |
|---|---|
| `risk.risk_per_trade_pct`, `risk.atr_multiplier`, `risk.reward_risk_ratio`, `risk.fixed_stop_pct`, `risk.max_daily_loss_usdt`, `risk.min_ml_confidence`, `risk.ml_contradiction_threshold`, `risk.sizing_algorithm`, `risk.stop_calculator`, `risk.min_stop_distance_pct`, `risk.trailing_*`, `risk.partial_*` (15 leaves) | Risk tuning cannot be env-overridden; at least `atr_multiplier` and `min_ml_confidence` were historically tuned via optimizer — now file-only |
| `ml.feature_store_ttl_seconds`, `prediction_cache_*`, `model_dir`, `regime_*`, `label_*` (8 leaves) | ML tuning file-only; `model_dir` especially surprising |
| `execution.order_rate_limit`, `read_rate_limit`, `rate_limit_timeout_seconds`, `ws_poll_interval_seconds`, `backtest_slippage_atr_multiplier`, `taker/maker_fee_pct`, `paper_slippage_pct`, `fill_timeout_seconds`, `signal_replacement_*` (12 leaves) | Fees/slippage/env-sensitive poll interval cannot be env-overridden; `ws_poll` is env-sensitive |
| `portfolio.initial_cash` | **Capital** cannot be env-overridden — the one field that already drifted once |
| `portfolio.reconciliation_interval_seconds` | — |
| `api.enable_docs`, `api.signal_buffer_size` | Docs toggle file-only |
| `optimizer.max_parallel_trials` | File-only despite `optimizer.*` otherwise env-mapped |
| `strategy.enabled_strategies`, `strategy.symbols`, `strategy.timeframes`, `strategy.max_signals_per_cycle` (4 leaves) | Roster/topology file-only |
| `core.watchdog_interval_seconds`, `core.max_restart_attempts` (2 leaves) | **Entire `core` namespace has zero ENV coverage** |
| `DEFAULT_STRATEGY` dict in `defaults.py:170-179` | Orphan constant — not even a leaf, never imported |

Not every gap is a bug — many are intentionally file-only (fees, stop math). The table flags which gaps deserve explicit "intentionally file-only" documentation.

### 3.4 Default-value divergences (`default.json` overrides `defaults.py`)

16 leaves where `default.json` intentionally overrides `defaults.py` — not drift today, but a second source of truth for defaults:

| Leaf | `defaults.py` | `default.json` | Consumer impact |
|---|---|---|---|
| `risk.max_drawdown_pct` | `0.05` | `0.1` | CB trip 2× looser |
| `risk.max_position_size_pct` | `0.20` | `0.3` | Kelly cap 50% larger |
| `risk.atr_multiplier` | `2.0` | `4.0` | Stops 2× wider |
| `risk.max_total_exposure_pct` | `0.80` | `0.6` | Portfolio cap tighter |
| `risk.min_reward_risk_ratio` | `1.5` | `"2.0"` | R:R gate stricter |
| `trading.max_open_positions` | `5` | `10` | 2× more positions |
| `trading.symbols` | `["BTC/USDT"]` | 5 symbols | Universe 5× |
| `trading.timeframe` | `1h` | `4h` | Bar granularity |
| `execution.ws_poll_interval_seconds` | `2` | `30` | **15×** poll slower |
| `execution.signal_replacement_min_confidence_delta` | `"0.10"` | `"0.03"` | Replacement 3× easier |
| `execution.signal_replacement_min_holding_bars` | `4` | `2` | Holding 2× looser |
| `optimizer.max_iterations` | `50` | `250` | 5× more trials |
| `optimizer.random_seed` | `42` | `13` | Different seed |
| `optimizer.target_metric` | `sharpe_ratio` | `profit_factor` | Different objective |
| `optimizer.max_parallel_trials` | `1` | `4` | 4× parallelism |
| `observability.log_level` | `INFO` | `WARNING` | Quieter logs |

Documented here so a future defaults audit has a single list.

### 3.5 Hardcoded-fallback divergence (when `config is None`)

| Leaf | Hardcoded fallback actually used | Where | Divergence |
|---|---|---|---|
| `ml.label_forward_bars` / `label_return_threshold` | `5` / `0.008` (`ml/training/dataset.py:37-38` `_FORWARD_BARS/_SIGNAL_RETURN_THRESHOLD`) | `dataset.py:430-431` `config.ml.label_* if config else 5/0.008` | Outer constant duplicated inline; if training is ever called without config, value matches today but diverges if defaults ever change |
| `ml.regime_adx_threshold` / `regime_volatility_threshold` | `25.0` / `0.03` (`dataset.py:388-389` fallback) | `dataset.py:388-389` hardcode | Same |
| `ml.prediction_cache_max_size` / `ttl` | `1000` / `3600` (`ml/serving/cache.py:30,36` `getattr(...,1000/3600)`) | `cache.py:30,36,43` | Magic numbers duplicate `defaults.py:68-69` |
| `risk.min_stop_distance_pct` | `Decimal("0.005")` hardcoded inline (`models.py:162`) with no `DEFAULT_*` | `risk/stops.py:107` floor | No single source for default |
| `sizing_algorithm` / `stop_calculator` / strategy leaf defaults | Hardcoded inline in `models.py:160-162,334-413` | — | No `DEFAULT_*` constant |

---

## 4. Dead / inert / orphan inventory

> **Dead** = 0 prod `config.<path>` hits (verified via per-key grep, §2). **Inert** = read but code path dead at default config. **Orphan** = `defaults.py` constant never imported.

### 4.1 Dead leaves (0 prod consumers) — **11 leaves**

| Leaf | Type | Default | ENV | Evidence |
|---|---|---|---|---|
| `exchange.timeout_ms` | `int` | `30000` | `N1V2_EXCHANGE_TIMEOUT_MS` | 0 hits (client uses hardcoded retry delays) |
| `exchange.max_retries` | `int` | `3` | `N1V2_EXCHANGE_MAX_RETRIES` | 0 hits |
| `risk.reward_risk_ratio` | `Decimal` | `2.0` | ∅ | 0 hits; live code uses `min_reward_risk_ratio` |
| `ml.model_path` | `str` | `"models"` | `N1V2_ML_MODEL_PATH` | 0 hits; prod uses `ml.model_dir:Path` |
| `ml.confidence_threshold` | `float` | `0.6` | `N1V2_ML_CONFIDENCE_THRESHOLD` | 0 hits; prod uses `risk.min_ml_confidence` |
| `ml.regime_confidence_threshold` | `float` | `0.6` | `N1V2_ML_REGIME_CONFIDENCE_THRESHOLD` | 0 hits |
| `backtest.slippage_pct` | `Decimal` | `"0.001"` | `N1V2_BACKTEST_SLIPPAGE_PCT` | 0 prod hits; backtest uses `execution.backtest_slippage_atr_multiplier` |
| `observability.prometheus_enabled` | `bool` | `False` | `N1V2_OBSERVABILITY_PROMETHEUS_ENABLED` | 0 `config.` hits (metrics module is no-op proxy) |
| `observability.prometheus_port` | `int` | `9090` | `N1V2_OBSERVABILITY_PROMETHEUS_PORT` | 0 hits |
| `observability.otel_enabled` | `bool` | `False` | `N1V2_OBSERVABILITY_OTEL_ENABLED` | 0 hits |
| `observability.otel_endpoint` | `str` | `""` | `N1V2_OBSERVABILITY_OTEL_ENDPOINT` | 0 hits |
| `security.sanitize_inputs` | `bool` | `True` | `N1V2_SECURITY_SANITIZE_INPUTS` | 0 `config.security.*` hits; sanitizer uses per-call hardcoded lengths |
| `security.max_input_length` | `int` | `1024` | `N1V2_SECURITY_MAX_INPUT_LENGTH` | 0 hits |
| `portfolio.tracking_enabled` | `bool` | `True` | `N1V2_PORTFOLIO_TRACKING_ENABLED` | 0 hits; tracker always active |
| `portfolio.snapshot_interval_seconds` | `int` | `60` | `N1V2_PORTFOLIO_SNAPSHOT_INTERVAL_SECONDS` | 0 hits |
| `api.enabled` | `bool` | `True` | `N1V2_API_ENABLED` | 0 `config.api.enabled` hits; server always started |
| `optimizer.enabled` | `bool` | `False` | `N1V2_OPTIMIZER_ENABLED` | 0 hits; mode is CLI `--mode optimize` |
| `optimizer.search_strategy` | `str` | `"random"` | `N1V2_OPTIMIZER_SEARCH_STRATEGY` | 0 hits |

*(Exact count 17 including security/portfolio/api/optimizer leaves; table groups them contiguously.)*

### 4.2 Inert leaves (read, but code path dead at default `N1V2Config`)

| Leaf | When inert | Consumer |
|---|---|---|
| `risk.risk_per_trade_pct` | `sizing_algorithm=="kelly"` (default) | `risk/sizing.py:184` |
| `risk.target_volatility` | `sizing_algorithm=="volatility_adjusted"` only | `risk/sizing.py:283` |
| `risk.fixed_stop_pct` | `stop_calculator=="fixed_pct"` only | `risk/stops.py:158` |
| `risk.trailing_*` (2 leaves) | `stop_calculator=="trailing"` only | `portfolio/tracker.py:485,489` |
| `risk.partial_take_profit_*` (2 leaves) | `partial_take_profit_enabled==false` | `portfolio/tracker.py:202,210`, `risk/stops.py:131` |
| `risk.ml_contradiction_threshold` | always (intentionally returns False) | `strategy/base.py:132` |
| `risk.min_ml_confidence` | `0.0` → passes all (gate is no-op today) | `strategy/signals/filter.py:34` |
| `ml.data_path` | live/paper uses `backtest.data_path` branch in `core/factory.py:200-202` | `core/factory.py:202` |
| `ml.use_regime_scaling` | `sizing_algorithm=="volatility_adjusted"` only | `risk/sizing.py:290` |
| `ml.label_*` (2 leaves) | `ml/training/*` offline by design | `ml/training/dataset.py:430-431` |
| `ml.feature_store_ttl_seconds` | diagnostics/tests only in prod | `ml/features/store.py:47` |

Inert ≠ dead — these are intentionally off at default config. Flagged so a defaults change doesn't silently activate stale values.

### 4.3 Orphan constants (in `defaults.py`, never imported by `models.py`)

| Constant | Value | Evidence |
|---|---|---|
| `DEFAULT_STRATEGY: dict[str,Any]` | `{ema_cross:{...}, rsi:{...}, ...}` (`defaults.py:170-179`) | 0 imports; `models.py:334-413` hardcodes same values inline per-strategy. Stale duplicate. |

---

## 5. Direct `os.environ` reads (bypassing `N1V2Config`)

### 5.1 The only `N1V2_` bypass — `models.py:525,529`

```python
# infrastructure/config/models.py:522-532 — validate_for_mode(PAPER)
elif mode == TradingMode.PAPER:
    if not self.exchange.base_url:
        raise ConfigError("exchange.base_url is required for PAPER mode")
    if not os.environ.get("N1V2_EXCHANGE_API_KEY"):          # ← bypass 1
        raise ConfigError("N1V2_EXCHANGE_API_KEY environment variable not set — required for paper trading")
    if not os.environ.get("N1V2_EXCHANGE_API_SECRET"):       # ← bypass 2
        raise ConfigError("N1V2_EXCHANGE_API_SECRET environment variable not set — required for paper trading")
```

* **Is this the only instance?** **Yes** — grep `os.environ` across prod (excluding `tests/`, `scripts/`, `.venv`) returns exactly 6 hits, only 2 read `N1V2_` keys (above). The other 4 are:
  * `infrastructure/config/env_var_schema.py:204-205` `if env_name in os.environ: raw = os.environ[env_name]` — **canonical loader** that *feeds* `N1V2Config` (via `parse_env_overrides()` → `loader.py:127-129` deep-merge, highest priority). Not a bypass — it's the designated env→config path.
  * `infrastructure/security/secrets.py:45` `os.environ.get(ref.env_var)` — generic `SecretRef` resolver (not `N1V2_` specific).
  * `notifier/discord.py:22-23` `os.environ.setdefault("AIOHTTP_NO_IPV6","1")` / `"AIODNS_USE_THREADED_RESOLVER"` — transport fix, not config.
* **Why it matters:** `validate_for_mode` checks `os.environ` *directly* instead of checking `self.exchange.api_key/api_secret` (which would already contain the env-overridden value via `parse_env_overrides`). This is intentional fail-fast documentation (paper creds must be env-only, not JSON), but it's the **same shape as the credential-shaped JSON warning** (`loader.py:47-67`). For LIVE mode the same check reads `self.exchange.api_key/secret` (not `os.environ`), so PAPER and LIVE validate the same credential via different paths.

### 5.2 `os.getenv` in prod

Zero hits. Prod uses only `os.environ.get / setdefault / in`.

### 5.3 Tests/scripts that bypass config (not prod)

`tests/unit/infrastructure/test_config.py:105,118,131`, `tests/unit/core/test_factory.py:68`, `tests/e2e/test_paper_run.py:32`, `scripts/smoke_test_paper.py:207-208,216,1295,1301`, `scripts/diagnostics/fh_backtest.py:19 FH_DUMP_SECONDS` — test-only, not flagged.

---

## 6. References and cross-checks

* `config/default.json:1-131` — 58 explicit leaves, bare JSON numbers confirmed lossless (Pydantic v2 float→str→Decimal).
* `infrastructure/config/models.py:1-542` — 15 namespaces, 128 dotted leaves, `extra="forbid"` on every sub-model, `validate_for_mode` §5.1.
* `infrastructure/config/defaults.py:1-179` — 83 `DEFAULT_*` + 1 orphan dict; 7 leaves hardcoded inline in `models.py` with no `DEFAULT_*`.
* `infrastructure/config/env_var_schema.py:1-210` — 80-entry `ENV_VAR_MAP`, `_LIST_FIELDS={(trading,symbols)}`, `_coerce_env_value` preserves Decimal precision.
* `infrastructure/config/loader.py:1-145` — merge chain + credential-shaped key warning (`_CREDENTIAL_PATTERNS=("key","secret","password","token")`).
* Consumer refs throughout §2 (representative file:line per leaf; full grep logs in session record).
* Capital-field fix: commits `d5ad665`/`eb3c897` (this session), `refactor-baseline-manifest.json:30`, `tests/unit/execution/test_paper_executor.py:85` guard.
* Prior read-only maps: `docs/n1v2_architecture_map.md` (HEAD `21b946f`), AGENTS.md §§10-18.

---

## 7. Open Questions / Recommended Follow-ups

> Each is scoped to be a separately-tracked task. **No fix is applied here** — this section only names what needs a decision.

| ID | Title | Scope / Files | Why now |
|---|---|---|---|
| **FOLLOW-UP-CFG-01** | **Unify `trading.symbols` vs `strategy.symbols`** | `models.py:132,425`, `core/bot_engine.py:506`, `core/bar_orchestrator.py:296,579`, `env_var_schema.py:24` | Same purpose, two keys, no validator. Env override covers only one. Direct capital-field analog. Decision: deprecate `strategy.symbols` or make it derive from `trading.symbols` + add `model_validator` that fails when they differ. |
| **FOLLOW-UP-CFG-02** | **Unify `trading.timeframe` vs `strategy.timeframes`** | `models.py:133,426`, `core/bar_orchestrator.py:297,574`, `core/alerting.py:384` | Singular vs plural; multi-TF roadmap unclear. Decision: deprecate singular or make `strategy.timeframes` default to `[trading.timeframe]`. |
| **FOLLOW-UP-CFG-03** | **Retire `backtest.slippage_pct`** | `models.py:215`, `defaults.py:78`, `env_var_schema.py:97`, `config/default.json:96`, `execution/executors/backtest.py:107` | Dead key retained for compat; `execution.backtest_slippage_atr_multiplier` is live. Remove or error on use. |
| **FOLLOW-UP-CFG-04** | **Clarify confidence thresholds** | `models.py:152-153` vs `194-195`, `defaults.py:46,65-66` | `risk.min_ml_confidence` is live gate; `ml.confidence_threshold`/`regime_confidence_threshold` dead. Remove dead or wire them + unify types (Decimal vs float). |
| **FOLLOW-UP-CFG-05** | **Remove or wire `risk.reward_risk_ratio`** | `models.py:149`, `defaults.py:43`, `risk/stops.py:91` | Dead vs `min_reward_risk_ratio` live. Delete or document intentional placeholder. |
| **FOLLOW-UP-CFG-06** | **Add ENV coverage for surprising file-only leaves** | `env_var_schema.py:12-152`, §3.3 table | `execution.*` fees/slippage/poll interval and `portfolio.initial_cash` are env-sensitive but file-only. Decide per-leaf "intentionally file-only" vs add mapping. Notably `portfolio.initial_cash` — the one capital field that already drifted — has no ENV var. |
| **FOLLOW-UP-CFG-07** | **Wire or remove `exchange.timeout_ms`/`max_retries`** | `models.py:122-123`, `defaults.py:22-23`, `execution/exchange/client.py:119` | Defined + env-mappable but never read. Either wire to client or delete. |
| **FOLLOW-UP-CFG-08** | **Promote hardcoded inline defaults to `defaults.py`** | `models.py:160-162` (`sizing_algorithm/stop_calculator/min_stop_distance_pct`), `202-205` (`ml.regime/label`), `421-446` (`StrategyConfig` scalars) | Violates single-source-defaults invariant; 7 leaves have no `DEFAULT_*`. |
| **FOLLOW-UP-CFG-09** | **Delete `DEFAULT_STRATEGY` orphan** | `defaults.py:170-179` | Never imported; `models.py` hardcodes same values inline. Delete. |
| **FOLLOW-UP-CFG-10** | **Paper `os.environ` bypass audit** | `models.py:525,529` vs `env_var_schema.py:204` | Paper validates via `os.environ.get`, LIVE via `self.exchange.*`. Document intentional vs unify to `self.exchange.*` after `parse_env_overrides` (which already maps `N1V2_EXCHANGE_*`). No other `N1V2_` bypass exists (verified §5). |
| **FOLLOW-UP-CFG-11** | **Training `config is None` fallbacks** | `ml/training/dataset.py:37-38,388-389,430-431`, `ml/serving/cache.py:30,36` | Hardcoded `5/0.008/25.0/0.03/1000/3600` duplicate `defaults.py`. Require config or import `DEFAULT_*`. |
| **FOLLOW-UP-CFG-12** | **Missing `N1V2_PORTFOLIO_INITIAL_CASH` ENV** | `env_var_schema.py:137-144` (only 2 portfolio ENV vars) | Capital cannot be env-overridden; add or document file-only intent. |
| **FOLLOW-UP-CFG-13** | **Dead observability/security/api flags** | `models.py:237-240,268-274,263`, §4.1 | `prometheus/otel/security/api.enabled/optimizer.*` flags defined + env-mappable but never checked. Remove or wire to actual gates (`metrics.py:107`, `tracing.py:79`, `sanitizer.py:28`, `main.py:344`). |
| **FOLLOW-UP-CFG-14** | **Defaults override inventory** | `config/default.json` vs `defaults.py` §3.4 | 16 intentional overrides are undocumented as a group. Add comment block in `default.json` or `docs/` noting production tuning deltas. |

---

*End of R9 reconnaissance. No file besides this one was created or modified. Each item in §7 is independently scoppable — same pattern as the capital-field fix (`d5ad665`/`eb3c897`).*

---

## 8. Tier-3 closure record (CFG-04/06/08/11/12/14) — HEAD `e4c26e3`

> Applied as one additive batch: no existing value or default changed anywhere (verified: resolved `N1V2Config` identical before/after with env absent). Stale header counts (§0, §3.4, §6) now read **111 schema leaves / 74 `ENV_VAR_MAP` entries / 37 leaves without ENV / 19 `default.json` deltas** (was 128/80/48/16 at `c24c059`; drift is dead-leaf removal `fefb86b`, CFG-01/02 unification `aa077d6`, ML removals `34205c0`, plus the 6 ENV additions below).

### CFG-04 — CLOSED, moot (no action)

`ml.confidence_threshold` / `ml.regime_confidence_threshold` no longer exist — removed in `34205c0`. Repo-wide grep for `confidence_threshold|regime_confidence_threshold|min_ml_confidence` returns exactly one hit, `models.py:132` (`risk.min_ml_confidence`, the live gate). Nothing to clarify.

### CFG-06/12 — 6 ENV entries added; remainder explicitly file-only

Added to `ENV_VAR_MAP` (`env_var_schema.py`): `N1V2_PORTFOLIO_INITIAL_CASH` (CFG-12 — capital must be env-overridable; the field that already drifted once), `N1V2_EXECUTION_TAKER_FEE_PCT`, `N1V2_EXECUTION_MAKER_FEE_PCT`, `N1V2_EXECUTION_PAPER_SLIPPAGE_PCT`, `N1V2_EXECUTION_BACKTEST_SLIPPAGE_ATR_MULTIPLIER`, `N1V2_EXECUTION_WS_POLL_INTERVAL_SECONDS` (CFG-06 — env-sensitive ops knobs). Loader coercion needs no change: env strings stay `str`, Pydantic coerces `str→Decimal` exactly.

Intentionally file-only (no ENV, by category): remaining `execution.*` rate-limit/fill-timeout/replacement knobs (deploy topology, not secrets — file review preferred); `core.*` watchdog/restart (process-supervisor concern); `risk.*` stop/sizing math (tuned via optimizer + file review); `ml.*` regime/label thresholds (offline-training semantics); `portfolio.reconciliation_interval_seconds`; `api.enable_docs/signal_buffer_size`; `strategy.enabled_strategies/max_signals_per_cycle` (topology); `optimizer.max_parallel_trials` (kept file-only: parallelism is a machine property, accidental `16` via env is a footgun).

### CFG-08 — 8 inline defaults promoted to `defaults.py` (literals identical)

`DEFAULT_RISK_SIZING_ALGORITHM` (`"kelly"`), `DEFAULT_RISK_STOP_CALCULATOR` (`"atr"`), `DEFAULT_RISK_MIN_STOP_DISTANCE_PCT` (`0.005`), `DEFAULT_ML_REGIME_ADX_THRESHOLD` (`25.0`), `DEFAULT_ML_REGIME_VOLATILITY_THRESHOLD` (`0.03`), `DEFAULT_ML_LABEL_FORWARD_BARS` (`5`), `DEFAULT_ML_LABEL_RETURN_THRESHOLD` (`0.008`), `DEFAULT_STRATEGY_MAX_SIGNALS_PER_CYCLE` (`10`); `models.py` repointed. **Scope note:** the map's "7" undercounted — 26 per-strategy sub-leaf defaults (`EMACross/RSI/MACD/Bollinger/ATR/Donchian/VWAP/OBV` fields, `models.py:306-380`) remain inline literals by decision; promoting them (~26 near-identical constants, mostly `20`/`0.3`) was judged boilerplate with no drift history. Revisit only if a strategy default ever diverges from its fallback.

### CFG-11 — re-derived from current source; both sites fixed (small, zero-ambiguity)

The `cache.py:30` half of the original citation is stale (`data/cache.py` deleted in `b8587d5`). Fresh findings: (a) `ml/serving/cache.py:30,36` used `getattr(config.ml, "prediction_cache_max_size", 1000)` / `ttl_seconds", 3600)` — dead fallbacks (config is required, `MLConfig` always carries both fields); replaced with direct attribute access. All 3 test files construct with a real `N1V2Config`, so no partial-mock breakage. (b) `ml/training/dataset.py:37-38` deprecated `_FORWARD_BARS/_SIGNAL_RETURN_THRESHOLD` + `None`-config fallbacks at `:388-389` (inline `25.0`/`0.03`) and `:430-431` — reachable (`config: N1V2Config | None = None`); fallbacks now reference the new `DEFAULT_ML_*` constants and the deprecated module constants are deleted (0 external importers). Left alone (different shape, not drift): `combiner.py:125,129` defensive `max_signals` fallback (partial-config tolerant), `detector.py:28` ctor default (separate layer), `manifest.py:89` defensive hashing.

### CFG-14 — intentional `default.json`-vs-schema deltas, current list (19)

Numerically-equal pairs are **not** deltas (`initial_cash` `"10000.00"`≡`10000`, all fees/slippage, all strategy sub-leaves, `min_ml_confidence`/`ml_contradiction_threshold`/`max_symbol_exposure`/`rr_tolerance`/`kelly_*`, `cache.ttl`). `notifier`/`api`/`core` are absent from JSON → schema defaults apply (0 deltas).

| Leaf | Schema default | `default.json` | Why |
|---|---|---|---|
| `trading.max_open_positions` | `5` | `10` | Production runs a wider book than the safe schema floor |
| `risk.max_drawdown_pct` | `0.05` | `0.1` | CB trip 2× looser for production volatility regime |
| `risk.max_position_size_pct` | `0.20` | `0.3` | Larger Kelly cap in production |
| `risk.atr_multiplier` | `2.0` | `4.0` | Stops 2× wider (4h-bar noise vs 1h schema baseline) |
| `risk.max_total_exposure_pct` | `0.80` | `0.6` | Tighter portfolio cap offsets looser per-position caps |
| `risk.min_reward_risk_ratio` | `1.5` | `"2.0"` | Stricter R:R gate in production |
| `strategy.enabled_strategies` | `[]` | 8 FQCNs | Schema default is inert-safe; production enables the suite |
| `strategy.symbols` | `["BTC/USDT"]` | 5 symbols | Single-symbol safe default vs 5-symbol production universe |
| `strategy.timeframes` | `["1h"]` | `["4h"]` | Production granularity (pairs with wider ATR stops) |
| `backtest.start_date` | `None` | `"2022-06-01…"` | Schema leaves dates unset (required only for BACKTEST/OPTIMIZE); production pins the primary window |
| `backtest.end_date` | `None` | `"2024-06-01…"` | Same |
| `observability.log_level` | `"INFO"` | `"WARNING"` | Quieter production logs |
| `execution.ws_poll_interval_seconds` | `2` | `30` | 15× slower poll: 4h bars don't need 2s polling |
| `execution.signal_replacement_min_confidence_delta` | `"0.10"` | `"0.03"` | Replacement ~3× easier in production |
| `execution.signal_replacement_min_holding_bars` | `4` | `2` | Holding gate 2× looser in production |
| `optimizer.max_iterations` | `50` | `250` | 5× more trials for overnight searches |
| `optimizer.random_seed` | `42` | `13` | Pinned production seed (differs from schema example) |
| `optimizer.target_metric` | `"sharpe_ratio"` | `"profit_factor"` | Production objective |
| `optimizer.max_parallel_trials` | `1` | `4` | 4× parallelism on production hardware |
