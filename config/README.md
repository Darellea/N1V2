# config/

JSON configuration files for the N1V2 trading framework. Loaded by `infrastructure/config/loader.py` using Pydantic v2 models defined in `infrastructure/config/models.py`.

## Files

| File | Purpose |
|------|---------|
| `default.json` | Production defaults (used when no --config flag given) |
| `dev.json` | Development overrides |
| `prod.json` | Production overrides |
| `optimized.json` | Optimizer output — best parameter set from last run |

## Key Config Sections

### Risk

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `risk.sizing_algorithm` | string | `"kelly"` | Position sizer: `kelly`, `fixed_fractional`, `volatility_adjusted` |
| `risk.max_position_size_pct` | Decimal | `0.3` | Max position size as fraction of capital |
| `risk.max_total_exposure_pct` | Decimal | `0.6` | Max total portfolio exposure |
| `risk.max_symbol_exposure_pct` | Decimal | `0.2` | Max exposure per symbol |
| `risk.min_reward_risk_ratio` | Decimal | `"2.0"` | Minimum R:R ratio (signal gate and take-profit distance) |
| `risk.ml_contradiction_threshold` | Decimal | `"0.40"` | Confidence above which ML contradiction suppresses signal |
| `risk.atr_multiplier` | Decimal | `4.0` | ATR multiplier for stop distance |
| `risk.min_ml_confidence` | Decimal | `0.0` | Minimum ML confidence to keep signal (currently no-op) |
| `risk.kelly_transition_start` | int | `15` | Trades below which Kelly sizing is pure FixedFractional |
| `risk.kelly_transition_end` | int | `25` | Trades at/after which Kelly sizing is at full weight |

### Backtest

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `backtest.start_date` | string | `"2022-06-01T00:00:00Z"` | Backtest start (UTC ISO) |
| `backtest.end_date` | string | `"2024-06-01T00:00:00Z"` | Backtest end (UTC ISO) |
| `backtest.slippage_pct` | string | `"0.001"` | Slippage per trade |
| `backtest.data_path` | string | `"historical_data"` | Parquet/CSV data directory |

### ML

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `ml.use_regime_scaling` | bool | `true` | Apply regime-based size multiplier |
| `ml.max_inference_ms` | int | `2000` | Inference timeout |
| `ml.prediction_cache_ttl_seconds` | int | `3600` | Feature cache TTL |

### Portfolio

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `portfolio.initial_cash` | string | `"10000.00"` | Canonical starting capital — single source for position sizing, portfolio tracking, and paper-executor balance |

### Execution

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `execution.signal_replacement_enabled` | bool | `true` | Allow open position replacement |
| `execution.signal_replacement_min_confidence_delta` | string | `"0.03"` | Min confidence delta for replacement |
| `execution.taker_fee_pct` | string | `"0.0006"` | Taker fee (0.06%) |
| `execution.maker_fee_pct` | string | `"0.0002"` | Maker fee (0.02%) |

### Optimizer

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `optimizer.max_iterations` | int | `250` | Max search iterations |
| `optimizer.random_seed` | int | `13` | RNG seed for reproducibility |
| `optimizer.target_metric` | string | `"profit_factor"` | Target metric (ignored — composite score used) |
| `optimizer.max_parallel_trials` | int | `4` | Parallel trial workers |

## Config Chain

Resolution order: CLI arg > env var > JSON file > defaults

**CLI**: `python main.py --config dev.json`
**Env var**: `N1V2_{NAMESPACE}_{FIELD}` (e.g., `N1V2_EXCHANGE_API_KEY`)
**File**: JSON file path from `--config` or `config/default.json`

Secrets from env vars only. JSON config loader warns on credential-shaped keys.

## Important

- Restore `config/default.json` to production state after diagnostic config changes
- Config validation happens at startup via `N1V2Config.validate_for_mode(mode)`
- All financial values use `Decimal`-compatible strings in JSON (Pydantic v2 coerces to Decimal)
- Do not put secret/credential values in JSON config files
