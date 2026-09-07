from __future__ import annotations

from decimal import Decimal

"""Safe default constants for the N1V2 configuration system.

This module contains **only** plain Python constants so that it can be imported
by ``models.py`` without creating a circular dependency.  No Pydantic, no N1V2
internal imports, and no side-effects.

All financial defaults are expressed as ``Decimal``-compatible strings so that
Pydantic v2 can coerce them automatically.
"""

# ---------------------------------------------------------------------------
# Exchange
# ---------------------------------------------------------------------------
DEFAULT_EXCHANGE_API_KEY: str = ""
DEFAULT_EXCHANGE_API_SECRET: str = ""
DEFAULT_EXCHANGE_BASE_URL: str = ""

# ---------------------------------------------------------------------------
# Trading
# ---------------------------------------------------------------------------
DEFAULT_TRADING_MODE: str = "paper"
DEFAULT_TRADING_SYMBOLS: list[str] = ["BTC/USDT"]
DEFAULT_TRADING_TIMEFRAME: str = "1h"
DEFAULT_TRADING_MAX_OPEN_POSITIONS: int = 5

# ---------------------------------------------------------------------------
# Risk
# ---------------------------------------------------------------------------
DEFAULT_RISK_MAX_DRAWDOWN_PCT: Decimal = Decimal("0.05")
DEFAULT_RISK_MAX_POSITION_SIZE_PCT: Decimal = Decimal("0.20")
DEFAULT_RISK_CIRCUIT_BREAKER_LOSS_STREAK: int = 3
DEFAULT_RISK_CIRCUIT_BREAKER_DRAWDOWN_PCT: Decimal = Decimal("0.10")
DEFAULT_RISK_RISK_PER_TRADE_PCT: Decimal = Decimal("0.02")
DEFAULT_RISK_TARGET_VOLATILITY: Decimal = Decimal("0.02")
DEFAULT_RISK_ATR_MULTIPLIER: Decimal = Decimal("2.0")
DEFAULT_RISK_FIXED_STOP_PCT: Decimal = Decimal("0.02")
DEFAULT_RISK_MAX_DAILY_LOSS_USDT: Decimal = Decimal("1000.00")
DEFAULT_RISK_MIN_ML_CONFIDENCE: Decimal = Decimal("0.0")  # aligned with validated production config — see session handoff; 0.6 would create a dead zone with ml_contradiction_threshold=0.40 if config/default.json is ever absent
DEFAULT_RISK_ML_CONTRADICTION_THRESHOLD: Decimal = Decimal("0.40")
DEFAULT_RISK_KELLY_TRANSITION_START: int = 15
DEFAULT_RISK_KELLY_TRANSITION_END: int = 25
DEFAULT_RISK_MAX_SYMBOL_EXPOSURE_PCT: Decimal = Decimal("0.20")
DEFAULT_RISK_MAX_TOTAL_EXPOSURE_PCT: Decimal = Decimal("0.80")
DEFAULT_RISK_MIN_REWARD_RISK_RATIO: Decimal = Decimal("1.5")
DEFAULT_RISK_RR_TOLERANCE: Decimal = Decimal("0.05")
DEFAULT_RISK_SIZING_ALGORITHM: str = "kelly"
DEFAULT_RISK_STOP_CALCULATOR: str = "atr"
DEFAULT_RISK_MIN_STOP_DISTANCE_PCT: Decimal = Decimal("0.005")
DEFAULT_RISK_TRAILING_STOP_ACTIVATION_PCT: Decimal = Decimal("0.01")
DEFAULT_RISK_TRAILING_STOP_ATR_MULTIPLIER: Decimal = Decimal("2.0")
DEFAULT_RISK_PARTIAL_TAKE_PROFIT_ENABLED: bool = False
DEFAULT_RISK_PARTIAL_TAKE_PROFIT_FRACTION: Decimal = Decimal("0.5")

# ---------------------------------------------------------------------------
# ML
# ---------------------------------------------------------------------------
DEFAULT_ML_DATA_PATH: str = "data/ml"
DEFAULT_ML_MODEL_PATH: str = "models"
DEFAULT_ML_MAX_INFERENCE_MS: int = 2000
DEFAULT_ML_FEATURE_STORE_TTL_SECONDS: int = 3600
DEFAULT_ML_PREDICTION_CACHE_TTL_SECONDS: int = 3600
DEFAULT_ML_PREDICTION_CACHE_MAX_SIZE: int = 1000
DEFAULT_ML_MODEL_DIR: str = "models/"
DEFAULT_ML_USE_REGIME_SCALING: bool = True
DEFAULT_ML_REGIME_ADX_THRESHOLD: float = 25.0
DEFAULT_ML_REGIME_VOLATILITY_THRESHOLD: float = 0.03
DEFAULT_ML_LABEL_FORWARD_BARS: int = 5
DEFAULT_ML_LABEL_RETURN_THRESHOLD: float = 0.008

# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
DEFAULT_BACKTEST_START_DATE: None = None
DEFAULT_BACKTEST_END_DATE: None = None
DEFAULT_BACKTEST_DATA_PATH: str = "historical_data"
DEFAULT_BACKTEST_REPORTS_DIR: str = "reports"

# ---------------------------------------------------------------------------
# Observability
# ---------------------------------------------------------------------------
DEFAULT_OBSERVABILITY_LOG_LEVEL: str = "INFO"

# ---------------------------------------------------------------------------
# Notifier
# ---------------------------------------------------------------------------
DEFAULT_NOTIFIER_DISCORD_WEBHOOK_URL: str = ""  # must be set via env var N1V2_NOTIFIER_DISCORD_WEBHOOK_URL or local config — no hardcoded credential in source
DEFAULT_NOTIFIER_COOLDOWN_SECONDS: int = 60
DEFAULT_NOTIFIER_ENABLED: bool = True
DEFAULT_NOTIFIER_MAX_RETRIES: int = 3
DEFAULT_NOTIFIER_RETRY_BASE_DELAY_SECONDS: float = 1.0

# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
DEFAULT_API_HOST: str = "0.0.0.0"
DEFAULT_API_PORT: int = 8080
DEFAULT_API_API_KEY: str = ""
DEFAULT_API_ENABLE_DOCS: bool = False
DEFAULT_API_SIGNAL_BUFFER_SIZE: int = 100

# ---------------------------------------------------------------------------
# Security
# ---------------------------------------------------------------------------
# (no leaves — sanitizer uses per-call hardcoded limits; no config leaves remain)

# ---------------------------------------------------------------------------
# Portfolio
# ---------------------------------------------------------------------------
DEFAULT_PORTFOLIO_TRACKING_ENABLED: bool = True
DEFAULT_PORTFOLIO_SNAPSHOT_INTERVAL_SECONDS: int = 60
DEFAULT_PORTFOLIO_INITIAL_CASH: Decimal = Decimal("10000")
DEFAULT_PORTFOLIO_RECONCILIATION_INTERVAL_SECONDS: int = 60

# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
DEFAULT_EXECUTION_ORDER_RATE_LIMIT: int = 10
DEFAULT_EXECUTION_READ_RATE_LIMIT: int = 50
DEFAULT_EXECUTION_RATE_LIMIT_TIMEOUT_SECONDS: int = 30
DEFAULT_EXECUTION_WS_POLL_INTERVAL_SECONDS: int = 2
DEFAULT_EXECUTION_BACKTEST_SLIPPAGE_ATR_MULTIPLIER: Decimal = Decimal("0.1")
DEFAULT_EXECUTION_TAKER_FEE_PCT: Decimal = Decimal("0.0006")
DEFAULT_EXECUTION_MAKER_FEE_PCT: Decimal = Decimal("0.0002")
DEFAULT_EXECUTION_PAPER_SLIPPAGE_PCT: Decimal = Decimal("0.0005")
DEFAULT_EXECUTION_FILL_TIMEOUT_SECONDS: int = 30
DEFAULT_EXECUTION_IDEMPOTENCY_TTL_SECONDS: int = 300

# ---------------------------------------------------------------------------
# Signal Replacement
# ---------------------------------------------------------------------------
DEFAULT_EXECUTION_SIGNAL_REPLACEMENT_ENABLED: bool = True
DEFAULT_EXECUTION_SIGNAL_REPLACEMENT_MIN_CONFIDENCE_DELTA: str = "0.10"
DEFAULT_EXECUTION_SIGNAL_REPLACEMENT_MIN_HOLDING_BARS: int = 4

# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------
DEFAULT_OPTIMIZER_MAX_ITERATIONS: int = 50
DEFAULT_OPTIMIZER_RANDOM_SEED: int = 42
DEFAULT_OPTIMIZER_TARGET_METRIC: str = "sharpe_ratio"
DEFAULT_OPTIMIZER_MAX_PARALLEL_TRIALS: int = 1

# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------
DEFAULT_STRATEGY_MAX_SIGNALS_PER_CYCLE: int = 10

# Per-strategy parameter sub-leaves (CFG-08 remainder — values identical to
# the former inline literals in models.py; config/default.json repeats them)
DEFAULT_STRATEGY_EMA_CROSS_FAST_PERIOD: int = 12
DEFAULT_STRATEGY_EMA_CROSS_SLOW_PERIOD: int = 26
DEFAULT_STRATEGY_EMA_CROSS_ML_WEIGHT: Decimal = Decimal("0.3")
DEFAULT_STRATEGY_RSI_PERIOD: int = 14
DEFAULT_STRATEGY_RSI_OVERSOLD: Decimal = Decimal("30")
DEFAULT_STRATEGY_RSI_OVERBOUGHT: Decimal = Decimal("70")
DEFAULT_STRATEGY_RSI_ML_WEIGHT: Decimal = Decimal("0.3")
DEFAULT_STRATEGY_MACD_FAST_PERIOD: int = 12
DEFAULT_STRATEGY_MACD_SLOW_PERIOD: int = 26
DEFAULT_STRATEGY_MACD_SIGNAL_PERIOD: int = 9
DEFAULT_STRATEGY_MACD_ML_WEIGHT: Decimal = Decimal("0.3")
DEFAULT_STRATEGY_BOLLINGER_PERIOD: int = 20
DEFAULT_STRATEGY_BOLLINGER_NUM_STD: Decimal = Decimal("2.0")
DEFAULT_STRATEGY_BOLLINGER_ML_WEIGHT: Decimal = Decimal("0.3")
DEFAULT_STRATEGY_ATR_BREAKOUT_ATR_PERIOD: int = 14
DEFAULT_STRATEGY_ATR_BREAKOUT_LOOKBACK: int = 20
DEFAULT_STRATEGY_ATR_BREAKOUT_ATR_MULTIPLIER: Decimal = Decimal("1.5")
DEFAULT_STRATEGY_ATR_BREAKOUT_ML_WEIGHT: Decimal = Decimal("0.3")
DEFAULT_STRATEGY_DONCHIAN_PERIOD: int = 20
DEFAULT_STRATEGY_DONCHIAN_ML_WEIGHT: Decimal = Decimal("0.3")
DEFAULT_STRATEGY_VWAP_PULLBACK_VWAP_PERIOD: int = 20
DEFAULT_STRATEGY_VWAP_PULLBACK_PULLBACK_THRESHOLD: Decimal = Decimal("0.005")
DEFAULT_STRATEGY_VWAP_PULLBACK_EXTENSION_THRESHOLD: Decimal = Decimal("0.01")
DEFAULT_STRATEGY_VWAP_PULLBACK_ML_WEIGHT: Decimal = Decimal("0.3")
DEFAULT_STRATEGY_OBV_OBV_EMA_PERIOD: int = 20
DEFAULT_STRATEGY_OBV_ML_WEIGHT: Decimal = Decimal("0.3")

# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------
DEFAULT_CORE_WATCHDOG_INTERVAL_SECONDS: int = 30
DEFAULT_CORE_MAX_RESTART_ATTEMPTS: int = 3
