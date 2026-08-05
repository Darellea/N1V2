from __future__ import annotations

from decimal import Decimal
from typing import Any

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
DEFAULT_EXCHANGE_TIMEOUT_MS: int = 30_000
DEFAULT_EXCHANGE_MAX_RETRIES: int = 3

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
DEFAULT_RISK_REWARD_RISK_RATIO: Decimal = Decimal("2.0")
DEFAULT_RISK_FIXED_STOP_PCT: Decimal = Decimal("0.02")
DEFAULT_RISK_MAX_DAILY_LOSS_USDT: Decimal = Decimal("1000.00")
DEFAULT_RISK_MIN_ML_CONFIDENCE: Decimal = Decimal("0.0")  # aligned with validated production config — see session handoff; 0.6 would create a dead zone with ml_contradiction_threshold=0.40 if config/default.json is ever absent
DEFAULT_RISK_ML_CONTRADICTION_THRESHOLD: Decimal = Decimal("0.40")
DEFAULT_RISK_KELLY_BOOTSTRAP_TRADES: int = 30
DEFAULT_RISK_MAX_SYMBOL_EXPOSURE_PCT: Decimal = Decimal("0.20")
DEFAULT_RISK_MAX_TOTAL_EXPOSURE_PCT: Decimal = Decimal("0.80")
DEFAULT_RISK_MIN_REWARD_RISK_RATIO: Decimal = Decimal("1.5")
DEFAULT_RISK_RR_TOLERANCE: Decimal = Decimal("0.05")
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
DEFAULT_ML_CONFIDENCE_THRESHOLD: float = 0.6
DEFAULT_ML_REGIME_CONFIDENCE_THRESHOLD: float = 0.6
DEFAULT_ML_FEATURE_STORE_TTL_SECONDS: int = 3600
DEFAULT_ML_PREDICTION_CACHE_TTL_SECONDS: int = 3600
DEFAULT_ML_PREDICTION_CACHE_MAX_SIZE: int = 1000
DEFAULT_ML_MODEL_DIR: str = "models/"
DEFAULT_ML_USE_REGIME_SCALING: bool = True

# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
DEFAULT_BACKTEST_START_DATE: None = None
DEFAULT_BACKTEST_END_DATE: None = None
DEFAULT_BACKTEST_INITIAL_CAPITAL: str = "10000.00"
DEFAULT_BACKTEST_SLIPPAGE_PCT: str = "0.001"
DEFAULT_BACKTEST_REPORT_DIR: str = "reports/"
DEFAULT_BACKTEST_DATA_PATH: str = "historical_data"
DEFAULT_BACKTEST_REPORTS_DIR: str = "reports"

# ---------------------------------------------------------------------------
# Observability
# ---------------------------------------------------------------------------
DEFAULT_OBSERVABILITY_LOG_LEVEL: str = "INFO"
DEFAULT_OBSERVABILITY_PROMETHEUS_ENABLED: bool = False
DEFAULT_OBSERVABILITY_PROMETHEUS_PORT: int = 9090
DEFAULT_OBSERVABILITY_OTEL_ENABLED: bool = False
DEFAULT_OBSERVABILITY_OTEL_ENDPOINT: str = ""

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
DEFAULT_API_ENABLED: bool = True
DEFAULT_API_HOST: str = "0.0.0.0"
DEFAULT_API_PORT: int = 8080
DEFAULT_API_API_KEY: str = ""
DEFAULT_API_ENABLE_DOCS: bool = False
DEFAULT_API_SIGNAL_BUFFER_SIZE: int = 100

# ---------------------------------------------------------------------------
# Security
# ---------------------------------------------------------------------------
DEFAULT_SECURITY_SANITIZE_INPUTS: bool = True
DEFAULT_SECURITY_MAX_INPUT_LENGTH: int = 1024

# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
DEFAULT_CACHE_TTL_SECONDS: int = 300
DEFAULT_CACHE_MAX_SIZE: int = 1000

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
DEFAULT_EXECUTION_PAPER_INITIAL_BALANCE: Decimal = Decimal("500000.00")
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
DEFAULT_OPTIMIZER_ENABLED: bool = False
DEFAULT_OPTIMIZER_MAX_ITERATIONS: int = 50
DEFAULT_OPTIMIZER_RANDOM_SEED: int = 42
DEFAULT_OPTIMIZER_TARGET_METRIC: str = "sharpe_ratio"
DEFAULT_OPTIMIZER_SEARCH_STRATEGY: str = "random"
DEFAULT_OPTIMIZER_MAX_PARALLEL_TRIALS: int = 1

# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------
DEFAULT_CORE_WATCHDOG_INTERVAL_SECONDS: int = 30
DEFAULT_CORE_MAX_RESTART_ATTEMPTS: int = 3

# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------
DEFAULT_STRATEGY: dict[str, Any] = {
    "ema_cross": {"fast_period": 12, "slow_period": 26, "ml_weight": Decimal("0.3")},
    "rsi": {"period": 14, "oversold": Decimal("30"), "overbought": Decimal("70"), "ml_weight": Decimal("0.3")},
    "macd": {"fast_period": 12, "slow_period": 26, "signal_period": 9, "ml_weight": Decimal("0.3")},
    "bollinger": {"period": 20, "num_std": Decimal("2.0"), "ml_weight": Decimal("0.3")},
    "atr_breakout": {"atr_period": 14, "lookback": 20, "atr_multiplier": Decimal("1.5"), "ml_weight": Decimal("0.3")},
    "donchian": {"period": 20, "ml_weight": Decimal("0.3")},
    "vwap_pullback": {"vwap_period": 20, "pullback_threshold": Decimal("0.005"), "extension_threshold": Decimal("0.01"), "ml_weight": Decimal("0.3")},
    "obv": {"obv_ema_period": 20, "ml_weight": Decimal("0.3")},
}
