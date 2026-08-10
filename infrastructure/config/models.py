from __future__ import annotations

"""Pydantic v2 configuration models for the N1V2 trading framework.

``N1V2Config`` is the single root model consumed by every other module.
Sub-models are grouped by namespace (exchange, trading, risk, ml, …) and
provide strong typing, validation, and mode-aware checks.
"""

import os
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from infrastructure.config.defaults import (
    DEFAULT_API_API_KEY,
    DEFAULT_API_ENABLED,
    DEFAULT_API_ENABLE_DOCS,
    DEFAULT_API_HOST,
    DEFAULT_API_PORT,
    DEFAULT_API_SIGNAL_BUFFER_SIZE,
    DEFAULT_BACKTEST_END_DATE,
    DEFAULT_BACKTEST_INITIAL_CAPITAL,
    DEFAULT_BACKTEST_DATA_PATH,
    DEFAULT_BACKTEST_REPORTS_DIR,
    DEFAULT_BACKTEST_SLIPPAGE_PCT,
    DEFAULT_BACKTEST_START_DATE,
    DEFAULT_CACHE_MAX_SIZE,
    DEFAULT_CACHE_TTL_SECONDS,
    DEFAULT_CORE_MAX_RESTART_ATTEMPTS,
    DEFAULT_CORE_WATCHDOG_INTERVAL_SECONDS,
    DEFAULT_EXCHANGE_API_KEY,
    DEFAULT_EXCHANGE_API_SECRET,
    DEFAULT_EXCHANGE_BASE_URL,
    DEFAULT_EXCHANGE_MAX_RETRIES,
    DEFAULT_EXCHANGE_TIMEOUT_MS,
    DEFAULT_EXECUTION_BACKTEST_SLIPPAGE_ATR_MULTIPLIER,
    DEFAULT_EXECUTION_FILL_TIMEOUT_SECONDS,
    DEFAULT_EXECUTION_IDEMPOTENCY_TTL_SECONDS,
    DEFAULT_EXECUTION_MAKER_FEE_PCT,
    DEFAULT_EXECUTION_ORDER_RATE_LIMIT,
    DEFAULT_EXECUTION_PAPER_INITIAL_BALANCE,
    DEFAULT_EXECUTION_PAPER_SLIPPAGE_PCT,
    DEFAULT_EXECUTION_RATE_LIMIT_TIMEOUT_SECONDS,
    DEFAULT_EXECUTION_READ_RATE_LIMIT,
    DEFAULT_EXECUTION_TAKER_FEE_PCT,
    DEFAULT_EXECUTION_WS_POLL_INTERVAL_SECONDS,
    DEFAULT_EXECUTION_SIGNAL_REPLACEMENT_ENABLED,
    DEFAULT_EXECUTION_SIGNAL_REPLACEMENT_MIN_CONFIDENCE_DELTA,
    DEFAULT_EXECUTION_SIGNAL_REPLACEMENT_MIN_HOLDING_BARS,
    DEFAULT_ML_CONFIDENCE_THRESHOLD,
    DEFAULT_ML_DATA_PATH,
    DEFAULT_ML_FEATURE_STORE_TTL_SECONDS,
    DEFAULT_ML_MAX_INFERENCE_MS,
    DEFAULT_ML_MODEL_DIR,
    DEFAULT_ML_USE_REGIME_SCALING,
    DEFAULT_ML_MODEL_PATH,
    DEFAULT_ML_PREDICTION_CACHE_TTL_SECONDS,
    DEFAULT_ML_PREDICTION_CACHE_MAX_SIZE,
    DEFAULT_ML_REGIME_CONFIDENCE_THRESHOLD,
    DEFAULT_NOTIFIER_COOLDOWN_SECONDS,
    DEFAULT_NOTIFIER_DISCORD_WEBHOOK_URL,
    DEFAULT_NOTIFIER_ENABLED,
    DEFAULT_NOTIFIER_MAX_RETRIES,
    DEFAULT_NOTIFIER_RETRY_BASE_DELAY_SECONDS,
    DEFAULT_OBSERVABILITY_LOG_LEVEL,
    DEFAULT_OBSERVABILITY_OTEL_ENABLED,
    DEFAULT_OBSERVABILITY_OTEL_ENDPOINT,
    DEFAULT_OBSERVABILITY_PROMETHEUS_ENABLED,
    DEFAULT_OBSERVABILITY_PROMETHEUS_PORT,
    DEFAULT_OPTIMIZER_ENABLED,
    DEFAULT_OPTIMIZER_MAX_ITERATIONS,
    DEFAULT_OPTIMIZER_RANDOM_SEED,
    DEFAULT_OPTIMIZER_MAX_PARALLEL_TRIALS,
    DEFAULT_OPTIMIZER_SEARCH_STRATEGY,
    DEFAULT_OPTIMIZER_TARGET_METRIC,
    DEFAULT_PORTFOLIO_INITIAL_CASH,
    DEFAULT_PORTFOLIO_RECONCILIATION_INTERVAL_SECONDS,
    DEFAULT_PORTFOLIO_SNAPSHOT_INTERVAL_SECONDS,
    DEFAULT_PORTFOLIO_TRACKING_ENABLED,
    DEFAULT_RISK_ATR_MULTIPLIER,
    DEFAULT_RISK_CIRCUIT_BREAKER_DRAWDOWN_PCT,
    DEFAULT_RISK_CIRCUIT_BREAKER_LOSS_STREAK,
    DEFAULT_RISK_FIXED_STOP_PCT,
    DEFAULT_RISK_MAX_DAILY_LOSS_USDT,
    DEFAULT_RISK_MAX_DRAWDOWN_PCT,
    DEFAULT_RISK_MAX_POSITION_SIZE_PCT,
    DEFAULT_RISK_MIN_ML_CONFIDENCE,
    DEFAULT_RISK_ML_CONTRADICTION_THRESHOLD,
    DEFAULT_RISK_REWARD_RISK_RATIO,
    DEFAULT_RISK_RISK_PER_TRADE_PCT,
    DEFAULT_RISK_TARGET_VOLATILITY,
    DEFAULT_RISK_KELLY_TRANSITION_START,
    DEFAULT_RISK_KELLY_TRANSITION_END,
    DEFAULT_RISK_MAX_SYMBOL_EXPOSURE_PCT,
    DEFAULT_RISK_MAX_TOTAL_EXPOSURE_PCT,
    DEFAULT_RISK_MIN_REWARD_RISK_RATIO,
    DEFAULT_RISK_RR_TOLERANCE,
    DEFAULT_RISK_TRAILING_STOP_ACTIVATION_PCT,
    DEFAULT_RISK_TRAILING_STOP_ATR_MULTIPLIER,
    DEFAULT_RISK_PARTIAL_TAKE_PROFIT_ENABLED,
    DEFAULT_RISK_PARTIAL_TAKE_PROFIT_FRACTION,
    DEFAULT_SECURITY_MAX_INPUT_LENGTH,
    DEFAULT_SECURITY_SANITIZE_INPUTS,
    DEFAULT_TRADING_MAX_OPEN_POSITIONS,
    DEFAULT_TRADING_MODE,
    DEFAULT_TRADING_SYMBOLS,
    DEFAULT_TRADING_TIMEFRAME,
)
from infrastructure.enums import Timeframe, TradingMode
from infrastructure.exceptions import ConfigError


class ExchangeConfig(BaseModel):
    """Exchange connection settings."""

    model_config = ConfigDict(extra="forbid")

    api_key: str = DEFAULT_EXCHANGE_API_KEY
    api_secret: str = DEFAULT_EXCHANGE_API_SECRET
    base_url: str = DEFAULT_EXCHANGE_BASE_URL
    timeout_ms: int = DEFAULT_EXCHANGE_TIMEOUT_MS
    max_retries: int = DEFAULT_EXCHANGE_MAX_RETRIES


class TradingConfig(BaseModel):
    """Runtime trading parameters."""

    model_config = ConfigDict(extra="forbid")

    mode: TradingMode = DEFAULT_TRADING_MODE
    symbols: list[str] = DEFAULT_TRADING_SYMBOLS
    timeframe: Timeframe = DEFAULT_TRADING_TIMEFRAME
    max_open_positions: int = DEFAULT_TRADING_MAX_OPEN_POSITIONS


class RiskConfig(BaseModel):
    """Risk limits and circuit-breaker thresholds."""

    model_config = ConfigDict(extra="forbid")

    max_drawdown_pct: Decimal = DEFAULT_RISK_MAX_DRAWDOWN_PCT
    max_position_size_pct: Decimal = DEFAULT_RISK_MAX_POSITION_SIZE_PCT
    circuit_breaker_loss_streak: int = DEFAULT_RISK_CIRCUIT_BREAKER_LOSS_STREAK
    circuit_breaker_drawdown_pct: Decimal = DEFAULT_RISK_CIRCUIT_BREAKER_DRAWDOWN_PCT
    risk_per_trade_pct: Decimal = DEFAULT_RISK_RISK_PER_TRADE_PCT
    target_volatility: Decimal = DEFAULT_RISK_TARGET_VOLATILITY
    atr_multiplier: Decimal = DEFAULT_RISK_ATR_MULTIPLIER
    reward_risk_ratio: Decimal = DEFAULT_RISK_REWARD_RISK_RATIO
    fixed_stop_pct: Decimal = DEFAULT_RISK_FIXED_STOP_PCT
    max_daily_loss_usdt: Decimal = DEFAULT_RISK_MAX_DAILY_LOSS_USDT
    min_ml_confidence: Decimal = DEFAULT_RISK_MIN_ML_CONFIDENCE
    ml_contradiction_threshold: Decimal = DEFAULT_RISK_ML_CONTRADICTION_THRESHOLD
    kelly_transition_start: int = DEFAULT_RISK_KELLY_TRANSITION_START
    kelly_transition_end: int = DEFAULT_RISK_KELLY_TRANSITION_END
    max_symbol_exposure_pct: Decimal = DEFAULT_RISK_MAX_SYMBOL_EXPOSURE_PCT
    max_total_exposure_pct: Decimal = DEFAULT_RISK_MAX_TOTAL_EXPOSURE_PCT
    min_reward_risk_ratio: Decimal = DEFAULT_RISK_MIN_REWARD_RISK_RATIO
    rr_tolerance: Decimal = DEFAULT_RISK_RR_TOLERANCE
    sizing_algorithm: str = "kelly"
    stop_calculator: str = "atr"
    min_stop_distance_pct: Decimal = Decimal("0.005")
    trailing_stop_activation_pct: Decimal = DEFAULT_RISK_TRAILING_STOP_ACTIVATION_PCT
    trailing_stop_atr_multiplier: Decimal = DEFAULT_RISK_TRAILING_STOP_ATR_MULTIPLIER
    partial_take_profit_enabled: bool = DEFAULT_RISK_PARTIAL_TAKE_PROFIT_ENABLED
    partial_take_profit_fraction: Decimal = DEFAULT_RISK_PARTIAL_TAKE_PROFIT_FRACTION

    @field_validator("min_reward_risk_ratio")
    @classmethod
    def _min_reward_risk_ratio_must_be_positive(cls, v: Decimal) -> Decimal:
        if v <= Decimal("0"):
            raise ValueError(
                f"min_reward_risk_ratio must be > 0, got {v}",
            )
        return v

    @model_validator(mode="after")
    def _kelly_transition_window_must_be_ordered(self) -> RiskConfig:
        if self.kelly_transition_end <= self.kelly_transition_start:
            raise ValueError(
                "kelly_transition_end must be > kelly_transition_start, got "
                f"start={self.kelly_transition_start}, end={self.kelly_transition_end}",
            )
        return self


class MLConfig(BaseModel):
    """ML subsystem configuration."""

    model_config = ConfigDict(extra="forbid")

    data_path: str = DEFAULT_ML_DATA_PATH
    model_path: str = DEFAULT_ML_MODEL_PATH
    max_inference_ms: int = DEFAULT_ML_MAX_INFERENCE_MS
    confidence_threshold: float = DEFAULT_ML_CONFIDENCE_THRESHOLD
    regime_confidence_threshold: float = DEFAULT_ML_REGIME_CONFIDENCE_THRESHOLD
    feature_store_ttl_seconds: int = DEFAULT_ML_FEATURE_STORE_TTL_SECONDS
    prediction_cache_ttl_seconds: int = DEFAULT_ML_PREDICTION_CACHE_TTL_SECONDS
    prediction_cache_max_size: int = DEFAULT_ML_PREDICTION_CACHE_MAX_SIZE
    model_dir: Path = Path(DEFAULT_ML_MODEL_DIR)
    use_regime_scaling: bool = DEFAULT_ML_USE_REGIME_SCALING
    regime_adx_threshold: float = 25.0
    regime_volatility_threshold: float = 0.03
    label_forward_bars: int = 5
    label_return_threshold: float = 0.008


class BacktestConfig(BaseModel):
    """Backtest-specific parameters."""

    model_config = ConfigDict(extra="forbid")

    start_date: datetime | None = DEFAULT_BACKTEST_START_DATE
    end_date: datetime | None = DEFAULT_BACKTEST_END_DATE
    initial_capital: Decimal = DEFAULT_BACKTEST_INITIAL_CAPITAL
    slippage_pct: Decimal = DEFAULT_BACKTEST_SLIPPAGE_PCT
    data_path: str = DEFAULT_BACKTEST_DATA_PATH
    reports_dir: str = DEFAULT_BACKTEST_REPORTS_DIR

    @field_validator("start_date", "end_date")
    @classmethod
    def _ensure_utc(cls, v: datetime | None) -> datetime | None:
        if v is None:
            return v
        if v.tzinfo is None:
            raise ValueError("datetime must be timezone-aware")
        if v.tzinfo != timezone.utc:
            raise ValueError("datetime must be in UTC")
        return v


class ObservabilityConfig(BaseModel):
    """Logging, metrics, and tracing controls."""

    model_config = ConfigDict(extra="forbid")

    log_level: str = DEFAULT_OBSERVABILITY_LOG_LEVEL
    prometheus_enabled: bool = DEFAULT_OBSERVABILITY_PROMETHEUS_ENABLED
    prometheus_port: int = DEFAULT_OBSERVABILITY_PROMETHEUS_PORT
    otel_enabled: bool = DEFAULT_OBSERVABILITY_OTEL_ENABLED
    otel_endpoint: str = DEFAULT_OBSERVABILITY_OTEL_ENDPOINT


class NotifierConfig(BaseModel):
    """Notification channel settings."""

    model_config = ConfigDict(extra="forbid")

    discord_webhook_url: str = DEFAULT_NOTIFIER_DISCORD_WEBHOOK_URL
    cooldown_seconds: int = DEFAULT_NOTIFIER_COOLDOWN_SECONDS
    enabled: bool = DEFAULT_NOTIFIER_ENABLED
    max_retries: int = DEFAULT_NOTIFIER_MAX_RETRIES
    retry_base_delay_seconds: float = DEFAULT_NOTIFIER_RETRY_BASE_DELAY_SECONDS


class ApiConfig(BaseModel):
    """Internal REST API settings."""

    model_config = ConfigDict(extra="forbid")

    api_key: str = DEFAULT_API_API_KEY
    host: str = DEFAULT_API_HOST
    port: int = DEFAULT_API_PORT
    enabled: bool = DEFAULT_API_ENABLED
    enable_docs: bool = DEFAULT_API_ENABLE_DOCS
    signal_buffer_size: int = DEFAULT_API_SIGNAL_BUFFER_SIZE


class SecurityConfig(BaseModel):
    """Input-sanitisation and bounds."""

    model_config = ConfigDict(extra="forbid")

    sanitize_inputs: bool = DEFAULT_SECURITY_SANITIZE_INPUTS
    max_input_length: int = DEFAULT_SECURITY_MAX_INPUT_LENGTH


class CacheConfig(BaseModel):
    """In-memory / ephemeral cache settings."""

    model_config = ConfigDict(extra="forbid")

    ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS
    max_size: int = DEFAULT_CACHE_MAX_SIZE


class PortfolioConfig(BaseModel):
    """Portfolio tracking and snapshot behaviour."""

    model_config = ConfigDict(extra="forbid")

    tracking_enabled: bool = DEFAULT_PORTFOLIO_TRACKING_ENABLED
    snapshot_interval_seconds: int = DEFAULT_PORTFOLIO_SNAPSHOT_INTERVAL_SECONDS
    initial_cash: Decimal = DEFAULT_PORTFOLIO_INITIAL_CASH
    reconciliation_interval_seconds: int = DEFAULT_PORTFOLIO_RECONCILIATION_INTERVAL_SECONDS


class ExecutionConfig(BaseModel):
    """Execution-layer settings."""

    model_config = ConfigDict(extra="forbid")

    order_rate_limit: int = DEFAULT_EXECUTION_ORDER_RATE_LIMIT
    read_rate_limit: int = DEFAULT_EXECUTION_READ_RATE_LIMIT
    rate_limit_timeout_seconds: int = DEFAULT_EXECUTION_RATE_LIMIT_TIMEOUT_SECONDS
    ws_poll_interval_seconds: int = DEFAULT_EXECUTION_WS_POLL_INTERVAL_SECONDS
    backtest_slippage_atr_multiplier: Decimal = DEFAULT_EXECUTION_BACKTEST_SLIPPAGE_ATR_MULTIPLIER
    taker_fee_pct: Decimal = DEFAULT_EXECUTION_TAKER_FEE_PCT
    maker_fee_pct: Decimal = DEFAULT_EXECUTION_MAKER_FEE_PCT
    paper_initial_balance: Decimal = DEFAULT_EXECUTION_PAPER_INITIAL_BALANCE
    paper_slippage_pct: Decimal = DEFAULT_EXECUTION_PAPER_SLIPPAGE_PCT
    fill_timeout_seconds: int = DEFAULT_EXECUTION_FILL_TIMEOUT_SECONDS
    idempotency_ttl_seconds: int = DEFAULT_EXECUTION_IDEMPOTENCY_TTL_SECONDS
    signal_replacement_enabled: bool = DEFAULT_EXECUTION_SIGNAL_REPLACEMENT_ENABLED
    signal_replacement_min_confidence_delta: Decimal = DEFAULT_EXECUTION_SIGNAL_REPLACEMENT_MIN_CONFIDENCE_DELTA
    signal_replacement_min_holding_bars: int = DEFAULT_EXECUTION_SIGNAL_REPLACEMENT_MIN_HOLDING_BARS


class OptimizerConfig(BaseModel):
    """Strategy-optimiser hyper-parameters."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = DEFAULT_OPTIMIZER_ENABLED
    max_iterations: int = DEFAULT_OPTIMIZER_MAX_ITERATIONS
    random_seed: int = DEFAULT_OPTIMIZER_RANDOM_SEED
    target_metric: str = DEFAULT_OPTIMIZER_TARGET_METRIC
    search_strategy: str = DEFAULT_OPTIMIZER_SEARCH_STRATEGY
    max_parallel_trials: int = Field(
        default=DEFAULT_OPTIMIZER_MAX_PARALLEL_TRIALS,
        ge=1,
        le=16,
    )


class EMACrossConfig(BaseModel):
    """Configuration for the EMA Crossover strategy."""

    model_config = ConfigDict(extra="forbid")

    fast_period: int = 12
    slow_period: int = 26
    ml_weight: Decimal = Decimal("0.3")


class RSIConfig(BaseModel):
    """Configuration for the RSI mean-reversion strategy."""

    model_config = ConfigDict(extra="forbid")

    period: int = 14
    oversold: Decimal = Decimal("30")
    overbought: Decimal = Decimal("70")
    ml_weight: Decimal = Decimal("0.3")


class MACDConfig(BaseModel):
    """Configuration for the MACD trend-following strategy."""

    model_config = ConfigDict(extra="forbid")

    fast_period: int = 12
    slow_period: int = 26
    signal_period: int = 9
    ml_weight: Decimal = Decimal("0.3")


class BollingerConfig(BaseModel):
    """Configuration for the Bollinger Bands mean-reversion strategy."""

    model_config = ConfigDict(extra="forbid")

    period: int = 20
    num_std: Decimal = Decimal("2.0")
    ml_weight: Decimal = Decimal("0.3")


class ATRBreakoutConfig(BaseModel):
    """Configuration for the ATR Breakout strategy."""

    model_config = ConfigDict(extra="forbid")

    atr_period: int = 14
    lookback: int = 20
    atr_multiplier: Decimal = Decimal("1.5")
    ml_weight: Decimal = Decimal("0.3")


class DonchianConfig(BaseModel):
    """Configuration for the Donchian Channel breakout strategy."""

    model_config = ConfigDict(extra="forbid")

    period: int = 20
    ml_weight: Decimal = Decimal("0.3")


class VWAPPullbackConfig(BaseModel):
    """Configuration for the VWAP Pullback mean-reversion strategy."""

    model_config = ConfigDict(extra="forbid")

    vwap_period: int = 20
    pullback_threshold: Decimal = Decimal("0.005")
    extension_threshold: Decimal = Decimal("0.01")
    ml_weight: Decimal = Decimal("0.3")


class OBVConfig(BaseModel):
    """Configuration for the OBV volume-based strategy."""

    model_config = ConfigDict(extra="forbid")

    obv_ema_period: int = 20
    ml_weight: Decimal = Decimal("0.3")


class StrategyConfig(BaseModel):
    """Strategy selection, signal limits, and per-strategy parameters."""

    model_config = ConfigDict(extra="forbid")

    enabled_strategies: list[str] = Field(
        default_factory=lambda: [],
        description="Fully-qualified class names of enabled strategies",
    )
    symbols: list[str] = DEFAULT_TRADING_SYMBOLS
    timeframes: list[Timeframe] = Field(
        default_factory=lambda: [DEFAULT_TRADING_TIMEFRAME],
        validate_default=True,
    )

    @field_validator("timeframes", mode="before")
    @classmethod
    def coerce_timeframes(cls, v: object) -> list[Timeframe]:
        if not isinstance(v, list):
            raise ValueError(f"timeframes must be a list, got {type(v)}")
        result: list[Timeframe] = []
        for item in v:
            if isinstance(item, Timeframe):
                result.append(item)
            elif isinstance(item, str):
                result.append(Timeframe(item))
            else:
                raise ValueError(f"Cannot coerce {type(item)} to Timeframe")
        return result

    max_signals_per_cycle: int = 10

    # Per-strategy parameter sub-configs
    ema_cross: EMACrossConfig = EMACrossConfig()
    rsi: RSIConfig = RSIConfig()
    macd: MACDConfig = MACDConfig()
    bollinger: BollingerConfig = BollingerConfig()
    atr_breakout: ATRBreakoutConfig = ATRBreakoutConfig()
    donchian: DonchianConfig = DonchianConfig()
    vwap_pullback: VWAPPullbackConfig = VWAPPullbackConfig()
    obv: OBVConfig = OBVConfig()


class CoreConfig(BaseModel):
    """Core-layer lifecycle settings."""

    model_config = ConfigDict(extra="forbid")

    watchdog_interval_seconds: int = DEFAULT_CORE_WATCHDOG_INTERVAL_SECONDS
    max_restart_attempts: int = DEFAULT_CORE_MAX_RESTART_ATTEMPTS


class N1V2Config(BaseModel):
    """Root configuration object — imported by every layer."""

    model_config = ConfigDict(extra="forbid")

    exchange: ExchangeConfig = Field(default_factory=ExchangeConfig)
    trading: TradingConfig = Field(default_factory=TradingConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    ml: MLConfig = Field(default_factory=MLConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    notifier: NotifierConfig = Field(default_factory=NotifierConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    portfolio: PortfolioConfig = Field(default_factory=PortfolioConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    core: CoreConfig = Field(default_factory=CoreConfig)

    def validate_for_mode(self, mode: TradingMode) -> None:
        """Fail-fast validation rules that depend on the trading mode.

        Raises:
            ConfigError: When a mode-specific requirement is violated.
        """
        if mode in (TradingMode.LIVE, TradingMode.PAPER):
            if not self.api.api_key:
                raise ConfigError(
                    f"api.api_key is required for {mode.value.upper()} mode — "
                    "set a non-empty value or disable auth explicitly"
                )

        if mode == TradingMode.LIVE:
            if not self.exchange.api_key:
                raise ConfigError("exchange.api_key is required for LIVE mode")
            if not self.exchange.api_secret:
                raise ConfigError("exchange.api_secret is required for LIVE mode")
            if self.risk.circuit_breaker_loss_streak <= 0:
                raise ConfigError(
                    "risk.circuit_breaker_loss_streak must be > 0 for LIVE mode"
                )

        elif mode == TradingMode.BACKTEST:
            if self.backtest.start_date is None:
                raise ConfigError("backtest.start_date is required for BACKTEST mode")
            if self.backtest.end_date is None:
                raise ConfigError("backtest.end_date is required for BACKTEST mode")
            if self.backtest.start_date >= self.backtest.end_date:
                raise ConfigError(
                    "backtest.start_date must be before backtest.end_date"
                )

        elif mode == TradingMode.PAPER:
            if not self.exchange.base_url:
                raise ConfigError("exchange.base_url is required for PAPER mode")
            if not os.environ.get("N1V2_EXCHANGE_API_KEY"):
                raise ConfigError(
                    "N1V2_EXCHANGE_API_KEY environment variable not set — required for paper trading"
                )
            if not os.environ.get("N1V2_EXCHANGE_API_SECRET"):
                raise ConfigError(
                    "N1V2_EXCHANGE_API_SECRET environment variable not set — required for paper trading"
                )

        elif mode == TradingMode.OPTIMIZE:
            if self.backtest.start_date is None:
                raise ConfigError("backtest.start_date is required for OPTIMIZE mode")
            if self.backtest.end_date is None:
                raise ConfigError("backtest.end_date is required for OPTIMIZE mode")
            if self.backtest.start_date >= self.backtest.end_date:
                raise ConfigError(
                    "backtest.start_date must be before backtest.end_date"
                )