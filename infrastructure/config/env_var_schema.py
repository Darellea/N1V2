from __future__ import annotations

"""Environment-variable schema for the N1V2 configuration system.

Maps ``N1V2_{NAMESPACE}_{FIELD}`` keys to ``(namespace, field)`` tuples so that
``loader.py`` can apply env-var overrides with the highest priority.
"""

import os
from typing import Any

ENV_VAR_MAP: dict[str, tuple[str, str]] = {
    # ------------------------------------------------------------------
    # Exchange
    # ------------------------------------------------------------------
    "N1V2_EXCHANGE_API_KEY": ("exchange", "api_key"),
    "N1V2_EXCHANGE_API_SECRET": ("exchange", "api_secret"),
    "N1V2_EXCHANGE_BASE_URL": ("exchange", "base_url"),
    "N1V2_EXCHANGE_TIMEOUT_MS": ("exchange", "timeout_ms"),
    "N1V2_EXCHANGE_MAX_RETRIES": ("exchange", "max_retries"),
    # ------------------------------------------------------------------
    # Trading
    # ------------------------------------------------------------------
    "N1V2_TRADING_MODE": ("trading", "mode"),
    "N1V2_TRADING_MAX_OPEN_POSITIONS": ("trading", "max_open_positions"),
    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    "N1V2_EXECUTION_IDEMPOTENCY_TTL_SECONDS": (
        "execution",
        "idempotency_ttl_seconds",
    ),
    # ------------------------------------------------------------------
    # Risk
    # ------------------------------------------------------------------
    "N1V2_RISK_MAX_DRAWDOWN_PCT": ("risk", "max_drawdown_pct"),
    "N1V2_RISK_MAX_POSITION_SIZE_PCT": ("risk", "max_position_size_pct"),
    "N1V2_RISK_CIRCUIT_BREAKER_LOSS_STREAK": ("risk", "circuit_breaker_loss_streak"),
    "N1V2_RISK_CIRCUIT_BREAKER_DRAWDOWN_PCT": (
        "risk",
        "circuit_breaker_drawdown_pct",
    ),
    "N1V2_RISK_KELLY_TRANSITION_START": ("risk", "kelly_transition_start"),
    "N1V2_RISK_KELLY_TRANSITION_END": ("risk", "kelly_transition_end"),
    "N1V2_RISK_MAX_SYMBOL_EXPOSURE_PCT": ("risk", "max_symbol_exposure_pct"),
    "N1V2_RISK_MAX_TOTAL_EXPOSURE_PCT": ("risk", "max_total_exposure_pct"),
    "N1V2_RISK_MIN_REWARD_RISK_RATIO": ("risk", "min_reward_risk_ratio"),
    "N1V2_RISK_RR_TOLERANCE": ("risk", "rr_tolerance"),
    # ------------------------------------------------------------------
    # ML
    # ------------------------------------------------------------------
    "N1V2_ML_DATA_PATH": ("ml", "data_path"),
    "N1V2_ML_MODEL_PATH": ("ml", "model_path"),
    "N1V2_ML_MAX_INFERENCE_MS": ("ml", "max_inference_ms"),
    "N1V2_ML_CONFIDENCE_THRESHOLD": ("ml", "confidence_threshold"),
    "N1V2_ML_REGIME_CONFIDENCE_THRESHOLD": (
        "ml",
        "regime_confidence_threshold",
    ),
    "N1V2_ML_USE_REGIME_SCALING": ("ml", "use_regime_scaling"),
    # ------------------------------------------------------------------
    # Strategy — roster/timeframe canonical (CFG-01/02)
    # ------------------------------------------------------------------
    "N1V2_STRATEGY_SYMBOLS": ("strategy", "symbols"),
    "N1V2_STRATEGY_TIMEFRAMES": ("strategy", "timeframes"),
    "N1V2_STRATEGY_EMA_CROSS_FAST_PERIOD": ("strategy.ema_cross", "fast_period"),
    "N1V2_STRATEGY_EMA_CROSS_SLOW_PERIOD": ("strategy.ema_cross", "slow_period"),
    "N1V2_STRATEGY_EMA_CROSS_ML_WEIGHT": ("strategy.ema_cross", "ml_weight"),
    "N1V2_STRATEGY_RSI_PERIOD": ("strategy.rsi", "period"),
    "N1V2_STRATEGY_RSI_OVERSOLD": ("strategy.rsi", "oversold"),
    "N1V2_STRATEGY_RSI_OVERBOUGHT": ("strategy.rsi", "overbought"),
    "N1V2_STRATEGY_RSI_ML_WEIGHT": ("strategy.rsi", "ml_weight"),
    "N1V2_STRATEGY_MACD_FAST_PERIOD": ("strategy.macd", "fast_period"),
    "N1V2_STRATEGY_MACD_SLOW_PERIOD": ("strategy.macd", "slow_period"),
    "N1V2_STRATEGY_MACD_SIGNAL_PERIOD": ("strategy.macd", "signal_period"),
    "N1V2_STRATEGY_MACD_ML_WEIGHT": ("strategy.macd", "ml_weight"),
    "N1V2_STRATEGY_BOLLINGER_PERIOD": ("strategy.bollinger", "period"),
    "N1V2_STRATEGY_BOLLINGER_NUM_STD": ("strategy.bollinger", "num_std"),
    "N1V2_STRATEGY_BOLLINGER_ML_WEIGHT": ("strategy.bollinger", "ml_weight"),
    "N1V2_STRATEGY_ATR_BREAKOUT_ATR_PERIOD": ("strategy.atr_breakout", "atr_period"),
    "N1V2_STRATEGY_ATR_BREAKOUT_LOOKBACK": ("strategy.atr_breakout", "lookback"),
    "N1V2_STRATEGY_ATR_BREAKOUT_ATR_MULTIPLIER": ("strategy.atr_breakout", "atr_multiplier"),
    "N1V2_STRATEGY_ATR_BREAKOUT_ML_WEIGHT": ("strategy.atr_breakout", "ml_weight"),
    "N1V2_STRATEGY_DONCHIAN_PERIOD": ("strategy.donchian", "period"),
    "N1V2_STRATEGY_DONCHIAN_ML_WEIGHT": ("strategy.donchian", "ml_weight"),
    "N1V2_STRATEGY_VWAP_PULLBACK_VWAP_PERIOD": ("strategy.vwap_pullback", "vwap_period"),
    "N1V2_STRATEGY_VWAP_PULLBACK_PULLBACK_THRESHOLD": ("strategy.vwap_pullback", "pullback_threshold"),
    "N1V2_STRATEGY_VWAP_PULLBACK_EXTENSION_THRESHOLD": ("strategy.vwap_pullback", "extension_threshold"),
    "N1V2_STRATEGY_VWAP_PULLBACK_ML_WEIGHT": ("strategy.vwap_pullback", "ml_weight"),
    "N1V2_STRATEGY_OBV_OBV_EMA_PERIOD": ("strategy.obv", "obv_ema_period"),
    "N1V2_STRATEGY_OBV_ML_WEIGHT": ("strategy.obv", "ml_weight"),
    # ------------------------------------------------------------------
    # Backtest
    # ------------------------------------------------------------------
    "N1V2_BACKTEST_START_DATE": ("backtest", "start_date"),
    "N1V2_BACKTEST_END_DATE": ("backtest", "end_date"),
    "N1V2_BACKTEST_SLIPPAGE_PCT": ("backtest", "slippage_pct"),
    "N1V2_BACKTEST_DATA_PATH":    ("backtest", "data_path"),
    "N1V2_BACKTEST_REPORTS_DIR":  ("backtest", "reports_dir"),
    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------
    "N1V2_OBSERVABILITY_LOG_LEVEL": ("observability", "log_level"),
    "N1V2_OBSERVABILITY_PROMETHEUS_ENABLED": (
        "observability",
        "prometheus_enabled",
    ),
    "N1V2_OBSERVABILITY_PROMETHEUS_PORT": ("observability", "prometheus_port"),
    "N1V2_OBSERVABILITY_OTEL_ENABLED": ("observability", "otel_enabled"),
    "N1V2_OBSERVABILITY_OTEL_ENDPOINT": ("observability", "otel_endpoint"),
    # ------------------------------------------------------------------
    # Notifier
    # ------------------------------------------------------------------
    "N1V2_NOTIFIER_DISCORD_WEBHOOK_URL": ("notifier", "discord_webhook_url"),
    "N1V2_NOTIFIER_COOLDOWN_SECONDS": ("notifier", "cooldown_seconds"),
    "N1V2_NOTIFIER_ENABLED": ("notifier", "enabled"),
    "N1V2_NOTIFIER_MAX_RETRIES": ("notifier", "max_retries"),
    "N1V2_NOTIFIER_RETRY_BASE_DELAY_SECONDS": ("notifier", "retry_base_delay_seconds"),
    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------
    "N1V2_API_ENABLED": ("api", "enabled"),
    "N1V2_API_HOST": ("api", "host"),
    "N1V2_API_PORT": ("api", "port"),
    "N1V2_API_API_KEY": ("api", "api_key"),
    # ------------------------------------------------------------------
    # Security
    # ------------------------------------------------------------------
    "N1V2_SECURITY_SANITIZE_INPUTS": ("security", "sanitize_inputs"),
    "N1V2_SECURITY_MAX_INPUT_LENGTH": ("security", "max_input_length"),
    # ------------------------------------------------------------------
    # Cache
    # ------------------------------------------------------------------
    "N1V2_CACHE_TTL_SECONDS": ("cache", "ttl_seconds"),
    "N1V2_CACHE_MAX_SIZE": ("cache", "max_size"),
    # ------------------------------------------------------------------
    # Portfolio
    # ------------------------------------------------------------------
    "N1V2_PORTFOLIO_TRACKING_ENABLED": ("portfolio", "tracking_enabled"),
    "N1V2_PORTFOLIO_SNAPSHOT_INTERVAL_SECONDS": (
        "portfolio",
        "snapshot_interval_seconds",
    ),
    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------
    "N1V2_OPTIMIZER_ENABLED": ("optimizer", "enabled"),
    "N1V2_OPTIMIZER_MAX_ITERATIONS": ("optimizer", "max_iterations"),
    "N1V2_OPTIMIZER_RANDOM_SEED": ("optimizer", "random_seed"),
    "N1V2_OPTIMIZER_TARGET_METRIC": ("optimizer", "target_metric"),
    "N1V2_OPTIMIZER_SEARCH_STRATEGY": ("optimizer", "search_strategy"),
}

# Fields whose Pydantic model expects a list type.
_LIST_FIELDS: set[tuple[str, str]] = {
    ("strategy", "symbols"),
    ("strategy", "timeframes"),
}


def _coerce_env_value(value: str, is_list: bool = False) -> Any:
    """Attempt to coerce an environment-variable string to a Python value.

    Booleans, integers, and floats are parsed when unambiguous.
    Comma-separated strings are split into lists when *is_list* is ``True``
    or when a comma is present.
    """
    stripped = value.strip()
    if not stripped:
        return [] if is_list else stripped

    if is_list:
        return [item.strip() for item in stripped.split(",") if item.strip()]

    lowered = stripped.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False

    try:
        return int(stripped)
    except ValueError:
        pass

    # Not converting to float here — Pydantic coerces str to its target
    # type (Decimal, float, int) exactly per field annotation.  Returning
    # a bare float would lose precision for Decimal-destined values such
    # as "0.05".  Integer env-vars are already handled above.

    if "," in stripped:
        return [item.strip() for item in stripped.split(",") if item.strip()]

    return stripped


def parse_env_overrides() -> dict[str, dict[str, Any]]:
    """Read ``os.environ`` and return nested overrides.

    Returns a dict of shape ``{namespace: {field: coerced_value}}`` for every
    recognised ``N1V2_*`` key that is present in the environment.
    """
    result: dict[str, dict[str, Any]] = {}
    for env_name, (namespace, field) in ENV_VAR_MAP.items():
        if env_name in os.environ:
            raw = os.environ[env_name]
            coerced = _coerce_env_value(
                raw, is_list=(namespace, field) in _LIST_FIELDS
            )
            result.setdefault(namespace, {})[field] = coerced
    return result
