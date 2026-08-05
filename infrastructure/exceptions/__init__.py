from __future__ import annotations

from infrastructure.exceptions.error_codes import ErrorCode
from infrastructure.exceptions.concrete import (
    BacktestError,
    CacheError,
    CircuitBreakerOpenError,
    ConfigError,
    ConfigurationError,
    DataError,
    DataFetchError,
    DataParseError,
    DataStaleError,
    DuplicateOrderError,
    EventError,
    ExecutionError,
    FillError,
    InfrastructureError,
    MLError,
    MLFeatureError,
    MLInferenceError,
    MLModelLoadError,
    N1V2Error,
    NotifierError,
    OptimizerError,
    OrderError,
    PortfolioError,
    RateLimitError,
    RiskCalculationError,
    RiskError,
    RiskEvaluationError,
    RiskSizingError,
    StrategyConfigError,
    StrategyError,
    StrategyRegimeError,
    StrategySignalError,
)

__all__ = [
    # error_codes
    "ErrorCode",
    # base
    "N1V2Error",
    # family bases
    "DataError",
    "StrategyError",
    "RiskError",
    "ExecutionError",
    "InfrastructureError",
    "MLError",
    # data
    "DataFetchError",
    "DataParseError",
    "DataStaleError",
    # strategy
    "StrategyConfigError",
    "StrategySignalError",
    "StrategyRegimeError",
    # risk
    "RiskEvaluationError",
    "CircuitBreakerOpenError",
    "RiskSizingError",
    "RiskCalculationError",
    # execution
    "OrderError",
    "DuplicateOrderError",
    "FillError",
    "RateLimitError",
    # infrastructure
    "BacktestError",
    "ConfigError",
    "CacheError",
    "EventError",
    "ConfigurationError",
    "OptimizerError",
    "NotifierError",
    "PortfolioError",
    # ml
    "MLInferenceError",
    "MLFeatureError",
    "MLModelLoadError",
]
