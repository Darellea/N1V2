from __future__ import annotations

from infrastructure.exceptions.error_codes import ErrorCode


class N1V2Error(Exception):
    """Base exception for the N1V2 trading framework.

    Every exception in the system carries an *error_code* and a *retryable*
    flag so that callers can decide whether the operation should be retried.
    """

    error_code: ErrorCode
    retryable: bool
    message: str

    def __init__(
        self,
        message: str,
        *,
        error_code: ErrorCode | None = None,
        retryable: bool | None = None,
    ) -> None:
        self.message = message
        if error_code is not None:
            self.error_code = error_code
        if retryable is not None:
            self.retryable = retryable
        super().__init__(message)

    def __str__(self) -> str:
        return f"[{self.error_code.name}] {self.message}"


# -----------------------------------------------------------------------------
# Layer family bases
# -----------------------------------------------------------------------------

class DataError(N1V2Error):
    """Base for data-layer failures."""

    error_code: ErrorCode = ErrorCode.DATA_FETCH_ERROR
    retryable: bool = False


class StrategyError(N1V2Error):
    """Base for strategy-layer failures."""

    error_code: ErrorCode = ErrorCode.STRATEGY_CONFIG_ERROR
    retryable: bool = False


class RiskError(N1V2Error):
    """Base for risk-layer failures."""

    error_code: ErrorCode = ErrorCode.RISK_EVALUATION_ERROR
    retryable: bool = False


class ExecutionError(N1V2Error):
    """Base for execution-layer failures."""

    error_code: ErrorCode = ErrorCode.EXECUTION_ORDER_ERROR
    retryable: bool = False


class InfrastructureError(N1V2Error):
    """Base for infrastructure-layer failures."""

    error_code: ErrorCode = ErrorCode.CONFIG_ERROR
    retryable: bool = False


class MLError(N1V2Error):
    """Base for ML-layer failures."""

    error_code: ErrorCode = ErrorCode.ML_INFERENCE_ERROR
    retryable: bool = False


# -----------------------------------------------------------------------------
# Data layer
# -----------------------------------------------------------------------------

class DataFetchError(DataError):
    """Transient failure while fetching data from an external source."""

    error_code: ErrorCode = ErrorCode.DATA_FETCH_ERROR
    retryable: bool = True


class DataParseError(DataError):
    """Failure to parse a data payload (malformed, unexpected schema, etc.)."""

    error_code: ErrorCode = ErrorCode.DATA_PARSE_ERROR
    retryable: bool = False


class DataStaleError(DataError):
    """Data is older than the acceptable freshness threshold."""

    error_code: ErrorCode = ErrorCode.DATA_STALE_ERROR
    retryable: bool = True


# -----------------------------------------------------------------------------
# Strategy layer
# -----------------------------------------------------------------------------

class StrategyConfigError(StrategyError):
    """Invalid or missing strategy configuration."""

    error_code: ErrorCode = ErrorCode.STRATEGY_CONFIG_ERROR
    retryable: bool = False


class StrategySignalError(StrategyError):
    """Failure during signal generation or validation."""

    error_code: ErrorCode = ErrorCode.STRATEGY_SIGNAL_ERROR
    retryable: bool = False


class StrategyRegimeError(StrategyError):
    """Failure in regime detection or regime-specific logic."""

    error_code: ErrorCode = ErrorCode.STRATEGY_REGIME_ERROR
    retryable: bool = True


# -----------------------------------------------------------------------------
# Risk layer
# -----------------------------------------------------------------------------

class RiskEvaluationError(RiskError):
    """General risk evaluation failure."""

    error_code: ErrorCode = ErrorCode.RISK_EVALUATION_ERROR
    retryable: bool = False


class CircuitBreakerOpenError(RiskError):
    """Circuit breaker is open; requests are being rejected."""

    error_code: ErrorCode = ErrorCode.RISK_CIRCUIT_BREAKER_OPEN
    retryable: bool = False


class RiskSizingError(RiskError):
    """Position sizing computation failed or produced an invalid result."""

    error_code: ErrorCode = ErrorCode.RISK_SIZING_ERROR
    retryable: bool = False


class RiskCalculationError(RiskSizingError):
    """Invalid input or failure during a risk calculation (sizing, stops, etc.)."""

    error_code: ErrorCode = ErrorCode.RISK_SIZING_ERROR
    retryable: bool = False


# -----------------------------------------------------------------------------
# Execution layer
# -----------------------------------------------------------------------------

class OrderError(ExecutionError):
    """Order submission or management failure."""

    error_code: ErrorCode = ErrorCode.EXECUTION_ORDER_ERROR
    retryable: bool = True


class DuplicateOrderError(OrderError):
    """An idempotency-key collision rejected a duplicate order submission.

    Raised by ``IdempotencyRegistry.acquire`` when a ``submit_order`` call
    carries an idempotency key that is already registered and unexpired.
    Deliberately non-retryable — a duplicate must never be re-submitted.
    """

    error_code: ErrorCode = ErrorCode.EXECUTION_IDEMPOTENCY_ERROR
    retryable: bool = False


class FillError(ExecutionError):
    """Order fill reconciliation or unexpected fill state."""

    error_code: ErrorCode = ErrorCode.EXECUTION_FILL_ERROR
    retryable: bool = False


class RateLimitError(ExecutionError):
    """Rate limit hit on the exchange or upstream API."""

    error_code: ErrorCode = ErrorCode.EXECUTION_RATE_LIMIT_ERROR
    retryable: bool = True


# -----------------------------------------------------------------------------
# Infrastructure layer
# -----------------------------------------------------------------------------

class ConfigError(InfrastructureError):
    """Invalid or missing application configuration."""

    error_code: ErrorCode = ErrorCode.CONFIG_ERROR
    retryable: bool = False


class CacheError(InfrastructureError):
    """Cache connection, read, or write failure."""

    error_code: ErrorCode = ErrorCode.CACHE_ERROR
    retryable: bool = True


class EventError(InfrastructureError):
    """Event bus or messaging failure."""

    error_code: ErrorCode = ErrorCode.EVENT_ERROR
    retryable: bool = False


class BacktestError(InfrastructureError):
    """Backtest simulation or orchestration failure."""

    error_code: ErrorCode = ErrorCode.BACKTEST_ERROR
    retryable: bool = False


class ConfigurationError(N1V2Error):
    """Wiring / composition-root configuration failure.

    Raised by the factory layer when the component graph cannot be
    assembled due to invalid or missing configuration.
    """

    error_code: ErrorCode = ErrorCode.CONFIGURATION_ERROR
    retryable: bool = False


# -----------------------------------------------------------------------------
# Portfolio layer
# -----------------------------------------------------------------------------


class PortfolioError(InfrastructureError):
    """Portfolio operation failure — invalid position, missing symbol, etc."""

    error_code: ErrorCode = ErrorCode.PORTFOLIO_ERROR
    retryable: bool = False


# -----------------------------------------------------------------------------
# Optimizer layer
# -----------------------------------------------------------------------------


class OptimizerError(N1V2Error):
    """Optimizer operation failure — invalid search space, sampling error, etc."""

    error_code: ErrorCode = ErrorCode.OPTIMIZER_ERROR
    retryable: bool = False


# -----------------------------------------------------------------------------
# Notifier layer
# -----------------------------------------------------------------------------


class NotifierError(N1V2Error):
    """Notification delivery failure — webhook unreachable, rate-limit, etc."""

    error_code: ErrorCode = ErrorCode.NOTIFIER_ERROR
    retryable: bool = True


# -----------------------------------------------------------------------------
# ML layer
# -----------------------------------------------------------------------------

class MLInferenceError(MLError):
    """Failure during model inference."""

    error_code: ErrorCode = ErrorCode.ML_INFERENCE_ERROR
    retryable: bool = True


class MLFeatureError(MLError):
    """Feature extraction or feature validation failure."""

    error_code: ErrorCode = ErrorCode.ML_FEATURE_ERROR
    retryable: bool = False


class MLModelLoadError(MLError):
    """Failure to load a model artifact."""

    error_code: ErrorCode = ErrorCode.ML_MODEL_LOAD_ERROR
    retryable: bool = False