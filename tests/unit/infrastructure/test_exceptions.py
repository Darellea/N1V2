from __future__ import annotations

from infrastructure.exceptions import (
    BacktestError,
    CacheError,
    CircuitBreakerOpenError,
    ConfigError,
    ConfigurationError,
    DataError,
    DataFetchError,
    DataParseError,
    DataStaleError,
    ErrorCode,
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


class TestExceptionConstruction:
    @staticmethod
    def _all_concrete_exceptions() -> list[type[N1V2Error]]:
        return [
            DataFetchError,
            DataParseError,
            DataStaleError,
            StrategyConfigError,
            StrategySignalError,
            StrategyRegimeError,
            RiskEvaluationError,
            CircuitBreakerOpenError,
            RiskSizingError,
            RiskCalculationError,
            OrderError,
            FillError,
            RateLimitError,
            ConfigError,
            CacheError,
            EventError,
            BacktestError,
            ConfigurationError,
            PortfolioError,
            OptimizerError,
            NotifierError,
            MLInferenceError,
            MLFeatureError,
            MLModelLoadError,
        ]

    def test_all_exceptions_constructable_with_error_code_and_retryable(self) -> None:
        for exc_cls in self._all_concrete_exceptions():
            exc = exc_cls("test message", error_code=ErrorCode.CONFIG_ERROR, retryable=True)
            assert isinstance(exc, N1V2Error)
            assert exc.error_code == ErrorCode.CONFIG_ERROR

    def test_retryable_true_preserved_on_instance(self) -> None:
        for exc_cls in self._all_concrete_exceptions():
            exc = exc_cls("test", retryable=True)
            assert exc.retryable is True, f"{exc_cls.__name__}.retryable should be True"

    def test_retryable_false_preserved_on_instance(self) -> None:
        for exc_cls in self._all_concrete_exceptions():
            exc = exc_cls("test", retryable=False)
            assert exc.retryable is False, f"{exc_cls.__name__}.retryable should be False"

    def test_all_exceptions_are_subclasses_of_n1v2_error(self) -> None:
        for exc_cls in self._all_concrete_exceptions():
            assert issubclass(exc_cls, N1V2Error), f"{exc_cls.__name__} is not a subclass of N1V2Error"


class TestErrorCodeUniqueness:
    def test_all_error_code_values_are_unique(self) -> None:
        values = [code.value for code in ErrorCode]
        assert len(values) == len(set(values)), "Duplicate ErrorCode values detected"

    def test_error_code_ranges(self) -> None:
        assert 1000 <= ErrorCode.DATA_FETCH_ERROR <= 1999
        assert 1000 <= ErrorCode.DATA_PARSE_ERROR <= 1999
        assert 1000 <= ErrorCode.DATA_STALE_ERROR <= 1999
        assert 2000 <= ErrorCode.STRATEGY_CONFIG_ERROR <= 2999
        assert 3000 <= ErrorCode.RISK_EVALUATION_ERROR <= 3999
        assert 4000 <= ErrorCode.EXECUTION_ORDER_ERROR <= 4999
        assert 5000 <= ErrorCode.CONFIG_ERROR <= 5999
        assert 6000 <= ErrorCode.ML_INFERENCE_ERROR <= 6999