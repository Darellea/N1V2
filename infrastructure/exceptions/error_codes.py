from __future__ import annotations

from enum import IntEnum


class ErrorCode(IntEnum):
    """Standardized error codes for the N1V2 trading framework.

    Ranges:
        1000–1999: Data layer
        2000–2999: Strategy layer
        3000–3999: Risk layer
        4000–4999: Execution layer
        5000–5999: Infrastructure layer
        6000–6999: ML layer
    """

    # Data layer (1000–1999)
    DATA_FETCH_ERROR = 1001
    DATA_PARSE_ERROR = 1002
    DATA_STALE_ERROR = 1003

    # Strategy layer (2000–2999)
    STRATEGY_CONFIG_ERROR = 2001
    STRATEGY_SIGNAL_ERROR = 2002
    STRATEGY_REGIME_ERROR = 2003

    # Risk layer (3000–3999)
    RISK_EVALUATION_ERROR = 3001
    RISK_CIRCUIT_BREAKER_OPEN = 3002
    RISK_SIZING_ERROR = 3003

    # Execution layer (4000–4999)
    EXECUTION_ORDER_ERROR = 4001
    EXECUTION_FILL_ERROR = 4002
    EXECUTION_RATE_LIMIT_ERROR = 4003
    EXECUTION_IDEMPOTENCY_ERROR = 4004

    # Infrastructure layer (5000–5999)
    CONFIG_ERROR = 5001
    CACHE_ERROR = 5002
    EVENT_ERROR = 5003
    CONFIGURATION_ERROR = 5004
    BACKTEST_ERROR = 5005
    PORTFOLIO_ERROR = 5006
    OPTIMIZER_ERROR = 5007
    NOTIFIER_ERROR = 5008

    # ML layer (6000–6999)
    ML_INFERENCE_ERROR = 6001
    ML_FEATURE_ERROR = 6002
    ML_MODEL_LOAD_ERROR = 6003