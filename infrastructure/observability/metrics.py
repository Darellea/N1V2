from __future__ import annotations

import threading
from typing import Any

from infrastructure.exceptions import ConfigError

try:
    from prometheus_client import Counter, Gauge, Histogram, start_http_server
except ImportError:  # pragma: no cover
    Counter = None  # type: ignore[misc, assignment]
    Gauge = None  # type: ignore[misc, assignment]
    Histogram = None  # type: ignore[misc, assignment]
    start_http_server = None  # type: ignore[misc, assignment]


# ---------------------------------------------------------------------------
# No-op proxies
# ---------------------------------------------------------------------------

class NoOpCounter:
    """Drop-in replacement for ``prometheus_client.Counter``."""

    def inc(self, amount: float = 1.0) -> None:
        """No-op."""

    def dec(self, amount: float = 1.0) -> None:
        """No-op."""

    def set(self, value: float) -> None:
        """No-op."""

    def observe(self, value: float) -> None:
        """No-op."""

    def labels(self, **kwargs: Any) -> NoOpCounter:
        """Return *self* so chained calls are safe."""
        return self


class NoOpGauge:
    """Drop-in replacement for ``prometheus_client.Gauge``."""

    def inc(self, amount: float = 1.0) -> None:
        """No-op."""

    def dec(self, amount: float = 1.0) -> None:
        """No-op."""

    def set(self, value: float) -> None:
        """No-op."""

    def observe(self, value: float) -> None:
        """No-op."""

    def labels(self, **kwargs: Any) -> NoOpGauge:
        """Return *self* so chained calls are safe."""
        return self


class NoOpHistogram:
    """Drop-in replacement for ``prometheus_client.Histogram``."""

    def inc(self, amount: float = 1.0) -> None:
        """No-op."""

    def dec(self, amount: float = 1.0) -> None:
        """No-op."""

    def set(self, value: float) -> None:
        """No-op."""

    def observe(self, value: float) -> None:
        """No-op."""

    def labels(self, **kwargs: Any) -> NoOpHistogram:
        """Return *self* so chained calls are safe."""
        return self


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_metric(
    real_cls: Any,
    no_op: Any,
    name: str,
    description: str,
    labelnames: list[str] | None,
) -> Any:
    """Instantiate a real Prometheus metric or its no-op proxy."""
    if real_cls is None:
        return no_op()
    if labelnames:
        return real_cls(name, description, labelnames)
    return real_cls(name, description)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class MetricsRegistry:
    """Central holder for all Prometheus metrics (or no-op proxies).

    Callers never need to guard metric calls with ``if prometheus_enabled``;
    the proxy objects implement the full interface as no-ops.
    """

    def __init__(self, enabled: bool, port: int) -> None:
        if not isinstance(port, int) or not (0 <= port <= 65535):
            raise ConfigError(
                f"Invalid metrics port: {port!r}. Must be an integer in [0, 65535]",
            )

        self._enabled = enabled and (Counter is not None)

        if self._enabled and start_http_server is not None:
            start_http_server(port)

        self.signals_generated = _make_metric(
            Counter, NoOpCounter,
            "n1v2_signals_generated_total",
            "Total number of signals generated",
            ["strategy_id", "symbol", "signal_type"],
        )
        self.signals_filtered = _make_metric(
            Counter, NoOpCounter,
            "n1v2_signals_filtered_total",
            "Total number of signals filtered",
            ["strategy_id", "symbol", "reason"],
        )
        self.orders_submitted = _make_metric(
            Counter, NoOpCounter,
            "n1v2_orders_submitted_total",
            "Total number of orders submitted",
            ["symbol", "mode"],
        )
        self.orders_filled = _make_metric(
            Counter, NoOpCounter,
            "n1v2_orders_filled_total",
            "Total number of orders filled",
            ["symbol", "mode"],
        )
        self.risk_rejections = _make_metric(
            Counter, NoOpCounter,
            "n1v2_risk_rejections_total",
            "Total number of risk rejections",
            ["strategy_id", "reason"],
        )
        self.ml_inference_duration = _make_metric(
            Histogram, NoOpHistogram,
            "n1v2_ml_inference_duration_seconds",
            "ML inference latency in seconds",
            ["model"],
        )
        self.ml_confidence = _make_metric(
            Gauge, NoOpGauge,
            "n1v2_ml_confidence",
            "ML prediction confidence",
            ["strategy_id", "symbol"],
        )
        self.circuit_breaker_state = _make_metric(
            Gauge, NoOpGauge,
            "n1v2_circuit_breaker_state",
            "Circuit breaker state (0=closed, 1=open)",
            ["strategy_id"],
        )
        self.portfolio_equity = _make_metric(
            Gauge, NoOpGauge,
            "n1v2_portfolio_equity",
            "Current portfolio equity",
            None,
        )
        self.trading_cycle_duration = _make_metric(
            Histogram, NoOpHistogram,
            "n1v2_trading_cycle_duration_seconds",
            "Trading cycle latency in seconds",
            None,
        )


# ---------------------------------------------------------------------------
# Singleton accessors
# ---------------------------------------------------------------------------

_metrics_registry: MetricsRegistry | None = None
_metrics_lock = threading.Lock()


def init_metrics(enabled: bool, port: int) -> MetricsRegistry:
    """Initialise the global :class:`MetricsRegistry` singleton."""
    global _metrics_registry
    with _metrics_lock:
        if _metrics_registry is not None:
            raise RuntimeError("Metrics registry has already been initialised")
        _metrics_registry = MetricsRegistry(enabled, port)
        return _metrics_registry


def get_metrics() -> MetricsRegistry:
    """Return the global :class:`MetricsRegistry` singleton.

    Raises:
        RuntimeError: If :func:`init_metrics` has not been called.
    """
    if _metrics_registry is None:
        raise RuntimeError(
            "Metrics registry has not been initialised. Call init_metrics() first."
        )
    return _metrics_registry
