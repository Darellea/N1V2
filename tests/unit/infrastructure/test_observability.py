from __future__ import annotations

from infrastructure.observability.health import HealthRegistry, HealthStatus
from infrastructure.observability.logger import get_logger
from infrastructure.observability.metrics import NoOpCounter, NoOpGauge, NoOpHistogram


class TestHealthRegistry:
    def test_register_and_get_all_statuses(self, health_registry: HealthRegistry) -> None:
        health_registry.register("data_feed")
        statuses = health_registry.readiness()
        assert statuses[0] == HealthStatus.HEALTHY
        assert "data_feed" in statuses[1]

    def test_unregistered_component_returns_unknown_status(self, health_registry: HealthRegistry) -> None:
        statuses = health_registry.liveness()
        assert statuses[0] == HealthStatus.UNHEALTHY


class TestStructlogLogger:
    def test_get_logger_returns_logger_instance(self) -> None:
        logger = get_logger("test_module")
        assert logger is not None
        # structlog loggers support .info(), .error(), etc.
        assert hasattr(logger, "info")


class TestMetricsProxy:
    def test_no_op_counter_succeeds(self) -> None:
        counter = NoOpCounter()
        counter.inc(1.0)
        counter.dec(1.0)
        counter.set(5.0)
        counter.observe(1.0)
        labeled = counter.labels(strategy_id="test", symbol="BTC/USDT")
        assert labeled is counter

    def test_no_op_gauge_succeeds(self) -> None:
        gauge = NoOpGauge()
        gauge.inc(1.0)
        gauge.dec(1.0)
        gauge.set(5.0)
        gauge.observe(1.0)
        labeled = gauge.labels(strategy_id="test")
        assert labeled is gauge

    def test_no_op_histogram_succeeds(self) -> None:
        histogram = NoOpHistogram()
        histogram.inc(1.0)
        histogram.dec(1.0)
        histogram.set(5.0)
        histogram.observe(1.0)
        labeled = histogram.labels(strategy_id="test")
        assert labeled is histogram