from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.observability.health import HealthRegistry
from tests.conftest import FakeEventBus
from core.watchdog import (
    ComponentWatchdog,
    EVENT_COMPONENT_UNHEALTHY,
    EVENT_COMPONENT_FAILED,
    EVENT_BOT_SHUTDOWN_REQUESTED,
)


class TestComponentWatchdog:
    @pytest.fixture
    def config(self) -> N1V2Config:
        cfg = N1V2Config()
        cfg.core.watchdog_interval_seconds = 1
        cfg.core.max_restart_attempts = 2
        return cfg

    @pytest.fixture
    def registry(self) -> HealthRegistry:
        return HealthRegistry()

    @pytest.fixture
    def event_bus(self) -> FakeEventBus:
        return FakeEventBus()

    @pytest.fixture
    def watchdog(
        self,
        registry: HealthRegistry,
        event_bus: FakeEventBus,
        config: N1V2Config,
    ) -> ComponentWatchdog:
        return ComponentWatchdog(registry, event_bus, config)

    async def test_fresh_instance_starts_monitoring_loop(
        self, watchdog: ComponentWatchdog,
    ) -> None:
        await watchdog.start()
        assert watchdog._monitor_task is not None
        assert not watchdog._monitor_task.done()
        await watchdog.stop()

    async def test_healthy_components_no_events(
        self,
        watchdog: ComponentWatchdog,
        registry: HealthRegistry,
        event_bus: FakeEventBus,
    ) -> None:
        registry.register("strategy_1")
        registry.register("executor_1")
        await watchdog.start()
        # Let one poll cycle run
        await asyncio.sleep(0.1)
        await watchdog.stop()
        unhealthy_events = [
            e for e in event_bus.published
            if e.name == EVENT_COMPONENT_UNHEALTHY
        ]
        assert len(unhealthy_events) == 0

    async def test_unhealthy_component_emits_component_unhealthy_event(
        self,
        watchdog: ComponentWatchdog,
        registry: HealthRegistry,
        event_bus: FakeEventBus,
    ) -> None:
        from infrastructure.observability.health import HealthStatus
        registry.register("strategy_1")
        registry.update("strategy_1", HealthStatus.UNHEALTHY, detail="crash")

        await watchdog._check_components()
        unhealthy_events = [
            e for e in event_bus.published
            if e.name == EVENT_COMPONENT_UNHEALTHY
        ]
        assert len(unhealthy_events) == 1
        payload = unhealthy_events[0].payload
        assert payload["component"] == "strategy_1"
        assert payload["restart_count"] == 0

    async def test_unhealthy_component_increments_restart_count(
        self,
        watchdog: ComponentWatchdog,
        registry: HealthRegistry,
        event_bus: FakeEventBus,
    ) -> None:
        from infrastructure.observability.health import HealthStatus
        registry.register("strategy_1")
        registry.update("strategy_1", HealthStatus.UNHEALTHY, detail="crash")

        await watchdog._check_components()
        assert watchdog._restart_counts.get("strategy_1") == 1

    async def test_restart_count_exhausted_emits_component_failed_and_shutdown(
        self,
        watchdog: ComponentWatchdog,
        registry: HealthRegistry,
        event_bus: FakeEventBus,
    ) -> None:
        from infrastructure.observability.health import HealthStatus
        registry.register("keeper")
        registry.update("keeper", HealthStatus.UNHEALTHY, detail="fail")
        watchdog._restart_counts["keeper"] = 2  # max is 2, so this is exhausted

        await watchdog._check_components()

        failed_events = [
            e for e in event_bus.published
            if e.name == EVENT_COMPONENT_FAILED
        ]
        shutdown_events = [
            e for e in event_bus.published
            if e.name == EVENT_BOT_SHUTDOWN_REQUESTED
        ]
        assert len(failed_events) == 1
        assert len(shutdown_events) == 1
        assert failed_events[0].payload["component"] == "keeper"
        assert shutdown_events[0].payload["component"] == "keeper"

    async def test_record_recovery_resets_restart_count(
        self, watchdog: ComponentWatchdog,
    ) -> None:
        watchdog._restart_counts["strategy_1"] = 2
        watchdog.record_recovery("strategy_1")
        assert "strategy_1" not in watchdog._restart_counts

    async def test_stop_cancels_monitoring_loop(
        self, watchdog: ComponentWatchdog,
    ) -> None:
        await watchdog.start()
        task = watchdog._monitor_task
        assert task is not None
        await watchdog.stop()
        assert watchdog._monitor_task is None
        assert task.done()

    async def test_exceptions_in_loop_do_not_crash(
        self, watchdog: ComponentWatchdog,
    ) -> None:
        # _check_components should catch exceptions internally
        watchdog._check_components = MagicMock(side_effect=RuntimeError("boom"))  # type: ignore[assignment]
        await watchdog.start()
        await asyncio.sleep(0.1)
        await watchdog.stop()
        # Should not have crashed — start() succeeded, stop() succeeded
        assert watchdog._monitor_task is None

    async def test_get_all_statuses_mocked_to_control_component_states(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        registry = MagicMock(spec=HealthRegistry)
        from infrastructure.observability.health import HealthStatus
        registry.readiness.return_value = (
            HealthStatus.UNHEALTHY,
            {
                "strategy_1": {"status": "unhealthy", "detail": "mocked fail"},
            },
        )
        watchdog = ComponentWatchdog(registry, event_bus, config)
        await watchdog._check_components()
        failed = [e for e in event_bus.published if e.name == EVENT_COMPONENT_UNHEALTHY]
        assert len(failed) == 1
