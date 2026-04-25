from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from threading import Lock
from typing import Any


class HealthStatus(StrEnum):
    """Discrete health states for a component or the system as a whole."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


@dataclass(frozen=True)
class ComponentHealth:
    """Health snapshot for a single named component."""

    name: str
    status: HealthStatus
    detail: str = ""


class HealthRegistry:
    """Thread-safe registry of component health snapshots.

    Provides separate *liveness* (is the process alive?) and *readiness*
    (is it ready to serve?) assessments.
    """

    def __init__(self) -> None:
        self._components: dict[str, ComponentHealth] = {}
        self._lock = Lock()

    def register(self, name: str) -> None:
        """Register a new component, defaulting to :py:data:`HealthStatus.HEALTHY`."""
        with self._lock:
            if name not in self._components:
                self._components[name] = ComponentHealth(
                    name=name, status=HealthStatus.HEALTHY
                )

    def update(self, name: str, status: HealthStatus, detail: str = "") -> None:
        """Update the health snapshot for an existing component."""
        with self._lock:
            self._components[name] = ComponentHealth(
                name=name, status=status, detail=detail
            )

    def liveness(self) -> tuple[HealthStatus, dict[str, Any]]:
        """Return the liveness probe result.

        Returns :py:data:`HealthStatus.HEALTHY` if at least one component has
        been registered; otherwise :py:data:`HealthStatus.UNHEALTHY`.
        """
        with self._lock:
            if not self._components:
                return HealthStatus.UNHEALTHY, {}
            return HealthStatus.HEALTHY, {
                name: {"status": comp.status.value, "detail": comp.detail}
                for name, comp in self._components.items()
            }

    def readiness(self) -> tuple[HealthStatus, dict[str, Any]]:
        """Return the readiness probe result.

        * ``HEALTHY``   — all components are healthy.
        * ``DEGRADED``  — no component is unhealthy, but at least one is degraded.
        * ``UNHEALTHY`` — at least one component is unhealthy.
        """
        with self._lock:
            if not self._components:
                return HealthStatus.UNHEALTHY, {}

            statuses = [comp.status for comp in self._components.values()]
            if any(s is HealthStatus.UNHEALTHY for s in statuses):
                overall = HealthStatus.UNHEALTHY
            elif any(s is HealthStatus.DEGRADED for s in statuses):
                overall = HealthStatus.DEGRADED
            else:
                overall = HealthStatus.HEALTHY

            return overall, {
                name: {"status": comp.status.value, "detail": comp.detail}
                for name, comp in self._components.items()
            }


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_health_registry: HealthRegistry | None = None
_health_lock = Lock()


def get_health_registry() -> HealthRegistry:
    """Return the global :class:`HealthRegistry`, creating it on first call."""
    global _health_registry
    with _health_lock:
        if _health_registry is None:
            _health_registry = HealthRegistry()
        return _health_registry
