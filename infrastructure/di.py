from __future__ import annotations

import threading
from typing import Any, Callable

from infrastructure.exceptions import ConfigError
from infrastructure.observability.logger import get_logger

logger = get_logger(__name__)


class Container:
    """Lightweight dependency-injection container.

    Factories are registered by name and resolved on demand.  When
    *singleton* is ``True`` the factory is invoked once and the instance
    is cached; otherwise a fresh instance is produced on every call to
    :meth:`resolve`.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._registrations: dict[str, tuple[Callable[[], Any], bool]] = {}
        self._singletons: dict[str, Any] = {}

    def register(self, name: str, factory: Callable[[], Any], singleton: bool = True) -> None:
        """Register *factory* under *name*."""
        with self._lock:
            self._registrations[name] = (factory, singleton)
            # Ensure a re-registration invalidates any stale singleton cache.
            self._singletons.pop(name, None)

    def resolve(self, name: str) -> Any:
        """Return the instance registered under *name*.

        Raises:
            ConfigError: If *name* has not been registered.
        """
        with self._lock:
            if name not in self._registrations:
                raise ConfigError(f"Dependency '{name}' is not registered in the container")
            factory, is_singleton = self._registrations[name]
            if is_singleton:
                if name not in self._singletons:
                    self._singletons[name] = factory()
                return self._singletons[name]
            return factory()

    def resolve_all(self) -> dict[str, Any]:
        """Resolve every registered singleton and return them in a mapping."""
        with self._lock:
            resolved: dict[str, Any] = {}
            for name, (factory, is_singleton) in self._registrations.items():
                if is_singleton:
                    if name not in self._singletons:
                        self._singletons[name] = factory()
                    resolved[name] = self._singletons[name]
            return resolved

    def reset(self) -> None:
        """Clear all registrations and cached singletons.

        Intended for test teardown only.
        """
        with self._lock:
            self._registrations.clear()
            self._singletons.clear()


# Module-level singleton
_container_instance: Container | None = None


def init_container() -> Container:
    """Explicitly initialise the module-level container."""
    global _container_instance
    if _container_instance is None:
        _container_instance = Container()
    return _container_instance


def get_container() -> Container:
    """Return the module-level container, auto-initialising on first call."""
    global _container_instance
    if _container_instance is None:
        _container_instance = Container()
    return _container_instance
