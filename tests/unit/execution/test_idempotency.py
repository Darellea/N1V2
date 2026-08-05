from __future__ import annotations

import asyncio

import pytest

from infrastructure.exceptions import DuplicateOrderError
from execution.idempotency import IdempotencyRegistry


class _FakeClock:
    """Injectable monotonic-ish clock for deterministic TTL testing."""

    def __init__(self) -> None:
        self._now = 0.0

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


class TestIdempotencyRegistry:
    async def test_acquire_then_duplicate_rejected_within_ttl(self) -> None:
        registry = IdempotencyRegistry(ttl_seconds=300)
        await registry.acquire("key-1")
        with pytest.raises(DuplicateOrderError):
            await registry.acquire("key-1")
        assert await registry.contains("key-1") is True
        assert await registry.active_count() == 1

    async def test_duplicate_allowed_after_ttl_expiry(self) -> None:
        clock = _FakeClock()
        registry = IdempotencyRegistry(ttl_seconds=10, clock=clock)
        await registry.acquire("key-1")
        clock.advance(9.0)
        with pytest.raises(DuplicateOrderError):
            await registry.acquire("key-1")
        clock.advance(2.0)  # total 11s > 10s TTL
        # acquire prunes the expired entry and succeeds
        await registry.acquire("key-1")
        assert await registry.active_count() == 1

    async def test_concurrent_acquire_exactly_one_accepted(self) -> None:
        registry = IdempotencyRegistry(ttl_seconds=300)
        accepted: list[str] = []
        rejected: list[str] = []

        async def _attempt(key: str) -> None:
            try:
                await registry.acquire(key)
                accepted.append(key)
            except DuplicateOrderError:
                rejected.append(key)

        await asyncio.gather(*[_attempt("same-key") for _ in range(20)])
        assert len(accepted) == 1
        assert len(rejected) == 19
        assert await registry.active_count() == 1

    async def test_concurrent_submission_path_exactly_one_accepted(self) -> None:
        """Simulate concurrent submit_order calls carrying the same key."""
        registry = IdempotencyRegistry(ttl_seconds=300)

        async def _submit(key: str) -> bool:
            """Mimic the client path: acquire before the (no-op) network call."""
            try:
                await registry.acquire(key)
            except DuplicateOrderError:
                return False
            return True

        results = await asyncio.gather(*[_submit("k") for _ in range(10)])
        assert sum(results) == 1

    async def test_release_allows_reacquire(self) -> None:
        registry = IdempotencyRegistry(ttl_seconds=300)
        await registry.acquire("key-1")
        await registry.release("key-1")
        await registry.acquire("key-1")  # no duplicate error after release
        assert await registry.contains("key-1") is True

    async def test_release_is_noop_for_unknown_key(self) -> None:
        registry = IdempotencyRegistry(ttl_seconds=300)
        await registry.release("missing")
        assert await registry.active_count() == 0

    async def test_clear_removes_all(self) -> None:
        registry = IdempotencyRegistry(ttl_seconds=300)
        await registry.acquire("a")
        await registry.acquire("b")
        assert await registry.active_count() == 2
        await registry.clear()
        assert await registry.active_count() == 0

    async def test_contains_false_for_unknown(self) -> None:
        registry = IdempotencyRegistry(ttl_seconds=300)
        assert await registry.contains("nope") is False

    def test_invalid_ttl_raises(self) -> None:
        with pytest.raises(ValueError):
            IdempotencyRegistry(ttl_seconds=0)
        with pytest.raises(ValueError):
            IdempotencyRegistry(ttl_seconds=-5)
