from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.exceptions import RateLimitError
from execution.exchange.rate_limiter import RateLimiter


class TestRateLimiter:
    @pytest.fixture
    def limiter(self) -> RateLimiter:
        return RateLimiter(N1V2Config())

    async def test_acquire_order_succeeds_when_tokens_available(self, limiter: RateLimiter) -> None:
        await limiter.acquire_order()

    async def test_acquire_read_succeeds_when_tokens_available(self, limiter: RateLimiter) -> None:
        await limiter.acquire_read()

    async def test_buckets_are_independent(self) -> None:
        limiter = RateLimiter(N1V2Config())
        # Exhaust order bucket with high-volume config
        with patch.object(limiter, "_order_bucket") as mock_bucket:
            mock_bucket.try_consume.return_value = False
            mock_bucket.refill_rate = 0  # no refill
            with pytest.raises(RateLimitError):
                await limiter.acquire_order()
        # Read bucket should still work
        await limiter.acquire_read()

    async def test_timeout_exceeded_raises_execution_error(self) -> None:
        limiter = RateLimiter(N1V2Config())
        with patch.object(limiter, "_order_bucket") as mock_bucket:
            mock_bucket.try_consume.return_value = False
            mock_bucket.refill_rate = 0
            with pytest.raises(RateLimitError, match="Rate limit timeout"):
                await limiter.acquire_order()

    async def test_tokens_refill_over_time(self) -> None:
        limiter = RateLimiter(N1V2Config())
        # Consume all tokens
        for _ in range(100):
            try:
                await limiter.acquire_read()
            except RateLimitError:
                break
        # After some time, tokens should refill
        await asyncio.sleep(0.01)
        await limiter.acquire_read()