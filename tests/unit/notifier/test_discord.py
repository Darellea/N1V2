from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.exceptions import NotifierError
from notifier.discord import DiscordWebhookNotifier
from notifier.formatter import COLOR_CRITICAL


@pytest.fixture
def embed():
    return {
        "title": "Test Notification",
        "color": 0x00FF00,
        "fields": [],
        "timestamp": "2024-01-01T00:00:00Z",
        "footer": {"text": "N1V2 Trading System"},
    }


@pytest.fixture
def critical_embed():
    return {
        "title": "Critical Alert",
        "color": COLOR_CRITICAL,
        "fields": [],
        "timestamp": "2024-01-01T00:00:00Z",
        "footer": {"text": "N1V2 Trading System"},
    }


@pytest.fixture
def _test_config():
    """Return a config with a non-empty webhook URL for HTTP-path tests."""
    from infrastructure.config.models import N1V2Config
    return N1V2Config(
        exchange={"api_key": "test", "api_secret": "test", "base_url": "https://test.exchange"},
        notifier={"discord_webhook_url": "https://discord.com/api/webhooks/test"},
    )


@pytest.fixture
def notifier(_test_config):
    return DiscordWebhookNotifier(_test_config)


class TestDiscordWebhookNotifier:
    async def test_successful_post_200_raises_no_exception(self, notifier, embed):
        mock_session = MagicMock()
        mock_session.closed = False
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_resp
        mock_cm.__aexit__.return_value = None
        mock_session.post = MagicMock(return_value=mock_cm)
        mock_session.close = AsyncMock()

        notifier._session = mock_session
        await notifier.send(embed)

        mock_session.post.assert_called_once()

    async def test_http_429_sleeps_retry_after_then_retries(self, notifier, embed):
        mock_session = MagicMock()
        mock_session.closed = False

        mock_response_429 = AsyncMock()
        mock_response_429.status = 429
        mock_response_429.headers = {"Retry-After": "0.01"}
        mock_cm_429 = AsyncMock()
        mock_cm_429.__aenter__.return_value = mock_response_429
        mock_cm_429.__aexit__.return_value = None

        mock_response_200 = AsyncMock()
        mock_response_200.status = 200
        mock_cm_200 = AsyncMock()
        mock_cm_200.__aenter__.return_value = mock_response_200
        mock_cm_200.__aexit__.return_value = None

        mock_session.post = MagicMock(side_effect=[mock_cm_429, mock_cm_200])
        mock_session.close = AsyncMock()
        notifier._session = mock_session

        with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            await notifier.send(embed)
            mock_sleep.assert_called_once_with(0.01)

        assert mock_session.post.call_count == 2

    async def test_http_5xx_retries_with_exponential_backoff(self, notifier, embed):
        mock_session = MagicMock()
        mock_session.closed = False

        mock_response_500 = AsyncMock()
        mock_response_500.status = 500
        mock_cm_500 = AsyncMock()
        mock_cm_500.__aenter__.return_value = mock_response_500
        mock_cm_500.__aexit__.return_value = None

        mock_session.post = MagicMock(return_value=mock_cm_500)
        mock_session.close = AsyncMock()
        notifier._session = mock_session

        with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            with pytest.raises(NotifierError) as exc:
                await notifier.send(embed)

            assert exc.value.retryable is True
            # Attempt1 delay: base * (2**0) = base
            # Attempt2 delay: base * (2**1) = base*2
            # Attempt3 delay: base * (2**2) = base*4
            assert mock_sleep.call_count == 3

    async def test_http_4xx_non_429_returns_without_retry(self, notifier, embed):
        mock_session = MagicMock()
        mock_session.closed = False
        mock_resp = MagicMock()
        mock_resp.status = 403
        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_resp
        mock_cm.__aexit__.return_value = None
        mock_session.post = MagicMock(return_value=mock_cm)
        mock_session.close = AsyncMock()

        notifier._session = mock_session
        await notifier.send(embed)

        mock_session.post.assert_called_once()

    async def test_all_retries_exhausted_raises_notifier_error(self, notifier, embed):
        mock_session = MagicMock()
        mock_session.closed = False
        mock_resp = MagicMock()
        mock_resp.status = 500
        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_resp
        mock_cm.__aexit__.return_value = None
        mock_session.post = MagicMock(return_value=mock_cm)
        mock_session.close = AsyncMock()

        notifier._session = mock_session
        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(NotifierError) as exc:
                await notifier.send(embed)
            assert exc.value.retryable is True

    async def test_critical_embed_bypasses_cooldown(self, notifier, critical_embed):
        mock_session = MagicMock()
        mock_session.closed = False
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_resp
        mock_cm.__aexit__.return_value = None
        mock_session.post = MagicMock(return_value=mock_cm)
        mock_session.close = AsyncMock()

        notifier._session = mock_session
        # Send twice — critical embed should bypass cooldown
        await notifier.send(critical_embed)
        await notifier.send(critical_embed)

        assert mock_session.post.call_count == 2

    async def test_non_critical_embed_within_cooldown_skipped(self, notifier, embed):
        mock_session = MagicMock()
        mock_session.closed = False
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_resp
        mock_cm.__aexit__.return_value = None
        mock_session.post = MagicMock(return_value=mock_cm)
        mock_session.close = AsyncMock()

        notifier._session = mock_session
        # Send twice — second should be skipped due to cooldown
        await notifier.send(embed)
        await notifier.send(embed)

        assert mock_session.post.call_count == 1

    async def test_session_created_lazily(self, notifier, embed):
        assert notifier._session is None
        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_resp
        mock_cm.__aexit__.return_value = None

        with patch("aiohttp.ClientSession", return_value=MagicMock()) as mock_session_cls:
            mock_session_cls.return_value.post = MagicMock(return_value=mock_cm)
            mock_session_cls.return_value.close = AsyncMock()
            await notifier.send(embed)

        assert notifier._session is not None

    async def test_close_cleans_up_session(self, notifier):
        mock_session = MagicMock()
        mock_session.closed = False
        mock_session.close = AsyncMock()
        notifier._session = mock_session

        await notifier.close()

        mock_session.close.assert_called_once()
        assert notifier._session is None

    async def test_empty_webhook_url_skips_send_gracefully(self, embed):
        """Empty webhook URL must log warning and return, not crash (Fix 5)."""
        from infrastructure.config.models import N1V2Config
        c = N1V2Config(
            exchange={"api_key": "test", "api_secret": "test", "base_url": "https://test.exchange"},
            notifier={"discord_webhook_url": ""},
        )
        empty_notifier = DiscordWebhookNotifier(c)

        # Should not raise
        await empty_notifier.send(embed)

        # Session should not be created
        assert empty_notifier._session is None
