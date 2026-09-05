from __future__ import annotations

from typing import List

from infrastructure.types import OHLCV


class LiveDataFeed:
    """Live bar feed — bars flow via ``EventBus(EVENT_NEW_BAR)``.

    The historical subscriber registry (subscribe/unsubscribe) was dead
    (zero production callers; bars reach ``BarOrchestrator`` via the event
    bus).  ``push`` is kept as a no-op for backwards compatibility with
    ``BarOrchestrator.bar_polling_loop`` which still calls it.
    """

    async def push(self, bars: List[OHLCV]) -> None:
        """No-op — bars are delivered via ``EVENT_NEW_BAR`` on the event bus."""
        return None
