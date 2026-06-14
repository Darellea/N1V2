from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from decimal import Decimal

import structlog

from infrastructure.enums import SignalType, Timeframe
from infrastructure.events import EVENT_SIGNAL_GENERATED, Event, EventBus
from infrastructure.exceptions import StrategyError
from infrastructure.signals import TradingSignal
from infrastructure.types import SignalContext

from infrastructure.config.models import N1V2Config

logger = structlog.get_logger(__name__)


class BaseStrategy(ABC):
    """Abstract base for all N1V2 trading strategies.

    Subclasses must implement :meth:`validate_config` and
    :meth:`generate_signals`.  Callers **must** ``await strategy.validate_config()``
    before the first call to ``generate_signals()`` — a ``StrategyError`` is raised
    otherwise.
    """

    def __init__(
        self,
        strategy_id: str,
        config: N1V2Config,
        event_bus: EventBus,
    ) -> None:
        if not strategy_id:
            raise StrategyError("strategy_id must be a non-empty string")

        self._strategy_id = strategy_id
        self._config = config
        self._event_bus = event_bus
        self._validated: bool = False

    # -- public read-only properties ----------------------------------------

    @property
    def strategy_id(self) -> str:
        return self._strategy_id

    @property
    def config(self) -> N1V2Config:
        return self._config

    # -- abstract contract ---------------------------------------------------

    @abstractmethod
    async def validate_config(self) -> None:
        """Validate strategy-specific configuration.

        Called by the framework once before the first
        :meth:`generate_signals` call.  Raise ``StrategyError`` (or a
        subclass) when validation fails.
        """
        ...

    @abstractmethod
    async def generate_signals(
        self,
        context: SignalContext,
    ) -> list[TradingSignal]:
        """Produce a list of trading signals from *context*.

        ``validate_config()`` must have completed successfully before this
        method is invoked.
        """
        ...

    # -- guarded signal generation ------------------------------------------

    async def generate_signals_guarded(
        self,
        context: SignalContext,
    ) -> list[TradingSignal]:
        """Wrapper around :meth:`generate_signals` with pre-call guards.

        * Raises ``StrategyError`` if ``validate_config()`` has not been
          called and completed.
        * Logs entry/exit.
        * Emits a ``SignalsGenerated`` domain event after every cycle.
        """
        if not self._validated:
            raise StrategyError(
                f"strategy {self._strategy_id!r} has not been validated — "
                "call await strategy.validate_config() first"
            )

        # Determine symbol / timeframe from the context bars
        symbol: str = ""
        timeframe: Timeframe | None = None
        if context.bars:
            symbol = context.bars[0].symbol
            timeframe = context.bars[0].timeframe

        logger.info(
            "generate_signals_start",
            strategy_id=self._strategy_id,
            symbol=symbol,
            timeframe=timeframe.value if timeframe else None,
        )

        signals = await self.generate_signals(context)

        # Emit domain event for observability / downstream subscribers
        await self._event_bus.publish(
            Event(
                name=EVENT_SIGNAL_GENERATED,
                payload={
                    "strategy_id": self._strategy_id,
                    "symbol": symbol,
                    "signal_count": len(signals),
                    "context_correlation_id": context.correlation_id,
                },
                timestamp=datetime.now(timezone.utc),
                correlation_id=context.correlation_id,
            )
        )

        return signals

    # -- lifecycle helpers ---------------------------------------------------

    @classmethod
    def _is_ml_contradicting(
        cls,
        signal_type: SignalType,
        ml_direction: int,
        ml_confidence: Decimal,
        threshold: Decimal,
    ) -> bool:
        """Return True if ML prediction contradicts signal_type above threshold."""
        if signal_type == SignalType.LONG and ml_direction == -1 and ml_confidence > threshold:
            return True
        if signal_type == SignalType.SHORT and ml_direction == 1 and ml_confidence > threshold:
            return True
        return False

    async def _mark_validated(self) -> None:
        """Called internally (or by the framework) after validation succeeds."""
        self._validated = True
