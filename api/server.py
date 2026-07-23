from __future__ import annotations

"""FastAPI application factory for the N1V2 trading API.

Provides ``create_app()`` — a factory function that assembles middleware,
routers, and a lifespan context manager for managing shared state.
"""

from collections import deque
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any, AsyncIterator

import structlog
import uvicorn
from fastapi import FastAPI

from infrastructure.config.models import N1V2Config
from infrastructure.events import EVENT_TRADE_EXECUTED, Event, EventBus
from infrastructure.observability.health import HealthRegistry
from infrastructure.types import ExecutionReport

from core.bot_engine import BotEngine
from portfolio.tracker import PortfolioTracker

from api.middleware import APIKeyMiddleware, CorrelationIDMiddleware
from api.routes import AppState, router

logger = structlog.get_logger(__name__)


def create_app(
    config: N1V2Config,
    bot_engine: BotEngine,
    portfolio_tracker: PortfolioTracker,
    health_registry: HealthRegistry,
    event_bus: EventBus,
) -> FastAPI:
    """Build and return a fully-configured ``FastAPI`` application.

    Args:
        config: Global N1V2 configuration.
        bot_engine: The running ``BotEngine`` instance.
        portfolio_tracker: Active portfolio tracker.
        health_registry: Health registry for liveness/readiness.
        event_bus: Internal event bus for signal buffer subscription.

    Returns:
        A configured ``FastAPI`` instance ready to serve.
    """
    # Determine docs/redoc URLs based on config
    docs_url: str | None = "/docs" if config.api.enable_docs else None
    redoc_url: str | None = "/redoc" if config.api.enable_docs else None

    # Signal buffer stores untyped serialized signal dicts from event bus — Any is unavoidable
    signal_buffer: deque[dict[str, Any]] = deque(maxlen=config.api.signal_buffer_size)  # noqa: ANN401

    async def _on_trade_executed(event: Event) -> None:
        """Populate the signal ring buffer on ``TradeExecuted`` events."""
        report: ExecutionReport = event.payload
        signal_buffer.append({
            "signal_id": report.signal_idempotency_key,
            "symbol": report.symbol,
            "signal_type": report.side,
            "confidence": "0.0",
            "bar_timestamp": report.timestamp,
            "idempotency_key": report.signal_idempotency_key,
        })

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """FastAPI lifespan context — startup / shutdown."""
        # --- Startup ---
        app.state = AppState(
            portfolio_tracker=portfolio_tracker,
            health_registry=health_registry,
            bot_engine=bot_engine,
            signal_buffer=signal_buffer,
            start_time=datetime.now(UTC),
        )

        await event_bus.subscribe(EVENT_TRADE_EXECUTED, _on_trade_executed)

        logger.info("api_server_ready", host=config.api.host, port=config.api.port)
        yield
        # --- Shutdown ---
        event_bus.unsubscribe(EVENT_TRADE_EXECUTED, _on_trade_executed)
        logger.info("api_server_stopped")

    app = FastAPI(
        title="N1V2 Trading API",
        version="1.0.0",
        docs_url=docs_url,
        redoc_url=redoc_url,
        lifespan=lifespan,
    )

    # Middleware order: CorrelationID acts on every request; APIKey validates auth.
    app.add_middleware(CorrelationIDMiddleware)  # type: ignore[arg-type]
    app.add_middleware(APIKeyMiddleware, config=config)  # type: ignore[arg-type]

    app.include_router(router)

    return app


async def run_server(app: FastAPI, config: N1V2Config) -> None:
    """Start the ``uvicorn`` server on the current event loop.

    Runs alongside ``BotEngine`` on the same event loop, eliminating
    cross-event-loop ``asyncio.Lock`` crashes when the API handler
    and the trading loop concurrently access ``PortfolioTracker``.

    Args:
        app: The configured ``FastAPI`` application.
        config: Global N1V2 configuration (used for host/port).
    """
    host = config.api.host
    port = config.api.port

    logger.info("api_server_starting", host=host, port=port)

    cfg = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="info",
    )
    server = uvicorn.Server(cfg)
    await server.serve()