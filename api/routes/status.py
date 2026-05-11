from __future__ import annotations

"""System status API endpoints.

Provides ``/health``, ``/ready``, and ``/status`` endpoints for monitoring
bot state, component health, and uptime.
"""

from datetime import UTC, datetime

from fastapi import APIRouter, Depends

from api.routes._shared import (
    AppState,
    HealthResponse,
    ReadyResponse,
    StatusResponse,
    _get_app_state,
)

router = APIRouter(tags=["status"])


@router.get("/health", response_model=HealthResponse)
async def health(
    app_state: AppState = Depends(_get_app_state),
) -> HealthResponse:
    """Simple liveness check."""
    status, _ = app_state.health_registry.liveness()
    return HealthResponse(
        status=status.value,
        timestamp=datetime.now(UTC),
    )


@router.get("/ready", response_model=ReadyResponse)
async def ready(
    app_state: AppState = Depends(_get_app_state),
) -> ReadyResponse:
    """Readiness probe — checks all component health statuses."""
    overall, components = app_state.health_registry.readiness()
    is_ready = overall.value == "healthy"
    return ReadyResponse(
        ready=is_ready,
        components={
            name: comp["status"] for name, comp in components.items()
        },
    )


@router.get("/status", response_model=StatusResponse)
async def status(
    app_state: AppState = Depends(_get_app_state),
) -> StatusResponse:
    """Return current system status."""
    engine = app_state.bot_engine
    strategies = [s.strategy_id for s in engine._strategies]  # noqa: SLF001 — read-only access to private; no public getter exists
    return StatusResponse(
        mode=engine._mode.value,  # noqa: SLF001 — read-only access to private; no public getter exists
        uptime_seconds=(datetime.now(UTC) - app_state.start_time).total_seconds(),
        active_strategies=strategies,
        timestamp=datetime.now(UTC),
    )