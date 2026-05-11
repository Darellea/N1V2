from __future__ import annotations

"""FastAPI route handlers for the N1V2 trading API.

All routes are registered on a single ``APIRouter`` mounted in ``server.py``.
No endpoint mutates system state — this is a read-only API layer.
"""

from fastapi import APIRouter

from api.routes._shared import (
    AppState,
    HealthResponse,
    PerformanceResponse,
    ReadyResponse,
    StatusResponse,
    _decimal_to_str,
    _get_app_state,
)

__all__: list[str] = [
    "AppState",
    "HealthResponse",
    "PerformanceResponse",
    "ReadyResponse",
    "StatusResponse",
    "_decimal_to_str",
    "_get_app_state",
    "router",
]

router = APIRouter()

# ---------------------------------------------------------------------------
# Include sub-routers
# ---------------------------------------------------------------------------

from api.routes.status import router as status_router
from api.routes.performance import router as performance_router
from api.routes.signals import router as signals_router
from api.routes.orders import router as orders_router

router.include_router(status_router)
router.include_router(performance_router)
router.include_router(signals_router)
router.include_router(orders_router)