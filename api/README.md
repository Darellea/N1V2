# api/

FastAPI REST interface for monitoring and external integration.

## Allowed imports
All layers (read-only access).

## Files

| File | Purpose |
|------|---------|
| `app.py` | FastAPI app factory, middleware, CORS |
| `schemas.py` | Pydantic v2 response schemas (separate from domain types) |
| `routes/status.py` | `GET /status` — engine health and mode |
| `routes/signals.py` | `GET /signals` — recent signal history |
| `routes/orders.py` | `GET /orders` — order history and open positions |
| `routes/performance.py` | `GET /performance` — equity curve, metrics |

## Rules

- API is read-only by default. Write endpoints (pause, resume) require explicit config flag.
- All responses use `schemas.py` types, never internal domain objects directly.
- Authentication is configurable; default is API-key header.
