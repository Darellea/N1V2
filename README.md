# N1V2 — Crypto Trading Framework

Clean-slate re-engineering of N1V1. Strict 4-layer architecture, async-first, fully typed.

## Architecture

```
data → strategy → risk → execution
              infrastructure (imported by all)
```

Each layer may only import from layers below it and from `infrastructure/`.
Violations are enforced by CI via import-linter.

## Layers

| Layer | Module | Owns |
|-------|--------|------|
| 0 | `infrastructure/` | Types, enums, config, DI, cache, events |
| 1 | `data/` | Market data, feature store, timeframes |
| 2 | `strategy/` | Signal generation, regime detection |
| 3 | `risk/` | Position sizing, stop calculation, circuit breakers |
| 4 | `execution/` | Order lifecycle, exchange adapters |

## Quick start

```bash
pip install -e ".[dev]"
cp .env.example .env
python main.py --mode paper
```

## Testing

```bash
pytest tests/ --cov=. --cov-fail-under=85
mypy . --strict
ruff check .
```
