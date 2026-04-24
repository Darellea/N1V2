# core/

**Composition root — wires all 4 layers together.**

The `core` module contains the top-level application orchestrator (`BotEngine`).
It is the only module permitted to import from every layer, but it must contain
no business logic itself.

## Files

| File | Purpose |
|------|---------|
| `bot_engine.py` | Initialization sequence, trading cycle loop, graceful shutdown |

## Responsibilities of `bot_engine.py`

1. **Initialization sequence** — bootstrap DI container, load config, warm caches,
   connect exchange adapters, and register signal handlers.
2. **Trading cycle loop** — drive the main event loop that coordinates data →
   strategy → risk → execution → portfolio updates.
3. **Graceful shutdown** — drain in-flight orders, flush logs/metrics, close
   connections, and emit a final health snapshot.
