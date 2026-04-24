# notifier/

Outbound notification integrations. Read-only consumers of system events.

## Allowed imports
- `infrastructure/` only

## Files

| File | Purpose |
|------|---------|
| `discord.py` | Discord webhook notifier; alerts on trades, errors, and regime changes |

## Rules

- Notifiers must never block the trading loop. All sends are fire-and-forget with timeout.
- Credentials are loaded from environment variables only (`N1V2_DISCORD_WEBHOOK`).
- Notification failures are logged as warnings; they must never propagate to the engine.
