# risk/

**Layer 3 — stateless risk evaluation, position sizing, and stop calculation.**

## Allowed Imports

- `infrastructure/` (layer 0)

## Forbidden Imports

- `execution/`, concrete `strategy/` classes (only `TradingSignal` from `infrastructure/` is allowed)

## Architecture

```
TradingSignal → RiskManager.evaluate()
  ├── CircuitBreaker.check() → graduated size reduction if tripped
  ├── Total portfolio exposure cap check
  ├── Max open positions check
  ├── Per-symbol exposure check
  ├── Reward:Risk quality check (min_reward_risk_ratio ± tolerance)
  └── NEUTRAL/HOLD signal rejection
  → RiskDecision(approved=True|False, max_position_size, risk_score)

Approved → RiskManager.size_position() → BasePositionSizer.calculate() → Decimal
Approved → RiskManager.compute_stops() → BaseStopCalculator.calculate() → StopLevels
```

## Key Files

| File | Purpose |
|------|---------|
| `interfaces.py` | `RiskManagerInterface`, `PositionSizerProtocol`, `StopCalculatorProtocol` (runtime-checkable protocols) |
| `manager.py` | `RiskManager` — full evaluation chain with exception safety |
| `sizing.py` | `KellySizer`, `FixedFractionalSizer`, `VolatilityAdjustedSizer` |
| `stops.py` | `ATRStopCalculator`, `FixedPctStopCalculator`, `TrailingStopCalculator` |
| `circuit_breaker.py` | `CircuitBreaker` — graduated size reduction on drawdown/loss streak |
| `adaptive.py` | Performance-feedback multipliers (adjusts risk based on recent P&L) |
| `exceptions.py` | `RiskRejectedError`, `InsufficientMarginError`, `CircuitOpenError` |

## Position Sizers

Three implementations, selected via `config.risk.sizing_algorithm`:

| Sizer | Algorithm | Details |
|-------|-----------|---------|
| **KellySizer** (default) | Half-Kelly | Linear blend FixedFractional → Half-Kelly across `kelly_transition_start`→`kelly_transition_end` trades (pure FixedFractional below, pure Kelly at/after). Any Kelly guard (zero averages / negative fraction) degrades to FixedFractional. Formula: `f* = (W/A - Q/B) * 0.5` |
| **FixedFractionalSizer** | Fixed fraction | `size = (equity * risk_per_trade_pct * size_multiplier) / (entry - stop)` |
| **VolatilityAdjustedSizer** | Target volatility | Base from FixedFractional, scaled by `target_vol / realized_vol`, clamped to [0.5, 2.0]. Optional regime scaling. |

**Critical fix (Fix 24)**: All three sizers now use `config.portfolio.initial_cash` as the capital base, not `account.equity` or `account.balance`. This decouples sizing from trade-sequence path-dependence.

**Live deployment caveat**: The fixed capital approach is correct for backtest comparability but must be revisited before Phase 4 live deployment — a live account should size relative to real account growth.

## Stop Calculators

| Calculator | Method | Details |
|------------|--------|---------|
| **ATRStopCalculator** (default) | ATR(14) × multiplier | `stop = entry ± atr * atr_multiplier`, `tp = entry ± atr * multiplier * min_reward_risk_ratio` |
| **FixedPctStopCalculator** | Fixed percentage | `stop = entry * (1 ± stop_pct)` |
| **TrailingStopCalculator** | ATR-based trailing | Identical to ATR for initial levels, also sets `trailing_distance` |

All calculators support partial take-profit (`config.risk.partial_take_profit_fraction`), minimum stop distance clamping, and ATR floor protection.

## Three-Method API

```python
decision  = await risk.evaluate(signal, account, stops)
size      = await risk.size_position(signal, account, decision)
stops     = await risk.compute_stops(signal, bars)
```

`evaluate()` must be called first. `size_position()` and `compute_stops()` are only called when `decision.approved == True`.

## Exception Safety

The risk layer **never propagates exceptions**. All errors are caught, logged, and converted to safe defaults:
- `evaluate()` returns `RiskDecision(approved=False, reason="Risk evaluation internal error")`
- `size_position()` returns `Decimal("0")`
- `compute_stops()` returns 2% default stop

## PortfolioTracker

Located in `portfolio/tracker.py` — tracks:
- `_cash`: available cash balance
- `_positions`: dict of open positions (symbol → Position)
- `_realized_pnl`: accumulated realized P&L
- `_r_history`: R-multiple history for Kelly sizing
- `_closed_trades`: per-symbol trade records with attribution
- `_trailing_watermarks`: per-symbol trailing stop high-water marks
- SHORT position handling with correct cash flow direction and equity valuation (Fix 25)

## Known Issues

- Live deployment must revisit compounding behavior (currently fixed-capital sizing)
- Trailing stops and partial take-profit not yet verified in full e2e tests
