# backtest/

Bar-by-bar replay engine for strategy evaluation on historical data.

## Allowed imports
All layers (backtest is a consumer, not a core layer).

## Files

| File | Purpose |
|------|---------|
| `engine.py` | `BacktestEngine`: bar-by-bar replay; wires all 4 layers together |
| `metrics.py` | `compute_metrics()`: Sharpe, max drawdown, profit factor, win rate |
| `regime_report.py` | Per-regime metric breakdown using `MarketRegimeDetector` |

## Reproducibility contract

- Bar timestamps are always derived from the historical dataset index.
- Simulated fill timestamps = `bar_timestamp + config.simulated_latency_ms`.
- No randomness unless explicitly seeded via `config.backtest.random_seed`.
- Results are deterministic given the same data, config, and strategy parameters.
