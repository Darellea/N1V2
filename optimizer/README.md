# optimizer/

Strategy parameter optimization and walk-forward validation.

## Allowed imports
- `infrastructure/`, `backtest/` (runs backtests as objective function)

## Files

| File | Purpose |
|------|---------|
| `base.py` | `BaseOptimizer` ABC |
| `genetic.py` | Genetic algorithm optimizer (uses DEAP) |
| `wfo.py` | Walk-forward optimizer; prevents in-sample overfitting |

## Usage

Optimizers take a strategy class and parameter search space, run backtests as the
objective function, and return the best parameter set. All runs are logged with
timestamps and parameter hashes for reproducibility.
