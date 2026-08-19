# backtest/

Bar-by-bar replay engine for strategy evaluation on historical data.

## Allowed Imports

All layers — backtest is a consumer, not a core layer.

## Architecture

```
BacktestEngine.run(start, end)
  └── BotEngine.start() in BACKTEST mode
      └── BacktestSimulator.run(symbols, timeframes, start, end)
          └── iterates bars → EventBus.publish(NewBarEvent)
              └── BotEngine._live_paper_loop() processes bar through full pipeline
                  └── PortfolioTracker.snapshot() → AccountSnapshot per bar
  └── BacktestReportGenerator.generate(result)
      └── computes equity + risk-normalized metrics
      └── writes CSV, JSON, HTML output files
```

## Key Files

| File | Purpose |
|------|---------|
| `engine.py` | `BacktestEngine` — orchestrates BotEngine startup, simulator run, report generation |
| `simulator.py` | `BacktestSimulator` — iterates historical bars in ascending time, emits `NewBarEvent` on event bus, captures `AccountSnapshot` per bar |
| `report.py` | `BacktestReport` (frozen dataclass) + `BacktestReportGenerator` — computes all metrics, writes CSV/JSON/HTML |
| `metrics.py` | Aggregation helpers (currently empty — metrics live in `report.py`) |
| `regime_report.py` | Per-regime metric breakdown using `MarketRegimeDetector` |

## BacktestReport Metrics

### Equity-Curve Metrics
| Metric | Source | Description |
|--------|--------|-------------|
| `total_return_pct` | Decimal | Total return as % of starting equity |
| `max_drawdown_pct` | Decimal | Maximum peak-to-trough drawdown |
| `sharpe_ratio` | Decimal | Annualized Sharpe (float internals, crypto 365-day convention) |
| `sortino_ratio` | Decimal | Annualized Sortino (downside deviation only) |

### R-Multiple Metrics
| Metric | Source | Description |
|--------|--------|-------------|
| `win_rate` | Decimal | Fraction of closed trades with positive R |
| `avg_win_r` | Decimal | Mean winning trade in R-multiples |
| `avg_loss_r` | Decimal | Mean losing trade in R-multiples |
| `profit_factor` | Decimal | Gross profit / gross loss |
| `expectancy` | Decimal | Expected value per trade in R |

## Output Files

Each backtest run produces timestamped files in `reports/`:
- **CSV**: bar_index, equity, drawdown_pct per bar
- **JSON**: full report with snapshots, per-symbol breakdown, per-strategy breakdown, closed trades
- **HTML**: inline-CSS summary dashboard with equity curve table, per-symbol and per-strategy breakdowns

## Trade Attribution

Closed trades are serialized with:
- **Per-strategy tracking**: `strategy_id` field on every closed trade record
- **Reason tags**: `stop_loss`, `take_profit`, `signal_replacement`, `backtest_end`
- **Per-strategy breakdown**: `BacktestReportGenerator._compute_per_strategy_stats()` seeds from enabled strategies so zero-trade strategies appear

## Key Fixes Applied

| Fix | Description |
|-----|-------------|
| Cross-symbol contamination | Feature cache key includes symbol component; bars processed per-symbol |
| Time-synchronization | All symbols at same bar timestamp processed together |
| Paper-mode exit evaluation | Stop-loss/take-profit evaluated on every bar update |
| Position sizing | All three sizers use fixed `portfolio.initial_cash` (not `account.equity`) |
| SHORT position handling | Cash flow direction and equity valuation corrected |

## Determinism

Backtest runs should produce byte-identical `closed_trades` given identical inputs:
- Bar timestamps derived from dataset index, never wall clock
- Simulated fill timestamps = `bar_timestamp + config.simulated_latency_ms`
- No randomness unless explicitly seeded via `config.backtest.random_seed`

**Caveat**: Determinism has not been verified on the full 2-year range (2022-06-01 to 2024-06-01). Run on smaller date ranges only.

## Running

```bash
python main.py --mode backtest                                    # default dates from config
python main.py --mode backtest --start 2023-01-01 --end 2024-01-01  # custom date range
```

## Known Issues

- Do not trust a single backtest run as definitive — cross-validation via walk-forward is required
- Sizing uses fixed `portfolio.initial_cash` — revisit before Phase 4 live deployment
- Signal-replacement fee/slippage asymmetry not addressed in backtest
