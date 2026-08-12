# scripts/

Utility scripts for data preparation, model training, and analysis.

## Git policy

`scripts/` is gitignored project-wide (`.gitignore`). Scripts are only
committed when their logic matters enough to preserve, via `git add -f` —
typically diagnostic scripts whose computations future sessions must be able
to trust or reproduce (e.g. `diagnostics/label_horizon_sweep.py`,
`diagnostics/regime_veto_run.py`). One-off throwaway scripts stay untracked.
When a committed script's logic is superseded, update the committed file
rather than deleting it, so the history of the computation is retained.

| Script | Purpose |
|--------|---------|
| `build_dataset.py` | Build parquet datasets from raw exchange data |
| `train_models.py` | Train ML models (regime classifier + signal filter) |
| `run_isolated_strategies.py` | Run solo backtests for each strategy independently |
| `sweep_ml_confidence.py` | Sweep ML confidence threshold to find optimal value |
| `smoke_test_paper.py` | Quick smoke test of paper trading mode |
| `count_loc.py` | Count lines of code in the project |
| `tree.py` | Print project directory tree |
