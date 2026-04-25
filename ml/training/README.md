# ml/training/

Offline training pipeline. Run manually or via CI — never called during live trading.

| File | Contents |
|------|----------|
| `dataset.py` | Dataset builder from parquet files |
| `trainer.py` | Model training loop, cross-validation |
| `evaluator.py` | Model evaluation metrics (accuracy, F1, Sharpe on signal quality) |
