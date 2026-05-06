# ml/models/

Trained model wrappers. Each file wraps one model type.

| File | Model | Protocol |
|------|-------|----------|
| `regime.py` | Regime classifier (XGBoost / sklearn) | `RegimeDetector` |
| `signal_filter.py` | Signal confidence scorer | `SignalFilterProtocol` |

Models loaded from disk at `BotEngine.initialize()`. Artifacts stored outside repo. Never commit model binaries.
