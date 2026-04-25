# ml/serving/

Online inference for live and paper trading.

| File | Contents |
|------|----------|
| `predictor.py` | `MLPredictor` — calls regime model + signal filter, returns `MLPrediction` |
| `cache.py` | Prediction cache keyed by `feature_hash` — avoids redundant inference |

## Performance
Inference must complete within `config.ml.max_inference_ms` (default: 50ms).
Cache TTL: one bar period. Stale predictions raise `MLInferenceError`.
