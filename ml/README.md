# ml/

**Peer layer — sits alongside the 4-layer stack, not inside any layer.**

The `ml` module owns model training, feature engineering, inference, and model
lifecycle management (drift detection, monitoring). It is a supporting concern
that feeds into `strategy/` and `risk/` but must remain decoupled from them.

## Imports

- **Allowed:** `infrastructure/`, `data/`
- **Forbidden:** `strategy/`, `risk/`, `execution/`

## Files

| File | Purpose |
|------|---------|
| `features.py` | Feature extraction and transformation pipelines |
| `model_loader.py` | Load persisted models from disk or registry |
| `trainer.py` | Training orchestration and experiment tracking |
| `drift_detector.py` | Detect data and concept drift in production |
| `model_monitor.py` | Model performance and latency monitoring |
| `inference.py` | Real-time and batch inference entrypoints |
| `pipeline.py` | End-to-end ML pipeline composition |
