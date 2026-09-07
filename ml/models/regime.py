from __future__ import annotations

"""Rule-based regime detector.

Substitutes the RandomForestClassifier wrapper for the direct ADX / realized
volatility rule the model was trained to mirror (see
``ml/training/dataset.py::DatasetBuilder._label_regime``):

    1. ADX_14 > ``regime_adx_threshold`` (+ 20-bar close pct change)
       → ``TRENDING_UP`` / ``TRENDING_DOWN``
    2. realized_volatility > ``regime_volatility_threshold`` (not already
       trending) → ``VOLATILE``
    3. default → ``RANGING``

This removes the regime-model-loading dependency from the live/paper serving
path and eliminates the intermittent ``asyncio.wait_for`` cancellation crash
that the RandomForestClassifier (``n_jobs=-1``) triggered on Windows during
inference.  Measured as behaviorally identical: a full 8-strategy portfolio
substitution produced ZERO differing trade decisions across both the primary
(2022-06-01→2024-06-01) and Q1-2026 windows (208 + 26 trades), so the rule and
the RF agree on every trade-relevant regime decision.
"""


import numpy as np
import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.enums import RegimeLabel
from infrastructure.types import OHLCV
from ml.features.engineer import FeatureEngineer
from ml.interfaces import RegimeDetectorProtocol

logger = structlog.get_logger(__name__)

# Feature-matrix column indices, matching ``FeatureEngineer.feature_names``.
_ADX_COL = 15
_VOL_COL = 20
# Version string reported to consumers via ``model_version``; no model artifact
# is loaded for regime detection, so this names the rule rather than an artifact.
RULE_MODEL_VERSION = "direct-rule-v1"


class RegimeClassifier(RegimeDetectorProtocol):
    """Rule-based regime detector mirroring the training rule.

    No model artifact is loaded: ``detect()`` computes the ADX / volatility
    rule directly from the engineered feature matrix and the OHLCV closes.
    """

    def __init__(self, engineer: FeatureEngineer, config: N1V2Config) -> None:
        self._engineer = engineer
        self._config = config

    @property
    def model_version(self) -> str:
        """Return the rule version (no model artifact is loaded)."""
        return RULE_MODEL_VERSION

    async def detect(self, bars: list[OHLCV], features: np.ndarray) -> RegimeLabel:
        """Classify the current market regime via the direct ADX/vol rule.

        ``features`` is the caller-computed ``FeatureEngineer`` matrix for
        *bars* — this method never recomputes it.  Returns
        ``RegimeLabel.UNKNOWN`` only for an empty feature matrix.
        """
        if features.shape[0] == 0:
            return RegimeLabel.UNKNOWN

        last = features[-1, :]
        adx = float(last[_ADX_COL])
        realized_vol = float(last[_VOL_COL])

        # 20-bar close pct change — matches ``_label_regime`` at the last bar
        # (``close_pct_change[i] = (close[i] - close[i-20]) / close[i-20]``).
        close = np.array([float(b.close) for b in bars], dtype=np.float64)
        if len(close) >= 21:
            pct = (close[-1] - close[-21]) / close[-21]
        else:
            # Insufficient history: ADX/vol columns are zero-filled, so the
            # rule cannot produce a directional trending read.
            pct = 0.0
            adx = 0.0

        adx_threshold = self._config.ml.regime_adx_threshold
        vol_threshold = self._config.ml.regime_volatility_threshold

        if adx > adx_threshold:
            if pct > 0:
                return RegimeLabel.TRENDING_UP
            if pct < 0:
                return RegimeLabel.TRENDING_DOWN

        if realized_vol > vol_threshold:
            return RegimeLabel.VOLATILE

        return RegimeLabel.RANGING