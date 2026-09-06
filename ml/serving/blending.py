from __future__ import annotations

from decimal import Decimal


def blend_confidence(
    technical_confidence: Decimal,
    ml_confidence: Decimal,
    ml_weight: Decimal,
) -> Decimal:
    """Blend technical and ML confidence into a single clamped confidence.

    Weighted average ``tech * (1 - w) + ml * w``, clamped to ``[0, 1]``.
    Centralized here so all 8 strategy implementations share one definition
    instead of duplicating the expression.
    """
    confidence = (
        technical_confidence * (Decimal("1") - ml_weight)
        + ml_confidence * ml_weight
    )
    return max(Decimal("0.0"), min(confidence, Decimal("1.0")))
