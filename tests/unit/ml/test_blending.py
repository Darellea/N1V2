from __future__ import annotations

from decimal import Decimal

from ml.serving.blending import blend_confidence


class TestBlendConfidence:
    def test_zero_weight_returns_pure_technical(self) -> None:
        result = blend_confidence(
            Decimal("0.6"), Decimal("0.8"), Decimal("0.0"),
        )
        assert result == Decimal("0.6")

    def test_full_weight_returns_pure_ml(self) -> None:
        result = blend_confidence(
            Decimal("0.6"), Decimal("0.8"), Decimal("1.0"),
        )
        assert result == Decimal("0.8")

    def test_default_weight_matches_inline_formula(self) -> None:
        """tech*(1-w)+ml*w with w=0.3, exact Decimal arithmetic."""
        result = blend_confidence(
            Decimal("0.6"), Decimal("0.8"), Decimal("0.3"),
        )
        assert result == Decimal("0.6") * Decimal("0.7") + Decimal("0.8") * Decimal("0.3")

    def test_clamps_above_one(self) -> None:
        result = blend_confidence(
            Decimal("1.0"), Decimal("1.0"), Decimal("0.3"),
        )
        assert result == Decimal("1.0")

    def test_clamps_below_zero(self) -> None:
        result = blend_confidence(
            Decimal("-0.5"), Decimal("0.0"), Decimal("0.0"),
        )
        assert result == Decimal("0.0")

    def test_zero_inputs_yield_zero(self) -> None:
        """Mirrors the per-strategy `confidence == 0 → hold` precondition."""
        result = blend_confidence(
            Decimal("0.0"), Decimal("0.0"), Decimal("0.3"),
        )
        assert result == Decimal("0.0")
