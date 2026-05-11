from __future__ import annotations

from decimal import Decimal

import pytest

from infrastructure.exceptions import OptimizerError
from optimizer.search import CategoricalParameter, ParameterRange, SearchSpace


# ---------------------------------------------------------------------------
# ParameterRange
# ---------------------------------------------------------------------------


class TestParameterRangeValidation:
    def test_frozen_dataclass(self) -> None:
        pr = ParameterRange("test", Decimal("0"), Decimal("10"), Decimal("1"))
        with pytest.raises(AttributeError):
            pr.name = "changed"  # type: ignore[misc]

    def test_step_must_be_positive(self) -> None:
        with pytest.raises(OptimizerError, match="step must be > 0"):
            ParameterRange("test", Decimal("0"), Decimal("10"), Decimal("0"))

    def test_step_negative_raises(self) -> None:
        with pytest.raises(OptimizerError, match="step must be > 0"):
            ParameterRange("test", Decimal("0"), Decimal("10"), Decimal("-1"))

    def test_min_less_than_or_equal_max(self) -> None:
        with pytest.raises(OptimizerError, match="min_value.*must be <=.*max_value"):
            ParameterRange("test", Decimal("10"), Decimal("5"), Decimal("1"))

    def test_min_equal_max_is_valid(self) -> None:
        pr = ParameterRange("test", Decimal("5"), Decimal("5"), Decimal("1"))
        assert pr.values() == [Decimal("5")]


class TestParameterRangeValues:
    def test_simple_range(self) -> None:
        pr = ParameterRange("risk.risk_per_trade_pct", Decimal("0.01"), Decimal("0.03"), Decimal("0.01"))
        assert pr.values() == [Decimal("0.01"), Decimal("0.02"), Decimal("0.03")]

    def test_range_with_one_value(self) -> None:
        pr = ParameterRange("test", Decimal("5"), Decimal("5"), Decimal("1"))
        assert pr.values() == [Decimal("5")]

    def test_range_with_large_step(self) -> None:
        pr = ParameterRange("test", Decimal("0"), Decimal("10"), Decimal("5"))
        assert pr.values() == [Decimal("0"), Decimal("5"), Decimal("10")]

    def test_range_step_does_not_align(self) -> None:
        """When step does not evenly divide, values() includes only up to max."""
        pr = ParameterRange("test", Decimal("0"), Decimal("10"), Decimal("3"))
        assert pr.values() == [Decimal("0"), Decimal("3"), Decimal("6"), Decimal("9")]


# ---------------------------------------------------------------------------
# CategoricalParameter
# ---------------------------------------------------------------------------


class TestCategoricalParameterValidation:
    def test_frozen_dataclass(self) -> None:
        cp = CategoricalParameter("strategy", ("ema", "rsi"))
        with pytest.raises(AttributeError):
            cp.name = "changed"  # type: ignore[misc]

    def test_empty_choices_raises(self) -> None:
        with pytest.raises(OptimizerError, match="must have at least one choice"):
            CategoricalParameter("strategy", ())

    def test_single_choice_is_valid(self) -> None:
        cp = CategoricalParameter("strategy", ("ema",))
        assert cp.choices == ("ema",)


# ---------------------------------------------------------------------------
# SearchSpace
# ---------------------------------------------------------------------------


class TestSearchSpaceEmpty:
    def test_default_empty(self) -> None:
        ss = SearchSpace()
        assert ss.size() == 0

    def test_empty_combinations_raises(self) -> None:
        ss = SearchSpace()
        with pytest.raises(OptimizerError, match="has no parameters"):
            ss.combinations()

    def test_explicit_none_fields(self) -> None:
        ss = SearchSpace(_ranges=None, _categoricals=None)
        assert ss.size() == 0
        with pytest.raises(OptimizerError, match="has no parameters"):
            ss.combinations()


class TestSearchSpaceWithRanges:
    def test_add_range_returns_self(self) -> None:
        ss = SearchSpace()
        pr = ParameterRange("test", Decimal("0"), Decimal("1"), Decimal("1"))
        result = ss.add_range(pr)
        assert result is ss

    def test_single_range_size(self) -> None:
        ss = SearchSpace()
        pr = ParameterRange("risk.risk_per_trade_pct", Decimal("0.01"), Decimal("0.03"), Decimal("0.01"))
        ss.add_range(pr)
        assert ss.size() == 3

    def test_multiple_ranges_size(self) -> None:
        ss = SearchSpace()
        ss.add_range(ParameterRange("a", Decimal("1"), Decimal("3"), Decimal("1")))  # 3 values
        ss.add_range(ParameterRange("b", Decimal("0"), Decimal("1"), Decimal("1")))  # 2 values
        assert ss.size() == 6

    def test_single_range_combinations(self) -> None:
        ss = SearchSpace()
        ss.add_range(ParameterRange("p", Decimal("1"), Decimal("3"), Decimal("1")))
        combos = ss.combinations()
        assert len(combos) == 3
        assert combos[0] == {"p": Decimal("1")}
        assert combos[1] == {"p": Decimal("2")}
        assert combos[2] == {"p": Decimal("3")}


class TestSearchSpaceWithCategoricals:
    def test_add_categorical_returns_self(self) -> None:
        ss = SearchSpace()
        cp = CategoricalParameter("strategy", ("ema",))
        result = ss.add_categorical(cp)
        assert result is ss

    def test_single_categorical_size(self) -> None:
        ss = SearchSpace()
        ss.add_categorical(CategoricalParameter("s", ("ema", "rsi", "macd")))
        assert ss.size() == 3

    def test_multiple_categoricals_size(self) -> None:
        ss = SearchSpace()
        ss.add_categorical(CategoricalParameter("s", ("ema", "rsi")))
        ss.add_categorical(CategoricalParameter("t", ("1h", "4h")))
        assert ss.size() == 4

    def test_single_categorical_combinations(self) -> None:
        ss = SearchSpace()
        ss.add_categorical(CategoricalParameter("strategy", ("ema", "rsi")))
        combos = ss.combinations()
        assert len(combos) == 2
        assert combos[0] == {"strategy": "ema"}
        assert combos[1] == {"strategy": "rsi"}


class TestSearchSpaceMixed:
    def test_mixed_size(self) -> None:
        ss = SearchSpace()
        ss.add_range(ParameterRange("p", Decimal("1"), Decimal("2"), Decimal("1")))  # 2
        ss.add_categorical(CategoricalParameter("s", ("a", "b", "c")))  # 3
        assert ss.size() == 6

    def test_mixed_combinations(self) -> None:
        ss = SearchSpace()
        ss.add_range(ParameterRange("p", Decimal("1"), Decimal("2"), Decimal("1")))
        ss.add_categorical(CategoricalParameter("s", ("x", "y")))
        combos = ss.combinations()
        assert len(combos) == 4
        assert {"p": Decimal("1"), "s": "x"} in combos
        assert {"p": Decimal("1"), "s": "y"} in combos
        assert {"p": Decimal("2"), "s": "x"} in combos
        assert {"p": Decimal("2"), "s": "y"} in combos

    def test_combinations_returns_new_dicts(self) -> None:
        """Each call to combinations() should return independent dicts."""
        ss = SearchSpace()
        ss.add_range(ParameterRange("p", Decimal("1"), Decimal("1"), Decimal("1")))
        c1 = ss.combinations()
        c2 = ss.combinations()
        assert c1 == c2
        # Mutating one should not affect the other
        c1[0]["p"] = Decimal("99")  # type: ignore[index]
        assert c2[0]["p"] == Decimal("1")

    def test_combinations_with_range_and_categorical_keys(self) -> None:
        ss = SearchSpace()
        ss.add_range(ParameterRange("risk.risk_per_trade_pct", Decimal("0.01"), Decimal("0.01"), Decimal("0.01")))
        ss.add_categorical(CategoricalParameter("strategy.impl", ("ema", "rsi")))
        combos = ss.combinations()
        assert len(combos) == 2
        for combo in combos:
            assert combo["risk.risk_per_trade_pct"] == Decimal("0.01")
            assert combo["strategy.impl"] in ("ema", "rsi")