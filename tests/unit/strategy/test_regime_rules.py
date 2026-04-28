from __future__ import annotations

import pytest

from infrastructure.enums import RegimeLabel
from infrastructure.exceptions import StrategyError
from strategy.regime.rules import RegimeRule, RegimeRuleClassifier
from tests.factories import OHLCVFactory


class TestRegimeRule:
    def test_with_matching_condition_returns_correct_label(self) -> None:
        rule = RegimeRule(
            label=RegimeLabel.TRENDING_UP,
            condition=lambda bars: len(bars) > 0,
            priority=10,
        )
        bars = OHLCVFactory.build_sequence(n=5)
        assert rule.condition(bars) is True
        assert rule.label == RegimeLabel.TRENDING_UP

    def test_higher_priority_rule_evaluated_first(self) -> None:
        results: list[str] = []

        def rule_a(_: object) -> bool:
            results.append("a")
            return True

        def rule_b(_: object) -> bool:
            results.append("b")
            return True

        classifier = RegimeRuleClassifier([
            RegimeRule(label=RegimeLabel.VOLATILE, condition=rule_a, priority=5),
            RegimeRule(label=RegimeLabel.RANGING, condition=rule_b, priority=1),
        ])
        bars = OHLCVFactory.build_sequence(n=5)
        label = classifier.classify(bars)
        assert label == RegimeLabel.VOLATILE
        assert results == ["a"]  # only first (higher priority) evaluated

    def test_no_matching_rule_returns_unknown(self) -> None:
        classifier = RegimeRuleClassifier([
            RegimeRule(
                label=RegimeLabel.TRENDING_UP,
                condition=lambda bars: False,
                priority=1,
            ),
        ])
        bars = OHLCVFactory.build_sequence(n=5)
        label = classifier.classify(bars)
        assert label == RegimeLabel.UNKNOWN

    def test_failing_rule_is_skipped_classification_continues(self) -> None:
        classifier = RegimeRuleClassifier([
            RegimeRule(
                label=RegimeLabel.VOLATILE,
                condition=lambda bars: 1 / 0,  # raises ZeroDivisionError
                priority=10,
            ),
            RegimeRule(
                label=RegimeLabel.RANGING,
                condition=lambda bars: True,
                priority=5,
            ),
        ])
        bars = OHLCVFactory.build_sequence(n=5)
        label = classifier.classify(bars)
        assert label == RegimeLabel.RANGING


class TestRegimeRuleClassifier:
    def test_empty_rules_raises(self) -> None:
        with pytest.raises(StrategyError, match="at least one rule"):
            RegimeRuleClassifier([])