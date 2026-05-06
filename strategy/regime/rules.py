from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import structlog

from infrastructure.enums import RegimeLabel
from infrastructure.exceptions import StrategyError
from infrastructure.types import OHLCV

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class RegimeRule:
    """A single rule that evaluates a condition against a bar window."""

    label: RegimeLabel
    condition: Callable[[list[OHLCV]], bool] = field(repr=False)
    priority: int

    def __post_init__(self) -> None:
        if not self.label:
            raise StrategyError("RegimeRule.label must be set")
        if not callable(self.condition):
            raise StrategyError("RegimeRule.condition must be callable")


class RegimeRuleClassifier:
    """Evaluates a collection of :class:`RegimeRule` instances in
    descending-priority order.

    Returns the label of the first rule whose condition matches, or
    ``RegimeLabel.UNKNOWN`` if no rule matches.
    """

    def __init__(self, rules: list[RegimeRule]) -> None:
        if not rules:
            raise StrategyError("RegimeRuleClassifier requires at least one rule")

        # Sort once at construction time — descending priority
        self._rules = sorted(rules, key=lambda r: r.priority, reverse=True)

    def classify(self, bars: list[OHLCV]) -> RegimeLabel:
        """Evaluate rules in priority order against *bars*.

        Returns the label of the first matching rule, or
        ``RegimeLabel.UNKNOWN`` if none match.
        """
        for rule in self._rules:
            try:
                if rule.condition(bars):
                    return rule.label
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "regime_rule_failed",
                    rule_label=rule.label.value,
                    rule_priority=rule.priority,
                    error=str(exc),
                )
                continue

        return RegimeLabel.UNKNOWN