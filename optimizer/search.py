from __future__ import annotations

import itertools
from dataclasses import dataclass
from decimal import Decimal

from infrastructure.exceptions import OptimizerError


@dataclass(frozen=True)
class ParameterRange:
    name: str
    min_value: Decimal
    max_value: Decimal
    step: Decimal

    def __post_init__(self) -> None:
        if self.step <= Decimal("0"):
            raise OptimizerError(
                f"ParameterRange.step must be > 0, got {self.step}",
                retryable=False,
            )
        if self.min_value > self.max_value:
            raise OptimizerError(
                f"ParameterRange.min_value ({self.min_value}) must be <= "
                f"max_value ({self.max_value})",
                retryable=False,
            )

    def values(self) -> list[Decimal]:
        result: list[Decimal] = []
        current = self.min_value
        while current <= self.max_value:
            result.append(current)
            current += self.step
        return result


@dataclass(frozen=True)
class CategoricalParameter:
    name: str
    choices: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.choices:
            raise OptimizerError(
                f"CategoricalParameter '{self.name}' must have at least one choice",
                retryable=False,
            )


@dataclass
class SearchSpace:
    _ranges: list[ParameterRange] | None = None
    _categoricals: list[CategoricalParameter] | None = None

    def __post_init__(self) -> None:
        if self._ranges is None:
            object.__setattr__(self, "_ranges", [])
        if self._categoricals is None:
            object.__setattr__(self, "_categoricals", [])

    def add_range(self, param: ParameterRange) -> SearchSpace:
        self._ranges.append(param)
        return self

    def add_categorical(self, param: CategoricalParameter) -> SearchSpace:
        self._categoricals.append(param)
        return self

    def size(self) -> int:
        if not self._ranges and not self._categoricals:
            return 0
        total = 1
        for r in self._ranges:
            total *= len(r.values())
        for c in self._categoricals:
            total *= len(c.choices)
        return total

    def combinations(self) -> list[dict[str, Decimal | str]]:
        if not self._ranges and not self._categoricals:
            raise OptimizerError(
                "SearchSpace has no parameters — cannot generate combinations",
                retryable=False,
            )

        lists: list[list[tuple[str, Decimal | str]]] = []
        for r in self._ranges:
            lists.append([(r.name, v) for v in r.values()])
        for c in self._categoricals:
            lists.append([(c.name, v) for v in c.choices])

        result: list[dict[str, Decimal | str]] = []
        for combo in itertools.product(*lists):
            result.append(dict(combo))
        return result