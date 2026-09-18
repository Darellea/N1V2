"""Shared primitive dataclasses for the N1V2 cryptocurrency trading framework.

This module defines the canonical set of frozen dataclasses used across all
layer boundaries.  It has a single internal dependency on
`infrastructure.enums` and must remain importable in isolation.

Exported types:
    - OHLCV
    - SignalContext
    - RiskDecision
    - StopLevels
    - AccountSnapshot
    - ExecutionReport
    - MLPrediction
    - SizingStats
    - CircuitBreakerProjection
    - PortfolioDecisionState
    - BarIndex (semantic time type; market-time bar index)
    - MarketTime (semantic time type; market-time instant)
    - WallClockTime (semantic time type; run/exchange wall-clock)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Literal, NewType

from infrastructure.enums import RegimeLabel, Timeframe, TradingMode


# ---------------------------------------------------------------------------
# Semantic time types (R6 — zero-runtime-cost typing, no behavioral change)
# ---------------------------------------------------------------------------
# These ``NewType`` aliases encode — *at the type level only* — which of
# several conceptually distinct "time" concepts a field carries.  ``NewType``
# construction is a runtime no-op: wrapping a value in ``BarIndex(...)`` /
# ``WallClockTime(...)`` changes no runtime value, serialization, or
# arithmetic.  Their entire value is documentation gatekeeping: ``mypy
# --strict`` and a human reader can no longer mistake one concept for another
# from a field's type signature alone.
#
# Concrete motivating defect: commit ``ad0499f`` shipped a real bug in which
# ``Position.entry_bar_index`` recorded the *fill* bar instead of the *signal*
# bar — a market-time bar index conflated across two distinct moments of the
# simulation.  Giving the market-time bar index its own nominal type
# (``BarIndex``, distinct from every ``datetime``-based concept) is exactly
# the guarantee that mistake needed.
#
# The four concepts (see the phase-R0 architecture map §3.3/§8.1):
#
#   - ``BarIndex``      — a position in the *market's* bar sequence
#                         (per-symbol/per-timeframe).  An ``int``, NEVER a
#                         wall-clock reading.  ``Position.entry_bar_index``.
#   - ``MarketTime``    — a moment *in market time* (a bar's own timestamp).
#                         ``TradingSignal.bar_timestamp``.
#   - ``WallClockTime`` — a reading of the *run's own clock* at processing
#                         time, or an execution/fill moment sourced from the
#                         exchange.  NOT valid for market-time ordering or
#                         retroactive temporal analysis of the simulation.
#                         ``Position.opened_at``, closed-trade ``close_time``,
#                         ``ExecutionReport.timestamp``, and (R6 round 2)
#                         ``TradingSignal.created_at`` /
#                         ``AccountSnapshot.timestamp`` — both were traced to
#                         carry real processing-time values (``datetime.now``
#                         even in BACKTEST), not market time, despite early
#                         assumptions they might be market-time fields.
BarIndex = NewType("BarIndex", int)
MarketTime = NewType("MarketTime", datetime)
WallClockTime = NewType("WallClockTime", datetime)


@dataclass(frozen=True)
class OHLCV:
    """A single candlestick / bar."""

    symbol: str
    timeframe: Timeframe
    timestamp: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ValueError("OHLCV.symbol must be non-empty")
        if self.timestamp.tzinfo is None:
            raise ValueError("OHLCV.timestamp must be timezone-aware (UTC)")
        if self.open <= 0:
            raise ValueError("OHLCV.open must be > 0")
        if self.high <= 0:
            raise ValueError("OHLCV.high must be > 0")
        if self.low <= 0:
            raise ValueError("OHLCV.low must be > 0")
        if self.close <= 0:
            raise ValueError("OHLCV.close must be > 0")
        if self.volume < 0:
            raise ValueError("OHLCV.volume must be >= 0")
        if self.high < self.low:
            raise ValueError("OHLCV.high must be >= low")
        if self.high < self.open:
            raise ValueError("OHLCV.high must be >= open")
        if self.high < self.close:
            raise ValueError("OHLCV.high must be >= close")
        if self.low > self.open:
            raise ValueError("OHLCV.low must be <= open")
        if self.low > self.close:
            raise ValueError("OHLCV.low must be <= close")


@dataclass(frozen=True)
class AccountSnapshot:
    """Point-in-time account state."""

    balance: Decimal
    equity: Decimal
    used_margin: Decimal
    free_margin: Decimal
    timestamp: WallClockTime
    win_count: int = 0
    loss_count: int = 0
    avg_win: Decimal = Decimal("0")   # mean positive R-multiple
    avg_loss: Decimal = Decimal("0")  # mean negative R-multiple (absolute value)
    expectancy: Decimal = Decimal("0")
    open_position_count: int = 0
    exposure_by_symbol: dict[str, Decimal] = field(default_factory=dict)
    total_exposure_pct: Decimal = Decimal("0")

    def __post_init__(self) -> None:
        if self.timestamp.tzinfo is None:
            raise ValueError("AccountSnapshot.timestamp must be timezone-aware (UTC)")

    def computed_win_rate(self) -> Decimal:
        total = self.win_count + self.loss_count
        if total == 0:
            return Decimal("0")
        return Decimal(self.win_count) / Decimal(total)


@dataclass(frozen=True)
class SizingStats:
    """Derived position-sizing inputs over the R-history accumulators.

    ``scope``/``symbol`` distinguish the two views the tracker exposes:
    pooled stats across all closed trades, or the per-symbol view consumed
    by per-symbol Kelly sizing (one symbol's trades must not infect another
    symbol's fraction).
    """

    scope: Literal["pooled", "per_symbol"]
    symbol: str | None  # set iff scope == "per_symbol"
    win_count: int
    loss_count: int
    avg_win: Decimal  # mean positive R
    avg_loss: Decimal  # mean |non-positive R|
    expectancy: Decimal


@dataclass(frozen=True)
class CircuitBreakerProjection:
    """Read-only point-in-time view of the four write-shared CB fields.

    Produced by ``CircuitBreaker.projection()`` under the breaker's lock;
    consumers receive an immutable value and never need to lock.
    """

    peak_equity: Decimal | None
    consecutive_losses: int
    daily_loss_usdt: Decimal
    last_reset_date: datetime | None  # UTC-aware when set


@dataclass(frozen=True)
class PortfolioDecisionState:
    """Immutable decision-surface snapshot (R3 ``PortfolioDecisionState`` contract).

    Values are produced at defined decision points by the owning components
    (tracker for ledger fields, circuit breaker for the projection) and are
    never mutated after construction.  See
    ``docs/n1v2_r3_portfolio_decision_state_proposal.md`` §3.1/§3.3.
    """

    account: AccountSnapshot
    peak_equity: Decimal  # tracker all-time peak
    sizing_pooled: SizingStats
    total_fees_paid: Decimal
    breaker: CircuitBreakerProjection
    as_of: datetime  # UTC-aware provenance (bar time in BACKTEST, wall clock otherwise)


@dataclass(frozen=True)
class SignalContext:
    """Immutable context passed to strategy signal generation."""

    bars: tuple[OHLCV, ...]
    account: AccountSnapshot
    regime: RegimeLabel
    ml_prediction: MLPrediction
    correlation_id: str

    def __post_init__(self) -> None:
        if not self.bars:
            raise ValueError("SignalContext.bars must be non-empty")


@dataclass(frozen=True)
class CircuitBreakerResult:
    """Structured result from CircuitBreaker.check().

    Replaces the previous (bool, str) tuple to allow graduated
    size reduction without breaking existing callers.
    """
    tripped: bool
    reason: str
    size_multiplier: Decimal  # 1.0=normal, 0.5=reduced, 0.25=defensive, 0.0=paused

    def __post_init__(self) -> None:
        valid = {Decimal("0"), Decimal("0.25"), Decimal("0.5"), Decimal("1.0")}
        if self.size_multiplier not in valid:
            raise ValueError(
                f"CircuitBreakerResult.size_multiplier must be one of "
                f"{valid}, got {self.size_multiplier}"
            )


@dataclass(frozen=True)
class RiskDecision:
    """Outcome of risk-layer evaluation."""

    approved: bool
    reason: str
    max_position_size: Decimal
    risk_score: float
    reward_risk_ratio: Decimal = Decimal("0")
    size_multiplier: Decimal = Decimal("1.0")

    def __post_init__(self) -> None:
        if not (0.0 <= self.risk_score <= 1.0):
            raise ValueError("RiskDecision.risk_score must be in [0.0, 1.0]")


@dataclass(frozen=True)
class RejectionAttribution:
    """OQ-4 instrumentation: one risk-gate rejection with order context.

    Purely additive diagnostic record — never feeds a trading decision.
    ``tied`` marks whether this signal's confidence exactly tied with
    another signal evaluated in the same tick (see
    ``strategy.signals.combiner.tied_signal_keys``).
    """

    reason: str
    symbol: str
    strategy_id: str
    tied: bool


@dataclass(frozen=True)
class StopLevels:
    """Stop-loss and take-profit prices computed by the risk layer."""

    stop_loss: Decimal
    take_profit: Decimal
    trailing_stop: Decimal | None = None
    partial_take_profit: Decimal | None = None

    def __post_init__(self) -> None:
        if self.stop_loss <= Decimal("0"):
            raise ValueError("StopLevels.stop_loss must be > 0")
        if self.take_profit <= Decimal("0"):
            raise ValueError("StopLevels.take_profit must be > 0")
        if self.partial_take_profit is not None:
            lo = min(self.stop_loss, self.take_profit)
            hi = max(self.stop_loss, self.take_profit)
            if not (lo < self.partial_take_profit < hi):
                raise ValueError(
                    f"partial_take_profit {self.partial_take_profit} must lie strictly "
                    f"between stop_loss {self.stop_loss} and take_profit {self.take_profit}"
                )


@dataclass(frozen=True)
class ExecutionReport:
    """Immutable record of a filled or partially-filled order."""

    order_id: str
    signal_idempotency_key: str
    symbol: str
    side: str
    filled_quantity: Decimal
    filled_price: Decimal
    fee: Decimal
    timestamp: WallClockTime
    mode: TradingMode
    status: str = "FILLED"

    def __post_init__(self) -> None:
        if self.timestamp.tzinfo is None:
            raise ValueError("ExecutionReport.timestamp must be timezone-aware (UTC)")


@dataclass(frozen=True)
class MLPrediction:
    """Machine-learning inference result embedded in TradingSignal metadata."""

    direction: int
    confidence: float
    regime: str
    model_version: str
    feature_hash: str

    def __post_init__(self) -> None:
        if self.direction not in {-1, 0, 1}:
            raise ValueError("MLPrediction.direction must be -1, 0, or 1")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("MLPrediction.confidence must be in [0.0, 1.0]")
        valid_regimes = {member.value for member in RegimeLabel}
        if self.regime not in valid_regimes:
            raise ValueError(
                f"MLPrediction.regime must be a valid RegimeLabel, got {self.regime!r}"
            )

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> MLPrediction:  # noqa: ANN401 — dict values are JSON-deserialized
        """Build an ``MLPrediction`` from a JSON-safe dictionary.

        Validates required keys, direction, confidence, and regime.

        Raises:
            ValueError: On missing keys, invalid direction, confidence, or regime.
        """
        required = {"direction", "confidence", "regime", "model_version", "feature_hash"}
        missing = required - set(data.keys())
        if missing:
            raise ValueError(f"MLPrediction.from_dict missing keys: {sorted(missing)}")

        direction = data["direction"]
        if not isinstance(direction, int) or direction not in {-1, 0, 1}:
            raise ValueError(
                f"MLPrediction.from_dict: direction must be -1, 0, or 1, got {direction!r}"
            )

        confidence_raw = data["confidence"]
        if isinstance(confidence_raw, Decimal):
            confidence = float(confidence_raw)
        elif isinstance(confidence_raw, (int, float)):
            confidence = float(confidence_raw)
        else:
            raise ValueError(
                f"MLPrediction.from_dict: confidence must be numeric, got {type(confidence_raw).__name__}"
            )
        if not (0.0 <= confidence <= 1.0):
            raise ValueError(
                f"MLPrediction.from_dict: confidence must be in [0.0, 1.0], got {confidence}"
            )

        regime = str(data["regime"])
        valid_regimes = {member.value for member in RegimeLabel}
        if regime not in valid_regimes:
            raise ValueError(
                f"MLPrediction.from_dict: regime must be a valid RegimeLabel value, got {regime!r}"
            )

        return cls(
            direction=direction,
            confidence=confidence,
            regime=regime,
            model_version=str(data["model_version"]),
            feature_hash=str(data["feature_hash"]),
        )

    def to_dict(self) -> dict[str, str | int | float]:
        """Return a JSON-safe dictionary representation."""
        return {
            "direction": self.direction,
            "confidence": self.confidence,
            "regime": self.regime,
            "model_version": self.model_version,
            "feature_hash": self.feature_hash,
        }
