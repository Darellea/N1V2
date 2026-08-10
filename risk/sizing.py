from __future__ import annotations

from abc import ABC, abstractmethod
from decimal import Decimal

from infrastructure.config.models import N1V2Config
from infrastructure.exceptions import RiskCalculationError
from infrastructure.signals import TradingSignal
from infrastructure.types import AccountSnapshot, RiskDecision

logger = __import__("structlog").get_logger()


class BasePositionSizer(ABC):
    """Abstract base for all position-sizing strategies."""

    def __init__(self, config: N1V2Config) -> None:
        self._config = config

    @abstractmethod
    async def calculate(
        self,
        signal: TradingSignal,
        account: AccountSnapshot,
        decision: RiskDecision,
    ) -> Decimal:
        """Compute the position size in base currency."""
        ...


class KellySizer(BasePositionSizer):
    """Half-Kelly position sizer.

    Uses live account statistics (R-multiples from closed trades) once
    enough trades have been observed.  Size is a linear blend between
    ``FixedFractionalSizer`` and pure half-Kelly across the transition
    window: below ``risk.kelly_transition_start`` trades it is pure
    FixedFractional, at/above ``risk.kelly_transition_end`` it is pure
    Kelly, and linearly interpolated between the two.

    Kelly formula (variable win/loss sizes)::

        f* = (W * W_avg - (1-W) * L_avg) / (W_avg * L_avg)

    where:
        W     = win rate
        W_avg = mean winning R-multiple
        L_avg = mean losing R-multiple (absolute value)
    """

    async def calculate(
        self,
        signal: TradingSignal,
        account: AccountSnapshot,
        decision: RiskDecision,
    ) -> Decimal:
        total = account.win_count + account.loss_count
        transition_start = self._config.risk.kelly_transition_start
        transition_end = self._config.risk.kelly_transition_end

        if total <= transition_start:
            weight = Decimal("0")
        elif total >= transition_end:
            weight = Decimal("1")
        else:
            weight = Decimal(total - transition_start) / Decimal(
                transition_end - transition_start,
            )

        fixed_size = await FixedFractionalSizer(self._config).calculate(
            signal, account, decision,
        )
        if weight == Decimal("0"):
            return fixed_size

        kelly_size = await self._kelly_size(signal, account, decision)
        if kelly_size is None:
            # A Kelly fallback guard (zero averages / negative fraction)
            # triggered during the window — degrade this bar to pure
            # FixedFractional.
            return fixed_size
        if weight == Decimal("1"):
            return kelly_size
        return fixed_size * (Decimal("1") - weight) + kelly_size * weight

    async def _kelly_size(
        self,
        signal: TradingSignal,
        account: AccountSnapshot,
        decision: RiskDecision,
    ) -> Decimal | None:
        """Pure half-Kelly size, or ``None`` when a fallback guard triggers.

        Only called with ``win_count + loss_count >= kelly_transition_start``.
        """
        total = account.win_count + account.loss_count
        win_rate = Decimal(account.win_count) / Decimal(total)
        avg_win = account.avg_win    # mean positive R
        avg_loss = account.avg_loss  # mean |negative R|

        # Guard: zero averages — fallback to fixed-fractional sizing
        if avg_win == Decimal("0"):
            logger.warning(
                "kelly_zero_avgwin_fallback",
                win_count=account.win_count,
                loss_count=account.loss_count,
                avg_win=str(avg_win),
            )
            return None
        if avg_loss == Decimal("0"):
            logger.warning(
                "kelly_zero_avgloss_fallback",
                win_count=account.win_count,
                loss_count=account.loss_count,
                avg_loss=str(avg_loss),
            )
            return None

        q = Decimal("1") - win_rate
        # Kelly: f = W/A - (1-W)/B where A=avg_win, B=avg_loss
        # Expanded: (W*B - (1-W)*A) / (A*B)
        raw_fraction = (win_rate * avg_win - q * avg_loss) / (avg_win * avg_loss)
        half_kelly = raw_fraction * Decimal("0.5")

        capped = min(half_kelly, decision.max_position_size)
        position_fraction = max(capped, Decimal("0"))
        if position_fraction == Decimal("0"):
            logger.warning(
                "kelly_negative_fraction_fallback",
                win_count=account.win_count,
                loss_count=account.loss_count,
                avg_win=str(account.avg_win),
                avg_loss=str(account.avg_loss),
                raw_fraction=str(raw_fraction),
                half_kelly=str(half_kelly),
            )
            return None
        if signal.current_price <= Decimal("0"):
            return Decimal("0")

        # Convert Kelly risk-fraction to units via stop_distance (risk-based),
        # matching FixedFractionalSizer.  position_fraction is a fraction of
        # bankroll to put at risk (derived from R-multiple stats), so it must
        # flow through risk_amount / stop_distance — not notional / price.
        risk_amount = position_fraction * self._config.portfolio.initial_cash
        # Fixed capital base — decouples sizing from trade-sequence path-dependence (see sequence-of-returns analysis). Revisit before Phase 4 live deployment — a live account should size relative to real account growth, not a permanently fixed reference.

        # stop_price sourced from signal metadata — same contract as FixedFractionalSizer
        stop_price_str: str | None = signal.metadata.get("stop_price")
        if stop_price_str is None:
            raise RiskCalculationError(
                "KellySizer requires signal.metadata['stop_price']",
            )
        stop_price = Decimal(str(stop_price_str))

        risk_distance = abs(signal.current_price - stop_price)
        if risk_distance <= Decimal("0"):
            raise RiskCalculationError(
                f"entry_price ({signal.current_price}) must != stop_price ({stop_price})",
            )

        units = risk_amount / risk_distance

        # Cap notional value to decision.max_position_size × initial_cash
        notional_cap = (decision.max_position_size * self._config.portfolio.initial_cash) / signal.current_price
        # Fixed capital base — decouples sizing from trade-sequence path-dependence (see sequence-of-returns analysis). Revisit before Phase 4 live deployment — a live account should size relative to real account growth, not a permanently fixed reference.
        return min(units, notional_cap)


class FixedFractionalSizer(BasePositionSizer):
    """Fixed-fractional position sizer.

    risk_amount = equity * risk_per_trade_pct
    position_size = risk_amount / (entry_price - stop_price)
    """

    async def calculate(
        self,
        signal: TradingSignal,
        account: AccountSnapshot,
        decision: RiskDecision,
    ) -> Decimal:
        effective_risk_per_trade = max(
            self._config.risk.risk_per_trade_pct * decision.size_multiplier,
            Decimal("0.001"),
        )
        risk_amount = self._config.portfolio.initial_cash * effective_risk_per_trade
        # Fixed capital base — decouples sizing from trade-sequence path-dependence (see sequence-of-returns analysis). Revisit before Phase 4 live deployment — a live account should size relative to real account growth, not a permanently fixed reference.
        entry_price = signal.current_price

        # stop_price sourced from signal metadata — spec: "prices from signal"
        stop_price_str: str | None = signal.metadata.get("stop_price")
        if stop_price_str is None:
            raise RiskCalculationError(
                "FixedFractionalSizer requires signal.metadata['stop_price']",
            )
        stop_price = Decimal(str(stop_price_str))

        risk_distance = abs(entry_price - stop_price)
        logger.info(
            "DIAG_stop_price_parsed",
            stop_price_parsed=str(stop_price),
            risk_distance_computed=str(risk_distance),
            position_size_computed=str(risk_amount / risk_distance) if risk_distance > Decimal("0") else "INF",
            signal_symbol=signal.symbol,
        )
        logger.info(
            "DIAG_sizer_inputs",
            account_equity=str(account.equity),
            account_balance=str(account.balance),
            account_win_count=account.win_count,
            account_loss_count=account.loss_count,
            stop_price_raw=str(signal.metadata.get("stop_price")),
            entry_price=str(signal.current_price),
            risk_per_trade_pct=str(effective_risk_per_trade),
            risk_amount=str(risk_amount),
            risk_distance=str(risk_distance),
        )
        if risk_distance <= Decimal("0"):
            raise RiskCalculationError(
                f"entry_price ({entry_price}) must != stop_price ({stop_price})",
            )

        position_size = risk_amount / risk_distance

        # Cap notional value to decision.max_position_size × equity
        notional_cap = (decision.max_position_size * self._config.portfolio.initial_cash) / entry_price
        # Fixed capital base — decouples sizing from trade-sequence path-dependence (see sequence-of-returns analysis). Revisit before Phase 4 live deployment — a live account should size relative to real account growth, not a permanently fixed reference.
        position_size = min(position_size, notional_cap)
        # logger.info(
        #     "DIAG_size_transform",
        #     stage="after_notional_cap",
        #     position_size_before_cap=str(risk_amount / risk_distance),
        #     notional_cap=str(notional_cap),
        #     position_size_after_cap=str(position_size),
        #     signal_symbol=signal.symbol,
        #     decision_max_position_size=str(decision.max_position_size),
        #     decision_size_multiplier=str(decision.size_multiplier),
        #     account_equity=str(account.equity),
        #     entry_price=str(entry_price),
        # )

        return max(position_size, Decimal("0"))


class VolatilityAdjustedSizer(FixedFractionalSizer):
    """Volatility-adjusted sizer.

    Base size from FixedFractionalSizer, scaled by target_vol / realized_vol.
    """

    async def calculate(
        self,
        signal: TradingSignal,
        account: AccountSnapshot,
        decision: RiskDecision,
    ) -> Decimal:
        base = await super().calculate(signal, account, decision)

        metadata = signal.metadata
        try:
            recent_returns = metadata["recent_returns"]
        except KeyError as exc:
            raise RiskCalculationError(
                f"Missing VolatilityAdjusted metadata key: {exc}",
            ) from exc

        if not isinstance(recent_returns, (list, tuple)):
            raise RiskCalculationError("recent_returns must be a list of Decimal values")

        if len(recent_returns) < 14:
            raise RiskCalculationError(
                f"recent_returns must have at least 14 values, got {len(recent_returns)}",
            )

        recent_decimals = [Decimal(str(r)) for r in recent_returns]
        mean = sum(recent_decimals) / Decimal(str(len(recent_decimals)))
        variance = sum((r - mean) ** Decimal("2") for r in recent_decimals) / Decimal(
            str(len(recent_decimals)),
        )
        realized_vol = variance.sqrt()

        target_vol = self._config.risk.target_volatility
        if realized_vol == Decimal("0"):
            return base

        scale = target_vol / realized_vol
        scale = max(Decimal("0.5"), min(scale, Decimal("2.0")))

        if self._config.ml.use_regime_scaling:
            regime = str(
                signal.metadata.get("ml_prediction", {}).get("regime", "unknown")
            ).lower()
            regime_multipliers: dict[str, Decimal] = {
                "trending_up":   Decimal("1.00"),
                "trending_down": Decimal("1.00"),
                "ranging":       Decimal("0.75"),
                "volatile":      Decimal("0.50"),
                "unknown":       Decimal("0.50"),
            }
            regime_scale = regime_multipliers.get(regime, Decimal("0.50"))
            scaled = base * scale * regime_scale
        else:
            scaled = base * scale

        if signal.current_price <= Decimal("0"):
            return Decimal("0")
        notional_cap = (decision.max_position_size * self._config.portfolio.initial_cash) / signal.current_price
        # Fixed capital base — decouples sizing from trade-sequence path-dependence (see sequence-of-returns analysis). Revisit before Phase 4 live deployment — a live account should size relative to real account growth, not a permanently fixed reference.
        return min(scaled, notional_cap)
