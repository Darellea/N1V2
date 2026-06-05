from __future__ import annotations

from datetime import datetime
from decimal import Decimal

import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType
from infrastructure.exceptions import RiskCalculationError
from infrastructure.signals import TradingSignal
from infrastructure.types import AccountSnapshot, CircuitBreakerResult, OHLCV, RiskDecision, StopLevels

from risk.circuit_breaker import CircuitBreaker
from risk.interfaces import PositionSizerProtocol, RiskManagerInterface, StopCalculatorProtocol

logger = structlog.get_logger()


class RiskManager(RiskManagerInterface):
    """Default risk manager implementation.

    Implements the full ``RiskManagerInterface`` contract.  Exceptions from
    sizer / stop-calculator / circuit-breaker are caught and converted to
    safe defaults — the risk layer never propagates exceptions.
    """

    def __init__(
        self,
        sizer: PositionSizerProtocol,
        stop_calculator: StopCalculatorProtocol,
        circuit_breaker: CircuitBreaker,
        config: N1V2Config,
    ) -> None:
        self._sizer = sizer
        self._stop_calculator = stop_calculator
        self._circuit_breaker = circuit_breaker
        self._config = config

    async def evaluate(
        self,
        signal: TradingSignal,
        account: AccountSnapshot,
        stops: StopLevels | None = None,
        current_time: datetime | None = None,
    ) -> RiskDecision:
        try:
            # 1. Circuit breaker check — graduated size reduction
            cb_result = await self._circuit_breaker.check(account, current_time=current_time)
            if cb_result.tripped:
                # logger.debug(
                #     "DIAG_dropped_cb_tripped",
                #     symbol=signal.symbol,
                #     strategy_id=signal.strategy_id,
                #     reason=cb_result.reason,
                # )
                decision = RiskDecision(
                    approved=False,
                    reason=cb_result.reason,
                    max_position_size=Decimal("0"),
                    risk_score=1.0,
                )
                self._log_decision(signal, decision)
                return decision

            # 2. ML confidence check
            ml_prediction_str = signal.metadata.get("ml_prediction", {})
            if isinstance(ml_prediction_str, dict):
                ml_prediction = ml_prediction_str
            else:
                ml_prediction = {}

            confidence = Decimal(str(ml_prediction.get("confidence", "0.0")))
            if confidence < Decimal(str(self._config.risk.min_ml_confidence)):
                # logger.debug(
                #     "DIAG_dropped_ml_confidence",
                #     symbol=signal.symbol,
                #     strategy_id=signal.strategy_id,
                #     confidence=str(confidence),
                #     min_confidence=str(self._config.risk.min_ml_confidence),
                # )
                decision = RiskDecision(
                    approved=False,
                    reason=(
                        f"ML confidence {confidence} below threshold "
                        f"{self._config.risk.min_ml_confidence}"
                    ),
                    max_position_size=Decimal("0"),
                    risk_score=float(confidence),
                )
                self._log_decision(signal, decision)
                return decision

            # 3. Total portfolio exposure cap
            if account.total_exposure_pct >= self._config.risk.max_total_exposure_pct:
                # logger.debug(
                #     "DIAG_dropped_exposure",
                #     symbol=signal.symbol,
                #     strategy_id=signal.strategy_id,
                #     reason="max_total_exposure",
                #     total_exposure_pct=str(account.total_exposure_pct),
                #     limit=str(self._config.risk.max_total_exposure_pct),
                # )
                decision = RiskDecision(
                    approved=False,
                    reason=(
                        f"Total portfolio exposure {account.total_exposure_pct:.1%} "
                        f">= limit {self._config.risk.max_total_exposure_pct:.1%}"
                    ),
                    max_position_size=Decimal("0"),
                    risk_score=0.5,
                )
                self._log_decision(signal, decision)
                return decision

            # 4. Max open positions
            if account.open_position_count >= self._config.trading.max_open_positions:
                # logger.debug(
                #     "DIAG_dropped_exposure",
                #     symbol=signal.symbol,
                #     strategy_id=signal.strategy_id,
                #     reason="max_open_positions",
                #     open_position_count=account.open_position_count,
                #     max_open_positions=self._config.trading.max_open_positions,
                # )
                decision = RiskDecision(
                    approved=False,
                    reason=(
                        f"Max open positions reached "
                        f"({account.open_position_count}/"
                        f"{self._config.trading.max_open_positions})"
                    ),
                    max_position_size=Decimal("0"),
                    risk_score=0.5,
                )
                self._log_decision(signal, decision)
                return decision

            # 5. Per-symbol exposure limit
            symbol_exposure = account.exposure_by_symbol.get(signal.symbol, Decimal("0"))
            if symbol_exposure >= self._config.risk.max_symbol_exposure_pct:
                # logger.debug(
                #     "DIAG_dropped_exposure",
                #     symbol=signal.symbol,
                #     strategy_id=signal.strategy_id,
                #     reason="max_symbol_exposure",
                #     symbol_exposure_pct=str(symbol_exposure),
                #     limit=str(self._config.risk.max_symbol_exposure_pct),
                # )
                decision = RiskDecision(
                    approved=False,
                    reason=(
                        f"Symbol {signal.symbol} exposure {symbol_exposure:.1%} "
                        f">= limit {self._config.risk.max_symbol_exposure_pct:.1%}"
                    ),
                    max_position_size=Decimal("0"),
                    risk_score=0.5,
                )
                self._log_decision(signal, decision)
                return decision

            # 6. R:R quality check
            rr = Decimal("0")
            if stops is not None:
                entry = signal.current_price
                risk_amt = abs(entry - stops.stop_loss)
                reward = abs(stops.take_profit - entry)
                if risk_amt > Decimal("0"):
                    rr = reward / risk_amt
                    min_rr = self._config.risk.min_reward_risk_ratio
                    tolerance = self._config.risk.rr_tolerance
                    if rr < min_rr * (Decimal("1") - tolerance):
                        # logger.debug(
                        #     "DIAG_dropped_rr_ratio",
                        #     symbol=signal.symbol,
                        #     strategy_id=signal.strategy_id,
                        #     reward_risk_ratio=str(rr),
                        #     min_reward_risk_ratio=str(min_rr),
                        #     tolerance=str(tolerance),
                        # )
                        decision = RiskDecision(
                            approved=False,
                            reason=(
                                f"R:R {rr:.2f} below minimum "
                                f"{min_rr} (tolerance {tolerance:.0%})"
                            ),
                            max_position_size=Decimal("0"),
                            risk_score=0.5,
                            reward_risk_ratio=rr,
                        )
                        self._log_decision(signal, decision)
                        return decision

            # 7. HOLD signal rejection
            if signal.signal_type == SignalType.NEUTRAL:
                # logger.debug(
                #     "DIAG_dropped_hold_signal",
                #     symbol=signal.symbol,
                #     strategy_id=signal.strategy_id,
                #     signal_type=signal.signal_type.value,
                # )
                decision = RiskDecision(
                    approved=False,
                    reason="Signal type is HOLD/NEUTRAL — no trade",
                    max_position_size=Decimal("0"),
                    risk_score=0.0,
                )
                self._log_decision(signal, decision)
                return decision

            # All checks passed — apply circuit breaker size multiplier
            effective_max = self._config.risk.max_position_size_pct * cb_result.size_multiplier
            decision = RiskDecision(
                approved=True,
                reason="All risk checks passed",
                max_position_size=effective_max,
                risk_score=0.0,
                reward_risk_ratio=rr,
                size_multiplier=cb_result.size_multiplier,
            )
            self._log_decision(signal, decision)
            return decision

        except Exception:  # noqa: BLE001 — risk layer never propagates
            logger.exception("Risk evaluation failed unexpectedly")
            return RiskDecision(
                approved=False,
                reason="Risk evaluation internal error",
                max_position_size=Decimal("0"),
                risk_score=1.0,
            )

    async def size_position(
        self,
        signal: TradingSignal,
        account: AccountSnapshot,
        decision: RiskDecision,
    ) -> Decimal:
        try:
            # logger.info(
            #     "DIAG_stop_price_raw",
            #     stop_price_meta=str(signal.metadata.get("stop_price", "MISSING")),
            #     signal_symbol=signal.symbol,
            #     signal_type=str(signal.signal_type),
            #     entry_price=str(signal.current_price),
            # )
            return await self._sizer.calculate(signal, account, decision)
        except RiskCalculationError:
            logger.warning(
                "Position sizing rejected",
                strategy_id=signal.strategy_id,
                symbol=signal.symbol,
            )
            # logger.info(
            #     "DIAG_zero_size_increment",
            #     size_returned="0",
            #     signal_symbol=signal.symbol,
            #     signal_strategy=signal.strategy_id,
            #     path="exception_caught",
            # )
            return Decimal("0")
        except Exception:  # noqa: BLE001 — risk layer never propagates
            logger.exception("Unexpected position sizing error")
            # logger.info(
            #     "DIAG_zero_size_increment",
            #     size_returned="0",
            #     signal_symbol=signal.symbol,
            #     signal_strategy=signal.strategy_id,
            #     path="unexpected_exception_caught",
            # )
            return Decimal("0")

    async def compute_stops(
        self,
        signal: TradingSignal,
        bars: list[OHLCV],
    ) -> StopLevels:
        try:
            return await self._stop_calculator.calculate(signal, bars)
        except RiskCalculationError:
            logger.warning(
                "Stop calculation failed, using default 2 % stop",
                strategy_id=signal.strategy_id,
                symbol=signal.symbol,
            )
            entry = signal.current_price
            return StopLevels(
                stop_loss=entry * Decimal("0.98"),
                take_profit=entry * Decimal("1.02"),
            )
        except Exception:  # noqa: BLE001 — risk layer never propagates
            logger.exception("Unexpected stop calculation error")
            entry = signal.current_price
            return StopLevels(
                stop_loss=entry * Decimal("0.98"),
                take_profit=entry * Decimal("1.02"),
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _log_decision(
        self,
        signal: TradingSignal,
        decision: RiskDecision,
    ) -> None:
        """Structured log entry for every ``evaluate()`` call."""
        logger.info(
            "Risk decision",
            strategy_id=signal.strategy_id,
            symbol=signal.symbol,
            signal_type=signal.signal_type.value,
            approved=decision.approved,
            reason=decision.reason,
            reward_risk_ratio=str(decision.reward_risk_ratio),
        )
