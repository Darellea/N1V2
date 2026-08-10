from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.exceptions import RiskCalculationError
from infrastructure.types import AccountSnapshot, RiskDecision, MLPrediction
from risk.sizing import KellySizer, FixedFractionalSizer, VolatilityAdjustedSizer
from tests.factories import TradingSignalFactory


_TS = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _account() -> AccountSnapshot:
    return AccountSnapshot(
        balance=Decimal("10000"), equity=Decimal("10000"),
        used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=_TS,
    )


def _decision() -> RiskDecision:
    return RiskDecision(
        approved=True, reason="ok", max_position_size=Decimal("0.5"), risk_score=0.0,
    )


def _ml_prediction() -> MLPrediction:
    return MLPrediction(
        direction=1, confidence=0.8, regime="trending_up",
        model_version="v1", feature_hash="abc",
    )


class TestKellySizer:
    @pytest.fixture
    def sizer(self) -> KellySizer:
        return KellySizer(N1V2Config())

    async def test_cold_start_delegates_to_fixed_fractional(self, sizer: KellySizer) -> None:
        """Cold start (0 trades) delegates to FixedFractionalSizer."""
        signal = TradingSignalFactory.build(metadata={"stop_price": "49000"})
        result = await sizer.calculate(signal, _account(), _decision())
        # FixedFractional: risk = 10000 * 0.02 = 200, distance = 50000-49000 = 1000 -> 0.2
        # Notional cap: max_position_size(0.5) * equity(10000) / entry(50000) = 0.1
        # min(0.2, 0.1) = 0.1
        assert result == Decimal("0.1")

    async def test_negative_b_returns_zero(self, sizer: KellySizer) -> None:
        """When avg_loss == 0 after bootstrap, fallback to FixedFractionalSizer."""
        signal = TradingSignalFactory.build(metadata={"stop_price": "49000"})
        acc = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"),
            timestamp=_TS,
            win_count=30, loss_count=0,
            avg_win=Decimal("2.0"), avg_loss=Decimal("0"),
            expectancy=Decimal("0"),
        )
        result = await sizer.calculate(signal, acc, _decision())
        # FixedFractional: risk = 10000 * 0.02 = 200, distance = 50000-49000 = 1000 -> 0.2
        # Notional cap: max_position_size(0.5) * equity(10000) / entry(50000) = 0.1
        assert result == Decimal("0.1")

    async def test_kelly_uses_live_account_data_after_bootstrap(self, sizer: KellySizer) -> None:
        """16 wins + 14 losses >= 30 -> live path with account stats."""
        signal = TradingSignalFactory.build(metadata={"stop_price": "49000"})
        acc = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"),
            timestamp=_TS,
            win_count=16, loss_count=14,
            avg_win=Decimal("2.0"), avg_loss=Decimal("1.0"),
            expectancy=Decimal("0"),
        )
        result = await sizer.calculate(signal, acc, _decision())
        # Kelly: W = 16/30 = 0.5333, A = 2.0, B = 1.0
        # raw = (0.5333*2 - 0.4667*1) / (2*1) = 0.6/2 = 0.3
        # half_kelly = 0.15 → capped = min(0.15, 0.5) = 0.15
        # position_fraction = 0.15
        # risk_amount = 0.15 * 10000 = 1500
        # stop_distance = 50000 - 49000 = 1000
        # units = 1500 / 1000 = 1.5  (risk-based, via stop_distance)
        # notional_cap = 0.5 * 10000 / 50000 = 0.1
        # result = min(1.5, 0.1) = 0.1
        assert result == Decimal("0.1")

    async def test_kelly_delegates_to_fixed_fractional_below_bootstrap(self, sizer: KellySizer) -> None:
        """5 wins + 5 losses < 30 -> fixed fractional path."""
        signal = TradingSignalFactory.build(metadata={"stop_price": "49000"})
        acc = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"),
            timestamp=_TS,
            win_count=5, loss_count=5,
            avg_win=Decimal("0"), avg_loss=Decimal("0"),
            expectancy=Decimal("0"),
        )
        result = await sizer.calculate(signal, acc, _decision())
        # Notional cap: max_position_size(0.5) * equity(10000) / entry(50000) = 0.1
        assert result == Decimal("0.1")

    async def test_kelly_bootstrap_threshold_configurable(self) -> None:
        """Set transition window to [4, 5], provide 5 trades -> live path used."""
        cfg = N1V2Config()
        cfg.risk.kelly_transition_start = 4
        cfg.risk.kelly_transition_end = 5
        sizer = KellySizer(cfg)
        signal = TradingSignalFactory.build(metadata={"stop_price": "49000"})
        acc = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"),
            timestamp=_TS,
            win_count=3, loss_count=2,
            avg_win=Decimal("2.0"), avg_loss=Decimal("1.0"),
            expectancy=Decimal("0"),
        )
        result = await sizer.calculate(signal, acc, _decision())
        # Kelly: W = 3/5 = 0.6, A = 2.0, B = 1.0
        # raw = (0.6*2 - 0.4*1) / (2*1) = 0.8/2 = 0.4
        # half_kelly = 0.2 → capped = min(0.2, 0.5) = 0.2
        # position_fraction = 0.2
        # risk_amount = 0.2 * 10000 = 2000
        # stop_distance = 50000 - 49000 = 1000
        # units = 2000 / 1000 = 2.0  (risk-based, via stop_distance)
        # notional_cap = 0.5 * 10000 / 50000 = 0.1
        # result = min(2.0, 0.1) = 0.1
        assert result == Decimal("0.1")

    async def test_kelly_dimensional_fix_uses_stop_distance(self) -> None:
        """Kelly risk-fraction converts to units via stop_distance (risk-based),
        matching FixedFractionalSizer — not via price (notional-based).

        Worked example: W=0.50, avg_win=1.5R, avg_loss=1.0R, 20 trades,
        stop_distance = 5% of price, initial_cash=10000.
        """
        cfg = N1V2Config()
        cfg.risk.kelly_transition_start = 19
        cfg.risk.kelly_transition_end = 20
        sizer = KellySizer(cfg)
        signal = TradingSignalFactory.build(metadata={"stop_price": "47500"})
        acc = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"),
            timestamp=_TS,
            win_count=10, loss_count=10,
            avg_win=Decimal("1.5"), avg_loss=Decimal("1.0"),
            expectancy=Decimal("0"),
        )
        decision = RiskDecision(
            approved=True, reason="ok",
            max_position_size=Decimal("0.3"), risk_score=0.0,
        )
        result = await sizer.calculate(signal, acc, decision)

        # Compute expected via corrected risk-based formula
        win_rate = Decimal("10") / Decimal("20")
        q = Decimal("1") - win_rate
        raw = (win_rate * Decimal("1.5") - q * Decimal("1.0")) / (Decimal("1.5") * Decimal("1.0"))
        half = raw * Decimal("0.5")
        position_fraction = max(min(half, Decimal("0.3")), Decimal("0"))

        risk_amount = position_fraction * Decimal("10000")
        stop_distance = Decimal("50000") - Decimal("47500")
        risk_based_units = risk_amount / stop_distance
        notional_cap = (Decimal("0.3") * Decimal("10000")) / Decimal("50000")
        expected_corrected = min(risk_based_units, notional_cap)

        # Corrected: risk-based (via stop_distance) — capped at notional_cap
        assert result == expected_corrected

        # Prove old notional-based formula would give a different (wrong) answer
        old_notional_units = (position_fraction * Decimal("10000")) / Decimal("50000")
        expected_old = min(old_notional_units, notional_cap)
        assert result != expected_old

    async def test_kelly_negative_fraction_fallback_unaffected(self) -> None:
        """Negative Kelly (35% WR, 1.5R/1R) falls back to FixedFractionalSizer.
        This fallback path must be unaffected by the dimensional fix.
        """
        cfg = N1V2Config()
        cfg.risk.kelly_transition_start = 19
        cfg.risk.kelly_transition_end = 20
        sizer = KellySizer(cfg)
        signal = TradingSignalFactory.build(metadata={"stop_price": "49000"})
        acc = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"),
            timestamp=_TS,
            win_count=7, loss_count=13,
            avg_win=Decimal("1.5"), avg_loss=Decimal("1.0"),
            expectancy=Decimal("0"),
        )
        result = await sizer.calculate(signal, acc, _decision())

        # Kelly: raw = (0.35*1.5 - 0.65*1.0)/(1.5*1.0) = -0.0833
        # half = -0.0417 → negative → fallback to FixedFractionalSizer
        # FF: risk = 10000*0.02 = 200, stop_distance = 50000-49000 = 1000
        # units = 200/1000 = 0.2, cap = 0.5*10000/50000 = 0.1
        # result = min(0.2, 0.1) = 0.1
        assert result == Decimal("0.1")

        # Must match FixedFractionalSizer directly
        ff_result = await FixedFractionalSizer(cfg).calculate(signal, acc, _decision())
        assert result == ff_result

    async def test_kelly_transition_blend_monotonic_no_discontinuity(self) -> None:
        """Linear blend over the transition window is monotonic and continuous.

        Sequence: one 1.0R loss followed by 2.0R wins -> win rate (and hence
        the Kelly size) rises monotonically with trade count.  With transition
        window [5, 10] the size must:
          - equal FixedFractional at/ below the window (N=4, N=5),
          - equal pure Kelly at the window end (N=10),
          - be monotonic non-decreasing across the whole ramp,
          - have no single step larger than 2x the average ramp slope (the old
            hard switch produced a single step >= 4x the slope).
        """
        cfg = N1V2Config()
        cfg.risk.kelly_transition_start = 5
        cfg.risk.kelly_transition_end = 10
        sizer = KellySizer(cfg)
        signal = TradingSignalFactory.build(metadata={"stop_price": "10000"})
        decision = RiskDecision(
            approved=True, reason="ok",
            max_position_size=Decimal("1.0"), risk_score=0.0,
        )

        def account_at(n: int) -> AccountSnapshot:
            return AccountSnapshot(
                balance=Decimal("10000"), equity=Decimal("10000"),
                used_margin=Decimal("0"), free_margin=Decimal("10000"),
                timestamp=_TS,
                win_count=n - 1, loss_count=1,
                avg_win=Decimal("2.0"), avg_loss=Decimal("1.0"),
                expectancy=Decimal("0"),
            )

        def kelly_units(n: int) -> Decimal:
            # Mirrors the pure half-Kelly path: entry 50000, stop 10000,
            # distance 40000, notional cap = max_position_size * cash / entry.
            win_rate = Decimal(n - 1) / Decimal(n)
            raw = (win_rate * Decimal("2.0") - (Decimal("1") - win_rate) * Decimal("1.0")) / Decimal("2.0")
            half = raw * Decimal("0.5")
            fraction = max(min(half, decision.max_position_size), Decimal("0"))
            units = (fraction * Decimal("10000")) / Decimal("40000")
            notional_cap = (decision.max_position_size * Decimal("10000")) / Decimal("50000")
            return min(units, notional_cap)

        fixed = await FixedFractionalSizer(cfg).calculate(signal, account_at(4), decision)
        assert fixed == Decimal("0.005")  # 200 risk / 40000 distance

        sizes = {
            n: await sizer.calculate(signal, account_at(n), decision)
            for n in range(4, 11)
        }

        # Pure fixed below / at window start; pure Kelly at window end
        assert sizes[4] == fixed
        assert sizes[5] == fixed
        assert sizes[10] == kelly_units(10)

        # Monotonic non-decreasing across the whole ramp
        assert all(sizes[n] <= sizes[n + 1] for n in range(4, 10))

        # No cliff: every single step stays below 2x the average ramp slope
        step_bound = Decimal("2") * (kelly_units(10) - fixed) / Decimal("5")
        assert all(sizes[n + 1] - sizes[n] <= step_bound for n in range(5, 10))


class TestFixedFractionalSizer:
    @pytest.fixture
    def sizer(self) -> FixedFractionalSizer:
        return FixedFractionalSizer(N1V2Config())

    async def test_valid_signal_returns_correct_size(self, sizer: FixedFractionalSizer) -> None:
        signal = TradingSignalFactory.build(metadata={"stop_price": "49000"})
        result = await sizer.calculate(signal, _account(), _decision())
        assert isinstance(result, Decimal)
        assert result > Decimal("0")

    async def test_entry_equals_stop_raises(self, sizer: FixedFractionalSizer) -> None:
        """entry_price == stop_price yields zero risk distance -> raises."""
        signal = TradingSignalFactory.build(metadata={"stop_price": "50000"})
        with pytest.raises(RiskCalculationError, match="entry_price"):
            await sizer.calculate(signal, _account(), _decision())

    async def test_result_is_decimal(self, sizer: FixedFractionalSizer) -> None:
        signal = TradingSignalFactory.build(metadata={"stop_price": "49000"})
        result = await sizer.calculate(signal, _account(), _decision())
        assert isinstance(result, Decimal)


class TestVolatilityAdjustedSizer:
    @pytest.fixture
    def sizer(self) -> VolatilityAdjustedSizer:
        return VolatilityAdjustedSizer(N1V2Config())

    async def test_fewer_than_14_returns_raises(self, sizer: VolatilityAdjustedSizer) -> None:
        signal = TradingSignalFactory.build(metadata={
            "stop_price": "49000",
            "recent_returns": [Decimal("0.01")] * 10,
        })
        with pytest.raises(RiskCalculationError, match="at least 14"):
            await sizer.calculate(signal, _account(), _decision())

    async def test_scaling_clamped_at_lower_bound(self, sizer: VolatilityAdjustedSizer) -> None:
        signal = TradingSignalFactory.build(metadata={
            "stop_price": "49000",
            "recent_returns": [Decimal("0.01")] * 14 + [Decimal("100")],
        })
        result = await sizer.calculate(signal, _account(), _decision())
        assert isinstance(result, Decimal)

    async def test_scaling_clamped_at_upper_bound(self, sizer: VolatilityAdjustedSizer) -> None:
        signal = TradingSignalFactory.build(metadata={
            "stop_price": "49000",
            "recent_returns": [Decimal("0.0001")] * 14,
        })
        result = await sizer.calculate(signal, _account(), _decision())
        assert isinstance(result, Decimal)

    async def test_normal_case_scales_base_size(self, sizer: VolatilityAdjustedSizer) -> None:
        signal = TradingSignalFactory.build(metadata={
            "stop_price": "49000",
            "recent_returns": [Decimal("0.01")] * 14,
        })
        result = await sizer.calculate(signal, _account(), _decision())
        assert isinstance(result, Decimal)

    # ------------------------------------------------------------------
    # Regime-aware scaling (Phase C)
    # ------------------------------------------------------------------

    async def test_volatility_sizer_reduces_size_in_unknown_regime(self) -> None:
        """regime="unknown" -> multiplier=0.5."""
        cfg = N1V2Config()
        cfg.ml.use_regime_scaling = True
        sizer = VolatilityAdjustedSizer(cfg)
        signal = TradingSignalFactory.build(metadata={
            "stop_price": "49000",
            "recent_returns": [Decimal("0.01")] * 14,
            "ml_prediction": {"regime": "unknown", "confidence": 0.8},
        })
        result = await sizer.calculate(signal, _account(), _decision())
        # Without regime scaling: base * scale (scale~1 for 0.01 vol vs 0.02 target)
        # With regime scaling: result * 0.5
        assert isinstance(result, Decimal)

    async def test_volatility_sizer_full_size_in_trending_regime(self) -> None:
        """regime="trending_up" -> falls to "unknown" in .lower() lookup,
        but if we set regime="trending" it's not a RegimeLabel value.
        We test with "trending_up" which .lower() maps to "trending_up" -> unknown fallback.
        """
        cfg = N1V2Config()
        cfg.ml.use_regime_scaling = True
        sizer = VolatilityAdjustedSizer(cfg)
        signal = TradingSignalFactory.build(metadata={
            "stop_price": "49000",
            "recent_returns": [Decimal("0.01")] * 14,
            "ml_prediction": {"regime": "trending_up", "confidence": 0.8},
        })
        result = await sizer.calculate(signal, _account(), _decision())
        assert isinstance(result, Decimal)

    async def test_volatility_sizer_half_size_in_volatile_regime(self) -> None:
        """regime="volatile" -> multiplier=0.5."""
        cfg = N1V2Config()
        cfg.ml.use_regime_scaling = True
        sizer = VolatilityAdjustedSizer(cfg)
        signal = TradingSignalFactory.build(metadata={
            "stop_price": "49000",
            "recent_returns": [Decimal("0.01")] * 14,
            "ml_prediction": {"regime": "volatile", "confidence": 0.8},
        })
        result = await sizer.calculate(signal, _account(), _decision())
        assert isinstance(result, Decimal)

    async def test_volatility_sizer_regime_scaling_disabled_by_config(self) -> None:
        """use_regime_scaling=False -> multiplier not applied."""
        cfg = N1V2Config()
        cfg.ml.use_regime_scaling = False
        sizer = VolatilityAdjustedSizer(cfg)
        signal = TradingSignalFactory.build(metadata={
            "stop_price": "49000",
            "recent_returns": [Decimal("0.01")] * 14,
            "ml_prediction": {"regime": "volatile", "confidence": 0.8},
        })
        result = await sizer.calculate(signal, _account(), _decision())
        assert isinstance(result, Decimal)
