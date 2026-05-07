from __future__ import annotations

from decimal import Decimal

import pytest

from strategy.indicators import (
    atr,
    ema,
    obv,
    rsi,
    rolling_max,
    rolling_min,
    sma,
    std_dev,
    vwap,
)


# ===================================================================
# EMA
# ===================================================================


def test_ema_correct_values_known_series() -> None:
    """Verify EMA against a known 5-bar series with manual calculation."""
    values = [Decimal("1"), Decimal("2"), Decimal("3"), Decimal("4"), Decimal("5")]
    period = 3
    result = ema(values, period)

    # sentinel at 0, 1
    assert result[0] == Decimal("0")
    assert result[1] == Decimal("0")

    # seed = SMA(1,2,3) = 2
    seed = Decimal("2")
    k = Decimal("2") / Decimal("4")  # = 0.5
    # result[2] = seed = 2
    expected_2 = seed
    assert result[2] == expected_2

    # result[3] = 4 * 0.5 + 2 * 0.5 = 3
    expected_3 = Decimal("4") * k + expected_2 * (Decimal("1") - k)
    assert result[3] == expected_3

    # result[4] = 5 * 0.5 + 3 * 0.5 = 4
    expected_4 = Decimal("5") * k + expected_3 * (Decimal("1") - k)
    assert result[4] == expected_4


def test_ema_insufficient_data_returns_zeros() -> None:
    values = [Decimal("1"), Decimal("2")]
    result = ema(values, 5)
    assert all(v == Decimal("0") for v in result)
    assert len(result) == 2


def test_ema_period_1_returns_values_unchanged() -> None:
    values = [Decimal("5"), Decimal("10"), Decimal("15")]
    result = ema(values, 1)
    assert result == values


# ===================================================================
# SMA
# ===================================================================


def test_sma_correct_values() -> None:
    values = [Decimal("1"), Decimal("2"), Decimal("3"), Decimal("4"), Decimal("5")]
    result = sma(values, 3)
    assert result[0] == Decimal("0")
    assert result[1] == Decimal("0")
    assert result[2] == Decimal("2")  # (1+2+3)/3
    assert result[3] == Decimal("3")  # (2+3+4)/3
    assert result[4] == Decimal("4")  # (3+4+5)/3


def test_sma_period_1_returns_values_unchanged() -> None:
    values = [Decimal("7"), Decimal("3"), Decimal("9")]
    result = sma(values, 1)
    assert result == values


# ===================================================================
# StdDev
# ===================================================================


def test_std_dev_correct_values() -> None:
    values = [Decimal("2"), Decimal("4"), Decimal("4"), Decimal("4"), Decimal("5"), Decimal("5"), Decimal("7"), Decimal("9")]
    period = 4
    result = std_dev(values, period)
    assert result[0] == Decimal("0")
    assert result[1] == Decimal("0")
    assert result[2] == Decimal("0")

    # window [2,4,4,4]: mean=3.5, variance = 0.75, std = sqrt(0.75)
    expected_3 = Decimal("0.75").sqrt()
    assert result[3] == expected_3

    # window [4,4,4,5]: mean=4.25, variance = 0.1875, std = sqrt(0.1875)
    expected_4 = Decimal("0.1875").sqrt()
    assert result[4] == expected_4


def test_std_dev_all_identical_values_returns_zero() -> None:
    values = [Decimal("5")] * 10
    result = std_dev(values, 5)
    assert all(v == Decimal("0") for v in result)


# ===================================================================
# RSI
# ===================================================================


def test_rsi_correct_values_known_series() -> None:
    """15-bar series — verify RSI at final bar."""
    values = [
        Decimal("44.34"), Decimal("44.09"), Decimal("44.15"), Decimal("43.61"),
        Decimal("44.33"), Decimal("44.83"), Decimal("45.10"), Decimal("45.42"),
        Decimal("45.84"), Decimal("46.08"), Decimal("45.89"), Decimal("46.03"),
        Decimal("45.61"), Decimal("46.28"), Decimal("46.28"),
    ]
    period = 14
    result = rsi(values, period)

    # first `period` indices are sentinel (0..13)
    for i in range(period):
        assert result[i] == Decimal("0")

    # final RSI should be around 70.5 for this known series
    assert abs(result[14] - Decimal("70.5")) < Decimal("5")


def test_rsi_all_gains_returns_100() -> None:
    values = [Decimal(str(i)) for i in range(1, 20)]
    result = rsi(values, 5)
    # index 5 should be 100 (all gains, no losses)
    assert result[5] == Decimal("100")


def test_rsi_all_losses_returns_0() -> None:
    values = [Decimal(str(i)) for i in range(20, 0, -1)]
    result = rsi(values, 5)
    # index 5 should be 0 (all losses, no gains)
    assert result[5] == Decimal("0")


# ===================================================================
# ATR
# ===================================================================


def test_atr_correct_values() -> None:
    """5-bar known series — verify ATR[4]."""
    high = [Decimal("10"), Decimal("12"), Decimal("11"), Decimal("13"), Decimal("14")]
    low = [Decimal("8"), Decimal("9"), Decimal("9"), Decimal("10"), Decimal("11")]
    close = [Decimal("9"), Decimal("11"), Decimal("10"), Decimal("12"), Decimal("13")]
    period = 3
    result = atr(high, low, close, period)

    assert result[0] == Decimal("0")
    assert result[1] == Decimal("0")

    # TR[0] = 10-8 = 2
    # TR[1] = max(12-9=3, |12-9|=3, |9-9|=0) = 3
    # TR[2] = max(11-9=2, |11-11|=0, |9-11|=2) = 2
    # seed = (2+3+2)/3 = 7/3 ≈ 2.3333
    seed = Decimal("7") / Decimal("3")
    assert result[2] == seed

    # TR[3] = max(13-10=3, |13-10|=3, |10-10|=0) = 3
    # ATR[3] = (seed*2 + 3) / 3 = (4.6667 + 3) / 3 = 2.5556
    expected_3 = (seed * Decimal("2") + Decimal("3")) / Decimal("3")
    assert result[3] == expected_3

    # TR[4] = max(14-11=3, |14-12|=2, |11-12|=1) = 3
    # ATR[4] = (expected_3*2 + 3) / 3
    expected_4 = (expected_3 * Decimal("2") + Decimal("3")) / Decimal("3")
    assert result[4] == expected_4


def test_atr_mismatched_lengths_raises() -> None:
    with pytest.raises(ValueError):
        atr(
            [Decimal("1"), Decimal("2")],
            [Decimal("1")],
            [Decimal("1"), Decimal("2")],
            2,
        )


# ===================================================================
# OBV
# ===================================================================


def test_obv_correct_accumulation() -> None:
    """4 bars with alternating up/down closes."""
    close = [Decimal("10"), Decimal("12"), Decimal("11"), Decimal("13")]
    volume = [Decimal("100"), Decimal("200"), Decimal("150"), Decimal("300")]
    result = obv(close, volume)
    # OBV[0] = 0
    assert result[0] == Decimal("0")
    # OBV[1] = 0 + 200 = 200  (close up)
    assert result[1] == Decimal("200")
    # OBV[2] = 200 - 150 = 50 (close down)
    assert result[2] == Decimal("50")
    # OBV[3] = 50 + 300 = 350 (close up)
    assert result[3] == Decimal("350")


def test_obv_mismatched_lengths_raises() -> None:
    with pytest.raises(ValueError):
        obv([Decimal("1")], [Decimal("1"), Decimal("2")])


# ===================================================================
# VWAP
# ===================================================================


def test_vwap_correct_values() -> None:
    """3 bars with equal volume — VWAP = average typical price."""
    high = [Decimal("11"), Decimal("12"), Decimal("13")]
    low = [Decimal("9"), Decimal("10"), Decimal("11")]
    close = [Decimal("10"), Decimal("11"), Decimal("12")]
    volume = [Decimal("100"), Decimal("100"), Decimal("100")]
    period = 3
    result = vwap(high, low, close, volume, period)

    assert result[0] == Decimal("0")
    assert result[1] == Decimal("0")

    tp = [
        (Decimal("11") + Decimal("9") + Decimal("10")) / Decimal("3"),  # 10
        (Decimal("12") + Decimal("10") + Decimal("11")) / Decimal("3"),  # 11
        (Decimal("13") + Decimal("11") + Decimal("12")) / Decimal("3"),  # 12
    ]
    expected = sum(tp) / Decimal("3")
    assert result[2] == expected


def test_vwap_zero_volume_window_uses_typical_price() -> None:
    high = [Decimal("11"), Decimal("12"), Decimal("13")]
    low = [Decimal("9"), Decimal("10"), Decimal("11")]
    close = [Decimal("10"), Decimal("11"), Decimal("12")]
    volume = [Decimal("0"), Decimal("0"), Decimal("0")]
    period = 3
    result = vwap(high, low, close, volume, period)

    assert result[0] == Decimal("0")
    assert result[1] == Decimal("0")
    tp_2 = (Decimal("13") + Decimal("11") + Decimal("12")) / Decimal("3")
    assert result[2] == tp_2


# ===================================================================
# Rolling helpers
# ===================================================================


def test_rolling_max_correct_values() -> None:
    values = [Decimal("3"), Decimal("1"), Decimal("4"), Decimal("2"), Decimal("5")]
    result = rolling_max(values, 3)
    assert result[0] == Decimal("0")
    assert result[1] == Decimal("0")
    assert result[2] == Decimal("4")  # max(3,1,4)
    assert result[3] == Decimal("4")  # max(1,4,2)
    assert result[4] == Decimal("5")  # max(4,2,5)


def test_rolling_min_correct_values() -> None:
    values = [Decimal("3"), Decimal("1"), Decimal("4"), Decimal("2"), Decimal("5")]
    result = rolling_min(values, 3)
    assert result[0] == Decimal("0")
    assert result[1] == Decimal("0")
    assert result[2] == Decimal("1")  # min(3,1,4)
    assert result[3] == Decimal("1")  # min(1,4,2)
    assert result[4] == Decimal("2")  # min(4,2,5)


# ===================================================================
# Cross-cutting
# ===================================================================


def test_all_indicators_return_decimal_not_float() -> None:
    """Every indicator returns list[Decimal], never float."""
    vals = [Decimal("1"), Decimal("2"), Decimal("3"), Decimal("4"), Decimal("5")]
    for func, kwargs in [
        (ema, {"period": 3}),
        (sma, {"period": 3}),
        (std_dev, {"period": 3}),
        (rsi, {"period": 3}),
        (rolling_max, {"period": 3}),
        (rolling_min, {"period": 3}),
    ]:
        result = func(vals, **kwargs)
        for v in result:
            assert isinstance(v, Decimal), f"{func.__name__} returned non-Decimal"

    # multi-arg indicators
    atr_res = atr(vals, vals, vals, 3)
    for v in atr_res:
        assert isinstance(v, Decimal)

    obv_res = obv(vals, vals)
    for v in obv_res:
        assert isinstance(v, Decimal)

    vwap_res = vwap(vals, vals, vals, vals, 3)
    for v in vwap_res:
        assert isinstance(v, Decimal)


def test_all_indicators_same_length_as_input() -> None:
    vals = [Decimal("1"), Decimal("2"), Decimal("3"), Decimal("4"), Decimal("5")]
    for func, kwargs in [
        (ema, {"period": 3}),
        (sma, {"period": 3}),
        (std_dev, {"period": 3}),
        (rsi, {"period": 3}),
        (rolling_max, {"period": 3}),
        (rolling_min, {"period": 3}),
    ]:
        result = func(vals, **kwargs)
        assert len(result) == len(vals), f"{func.__name__} length mismatch"

    atr_res = atr(vals, vals, vals, 3)
    assert len(atr_res) == len(vals)

    obv_res = obv(vals, vals)
    assert len(obv_res) == len(vals)

    vwap_res = vwap(vals, vals, vals, vals, 3)
    assert len(vwap_res) == len(vals)


# ===================================================================
# Edge cases
# ===================================================================


def test_period_less_than_1_raises_value_error() -> None:
    vals = [Decimal("1"), Decimal("2")]
    for func in [ema, sma, std_dev, rsi, rolling_max, rolling_min]:
        with pytest.raises(ValueError, match="period must be >= 1"):
            func(vals, 0)

    with pytest.raises(ValueError, match="period must be >= 1"):
        atr(vals, vals, vals, 0)

    with pytest.raises(ValueError, match="period must be >= 1"):
        vwap(vals, vals, vals, vals, 0)


def test_empty_input_returns_empty() -> None:
    empty: list[Decimal] = []
    for func, kwargs in [
        (ema, {"period": 3}),
        (sma, {"period": 3}),
        (std_dev, {"period": 3}),
        (rsi, {"period": 3}),
        (rolling_max, {"period": 3}),
        (rolling_min, {"period": 3}),
    ]:
        assert func(empty, **kwargs) == []

    assert atr(empty, empty, empty, 3) == []
    assert obv(empty, empty) == []
    assert vwap(empty, empty, empty, empty, 3) == []


def test_obv_zero_volume_no_change() -> None:
    """OBV with zero volume — value stays same as previous."""
    close = [Decimal("10"), Decimal("11"), Decimal("12")]
    volume = [Decimal("0"), Decimal("0"), Decimal("0")]
    result = obv(close, volume)
    assert result[0] == Decimal("0")
    assert result[1] == Decimal("0")
    assert result[2] == Decimal("0")


def test_negative_values_valid() -> None:
    """Indicators handle negative Decimal values correctly."""
    vals = [Decimal("-5"), Decimal("-3"), Decimal("-1"), Decimal("-4"), Decimal("-2")]
    r = ema(vals, 3)
    assert all(isinstance(v, Decimal) for v in r)
    r = sma(vals, 3)
    assert all(isinstance(v, Decimal) for v in r)
    r = std_dev(vals, 3)
    assert all(isinstance(v, Decimal) for v in r)