from __future__ import annotations

from infrastructure.enums import RegimeLabel, SignalType, Timeframe, TradingMode


class TestTimeframe:
    def test_string_representations(self) -> None:
        assert Timeframe.M1 == "1m"
        assert Timeframe.M5 == "5m"
        assert Timeframe.M15 == "15m"
        assert Timeframe.M30 == "30m"
        assert Timeframe.H1 == "1h"
        assert Timeframe.H4 == "4h"
        assert Timeframe.D1 == "1d"
        assert Timeframe.W1 == "1w"


class TestTradingMode:
    def test_all_modes_present(self) -> None:
        assert TradingMode.LIVE == "live"
        assert TradingMode.PAPER == "paper"
        assert TradingMode.BACKTEST == "backtest"


class TestSignalType:
    def test_signal_types_present(self) -> None:
        assert SignalType.NEUTRAL == "neutral"
        assert SignalType.LONG == "long"
        assert SignalType.SHORT == "short"

    def test_signal_type_names(self) -> None:
        assert SignalType.LONG.name == "LONG"
        assert SignalType.SHORT.name == "SHORT"
        assert SignalType.NEUTRAL.name == "NEUTRAL"


class TestRegimeLabel:
    def test_unknown_is_valid_fallback(self) -> None:
        assert RegimeLabel.UNKNOWN == "unknown"
        assert RegimeLabel.UNKNOWN.value == "unknown"