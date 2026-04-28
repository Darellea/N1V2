from __future__ import annotations

import inspect

from data.interfaces import IHistoricalDataProvider, ILiveDataProvider


class CompliantHistoricalProvider:
    """Minimal class conforming to IHistoricalDataProvider."""

    async def fetch(self, symbol: str, timeframe: str, start: object, end: object) -> list:  # type: ignore[override]
        return []


class CompliantLiveProvider:
    """Minimal class conforming to ILiveDataProvider."""

    async def subscribe(self, symbol: str, timeframe: str, callback: object) -> None:  # type: ignore[override]
        pass

    async def unsubscribe(self, symbol: str) -> None:
        pass


class NonCompliantProvider:
    """Class that does NOT conform to any data protocol."""

    pass


class TestIHistoricalDataProvider:
    def test_isinstance_check_passes_for_compliant_class(self) -> None:
        provider = CompliantHistoricalProvider()
        assert isinstance(provider, IHistoricalDataProvider)

    def test_isinstance_fails_for_non_compliant_class(self) -> None:
        provider = NonCompliantProvider()
        assert not isinstance(provider, IHistoricalDataProvider)

    def test_fetch_method_signature(self) -> None:
        sig = inspect.signature(IHistoricalDataProvider.fetch)
        params = list(sig.parameters.keys())
        assert "symbol" in params
        assert "timeframe" in params
        assert "start" in params
        assert "end" in params


class TestILiveDataProvider:
    def test_isinstance_check_passes_for_compliant_class(self) -> None:
        provider = CompliantLiveProvider()
        assert isinstance(provider, ILiveDataProvider)

    def test_isinstance_fails_for_non_compliant_class(self) -> None:
        provider = NonCompliantProvider()
        assert not isinstance(provider, ILiveDataProvider)

    def test_subscribe_method_signature(self) -> None:
        sig = inspect.signature(ILiveDataProvider.subscribe)
        params = list(sig.parameters.keys())
        assert "symbol" in params
        assert "timeframe" in params
        assert "callback" in params

    def test_unsubscribe_method_signature(self) -> None:
        sig = inspect.signature(ILiveDataProvider.unsubscribe)
        params = list(sig.parameters.keys())
        assert "symbol" in params
