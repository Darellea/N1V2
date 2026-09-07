from __future__ import annotations

import numpy as np

from ml.interfaces import (
    FeatureEngineerProtocol,
    ModelLoaderProtocol,
    RegimeDetectorProtocol,
    SignalFilterProtocol,
)


class TestRegimeDetectorProtocol:
    async def test_isinstance_check_passes_for_compliant_class(self) -> None:
        class Compliant:
            async def detect(self, bars: object, features: object) -> object:
                ...

        assert isinstance(Compliant(), RegimeDetectorProtocol)

    async def test_isinstance_check_fails_for_non_compliant_class(self) -> None:
        class NonCompliant:
            pass

        assert not isinstance(NonCompliant(), RegimeDetectorProtocol)


class TestSignalFilterProtocol:
    async def test_isinstance_check_passes_for_compliant_class(self) -> None:
        class Compliant:
            async def filter(self, signal: object) -> float:
                return 0.5

        assert isinstance(Compliant(), SignalFilterProtocol)

    async def test_isinstance_check_fails_for_non_compliant_class(self) -> None:
        class NonCompliant:
            pass

        assert not isinstance(NonCompliant(), SignalFilterProtocol)


class TestModelLoaderProtocol:
    async def test_isinstance_check_passes_for_compliant_class(self) -> None:
        class Compliant:
            async def load(self, path: object) -> object:
                ...

            async def save(self, model: object, path: object) -> None:
                ...

        assert isinstance(Compliant(), ModelLoaderProtocol)

    async def test_isinstance_check_fails_for_non_compliant_class(self) -> None:
        class NonCompliant:
            pass

        assert not isinstance(NonCompliant(), ModelLoaderProtocol)


class TestFeatureEngineerProtocol:
    def test_isinstance_check_passes_for_compliant_class(self) -> None:
        class Compliant:
            def compute(self, bars: object) -> np.ndarray:
                return np.array([], dtype=np.float32)

        assert isinstance(Compliant(), FeatureEngineerProtocol)

    def test_isinstance_check_fails_for_non_compliant_class(self) -> None:
        class NonCompliant:
            pass

        assert not isinstance(NonCompliant(), FeatureEngineerProtocol)
