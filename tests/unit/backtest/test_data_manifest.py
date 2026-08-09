from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from backtest.data_manifest import build_data_manifest, write_data_manifest
from backtest.simulator import BacktestResult
from infrastructure.config.models import N1V2Config
from tests.factories import OHLCVFactory


def _write_parquet(tmp_path: Path, n: int = 10) -> Path:
    bars = OHLCVFactory.build_sequence(n=n)
    records = [
        {
            "timestamp": b.timestamp,
            "open": float(b.open),
            "high": float(b.high),
            "low": float(b.low),
            "close": float(b.close),
            "volume": float(b.volume),
            "symbol": "BTCUSDT",
            "exchange": "binance",
            "timeframe": "1h",
        }
        for b in bars
    ]
    parquet_dir = tmp_path / "binance" / "BTCUSDT"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    path = parquet_dir / "1h.parquet"
    pd.DataFrame(records).to_parquet(path, index=False)
    return path


def _result(start: datetime, end: datetime) -> BacktestResult:
    return BacktestResult(
        snapshots=[],
        start=start,
        end=end,
        symbols=["BTC/USDT"],
        timeframes=["1h"],
        total_bars=10,
    )


def test_build_data_manifest_records_file_and_consumed_slice(tmp_path: Path) -> None:
    path = _write_parquet(tmp_path)
    config = N1V2Config(backtest={"data_path": str(tmp_path)})
    start = datetime(2024, 1, 1, 2, 0, tzinfo=UTC)
    end = datetime(2024, 1, 1, 5, 0, tzinfo=UTC)

    manifest = build_data_manifest(config, _result(start, end))

    assert manifest["git_commit"]
    assert manifest["requested_range"] == {
        "start": start.isoformat(),
        "end": end.isoformat(),
    }
    assert manifest["symbols"] == ["BTC/USDT"]
    assert manifest["timeframes"] == ["1h"]
    assert len(manifest["files"]) == 1
    entry = manifest["files"][0]
    assert entry["path"] == str(path)
    assert len(entry["sha256"]) == 64
    assert entry["file_row_count"] == 10
    assert entry["file_min_timestamp"] == "2024-01-01T00:00:00+00:00"
    assert entry["file_max_timestamp"] == "2024-01-01T09:00:00+00:00"
    assert entry["consumed_row_count"] == 4
    assert entry["consumed_min_timestamp"] == "2024-01-01T02:00:00+00:00"
    assert entry["consumed_max_timestamp"] == "2024-01-01T05:00:00+00:00"


async def test_write_data_manifest_writes_expected_file(tmp_path: Path) -> None:
    _write_parquet(tmp_path)
    report_dir = tmp_path / "reports"
    report_dir.mkdir()
    config = N1V2Config(backtest={"data_path": str(tmp_path)})
    result = _result(
        datetime(2024, 1, 1, tzinfo=UTC),
        datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
    )

    manifest_path = await write_data_manifest(config, result, report_dir, "20240101_000000")

    assert manifest_path.name == "backtest_20240101_000000_data_manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["git_commit"]
    assert data["requested_range"]["end"] == "2024-01-01T09:00:00+00:00"
    assert len(data["files"]) == 1
    assert data["files"][0]["consumed_row_count"] == 10


def test_missing_data_root_records_not_found(tmp_path: Path) -> None:
    empty_root = tmp_path / "does_not_exist"
    config = N1V2Config(backtest={"data_path": str(empty_root)})
    result = _result(
        datetime(2024, 1, 1, tzinfo=UTC),
        datetime(2024, 1, 1, 9, 0, tzinfo=UTC),
    )

    manifest = build_data_manifest(config, result)

    assert manifest["files"] == [
        {"symbol": "BTC/USDT", "timeframe": "1h", "path": None, "error": "not_found"},
    ]
