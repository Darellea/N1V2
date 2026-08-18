"""Data-versioning manifest for backtest runs.

Writes ``<report_name>_data_manifest.json`` alongside the CSV/JSON/HTML
report outputs, recording for every data file actually loaded for the run:
per-file SHA256 hash, file row count, file min/max timestamp, and the
row count / min / max of the slice within the run's [start, end] range.

The manifest also records the codebase's short git commit hash so a result
can be traced back to both the code and the data snapshot that produced it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import structlog

from data.loader import resolve_parquet_path
from infrastructure.config.models import N1V2Config
from infrastructure.enums import Timeframe
from infrastructure.types import AccountSnapshot


@dataclass(frozen=True)
class BacktestResult:
    """Immutable result container produced by a single backtest run."""

    snapshots: list[AccountSnapshot]
    start: datetime
    end: datetime
    symbols: list[str]
    timeframes: list[str]
    total_bars: int
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None:
            raise ValueError("BacktestResult.created_at must be timezone-aware (UTC)")

logger = structlog.get_logger(__name__)

_HASH_CHUNK_BYTES: int = 1024 * 1024


def git_commit_hash() -> str:
    """Return the short git commit hash of the codebase, or ``"unknown"``."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _read_timestamps(path: Path) -> pd.Series:
    df = pd.read_parquet(path, columns=["timestamp"])
    ts = pd.to_datetime(df["timestamp"], utc=True)
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("UTC")
    return ts.dt.tz_convert("UTC").sort_values()


def _inspect_data_file(path: Path, start: datetime, end: datetime) -> dict[str, object]:
    ts = _read_timestamps(path)
    start_ts = pd.Timestamp(start).tz_convert("UTC")
    end_ts = pd.Timestamp(end).tz_convert("UTC")
    consumed = ts[(ts >= start_ts) & (ts <= end_ts)]
    return {
        "sha256": _sha256_file(path),
        "file_row_count": int(len(ts)),
        "file_min_timestamp": ts.min().isoformat() if len(ts) else None,
        "file_max_timestamp": ts.max().isoformat() if len(ts) else None,
        "consumed_row_count": int(len(consumed)),
        "consumed_min_timestamp": consumed.min().isoformat() if len(consumed) else None,
        "consumed_max_timestamp": consumed.max().isoformat() if len(consumed) else None,
    }


def build_data_manifest(config: N1V2Config, result: BacktestResult) -> dict[str, object]:
    """Build the data-versioning manifest for one backtest result."""
    data_root = Path(config.backtest.data_path)
    root_ok = data_root.is_dir()
    entries: list[dict[str, object]] = []
    for symbol in result.symbols:
        for tf in result.timeframes:
            path = (
                resolve_parquet_path(data_root, symbol, Timeframe(tf))
                if root_ok
                else None
            )
            if path is None:
                entries.append(
                    {"symbol": symbol, "timeframe": tf, "path": None, "error": "not_found"},
                )
                continue
            entry: dict[str, object] = _inspect_data_file(path, result.start, result.end)
            entry.update({"symbol": symbol, "timeframe": tf, "path": str(path)})
            entries.append(entry)
    return {
        "git_commit": git_commit_hash(),
        "created_at": datetime.now(UTC).isoformat(),
        "requested_range": {
            "start": result.start.isoformat(),
            "end": result.end.isoformat(),
        },
        "symbols": result.symbols,
        "timeframes": result.timeframes,
        "files": entries,
    }


async def write_data_manifest(
    config: N1V2Config,
    result: BacktestResult,
    report_dir: Path,
    timestamp: str,
) -> Path:
    """Write the manifest to ``report_dir/backtest_{timestamp}_data_manifest.json``."""
    manifest: dict[str, object] = await asyncio.to_thread(build_data_manifest, config, result)
    path = report_dir / f"backtest_{timestamp}_data_manifest.json"

    def _write() -> None:
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    await asyncio.to_thread(_write)
    logger.info("backtest_data_manifest_written", path=str(path))
    return path
