from __future__ import annotations

"""Provenance manifest for model artifacts — sidecar JSON per ``.joblib``.

Mirrors ``backtest/data_manifest.py`` and ``refactor-baseline-manifest.json``
(R0) but for offline training artifacts. One manifest per artifact
(``<name>.manifest.json`` alongside ``<name>.joblib``) so hashes and
metrics stay atomic and future artifacts need no merge logic.

Never imported during LIVE or PAPER trading — offline only.
"""

import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

_HASH_CHUNK_BYTES: int = 1024 * 1024
_MANIFEST_VERSION: int = 1

# Keep in sync with ``ml/training/trainer.py`` hyperparameters.
_REGIME_PARAMS: dict[str, Any] = {
    "model": "RandomForestClassifier",
    "n_estimators": 100,
    "max_depth": 10,
    "random_state": 42,
    "n_jobs": -1,
}
_SIGNAL_PARAMS: dict[str, Any] = {
    "model": "RandomForestClassifier",
    "n_estimators": 100,
    "max_depth": 8,
    "random_state": 42,
    "n_jobs": -1,
    "class_weight": "balanced",
}


def git_commit_hash(*, short: bool = True) -> str:
    """Return git commit hash, or ``\"unknown\"`` if git is unavailable."""
    flag = "--short" if short else "--verify"
    args = ["git", "rev-parse", flag, "HEAD"] if not short else ["git", "rev-parse", "--short", "HEAD"]
    try:
        out = subprocess.check_output(args, stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _sha256_file(path: Path) -> str | None:
    """SHA-256 of *path*, or ``None`` if file missing/unreadable."""
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            while chunk := fh.read(_HASH_CHUNK_BYTES):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _env_dependencies() -> dict[str, str]:
    """Probe key env versions — mirrors R0 ``environment.dependencies``."""
    deps: dict[str, str] = {}
    # ponytail: stdlib only, no new dep
    try:
        import importlib.metadata as _md  # py3.12+

        for dist in ("numpy", "pandas", "scikit-learn", "pydantic", "pyarrow", "ccxt", "structlog", "ta", "scipy"):
            try:
                deps[dist.replace("-", "_")] = _md.version(dist)
            except _md.PackageNotFoundError:
                deps[dist.replace("-", "_")] = "unknown"
    except Exception:
        deps["probe_error"] = "unknown"
    deps["python_version"] = platform.python_version()
    return deps


def _config_hashes(config: Any | None) -> dict[str, Any]:
    """Hash config like R0: sha256(json.dumps(model_dump(mode='json'), sort_keys=True))."""
    if config is None:
        return {"raw_file_sha256": None, "resolved_sha256": None, "ml": None}
    # resolved hash
    try:
        dump = config.model_dump(mode="json")
        resolved = hashlib.sha256(json.dumps(dump, sort_keys=True, indent=2, default=str).encode()).hexdigest()
    except Exception:
        resolved = None
    # raw file hash if default config exists
    raw = None
    try:
        raw_path = Path("config/default.json")
        if raw_path.is_file():
            raw = _sha256_file(raw_path)
    except Exception:
        raw = None
    ml_vals: dict[str, Any] | None = None
    try:
        ml = getattr(config, "ml", None)
        if ml is not None:
            ml_vals = {
                "label_forward_bars": getattr(ml, "label_forward_bars", None),
                "label_return_threshold": getattr(ml, "label_return_threshold", None),
                "regime_adx_threshold": getattr(ml, "regime_adx_threshold", None),
                "regime_volatility_threshold": getattr(ml, "regime_volatility_threshold", None),
            }
    except Exception:
        ml_vals = None
    return {"raw_file_sha256": raw, "resolved_sha256": resolved, "ml": ml_vals}


def _training_data_section(
    dataset: Any | None,
    data_dir: str | None,
    timeframe: str | None,
) -> dict[str, Any]:
    """Build training_data section — honest nulls if unknowable."""
    if dataset is None:
        return {
            "timeframe": timeframe,
            "data_dir": data_dir,
            "symbol_count": None,
            "sample_count": None,
            "feature_count": 21,
            "feature_names": None,
            "files": None,
        }
    feature_names = getattr(dataset, "feature_names", None)
    # Ponytail: don't scan filesystem unless data_dir is provided — dataset already knows counts
    files: list[dict[str, Any]] | None = None
    if data_dir is not None and timeframe is not None:
        try:
            import glob

            pattern = str(Path(data_dir) / "**/*.parquet")
            matched: list[Path] = []
            for p in glob.glob(pattern, recursive=True):
                pp = Path(p)
                if pp.stem == timeframe:
                    matched.append(pp)
            if matched:
                files = []
                for pp in matched:
                    sha = _sha256_file(pp)
                    # best-effort row count without hard dep on pandas at import time
                    row_count: int | None = None
                    try:
                        import pandas as pd  # type: ignore[import-untyped]

                        df = pd.read_parquet(pp, columns=["timestamp"])
                        row_count = int(len(df))
                    except Exception:
                        row_count = None
                    files.append({"path": str(pp), "sha256": sha, "row_count": row_count})
        except Exception:
            files = None
    return {
        "timeframe": getattr(dataset, "timeframe", timeframe),
        "data_dir": data_dir,
        "symbol_count": getattr(dataset, "symbol_count", None),
        "sample_count": getattr(dataset, "sample_count", None),
        "feature_count": 21,
        "feature_names": feature_names,
        "files": files,
    }


def build_artifact_manifest(
    *,
    artifact_path: str | Path,
    artifact_name: str,
    config: Any | None = None,
    dataset: Any | None = None,
    data_dir: str | None = None,
    timeframe: str | None = None,
    regime_metrics: Any | None = None,
    signal_metrics: Any | None = None,
    created_at: datetime | None = None,
) -> dict[str, Any]:
    """Build a single artifact's provenance manifest dict.

    All ``None`` carriers become ``null`` in JSON — no fabrication.
    """
    ap = Path(artifact_path)
    sha = _sha256_file(ap)
    size: int | None = None
    try:
        size = ap.stat().st_size if ap.is_file() else None
    except OSError:
        size = None

    now = created_at if created_at is not None else datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)

    # git hashes — call twice, cheap
    short_hash = git_commit_hash(short=True)
    full_hash: str | None
    try:
        full_hash = git_commit_hash(short=False)
        if full_hash == "unknown":
            full_hash = None
    except Exception:
        full_hash = None

    cfg = _config_hashes(config)
    training_data = _training_data_section(dataset, data_dir, timeframe)

    # evaluation — accept dataclass or dict; emit null if absent
    def _eval_block(m: Any | None) -> Any:
        if m is None:
            return None
        if isinstance(m, dict):
            return m
        # dataclass with known fields
        out: dict[str, Any] = {}
        for k in ("accuracy", "roc_auc_ovr", "roc_auc", "class_distribution", "positive_rate", "test_samples"):
            if hasattr(m, k):
                out[k] = getattr(m, k)
        return out or None

    # Choose the right eval per artifact name
    if artifact_name == "regime_classifier":
        evaluation = _eval_block(regime_metrics)
    elif artifact_name == "signal_filter":
        evaluation = _eval_block(signal_metrics)
    else:
        # generic: include both if present
        evaluation = {"regime": _eval_block(regime_metrics), "signal": _eval_block(signal_metrics)}

    return {
        "manifest_type": "model_artifact",
        "manifest_version": _MANIFEST_VERSION,
        "artifact": {
            "name": artifact_name,
            "filename": ap.name,
            "path": str(ap),
            "sha256": sha,
            "size_bytes": size,
        },
        "created_at": now.isoformat(),
        "git_commit": short_hash,
        "git_commit_full": full_hash,
        "environment": _env_dependencies(),
        "config": {
            "raw_file_sha256": cfg["raw_file_sha256"],
            "resolved_sha256": cfg["resolved_sha256"],
            "resolved_sha256_definition": "SHA-256 of json.dumps(config.model_dump(mode='json'), sort_keys=True, indent=2, default=str)",
            "ml": cfg["ml"],
            "hyperparameters": {
                "regime_classifier": _REGIME_PARAMS,
                "signal_filter": _SIGNAL_PARAMS,
            },
        },
        "training_data": training_data,
        "evaluation": evaluation,
    }


def write_manifest(manifest: dict[str, Any], manifest_path: str | Path) -> Path:
    """Write *manifest* as pretty JSON to *manifest_path*; return Path."""
    p = Path(manifest_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    logger.info("model_manifest_written", path=str(p), artifact=manifest.get("artifact", {}).get("name"))
    return p
