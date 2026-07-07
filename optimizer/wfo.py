from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal
from statistics import stdev

from backtest.report import BacktestReport
from infrastructure.enums import TradingMode
from infrastructure.exceptions import OptimizerError

# ---------------------------------------------------------------------------
# Walk-forward validation helpers for hyper-parameter optimisation
# ---------------------------------------------------------------------------

_N_FOLDS: int = 4
_VARIANCE_PENALTY: Decimal = Decimal("0.5")


def generate_folds(
    start: datetime,
    end: datetime,
    n_folds: int = _N_FOLDS,
) -> list[tuple[datetime, datetime]]:
    """Split the date range ``(start, end)`` into ``n_folds`` equal-width,
    contiguous, non-overlapping sub-windows.

    The last fold absorbs any remainder when the range does not divide
    evenly by *n_folds*.

    Parameters
    ----------
    start:
        Inclusive start of the full backtest window (UTC-aware).
    end:
        Exclusive end of the full backtest window (UTC-aware).
    n_folds:
        Number of folds to generate (must be >= 1).

    Returns
    -------
    list[tuple[datetime, datetime]]:
        A list of ``(fold_start, fold_end)`` tuples, each representing a
        contiguous, non-overlapping date sub-window.

    Raises
    ------
    OptimizerError:
        If ``start >= end`` or ``n_folds < 1``.
    """
    if start.tzinfo is None or end.tzinfo is None:
        raise OptimizerError(
            "generate_folds requires UTC-aware datetimes",
            retryable=False,
        )
    if start >= end:
        raise OptimizerError(
            "generate_folds requires start < end",
            retryable=False,
        )
    if n_folds < 1:
        raise OptimizerError(
            f"generate_folds requires n_folds >= 1, got {n_folds}",
            retryable=False,
        )

    total_seconds = int((end - start).total_seconds())
    if total_seconds <= 0:
        # Zero-length range — return a single fold for backward compatibility
        return [(start, end)]

    fold_seconds = total_seconds // n_folds
    remainder = total_seconds % n_folds

    folds: list[tuple[datetime, datetime]] = []
    current = start
    for i in range(n_folds):
        extra = 1 if i >= (n_folds - remainder) else 0
        fold_end = current + timedelta(seconds=fold_seconds + extra)
        folds.append((current, fold_end))
        current = fold_end

    return folds


def compute_composite(report: BacktestReport) -> Decimal:
    """Compute risk-adjusted composite score = Sharpe * (1 - DD%/100).

    Parameters
    ----------
    report:
        A completed backtest report with ``sharpe_ratio`` and
        ``max_drawdown_pct`` fields.

    Returns
    -------
    Decimal:
        The composite score.
    """
    return report.sharpe_ratio * (
        Decimal("1") - report.max_drawdown_pct / Decimal("100")
    )


def aggregate_scores(fold_scores: list[Decimal], variance_penalty: Decimal = _VARIANCE_PENALTY) -> Decimal:
    """Aggregate per-fold composite scores into a single trial score.

    ``trial_score = mean(fold_scores) - variance_penalty * stdev(fold_scores)``

    Uses sample standard deviation (``statistics.stdev``).  At least 2
    data points are required for a meaningful stdev; if fewer than 2
    scores are provided, the variance penalty is zero.

    Parameters
    ----------
    fold_scores:
        Per-fold composite scores (length >= 1).
    variance_penalty:
        Penalty multiplier applied to standard deviation.

    Returns
    -------
    Decimal:
        Aggregated trial score.
    """
    if not fold_scores:
        return Decimal("0")

    n = len(fold_scores)
    mean_s = sum(fold_scores) / Decimal(n)

    if n >= 2:
        # Compute sample standard deviation with Decimal arithmetic
        mean_f = float(mean_s)
        vals_f = [float(s) for s in fold_scores]
        sample_std = stdev(vals_f)
        penalty = Decimal(str(sample_std)) * variance_penalty
    else:
        penalty = Decimal("0")

    return mean_s - penalty