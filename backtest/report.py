from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass, field, asdict
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.exceptions import BacktestError

from portfolio.tracker import PortfolioTracker

from backtest.data_manifest import write_data_manifest
from backtest.simulator import BacktestResult

logger = structlog.get_logger(__name__)

# Crypto markets trade 365 days/year (not 252, which is the US equity convention).

_CRYPTO_DAYS_PER_YEAR: int = 365

# Maps Timeframe string values to bars-per-day for annualization.
# Derived from the Timeframe enum in infrastructure/enums.py.
_TIMEFRAME_TO_BARS: dict[str, int] = {
    "1m": 1440,   # 24 * 60
    "5m": 288,    # 24 * 60 / 5
    "15m": 96,    # 24 * 60 / 15
    "30m": 48,    # 24 * 60 / 30
    "1h": 24,
    "4h": 6,
    "1d": 1,
    "1w": 1,     # Weekly treated as 1 bar/day (lowest resolution)
}


def _compute_annualization_factor(timeframes: list[str]) -> float:
    """Derive the annualization factor from the backtest's bar timeframe.

    Uses the **first** timeframe in the list (typically the primary/strategy
    timeframe) to compute ``bars_per_day``, then:

        factor = sqrt(bars_per_day * 365)

    Falls back to ``sqrt(365)`` (daily bars) when the timeframe string is
    empty, unrecognised, or the list is empty.
    """
    if not timeframes:
        logger.warning("annualization_factor_no_timeframes", fallback="daily")
        return math.sqrt(_CRYPTO_DAYS_PER_YEAR)

    tf_str = timeframes[0]
    bars_per_day = _TIMEFRAME_TO_BARS.get(tf_str)
    if bars_per_day is None:
        logger.warning(
            "annualization_factor_unrecognised_timeframe",
            timeframe=tf_str,
            fallback="daily",
        )
        return math.sqrt(_CRYPTO_DAYS_PER_YEAR)

    return math.sqrt(bars_per_day * _CRYPTO_DAYS_PER_YEAR)


@dataclass(frozen=True)
class BacktestReport:
    """Immutable backtest report with computed performance metrics.

    Units per field:

    **Equity-based metrics** (dollar / percentage):
        ``total_return_pct``  — total return as a percentage of starting equity.
        ``max_drawdown_pct``  — maximum peak-to-trough drawdown in percent.
        ``sharpe_ratio``      — annualised Sharpe ratio (unitless).
        ``sortino_ratio``     — annualised Sortino ratio (unitless).

    **Risk-normalised metrics** (R-multiples):
        ``win_rate``          — fraction of closed trades that were profitable.
        ``avg_win_r``         — average winning trade in R-multiples.
        ``avg_loss_r``        — average losing trade in R-multiples.
        ``profit_factor``     — gross profit / gross loss (R-multiples).
        ``expectancy``        — expected value per trade in R-multiples.
    """

    total_return_pct: Decimal
    max_drawdown_pct: Decimal
    sharpe_ratio: Decimal
    sortino_ratio: Decimal
    total_trades: int
    win_rate: Decimal
    avg_win_r: Decimal
    avg_loss_r: Decimal
    profit_factor: Decimal
    expectancy: Decimal
    total_fees_paid: Decimal
    equity_curve: list[Decimal]
    per_strategy: dict[str, dict] | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None:
            raise ValueError("BacktestReport.created_at must be timezone-aware (UTC)")


def _to_json_safe(obj: object) -> object:
    """Convert dataclass to JSON-safe dict with ``Decimal`` as ``str``."""
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, list):
        return [_to_json_safe(item) for item in obj]
    return obj


class BacktestReportGenerator:
    """Computes performance metrics from a ``BacktestResult`` and writes
    output files (CSV, JSON, HTML).
    """

    def __init__(self, config: N1V2Config, tracker: PortfolioTracker) -> None:
        self._config = config
        self._report_dir = Path(config.backtest.reports_dir)
        self._report_dir.mkdir(parents=True, exist_ok=True)
        self._tracker = tracker

    async def generate(self, result: BacktestResult) -> BacktestReport:
        """Compute all metrics from *result* and write output files.

        Args:
            result: The result of a completed backtest run.

        Returns:
            A ``BacktestReport`` with all computed metrics.

        Raises:
            BacktestError: If ``result.snapshots`` is empty.
        """
        if not result.snapshots:
            raise BacktestError(
                "Cannot generate report: result.snapshots is empty",
                retryable=False,
            )

        snapshots = result.snapshots
        equity_curve = [s.equity for s in snapshots]

        annualization_factor = _compute_annualization_factor(result.timeframes)

        total_return_pct = self._compute_total_return(equity_curve)
        max_drawdown_pct = self._compute_max_drawdown(equity_curve)
        sharpe_ratio = self._compute_sharpe(equity_curve, annualization_factor)
        sortino_ratio = self._compute_sortino(equity_curve, annualization_factor)

        trade_stats = self._compute_trade_stats()

        per_strategy = self._compute_per_strategy_stats()

        report = BacktestReport(
            total_return_pct=total_return_pct,
            max_drawdown_pct=max_drawdown_pct,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            total_trades=trade_stats["total_trades"],
            win_rate=trade_stats["win_rate"],
            avg_win_r=trade_stats["avg_win_r"],
            avg_loss_r=trade_stats["avg_loss_r"],
            profit_factor=trade_stats["profit_factor"],
            expectancy=trade_stats["expectancy"],
            total_fees_paid=self._tracker.get_total_fees_paid(),
            equity_curve=equity_curve,
            per_strategy=per_strategy,
        )

        await self._write_outputs(result, report)
        return report

    # ------------------------------------------------------------------
    # Trade statistics from R-multiple history
    # ------------------------------------------------------------------

    def _compute_trade_stats(self) -> dict:
        r_history = self._tracker.get_r_history()
        if not r_history:
            return {
                "total_trades": 0,
                "win_rate": Decimal("0"),
                "avg_win_r": Decimal("0"),
                "avg_loss_r": Decimal("0"),
                "expectancy": Decimal("0"),
                "profit_factor": Decimal("0"),
            }
        wins = [r for r in r_history if r > Decimal("0")]
        losses = [r for r in r_history if r <= Decimal("0")]
        total = len(r_history)
        win_rate = Decimal(len(wins)) / Decimal(total)
        avg_win = sum(wins) / Decimal(len(wins)) if wins else Decimal("0")
        avg_loss = sum(losses) / Decimal(len(losses)) if losses else Decimal("0")
        expectancy = (win_rate * avg_win) + ((Decimal("1") - win_rate) * avg_loss)
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > Decimal("0")
            else Decimal("999")  # sentinel: no losses recorded, uncapped upside
        )
        return {
            "total_trades": total,
            "win_rate": win_rate,
            "avg_win_r": avg_win,
            "avg_loss_r": avg_loss,
            "expectancy": expectancy,
            "profit_factor": profit_factor,
        }

    def _compute_per_symbol_stats(self) -> dict[str, dict]:
        """Compute per-symbol breakdown from closed trade records.

        Returns a dict keyed by symbol, each containing:
        total_trades, win_rate, avg_win_r, avg_loss_r, profit_factor,
        expectancy, total_pnl.
        """
        trades = self._tracker.get_closed_trades()
        if not trades:
            return {}

        by_symbol: dict[str, dict] = {}
        for t in trades:
            sym = t["symbol"]
            if sym not in by_symbol:
                by_symbol[sym] = {"wins": [], "losses": [], "pnl": Decimal("0")}
            r = Decimal(t["r_multiple"])
            pnl = Decimal(t["pnl"])
            by_symbol[sym]["pnl"] += pnl
            if r > Decimal("0"):
                by_symbol[sym]["wins"].append(r)
            else:
                by_symbol[sym]["losses"].append(abs(r))

        result: dict[str, dict] = {}
        for sym, data in by_symbol.items():
            wins = data["wins"]
            losses = data["losses"]
            total = len(wins) + len(losses)
            win_rate = Decimal(len(wins)) / Decimal(total) if total > 0 else Decimal("0")
            avg_win = sum(wins) / Decimal(len(wins)) if wins else Decimal("0")
            avg_loss = sum(losses) / Decimal(len(losses)) if losses else Decimal("0")
            expectancy = (win_rate * avg_win) - ((Decimal("1") - win_rate) * avg_loss)
            gross_profit = sum(wins)
            gross_loss = sum(losses)
            profit_factor = (
                gross_profit / gross_loss if gross_loss > Decimal("0")
                else Decimal("999")
            )
            result[sym] = {
                "total_trades": total,
                "win_rate": win_rate,
                "avg_win_r": avg_win,
                "avg_loss_r": avg_loss,
                "profit_factor": profit_factor,
                "expectancy": expectancy,
                "total_pnl": data["pnl"],
            }

        return result

    def _compute_per_strategy_stats(self) -> dict[str, dict]:
        """Compute per-strategy breakdown from closed trade records.

        Returns a dict keyed by strategy_id, each containing:
        total_trades, win_rate, avg_win_r, avg_loss_r, profit_factor,
        expectancy, total_pnl.

        Includes strategies with zero closed trades (seeded from config)
        so the caller can see which strategies never traded.
        """
        # Seed from enabled strategies so strategies that never trade
        # still appear in the breakdown with zeroed metrics.
        # enabled_strategies are FQCNs (e.g. "strategy.impls.rsi.RSIStrategy")
        # but strategy_id in closed trades is the short class name (e.g. "RSIStrategy").
        known_strategies: list[str] = []
        try:
            for fqcn in self._config.strategy.enabled_strategies:
                known_strategies.append(fqcn.rsplit(".", 1)[-1])
        except Exception:
            pass

        trades = self._tracker.get_closed_trades()
        if not trades and not known_strategies:
            return {}

        by_strategy: dict[str, dict] = {}
        for sid in known_strategies:
            by_strategy[sid] = {"wins": [], "losses": [], "pnl": Decimal("0")}

        for t in trades:
            sid = t.get("strategy_id", "unknown")
            if sid not in by_strategy:
                by_strategy[sid] = {"wins": [], "losses": [], "pnl": Decimal("0")}
            r = Decimal(t["r_multiple"])
            pnl = Decimal(t["pnl"])
            by_strategy[sid]["pnl"] += pnl
            if r > Decimal("0"):
                by_strategy[sid]["wins"].append(r)
            else:
                by_strategy[sid]["losses"].append(abs(r))

        result: dict[str, dict] = {}
        for sid, data in by_strategy.items():
            wins = data["wins"]
            losses = data["losses"]
            total = len(wins) + len(losses)
            win_rate = Decimal(len(wins)) / Decimal(total) if total > 0 else Decimal("0")
            avg_win = sum(wins) / Decimal(len(wins)) if wins else Decimal("0")
            avg_loss = sum(losses) / Decimal(len(losses)) if losses else Decimal("0")
            expectancy = (win_rate * avg_win) - ((Decimal("1") - win_rate) * avg_loss)
            gross_profit = sum(wins)
            gross_loss = sum(losses)
            profit_factor = (
                gross_profit / gross_loss if gross_loss > Decimal("0")
                else Decimal("999")
            )
            result[sid] = {
                "total_trades": total,
                "win_rate": win_rate,
                "avg_win_r": avg_win,
                "avg_loss_r": avg_loss,
                "profit_factor": profit_factor,
                "expectancy": expectancy,
                "total_pnl": data["pnl"],
            }

        return result

    # ------------------------------------------------------------------
    # Metric computations (all Decimal, pure Python)
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_total_return(equity_curve: list[Decimal]) -> Decimal:
        initial = equity_curve[0]
        final = equity_curve[-1]
        if initial == Decimal("0"):
            return Decimal("0")
        return (final - initial) / initial * Decimal("100")

    @staticmethod
    def _compute_max_drawdown(equity_curve: list[Decimal]) -> Decimal:
        peak = equity_curve[0]
        max_dd = Decimal("0")
        for equity in equity_curve:
            if equity > peak:
                peak = equity
            drawdown = (peak - equity) / peak * Decimal("100") if peak > Decimal("0") else Decimal("0")
            if drawdown > max_dd:
                max_dd = drawdown
        return max_dd

    @staticmethod
    def _compute_sharpe(
        equity_curve: list[Decimal],
        annualization_factor: float,
    ) -> Decimal:
        """Annualised Sharpe ratio.

        Uses ``float`` internally for the mean/std calculation (standard
        financial practice), then converts the result to ``Decimal``.

        Parameters
        ----------
        equity_curve:
            Sequential equity values (one per bar).
        annualization_factor:
            ``sqrt(bars_per_day * 365)`` derived from the actual bar
            frequency of the backtest run.
        """
        if len(equity_curve) < 2:
            return Decimal("0")
        returns = [
            float((equity_curve[i + 1] - equity_curve[i]) / equity_curve[i])
            for i in range(len(equity_curve) - 1)
            if equity_curve[i] != Decimal("0")
        ]
        if not returns:
            return Decimal("0")
        mean_r = sum(returns) / len(returns)
        variance = sum((r - mean_r) ** 2 for r in returns) / len(returns)
        std = math.sqrt(variance)
        if std == 0.0:
            return Decimal("0")
        sharpe = mean_r / std * annualization_factor
        return Decimal(str(round(sharpe, 6)))

    @staticmethod
    def _compute_sortino(
        equity_curve: list[Decimal],
        annualization_factor: float,
    ) -> Decimal:
        """Annualised Sortino ratio (downside deviation only).

        Uses ``float`` internally for the mean/std calculation, then
        converts the result to ``Decimal``.

        Parameters
        ----------
        equity_curve:
            Sequential equity values (one per bar).
        annualization_factor:
            ``sqrt(bars_per_day * 365)`` derived from the actual bar
            frequency of the backtest run.
        """
        if len(equity_curve) < 2:
            return Decimal("0")
        returns = [
            float((equity_curve[i + 1] - equity_curve[i]) / equity_curve[i])
            for i in range(len(equity_curve) - 1)
            if equity_curve[i] != Decimal("0")
        ]
        if not returns:
            return Decimal("0")
        mean_r = sum(returns) / len(returns)
        negative = [r for r in returns if r < 0]
        if not negative:
            return Decimal("0")
        downside_var = sum(r ** 2 for r in negative) / len(returns)
        downside_std = math.sqrt(downside_var)
        if downside_std == 0.0:
            return Decimal("0")
        sortino = mean_r / downside_std * annualization_factor
        return Decimal(str(round(sortino, 6)))

    # ------------------------------------------------------------------
    # Output writers
    # ------------------------------------------------------------------

    async def _write_outputs(
        self,
        result: BacktestResult,
        report: BacktestReport,
    ) -> None:
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        csv_path = self._report_dir / f"backtest_{timestamp}.csv"
        json_path = self._report_dir / f"backtest_{timestamp}.json"
        html_path = self._report_dir / f"backtest_{timestamp}.html"

        # CSV — one row per bar with equity and drawdown
        csv_lines = ["bar_index,equity,drawdown_pct"]
        peak = result.snapshots[0].equity if result.snapshots else Decimal("0")
        for idx, snap in enumerate(result.snapshots):
            if snap.equity > peak:
                peak = snap.equity
            dd = (
                (peak - snap.equity) / peak * Decimal("100")
                if peak > Decimal("0")
                else Decimal("0")
            )
            csv_lines.append(f"{idx},{snap.equity},{dd}")

        await asyncio_to_thread_write(csv_path, "\n".join(csv_lines))

        # JSON — full report with Decimal as str
        json_data = {
            "result": {
                "snapshots": [
                    {
                        "balance": str(s.balance),
                        "equity": str(s.equity),
                        "used_margin": str(s.used_margin),
                        "free_margin": str(s.free_margin),
                        "timestamp": s.timestamp.isoformat(),
                    }
                    for s in result.snapshots
                ],
                "start": result.start.isoformat(),
                "end": result.end.isoformat(),
                "symbols": result.symbols,
                "timeframes": result.timeframes,
                "total_bars": result.total_bars,
                "created_at": result.created_at.isoformat(),
            },
            "report": asdict(report),
            "per_symbol": self._compute_per_symbol_stats(),
            "per_strategy": self._compute_per_strategy_stats(),
            "closed_trades": self._tracker.get_closed_trades(),
        }
        await asyncio_to_thread_write(
            json_path,
            json.dumps(json_data, default=_to_json_safe, indent=2),
        )

        # HTML — inline CSS only
        html = self._build_html(result, report)
        await asyncio_to_thread_write(html_path, html)

        # Data-versioning manifest — ties this run to its exact data snapshot
        await write_data_manifest(
            self._config,
            result,
            self._report_dir,
            timestamp,
        )

        logger.info(
            "backtest_report_written",
            csv=str(csv_path),
            json=str(json_path),
            html=str(html_path),
            total_return_pct=str(report.total_return_pct),
            sharpe_ratio=str(report.sharpe_ratio),
            sortino_ratio=str(report.sortino_ratio),
            max_drawdown_pct=str(report.max_drawdown_pct),
            total_trades=report.total_trades,
            win_rate=str(report.win_rate),
            profit_factor=str(report.profit_factor),
            expectancy=str(report.expectancy),
        )

    def _build_html(
        self,
        result: BacktestResult,
        report: BacktestReport,
    ) -> str:
        rows = "\n".join(
            f"<tr><td>{i}</td><td>{s.equity}</td><td>{(s.timestamp.isoformat())}</td></tr>"
            for i, s in enumerate(result.snapshots)
        )

        per_symbol = self._compute_per_symbol_stats()
        per_symbol_rows = "\n".join(
            f"<tr><td>{sym}</td><td>{d['total_trades']}</td><td>{d['win_rate']:.2%}</td>"
            f"<td>{d['avg_win_r']}</td><td>{d['avg_loss_r']}</td>"
            f"<td>{d['profit_factor']}</td><td>{d['expectancy']:.4f}</td><td>{d['total_pnl']}</td></tr>"
            for sym, d in sorted(per_symbol.items())
        )
        if not per_symbol_rows:
            per_symbol_rows = "<tr><td colspan='8'>No closed trades</td></tr>"

        per_strategy = self._compute_per_strategy_stats()
        per_strategy_rows = "\n".join(
            f"<tr><td>{sid}</td><td>{d['total_trades']}</td><td>{d['win_rate']:.2%}</td>"
            f"<td>{d['avg_win_r']}</td><td>{d['avg_loss_r']}</td>"
            f"<td>{d['profit_factor']}</td><td>{d['expectancy']:.4f}</td><td>{d['total_pnl']}</td></tr>"
            for sid, d in sorted(per_strategy.items())
        )
        if not per_strategy_rows:
            per_strategy_rows = "<tr><td colspan='8'>No closed trades</td></tr>"

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Backtest Report — {result.start.date()} to {result.end.date()}</title>
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; background: #f5f7fa; color: #1a1a2e; padding: 2rem; }}
h1 {{ font-size: 1.5rem; margin-bottom: 0.5rem; }}
h2 {{ font-size: 1.2rem; margin: 1.5rem 0 0.5rem; color: #16213e; }}
.summary {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 1rem; margin-bottom: 2rem; }}
.card {{ background: #fff; border-radius: 8px; padding: 1rem; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
.card .label {{ font-size: 0.75rem; text-transform: uppercase; color: #6c757d; margin-bottom: 0.25rem; }}
.card .value {{ font-size: 1.25rem; font-weight: 600; }}
.positive {{ color: #28a745; }}
.negative {{ color: #dc3545; }}
table {{ width: 100%; border-collapse: collapse; background: #fff; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
th, td {{ padding: 0.5rem 0.75rem; text-align: left; border-bottom: 1px solid #e9ecef; }}
th {{ background: #16213e; color: #fff; font-size: 0.8rem; text-transform: uppercase; }}
tr:hover {{ background: #f8f9fa; }}
</style>
</head>
<body>
<h1>Backtest Report</h1>
<p style="color:#6c757d;">{result.start.date()} → {result.end.date()} &middot; {result.total_bars} bars &middot; {", ".join(result.symbols)} ({", ".join(result.timeframes)})</p>

<h2>Equity-Based Metrics</h2>
<div class="summary">
<div class="card"><div class="label">Total Return</div><div class="value {'positive' if report.total_return_pct >= 0 else 'negative'}">{report.total_return_pct:.2f}%</div></div>
<div class="card"><div class="label">Max Drawdown</div><div class="value negative">{report.max_drawdown_pct:.2f}%</div></div>
<div class="card"><div class="label">Sharpe Ratio</div><div class="value">{report.sharpe_ratio}</div></div>
<div class="card"><div class="label">Sortino Ratio</div><div class="value">{report.sortino_ratio}</div></div>
</div>

<h2>Risk-Normalized Metrics (R-multiples)</h2>
<div class="summary">
<div class="card"><div class="label">Total Trades</div><div class="value">{report.total_trades}</div></div>
<div class="card"><div class="label">Win Rate</div><div class="value">{report.win_rate:.2%}</div></div>
<div class="card"><div class="label">Avg Win R</div><div class="value positive">{report.avg_win_r} R</div></div>
<div class="card"><div class="label">Avg Loss R</div><div class="value negative">{report.avg_loss_r} R</div></div>
<div class="card"><div class="label">Profit Factor</div><div class="value">{report.profit_factor}</div></div>
<div class="card"><div class="label">Expectancy</div><div class="value {'positive' if report.expectancy >= 0 else 'negative'}">{report.expectancy:.4f} R</div></div>
</div>

<h2>Equity Curve</h2>
<table>
<thead><tr><th>Bar</th><th>Equity</th><th>Timestamp</th></tr></thead>
<tbody>
{rows}
</tbody>
</table>

<h2>Per-Symbol Breakdown</h2>
<table>
<thead><tr><th>Symbol</th><th>Trades</th><th>Win Rate</th><th>Avg Win (R)</th><th>Avg Loss (R)</th><th>Profit Factor</th><th>Expectancy (R)</th><th>Total PnL</th></tr></thead>
<tbody>
{per_symbol_rows}
</tbody>
</table>

<h2>Per-Strategy Breakdown</h2>
<table>
<thead><tr><th>Strategy</th><th>Trades</th><th>Win Rate</th><th>Avg Win (R)</th><th>Avg Loss (R)</th><th>Profit Factor</th><th>Expectancy (R)</th><th>Total PnL</th></tr></thead>
<tbody>
{per_strategy_rows}
</tbody>
</table>
</body>
</html>"""


async def asyncio_to_thread_write(path: Path, content: str) -> None:
    """Write *content* to *path* in a thread to avoid blocking the event loop."""

    def _write() -> None:
        path.write_text(content, encoding="utf-8")

    await asyncio.to_thread(_write)
