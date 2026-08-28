from __future__ import annotations

import asyncio
import json
import os
from dataclasses import asdict
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.types import OHLCV
from notifier.formatter import COLOR_CRITICAL, COLOR_INFO, COLOR_WARNING

logger = structlog.get_logger(__name__)

_PAPER_STATE_DIR = Path(__file__).parent.parent / "state"
_PAPER_STATE_FILE = _PAPER_STATE_DIR / "paper_state.json"


def _write_json_atomic(tmp_path: Path, final_path: Path, data: dict[str, Any]) -> None:
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    os.replace(str(tmp_path), str(final_path))


def _read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)  # type: ignore[no-any-return]


class AlertingCoordinator:
    """Owns alert de-duplication latches and paper persistence / reporting.

    Composed by :class:`core.bot_engine.BotEngine` — one instance per engine.
    ``_today_trades`` is **not** owned here; the caller passes the live list
    into :meth:`maybe_fire_daily_summary` each invocation.
    """

    def __init__(
        self,
        config: N1V2Config,
        portfolio_tracker: Any,  # noqa: ANN401 — PortfolioTracker (avoid cycle)
        mode: TradingMode,
        notifier: Any | None = None,  # noqa: ANN401 — DiscordWebhookNotifier
    ) -> None:
        self._config = config
        self._portfolio_tracker = portfolio_tracker
        self._mode = mode
        self._notifier = notifier
        self._drawdown_warn_emitted: bool = False
        self._last_daily_summary_date: date | None = None

    # ------------------------------------------------------------------
    # Embed / transport
    # ------------------------------------------------------------------

    def build_alert_embed(
        self,
        event_type: str,
        symbol: str,
        equity: Decimal,
        extra_fields: list[dict[str, object]] | None = None,
        color: int = COLOR_INFO,
    ) -> dict[str, Any]:
        fields: list[dict[str, object]] = [
            {"name": "Event", "value": event_type, "inline": True},
            {"name": "Symbol", "value": symbol, "inline": True},
            {"name": "Equity", "value": f"{equity:.6f}", "inline": True},
        ]
        if extra_fields:
            fields.extend(extra_fields)
        return {
            "title": f"Paper Alert — {event_type} — {symbol}",
            "color": color,
            "fields": fields,
            "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "footer": {"text": "N1V2 Paper Trading"},
        }

    # Backwards-compat alias for BotEngine's old private name
    def _build_alert_embed(self, *args: Any, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        return self.build_alert_embed(*args, **kwargs)

    def fire_paper_alert(
        self,
        event_type: str,
        symbol: str,
        equity: Decimal,
        extra_fields: list[dict[str, object]] | None = None,
        color: int = COLOR_INFO,
    ) -> None:
        if self._mode != TradingMode.PAPER:
            return
        if self._notifier is None:
            return
        webhook_url = self._config.notifier.discord_webhook_url
        if not webhook_url:
            return
        if not self._config.notifier.enabled:
            return

        embed = self.build_alert_embed(
            event_type=event_type,
            symbol=symbol,
            equity=equity,
            extra_fields=extra_fields,
            color=color,
        )

        async def _send_and_log() -> None:
            try:
                assert self._notifier is not None  # noqa: S101 — guarded above, narrow for mypy
                await self._notifier.send(embed)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "paper_alert_send_failed",
                    event_type=event_type,
                    symbol=symbol,
                    error=str(exc),
                )

        try:
            asyncio.create_task(_send_and_log())
        except RuntimeError:
            logger.debug("paper_alert_skipped_no_loop", event_type=event_type, symbol=symbol)

    def _fire_paper_alert(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        return self.fire_paper_alert(*args, **kwargs)

    # ------------------------------------------------------------------
    # Drawdown warning
    # ------------------------------------------------------------------

    async def check_drawdown_warning(self, bars: list[OHLCV]) -> None:
        try:
            max_dd_pct = self._config.risk.max_drawdown_pct
            if max_dd_pct <= Decimal("0"):
                return
            warn_threshold = max_dd_pct * Decimal("0.5")

            snapshot = await self._portfolio_tracker.snapshot()
            peak = self._portfolio_tracker.peak_equity
            if peak <= Decimal("0"):
                return

            current_dd_pct = (peak - snapshot.equity) / peak * Decimal("100")

            if current_dd_pct >= warn_threshold:
                if not self._drawdown_warn_emitted:
                    self._drawdown_warn_emitted = True
                    logger.warning(
                        "drawdown_warning",
                        current_dd_pct=f"{current_dd_pct:.4f}",
                        warn_threshold_pct=f"{warn_threshold:.4f}",
                        max_dd_pct=f"{max_dd_pct:.4f}",
                        equity=str(snapshot.equity),
                        peak=str(peak),
                    )
                    primary_symbol = bars[0].symbol if bars else "PORTFOLIO"
                    self.fire_paper_alert(
                        event_type="drawdown_warning",
                        symbol=primary_symbol,
                        equity=snapshot.equity,
                        extra_fields=[
                            {"name": "Current DD %", "value": f"{current_dd_pct:.4f}", "inline": True},
                            {"name": "Warn Threshold %", "value": f"{warn_threshold:.4f}", "inline": True},
                            {"name": "Max DD %", "value": f"{max_dd_pct:.4f}", "inline": True},
                            {"name": "Peak Equity", "value": f"{peak:.6f}", "inline": True},
                        ],
                        color=COLOR_WARNING,
                    )
            else:
                self._drawdown_warn_emitted = False
        except Exception:  # noqa: BLE001
            logger.exception("drawdown_check_failed")

    async def _check_drawdown_warning(self, bars: list[OHLCV]) -> None:
        await self.check_drawdown_warning(bars)

    # ------------------------------------------------------------------
    # Daily summary — OQ-R1-2 fix: _last_daily_summary_date set only inside PAPER branch
    # ------------------------------------------------------------------

    async def maybe_fire_daily_summary(
        self,
        bars: list[OHLCV],
        today_trades: list[bool],
    ) -> None:
        if self._mode != TradingMode.PAPER:
            return
        if not bars:
            return
        today = datetime.now(UTC).date()
        if self._last_daily_summary_date == today:
            return
        self._last_daily_summary_date = today

        try:
            today_trades.clear()
            now_utc = datetime.now(UTC)

            snapshot = await self._portfolio_tracker.snapshot()
            peak = self._portfolio_tracker.peak_equity
            open_positions = await self._portfolio_tracker.get_open_positions()

            if peak > Decimal("0"):
                drawdown_pct = (peak - snapshot.equity) / peak * Decimal("100")
                drawdown_pct_str = f"{drawdown_pct:.4f}"
            else:
                drawdown_pct_str = "0.0000"

            r_history = self._portfolio_tracker.get_r_history()
            total_trades = len(r_history)
            trades_today = len(today_trades)
            wins_today = sum(today_trades)
            if trades_today > 0:
                win_rate_today = f"{(Decimal(wins_today) / Decimal(trades_today) * Decimal('100')):.2f}"
            else:
                win_rate_today = "N/A"

            primary_symbol = bars[0].symbol if bars else "PORTFOLIO"
            logger.info(
                "daily_summary",
                equity=str(snapshot.equity),
                peak_equity=str(peak),
                drawdown_pct=drawdown_pct_str,
                open_positions=len(open_positions),
                trades_today=trades_today,
                win_rate_today=win_rate_today,
                total_trades=total_trades,
                timestamp=now_utc.isoformat(),
            )
            self.fire_paper_alert(
                event_type="daily_summary",
                symbol=primary_symbol,
                equity=snapshot.equity,
                extra_fields=[
                    {"name": "Equity", "value": f"{snapshot.equity:.6f}", "inline": True},
                    {"name": "Peak Equity", "value": f"{peak:.6f}", "inline": True},
                    {"name": "Drawdown %", "value": drawdown_pct_str, "inline": True},
                    {"name": "Open Positions", "value": str(len(open_positions)), "inline": True},
                    {"name": "Trades Today", "value": str(trades_today), "inline": True},
                    {"name": "Win Rate Today", "value": win_rate_today, "inline": True},
                    {"name": "Total Trades", "value": str(total_trades), "inline": True},
                    {"name": "Timestamp", "value": now_utc.isoformat().replace("+00:00", "Z"), "inline": False},
                ],
                color=COLOR_INFO,
            )
        except Exception:  # noqa: BLE001
            logger.exception("daily_summary_failed")

    async def _maybe_fire_daily_summary(self, bars: list[OHLCV], today_trades: list[bool] | None = None) -> None:
        # Compat shim: BotEngine's old signature had no today_trades arg; allow None for direct tests that omit it
        if today_trades is None:
            today_trades = []
        await self.maybe_fire_daily_summary(bars, today_trades)

    # ------------------------------------------------------------------
    # Paper persistence
    # ------------------------------------------------------------------

    async def save_paper_state(self) -> None:
        if self._mode != TradingMode.PAPER:
            return
        try:
            snapshot = await self._portfolio_tracker.snapshot()
            positions = await self._portfolio_tracker.get_open_positions()

            state: dict[str, Any] = {
                "equity": str(snapshot.equity),
                "cash": str(snapshot.balance),
                "positions": [
                    {
                        "symbol": p.symbol,
                        "side": p.side.name,
                        "quantity": str(p.quantity),
                        "entry_price": str(p.entry_price),
                        "stop_loss": str(p.stop_loss),
                        "take_profit": str(p.take_profit),
                        "entry_fee": str(p.entry_fee),
                        "bars_held": p.entry_bar_index,
                    }
                    for p in positions.values()
                ],
                "timestamp": datetime.now(UTC).isoformat(),
                "mode": "paper",
            }

            _PAPER_STATE_DIR.mkdir(parents=True, exist_ok=True)
            tmp_path = _PAPER_STATE_FILE.with_suffix(".json.tmp")
            await asyncio.to_thread(_write_json_atomic, tmp_path, _PAPER_STATE_FILE, state)

            logger.debug(
                "paper_state_saved",
                position_count=len(state["positions"]),
                equity=state["equity"],
            )
        except Exception:  # noqa: BLE001
            logger.exception("paper_state_save_failed")

    async def _save_paper_state(self) -> None:
        await self.save_paper_state()

    async def load_paper_state(self) -> None:
        if self._mode != TradingMode.PAPER:
            return
        if not _PAPER_STATE_FILE.exists():
            return
        try:
            raw: dict[str, Any] = await asyncio.to_thread(_read_json, _PAPER_STATE_FILE)

            cash = Decimal(raw["cash"])
            from infrastructure.enums import SignalType
            from infrastructure.types import BarIndex, WallClockTime
            from portfolio.snapshot import Position

            restored_positions: dict[str, Position] = {}

            for pos_data in raw.get("positions", []):
                try:
                    side = SignalType[pos_data["side"]]
                    position = Position(
                        symbol=pos_data["symbol"],
                        side=side,
                        quantity=Decimal(pos_data["quantity"]),
                        entry_price=Decimal(pos_data["entry_price"]),
                        current_price=Decimal(pos_data["entry_price"]),
                        unrealized_pnl=Decimal("0"),
                        stop_loss=Decimal(pos_data["stop_loss"]),
                        take_profit=Decimal(pos_data["take_profit"]),
                        opened_at=WallClockTime(datetime.now(UTC)),
                        entry_fee=Decimal(pos_data.get("entry_fee", "0")),
                        entry_bar_index=__import__("infrastructure.types", fromlist=["BarIndex"]).BarIndex(int(pos_data.get("bars_held") or 0)),
                    )
                    restored_positions[position.symbol] = position
                except (KeyError, ValueError, TypeError) as exc:
                    logger.warning(
                        "paper_state_position_restore_failed",
                        symbol=pos_data.get("symbol", "unknown"),
                        error=str(exc),
                    )
                    continue

            await self._portfolio_tracker.restore_state(restored_positions, cash)

            logger.warning(
                "paper_state_restored",
                position_count=len(restored_positions),
                equity=raw.get("equity", "0"),
            )
        except Exception:  # noqa: BLE001
            logger.exception("paper_state_load_failed")

    async def _load_paper_state(self) -> None:
        await self.load_paper_state()

    async def write_paper_report(self) -> None:
        if self._mode != TradingMode.PAPER:
            return

        r_history = self._portfolio_tracker.get_r_history()
        if not r_history:
            logger.warning("paper_report_skipped", reason="no_closed_trades")
            return

        try:
            from backtest.report import BacktestReport, BacktestReportGenerator, _compute_annualization_factor

            snapshot = await self._portfolio_tracker.snapshot()
            equity_curve = [snapshot.equity]

            generator = BacktestReportGenerator(
                config=self._config,
                tracker=self._portfolio_tracker,
            )
            trade_stats = generator._compute_trade_stats()
            _paper_tf = [tf.value for tf in self._config.strategy.timeframes]
            _paper_factor = _compute_annualization_factor(_paper_tf)
            report = BacktestReport(
                total_return_pct=BacktestReportGenerator._compute_total_return(equity_curve),
                max_drawdown_pct=BacktestReportGenerator._compute_max_drawdown(equity_curve),
                sharpe_ratio=BacktestReportGenerator._compute_sharpe(equity_curve, _paper_factor),
                sortino_ratio=BacktestReportGenerator._compute_sortino(equity_curve, _paper_factor),
                total_trades=trade_stats["total_trades"],
                win_rate=trade_stats["win_rate"],
                avg_win_r=trade_stats["avg_win_r"],
                avg_loss_r=trade_stats["avg_loss_r"],
                profit_factor=trade_stats["profit_factor"],
                expectancy=trade_stats["expectancy"],
                total_fees_paid=self._portfolio_tracker.get_total_fees_paid(),
                equity_curve=equity_curve,
            )

            reports_dir = Path(__file__).parent.parent / "reports"
            reports_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
            report_path = reports_dir / f"paper_report_{timestamp}.json"

            class _PaperReportEncoder(json.JSONEncoder):
                def default(self, o: object) -> object:  # noqa: ANN401
                    if isinstance(o, Decimal):
                        return str(o)
                    if isinstance(o, datetime):
                        return o.isoformat()
                    return super().default(o)

            report_data = asdict(report)
            await asyncio.to_thread(
                lambda: report_path.write_text(
                    json.dumps(report_data, cls=_PaperReportEncoder, indent=2),
                    encoding="utf-8",
                ),
            )

            logger.info(
                "paper_report_written",
                path=str(report_path),
                trades=len(r_history),
            )
        except Exception:  # noqa: BLE001
            logger.exception("paper_report_generation_failed")

    async def _write_paper_report(self) -> None:
        await self.write_paper_report()
