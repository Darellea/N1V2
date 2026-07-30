"""Minimal runner: Donchian bear 5-symbol TRAIN+TEST end-to-end (final check).

Imports helpers from train_test_wfo_probe.py and runs ONLY the bear/70-30
5-symbol full pipeline (10 train + 1 test + 1 default = 12 runs), avoiding
re-execution of the 100+ prior probe runs.

Run from repo root:
    python scripts/diagnostics/run_bear_5sym_e2e.py
"""
from __future__ import annotations

import asyncio
import random
import sys
import traceback
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import logging
import structlog

structlog.configure(
    processors=[structlog.processors.JSONRenderer()],
    wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING),
    logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
    cache_logger_on_first_use=True,
)

from scripts.diagnostics.train_test_wfo_probe import (  # noqa: E402
    _build_search_space,
    _split_train_test,
    _fmt_params,
    _f,
    _report_summary,
    _run_backtest,
)

_FIVE_SYMBOLS: list[str] = [
    "BTC/USDT", "ETH/USDT", "BNB/USDT", "ADA/USDT", "SOL/USDT",
]
_DONCHIAN_FQCN: str = "strategy.impls.donchian.DonchianStrategy"
_BEAR_START: datetime = datetime(2022, 6, 1, tzinfo=UTC)
_BEAR_END: datetime = datetime(2022, 12, 1, tzinfo=UTC)
_TRAIN_FRACTION: float = 0.70
_N_CANDIDATES: int = 10
_SEED: int = 42
_TWO_SYM_WINNER: dict[str, Decimal | str] = {
    "risk.atr_multiplier": Decimal("2.5"),
    "risk.max_position_size_pct": Decimal("0.15"),
    "risk.max_total_exposure_pct": Decimal("0.60"),
}


# === MAIN BELOW ===


async def main() -> None:
    print("=" * 78)
    print("FINAL CHECK: Donchian x bear 5-symbol TRAIN+TEST (end-to-end)")
    print("=" * 78)

    space = _build_search_space()
    random.seed(_SEED)
    candidates = random.sample(space.combinations(), _N_CANDIDATES)
    print(f"Search space size: {space.size()}  sampled {_N_CANDIDATES} (seed={_SEED}):")
    for i, c in enumerate(candidates, 1):
        print(f"  [{i:2d}] {_fmt_params(c)}")

    train_end, _ = _split_train_test(_BEAR_START, _BEAR_END, _TRAIN_FRACTION)
    print(f"\n  TRAIN {_BEAR_START.date()}->{train_end.date()} (5 sym)  "
          f"TEST {train_end.date()}->{_BEAR_END.date()} (5 sym)")
    print(f"  TRAIN phase ({_N_CANDIDATES} candidates at 5-symbol scope):\n")

    full5_runs: list[tuple[Decimal, dict[str, Any] | None, dict[str, Decimal | str]]] = []
    for i, params in enumerate(candidates):
        try:
            rep = await _run_backtest(
                _DONCHIAN_FQCN, _BEAR_START, train_end, params, symbols=_FIVE_SYMBOLS,
            )
        except Exception:
            print(f"    [{i + 1:2d}/{_N_CANDIDATES}] {_fmt_params(params)} -> CRASH:")
            print(traceback.format_exc())
            full5_runs.append((Decimal("-Infinity"), None, params))
            continue
        s = _report_summary(rep)
        if s["ok"]:
            full5_runs.append((s["composite"], s, params))
            print(f"    [{i + 1:2d}/{_N_CANDIDATES}] {_fmt_params(params)} -> "
                  f"tr={s['trades']:>3d} ret={_f(s['return_pct'], 7)}% "
                  f"sh={_f(s['sharpe'], 6)} dd={_f(s['dd_pct'], 6)}% "
                  f"comp={_f(s['composite'], 7)}")
        else:
            print(f"    [{i + 1:2d}/{_N_CANDIDATES}] {_fmt_params(params)} -> NO REPORT")
            full5_runs.append((Decimal("-Infinity"), None, params))

    best5_comp, best5_sum, best5_params = max(full5_runs, key=lambda x: x[0])
    print(f"\n  BEST on 5-sym TRAIN: {_fmt_params(best5_params)} -> "
          f"comp={_f(best5_comp, 7)} (tr={best5_sum['trades']} "
          f"ret={_f(best5_sum['return_pct'], 7)}% sh={_f(best5_sum['sharpe'], 6)} "
          f"dd={_f(best5_sum['dd_pct'], 6)}%)")

    same = (best5_params == _TWO_SYM_WINNER)
    print(f"  5-sym winner == 2-sym winner? {same}")
    if not same:
        print(f"    2-sym winner was: {_fmt_params(_TWO_SYM_WINNER)}")

    print("\n  TEST phase (5-symbol scope):")
    try:
        rep_t5 = await _run_backtest(
            _DONCHIAN_FQCN, train_end, _BEAR_END, best5_params, symbols=_FIVE_SYMBOLS,
        )
    except Exception:
        print(f"  TEST (5-sym-selected) CRASH:\n{traceback.format_exc()}")
        rep_t5 = None
    test_sel5 = _report_summary(rep_t5)
    try:
        rep_d5 = await _run_backtest(
            _DONCHIAN_FQCN, train_end, _BEAR_END, None, symbols=_FIVE_SYMBOLS,
        )
    except Exception:
        print(f"  TEST (default) CRASH:\n{traceback.format_exc()}")
        rep_d5 = None
    test_def5 = _report_summary(rep_d5)

    if test_sel5["ok"]:
        print(f"  TEST (5-sym-selected): tr={test_sel5['trades']:>3d} "
              f"ret={_f(test_sel5['return_pct'], 7)}% sh={_f(test_sel5['sharpe'], 6)} "
              f"dd={_f(test_sel5['dd_pct'], 6)}% comp={_f(test_sel5['composite'], 7)}")
    else:
        print("  TEST (5-sym-selected): NO REPORT")
    if test_def5["ok"]:
        print(f"  TEST (default)        : tr={test_def5['trades']:>3d} "
              f"ret={_f(test_def5['return_pct'], 7)}% sh={_f(test_def5['sharpe'], 6)} "
              f"dd={_f(test_def5['dd_pct'], 6)}% comp={_f(test_def5['composite'], 7)}")
    else:
        print("  TEST (default)        : NO REPORT")

    sel5_c = test_sel5["composite"] if test_sel5["ok"] else None
    def5_c = test_def5["composite"] if test_def5["ok"] else None
    beats_e2e = sel5_c is not None and def5_c is not None and sel5_c > def5_c
    margin_e2e = (sel5_c - def5_c) if (sel5_c is not None and def5_c is not None) else None
    tag_e2e = "BEATS default" if beats_e2e else (
        "loses to default" if (sel5_c is not None and def5_c is not None) else "inconclusive")
    decay = (sel5_c - best5_comp) if sel5_c is not None else None
    print(f"\n  -> END-TO-END 5-symbol: train-selected {tag_e2e} on TEST")
    print(f"     margin = {_f(margin_e2e, 7)}  "
          f"(prior 2-sym-selected-on-5-sym-TEST margin was +2.48)")
    print(f"     train->test decay = {_f(decay, 7)}")

    import json
    out_path = Path(__file__).resolve().parent / "bear_5sym_e2e_results.json"
    with open(out_path, "w") as f:
        json.dump({
            "check": "Donchian bear 5-symbol end-to-end TRAIN+TEST",
            "split": "70/30",
            "train_start": _BEAR_START.isoformat(),
            "train_end": train_end.isoformat(),
            "test_end": _BEAR_END.isoformat(),
            "symbols": _FIVE_SYMBOLS,
            "seed": _SEED,
            "best_5sym_params": {k: str(v) for k, v in best5_params.items()},
            "best_5sym_train_comp": float(best5_comp),
            "same_as_2sym_winner": same,
            "test_selected_comp": (float(sel5_c) if sel5_c is not None else None),
            "test_default_comp": (float(def5_c) if def5_c is not None else None),
            "beats_default": beats_e2e,
            "margin": (float(margin_e2e) if margin_e2e is not None else None),
            "decay": (float(decay) if decay is not None else None),
            "test_selected_trades": test_sel5.get("trades") if test_sel5["ok"] else None,
            "test_default_trades": test_def5.get("trades") if test_def5["ok"] else None,
        }, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())

