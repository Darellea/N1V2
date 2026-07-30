"""EXPERIMENTAL DIAGNOSTIC — Train/Test WFO Generalization Probe.

NOT part of the optimizer's production path.  Standalone experiment to test
whether parameter optimization generalizes out-of-sample for this project's
strategies, BEFORE investing in a full walk-forward rebuild.

Background
----------
optimizer/wfo.py + optimizer/engine.py implement multi-window STABILITY scoring,
NOT walk-forward optimization: generate_folds() makes 4 equal contiguous slices,
every candidate runs on all 4, the winner is chosen by mean-variance aggregate
across ALL folds, and the reported "best" is fold_reports[-1] which participated
in selection — there is no held-out out-of-sample window.  This probe performs a
TRUE train/test split to ask: does the best-on-train parameter set beat the
production default on held-out test data, or does it collapse (overfitting)?

Procedure (per strategy x window combo)
---------------------------------------
1. Split the window 70% TRAIN (first) / 30% TEST (strictly later, no overlap).
2. Sample 10 candidate risk-param sets from the EXISTING optimizer search space
   (same 3 ParameterRange definitions as main.py:_populate_search_space).
3. Run each candidate on TRAIN only; score by composite = Sharpe*(1-DD%/100)
   (same as optimizer.wfo.compute_composite).
4. Pick the best-scoring candidate on TRAIN.
5. Run that exact param set, UNCHANGED, on TEST (true out-of-sample).
6. Run production DEFAULT params on the same TEST slice (control baseline).

Reuses (no new logic invented)
-------------------------------
- optimizer.search.SearchSpace / ParameterRange        (search-space container)
- optimizer.wfo.compute_composite                      (scoring function)
- optimizer.engine._apply_params                       (dot-notation config override)
- core.factory.BotFactory + load_config + bot_engine   (backtest primitive, same as
  the proven _run_one.py / _run_all_solo.py scripts)

Safety
------
- Does NOT modify config/default.json or any config file — all overrides are
  in-memory deep copies via load_config() + _apply_params, so production state
  is preserved with nothing to restore.
- Does NOT modify optimizer/wfo.py or optimizer/engine.py.
- Timing gate: after the first 4 backtests, extrapolates total wall-clock for
  all 48 runs; if the estimate exceeds 8 h it STOPS and reports.  Full
  tracebacks are printed on any backtest crash.

Run from repo root:
    python scripts/diagnostics/train_test_wfo_probe.py
(stdout = this report; stderr = structlog backtest logs.  Redirect stderr for
clean stdout:  python scripts/diagnostics/train_test_wfo_probe.py 2>probe.log)
"""
from __future__ import annotations

import asyncio
import random
import sys
import time
import traceback
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

# Ensure repo root is importable when run from a subdirectory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Suppress verbose backtest logging (DEBUG -> WARNING) and redirect structlog
# to stderr so stdout stays clean for this diagnostic report.  Must be done
# BEFORE importing N1V2 modules so first-use logger caching picks up WARNING.
import logging

import structlog

structlog.configure(
    processors=[structlog.processors.JSONRenderer()],
    wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING),
    logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
    cache_logger_on_first_use=True,
)

from backtest.report import BacktestReport
from core.factory import BotFactory
from infrastructure.config.loader import load_config
from infrastructure.enums import TradingMode
from optimizer.engine import _apply_params
from optimizer.search import ParameterRange, SearchSpace
from optimizer.wfo import compute_composite

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

STRATEGIES: list[tuple[str, str]] = [
    ("ATRBreakout", "strategy.impls.atr_breakout.ATRBreakoutStrategy"),
    ("Donchian", "strategy.impls.donchian.DonchianStrategy"),
]

# (name, start, end) — the two most contrasting regime windows (bear vs bull).
WINDOWS: list[tuple[str, datetime, datetime]] = [
    ("bear_2022h2", datetime(2022, 6, 1, tzinfo=UTC), datetime(2022, 12, 1, tzinfo=UTC)),
    ("bull_2023h2_2024h1", datetime(2023, 10, 1, tzinfo=UTC), datetime(2024, 4, 1, tzinfo=UTC)),
]

TRAIN_FRACTION: float = 0.70
N_CANDIDATES: int = 10
SEED: int = 42
MAX_HOURS: float = 8.0
TIMING_CHECK_AFTER: int = 4          # extrapolate after this many backtests
TOTAL_RUNS: int = 48                 # 40 train + 4 test + 4 default


# === HELPERS BELOW ===


def _build_search_space() -> SearchSpace:
    """Replicate the EXISTING search space from main.py:_populate_search_space.

    Same three risk-parameter ranges, verbatim — no new ranges invented.
    """
    space = SearchSpace()
    space.add_range(ParameterRange(
        name="risk.atr_multiplier",
        min_value=Decimal("2.0"), max_value=Decimal("4.0"), step=Decimal("0.5"),
    ))
    space.add_range(ParameterRange(
        name="risk.max_position_size_pct",
        min_value=Decimal("0.05"), max_value=Decimal("0.30"), step=Decimal("0.05"),
    ))
    space.add_range(ParameterRange(
        name="risk.max_total_exposure_pct",
        min_value=Decimal("0.30"), max_value=Decimal("0.60"), step=Decimal("0.05"),
    ))
    return space


def _split_train_test(
    start: datetime, end: datetime, frac: float
) -> tuple[datetime, datetime]:
    """Return (train_end, test_end); train=[start,train_end), test=[train_end,end)."""
    total_days = (end - start).days
    train_end = start + timedelta(days=round(total_days * frac))
    return train_end, end


def _fmt_params(params: dict[str, Decimal | str]) -> str:
    return (
        f"atr={params['risk.atr_multiplier']} "
        f"pos={params['risk.max_position_size_pct']} "
        f"exp={params['risk.max_total_exposure_pct']}"
    )


def _f(val: Any, w: int = 8, d: int = 2) -> str:
    if val is None:
        return f"{'N/A':>{w}}"
    try:
        return f"{float(val):>{w}.{d}f}"
    except (TypeError, ValueError):
        return f"{str(val):>{w}}"


def _report_summary(rep: BacktestReport | None) -> dict[str, Any]:
    if rep is None:
        return {"ok": False}
    comp: Decimal
    if rep.sharpe_ratio is None:
        comp = Decimal("-Infinity")
    else:
        comp = compute_composite(rep)
    return {
        "ok": True,
        "trades": rep.total_trades,
        "return_pct": rep.total_return_pct,
        "sharpe": rep.sharpe_ratio,
        "dd_pct": rep.max_drawdown_pct,
        "win_rate": rep.win_rate,
        "composite": comp,
    }


async def _run_backtest(
    fqcn: str,
    start: datetime,
    end: datetime,
    params: dict[str, Decimal | str] | None = None,
) -> BacktestReport | None:
    """Run ONE single-strategy backtest over [start, end) with optional override.

    Reuses the proven _run_one.py pattern: fresh load_config() (production
    defaults) -> optional _apply_params (deep copy) -> single strategy -> dates
    -> BotFactory.create -> start -> last_report.  No config file is modified.
    """
    config = load_config()
    if params is not None:
        config = _apply_params(config, params)
    config.trading.mode = TradingMode.BACKTEST
    config.strategy.enabled_strategies = [fqcn]
    config.backtest.start_date = start
    config.backtest.end_date = end

    # Scope reduction for diagnostic feasibility: 2 symbols (BTC, ETH) instead
    # of 5, cutting per-run ML-inference cost ~60%.  These are the 2 most liquid
    # symbols and still test the param-generalization hypothesis.  Also suppress
    # DEBUG logging so only warnings/errors reach stderr.
    config.trading.symbols = ["BTC/USDT", "ETH/USDT"]
    config.strategy.symbols = ["BTC/USDT", "ETH/USDT"]
    config.observability.log_level = "WARNING"

    factory = BotFactory()
    bot_engine = await factory.create(TradingMode.BACKTEST, config)
    await bot_engine.start()
    return bot_engine.last_report


# === MAIN BELOW ===


async def main() -> None:
    print("=" * 78)
    print("EXPERIMENTAL DIAGNOSTIC - Train/Test WFO Generalization Probe")
    print("=" * 78)
    print(f"Strategies : {[s[0] for s in STRATEGIES]}")
    print(f"Windows    : {[w[0] for w in WINDOWS]}")
    print(f"Train frac : {TRAIN_FRACTION}  Candidates: {N_CANDIDATES}  Seed: {SEED}")
    print(f"Total runs : {TOTAL_RUNS}  Budget: {MAX_HOURS}h  Check after: {TIMING_CHECK_AFTER}")
    print()

    space = _build_search_space()
    random.seed(SEED)
    candidates = random.sample(space.combinations(), N_CANDIDATES)
    print(f"Search space size: {space.size()}  sampled {N_CANDIDATES} (seed={SEED}):")
    for i, c in enumerate(candidates, 1):
        print(f"  [{i:2d}] {_fmt_params(c)}")
    print()

    splits: dict[str, tuple[datetime, datetime, datetime]] = {}
    for wname, wstart, wend in WINDOWS:
        train_end, _ = _split_train_test(wstart, wend, TRAIN_FRACTION)
        splits[wname] = (wstart, train_end, wend)
        td = (wend - wstart).days
        print(f"  {wname}: {wstart.date()}->{wend.date()} ({td}d)  "
              f"TRAIN {wstart.date()}->{train_end.date()} ({(train_end - wstart).days}d)  "
              f"TEST {train_end.date()}->{wend.date()} ({(wend - train_end).days}d)")
    print()

    results: list[dict[str, Any]] = []
    run_count = 0
    run_times: list[float] = []
    timing_checked = False
    aborted = False

    for sname, fqcn in STRATEGIES:
        for wname, wstart, wend in WINDOWS:
            train_start, train_end, test_end = splits[wname]
            print("-" * 78)
            print(f"=== {sname} x {wname} ===")
            print(f"  TRAIN {train_start.date()}->{train_end.date()}  "
                  f"TEST {train_end.date()}->{test_end.date()}")
            print(f"  TRAIN phase ({N_CANDIDATES} candidates):")
# === TRAIN BELOW ===
            train_runs: list[tuple[Decimal, dict[str, Any] | None, dict[str, Decimal | str]]] = []
            for i, params in enumerate(candidates):
                run_count += 1
                t0 = time.monotonic()
                try:
                    rep = await _run_backtest(fqcn, train_start, train_end, params)
                except Exception:
                    run_times.append(time.monotonic() - t0)
                    print(f"    [{i + 1:2d}/{N_CANDIDATES}] {_fmt_params(params)} -> CRASH:")
                    print(traceback.format_exc())
                    train_runs.append((Decimal("-Infinity"), None, params))
                else:
                    run_times.append(time.monotonic() - t0)
                    s = _report_summary(rep)
                    if s["ok"]:
                        print(f"    [{i + 1:2d}/{N_CANDIDATES}] {_fmt_params(params)} -> "
                              f"tr={s['trades']:>3d} ret={_f(s['return_pct'], 7)}% "
                              f"sh={_f(s['sharpe'], 6)} dd={_f(s['dd_pct'], 6)}% "
                              f"comp={_f(s['composite'], 7)}")
                        train_runs.append((s["composite"], s, params))
                    else:
                        print(f"    [{i + 1:2d}/{N_CANDIDATES}] {_fmt_params(params)} -> NO REPORT")
                        train_runs.append((Decimal("-Infinity"), None, params))

                if not timing_checked and run_count >= TIMING_CHECK_AFTER:
                    timing_checked = True
                    avg = sum(run_times) / len(run_times)
                    est = avg * TOTAL_RUNS
                    print(f"\n  *** TIMING GATE: {run_count} runs, avg {avg:.1f}s, "
                          f"est total {est / 3600:.2f}h (budget {MAX_HOURS}h) ***\n")
                    if est > MAX_HOURS * 3600:
                        print(f"  *** STOP: estimate {est / 3600:.2f}h exceeds budget. "
                              f"Aborting before full run. ***\n")
                        aborted = True
                        break
            if aborted:
                break

            best_comp, best_sum, best_params = max(train_runs, key=lambda x: x[0])
            if best_comp == Decimal("-Infinity"):
                print("  BEST on train: NONE (all failed) - skipping test.\n")
                results.append({"strategy": sname, "window": wname,
                                "train_best_comp": None, "test_selected_comp": None,
                                "test_default_comp": None, "beats_default": False,
                                "decay": None})
                continue
            print(f"  BEST on train: {_fmt_params(best_params)} -> comp={_f(best_comp, 7)} "
                  f"(tr={best_sum['trades']} ret={_f(best_sum['return_pct'], 7)}% "
                  f"sh={_f(best_sum['sharpe'], 6)} dd={_f(best_sum['dd_pct'], 6)}%)")
# === TEST BELOW ===
            run_count += 1
            t0 = time.monotonic()
            try:
                rep_t = await _run_backtest(fqcn, train_end, test_end, best_params)
            except Exception:
                run_times.append(time.monotonic() - t0)
                print(f"  TEST (train-selected) CRASH:\n{traceback.format_exc()}")
                test_sel = None
            else:
                run_times.append(time.monotonic() - t0)
                test_sel = _report_summary(rep_t)

            run_count += 1
            t0 = time.monotonic()
            try:
                rep_d = await _run_backtest(fqcn, train_end, test_end, None)
            except Exception:
                run_times.append(time.monotonic() - t0)
                print(f"  TEST (default) CRASH:\n{traceback.format_exc()}")
                test_def = None
            else:
                run_times.append(time.monotonic() - t0)
                test_def = _report_summary(rep_d)

            sel_c = test_sel["composite"] if (test_sel and test_sel["ok"]) else None
            def_c = test_def["composite"] if (test_def and test_def["ok"]) else None
            if test_sel and test_sel["ok"]:
                print(f"  TEST (train-selected): tr={test_sel['trades']:>3d} "
                      f"ret={_f(test_sel['return_pct'], 7)}% sh={_f(test_sel['sharpe'], 6)} "
                      f"dd={_f(test_sel['dd_pct'], 6)}% comp={_f(test_sel['composite'], 7)}")
            else:
                print("  TEST (train-selected): NO REPORT")
            if test_def and test_def["ok"]:
                print(f"  TEST (default)       : tr={test_def['trades']:>3d} "
                      f"ret={_f(test_def['return_pct'], 7)}% sh={_f(test_def['sharpe'], 6)} "
                      f"dd={_f(test_def['dd_pct'], 6)}% comp={_f(test_def['composite'], 7)}")
            else:
                print("  TEST (default)       : NO REPORT")

            beats = sel_c is not None and def_c is not None and sel_c > def_c
            decay = (sel_c - best_comp) if sel_c is not None else None
            tag = "BEATS default" if beats else (
                "loses to default" if (sel_c is not None and def_c is not None) else "inconclusive")
            print(f"  -> train-selected {tag} on TEST; train->test decay = {_f(decay, 7)}\n")
            results.append({
                "strategy": sname, "window": wname,
                "train_best_comp": float(best_comp),
                "test_selected_comp": (float(sel_c) if sel_c is not None
                                       and sel_c != Decimal("-Infinity") else None),
                "test_default_comp": (float(def_c) if def_c is not None
                                      and def_c != Decimal("-Infinity") else None),
                "beats_default": beats,
                "decay": float(decay) if decay is not None else None,
            })
        if aborted:
            break
# === SUMMARY BELOW ===

    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    hdr = (f"{'Strategy':<12} {'Window':<22} {'TrainComp':>9} "
           f"{'TestSel':>9} {'TestDef':>9} {'BeatsDef':>9} {'Decay':>9}")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['strategy']:<12} {r['window']:<22} "
              f"{_f(r.get('train_best_comp'), 9)} "
              f"{_f(r.get('test_selected_comp'), 9)} "
              f"{_f(r.get('test_default_comp'), 9)} "
              f"{str(r.get('beats_default')):>9} "
              f"{_f(r.get('decay'), 9)}")

    print()
    valid = [r for r in results if r.get("test_selected_comp") is not None
             and r.get("test_default_comp") is not None]
    n_beat = sum(1 for r in valid if r["beats_default"])
    n_pos = sum(1 for r in valid
                if r["test_selected_comp"] is not None and r["test_selected_comp"] > 0)
    n_col = sum(1 for r in valid if r.get("decay") is not None and r["decay"] < -0.10)
    print(f"Combos with valid test results: {len(valid)}/{len(results)}")
    print(f"  Train-selected BEATS default on test: {n_beat}/{len(valid)}")
    print(f"  Train-selected POSITIVE out-of-sample: {n_pos}/{len(valid)}")
    print(f"  Collapse (train->test decay < -0.10): {n_col}/{len(valid)}")
    print()
    if len(valid) >= 3 and n_beat >= 3 and n_col <= 1:
        print("VERDICT: REAL generalization evidence - train-selected params beat the")
        print("  default on held-out test in most combos without collapsing.  Justifies")
        print("  investing in the full walk-forward rebuild.")
    else:
        print("VERDICT: WEAK / NO generalization - train-selected params do not reliably")
        print("  beat the default out-of-sample, or collapse from train to test.  The")
        print("  deeper issue is more likely signal quality than static parameters.")
        print("  -> Redirect toward signal-replacement work rather than a WFO rebuild.")

    # Save results to JSON for independent reading when running detached.
    import json
    results_path = Path(__file__).resolve().parent / "probe_results.json"
    with open(results_path, "w") as f:
        json.dump({
            "strategies": [s[0] for s in STRATEGIES],
            "windows": [w[0] for w in WINDOWS],
            "n_candidates": N_CANDIDATES,
            "seed": SEED,
            "results": results,
        }, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    asyncio.run(main())
