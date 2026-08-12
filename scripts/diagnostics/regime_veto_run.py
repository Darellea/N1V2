from __future__ import annotations

"""Run one backtest with a labeled, isolated report capture.

Writes a TEMPORARY config (single strategy or full 8-strategy list), runs
``main.py --mode backtest``, then copies the report trio into
``reports/regime_veto/<label>/`` with stable names so results are
deterministically retrievable.  Never modifies config/default.json.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CONFIG_PATH = Path("config/default.json")
OUTPUT_ROOT = Path("reports/regime_veto")
TEMP_CONFIG = Path("config/_tmp_regime_veto.json")

FULL_STRATEGIES = [
    "strategy.impls.rsi.RSIStrategy",
    "strategy.impls.ema_cross.EMACrossStrategy",
    "strategy.impls.macd.MACDStrategy",
    "strategy.impls.bollinger.BollingerStrategy",
    "strategy.impls.atr_breakout.ATRBreakoutStrategy",
    "strategy.impls.donchian.DonchianStrategy",
    "strategy.impls.vwap_pullback.VWAPPullbackStrategy",
    "strategy.impls.obv.OBVStrategy",
]

SHORT_NAMES = {
    "strategy.impls.rsi.RSIStrategy": "RSIStrategy",
    "strategy.impls.ema_cross.EMACrossStrategy": "EMACrossStrategy",
    "strategy.impls.macd.MACDStrategy": "MACDStrategy",
    "strategy.impls.bollinger.BollingerStrategy": "BollingerStrategy",
    "strategy.impls.atr_breakout.ATRBreakoutStrategy": "ATRBreakoutStrategy",
    "strategy.impls.donchian.DonchianStrategy": "DonchianStrategy",
    "strategy.impls.vwap_pullback.VWAPPullbackStrategy": "VWAPPullbackStrategy",
    "strategy.impls.obv.OBVStrategy": "OBVStrategy",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", required=True, help="FQCN or 'FULL'")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()

    with open(CONFIG_PATH) as f:
        config = json.load(f)

    if args.strategy == "FULL":
        config["strategy"]["enabled_strategies"] = list(FULL_STRATEGIES)
        display = "FULL(8)"
    else:
        config["strategy"]["enabled_strategies"] = [args.strategy]
        display = SHORT_NAMES.get(args.strategy, args.strategy.rsplit(".", 1)[-1])

    config["backtest"]["start_date"] = f"{args.start}T00:00:00Z"
    config["backtest"]["end_date"] = f"{args.end}T00:00:00Z"

    with open(TEMP_CONFIG, "w") as f:
        json.dump(config, f, indent=2)

    out_dir = OUTPUT_ROOT / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"

    cmd = [
        sys.executable, "main.py",
        "--mode", "backtest",
        "--config", str(TEMP_CONFIG),
        "--start", args.start,
        "--end", args.end,
    ]

    def snapshot_report_candidates() -> set[Path]:
        """Return the current non-manifest ``backtest_*.json`` report files.

        The data-versioning manifest (``backtest_{ts}_data_manifest.json``) is
        excluded explicitly and unconditionally — it is written *after* the
        real report and must never be mistaken for it.
        """
        return set(
            p
            for p in Path("reports").glob("backtest_*.json")
            if not p.name.endswith("_data_manifest.json")
        )

    print(f"[regime_veto_run] {display} {args.start}..{args.end} label={args.label}")
    print(f"[regime_veto_run] cmd: {' '.join(cmd)}")

    # Snapshot BEFORE invoking the subprocess so we can later identify exactly
    # which file this invocation produced — never "the newest file on disk",
    # which is vulnerable to manifests and overlapping runs.
    before = snapshot_report_candidates()

    with open(log_path, "w", encoding="utf-8") as logf:
        result = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, timeout=7200)

    TEMP_CONFIG.unlink(missing_ok=True)

    if result.returncode != 0:
        print(f"[regime_veto_run] FAILED exit={result.returncode} — see {log_path}")
        sys.exit(result.returncode)

    after = snapshot_report_candidates()
    new_files = after - before

    if len(new_files) != 1:
        print(
            f"[regime_veto_run] REPORT-IDENTIFICATION FAILURE: expected exactly 1 "
            f"new non-manifest backtest_*.json produced by this run, found "
            f"{len(new_files)}: {sorted(p.name for p in new_files)}. "
            f"Refusing to guess which is ours. See {log_path}"
        )
        sys.exit(3)

    report_file = next(iter(new_files))
    stem = report_file.stem
    for suffix in (".json", ".csv", ".html"):
        src = report_file.with_name(stem + suffix)
        if src.exists():
            shutil.copy2(src, out_dir / f"report{suffix}")

    with open(out_dir / "report.json") as f:
        data = json.load(f)
    rep = data.get("report", data)
    print(
        f"[regime_veto_run] DONE label={args.label} "
        f"trades={rep.get('total_trades')} return={rep.get('total_return_pct')} "
        f"expectancy={rep.get('expectancy')} win_rate={rep.get('win_rate')}"
    )
    print(f"[regime_veto_run] report dir: {out_dir}")


if __name__ == "__main__":
    main()
