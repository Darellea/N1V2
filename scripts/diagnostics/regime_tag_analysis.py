"""Regime-conditional strategy performance analysis."""
from __future__ import annotations
import json
import warnings
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

WINDOWS = [
    {"name": "win1_bear_2022h2", "report": "backtest_20260731_054933.json",
     "start": "2022-06-01T00:00:00Z", "end": "2022-12-01T00:00:00Z"},
    {"name": "win2_bull_2022_2024", "report": "backtest_20260731_045046.json",
     "start": "2022-06-01T00:00:00Z", "end": "2024-06-01T00:00:00Z"},
    {"name": "win3_bear_2026h1", "report": "backtest_20260731_010520.json",
     "start": "2026-01-01T00:00:00Z", "end": "2026-06-28T00:00:00Z"},
]
SYMBOLS = ["BTC/USDT", "ETH/USDT", "BNB/USDT", "ADA/USDT", "SOL/USDT"]
SYMBOL_DIR_MAP = {
    "BTC/USDT": "BTCUSDT", "ETH/USDT": "ETHUSDT", "BNB/USDT": "BNBUSDT",
    "ADA/USDT": "ADAUSDT", "SOL/USDT": "SOLUSDT",
}
REGIME_LABELS = {0: "RANGING", 1: "TRENDING_UP", 2: "TRENDING_DOWN", 3: "VOLATILE"}
MIN_TRADES = 15


def compute_features(close, high, low, volume):
    n = len(close)
    def _sma(arr, period):
        result = np.zeros_like(arr)
        cumsum = np.cumsum(arr)
        if n >= period:
            result[period - 1] = cumsum[period - 1] / period
            result[period:] = (cumsum[period:] - cumsum[:-period]) / period
        return result
    def _ema(arr, period):
        alpha = 2.0 / (period + 1)
        result = np.zeros_like(arr)
        if n > 0:
            result[0] = arr[0]
            for i in range(1, n):
                result[i] = alpha * arr[i] + (1 - alpha) * result[i - 1]
        return result
    out = np.zeros((n, 21), dtype=np.float32)
    sma20 = _sma(close, 20); sma50 = _sma(close, 50)
    out[:, 0] = sma20; out[:, 1] = sma50
    ema12 = _ema(close, 12); ema26 = _ema(close, 26)
    ema12[:11] = 0.0; ema26[:25] = 0.0
    out[:, 2] = ema12; out[:, 3] = ema26
    macd_line = ema12 - ema26; macd_signal = _ema(macd_line, 9)
    macd_line[:25] = 0.0; macd_signal[:33] = 0.0
    out[:, 4] = macd_line; out[:, 5] = macd_signal
    delta = np.diff(close, prepend=close[0])
    gain = np.where(delta > 0, delta, 0.0); loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = _ema(gain, 14); avg_loss = _ema(loss, 14)
    avg_gain[:13] = 0.0; avg_loss[:13] = 0.0
    rs = np.divide(avg_gain, avg_loss, out=np.full(n, 50.0), where=avg_loss != 0)
    out[:, 6] = 100.0 - (100.0 / (1.0 + rs))
    bb_std = np.zeros(n)
    for i in range(19, n): bb_std[i] = np.std(close[i-19:i+1], ddof=0)
    bb_upper = sma20 + 2.0 * bb_std; bb_lower = sma20 - 2.0 * bb_std
    out[:, 7] = bb_upper; out[:, 8] = sma20; out[:, 9] = bb_lower
    out[:, 10] = np.divide(bb_upper - bb_lower, sma20, out=np.zeros(n), where=sma20 != 0)
    out[:, 11] = np.divide(close - bb_lower, bb_upper - bb_lower, out=np.full(n, 0.5), where=(bb_upper - bb_lower) != 0)
    tr = np.maximum(high - low, np.maximum(np.abs(high - np.roll(close, 1)), np.abs(low - np.roll(close, 1))))
    tr[0] = high[0] - low[0]; atr = _ema(tr, 14); atr[:13] = 0.0; out[:, 12] = atr
    sh = np.zeros(n); sl = np.zeros(n)
    for i in range(13, n): sh[i] = np.max(high[i-13:i+1]); sl[i] = np.min(low[i-13:i+1])
    sk = np.divide(close - sl, sh - sl, out=np.zeros(n), where=(sh - sl) != 0)
    out[:, 13] = sk; out[:, 14] = _ema(sk, 3)
    um = high - np.roll(high, 1); dm = np.roll(low, 1) - low; um[0] = 0.0; dm[0] = 0.0
    pdm = np.where((um > dm) & (um > 0), um, 0.0); mdm = np.where((dm > um) & (dm > 0), dm, 0.0)
    ts = _ema(tr, 14); pdi = 100.0 * _ema(pdm, 14) / np.where(ts != 0, ts, 1.0)
    mdi = 100.0 * _ema(mdm, 14) / np.where(ts != 0, ts, 1.0)
    dx = 100.0 * np.abs(pdi - mdi) / np.where(pdi + mdi != 0, pdi + mdi, 1.0)
    out[:, 15] = _ema(dx, 14)
    obv = np.zeros(n); pd = np.diff(close, prepend=close[0])
    for i in range(1, n):
        if pd[i] > 0: obv[i] = obv[i-1] + volume[i]
        elif pd[i] < 0: obv[i] = obv[i-1] - volume[i]
        else: obv[i] = obv[i-1]
    out[:, 16] = obv
    tp = (high + low + close) / 3.0; vw = np.zeros(n)
    for i in range(n):
        ws = max(0, i - 23); vs = np.sum(volume[ws:i+1])
        vw[i] = np.sum(tp[ws:i+1] * volume[ws:i+1]) / vs if vs != 0 else 0.0
    out[:, 17] = vw
    vs20 = _sma(volume, 20)
    out[:, 18] = np.divide(volume, vs20, out=np.zeros(n), where=vs20 != 0)
    lr = np.zeros(n); lr[1:] = np.log(close[1:] / close[:-1]); out[:, 19] = lr
    rv = np.zeros(n)
    for i in range(1, n):
        ws = max(0, i - 19); rv[i] = np.std(lr[ws:i+1])
    out[:, 20] = rv
    return out


print("=" * 70)
print("Loading regime classifier model...")
artifact = joblib.load("models/regime_classifier.joblib")
if isinstance(artifact, dict):
    model = artifact.get("model")
else:
    model = artifact
print(f"  Model type: {type(model).__name__}")

btc_df = pd.read_parquet("historical_data/binance/BTCUSDT/4h.parquet")
btc_df["timestamp"] = pd.to_datetime(btc_df["timestamp"], utc=True)
btc_df = btc_df.sort_values("timestamp").reset_index(drop=True)

window_regimes = {}
for win in WINDOWS:
    print(f"\n{'='*70}")
    print(f"Processing: {win['name']}")
    start_ts = pd.Timestamp(win["start"]); end_ts = pd.Timestamp(win["end"])
    mask = (btc_df["timestamp"] >= start_ts) & (btc_df["timestamp"] <= end_ts)
    wb = btc_df[mask].sort_values("timestamp").reset_index(drop=True)
    print(f"  BTC bars: {len(wb)}")
    feats = compute_features(
        wb["close"].to_numpy(dtype=np.float64),
        wb["high"].to_numpy(dtype=np.float64),
        wb["low"].to_numpy(dtype=np.float64),
        wb["volume"].to_numpy(dtype=np.float64),
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.parallel")
        preds = model.predict(feats)
    regimes = [REGIME_LABELS.get(int(p), "UNKNOWN") for p in preds]
    ts_map = {}
    for i, row in wb.iterrows():
        ts_map[row["timestamp"].strftime("%Y-%m-%dT%H:%M:%S+00:00")] = regimes[i]
    rc = defaultdict(int)
    for r in regimes: rc[r] += 1
    print(f"  Regime dist: {dict(rc)}")
    window_regimes[win["name"]] = ts_map

print(f"\n{'='*70}")
print("Loading symbol OHLCV data...")
sym_bars = {}
for sym in SYMBOLS:
    sd = SYMBOL_DIR_MAP[sym]
    fp = Path(f"historical_data/binance/{sd}/4h.parquet")
    if not fp.exists(): print(f"  SKIP {sym}"); continue
    sdf = pd.read_parquet(fp)
    sdf["timestamp"] = pd.to_datetime(sdf["timestamp"], utc=True)
    sdf = sdf.sort_values("timestamp").reset_index(drop=True)
    sym_bars[sym] = sdf
    print(f"  {sym}: {len(sdf)} bars")

tagged = []
for win in WINDOWS:
    print(f"\n{'='*70}")
    print(f"Trades: {win['name']}")
    report = json.loads(Path(f"reports/{win['report']}").read_text(encoding="utf-8"))
    trades = report.get("closed_trades", [])
    print(f"  Total: {len(trades)}")
    start_ts = pd.Timestamp(win["start"]); end_ts = pd.Timestamp(win["end"])
    ts_map = window_regimes[win["name"]]
    # Build per-symbol open-price -> timestamp index for this window
    open_idx = {}  # (symbol, open_price_str) -> bar_ts_str
    for sym, sdf in sym_bars.items():
        wsdf = sdf[(sdf["timestamp"] >= start_ts) & (sdf["timestamp"] <= end_ts)]
        for _, row in wsdf.iterrows():
            open_idx[(sym, str(row["open"]))] = row["timestamp"].strftime("%Y-%m-%dT%H:%M:%S+00:00")
    matched = 0; unmatched = 0
    for trade in trades:
        sym = trade["symbol"]
        ep = Decimal(str(trade["entry_price"]))
        pnl = Decimal(str(trade["pnl"])); rm = Decimal(str(trade["r_multiple"]))
        sid = trade["strategy_id"]; side = trade["side"]
        # Try exact match first
        bts = open_idx.get((sym, str(ep)))
        if bts is None:
            # Fallback: find nearest bar open within tolerance
            sdf = sym_bars.get(sym)
            if sdf is None: unmatched += 1; continue
            wsdf = sdf[(sdf["timestamp"] >= start_ts) & (sdf["timestamp"] <= end_ts)].reset_index(drop=True)
            bi = None; bd = None
            for idx in range(len(wsdf)):
                bo = Decimal(str(wsdf.iloc[idx]["open"])); d = abs(ep - bo)
                if bd is None or d < bd: bd = d; bi = idx
            if bi is None or bd > Decimal("0.01"):
                unmatched += 1
                if unmatched <= 3: print(f"    UNMATCHED {sym} ep={ep} bd={bd}")
                continue
            bts = wsdf.iloc[bi]["timestamp"].strftime("%Y-%m-%dT%H:%M:%S+00:00")
        reg = ts_map.get(bts, "UNKNOWN")
        tagged.append({"window": win["name"], "strategy_id": sid, "symbol": sym,
            "side": side, "entry_price": str(ep), "pnl": str(pnl),
            "r_multiple": str(rm), "entry_bar_ts": bts, "regime": reg})
        matched += 1
    print(f"  Matched: {matched}, Unmatched: {unmatched}")

print(f"\n{'='*70}")
print(f"Total tagged trades: {len(tagged)}")

print(f"\n{'='*70}")
print("PER-STRATEGY, PER-REGIME BREAKDOWN (pooled across 3 windows)")
print("=" * 70)
strats = sorted(set(t["strategy_id"] for t in tagged))
rlist = ["TRENDING_UP", "TRENDING_DOWN", "RANGING", "VOLATILE", "UNKNOWN"]
agg = defaultdict(lambda: defaultdict(lambda: {"n": 0, "pnl": Decimal("0"), "rs": Decimal("0"), "w": 0}))
for t in tagged:
    s = t["strategy_id"]; r = t["regime"]
    rm = Decimal(t["r_multiple"]); p = Decimal(t["pnl"])
    agg[s][r]["n"] += 1; agg[s][r]["pnl"] += p; agg[s][r]["rs"] += rm
    if rm > Decimal("0"): agg[s][r]["w"] += 1
print(f"\n{'Strategy':<25} {'Regime':<15} {'N':>5} {'PnL':>12} {'Exp(R)':>10} {'WR%':>7} {'Flag'}")
print("-" * 85)
for s in strats:
    for r in rlist:
        d = agg[s].get(r)
        if d is None or d["n"] == 0: continue
        n = d["n"]; exp = d["rs"] / Decimal(n)
        wr = Decimal(d["w"]) / Decimal(n) * 100
        flag = "OK" if n >= MIN_TRADES else "INSUFF<15"
        print(f"{s:<25} {r:<15} {n:>5} {str(d['pnl'])[:10]:>12} {str(exp)[:8]:>10} {str(wr)[:5]:>7} {flag}")

print(f"\n{'='*70}")
print("PER-STRATEGY VERDICT")
print("=" * 70)
confirmed = []
for s in strats:
    print(f"\n--- {s} ---")
    rd = {}
    for r in rlist:
        d = agg[s].get(r)
        if d and d["n"] > 0: rd[r] = d
    if not rd: print("  NO TRADES"); continue
    adq = {r: d for r, d in rd.items() if d["n"] >= MIN_TRADES}
    for r, d in rd.items():
        n = d["n"]; exp = d["rs"] / Decimal(n); wr = Decimal(d["w"]) / Decimal(n) * 100
        tag = "ADEQUATE" if n >= MIN_TRADES else "insufficient(<15)"
        print(f"  {r:15s} n={n:>3} PnL={str(d['pnl'])[:10]:>10} exp={str(exp)[:8]:>8}R WR={str(wr)[:5]}% [{tag}]")
    if len(adq) < 2: print("  VERDICT: INSUFFICIENT DATA (<2 adequate regimes)"); continue
    exps = {r: d["rs"] / Decimal(d["n"]) for r, d in adq.items()}
    br = max(exps, key=exps.get); wr_ = min(exps, key=exps.get)
    be = exps[br]; we = exps[wr_]; sp = be - we
    print(f"  Best={br}(exp={str(be)[:8]}R,PnL={str(adq[br]['pnl'])[:10]})")
    print(f"  Worst={wr_}(exp={str(we)[:8]}R,PnL={str(adq[wr_]['pnl'])[:10]})")
    print(f"  Spread={str(sp)[:8]}R")
    if be > Decimal("0.1") and we < Decimal("-0.05") and sp > Decimal("0.3"):
        print(f"  VERDICT: CONFIRMED regime-dependent (trade in {br})")
        confirmed.append((s, br, wr_))
    else:
        print(f"  VERDICT: NOT regime-dependent")
print(f"\n{'='*70}")
print(f"SUMMARY: {len(confirmed)} CONFIRMED")
for s, br, wr_ in confirmed: print(f"  {s}: favorable={br}, unfavorable={wr_}")
if len(confirmed) >= 2:
    print(f"=> {len(confirmed)} >= 2 — PROCEED to implement regime-gating")
else:
    print(f"=> {len(confirmed)} < 2 — STOP, do NOT implement")
Path("reports/regime_tagged_trades.json").write_text(json.dumps(tagged, indent=2), encoding="utf-8")
print("Tagged trades saved to reports/regime_tagged_trades.json")
