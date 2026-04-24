# strategy/impls/

Concrete `BaseStrategy` implementations. All are drop-in; none have special wiring.

| File | Strategy | Indicator family |
|------|----------|-----------------|
| `ema_cross.py` | EMA crossover | Trend-following |
| `rsi.py` | RSI mean-reversion | Oscillator |
| `macd.py` | MACD momentum | Trend/momentum |
| `bollinger.py` | Bollinger band reversion | Volatility |
| `atr_breakout.py` | ATR volatility breakout | Volatility |
| `donchian.py` | Donchian channel breakout | Trend-following |
| `vwap_pullback.py` | VWAP pullback | Volume/price |
| `obv.py` | On-balance volume | Volume |

To add a new strategy: subclass `BaseStrategy`, implement all abstract methods,
place the file here, and add the strategy name to `config.json`.
