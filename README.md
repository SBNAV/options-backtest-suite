# Options Backtest Suite

[![Tests](https://github.com/SBNAV/options-backtest-suite/actions/workflows/test.yml/badge.svg)](https://github.com/SBNAV/options-backtest-suite/actions/workflows/test.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Modular 0DTE SPX short-straddle backtesting framework in Python featuring Black-Scholes pricing and Greeks, point-in-time bias enforcement, explicit transaction cost modeling (half-spread + per-contract commissions), tail-risk metrics (CVaR, VaR, skewness, kurtosis, tail ratio), and an optional VectorBT cross-validation layer.

## Architecture

- **Configuration Validation (`OBTConfig`):** Fail-fast validation of entry filters (`min_iv_rank`, `max_entry_delta`, `min_theta`), sizing (`position_size_pct`), transaction costs (`commission_per_contract`, `bid_ask_half_spread_pct`), and exit rules (`take_profit_pct`, `stop_loss_multiplier`).
- **Temporal Bias Enforcement (`ForwardLookingGuard`):** Tracks the active computation timestamp on every bar and raises `ForwardLookingError` if historical inputs passed into IV rank or Greeks calculations contain future dates.
- **Black-Scholes Pricing & Greeks:** Computes 0DTE ATM call/put prices, delta, gamma, vega, and theta (`T = 1/365`) with Greeks-gated entry filtering.
- **Tail-Risk & Regime Diagnostics:** Computes Sharpe, profit factor, max drawdown, 95% VaR/CVaR, tail ratio, skewness, kurtosis, exit-reason breakdown (`TAKE_PROFIT`, `STOP_LOSS`, `EOD`), and volatility-regime attribution.
- **Data Pipeline (`prepare_options_data.py`):** Fetches daily SPX (`^GSPC`) OHLCV via `yfinance` with automatic synthetic fallback for offline testing and CI.

## Quickstart

```bash
pip install -r requirements.txt

# Offline demo (uses synthetic SPX fallback if offline)
python options_backtest_suite.py

# Prepare daily SPX feature CSV
python prepare_options_data.py --start 2020-01-01 --end 2023-12-31
```

## Library Usage

```python
from options_backtest_suite import OBTConfig, OptionsBacktester

cfg = OBTConfig(
    min_iv_rank=30.0,
    max_entry_delta=0.15,
    commission_per_contract=0.65,
    bid_ask_half_spread_pct=0.005,
    stop_loss_multiplier=2.0,
    take_profit_pct=0.50,
)
bt = OptionsBacktester(cfg)
results = bt.run(df)
print(results.summary())
```

## Running Tests

```bash
pytest tests/ -v --cov=options_backtest_suite --cov-report=term-missing
```

## Modeling Caveats

- This repository is an open-source research and pricing framework illustrating Greeks filtering, cost accounting, and tail-risk diagnostics.
- The built-in synthetic demo prices daily 0DTE straddles against daily OHLCV bars with an idealized volatility proxy, which produces artificially inflated win rates and Sharpe ratios compared to live intraday options markets. Production 0DTE evaluation requires intraday option chains, bid-ask surface dynamics, and realized gap/gamma modeling.

## License

MIT
