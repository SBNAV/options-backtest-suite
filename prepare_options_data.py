"""
prepare_options_data.py
=======================
Data pipeline for the 0DTE Options Backtest Suite.

Fetches SPX daily OHLCV via yfinance, computes all features,
and writes a clean dated CSV: session_data.csv.

Usage:
    python prepare_options_data.py
    python prepare_options_data.py --start 2020-01-01 --end 2023-12-31
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# ── Inline the compute_iv_rank helper to keep this script self-contained ──
def compute_iv_rank(series: pd.Series, lookback: int = 252) -> pd.Series:
    rolling_min = series.rolling(lookback, min_periods=20).min()
    rolling_max = series.rolling(lookback, min_periods=20).max()
    denom = (rolling_max - rolling_min).replace(0, np.nan)
    return ((series - rolling_min) / denom * 100).clip(0, 100)


def fetch_spx(start: str, end: str, ticker: str = "^GSPC") -> pd.DataFrame:
    """
    Download SPX daily OHLCV from Yahoo Finance.
    Always use encoding='latin-1' equivalent: yfinance returns clean data,
    but we sanitise column names to be Windows-Excel safe.
    """
    try:
        import yfinance as yf
        df = yf.download(ticker, start=start, end=end, progress=False)
        if df.empty:
            raise ValueError("Empty DataFrame returned by yfinance")

        # Handle MultiIndex columns (newer yfinance versions)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "date"
        print(f"[fetch] Downloaded {len(df)} rows  ({df.index[0].date()} → {df.index[-1].date()})")
        return df

    except ImportError:
        print("[fetch] yfinance not installed. Generating synthetic data.")
        print("        Install with: pip install yfinance")
        return _synthetic_spx(start, end)
    except Exception as exc:
        warnings.warn(f"[fetch] yfinance failed: {exc}. Falling back to synthetic data.")
        return _synthetic_spx(start, end)


def _synthetic_spx(start: str, end: str) -> pd.DataFrame:
    """Synthetic SPX — for offline/CI use. Clearly labelled."""
    print("[fetch] WARNING: Using SYNTHETIC data — not for live trading")
    np.random.seed(0)
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)
    dt = 1 / 252
    vol = np.ones(n) * 0.18
    shocks = np.random.standard_normal(n)
    for i in range(1, n):
        vol[i] = np.clip(0.94 * vol[i-1] + 0.06 * 0.18 * abs(shocks[i-1]), 0.08, 0.80)
    rets = shocks * vol * np.sqrt(dt) + 0.08 * dt
    close = 4500 * np.exp(np.cumsum(rets))
    open_ = close * np.exp(np.random.normal(0, 0.002, n))
    high = np.maximum(open_, close) * np.exp(np.abs(np.random.normal(0, 0.004, n)))
    low  = np.minimum(open_, close) * np.exp(-np.abs(np.random.normal(0, 0.004, n)))
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": np.ones(n) * 3e9},
        index=pd.DatetimeIndex(dates, name="date"),
    )


def engineer_features(df: pd.DataFrame, iv_rank_lookback: int = 252) -> pd.DataFrame:
    """
    Build the full feature set from raw OHLCV.

    All features are computed on data available at bar-close (no look-ahead).
    """
    data = df.copy()

    # ── Returns ──────────────────────────────────────────────────
    data["log_ret"] = np.log(data["Close"] / data["Close"].shift(1))

    # ── Realised volatility (IV proxy) ───────────────────────────
    data["hv_5"]  = data["log_ret"].rolling(5).std()  * np.sqrt(252)
    data["hv_20"] = data["log_ret"].rolling(20).std() * np.sqrt(252)
    data["hv_60"] = data["log_ret"].rolling(60).std() * np.sqrt(252)

    # ── IV Rank ───────────────────────────────────────────────────
    data["iv_rank"] = compute_iv_rank(data["hv_20"], iv_rank_lookback)

    # ── Intraday metrics ──────────────────────────────────────────
    data["intraday_range_pct"] = (data["High"] - data["Low"]) / data["Open"]
    data["gap_pct"]            = (data["Open"] - data["Close"].shift(1)) / data["Close"].shift(1)

    # ── Trend ─────────────────────────────────────────────────────
    data["sma_5"]  = data["Close"].rolling(5).mean()
    data["sma_20"] = data["Close"].rolling(20).mean()
    data["sma_50"] = data["Close"].rolling(50).mean()
    data["trend_5_20"] = np.where(data["sma_5"] > data["sma_20"], 1, -1)

    # ── Vol regime (4-state) ──────────────────────────────────────
    data["regime"] = pd.cut(
        data["hv_20"],
        bins=[0, 0.12, 0.20, 0.35, np.inf],
        labels=["LOW_VOL", "NORMAL", "HIGH_VOL", "CRISIS"],
    ).astype(str)
    data["regime"] = data["regime"].replace("nan", "NORMAL")

    # ── Options inputs ────────────────────────────────────────────
    data["T"] = 1.0 / 365.0   # 0DTE
    data["r"] = 0.05

    # ── Forward returns (for signal evaluation — NEVER use for entry) ──
    # These columns are labelled clearly; the bias guard blocks their use
    # inside the backtester's signal path.
    data["fwd_ret_1d"]  = data["log_ret"].shift(-1)
    data["fwd_range_1d"] = data["intraday_range_pct"].shift(-1)

    return data


def quality_checks(data: pd.DataFrame) -> None:
    """Print data quality report. Flag issues that would corrupt the backtest."""
    print("\n── DATA QUALITY REPORT ─────────────────────────────────")
    n_total = len(data)
    n_hv_nan = data["hv_20"].isna().sum()
    n_iv_nan = data["iv_rank"].isna().sum()

    print(f"  Total rows       : {n_total}")
    print(f"  Date range       : {data.index[0].date()} → {data.index[-1].date()}")
    print(f"  hv_20 NaN rows   : {n_hv_nan}  ({n_hv_nan/n_total:.1%})")
    print(f"  iv_rank NaN rows : {n_iv_nan}  ({n_iv_nan/n_total:.1%})")

    # Check for zero-vol days
    zero_vol = (data["hv_20"] <= 0).sum()
    print(f"  Zero-vol rows    : {zero_vol}")

    # Check for weekend dates
    weekends = data[data.index.dayofweek >= 5]
    print(f"  Weekend rows     : {len(weekends)}  (should be 0)")

    # Regime distribution
    print(f"\n  Regime distribution:")
    for regime, count in data["regime"].value_counts().items():
        print(f"    {regime:<12} : {count:>4}  ({count/n_total:.1%})")

    # IV rank distribution
    valid_ivr = data["iv_rank"].dropna()
    print(f"\n  IV rank stats    : min={valid_ivr.min():.1f}  "
          f"median={valid_ivr.median():.1f}  max={valid_ivr.max():.1f}")
    print(f"  IV rank >= 30    : {(valid_ivr >= 30).sum()}  ({(valid_ivr >= 30).mean():.1%})")

    if zero_vol > 5:
        print("\n  [WARN] Excessive zero-vol days — verify data source")
    if len(weekends) > 0:
        print("\n  [WARN] Weekend rows present — index filtering may be needed")
    print("─" * 55)


def run(start: str = "2020-01-01", end: str = "2023-12-31", output: str = "session_data.csv") -> pd.DataFrame:
    """Full pipeline: fetch → engineer → QC → write CSV."""
    print(f"Options Data Pipeline")
    print(f"Period: {start} → {end}\n")

    # 1. Fetch
    raw = fetch_spx(start, end)

    # 2. Engineer
    data = engineer_features(raw)

    # 3. Quality check
    quality_checks(data)

    # 4. Drop rows where core features are NaN (warm-up period)
    clean = data.dropna(subset=["hv_20", "iv_rank"])
    n_dropped = len(data) - len(clean)
    print(f"\n  Dropped {n_dropped} warm-up rows (NaN hv_20 or iv_rank)")
    print(f"  Final rows: {len(clean)}")

    # 5. Write CSV
    out_path = Path(__file__).parent / output
    clean.to_csv(out_path, encoding="utf-8")
    print(f"\n  Saved: {out_path}")
    print(f"  Columns: {list(clean.columns)}")

    return clean


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare SPX options session data")
    parser.add_argument("--start", default="2020-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end",   default="2023-12-31", help="End date YYYY-MM-DD")
    parser.add_argument("--output", default="session_data.csv", help="Output filename")
    args = parser.parse_args()

    data = run(start=args.start, end=args.end, output=args.output)
    print("\nPipeline complete.")
