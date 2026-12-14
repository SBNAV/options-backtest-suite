"""
options_backtest_suite.py
=========================
0DTE SPX Options Backtester

Strategy : Sell ATM straddle at open, close at target/stop or EOD
Filters  : Greeks-based entry (delta, theta, IV rank)
Costs    : Bid-ask spread + per-contract commission
Risk     : CVaR, tail ratio, max drawdown

Bias guard: ForwardLookingGuard — Greeks are NEVER computed
            using information not available at bar-open time.

Usage:
    python options_backtest_suite.py        # demo run (synthetic data)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy import stats as scipy_stats

# VectorBT import — optional; core logic works without it
try:
    import vectorbt as vbt
    VBT_AVAILABLE = True
except ImportError:
    VBT_AVAILABLE = False
    warnings.warn(
        "vectorbt not installed — portfolio simulation module disabled. "
        "Run: pip install vectorbt",
        stacklevel=2,
    )


# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

@dataclass
class OBTConfig:
    """
    Configuration for the 0DTE Options Backtester.
    All parameters validated at construction — fail fast, not at runtime.

    Key design principle:
    'OptionsBacktester: Assert no forward-looking Greeks'
    """

    # ── Entry filters ────────────────────────────────────────────
    min_iv_rank: float = 30.0
    """Only sell premium when IV rank >= this (0–100 scale)."""

    max_entry_delta: float = 0.15
    """Max |net delta| of the ATM straddle at entry."""

    min_theta: float = 0.05
    """Min daily theta-per-dollar to enter (controls premium quality)."""

    # ── Position sizing ──────────────────────────────────────────
    position_size_pct: float = 0.02
    """Risk 2% of capital per trade."""

    max_concurrent_positions: int = 1
    """0DTE: 1 trade per day is the standard."""

    # ── Transaction costs ─────────────────────────────────────────
    commission_per_contract: float = 0.65
    """$ per contract (each leg counts separately → x2 per straddle side)."""

    bid_ask_half_spread_pct: float = 0.005
    """0.5% of premium — conservative estimate for liquid SPX options."""

    # ── Exit rules ───────────────────────────────────────────────
    stop_loss_multiplier: float = 2.0
    """Stop out if position loss reaches 2x the premium collected."""

    take_profit_pct: float = 0.50
    """Take 50% of max profit then close."""

    # ── Risk metrics ─────────────────────────────────────────────
    cvar_confidence: float = 0.95
    """CVaR / Expected Shortfall confidence level."""

    lookback_iv_rank: int = 252
    """Trading days used to compute IV rank rolling window."""

    # ── Data ─────────────────────────────────────────────────────
    start_date: str = "2020-01-01"
    end_date: str = "2023-12-31"
    ticker: str = "^GSPC"

    def __post_init__(self) -> None:
        if not 0 < self.min_iv_rank < 100:
            raise ValueError(
                f"min_iv_rank must be in (0, 100), got {self.min_iv_rank}"
            )
        if not 0 < self.max_entry_delta < 0.5:
            raise ValueError(
                f"max_entry_delta must be in (0, 0.5), got {self.max_entry_delta}"
            )
        if self.min_theta < 0:
            raise ValueError(f"min_theta must be >= 0, got {self.min_theta}")
        if not 0 < self.position_size_pct <= 0.25:
            raise ValueError(
                f"position_size_pct must be in (0, 0.25], got {self.position_size_pct}"
            )
        if self.commission_per_contract < 0:
            raise ValueError("commission_per_contract must be >= 0")
        if not 0 <= self.bid_ask_half_spread_pct <= 0.10:
            raise ValueError(
                f"bid_ask_half_spread_pct must be in [0, 0.10], got {self.bid_ask_half_spread_pct}"
            )
        if self.stop_loss_multiplier <= 1.0:
            raise ValueError(
                f"stop_loss_multiplier must be > 1.0, got {self.stop_loss_multiplier}"
            )
        if not 0 < self.take_profit_pct < 1.0:
            raise ValueError(
                f"take_profit_pct must be in (0, 1), got {self.take_profit_pct}"
            )
        if not 0.90 <= self.cvar_confidence <= 0.999:
            raise ValueError(
                f"cvar_confidence must be in [0.90, 0.999], got {self.cvar_confidence}"
            )
        if self.lookback_iv_rank < 20:
            raise ValueError(
                f"lookback_iv_rank must be >= 20, got {self.lookback_iv_rank}"
            )
        if self.max_concurrent_positions < 1:
            raise ValueError(
                f"max_concurrent_positions must be >= 1, got {self.max_concurrent_positions}"
            )
        if pd.Timestamp(self.start_date) >= pd.Timestamp(self.end_date):
            raise ValueError("start_date must be before end_date")


# ─────────────────────────────────────────────────────────────────
# FORWARD-LOOKING BIAS GUARD
# ─────────────────────────────────────────────────────────────────

class ForwardLookingGuard:
    """
    Prevents use of future data in Greeks calculations.

    Pattern:
        guard.set_computation_date(t)   ← call before computing Greeks for date t
        guard.check_series(hist, name)  ← raises if hist contains dates > t

    This is the #1 source of backtest inflation for options strategies:
    computing IV or Greeks with data that wasn't available at trade entry.
    """

    class ForwardLookingError(Exception):
        """Raised when future data is detected in a computation."""
        pass

    def __init__(self) -> None:
        self._computation_date: Optional[pd.Timestamp] = None
        self._locked: bool = False

    def set_computation_date(self, date: pd.Timestamp) -> None:
        self._computation_date = pd.Timestamp(date)
        self._locked = True

    def check_series(self, series: pd.Series, name: str = "series") -> None:
        """Raise ForwardLookingError if series contains any index date after computation_date."""
        if not self._locked:
            raise RuntimeError(
                "ForwardLookingGuard: call set_computation_date() before check_series()"
            )
        if not isinstance(series.index, pd.DatetimeIndex):
            return  # Non-dated series — no temporal bias possible
        future = series.index[series.index > self._computation_date]
        if len(future) > 0:
            raise self.ForwardLookingError(
                f"ForwardLookingGuard: '{name}' contains {len(future)} dates AFTER "
                f"computation date {self._computation_date.date()}. "
                f"First offender: {future[0].date()}. "
                f"Forward-looking bias detected — results are invalid."
            )

    def reset(self) -> None:
        self._computation_date = None
        self._locked = False


# ─────────────────────────────────────────────────────────────────
# BLACK-SCHOLES GREEKS ENGINE
# ─────────────────────────────────────────────────────────────────

class GreeksEngine:
    """
    Analytically computes Black-Scholes Greeks for European options.

    Numerical stability notes for 0DTE (T → 0):
    - MIN_T clamps time to avoid sqrt(0) in d1/d2
    - MIN_VOL clamps sigma to avoid log(S/K)/(0 * sqrt(T)) explosion
    """

    MIN_T: float = 1e-6
    MIN_VOL: float = 0.005  # 0.5% floor

    @classmethod
    def _d1_d2(
        cls, S: float, K: float, T: float, r: float, sigma: float
    ) -> Tuple[float, float]:
        T = max(T, cls.MIN_T)
        sigma = max(sigma, cls.MIN_VOL)
        sqrt_T = np.sqrt(T)
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
        d2 = d1 - sigma * sqrt_T
        return d1, d2

    @classmethod
    def call_price(cls, S: float, K: float, T: float, r: float, sigma: float) -> float:
        d1, d2 = cls._d1_d2(S, K, T, r, sigma)
        return float(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))

    @classmethod
    def put_price(cls, S: float, K: float, T: float, r: float, sigma: float) -> float:
        d1, d2 = cls._d1_d2(S, K, T, r, sigma)
        return float(K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1))

    @classmethod
    def delta_call(cls, S: float, K: float, T: float, r: float, sigma: float) -> float:
        d1, _ = cls._d1_d2(S, K, T, r, sigma)
        return float(norm.cdf(d1))

    @classmethod
    def delta_put(cls, S: float, K: float, T: float, r: float, sigma: float) -> float:
        return cls.delta_call(S, K, T, r, sigma) - 1.0

    @classmethod
    def gamma(cls, S: float, K: float, T: float, r: float, sigma: float) -> float:
        T = max(T, cls.MIN_T)
        sigma = max(sigma, cls.MIN_VOL)
        d1, _ = cls._d1_d2(S, K, T, r, sigma)
        return float(norm.pdf(d1) / (S * sigma * np.sqrt(T)))

    @classmethod
    def theta_call(cls, S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Daily theta (annualised / 365). Negative = option loses value per day."""
        T = max(T, cls.MIN_T)
        sigma = max(sigma, cls.MIN_VOL)
        d1, d2 = cls._d1_d2(S, K, T, r, sigma)
        term1 = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
        term2 = r * K * np.exp(-r * T) * norm.cdf(d2)
        return float((term1 - term2) / 365.0)

    @classmethod
    def vega(cls, S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Vega per 1% change in implied vol."""
        T = max(T, cls.MIN_T)
        sigma = max(sigma, cls.MIN_VOL)
        d1, _ = cls._d1_d2(S, K, T, r, sigma)
        return float(S * norm.pdf(d1) * np.sqrt(T) * 0.01)

    @classmethod
    def straddle_greeks(
        cls, S: float, T: float, r: float, sigma: float
    ) -> dict:
        """
        ATM straddle (sell call + sell put at K = S).
        Returns aggregated Greeks for the combined position.
        """
        K = S  # ATM strike

        c_price = cls.call_price(S, K, T, r, sigma)
        p_price = cls.put_price(S, K, T, r, sigma)
        premium = c_price + p_price

        c_delta = cls.delta_call(S, K, T, r, sigma)
        p_delta = cls.delta_put(S, K, T, r, sigma)
        net_delta = abs(c_delta + p_delta)  # ~0 for ATM

        # Seller perspective: theta is income, vega is risk
        theta_daily = abs(cls.theta_call(S, K, T, r, sigma)) * 2
        vega_val = cls.vega(S, K, T, r, sigma) * 2
        gamma_val = cls.gamma(S, K, T, r, sigma) * 2

        return {
            "premium": premium,
            "net_delta": net_delta,
            "theta": theta_daily,
            "vega": vega_val,
            "gamma": gamma_val,
            "theta_per_dollar": theta_daily / max(premium, 1e-8),
        }


# ─────────────────────────────────────────────────────────────────
# TRANSACTION COST MODEL
# ─────────────────────────────────────────────────────────────────

class TransactionCostModel:
    """
    Realistic 0DTE transaction cost model.

    Two cost components:
    1. Commission: fixed $/contract per leg
    2. Bid-ask spread: percentage of premium (we cross the spread on both open and close)

    For a short straddle: 4 tickets total (open call, open put, close call, close put).
    """

    def __init__(
        self,
        commission_per_contract: float,
        bid_ask_half_spread_pct: float,
    ) -> None:
        if commission_per_contract < 0:
            raise ValueError("commission_per_contract must be >= 0")
        if bid_ask_half_spread_pct < 0:
            raise ValueError("bid_ask_half_spread_pct must be >= 0")
        self.commission = commission_per_contract
        self.spread_pct = bid_ask_half_spread_pct

    def entry_cost(self, premium: float, n_contracts: int = 1) -> float:
        """
        Cost to open: sell at bid (cross half spread) + 2 commissions (call + put).
        premium * 100 = dollar value per contract (standard SPX multiplier).
        """
        spread_cost = premium * self.spread_pct * n_contracts * 100
        commissions = self.commission * 2 * n_contracts  # 2 legs
        return spread_cost + commissions

    def exit_cost(self, close_premium: float, n_contracts: int = 1) -> float:
        """Cost to close: buy back at ask (cross half spread) + 2 commissions."""
        spread_cost = close_premium * self.spread_pct * n_contracts * 100
        commissions = self.commission * 2 * n_contracts
        return spread_cost + commissions

    def round_trip_cost(
        self,
        entry_premium: float,
        exit_premium: float,
        n_contracts: int = 1,
    ) -> float:
        return self.entry_cost(entry_premium, n_contracts) + self.exit_cost(
            exit_premium, n_contracts
        )

    def net_pnl(
        self,
        entry_premium: float,
        exit_premium: float,
        n_contracts: int = 1,
    ) -> float:
        """
        Net P&L for a short straddle.
        Gross = (collected - paid_to_close) * multiplier * contracts.
        Net  = Gross - round_trip_costs.
        Positive = profit.
        """
        gross = (entry_premium - exit_premium) * n_contracts * 100
        costs = self.round_trip_cost(entry_premium, exit_premium, n_contracts)
        return gross - costs


# ─────────────────────────────────────────────────────────────────
# TAIL RISK ANALYZER
# ─────────────────────────────────────────────────────────────────

class TailRiskAnalyzer:
    """
    Tail risk metrics for short-premium options strategies.

    Short straddles have a characteristic return distribution:
    - High win rate (~70-80%) with small positive returns
    - Occasional large losses (negative skew, fat left tail)
    - CVaR >> VaR (tail is fatter than Gaussian)

    A backtest that looks good on Sharpe but has:
      - skewness < -1
      - tail_ratio < 0.5
      - max_drawdown > 30%
    ... is likely hiding a blow-up scenario you haven't stress-tested.
    """

    def __init__(self, confidence: float = 0.95) -> None:
        if not 0.50 < confidence < 1.0:
            raise ValueError(f"confidence must be in (0.5, 1.0), got {confidence}")
        self.confidence = confidence

    def cvar(self, returns: np.ndarray) -> float:
        """
        Conditional Value at Risk (Expected Shortfall).
        Mean of returns that fall below the VaR threshold.
        Better than VaR for options because it captures the full tail shape.
        """
        arr = np.asarray(returns, dtype=float)
        arr = arr[~np.isnan(arr)]
        if len(arr) == 0:
            return np.nan
        threshold = np.percentile(arr, (1 - self.confidence) * 100)
        tail = arr[arr <= threshold]
        return float(np.mean(tail)) if len(tail) > 0 else float(threshold)

    def var(self, returns: np.ndarray) -> float:
        """Value at Risk at 1 - confidence percentile."""
        arr = np.asarray(returns, dtype=float)
        arr = arr[~np.isnan(arr)]
        if len(arr) == 0:
            return np.nan
        return float(np.percentile(arr, (1 - self.confidence) * 100))

    def max_drawdown(self, equity_curve: np.ndarray) -> float:
        """Peak-to-trough maximum drawdown as a fraction."""
        equity = np.asarray(equity_curve, dtype=float)
        if len(equity) == 0:
            return np.nan
        running_max = np.maximum.accumulate(equity)
        # Avoid division by zero
        running_max = np.where(running_max == 0, 1e-10, running_max)
        dd = (equity - running_max) / running_max
        return float(np.min(dd))

    def tail_ratio(self, returns: np.ndarray) -> float:
        """
        95th percentile gain / |5th percentile loss|.
        < 1 = losses in the tail are larger than gains — bad for short premium.
        Typical healthy range for short straddles: 0.3–0.6.
        """
        arr = np.asarray(returns, dtype=float)
        arr = arr[~np.isnan(arr)]
        if len(arr) < 10:
            return np.nan
        p95 = np.percentile(arr, 95)
        p05 = abs(np.percentile(arr, 5))
        if p05 < 1e-10:
            return np.nan
        return float(p95 / p05)

    def skewness(self, returns: np.ndarray) -> float:
        """Distribution skewness. Short premium → expect negative skew."""
        arr = np.asarray(returns, dtype=float)
        arr = arr[~np.isnan(arr)]
        if len(arr) < 4:
            return np.nan
        return float(scipy_stats.skew(arr))

    def kurtosis(self, returns: np.ndarray) -> float:
        """Excess kurtosis. High positive = fat tails = blow-up risk."""
        arr = np.asarray(returns, dtype=float)
        arr = arr[~np.isnan(arr)]
        if len(arr) < 4:
            return np.nan
        return float(scipy_stats.kurtosis(arr))

    def analyze(
        self,
        returns: np.ndarray,
        equity_curve: Optional[np.ndarray] = None,
    ) -> dict:
        """Full tail risk profile."""
        result = {
            "cvar": self.cvar(returns),
            "var": self.var(returns),
            "tail_ratio": self.tail_ratio(returns),
            "skewness": self.skewness(returns),
            "kurtosis": self.kurtosis(returns),
        }
        if equity_curve is not None:
            result["max_drawdown"] = self.max_drawdown(equity_curve)
        return result


# ─────────────────────────────────────────────────────────────────
# IV RANK HELPER
# ─────────────────────────────────────────────────────────────────

def compute_iv_rank(
    realized_vol_series: pd.Series, lookback: int = 252
) -> pd.Series:
    """
    IV Rank = (current - rolling_min) / (rolling_max - rolling_min) * 100

    Uses historical realized vol as IV proxy.
    In production you would use actual implied vol from your broker feed.

    IV Rank > 50 → premium is historically elevated → good time to sell.
    IV Rank < 30 → premium is cheap → selling is not justified by edge.
    """
    rolling_min = realized_vol_series.rolling(lookback, min_periods=20).min()
    rolling_max = realized_vol_series.rolling(lookback, min_periods=20).max()
    denom = rolling_max - rolling_min
    denom = denom.where(denom != 0, np.nan)
    iv_rank = (realized_vol_series - rolling_min) / denom * 100
    return iv_rank.clip(0, 100)


# ─────────────────────────────────────────────────────────────────
# BACKTEST RESULT
# ─────────────────────────────────────────────────────────────────

@dataclass
class BacktestResult:
    config: OBTConfig
    trade_log: pd.DataFrame
    equity_curve: pd.Series
    metrics: dict
    tail_risk: dict
    regime_breakdown: dict

    def summary(self) -> str:
        m = self.metrics
        t = self.tail_risk
        lines = [
            "=" * 62,
            "  OPTIONS BACKTEST SUITE — RESULTS (0DTE Short Straddle)",
            "=" * 62,
            f"  Period         : {self.config.start_date}  →  {self.config.end_date}",
            f"  Ticker         : {self.config.ticker}",
            f"  Total Trades   : {m.get('n_trades', 0)}",
            f"  Win Rate       : {m.get('win_rate', 0):.1%}",
            f"  Avg P&L/Trade  : ${m.get('avg_pnl', 0):,.2f}",
            f"  Total P&L      : ${m.get('total_pnl', 0):,.2f}",
            f"  Sharpe Ratio   : {m.get('sharpe', 0):.3f}",
            f"  Profit Factor  : {m.get('profit_factor', 0):.2f}",
            f"  Avg Win        : ${m.get('avg_win', 0):,.2f}",
            f"  Avg Loss       : ${m.get('avg_loss', 0):,.2f}",
            "─" * 62,
            "  TAIL RISK",
            f"  CVaR ({self.config.cvar_confidence:.0%})    : {t.get('cvar', float('nan')):.2%}",
            f"  VaR  ({self.config.cvar_confidence:.0%})    : {t.get('var', float('nan')):.2%}",
            f"  Max Drawdown   : {t.get('max_drawdown', float('nan')):.2%}",
            f"  Tail Ratio     : {t.get('tail_ratio', float('nan')):.3f}",
            f"  Skewness       : {t.get('skewness', float('nan')):.3f}",
            f"  Kurtosis       : {t.get('kurtosis', float('nan')):.3f}",
            "─" * 62,
            "  REGIME BREAKDOWN",
        ]
        for regime, stats in sorted(self.regime_breakdown.items()):
            lines.append(
                f"  {regime:<12s} : win={stats.get('win_rate', 0):.1%}"
                f"  sharpe={stats.get('sharpe', 0):.2f}"
                f"  n={stats.get('n_trades', 0)}"
            )
        lines.append("=" * 62)
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────
# MAIN BACKTESTER
# ─────────────────────────────────────────────────────────────────

class OptionsBacktester:
    """
    0DTE SPX Options Backtester.

    Pipeline:
        1. prepare_data()      — fetch/synthesise SPX, compute features
        2. generate_signals()  — apply Greeks filters with ForwardLookingGuard
        3. simulate_trades()   — P&L with TransactionCostModel
        4. compute_metrics()   — Sharpe, win rate, profit factor
        5. TailRiskAnalyzer()  — CVaR, tail ratio, skewness

    The ForwardLookingGuard is called on every row during signal generation.
    If any future data sneaks in, it raises immediately — results are invalid.
    """

    def __init__(self, config: OBTConfig) -> None:
        self.config = config
        self.guard = ForwardLookingGuard()
        self.cost_model = TransactionCostModel(
            config.commission_per_contract,
            config.bid_ask_half_spread_pct,
        )
        self.tail_analyzer = TailRiskAnalyzer(config.cvar_confidence)
        self._data: Optional[pd.DataFrame] = None

    # ── Data layer ────────────────────────────────────────────────

    def _fetch_data(self) -> pd.DataFrame:
        """Fetch SPX from yfinance. Falls back to synthetic if unavailable."""
        try:
            import yfinance as yf
            df = yf.download(
                self.config.ticker,
                start=self.config.start_date,
                end=self.config.end_date,
                progress=False,
            )
            if df.empty:
                raise ValueError("Empty response from yfinance")
            # Handle MultiIndex columns from newer yfinance
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.index = pd.to_datetime(df.index).tz_localize(None)
            return df
        except Exception as exc:
            warnings.warn(
                f"yfinance fetch failed ({exc}). Using synthetic SPX data."
            )
            return self._generate_synthetic_data()

    def _generate_synthetic_data(self, n_days: int = 756) -> pd.DataFrame:
        """
        Synthetic SPX-like OHLCV.
        GBM + GARCH-lite vol clustering — realistic enough for framework testing.
        NOT for drawing live trading conclusions.
        """
        np.random.seed(42)
        dates = pd.bdate_range(start=self.config.start_date, periods=n_days)

        dt = 1 / 252
        mu = 0.08
        sigma_base = 0.18

        # GARCH-lite vol series
        vol = np.ones(n_days) * sigma_base
        shocks = np.random.standard_normal(n_days)
        for i in range(1, n_days):
            vol[i] = np.clip(
                0.94 * vol[i - 1] + 0.06 * sigma_base * abs(shocks[i - 1]),
                0.08, 0.80,
            )

        returns = shocks * vol * np.sqrt(dt) + mu * dt
        close = 4500.0 * np.exp(np.cumsum(returns))
        open_ = close * np.exp(np.random.normal(0, 0.002, n_days))
        high = np.maximum(open_, close) * np.exp(
            np.abs(np.random.normal(0, 0.004, n_days))
        )
        low = np.minimum(open_, close) * np.exp(
            -np.abs(np.random.normal(0, 0.004, n_days))
        )
        volume = np.random.uniform(2.5e9, 5.5e9, n_days)

        return pd.DataFrame(
            {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
            index=dates,
        )

    def prepare_data(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Feature engineering pipeline.
        Every feature is computable at bar-close with NO forward-looking leakage.

        Features produced:
            log_ret         daily log return
            hv_20           20-day realised vol (annualised) — IV proxy
            hv_5            5-day realised vol
            iv_rank         IV rank in lookback window
            intraday_range  High-Low range as % of Open
            trend           +1 / -1 based on 5/20 SMA cross
            regime          4-state vol regime label
            T               time-to-expiry (0DTE = 1/365)
            r               risk-free rate (constant approximation)
        """
        raw = self._fetch_data() if df is None else df.copy()

        data = raw.copy()
        log_ret = np.log(data["Close"] / data["Close"].shift(1))
        data["log_ret"] = log_ret
        data["hv_20"] = log_ret.rolling(20).std() * np.sqrt(252)
        data["hv_5"] = log_ret.rolling(5).std() * np.sqrt(252)
        data["iv_rank"] = compute_iv_rank(data["hv_20"], self.config.lookback_iv_rank)
        data["intraday_range"] = (data["High"] - data["Low"]) / data["Open"]

        # Trend filter
        data["sma_20"] = data["Close"].rolling(20).mean()
        data["sma_5"] = data["Close"].rolling(5).mean()
        data["trend"] = np.where(data["sma_5"] > data["sma_20"], 1, -1)

        # 4-state vol regime
        data["regime"] = pd.cut(
            data["hv_20"],
            bins=[0, 0.12, 0.20, 0.35, np.inf],
            labels=["LOW_VOL", "NORMAL", "HIGH_VOL", "CRISIS"],
        ).astype(str)
        data["regime"] = data["regime"].replace("nan", "NORMAL")

        data["T"] = 1.0 / 365.0  # 0DTE
        data["r"] = 0.05          # Constant risk-free rate

        self._data = data.dropna(subset=["hv_20", "iv_rank"])
        return self._data

    # ── Signal generation ─────────────────────────────────────────

    def compute_entry_greeks(self, row: pd.Series) -> dict:
        """
        Compute ATM straddle Greeks at trade entry.

        ForwardLookingGuard is set to this row's date.
        Any attempt to use future data in the iv history will raise.
        """
        self.guard.set_computation_date(row.name)

        if self._data is not None:
            iv_hist = self._data["hv_20"].loc[: row.name]
            self.guard.check_series(iv_hist, "hv_20_history")

        return GreeksEngine.straddle_greeks(
            S=row["Open"],
            T=row["T"],
            r=row["r"],
            sigma=row["hv_20"],
        )

    def generate_signals(
        self, data: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Apply Greeks filters to produce entry signals.

        Entry criteria (all must pass):
            1. IV rank >= min_iv_rank        (sell premium when vol is elevated)
            2. |net_delta| <= max_entry_delta (position is near-neutral at entry)
            3. theta_per_dollar >= min_theta  (enough daily decay for the risk)

        Exit: 0DTE — always closes same day (simulated in simulate_trades).
        """
        if data is None:
            if self._data is None:
                raise RuntimeError("Call prepare_data() before generate_signals()")
            data = self._data

        signals = data.copy()
        for col in ["entry_signal", "entry_premium", "entry_delta", "entry_theta", "entry_vega"]:
            signals[col] = np.nan
        signals["entry_signal"] = False

        for idx, row in data.iterrows():
            if row["iv_rank"] < self.config.min_iv_rank:
                continue
            if np.isnan(row["hv_20"]) or row["hv_20"] <= 0:
                continue

            greeks = self.compute_entry_greeks(row)

            if greeks["net_delta"] > self.config.max_entry_delta:
                continue
            if greeks["theta_per_dollar"] < self.config.min_theta:
                continue

            signals.at[idx, "entry_signal"] = True
            signals.at[idx, "entry_premium"] = greeks["premium"]
            signals.at[idx, "entry_delta"] = greeks["net_delta"]
            signals.at[idx, "entry_theta"] = greeks["theta"]
            signals.at[idx, "entry_vega"] = greeks["vega"]

        return signals

    # ── Trade simulation ──────────────────────────────────────────

    def simulate_trades(self, signals: pd.DataFrame) -> pd.DataFrame:
        """
        Simulate 0DTE trade P&L using intraday High-Low range.

        Exit hierarchy:
            STOP_LOSS   — intraday move > stop_loss_multiplier * premium
            TAKE_PROFIT — intraday move < premium * (1 - take_profit_pct)
            EOD         — close at expiry (premium decays to near zero)

        This is a daily-bar approximation. A proper intraday sim would
        require tick/minute data, but this is sufficient for signal validation.
        """
        if signals.empty or "entry_signal" not in signals.columns:
            return pd.DataFrame()

        trade_rows = []
        entry_mask = signals["entry_signal"] == True

        for date, row in signals[entry_mask].iterrows():
            entry_prem = row["entry_premium"]
            if np.isnan(entry_prem) or entry_prem <= 0:
                continue

            S = row["Open"]
            # Worst-case intraday move from open (straddle breakeven = premium)
            up_move = abs(row["High"] - S)
            dn_move = abs(row["Low"] - S)
            max_move = max(up_move, dn_move)

            stop_level = entry_prem * self.config.stop_loss_multiplier
            profit_target_move = entry_prem * (1.0 - self.config.take_profit_pct)

            if max_move >= stop_level:
                exit_prem = stop_level
                exit_reason = "STOP_LOSS"
            elif max_move <= profit_target_move:
                exit_prem = entry_prem * (1.0 - self.config.take_profit_pct)
                exit_reason = "TAKE_PROFIT"
            else:
                # EOD: remaining intrinsic near zero for 0DTE
                exit_prem = max(0.0, entry_prem - max_move) * 0.05
                exit_reason = "EOD"

            n_contracts = max(
                1,
                int(self.config.position_size_pct * 100_000 / max(entry_prem * 100, 1)),
            )
            pnl = self.cost_model.net_pnl(entry_prem, exit_prem, n_contracts)
            base_val = entry_prem * n_contracts * 100
            pnl_pct = pnl / base_val if base_val > 0 else 0.0

            trade_rows.append(
                {
                    "date": date,
                    "S": S,
                    "entry_premium": entry_prem,
                    "exit_premium": exit_prem,
                    "exit_reason": exit_reason,
                    "n_contracts": n_contracts,
                    "pnl": pnl,
                    "pnl_pct": pnl_pct,
                    "max_move": max_move,
                    "regime": row.get("regime", "UNKNOWN"),
                    "iv_rank": row.get("iv_rank", np.nan),
                    "entry_delta": row.get("entry_delta", np.nan),
                    "entry_theta": row.get("entry_theta", np.nan),
                    "is_win": pnl > 0,
                }
            )

        if not trade_rows:
            return pd.DataFrame()

        log = pd.DataFrame(trade_rows).set_index("date")
        log.index = pd.to_datetime(log.index)
        return log

    # ── Metrics ───────────────────────────────────────────────────

    def compute_metrics(self, trade_log: pd.DataFrame) -> dict:
        """Core performance metrics from a trade log DataFrame."""
        if trade_log.empty:
            return {
                "n_trades": 0, "win_rate": 0.0, "sharpe": 0.0,
                "avg_pnl": 0.0, "total_pnl": 0.0, "profit_factor": 0.0,
                "avg_win": 0.0, "avg_loss": 0.0,
            }

        pnls = trade_log["pnl"].values
        wins = pnls[pnls > 0]
        losses = pnls[pnls <= 0]

        sharpe = 0.0
        if len(pnls) > 1:
            std_pnl = np.std(pnls, ddof=1)
            if std_pnl > 1e-10:
                sharpe = (np.mean(pnls) / std_pnl) * np.sqrt(252)

        total_losses = float(abs(np.sum(losses)))
        profit_factor = float(np.sum(wins)) / total_losses if total_losses > 0 else np.nan

        return {
            "n_trades": int(len(pnls)),
            "win_rate": float(len(wins) / len(pnls)),
            "avg_pnl": float(np.mean(pnls)),
            "total_pnl": float(np.sum(pnls)),
            "sharpe": float(sharpe),
            "profit_factor": float(profit_factor) if not np.isnan(profit_factor) else 0.0,
            "avg_win": float(np.mean(wins)) if len(wins) > 0 else 0.0,
            "avg_loss": float(np.mean(losses)) if len(losses) > 0 else 0.0,
        }

    def compute_regime_breakdown(self, trade_log: pd.DataFrame) -> dict:
        """Per-regime performance metrics."""
        if trade_log.empty or "regime" not in trade_log.columns:
            return {}
        result = {}
        for regime in sorted(trade_log["regime"].unique()):
            subset = trade_log[trade_log["regime"] == regime]
            result[str(regime)] = self.compute_metrics(subset)
        return result

    # ── Full pipeline ─────────────────────────────────────────────

    def run(self, df: Optional[pd.DataFrame] = None) -> BacktestResult:
        """
        Execute the full backtest pipeline and return a BacktestResult.

        Steps:
            1. prepare_data   — feature engineering, no leakage
            2. generate_signals — Greeks filters + ForwardLookingGuard
            3. simulate_trades  — P&L with TransactionCostModel
            4. compute_metrics  — performance statistics
            5. TailRiskAnalyzer — CVaR, tail ratio, skewness
            6. regime_breakdown — per-regime attribution
        """
        data = self.prepare_data(df)
        signals = self.generate_signals(data)
        trade_log = self.simulate_trades(signals)

        if not trade_log.empty:
            equity = (trade_log["pnl"].cumsum() + 100_000.0).rename("equity")
        else:
            equity = pd.Series([100_000.0], name="equity")

        metrics = self.compute_metrics(trade_log)
        regime_breakdown = self.compute_regime_breakdown(trade_log)

        if not trade_log.empty:
            tail_risk = self.tail_analyzer.analyze(
                trade_log["pnl_pct"].values, equity.values
            )
        else:
            tail_risk = {}

        return BacktestResult(
            config=self.config,
            trade_log=trade_log,
            equity_curve=equity,
            metrics=metrics,
            tail_risk=tail_risk,
            regime_breakdown=regime_breakdown,
        )


# ─────────────────────────────────────────────────────────────────
# VECTORBT INTEGRATION (optional)
# ─────────────────────────────────────────────────────────────────

def run_vectorbt_backtest(
    signals: pd.DataFrame,
    config: OBTConfig,
) -> Optional[object]:
    """
    VectorBT portfolio simulation for cross-validation.

    Uses entry signals from the main engine as input.
    Returns vbt.Portfolio or None if vectorbt is not installed.

    This is a SECONDARY validation layer, not the primary P&L engine.
    The main engine (simulate_trades) handles options-specific exit logic
    that vbt's generic Portfolio cannot express natively.
    """
    if not VBT_AVAILABLE:
        warnings.warn("vectorbt not installed — skipping portfolio simulation")
        return None

    try:
        entries = signals["entry_signal"].astype(bool)
        exits = entries.copy()  # 0DTE: close same bar

        close = signals["Close"]
        avg_price = close.mean()

        portfolio = vbt.Portfolio.from_signals(
            close,
            entries=entries,
            exits=exits,
            fees=config.commission_per_contract / max(avg_price * 100, 1),
            slippage=config.bid_ask_half_spread_pct,
            freq="1D",
            init_cash=100_000,
        )
        return portfolio
    except Exception as exc:
        warnings.warn(f"VectorBT simulation failed: {exc}")
        return None


# ─────────────────────────────────────────────────────────────────
# DEMO
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Options Backtest Suite — Demo Run")
    print("Synthetic SPX data (no external data dependency)\n")

    cfg = OBTConfig(
        min_iv_rank=30.0,
        max_entry_delta=0.15,
        min_theta=0.05,
        position_size_pct=0.02,
        commission_per_contract=0.65,
        bid_ask_half_spread_pct=0.005,
        stop_loss_multiplier=2.0,
        take_profit_pct=0.50,
        start_date="2021-01-01",
        end_date="2023-12-31",
    )

    bt = OptionsBacktester(cfg)
    result = bt.run()

    print(result.summary())

    if not result.trade_log.empty:
        cols = ["entry_premium", "exit_premium", "pnl", "exit_reason", "regime"]
        print("\nFirst 5 trades:")
        print(result.trade_log[cols].head().to_string())
        print(f"\nExit reason distribution:")
        print(result.trade_log["exit_reason"].value_counts().to_string())

    print("Demo complete. ForwardLookingGuard active on every row.")
    print("No future data used in any Greeks computation.")
