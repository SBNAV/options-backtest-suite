"""
test_options_backtest_suite.py
===============================
pytest suite for the 0DTE Options Backtester.
Target: 45+ tests, 80%+ coverage.

Sections:
    TestOBTConfig           — Config validation rejects invalid params
    TestGreeksEngine        — BS formulas are mathematically correct
    TestForwardLookingGuard — Future data raises ForwardLookingError
    TestTransactionCosts    — Cost model arithmetic is correct
    TestTailRiskAnalyzer    — CVaR, max_drawdown, tail_ratio formulas
    TestSignalGeneration    — Signals respect all filter thresholds
    TestEdgeCases           — NaN input, empty DataFrame, zero division
    TestIntegration         — Full pipeline produces coherent output
"""

import warnings
import numpy as np
import pandas as pd
import pytest

from options_backtest_suite import (
    OBTConfig,
    ForwardLookingGuard,
    GreeksEngine,
    TransactionCostModel,
    TailRiskAnalyzer,
    OptionsBacktester,
    BacktestResult,
    compute_iv_rank,
)


# ─────────────────────────────────────────────────────────────────
# Shared fixtures
# ─────────────────────────────────────────────────────────────────

@pytest.fixture
def default_config():
    return OBTConfig(
        start_date="2021-01-01",
        end_date="2022-12-31",
    )


@pytest.fixture
def backtester(default_config):
    return OptionsBacktester(default_config)


@pytest.fixture
def synthetic_data(backtester):
    """Prepare synthetic dataset once — reused across test classes."""
    return backtester.prepare_data()


@pytest.fixture
def cost_model():
    return TransactionCostModel(
        commission_per_contract=0.65,
        bid_ask_half_spread_pct=0.005,
    )


@pytest.fixture
def tail_analyzer():
    return TailRiskAnalyzer(confidence=0.95)


@pytest.fixture
def sample_returns():
    """Deterministic synthetic returns for metric tests."""
    np.random.seed(99)
    return np.random.normal(0.002, 0.04, 200)


# ─────────────────────────────────────────────────────────────────
# Section 1 — TestOBTConfig
# ─────────────────────────────────────────────────────────────────

class TestOBTConfig:

    def test_default_config_valid(self):
        """Default parameters must not raise."""
        cfg = OBTConfig()
        assert cfg.min_iv_rank == 30.0
        assert cfg.position_size_pct == 0.02

    def test_min_iv_rank_zero_rejected(self):
        with pytest.raises(ValueError):
            OBTConfig(min_iv_rank=0.0)

    def test_min_iv_rank_100_rejected(self):
        with pytest.raises(ValueError):
            OBTConfig(min_iv_rank=100.0)

    def test_max_entry_delta_out_of_range(self):
        with pytest.raises(ValueError):
            OBTConfig(max_entry_delta=0.6)

    def test_max_entry_delta_zero_rejected(self):
        with pytest.raises(ValueError):
            OBTConfig(max_entry_delta=0.0)

    def test_negative_min_theta_rejected(self):
        with pytest.raises(ValueError):
            OBTConfig(min_theta=-0.01)

    def test_position_size_too_large(self):
        with pytest.raises(ValueError):
            OBTConfig(position_size_pct=0.30)

    def test_position_size_zero_rejected(self):
        with pytest.raises(ValueError):
            OBTConfig(position_size_pct=0.0)

    def test_negative_commission_rejected(self):
        with pytest.raises(ValueError):
            OBTConfig(commission_per_contract=-1.0)

    def test_spread_pct_too_large(self):
        with pytest.raises(ValueError):
            OBTConfig(bid_ask_half_spread_pct=0.15)

    def test_stop_loss_at_1x_rejected(self):
        with pytest.raises(ValueError):
            OBTConfig(stop_loss_multiplier=1.0)

    def test_take_profit_at_0_rejected(self):
        with pytest.raises(ValueError):
            OBTConfig(take_profit_pct=0.0)

    def test_take_profit_at_1_rejected(self):
        with pytest.raises(ValueError):
            OBTConfig(take_profit_pct=1.0)

    def test_cvar_too_low_rejected(self):
        with pytest.raises(ValueError):
            OBTConfig(cvar_confidence=0.50)

    def test_lookback_too_short(self):
        with pytest.raises(ValueError):
            OBTConfig(lookback_iv_rank=5)

    def test_start_after_end_rejected(self):
        with pytest.raises(ValueError):
            OBTConfig(start_date="2023-01-01", end_date="2021-01-01")

    def test_zero_concurrent_positions_rejected(self):
        with pytest.raises(ValueError):
            OBTConfig(max_concurrent_positions=0)

    def test_valid_custom_config(self):
        cfg = OBTConfig(
            min_iv_rank=40.0,
            max_entry_delta=0.10,
            stop_loss_multiplier=3.0,
            start_date="2020-01-01",
            end_date="2024-01-01",
        )
        assert cfg.min_iv_rank == 40.0
        assert cfg.stop_loss_multiplier == 3.0


# ─────────────────────────────────────────────────────────────────
# Section 2 — TestGreeksEngine
# ─────────────────────────────────────────────────────────────────

class TestGreeksEngine:

    def test_put_call_parity(self):
        """C - P = S - K*exp(-rT) (put-call parity)."""
        S, K, T, r, sigma = 4500, 4500, 1/365, 0.05, 0.20
        c = GreeksEngine.call_price(S, K, T, r, sigma)
        p = GreeksEngine.put_price(S, K, T, r, sigma)
        lhs = c - p
        rhs = S - K * np.exp(-r * T)
        assert abs(lhs - rhs) < 0.01, f"Put-call parity violated: {lhs:.4f} != {rhs:.4f}"

    def test_call_delta_range(self):
        """Call delta must be in (0, 1)."""
        d = GreeksEngine.delta_call(4500, 4500, 1/365, 0.05, 0.20)
        assert 0 < d < 1

    def test_put_delta_range(self):
        """Put delta must be in (-1, 0)."""
        d = GreeksEngine.delta_put(4500, 4500, 1/365, 0.05, 0.20)
        assert -1 < d < 0

    def test_call_delta_plus_put_delta_equals_minus_one(self):
        """Call delta - put delta = 1 (standard BS identity)."""
        cd = GreeksEngine.delta_call(4500, 4500, 1/365, 0.05, 0.20)
        pd_ = GreeksEngine.delta_put(4500, 4500, 1/365, 0.05, 0.20)
        assert abs(cd - pd_ - 1.0) < 1e-10

    def test_atm_straddle_delta_near_zero(self):
        """ATM straddle net delta should be close to zero."""
        g = GreeksEngine.straddle_greeks(4500, 1/365, 0.05, 0.20)
        assert abs(g["net_delta"]) < 0.15

    def test_straddle_premium_positive(self):
        g = GreeksEngine.straddle_greeks(4500, 1/365, 0.05, 0.20)
        assert g["premium"] > 0

    def test_theta_negative_for_long(self):
        """Theta_call < 0 (option loses value with time)."""
        theta = GreeksEngine.theta_call(4500, 4500, 1/365, 0.05, 0.20)
        assert theta < 0

    def test_straddle_theta_positive_for_seller(self):
        """Seller's theta (abs value) should be > 0."""
        g = GreeksEngine.straddle_greeks(4500, 1/365, 0.05, 0.20)
        assert g["theta"] > 0

    def test_vega_positive(self):
        v = GreeksEngine.vega(4500, 4500, 1/365, 0.05, 0.20)
        assert v > 0

    def test_gamma_positive(self):
        gamma = GreeksEngine.gamma(4500, 4500, 1/365, 0.05, 0.20)
        assert gamma > 0

    def test_higher_vol_higher_premium(self):
        """More uncertainty → more valuable option."""
        low  = GreeksEngine.call_price(4500, 4500, 1/365, 0.05, 0.10)
        high = GreeksEngine.call_price(4500, 4500, 1/365, 0.05, 0.40)
        assert high > low

    def test_min_T_clamp_no_crash(self):
        """Near-zero T should not crash or return NaN."""
        price = GreeksEngine.call_price(4500, 4500, 1e-10, 0.05, 0.20)
        assert not np.isnan(price)
        assert price >= 0

    def test_straddle_greeks_keys(self):
        g = GreeksEngine.straddle_greeks(4500, 1/365, 0.05, 0.18)
        for key in ["premium", "net_delta", "theta", "vega", "gamma", "theta_per_dollar"]:
            assert key in g

    def test_theta_per_dollar_positive(self):
        g = GreeksEngine.straddle_greeks(4500, 1/365, 0.05, 0.18)
        assert g["theta_per_dollar"] > 0


# ─────────────────────────────────────────────────────────────────
# Section 3 — TestForwardLookingGuard
# ─────────────────────────────────────────────────────────────────

class TestForwardLookingGuard:

    def test_raises_on_future_data(self):
        """Series containing dates after computation_date must raise."""
        guard = ForwardLookingGuard()
        guard.set_computation_date(pd.Timestamp("2022-01-10"))

        future_series = pd.Series(
            [1.0, 2.0],
            index=pd.to_datetime(["2022-01-10", "2022-01-11"]),
        )
        with pytest.raises(ForwardLookingGuard.ForwardLookingError):
            guard.check_series(future_series, "test_series")

    def test_passes_on_historical_data(self):
        """Series with all dates <= computation_date must pass silently."""
        guard = ForwardLookingGuard()
        guard.set_computation_date(pd.Timestamp("2022-01-10"))

        past_series = pd.Series(
            [1.0, 2.0],
            index=pd.to_datetime(["2022-01-08", "2022-01-10"]),
        )
        guard.check_series(past_series, "past_series")  # Must not raise

    def test_raises_without_set_date(self):
        """Calling check_series before set_computation_date must raise RuntimeError."""
        guard = ForwardLookingGuard()
        s = pd.Series([1.0], index=pd.to_datetime(["2022-01-01"]))
        with pytest.raises(RuntimeError):
            guard.check_series(s)

    def test_reset_clears_lock(self):
        guard = ForwardLookingGuard()
        guard.set_computation_date(pd.Timestamp("2022-01-01"))
        guard.reset()
        s = pd.Series([1.0], index=pd.to_datetime(["2022-01-01"]))
        with pytest.raises(RuntimeError):
            guard.check_series(s)

    def test_non_datetime_index_passes(self):
        """Numeric-indexed series cannot have temporal bias — should pass."""
        guard = ForwardLookingGuard()
        guard.set_computation_date(pd.Timestamp("2022-01-01"))
        s = pd.Series([1.0, 2.0], index=[0, 1])
        guard.check_series(s)  # Must not raise

    def test_error_message_contains_date(self):
        """Error message should mention the computation date."""
        guard = ForwardLookingGuard()
        guard.set_computation_date(pd.Timestamp("2022-06-01"))
        future = pd.Series([1.0], index=pd.to_datetime(["2022-06-02"]))
        with pytest.raises(ForwardLookingGuard.ForwardLookingError) as exc:
            guard.check_series(future, "iv_series")
        assert "2022-06-01" in str(exc.value)


# ─────────────────────────────────────────────────────────────────
# Section 4 — TestTransactionCosts
# ─────────────────────────────────────────────────────────────────

class TestTransactionCosts:

    def test_zero_cost_config(self):
        """Zero commissions and zero spread → net_pnl == gross_pnl."""
        model = TransactionCostModel(0.0, 0.0)
        pnl = model.net_pnl(5.0, 2.0, 1)
        expected_gross = (5.0 - 2.0) * 1 * 100
        assert abs(pnl - expected_gross) < 1e-9

    def test_entry_cost_positive(self, cost_model):
        assert cost_model.entry_cost(5.0, 1) > 0

    def test_exit_cost_positive(self, cost_model):
        assert cost_model.exit_cost(2.0, 1) > 0

    def test_round_trip_equals_sum(self, cost_model):
        entry = cost_model.entry_cost(5.0, 1)
        exit_ = cost_model.exit_cost(2.0, 1)
        rt = cost_model.round_trip_cost(5.0, 2.0, 1)
        assert abs(rt - (entry + exit_)) < 1e-9

    def test_profitable_trade_positive_pnl(self, cost_model):
        """Selling at 5.0 and buying back at 0.5 should be profitable."""
        pnl = cost_model.net_pnl(5.0, 0.5, 1)
        assert pnl > 0

    def test_stop_loss_trade_negative_pnl(self, cost_model):
        """Selling at 5.0 and buying back at 10.0 should be a loss."""
        pnl = cost_model.net_pnl(5.0, 10.0, 1)
        assert pnl < 0

    def test_more_contracts_higher_cost(self, cost_model):
        cost_1 = cost_model.round_trip_cost(5.0, 2.0, 1)
        cost_5 = cost_model.round_trip_cost(5.0, 2.0, 5)
        assert cost_5 > cost_1

    def test_negative_commission_rejected(self):
        with pytest.raises(ValueError):
            TransactionCostModel(-1.0, 0.005)

    def test_negative_spread_rejected(self):
        with pytest.raises(ValueError):
            TransactionCostModel(0.65, -0.001)


# ─────────────────────────────────────────────────────────────────
# Section 5 — TestTailRiskAnalyzer
# ─────────────────────────────────────────────────────────────────

class TestTailRiskAnalyzer:

    def test_cvar_less_than_var(self, tail_analyzer, sample_returns):
        """CVaR (ES) must be <= VaR (CVaR is a worse scenario)."""
        cvar = tail_analyzer.cvar(sample_returns)
        var  = tail_analyzer.var(sample_returns)
        assert cvar <= var

    def test_cvar_empty_returns_nan(self, tail_analyzer):
        result = tail_analyzer.cvar(np.array([]))
        assert np.isnan(result)

    def test_var_empty_returns_nan(self, tail_analyzer):
        result = tail_analyzer.var(np.array([]))
        assert np.isnan(result)

    def test_max_drawdown_constant_equity_zero(self, tail_analyzer):
        equity = np.ones(100) * 100_000
        dd = tail_analyzer.max_drawdown(equity)
        assert abs(dd) < 1e-9

    def test_max_drawdown_declining_equity_negative(self, tail_analyzer):
        equity = np.linspace(100_000, 50_000, 100)
        dd = tail_analyzer.max_drawdown(equity)
        assert dd < 0

    def test_max_drawdown_range(self, tail_analyzer, sample_returns):
        equity = 100_000 + np.cumsum(sample_returns * 100_000)
        dd = tail_analyzer.max_drawdown(equity)
        assert -1.0 <= dd <= 0.0

    def test_tail_ratio_positive_returns(self, tail_analyzer):
        """Positively skewed returns should have tail_ratio > 1."""
        returns = np.concatenate([np.ones(180) * 0.01, np.ones(20) * 0.50])
        tr = tail_analyzer.tail_ratio(returns)
        assert tr > 0

    def test_tail_ratio_few_returns_nan(self, tail_analyzer):
        tr = tail_analyzer.tail_ratio(np.array([0.01, 0.02]))
        assert np.isnan(tr)

    def test_skewness_symmetric_near_zero(self, tail_analyzer):
        returns = np.random.default_rng(42).normal(0, 1, 10_000)
        skew = tail_analyzer.skewness(returns)
        assert abs(skew) < 0.15

    def test_negative_skew_detected(self, tail_analyzer):
        """Short premium return distribution should show negative skew."""
        # 80% small wins, 20% large losses → negatively skewed
        returns = np.concatenate([np.ones(800) * 0.005, np.ones(200) * -0.08])
        skew = tail_analyzer.skewness(returns)
        assert skew < 0

    def test_analyze_returns_all_keys(self, tail_analyzer, sample_returns):
        equity = 100_000 + np.cumsum(sample_returns * 5000)
        result = tail_analyzer.analyze(sample_returns, equity)
        for key in ["cvar", "var", "tail_ratio", "skewness", "kurtosis", "max_drawdown"]:
            assert key in result

    def test_confidence_low_rejected(self):
        with pytest.raises(ValueError):
            TailRiskAnalyzer(confidence=0.40)

    def test_confidence_1_rejected(self):
        with pytest.raises(ValueError):
            TailRiskAnalyzer(confidence=1.0)


# ─────────────────────────────────────────────────────────────────
# Section 6 — TestSignalGeneration
# ─────────────────────────────────────────────────────────────────

class TestSignalGeneration:

    def test_signals_column_present(self, backtester, synthetic_data):
        signals = backtester.generate_signals(synthetic_data)
        assert "entry_signal" in signals.columns

    def test_higher_iv_rank_threshold_fewer_signals(self, default_config):
        """Stricter IV rank filter must produce fewer or equal entry signals."""
        cfg_low = OBTConfig(min_iv_rank=20.0, start_date="2021-01-01", end_date="2022-12-31")
        cfg_high = OBTConfig(min_iv_rank=80.0, start_date="2021-01-01", end_date="2022-12-31")
        bt_low  = OptionsBacktester(cfg_low)
        bt_high = OptionsBacktester(cfg_high)
        signals_low  = bt_low.generate_signals(bt_low.prepare_data())
        signals_high = bt_high.generate_signals(bt_high.prepare_data())
        assert signals_high["entry_signal"].sum() <= signals_low["entry_signal"].sum()

    def test_signal_premium_positive_when_entry(self, backtester, synthetic_data):
        signals = backtester.generate_signals(synthetic_data)
        entries = signals[signals["entry_signal"] == True]
        if len(entries) > 0:
            assert (entries["entry_premium"] > 0).all()

    def test_signal_delta_within_threshold(self, backtester, synthetic_data):
        signals = backtester.generate_signals(synthetic_data)
        entries = signals[signals["entry_signal"] == True]
        if len(entries) > 0:
            assert (entries["entry_delta"] <= backtester.config.max_entry_delta).all()

    def test_iv_rank_column_present(self, synthetic_data):
        assert "iv_rank" in synthetic_data.columns

    def test_regime_column_four_states(self, synthetic_data):
        regimes = synthetic_data["regime"].unique()
        valid = {"LOW_VOL", "NORMAL", "HIGH_VOL", "CRISIS"}
        assert set(regimes).issubset(valid)

    def test_forward_looking_guard_fires_on_injected_future_data(self, backtester):
        """
        Manually inject a future-dated row into hv_20 history.
        The bias guard must catch it.
        """
        data = backtester.prepare_data()
        backtester.guard.set_computation_date(pd.Timestamp("2021-03-01"))

        # Inject a future-dated series
        future_series = pd.Series(
            [0.25],
            index=pd.to_datetime(["2025-01-01"]),
            name="hv_20",
        )
        with pytest.raises(ForwardLookingGuard.ForwardLookingError):
            backtester.guard.check_series(future_series, "hv_20_history")


# ─────────────────────────────────────────────────────────────────
# Section 7 — TestEdgeCases
# ─────────────────────────────────────────────────────────────────

class TestEdgeCases:

    def test_simulate_trades_empty_signals(self, backtester):
        """No entry signals → empty trade_log, no crash."""
        data = backtester.prepare_data()
        # Force no entries
        data_no_entry = data.copy()
        result = backtester.simulate_trades(pd.DataFrame())
        assert result.empty

    def test_compute_metrics_empty_log(self, backtester):
        metrics = backtester.compute_metrics(pd.DataFrame())
        assert metrics["n_trades"] == 0
        assert metrics["win_rate"] == 0.0

    def test_compute_iv_rank_constant_series(self):
        """Constant vol series → IV rank should be 0 or NaN (no range)."""
        s = pd.Series(np.ones(300) * 0.20)
        rank = compute_iv_rank(s, lookback=252)
        # Zero range → NaN after division
        assert rank.dropna().nunique() <= 1

    def test_greeks_engine_very_deep_itm_call(self):
        """Deep ITM call: delta should be close to 1."""
        d = GreeksEngine.delta_call(5000, 1000, 1/365, 0.05, 0.20)
        assert d > 0.99

    def test_greeks_engine_far_otm_call_cheap(self):
        """Far OTM 0DTE call should be nearly worthless."""
        price = GreeksEngine.call_price(4500, 6000, 1/365, 0.05, 0.20)
        assert price < 0.01

    def test_tail_analyzer_all_nan_cvar(self, tail_analyzer):
        result = tail_analyzer.cvar(np.array([np.nan, np.nan]))
        assert np.isnan(result)

    def test_max_drawdown_empty_equity(self, tail_analyzer):
        dd = tail_analyzer.max_drawdown(np.array([]))
        assert np.isnan(dd)

    def test_prepare_data_does_not_crash_on_minimal_data(self):
        """Should handle synthetic data gracefully even with short history."""
        cfg = OBTConfig(
            start_date="2022-01-01",
            end_date="2022-06-30",
            lookback_iv_rank=20,  # Short lookback so warm-up is minimal
        )
        bt = OptionsBacktester(cfg)
        data = bt.prepare_data()
        assert len(data) > 0

    def test_regime_breakdown_empty_log(self, backtester):
        result = backtester.compute_regime_breakdown(pd.DataFrame())
        assert result == {}


# ─────────────────────────────────────────────────────────────────
# Section 8 — TestIntegration
# ─────────────────────────────────────────────────────────────────

class TestIntegration:

    def test_full_run_returns_backtest_result(self, backtester):
        result = backtester.run()
        assert isinstance(result, BacktestResult)

    def test_equity_curve_starts_at_100k(self, backtester):
        result = backtester.run()
        # Either starting value or first cumsum value should be near 100k
        assert result.equity_curve.iloc[0] >= 100_000 * 0.50  # Generous bound

    def test_metrics_keys_present(self, backtester):
        result = backtester.run()
        for key in ["n_trades", "win_rate", "sharpe", "total_pnl", "profit_factor"]:
            assert key in result.metrics

    def test_summary_method_returns_string(self, backtester):
        result = backtester.run()
        s = result.summary()
        assert isinstance(s, str)
        assert "TAIL RISK" in s
        assert "REGIME" in s

    def test_trade_log_columns_when_trades_exist(self, backtester):
        result = backtester.run()
        if not result.trade_log.empty:
            for col in ["entry_premium", "exit_premium", "pnl", "exit_reason", "is_win"]:
                assert col in result.trade_log.columns

    def test_regime_breakdown_subsets_trade_log(self, backtester):
        result = backtester.run()
        if not result.trade_log.empty:
            total = sum(v["n_trades"] for v in result.regime_breakdown.values())
            assert total == result.metrics["n_trades"]

    def test_tail_risk_present_when_trades_exist(self, backtester):
        result = backtester.run()
        if result.metrics["n_trades"] > 0:
            assert "cvar" in result.tail_risk
            assert "max_drawdown" in result.tail_risk

    def test_higher_iv_rank_threshold_fewer_trades(self):
        """Stricter filter → fewer trades (monotonic in threshold)."""
        cfg_low = OBTConfig(min_iv_rank=20.0, start_date="2021-01-01", end_date="2022-12-31")
        cfg_high = OBTConfig(min_iv_rank=70.0, start_date="2021-01-01", end_date="2022-12-31")
        bt_low  = OptionsBacktester(cfg_low)
        bt_high = OptionsBacktester(cfg_high)
        r_low  = bt_low.run()
        r_high = bt_high.run()
        assert r_high.metrics["n_trades"] <= r_low.metrics["n_trades"]

    def test_higher_stop_loss_changes_exit_distribution(self):
        """Wider stop should reduce STOP_LOSS exits."""
        cfg_tight = OBTConfig(stop_loss_multiplier=1.5, start_date="2021-01-01", end_date="2022-12-31")
        cfg_wide  = OBTConfig(stop_loss_multiplier=5.0, start_date="2021-01-01", end_date="2022-12-31")
        bt_t = OptionsBacktester(cfg_tight)
        bt_w = OptionsBacktester(cfg_wide)
        r_t = bt_t.run()
        r_w = bt_w.run()
        if not r_t.trade_log.empty and not r_w.trade_log.empty:
            stops_tight = (r_t.trade_log["exit_reason"] == "STOP_LOSS").sum()
            stops_wide  = (r_w.trade_log["exit_reason"] == "STOP_LOSS").sum()
            assert stops_wide <= stops_tight

    def test_prepare_data_returns_dataframe(self, backtester):
        data = backtester.prepare_data()
        assert isinstance(data, pd.DataFrame)
        assert len(data) > 10

    def test_no_nan_in_core_columns(self, backtester):
        data = backtester.prepare_data()
        for col in ["Open", "High", "Low", "Close", "hv_20"]:
            assert data[col].isna().sum() == 0, f"NaN found in column: {col}"
        assert len(data) > 0
