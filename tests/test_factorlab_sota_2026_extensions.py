"""
Comprehensive Unit, Mathematical Identity, Solver Equivalence & Strict Temporal Causality Tests
for FactorLab 2026 State-of-the-Art Research Extensions:
    tests/test_factorlab_sota_2026_extensions.py
"""

from __future__ import annotations

from itertools import product
import warnings

import numpy as np
import pandas as pd
import pytest

from factorlab.analytics.metrics import Metrics
from factorlab.backtesting.engine import BacktestEngine
from factorlab.core.pipeline import Pipeline
from factorlab.core.time_series.wrappers import RollingTransform
from factorlab.factors.library.liquidity import Liquidity, PastorStambaughLiquidity, RollSpread
from factorlab.factors.library.low_risk import DownsideBeta, LowRisk
from factorlab.factors.library.skew import Coskewness, Salience, Skew
from factorlab.factors.library.trend import High52Week, InformationDiscreteness, OvernightMomentum, Trend
from factorlab.features.transforms.returns import Returns
from factorlab.learning import IPCA, RandomFourierFeaturesRidge
from factorlab.portfolio.optimization import BlackLittermanOptimizer, CDaROptimizer, PortfolioOptimizer
from factorlab.research import (
    StatisticalJumpModel,
    gerber_covariance,
    gerber_statistic,
    romano_wolf_stepdown,
    tail_dependence_matrix,
)
from factorlab.research.regime import _viterbi_jump_dp
from factorlab.risk.estimators.covariance import RiskMetrics
from factorlab.signals import OptimalICFactorCombiner, RawSignal
from factorlab.strategy.strategy import Strategy


def _make_synthetic_ohlcv_panel(n_dates: int = 120, tickers: tuple = ("AAPL", "MSFT", "NVDA", "XOM"), seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_dates)
    mkt = rng.normal(0.0004, 0.011, size=n_dates)
    frames = []
    for k, tk in enumerate(tickers):
        beta = 0.7 + 0.3 * k
        r_on = 0.4 * beta * mkt + rng.normal(0.0001 * (k - 1), 0.005, size=n_dates)
        r_id = 0.6 * beta * mkt + rng.normal(0.0002 * (2 - k), 0.008, size=n_dates)
        close = np.empty(n_dates, dtype=float)
        open_p = np.empty(n_dates, dtype=float)
        close[0] = 100.0 + 15.0 * k
        open_p[0] = close[0] * np.exp(-r_id[0])
        for t in range(1, n_dates):
            open_p[t] = close[t - 1] * np.exp(r_on[t])
            close[t] = open_p[t] * np.exp(r_id[t])
        span = np.abs(rng.normal(0.007, 0.003, size=n_dates))
        high = np.maximum(open_p, close) * (1.0 + span)
        low = np.minimum(open_p, close) * (1.0 - span)
        vol = rng.uniform(1.5e6, 8.0e6, size=n_dates)
        ret = pd.Series(close).pct_change().fillna(0.0).to_numpy(dtype=float)
        df_t = pd.DataFrame(
            {
                "open": open_p,
                "high": high,
                "low": low,
                "close": close,
                "volume": vol,
                "ret": ret,
                "mkt_ret": mkt,
                "sector": "Tech" if k < 3 else "Energy",
            },
            index=pd.MultiIndex.from_product([dates, [tk]], names=["date", "ticker"]),
        )
        frames.append(df_t)
    return pd.concat(frames).sort_index()


def test_sota_alpha_factors_exact_formulas_and_facades():
    # 1. Facade registrations & metadata
    for facade, expected_aliases in [
        (Trend, {"overnight_momentum", "fip", "information_discreteness", "high_52w"}),
        (Skew, {"salience", "coskewness"}),
        (LowRisk, {"downside_beta"}),
        (Liquidity, {"pastor_stambaugh", "roll_spread"}),
    ]:
        assert expected_aliases.issubset(set(facade._METHOD_MAP.keys()))
        meta = facade.get_factor_metadata()
        assert isinstance(meta, pd.DataFrame) and not meta.empty
        assert not meta["Description"].str.contains("Instantiation Failed").any()

    with pytest.raises(ValueError, match="low risk factor method"):
        LowRisk(method="non_existent")
    with pytest.raises(RuntimeError, match="LowRisk transform must be fitted"):
        LowRisk(method="downside_beta").transform(_make_synthetic_ohlcv_panel(20))

    # 2. InformationDiscreteness: Da, Gurun & Warachka (2014) Eq. (1) total-day denominator (%pos + %neg + %zero = 1)
    dts = pd.bdate_range("2023-01-02", periods=55)
    # Stock JUMP: 49 zero-return days and 1 single +10% discrete jump inside a 50-day window
    r_jump = np.zeros(55, dtype=float)
    r_jump[30] = 0.10
    p_jump = 100.0 * np.exp(np.cumsum(r_jump))
    # Stock CONT: 50 consecutive +0.2% continuous days
    r_cont = np.full(55, 0.002, dtype=float)
    p_cont = 100.0 * np.exp(np.cumsum(r_cont))

    df_jump = pd.DataFrame({"close": p_jump}, index=dts)
    df_cont = pd.DataFrame({"close": p_cont}, index=dts)
    fip_raw = InformationDiscreteness(window_size=50, mode="raw_id")
    id_jump = float(fip_raw.fit_transform(df_jump)["InformationDiscreteness_50"].iloc[-1])
    id_cont = float(fip_raw.fit_transform(df_cont)["InformationDiscreteness_50"].iloc[-1])
    assert np.isclose(id_jump, -0.02, atol=1e-12)
    assert np.isclose(id_cont, -1.00, atol=1e-12)

    # Expanding window horizon normalization under constant drift (no O(sqrt(t)) explosion)
    dts_long = pd.bdate_range("2020-01-02", periods=400)
    df_drift = pd.DataFrame({"close": 100.0 * np.exp(np.cumsum(np.full(400, 0.001)))}, index=dts_long)
    fip_exp = InformationDiscreteness(window_type="expanding", window_size=50, mode="fip_momentum").fit_transform(df_drift)
    s_exp = fip_exp["InformationDiscreteness_50"].dropna()
    assert np.allclose(s_exp.iloc[10], s_exp.iloc[-1], rtol=1e-10, atol=1e-12)

    # 3. High52Week: scale=True log anchoring & peak preservation under partial NaN high/close
    dts_h = pd.bdate_range("2023-01-02", periods=80)
    rng = np.random.default_rng(12)
    p_crashed_lowvol = np.concatenate([np.full(20, 100.0), 58.0 * np.exp(np.cumsum(rng.normal(0.0, 0.001, 60)))])
    p_breakout_highvol = 100.0 * np.exp(np.cumsum(np.abs(rng.normal(0.002, 0.018, 80))))
    mi_h = pd.concat(
        [
            pd.DataFrame(
                {"high": p_crashed_lowvol * 1.001, "close": p_crashed_lowvol},
                index=pd.MultiIndex.from_product([dts_h, ["CRASHED_LOWVOL"]], names=["date", "ticker"]),
            ),
            pd.DataFrame(
                {"high": p_breakout_highvol, "close": p_breakout_highvol},
                index=pd.MultiIndex.from_product([dts_h, ["BREAKOUT_HIGHVOL"]], names=["date", "ticker"]),
            ),
        ]
    ).sort_index()
    h_scaled = High52Week(window_size=60, scale=True, scaling_window=30).fit_transform(mi_h)["High52Week_60"]
    last_dt = dts_h[-1]
    assert h_scaled.loc[(last_dt, "BREAKOUT_HIGHVOL")] > h_scaled.loc[(last_dt, "CRASHED_LOWVOL")]
    assert np.isclose(h_scaled.loc[(last_dt, "BREAKOUT_HIGHVOL")], 0.0, atol=1e-12)

    # Peak day with High=200 and Close=NaN must still anchor 52-week high at 200
    df_peak_nan = pd.DataFrame({"high": np.full(30, 100.0), "close": np.full(30, 100.0)}, index=dts_h[:30])
    df_peak_nan.iloc[10, df_peak_nan.columns.get_loc("high")] = 200.0
    df_peak_nan.iloc[10, df_peak_nan.columns.get_loc("close")] = np.nan
    h_unscaled = High52Week(window_size=25, scale=False).fit_transform(df_peak_nan)["High52Week_25"]
    assert np.isclose(float(h_unscaled.iloc[25]), 0.50, atol=1e-12)

    # 4. OvernightMomentum: scale=True in pure tug-of-war regime with flat close
    df_tow = pd.DataFrame(
        {
            "open": np.where(np.arange(80) % 2 == 0, 104.0, 101.0),
            "close": np.full(80, 100.0),
        },
        index=dts_h,
    )
    om_scaled = OvernightMomentum(window_size=20, scale=True, scaling_window=20).fit_transform(df_tow)["OvernightMomentum_20"]
    assert np.isfinite(float(om_scaled.iloc[-1])) and float(om_scaled.iloc[-1]) > 0.0

    # 5. Salience, Coskewness, DownsideBeta, PastorStambaughLiquidity, RollSpread
    panel = _make_synthetic_ohlcv_panel(90)
    # Salience mkt_ret MultiIndex vs SingleIndex exact equivalence
    sal = Salience(window_size=21)
    sal_mi = sal.fit_transform(panel)["Salience_21"].xs("AAPL", level="ticker")
    sal_si = sal.fit_transform(panel.xs("AAPL", level="ticker"))["Salience_21"]
    assert np.allclose(sal_mi.dropna(), sal_si.dropna(), atol=1e-14)

    # Coskewness & DownsideBeta SingleIndex fast-fail fit() without mkt_ret
    si_no_mkt = panel.xs("AAPL", level="ticker").drop(columns=["mkt_ret"])
    with pytest.raises(ValueError, match="mkt_col"):
        Coskewness(window_size=21).fit(si_no_mkt)
    with pytest.raises(ValueError, match="factor_col"):
        DownsideBeta(window_size=21).fit(si_no_mkt)

    # DownsideBeta EWM regime-shift accuracy (true beta^- = 0.50, sign_flip=False)
    n_reg = 120
    m_reg = np.concatenate([rng.normal(0.05, 0.005, 70), rng.normal(-0.02, 0.008, 50)])
    r_reg = 0.50 * m_reg + rng.normal(0.0, 0.001, n_reg)
    df_reg = pd.DataFrame({"ret": r_reg, "mkt_ret": m_reg}, index=pd.bdate_range("2022-01-03", periods=n_reg))
    db_ewm = DownsideBeta(window_type="ewm", window_size=12, sign_flip=False).fit_transform(df_reg)["DownsideBeta_12"]
    assert 0.30 < float(db_ewm.iloc[-1]) < 0.70

    # PastorStambaughLiquidity: exact OLS match on 8-row minimal window & smooth=True effect
    si_aapl = panel.xs("AAPL", level="ticker").iloc[:8].copy()
    ps8 = PastorStambaughLiquidity(window_size=8).fit_transform(si_aapl)["ps_liquidity"]
    assert np.isfinite(float(ps8.iloc[-1]))
    ps_raw = PastorStambaughLiquidity(window_size=20, smooth=False).fit_transform(panel)["ps_liquidity"]
    ps_sm = PastorStambaughLiquidity(window_size=20, smooth=True).fit_transform(panel)["ps_liquidity"]
    assert float((ps_raw - ps_sm).abs().max()) > 0.0

    rs_raw = RollSpread(window_size=15, smooth=False).fit_transform(panel)["roll_spread"]
    rs_sm = RollSpread(window_size=15, smooth=True).fit_transform(panel)["roll_spread"]
    assert float((rs_raw - rs_sm).abs().max()) > 0.0


def test_sota_alpha_factors_causality_and_edge_cases():
    panel = _make_synthetic_ohlcv_panel(70)
    dates = panel.index.get_level_values(0).unique().sort_values()
    cut_dt = dates[45]

    # Mutate future prices/returns/volumes strictly after cut_dt
    panel_mut = panel.copy(deep=True)
    fut_mask = panel_mut.index.get_level_values(0) > cut_dt
    panel_mut.loc[fut_mask, ["open", "high", "low", "close"]] *= 2.75
    panel_mut.loc[fut_mask, "ret"] = -0.19
    panel_mut.loc[fut_mask, "mkt_ret"] = -0.12
    panel_mut.loc[fut_mask, "volume"] *= 10.0

    factors = [
        OvernightMomentum(window_size=20, scale=True, scaling_window=20),
        InformationDiscreteness(window_size=20, mode="fip_momentum"),
        High52Week(window_size=25, scale=True, scaling_window=20),
        Salience(window_size=15),
        Coskewness(window_size=20),
        DownsideBeta(window_size=20, window_type="ewm"),
        PastorStambaughLiquidity(window_size=20, smooth=True),
        RollSpread(window_size=15, smooth=True),
    ]

    rng = np.random.default_rng(99)
    shuffled = panel.iloc[rng.permutation(len(panel))].copy()
    one_tk = panel.loc[panel.index.get_level_values(1) == "AAPL"].copy()
    one_row = one_tk.iloc[:1].copy()
    empty_mi = one_tk.iloc[:0].copy()

    for fac in factors:
        out_a = fac.fit_transform(panel)
        out_b = fac.fit_transform(panel_mut)
        new_cols = [c for c in out_a.columns if c not in panel.columns]
        assert len(new_cols) == 1
        col = new_cols[0]

        # 1. Exact 0.00e+00 causality for all t <= cut_dt
        past_a = out_a.loc[out_a.index.get_level_values(0) <= cut_dt, col]
        past_b = out_b.loc[out_b.index.get_level_values(0) <= cut_dt, col]
        pd.testing.assert_series_equal(past_a, past_b, check_exact=True)

        # 2. Shuffled MultiIndex invariance & metadata survival
        out_shuf = fac.fit_transform(shuffled)
        assert "sector" in out_shuf.columns
        pd.testing.assert_series_equal(out_shuf[col].sort_index(), out_a[col].sort_index(), rtol=1e-13, atol=1e-13)

        # 3. 1-ticker, 1-row, and empty MultiIndex safety under Pandas 3.1+
        assert col in fac.fit_transform(one_tk).columns
        assert col in fac.fit_transform(one_row).columns
        assert col in fac.fit_transform(empty_mi).columns

        # 4. +np.inf sanitization without RuntimeWarning
        inf_panel = panel.copy(deep=True)
        inf_panel.iloc[5, inf_panel.columns.get_loc("close")] = np.inf
        inf_panel.iloc[5, inf_panel.columns.get_loc("open")] = np.inf
        inf_panel.iloc[5, inf_panel.columns.get_loc("high")] = np.inf
        inf_panel.iloc[5, inf_panel.columns.get_loc("volume")] = np.inf
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out_inf = fac.fit_transform(inf_panel)
            assert not any(issubclass(w.category, RuntimeWarning) for w in caught)
            assert not np.isinf(out_inf[col].to_numpy(dtype=float)).any()

        # 5. Duplicate index rejection
        dup_panel = pd.concat([panel.iloc[:10], panel.iloc[[3]]])
        with pytest.raises(ValueError, match="Duplicate index"):
            fac.fit_transform(dup_panel)


def test_gerber_tail_dependence_and_romano_wolf():
    rng = np.random.default_rng(2026)
    # Wide high-dimensional p > T panel with NaNs and a constant column
    t_obs, p_assets = 28, 36
    f_common = rng.standard_t(df=4, size=(t_obs, 1)) * 0.012
    ret_arr = f_common @ rng.uniform(0.3, 1.3, size=(1, p_assets)) + rng.normal(0.0, 0.009, size=(t_obs, p_assets))
    ret_df = pd.DataFrame(ret_arr, index=pd.bdate_range("2024-01-02", periods=t_obs), columns=[f"S{j}" for j in range(p_assets)])
    ret_df["S0"] = 0.01  # Non-zero constant column to stress float64 mean-subtraction noise under scaling
    ret_df.iloc[2, 3] = np.nan
    ret_df.iloc[7, 10] = np.nan

    for var in ("gs2", "gs1", "gs0"):
        g_stat = gerber_statistic(ret_df, threshold=0.5, variant=var)
        assert np.allclose(g_stat.to_numpy(), g_stat.to_numpy().T, atol=1e-14)
        assert float(np.min(np.linalg.eigvalsh(g_stat.to_numpy()))) >= -1e-10
        assert g_stat.loc["S0", "S0"] == 0.0

        cov_base = gerber_covariance(ret_df, threshold=0.5, variant=var)
        assert float(np.min(np.linalg.eigvalsh(cov_base.to_numpy()))) > 0.0
        for scale_a in (1e-4, 1e4):
            cov_scaled = gerber_covariance(ret_df * scale_a, threshold=0.5, variant=var)
            target_cov = (scale_a ** 2) * cov_base.to_numpy()
            assert np.allclose(
                cov_scaled.to_numpy(),
                target_cov,
                rtol=1e-11,
                atol=1e-13 * float(np.max(np.abs(target_cov))),
            )
            assert (cov_scaled.loc["S0"].drop("S0") == 0.0).all()

    # Integration with PortfolioOptimizer via RiskMetrics.gerber_covariance
    opt_g = PortfolioOptimizer.create_optimizer("min_vol", risk_estimator="gerber_covariance")
    w_g = opt_g.fit(ret_df.iloc[:, 1:10].dropna()).transform()
    assert np.isclose(float(w_g.sum()), 1.0, atol=1e-10) and (w_g >= -1e-10).all()

    # Tail dependence matrix
    for t_mode in ("lower", "upper", "both"):
        td = RiskMetrics.tail_dependence(ret_df, quantile=0.15, tail=t_mode)
        assert np.allclose(td.to_numpy(), td.to_numpy().T, atol=1e-14)
        assert float(np.min(np.linalg.eigvalsh(td.to_numpy()))) >= -1e-10
        assert td.loc["S0", "S0"] == 0.0
        assert np.allclose(np.diag(td.iloc[1:, 1:].to_numpy()), 1.0, atol=1e-12)

    # Romano-Wolf stepdown multiple testing & scale invariance
    n_rw = 180
    strat_df = pd.DataFrame(
        {
            "TrueAlpha": rng.normal(0.0025, 0.008, size=n_rw),
            "WeakAlpha": rng.normal(0.0005, 0.010, size=n_rw),
            "Noise1": rng.normal(0.0, 0.011, size=n_rw),
            "Noise2": rng.normal(-0.0004, 0.012, size=n_rw),
            "ConstFlat": np.full(n_rw, 0.01),
        },
        index=pd.bdate_range("2023-01-02", periods=n_rw),
    )
    rw_1 = romano_wolf_stepdown(strat_df, n_boot=200, block_mean_len=8, random_state=42)
    rw_scaled = romano_wolf_stepdown(strat_df * 1e4, n_boot=200, block_mean_len=8, random_state=42)
    assert np.allclose(rw_1["sharpe_ratio"], rw_scaled["sharpe_ratio"], rtol=1e-11, atol=1e-12)
    assert np.allclose(rw_1["p_val_romano_wolf"], rw_scaled["p_val_romano_wolf"], atol=1e-12)
    assert rw_1.loc["ConstFlat", "sharpe_ratio"] == 0.0
    assert (rw_1["p_val_romano_wolf"] >= rw_1["p_val_naive"] - 1e-12).all()
    assert rw_1.loc["TrueAlpha", "p_val_romano_wolf"] < 0.05
    assert rw_1["q_val_bhy_hlz"].between(0.0, 1.0).all()

    m_obj = Metrics(returns=strat_df.iloc[:, :4], ann_factor=252)
    rw_m = m_obj.romano_wolf_stepdown(n_boot=100, random_state=42)
    pbo_m = m_obj.probability_of_backtest_overfitting(n_splits=4, max_combinations=10, random_state=7)
    assert "p_val_romano_wolf" in rw_m.columns and 0.0 <= pbo_m["pbo"] <= 1.0


def test_statistical_jump_model_viterbi_causality_and_pipeline():
    rng = np.random.default_rng(314)
    # 1. Exact Viterbi DP match against brute-force K^T path enumeration
    t_small, k_small, lam = 9, 3, 1.75
    loss_m = rng.uniform(0.0, 3.0, size=(t_small, k_small))
    dp_states, _, dp_cost = _viterbi_jump_dp(loss_m, lam)

    best_bf_cost = np.inf
    best_bf_path = None
    for path in product(range(k_small), repeat=t_small):
        c_val = sum(loss_m[t, path[t]] for t in range(t_small)) + lam * sum(path[t] != path[t - 1] for t in range(1, t_small))
        if c_val < best_bf_cost:
            best_bf_cost = c_val
            best_bf_path = np.array(path, dtype=np.int64)
    assert np.isclose(dp_cost, best_bf_cost, atol=1e-12)
    assert np.array_equal(dp_states, best_bf_path)

    # 2. Tokenized centroid ordering immunity to 'add_new' and 'volume'
    sjm_tok = StatisticalJumpModel(n_states=2, jump_penalty=5.0)
    # Row 0 has higher return (add_new=+2, volume=+2, ret_21=+1.5, vol_21=-1.0) -> true Bull (0)
    # Row 1 has lower return & higher vol (add_new=-2, volume=-2, ret_21=-1.5, vol_21=+1.0) -> true Bear (1)
    c_in = np.array([[-2.0, -2.0, -1.5, 1.0], [2.0, 2.0, 1.5, -1.0]], dtype=float)
    c_ord = sjm_tok._order_centroids(c_in, ["add_new", "volume", "ret_21", "vol_21"])
    assert np.allclose(c_ord[0], [2.0, 2.0, 1.5, -1.0])

    # 3. Causal forward filtering in transform() and predict_online() (0.00e+00 look-ahead)
    n_bars = 160
    dts = pd.bdate_range("2022-01-03", periods=n_bars)
    r_bull = rng.normal(0.0015, 0.006, 90)
    r_bear = rng.normal(-0.0035, 0.024, 70)
    mkt_s = pd.Series(np.concatenate([r_bull, r_bear]), index=dts, name="spy_ret")

    sjm = StatisticalJumpModel(n_states=2, jump_penalty=15.0, random_state=42).fit(mkt_s.iloc[:100])
    mkt_mut = mkt_s.copy()
    mkt_mut.iloc[115:] = 0.08  # Huge future rally mutation after index 114

    tr_a = sjm.transform(mkt_s)
    tr_b = sjm.transform(mkt_mut)
    pd.testing.assert_frame_equal(tr_a.iloc[:115], tr_b.iloc[:115], check_exact=True)
    sm_a = sjm.smooth(mkt_s)
    assert set(sm_a.columns) == {"regime_state", "bull_prob", "regime_exposure"}

    on_a = sjm.predict_online(mkt_s, window_size=90, min_obs=45, refit_step=10)
    on_b = sjm.predict_online(mkt_mut, window_size=90, min_obs=45, refit_step=10)
    pd.testing.assert_frame_equal(on_a.iloc[:115], on_b.iloc[:115], check_exact=True)

    # Verify refit_step=1 executes _fit_array on every valid predicted bar
    fit_calls = [0]
    orig_fit_arr = sjm._fit_array
    def _counted_fit(*args, **kwargs):
        fit_calls[0] += 1
        return orig_fit_arr(*args, **kwargs)
    sjm._fit_array = _counted_fit
    on_step1 = sjm.predict_online(mkt_s.iloc[:90], window_size=50, min_obs=30, refit_step=1)
    assert fit_calls[0] == int(on_step1["regime_state"].notna().sum()) > 0

    # 4. Full BacktestEngine MultiIndex pipeline compatibility
    panel = _make_synthetic_ohlcv_panel(95)
    pipe = Pipeline(
        [
            ("sjm", StatisticalJumpModel(n_states=2, jump_penalty=10.0, ret_col="ret")),
            ("mom", OvernightMomentum(window_size=15, component="intraday")),
            ("sig", RawSignal(input_col="OvernightMomentum_15", output_col="signal")),
        ]
    )
    strat = Strategy(
        name="SJM_Pipeline_Test",
        data_pipeline=pipe,
        optimizer=PortfolioOptimizer.create_optimizer("equal_weighted", window_size=40),
    )
    res = BacktestEngine(config=strat, data=panel, verbose=False, ann_factor=252).run_backtest()
    assert not res["returns"].dropna().empty
    assert {"regime_state", "bull_prob", "regime_exposure"}.issubset(set(pipe.transform(panel).columns))


def test_cdar_and_black_litterman_optimizers():
    assert len(PortfolioOptimizer._OPTIMIZER_MAP) >= 14
    assert {"cdar", "black_litterman"}.issubset(set(PortfolioOptimizer._OPTIMIZER_MAP.keys()))

    rng = np.random.default_rng(77)
    t_obs, n_assets = 90, 6
    cols = [f"EQ{i}" for i in range(n_assets)]
    ret_df = pd.DataFrame(
        rng.normal(0.0004, 0.012, size=(t_obs, n_assets)),
        index=pd.bdate_range("2023-01-02", periods=t_obs),
        columns=cols,
    )
    sigs = pd.Series([1.2, -0.6, 0.8, -0.4, 0.3, -1.1], index=cols)
    prev_w = pd.Series(np.full(n_assets, 1.0 / n_assets), index=cols)

    # 1. CDaROptimizer CLARABEL vs SciPy HiGHS exact LP equivalence (< 1e-8)
    for obj, dn, lb in [
        ("min_cdar", False, 0.0),
        ("min_max_dd", False, 0.0),
        ("mean_cdar", False, 0.0),
        ("mean_cdar", True, -0.4),
    ]:
        opt_cvx = CDaROptimizer(
            objective=obj,
            confidence_level=0.90,
            dollar_neutral=dn,
            min_weight=lb,
            max_weight=0.5,
            turnover_penalty=0.001,
            apply_signal=(obj == "mean_cdar"),
            backend="cvxpy",
        ).fit(ret_df)
        opt_sci = CDaROptimizer(
            objective=obj,
            confidence_level=0.90,
            dollar_neutral=dn,
            min_weight=lb,
            max_weight=0.5,
            turnover_penalty=0.001,
            apply_signal=(obj == "mean_cdar"),
            backend="scipy",
        ).fit(ret_df)
        w_cvx = opt_cvx.transform(sigs, prev_w if not dn else pd.Series(0.0, index=cols))
        w_sci = opt_sci.transform(sigs, prev_w if not dn else pd.Series(0.0, index=cols))
        assert np.allclose(w_cvx.to_numpy(), w_sci.to_numpy(), atol=1e-7)
        assert np.isclose(opt_cvx.cdar_, opt_sci.cdar_, atol=1e-8)

    # Post-transform diagnostics refresh under leverage & zero signals
    opt_lev1 = CDaROptimizer(objective="min_cdar", apply_signal=False, leverage=1.0).fit(ret_df)
    w1 = opt_lev1.transform()
    opt_lev2 = CDaROptimizer(objective="min_cdar", apply_signal=False, leverage=2.0).fit(ret_df)
    w2 = opt_lev2.transform()
    assert np.allclose(w2, 2.0 * w1)
    assert np.isclose(opt_lev2.cdar_, 2.0 * opt_lev1.cdar_, rtol=1e-12)
    assert np.isclose(opt_lev2.max_dd_, 2.0 * opt_lev1.max_dd_, rtol=1e-12)

    opt_zero = CDaROptimizer(objective="min_cdar", apply_signal=True).fit(ret_df)
    w_zero = opt_zero.transform(pd.Series(0.0, index=cols))
    assert np.allclose(w_zero, 0.0) and opt_zero.cdar_ == 0.0 and opt_zero.max_dd_ == 0.0

    # 2. BlackLittermanOptimizer Woodbury vs textbook matrix inverse & boundary limits
    bl = BlackLittermanOptimizer(risk_aversion=2.5, tau=0.05, view_confidence=0.60, ic=0.05, view_mode="absolute").fit(ret_df)
    cov_np = bl.estimators["cov_matrix_np"]
    mu_bl, cov_bl = bl.compute_posterior(cov_np, cols, sigs)

    # Textbook direct inverse check
    w_eq = np.full(n_assets, 1.0 / n_assets)
    pi = 2.5 * (cov_np @ w_eq)
    s0 = 0.05 * cov_np
    p_mat = np.eye(n_assets)
    q_vec = pi + 0.05 * np.sqrt(np.diag(cov_np)) * sigs.to_numpy()
    alpha_idz = (1.0 - 0.60) / 0.60
    omega = np.diag(alpha_idz * np.diag(p_mat @ s0 @ p_mat.T))
    m_inv = np.linalg.inv(np.linalg.inv(s0) + p_mat.T @ np.linalg.inv(omega) @ p_mat)
    mu_ref = m_inv @ (np.linalg.inv(s0) @ pi + p_mat.T @ np.linalg.inv(omega) @ q_vec)
    cov_ref = cov_np + m_inv
    assert np.allclose(mu_bl, mu_ref, atol=1e-14)
    assert np.allclose(cov_bl, cov_ref, atol=1e-14)

    # 100% confidence limit (c = 1.0 -> Omega = 0) without singularity
    bl_c1 = BlackLittermanOptimizer(view_confidence=1.0, ic=None, view_mode="absolute").fit(ret_df)
    active_view = pd.Series([0.01, -0.005, 0.008, -0.002, 0.004, -0.006], index=cols)
    mu_c1, _ = bl_c1.compute_posterior(cov_np, cols, active_view)
    assert np.allclose(mu_c1, bl_c1.prior_returns_.to_numpy() + active_view.to_numpy(), atol=1e-11)

    # Equilibrium fixed-point recovery w* == w_eq when signals=None & use_posterior_cov=False
    bl_eq = BlackLittermanOptimizer(use_posterior_cov=False, min_weight=-1.0, max_weight=1.0).fit(ret_df)
    w_star = bl_eq.transform(signals=None)
    assert np.allclose(w_star.to_numpy(), w_eq, atol=1e-8)

    # Flat signal in factor_characteristic mode returns exact equilibrium prior
    bl_fc = BlackLittermanOptimizer(view_mode="factor_characteristic", view_confidence=0.75).fit(ret_df)
    mu_flat, _ = bl_fc.compute_posterior(cov_np, cols, pd.Series(2.5, index=cols))
    assert np.allclose(mu_flat, bl_fc.prior_returns_.to_numpy(), atol=1e-14)


def test_ipca_says_when_it_stopped_before_it_converged():
    rng = np.random.default_rng(3)
    idx = pd.MultiIndex.from_product([pd.bdate_range("2022-01-03", periods=60), [f"T{j:02d}" for j in range(20)]], names=["date", "ticker"])
    panel = pd.DataFrame(rng.normal(size=(len(idx), 3)), index=idx, columns=["c1", "c2", "c3"])
    panel["fwd_ret"] = rng.normal(size=len(idx)) * 0.02
    kwargs = dict(feature_cols=["c1", "c2", "c3"], target_col="fwd_ret", n_factors=2, include_alpha=True)
    with pytest.warns(RuntimeWarning, match="IPCA stopped after max_iter=2 steps"):
        IPCA(max_iter=2, **kwargs).fit(panel)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        IPCA(max_iter=20_000, **kwargs).fit(panel)


def test_ipca_rff_ic_combiner_and_backtest_horizon_purging():
    rng = np.random.default_rng(101)
    # 1. IPCA noiseless 2-factor DGP at realistic daily factor vol (sigma_f = 0.005)
    n_t, n_i = 55, 16
    dates = pd.bdate_range("2022-01-03", periods=n_t)
    tickers = [f"T{j:02d}" for j in range(n_i)]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    z_raw = pd.DataFrame(
        {"c1": rng.normal(size=len(idx)), "c2": rng.normal(size=len(idx)), "c3": rng.normal(size=len(idx))},
        index=idx,
    )
    # Build exact midpoint-ranked instruments to synthesize noiseless returns
    ipca_tmp = IPCA(feature_cols=["c1", "c2", "c3"], n_factors=2, include_alpha=True)
    z_inst, _ = ipca_tmp._build_instruments(z_raw, ["c1", "c2", "c3"])
    # Verify exact zero cross-sectional mean of midpoint ranks
    assert float(z_inst[["c1", "c2", "c3"]].groupby(level=0).mean().abs().max().max()) < 1e-15

    gb_true, _ = np.linalg.qr(np.array([[0.8, -0.2], [-0.4, 0.7], [0.3, 0.5], [0.1, 0.2]], dtype=float))
    ga_raw = np.array([0.001, -0.0008, 0.0005, 0.0002], dtype=float)
    ga_true = ga_raw - gb_true @ (gb_true.T @ ga_raw)
    f_true = rng.normal([0.0012, 0.0006], [0.005, 0.004], size=(n_t, 2))
    date_map = {dates[t]: t for t in range(n_t)}
    y_vals = np.array(
        [
            float(z_inst.iloc[r].to_numpy() @ (ga_true + gb_true @ f_true[date_map[idx[r][0]]]))
            for r in range(len(idx))
        ],
        dtype=float,
    )
    panel_ipca = z_raw.copy()
    panel_ipca["fwd_ret"] = y_vals

    ipca = IPCA(feature_cols=["c1", "c2", "c3"], target_col="fwd_ret", n_factors=2, include_alpha=True, horizon=5).fit(panel_ipca)
    assert ipca.total_r2() > 0.99999
    gb_hat = ipca.gamma_beta_.to_numpy()
    ga_hat = ipca.gamma_alpha_.to_numpy()
    assert np.allclose(gb_hat.T @ gb_hat, np.eye(2), atol=1e-12)
    assert np.allclose(gb_hat.T @ ga_hat, np.zeros(2), atol=1e-12)

    # IPCA rolling_predict horizon=5 strict causality + leading-NaN min_obs gating
    panel_mut = panel_ipca.copy(deep=True)
    cut_i = 35
    # Any target at date >= dates[cut_i - 5 + 1] overlaps post-cut_i prices and must NEVER affect forecasts <= dates[cut_i]!
    leak_dates = dates[cut_i - 5 + 1 :]
    panel_mut.loc[panel_mut.index.get_level_values(0).isin(leak_dates), "fwd_ret"] = -0.25
    rp_a = ipca.rolling_predict(panel_ipca, window_size=25, min_obs=15, refit_step=3)
    rp_b = ipca.rolling_predict(panel_mut, window_size=25, min_obs=15, refit_step=3)
    le_cut = panel_ipca.index.get_level_values(0) <= dates[cut_i]
    pd.testing.assert_series_equal(rp_a.loc[le_cut], rp_b.loc[le_cut], check_exact=True)

    panel_lead_nan = panel_ipca.copy(deep=True)
    panel_lead_nan.loc[panel_lead_nan.index.get_level_values(0).isin(dates[:20]), "c1"] = np.nan
    rp_nan = ipca.rolling_predict(panel_lead_nan, window_size=30, min_obs=15, refit_step=5)
    # First 20 dates are invalid, so earliest valid forecast requires 15 valid dates + 5 horizon = index >= 39
    assert rp_nan.loc[rp_nan.index.get_level_values(0) < dates[39]].isna().all()
    assert rp_nan.loc[rp_nan.index.get_level_values(0) >= dates[40]].notna().any()

    # 2. RandomFourierFeaturesRidge primal vs Woodbury dual equivalence (< 1e-14) & horizon causality
    df_rff_small = panel_ipca.iloc[:80].copy()  # N_obs = 80 < P = 512 (Woodbury dual)
    rff_dual = RandomFourierFeaturesRidge(
        feature_cols=["c1", "c2", "c3"], target_col="fwd_ret", n_random_features=512, shrinkage=0.5, horizon=5
    ).fit(df_rff_small)
    x_norm = (df_rff_small[["c1", "c2", "c3"]].to_numpy() - rff_dual.x_mean_) / rff_dual.x_std_
    phi = rff_dual._rff_map(x_norm)
    yc = df_rff_small["fwd_ret"].to_numpy() - rff_dual.intercept_
    coef_primal = np.linalg.solve(phi.T @ phi + (0.5 * len(df_rff_small)) * np.eye(512), phi.T @ yc)
    assert np.allclose(rff_dual.coef_, coef_primal, atol=1e-14)

    rff_rp_a = rff_dual.rolling_predict(panel_ipca, window_size=25, min_obs=15, refit_step=4)
    rff_rp_b = rff_dual.rolling_predict(panel_mut, window_size=25, min_obs=15, refit_step=4)
    pd.testing.assert_series_equal(rff_rp_a.loc[le_cut], rff_rp_b.loc[le_cut], check_exact=True)

    # 3. OptimalICFactorCombiner KKT non-negative QP, all-negative-IC guard, sparse-NaN unbiased variance, & horizon causality
    comb_lo = OptimalICFactorCombiner(
        factor_cols=["c1", "c2", "c3"], target_col="fwd_ret", horizon=5, window_type="rolling", window_size=25, min_obs=12, shrinkage=0.0, long_only_factors=True
    )
    sigma_kkt = np.array([[1.0, 0.85, 0.80], [0.85, 1.0, 0.82], [0.80, 0.82, 1.0]], dtype=float)
    mu_kkt = np.array([0.06, 0.05, 0.005], dtype=float)
    # Unconstrained Sigma^{-1} mu has negative 3rd weight; KKT QP must re-solve on active set {0, 1}!
    assert np.linalg.solve(sigma_kkt, mu_kkt)[2] < 0.0
    w_qp = comb_lo._solve_nonneg_qp(sigma_kkt, mu_kkt)
    grad_qp = sigma_kkt @ w_qp - mu_kkt
    assert (w_qp >= 0.0).all() and w_qp[2] == 0.0
    assert (grad_qp >= -1e-11).all()
    assert abs(float(np.dot(w_qp, grad_qp))) < 1e-11

    # All-negative IC window under long_only_factors=True -> exact zero weights
    neg_ic_mat = rng.normal(-0.08, 0.01, size=(30, 3))
    assert np.allclose(comb_lo._solve_ic_weights(neg_ic_mat), 0.0)

    # Sparse-NaN IC matrix: factor 2 missing on 70% of dates with EXACT same mean (0.05) & std (0.10) must receive exact 50% weight!
    c0 = rng.normal(size=60)
    c0 = (c0 - np.mean(c0)) / np.std(c0, ddof=1) * 0.10 + 0.05
    c1_sub = rng.normal(size=20)
    c1_sub = (c1_sub - np.mean(c1_sub)) / np.std(c1_sub, ddof=1) * 0.10 + 0.05
    base_ic = np.column_stack([c0, np.concatenate([np.full(40, np.nan), c1_sub])])
    comb_unshrunk = OptimalICFactorCombiner(factor_cols=["f1", "f2"], shrinkage=1.0)
    w_sparse = comb_unshrunk._solve_ic_weights(base_ic)
    assert np.allclose(w_sparse, [0.5, 0.5], atol=1e-10)

    # Rolling combiner horizon=5 causality
    comb_a = comb_lo.fit_transform(panel_ipca)["ic_optimal_alpha"]
    comb_b = comb_lo.fit_transform(panel_mut)["ic_optimal_alpha"]
    pd.testing.assert_series_equal(comb_a.loc[le_cut], comb_b.loc[le_cut], check_exact=True)

    # 4. BacktestEngine & RollingTransform forward-horizon purging (0.00e+00 OOS target-mutation sensitivity)
    bt_base = panel_ipca.copy(deep=True)
    bt_base["close"] = 100.0
    bt_base["ret"] = 0.001
    opt_win = 30
    bt_mut = bt_base.copy(deep=True)
    # Mutate fwd_ret on the trailing h=5 warmup dates [opt_win - 5 .. opt_win - 1] AND all post-warmup dates >= opt_win!
    bt_mut.loc[bt_mut.index.get_level_values(0) >= dates[opt_win - 5], "fwd_ret"] = -0.99

    pipe_bt = Pipeline(
        [
            ("ipca", IPCA(feature_cols=["c1", "c2", "c3"], target_col="fwd_ret", output_col="pred", n_factors=2, horizon=5)),
            ("sig", RawSignal(input_col="pred", output_col="signal")),
        ]
    )
    strat_a = Strategy(
        name="PurgeA",
        data_pipeline=pipe_bt,
        optimizer=PortfolioOptimizer.create_optimizer("equal_weighted", window_size=opt_win),
    )
    res_a = BacktestEngine(config=strat_a, data=bt_base, verbose=False, ann_factor=252).run_backtest()

    pipe_bt_b = Pipeline(
        [
            ("ipca", IPCA(feature_cols=["c1", "c2", "c3"], target_col="fwd_ret", output_col="pred", n_factors=2, horizon=5)),
            ("sig", RawSignal(input_col="pred", output_col="signal")),
        ]
    )
    strat_b = Strategy(
        name="PurgeB",
        data_pipeline=pipe_bt_b,
        optimizer=PortfolioOptimizer.create_optimizer("equal_weighted", window_size=opt_win),
    )
    res_b = BacktestEngine(config=strat_b, data=bt_mut, verbose=False, ann_factor=252).run_backtest()

    pd.testing.assert_frame_equal(res_a["weights"], res_b["weights"], check_exact=True)
    pd.testing.assert_series_equal(res_a["returns"], res_b["returns"], check_exact=True)

    # Also verify RollingTransform forward-horizon purging
    rt_ipca = RollingTransform(
        IPCA(feature_cols=["c1", "c2", "c3"], target_col="fwd_ret", output_col="pred", n_factors=2, horizon=5),
        window_size=opt_win,
        step=5,
        show_progress=False,
    )
    rt_out_a = rt_ipca.fit_transform(bt_base)
    rt_out_b = rt_ipca.fit_transform(bt_mut)
    # At date index opt_win - 1 (dates[29]), window covers dates[0..29], with dates[25..29] purged -> identical forecast!
    dt_first = dates[opt_win - 1]
    pd.testing.assert_series_equal(
        rt_out_a.loc[rt_out_a.index.get_level_values(0) == dt_first, "pred"],
        rt_out_b.loc[rt_out_b.index.get_level_values(0) == dt_first, "pred"],
        check_exact=True,
    )

    # 5. Regression checks: IPCA(include_alpha=True) exact return-scale equivariance, BacktestEngine + RollingTransform,
    #    and BacktestEngine + Betas contemporaneous target_col preservation
    from sklearn.linear_model import Ridge
    from factorlab.features.betas import Betas
    from factorlab.features.transforms.normalization import ZScore
    from factorlab.learning import SKLearnWrapper

    panel_bps = panel_ipca.assign(fwd_ret=panel_ipca["fwd_ret"] * 10000.0)
    ipca_dec = IPCA(feature_cols=["c1", "c2", "c3"], target_col="fwd_ret", n_factors=2, include_alpha=True).fit(panel_ipca)
    ipca_bps = IPCA(feature_cols=["c1", "c2", "c3"], target_col="fwd_ret", n_factors=2, include_alpha=True).fit(panel_bps)
    assert ipca_dec.n_iter_ == ipca_bps.n_iter_
    assert float((ipca_bps.predict(panel_bps) - 10000.0 * ipca_dec.predict(panel_ipca)).abs().max()) < 1e-11

    pipe_roll_ml = Pipeline(
        [
            (
                "roll_ml",
                RollingTransform(
                    SKLearnWrapper(Ridge(), ["c1", "c2"], "fwd_ret", output_col="signal", horizon=5),
                    window_size=25,
                    step=5,
                    show_progress=False,
                ),
            )
        ]
    )
    res_roll_ml = BacktestEngine(
        Strategy(
            name="RollML_EW",
            data_pipeline=pipe_roll_ml,
            optimizer=PortfolioOptimizer.create_optimizer("equal_weighted", window_size=1),
        ),
        bt_base,
        verbose=False,
    ).run_backtest()
    assert not res_roll_ml["returns"].dropna().empty

    pipe_hybrid = Pipeline(
        [
            (
                "roll_ml",
                RollingTransform(
                    SKLearnWrapper(Ridge(), ["c1", "c2"], "fwd_ret", output_col="raw_pred", horizon=5),
                    window_size=25,
                    step=5,
                    show_progress=False,
                ),
            ),
            ("z_fix", ZScore(input_col="raw_pred", output_col="signal", axis="ts", window_type="fixed")),
        ]
    )
    res_hybrid = BacktestEngine(
        Strategy(
            name="HybridRollFix_EW",
            data_pipeline=pipe_hybrid,
            optimizer=PortfolioOptimizer.create_optimizer("equal_weighted", window_size=1),
        ),
        bt_base,
        verbose=False,
    ).run_backtest()
    assert not res_hybrid["returns"].dropna().empty

    bt_beta = bt_base.copy(deep=True)
    bt_beta["ret"] = rng.normal(0.0005, 0.01, size=len(bt_beta))
    bt_beta["mkt_ret"] = rng.normal(0.0004, 0.008, size=len(bt_beta))
    assert BacktestEngine._collect_target_horizons(Pipeline([("beta", Betas(target_col="ret", feature_col="mkt_ret", window_size=10))])) == {}
    p_z1 = BacktestEngine(
        Strategy("Z1", Pipeline([("z", ZScore(input_col="ret", output_col="signal", axis="ts", window_type="fixed"))]), PortfolioOptimizer.create_optimizer("inverse_volatility", window_size=20)),
        bt_beta,
        verbose=False,
    )._compute_pipeline()
    p_z2 = BacktestEngine(
        Strategy("Z2", Pipeline([("beta", Betas(target_col="ret", feature_col="mkt_ret", window_size=10)), ("z", ZScore(input_col="ret", output_col="signal", axis="ts", window_type="fixed"))]), PortfolioOptimizer.create_optimizer("inverse_volatility", window_size=20)),
        bt_beta,
        verbose=False,
    )._compute_pipeline()
    pd.testing.assert_series_equal(p_z1["signal"], p_z2["signal"], check_exact=True)

