"""
Comprehensive Methodology, Causality, Accounting & Pandas-3.1 Regression Suite (Audit V3)
covering all 5 FactorLab subsystems:
  1. Core Pipeline, Wrappers, R2PCA, Universe Filters & Feature Transforms
  2. Factor Library (Trend, Value, Liquidity, Volatility, Reversal, Skew, Low-Risk) & IC/Quantile/Turnover Analysis
  3. Targets, Signals, Purged/CPCV Cross-Validation, Supervised/Unsupervised ML & SOTA Shrinkage
  4. Risk Estimators, Portfolio Optimizers (HERC, MVO, NCO, InverseVol) & Construction (FMP, PortfolioSort, Weights)
  5. Cost Models, Causal Rebalancer, BacktestEngine Accounting, Metrics, Attribution & Visualization
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from factorlab.analytics import FactorModel, Metrics, Performance
from factorlab.backtesting.engine import BacktestEngine
from factorlab.core import BaseTransform, Pipeline
from factorlab.core.estimators import R2PCA as CoreR2PCA
from factorlab.core.time_series import ExpandingTransform, RollingTransform
from factorlab.data.universe import LiquidityFilter
from factorlab.execution.rebalancer import Rebalancer
from factorlab.factors.analysis.ic import ic_summary
from factorlab.factors.analysis.quantiles import compute_quantile_returns, quantile_spread
from factorlab.factors.analysis.turnover import quantile_turnover
from factorlab.factors.library.liquidity.high_low_spread import HighLowSpreadEstimator as HighLowSpread
from factorlab.factors.library.low_risk.max_dd import MaxDD
from factorlab.factors.library.reversal.linear_deviation import LinearDeviation
from factorlab.factors.library.skew.idio_skew import ISkew as IdiosyncraticSkewness
from factorlab.factors.library.skew.max_min import MaxMin
from factorlab.factors.library.trend.alpha_momentum import AlphaMomentum
from factorlab.factors.library.trend.intensity import Intensity as TrendIntensity
from factorlab.factors.library.trend.price_momentum import PriceMomentum
from factorlab.factors.library.trend.triple_ewma_diff import TripleEWMADifference as TripleEWMADiff
from factorlab.factors.library.value.value_ratio import ValueRatio
from factorlab.factors.library.value.value_residual import ValueResidual
from factorlab.factors.library.volatility.idio_vol import IVol as IdiosyncraticVolatility
from factorlab.features import Betas, Residuals
from factorlab.features.transforms import (
    CumulativeReturn,
    MedianAbsoluteDeviation,
    Orthogonalize,
    TotalReturn,
    VWAP,
    WindowSmoother,
    ZScore,
)
from factorlab.learning import (
    CombinatorialPurgedCV,
    FeatureSelection,
    PPCA,
    PurgedKFold,
    Regression,
    SPCA,
    TimeSeriesAnalysis,
)
from factorlab.portfolio.construction.factor_mimicking import FMP
from factorlab.portfolio.construction.sorts import PortfolioSort
from factorlab.portfolio.construction.weights import Weights
from factorlab.portfolio.cost_models.fixed import FixedCommissionModel
from factorlab.portfolio.cost_models.funding import FundingCostModel
from factorlab.portfolio.cost_models.market_impact import CompositeCostModel, SquareRootImpactModel
from factorlab.portfolio.cost_models.spread import SpreadCostModel
from factorlab.portfolio.market_returns import EqualWeightedMarketReturn
from factorlab.portfolio.optimization.equal_weighted import EqualWeighted
from factorlab.portfolio.optimization.herc import HERC
from factorlab.portfolio.optimization.inverse_vol import InverseVolatility
from factorlab.portfolio.optimization.mvo import MeanVarianceOptimizer
from factorlab.portfolio.optimization.nco import NCO
from factorlab.research.sota import qis_covariance
from factorlab.risk import RiskMetrics
from factorlab.signals import DiscreteQuantileSignal, QuantileSignal, RankSignal, ScoreSignal, Signal
from factorlab.strategy.strategy import Strategy
from factorlab.visualization import monthly_returns_heatmap, plot_bar, plot_table


def _make_panel(n_dates: int = 80, tickers=("BTC", "ETH", "SOL", "ADA"), seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D", name="date")
    mkt = rng.normal(0.0005, 0.015, n_dates)
    frames = []
    for j, tkr in enumerate(tickers):
        r = (0.8 + 0.2 * j) * mkt + rng.normal(0.0, 0.01, n_dates)
        close = 100.0 * np.exp(np.cumsum(r))
        open_p = close * np.exp(rng.normal(0.0, 0.003, n_dates))
        high = np.maximum(open_p, close) * 1.01
        low = np.minimum(open_p, close) * 0.99
        vol = 1e5 * (j + 1) * np.exp(rng.normal(0.0, 0.2, n_dates))
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": tkr,
                    "open": open_p,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": vol,
                    "ret": r,
                    "mkt": mkt,
                }
            )
        )
    return pd.concat(frames, ignore_index=True).set_index(["date", "ticker"]).sort_index()


# ---------------------------------------------------------------------------
# 1. Core, Universe & Feature Transforms
# ---------------------------------------------------------------------------


def test_core_pipeline_wrappers_r2pca_and_liquidity_filter():
    panel = _make_panel(40, ("BTC", "ETH", "SOL"))
    pipe = Pipeline([("z", ZScore(input_col="ret", output_col="z", axis="ts", window_type="rolling", window_size=10))])
    assert isinstance(pipe, BaseTransform)
    out = pipe.fit_transform(panel)
    assert pipe._is_fitted is True and "z" in out.columns

    # RollingTransform unsorted invariance + 1-bar OOS continuation via _fit_history
    dts = panel.index.get_level_values(0).unique().sort_values()
    train_p = panel.loc[panel.index.get_level_values(0) < dts[30], ["close"]]
    test_1d = panel.loc[panel.index.get_level_values(0) == dts[30], ["close"]]
    rt = RollingTransform(
        base_transform=ZScore(input_col="close", output_col="cz", axis="ts", window_type="fixed"),
        window_size=10,
        show_progress=False,
    )
    rt.fit(train_p.sample(frac=1.0, random_state=7))
    oos_1d = rt.transform(test_1d)
    assert len(oos_1d) == 3 and oos_1d["cz"].notna().all()

    # Core R2PCA rejects MultiIndex and handles partial-NaN OOS projection
    with pytest.raises(ValueError, match="MultiIndex"):
        CoreR2PCA(n_components=2).fit(panel[["ret"]])

    wide = panel["ret"].unstack("ticker")
    r2 = CoreR2PCA(n_components=2).fit(wide.iloc[:30])
    oos_wide = wide.iloc[30:35].copy()
    oos_wide.iloc[1, 0] = np.nan  # partial NaN on 1 asset out of 3
    pcs_oos = r2.transform(oos_wide)
    assert pcs_oos.iloc[1].notna().all()

    # Core R2PCA refit after align() clears stale eigenvectors_aligned (wider universe) & RollingTransform OOS continuity
    r2.fit(wide.iloc[:20])
    prev_p = dict(r2._fitted_params)
    r2.fit(wide.iloc[5:25])
    r2.align(prev_p)
    wide_4 = wide.copy()
    wide_4["NEW_COIN"] = wide["BTC"] * 0.5 + 0.001
    pcs_refit = r2.fit(wide_4).transform(wide_4)
    assert pcs_refit.shape == (len(wide_4), 2) and pcs_refit.notna().all().all()

    rt_full = RollingTransform(CoreR2PCA(n_components=2), window_size=15, show_progress=False).fit_transform(wide)
    rt_split = RollingTransform(CoreR2PCA(n_components=2), window_size=15, show_progress=False)
    _ = rt_split.fit_transform(wide.iloc[:30])
    rt_oos = rt_split.transform(wide.iloc[30:])
    pd.testing.assert_frame_equal(rt_oos, rt_full.loc[rt_oos.index])

    # LiquidityFilter enforces MultiIndex on rank=True and excludes zero volume
    single_asset = panel.xs("BTC", level="ticker").copy()
    with pytest.raises(ValueError, match="MultiIndex"):
        LiquidityFilter(filter_col="ret", rank=True, n_assets=1).fit_transform(single_asset)

    p_zero_vol = panel.copy()
    p_zero_vol.loc[(dts[20], "BTC"), "volume"] = 0.0
    lf_out = LiquidityFilter(filter_col="ret", smooth=False, thresh=0.0, lags=0).fit_transform(p_zero_vol)
    assert np.isnan(lf_out.loc[(dts[20], "BTC"), "ret"])
    assert np.isfinite(lf_out.loc[(dts[20], "ETH"), "ret"])


def test_transforms_scale_invariant_lowdin_mad_vwap_returns_and_causality():
    rng = np.random.default_rng(99)
    idx = pd.date_range("2025-01-01", periods=60, freq="D")
    f1 = rng.normal(0.0, 1.0, 60)
    f2 = 0.75 * f1 + rng.normal(0.0, 0.5, 60)
    df_a = pd.DataFrame({"f1": f1, "f2": f2}, index=idx)
    df_b = pd.DataFrame({"f1": f1 * 1e10, "f2": f2 * 1e-4}, index=idx)  # 1e14 physical unit spread!

    oa = Orthogonalize(["f1", "f2"], axis="ts", window_type="fixed").fit_transform(df_a)[["f1_orth", "f2_orth"]]
    ob = Orthogonalize(["f1", "f2"], axis="ts", window_type="fixed").fit_transform(df_b)[["f1_orth", "f2_orth"]]
    assert np.allclose(oa.corr().to_numpy(), np.eye(2), atol=1e-10)
    assert np.allclose(ob.corr().to_numpy(), np.eye(2), atol=1e-10)
    # Correlation-based symmetric Lowdin: standardized orthogonal factors are 100% invariant even across 1e14 unit spread!
    za = (oa - oa.mean()) / oa.std()
    zb = (ob - ob.mean()) / ob.std()
    assert np.allclose(za.to_numpy(), zb.to_numpy(), atol=1e-10)

    # Window-local MAD exact check against analytical median(|x - median(x)|) / norm_factor
    s_mad = pd.DataFrame({"x": [1.0, 2.0, 3.0, 100.0, 4.0, 5.0]}, index=idx[:6])
    mad_tr = MedianAbsoluteDeviation(input_col="x", window_type="rolling", window_size=4, min_periods=4)
    mad_res = mad_tr.fit_transform(s_mad)["mad"]
    w0 = np.array([1.0, 2.0, 3.0, 100.0])
    w2 = np.array([3.0, 100.0, 4.0, 5.0])
    nf = getattr(mad_tr, "norm_factor", 0.6745)
    assert np.isclose(mad_res.iloc[3], np.median(np.abs(w0 - np.median(w0))) / nf, rtol=1e-4)
    assert np.isclose(mad_res.iloc[5], np.median(np.abs(w2 - np.median(w2))) / nf, rtol=1e-4)

    # Rolling volume-weighted VWAP vs bar proxy + Gaussian smoother (SingleIndex & MultiIndex!) + CumulativeReturn + TotalReturn
    df_pv = pd.DataFrame(
        {"open": [10.0, 10.0, 20.0], "high": [10.0, 10.0, 20.0], "low": [10.0, 10.0, 20.0], "close": [10.0, 10.0, 20.0], "volume": [100.0, 100.0, 800.0]},
        index=idx[:3],
    )
    vwap_vol = VWAP(volume_col="volume", window_size=3).fit_transform(df_pv)["vwap"]
    assert np.isclose(vwap_vol.iloc[2], (10.0 * 100 + 10.0 * 100 + 20.0 * 800) / 1000.0)

    df_ipo = pd.DataFrame(
        {
            "close": [np.nan, np.nan, 50.0, 55.0, 60.5],
            "ret": [np.nan, np.nan, np.nan, 0.10, 0.10],
            "funding_rate": [np.nan, np.nan, np.nan, 0.01, 0.01],
            "div": [np.nan, np.nan, np.nan, np.nan, 0.05],
        },
        index=idx[:5],
    )
    cr = CumulativeReturn(input_col="close", base_index=0).fit_transform(df_ipo)["cum_ret"]
    assert np.isclose(cr.iloc[2], 0.0) and np.isclose(cr.iloc[3], 0.10)
    tr = TotalReturn(ret_col="ret", financing_col="funding_rate", dividend_col="div").fit_transform(df_ipo)["total_ret"]
    assert np.isclose(tr.iloc[3], 0.09) and np.isclose(tr.iloc[4], 0.14)

    sm = WindowSmoother(input_col="f1", output_col="f1_smooth", window_size=5, window_fcn="gaussian", std=1.5).fit_transform(df_a)
    assert sm["f1_smooth"].iloc[4:].notna().all()
    mi_sm_panel = _make_panel(20, ("BTC", "ETH"))
    sm_mi_g = WindowSmoother(input_col="close", output_col="c_gauss", window_size=5, window_fcn="gaussian", std=1.5).fit_transform(mi_sm_panel)
    sm_si_g = WindowSmoother(input_col="close", output_col="c_gauss", window_size=5, window_fcn="gaussian", std=1.5).fit_transform(mi_sm_panel.xs("BTC", level="ticker"))
    assert np.allclose(sm_mi_g.xs("BTC", level="ticker")["c_gauss"].to_numpy(), sm_si_g["c_gauss"].to_numpy(), equal_nan=True)
    sm_mi_h = WindowSmoother(input_col="close", output_col="c_hann", window_size=5, window_fcn="hann").fit_transform(mi_sm_panel)
    sm_si_h = WindowSmoother(input_col="close", output_col="c_hann", window_size=5, window_fcn="hann").fit_transform(mi_sm_panel.xs("BTC", level="ticker"))
    assert np.allclose(sm_mi_h.xs("BTC", level="ticker")["c_hann"].to_numpy(), sm_si_h["c_hann"].to_numpy(), equal_nan=True)

    # Future-perturbation causality check across rolling transforms
    panel_a = _make_panel(50, ("BTC", "ETH"))
    panel_b = panel_a.copy()
    cutoff = panel_a.index.get_level_values(0).unique().sort_values()[30]
    panel_b.loc[panel_b.index.get_level_values(0) > cutoff, ["ret", "mkt", "close"]] *= -25.0

    for tr_obj in [
        ZScore(input_col="ret", axis="ts", window_type="rolling", window_size=10),
        MedianAbsoluteDeviation(input_col="ret", axis="ts", window_type="rolling", window_size=10),
        Betas(target_col="ret", feature_col="mkt", window_type="rolling", window_size=12),
        Residuals(target_col="ret", feature_col="mkt", window_type="rolling", window_size=12),
    ]:
        ra = tr_obj.fit_transform(panel_a)
        rb = tr_obj.fit_transform(panel_b)
        mask_le = ra.index.get_level_values(0) <= cutoff
        pd.testing.assert_frame_equal(ra.loc[mask_le], rb.loc[mask_le])


# ---------------------------------------------------------------------------
# 2. Factor Library & Factor Analysis
# ---------------------------------------------------------------------------


def test_factor_library_value_sign_single_window_ivol_iskew_and_analysis():
    panel = _make_panel(55, ("BTC", "ETH", "SOL", "ADA"))
    dts = panel.index.get_level_values(0).unique().sort_values()

    # TrendIntensity unsorted invariance & [-1, 1] bounds
    ti_s = TrendIntensity(window_size=10).compute(panel)
    ti_u = TrendIntensity(window_size=10).compute(panel.sample(frac=1.0, random_state=11)).sort_index()
    col_ti = [c for c in ti_s.columns if c not in panel.columns][0]
    assert np.allclose(ti_s[col_ti].to_numpy(), ti_u[col_ti].to_numpy(), equal_nan=True)
    assert (ti_s[col_ti].dropna().abs() <= 1.0 + 1e-12).all()

    # Mixed 5-day equity + 7-day crypto calendar: TripleEWMADiff, HighLowSpread & quantile_turnover preserve Mondays
    eq_rows = panel.xs("ADA", level="ticker").copy()
    eq_rows = eq_rows.loc[eq_rows.index.day_of_week < 5]
    eq_mi = pd.DataFrame(eq_rows.to_dict("series"))
    eq_mi["ticker"] = "SPY"
    eq_mi = eq_mi.reset_index().set_index(["date", "ticker"])
    mixed_panel = pd.concat([panel.loc[panel.index.get_level_values(1).isin(["BTC", "ETH"])], eq_mi]).sort_index()

    tew = TripleEWMADiff(window_size=9).compute(mixed_panel)
    hls = HighLowSpread(window_size=10).compute(mixed_panel)
    assert len(tew) == len(mixed_panel) and len(hls) == len(mixed_panel)

    # ValueRatio & ValueResidual both orient '+' = cheap (undervalued) by default
    val_rows = []
    for t_i, dt in enumerate(dts[:15]):
        fund_t = 100.0 + 3.0 * t_i
        # Along time t=0..13 price tracks fundamental (= fund_t); at final bar t=14, C0 dips cheap while C3 spikes expensive!
        c0_px = fund_t * (0.75 if t_i == 14 else 1.0)
        c3_px = fund_t * (1.35 if t_i == 14 else 1.0)
        val_rows.append((dt, "C0", fund_t, c0_px))
        val_rows.append((dt, "C3", fund_t, c3_px))
    df_val = pd.DataFrame(val_rows, columns=["date", "ticker", "metric", "price"]).set_index(["date", "ticker"])
    vr = ValueRatio(fundamental_col="metric", price_col="price").compute(df_val)
    vres = ValueResidual(fundamental_col="metric", price_col="price", window_size=10).compute(df_val)
    vr_col = [c for c in vr.columns if c not in df_val.columns][0]
    vres_col = [c for c in vres.columns if c not in df_val.columns][0]
    last_dt = dts[14]
    assert vr.loc[(last_dt, "C0"), vr_col] > vr.loc[(last_dt, "C3"), vr_col]
    assert vres.loc[(last_dt, "C0"), vres_col] > 0.0 > vres.loc[(last_dt, "C3"), vres_col]

    # Single-window IdiosyncraticVolatility & IdiosyncraticSkewness start at W - 1 (not 2W - 2!)
    W = 15
    iv = IdiosyncraticVolatility(return_col="ret", factor_cols=["mkt"], window_size=W).compute(panel)
    isk = IdiosyncraticSkewness(return_col="ret", factor_cols=["mkt"], window_size=W).compute(panel)
    iv_col = [c for c in iv.columns if c not in panel.columns][0]
    isk_col = [c for c in isk.columns if c not in panel.columns][0]
    btc_iv = iv.xs("BTC", level="ticker")[iv_col]
    btc_isk = isk.xs("BTC", level="ticker")[isk_col]
    assert btc_iv.iloc[: W - 1].isna().all() and np.isfinite(btc_iv.iloc[W - 1])
    assert btc_isk.iloc[: W - 1].isna().all() and np.isfinite(btc_isk.iloc[W - 1])

    # Exact OLS LinearDeviation & AlphaMomentum + location-invariant MaxMin + skip_lags PriceMomentum + overflow-safe MaxDD
    ld = LinearDeviation(window_type="rolling", window_size=12).compute(panel)
    am = AlphaMomentum(return_col="ret", factor_cols="mkt", window_type="rolling", window_size=12).compute(panel)
    assert ld.iloc[:, -1].dropna().shape[0] > 20 and am.iloc[:, -1].dropna().shape[0] > 20

    p_shifted = panel.copy()
    p_shifted["ret"] = p_shifted["ret"] + 0.05  # add constant location drift
    mm1 = MaxMin(return_col="ret", window_size=15, n_top=3).compute(panel).iloc[:, -1]
    mm2 = MaxMin(return_col="ret", window_size=15, n_top=3).compute(p_shifted).iloc[:, -1]
    assert np.allclose(mm1.to_numpy(), mm2.to_numpy(), equal_nan=True)

    pm_skip = PriceMomentum(window_size=10, skip_lags=2).compute(panel)
    assert pm_skip.iloc[:, -1].dropna().shape[0] > 20
    mdd_big = MaxDD(return_col="ret", is_price=False, window_type="expanding", window_size=5).compute(panel)
    assert mdd_big.iloc[:, -1].dropna().between(-1.0, 0.0).all()

    # Newey-West HAC ic_summary, zero-inflated quantile_returns (log -> expm1), and per-ticker quantile_turnover
    ar1_ic = pd.Series(0.05 + 0.8 * np.sin(np.linspace(0, 8, 120)), index=pd.date_range("2024-01-01", periods=120))
    s_h1 = ic_summary(ar1_ic, ann_factor=365, horizon=1)
    s_h7 = ic_summary(ar1_ic, ann_factor=365, horizon=7)
    assert abs(s_h7["t_stat"]) < abs(s_h1["t_stat"])
    assert np.isclose(s_h7["icir"] / s_h1["icir"], np.sqrt(1.0 / 7.0))

    zero_ties = pd.Series([0.0, 0.0, 0.0, 0.0, 1.0] * 10, index=pd.MultiIndex.from_product([dts[:10], ["A", "B", "C", "D", "E"]]))
    log_rets = pd.Series(np.log([1.5, 0.5, 1.0, 1.0, 1.2] * 10), index=zero_ties.index)
    qr = compute_quantile_returns(zero_ties, log_rets, quantiles=5, ret_type="log")
    sp = quantile_spread(qr, ann_factor=365, horizon=5)
    assert qr.shape[1] == 5 and np.isfinite(sp["mean_spread"])

    # Constant distinct factor scores across mixed 5d/7d panel (SPY=10.0 > ETH=5.0 > BTC=1.0) -> SPY stays in top bucket 2 on Mondays!
    f_mixed = pd.Series(
        np.where(mixed_panel.index.get_level_values(1) == "SPY", 10.0, np.where(mixed_panel.index.get_level_values(1) == "ETH", 5.0, 1.0)),
        index=mixed_panel.index,
        dtype=float,
    )
    to_df = quantile_turnover(f_mixed, quantiles=2, lag=1)
    monday_dts = [d for d in to_df.index if pd.Timestamp(d).day_of_week == 0][1:]
    assert (to_df.loc[monday_dts, 2] == 0.0).all()


# ---------------------------------------------------------------------------
# 3. Targets, Signals, Purged CV (Pandas 3.1 [us]), ML & SOTA
# ---------------------------------------------------------------------------


def test_pandas3_microsecond_purged_cv_regression_lookahead0_signals_and_sota():
    # Explicit datetime64[us] index (Pandas 3.1 default!) with overlapping 5-day forward horizon
    dts_us = pd.date_range("2025-01-01", periods=50, freq="D").as_unit("us")
    X_us = pd.DataFrame({"x": np.arange(50, dtype=float)}, index=dts_us)
    t1_us = pd.Series(dts_us + pd.Timedelta(days=5), index=dts_us)

    pkf = PurgedKFold(n_splits=5, embargo_pct=0.0)
    for tr_idx, te_idx in pkf.split(X_us, eval_times=t1_us):
        te_min = dts_us[te_idx.min()]
        te_max_end = t1_us.iloc[te_idx].max()
        for i in tr_idx:
            # No training sample [t_i, t1_i] may overlap [te_min, te_max_end]!
            assert (t1_us.iloc[i] < te_min) or (dts_us[i] > te_max_end)

    cpcv = CombinatorialPurgedCV(n_splits=5, n_test_splits=2, embargo_pct=0.0)
    tr_c, te_c = next(cpcv.split(X_us, eval_times=t1_us))
    assert len(set(tr_c) & set(te_c)) == 0 and len(tr_c) < 30  # boundary overlaps actually purged!

    # Regression(target_lookahead=0, feature_lags=1) must NEVER include contemporary y_t in predictors!
    rng = np.random.default_rng(321)
    y_noise = pd.Series(rng.normal(0.0, 1.0, 80), index=pd.date_range("2025-01-01", periods=80), name="y")
    X_noise = pd.DataFrame({"f1": rng.normal(0.0, 1.0, 80)}, index=y_noise.index)
    reg0 = Regression(y_noise, X_noise, method="ols", target_lookahead=0, feature_lags=1, oos=False)
    _ = reg0.predict()
    assert "y" not in reg0.features.columns
    assert reg0.compute_score("r2") < 0.25  # previously 1.0000 due to y_t self-regression!

    # SPCA preserves live OOS tail dates where future y_{t+h} is not yet observed
    X_spca = pd.DataFrame(rng.normal(size=(80, 4)), index=y_noise.index, columns=["x1", "x2", "x3", "x4"])
    X_spca["x1"] = y_noise.shift(1).fillna(0.0) * 0.6 + X_spca["x1"] * 0.4
    spca = SPCA(y_noise, X_spca, n_components=2, t_lags=2, h_lookahead=3, oos=True)
    yhat_spca = spca.predict()
    assert y_noise.index[-1] in yhat_spca.index and np.isfinite(yhat_spca.loc[y_noise.index[-1]].iloc[0])

    # Causal QuantileSignal & RankSignal perturbation check + 1-bar live OOS transform + wide multi-asset Signal
    s_ts = pd.DataFrame({"alpha": rng.normal(size=40)}, index=pd.date_range("2025-01-01", periods=40))
    s_ts_pert = s_ts.copy()
    s_ts_pert.iloc[25:] += 500.0
    for sig_cls in [
        lambda: QuantileSignal(input_col="alpha", bins=5, axis="ts", window_type="expanding", window_size=10),
        lambda: RankSignal(input_col="alpha", axis="ts", window_type="rolling", window_size=10),
    ]:
        out_1 = sig_cls().fit_transform(s_ts)
        out_2 = sig_cls().fit_transform(s_ts_pert)
        pd.testing.assert_frame_equal(out_1.iloc[:25], out_2.iloc[:25])

    qs_live = QuantileSignal(input_col="alpha", bins=4, axis="ts", window_type="rolling", window_size=10).fit(s_ts.iloc[:30])
    assert qs_live.transform(s_ts.iloc[30:31])["signal"].notna().all()

    wide_rets = pd.DataFrame({"A": [0.0, 0.10, -0.05], "B": [0.0, -0.04, 0.08]}, index=pd.date_range("2025-01-01", periods=3))
    wide_sigs = pd.DataFrame({"A": [1.0, 1.0, -1.0], "B": [-1.0, 0.5, 1.0]}, index=wide_rets.index)
    sig_eval = Signal(factors=wide_sigs, returns=wide_rets, normalize=False)
    sig_eval.signals = wide_sigs.shift(1)
    g_ret = sig_eval.compute_gross_returns()
    tc = sig_eval.compute_tcosts(t_cost=0.001)
    assert g_ret.shape == (2, 2) and np.isclose(g_ret.loc["2025-01-02", "A"], 0.10)
    assert tc.loc["2025-01-02"].sum() > 0.0  # initial entry cost charged!

    # FeatureSelection stub raises NotImplementedError, silent Granger causality, PPCA expl_var_ratio < 1, QIS IPO retention
    fs = FeatureSelection(target=y_noise, features=X_noise, n_feat=1)
    with pytest.raises(NotImplementedError):
        fs.mrmr()

    tsa = TimeSeriesAnalysis(target=y_noise.iloc[:30], features=X_noise.iloc[:30])
    gc_df = tsa.granger_causality()
    assert isinstance(gc_df, pd.DataFrame)

    mat_ppca = pd.DataFrame(rng.normal(size=(50, 5)), columns=list("ABCDE"))
    ppca = PPCA(mat_ppca, n_components=1, random_state=42)
    evr = ppca.get_expl_var_ratio()
    assert 0.0 < float(evr[0]) < 0.85

    ipo_rets = pd.DataFrame(rng.normal(0.0, 0.02, (80, 4)), columns=["BTC", "ETH", "SOL", "NEW_IPO"])
    ipo_rets.loc[:69, "NEW_IPO"] = np.nan  # 10 valid days (< 50% of 80)
    qis_cov = qis_covariance(ipo_rets)
    assert qis_cov.shape == (4, 4) and "NEW_IPO" in qis_cov.columns
    assert np.linalg.eigvalsh(qis_cov.to_numpy()).min() > 0.0


# ---------------------------------------------------------------------------
# 4. Risk, Portfolio Optimization (HERC 3-Cluster, MVO IC, NCO, IVol) & Construction
# ---------------------------------------------------------------------------


def test_herc_3_symmetric_clusters_mvo_ic_nco_outer_bounds_and_construction():
    # 3 symmetric uncorrelated clusters of 2 assets each with identical variance
    rng = np.random.default_rng(202608)
    n_obs = 600
    f = rng.normal(0.0, 0.02, (n_obs, 3))
    # Orthogonalize factors & noises in finite sample so the 3 clusters are genuinely symmetric!
    f = (f - f.mean(axis=0)) @ np.linalg.inv(np.linalg.cholesky(np.cov(f, rowvar=False)).T) * 0.02
    eps = rng.normal(0.0, 0.004, (n_obs, 6))
    eps = eps - f @ (np.linalg.pinv(f) @ eps)
    cols = ["C1_A", "C1_B", "C2_A", "C2_B", "C3_A", "C3_B"]
    sym_mat = np.column_stack([f[:, 0] + eps[:, 0], f[:, 0] - eps[:, 0], f[:, 1] + eps[:, 2], f[:, 1] - eps[:, 2], f[:, 2] + eps[:, 4], f[:, 2] - eps[:, 4]])
    # Normalize each column to exact variance 0.02^2
    sym_mat = (sym_mat - sym_mat.mean(axis=0)) / sym_mat.std(axis=0, ddof=1) * 0.02
    sym_df = pd.DataFrame(sym_mat, index=pd.date_range("2024-01-01", periods=n_obs), columns=cols)

    for rm in ["equal_weight", "variance", "std", "cvar"]:
        w_herc = HERC(risk_measure=rm, n_clusters=3, risk_estimator="covariance", apply_signal=False).fit(sym_df).transform()
        c1_w = float(w_herc[["C1_A", "C1_B"]].sum())
        c2_w = float(w_herc[["C2_A", "C2_B"]].sum())
        c3_w = float(w_herc[["C3_A", "C3_B"]].sum())
        assert np.allclose([c1_w, c2_w, c3_w], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], atol=0.03), f"HERC({rm}) -> {[c1_w, c2_w, c3_w]}"

    # HERC must never allocate weight to a zero-variance frozen asset even when live assets are correlated (singleton cluster)
    mkt_f = rng.normal(0.0, 0.02, 120)
    frozen_df = pd.DataFrame(
        {
            "BTC": mkt_f + rng.normal(0.0, 0.008, 120),
            "ETH": 1.1 * mkt_f + rng.normal(0.0, 0.009, 120),
            "SOL": 1.2 * mkt_f + rng.normal(0.0, 0.010, 120),
            "DEAD_COIN": np.zeros(120),
        },
        index=pd.date_range("2024-01-01", periods=120),
    )
    for nc in ["gap", "silhouette", 2, 3]:
        for rm_f in ["variance", "std", "cvar", "cdar"]:
            w_frozen = HERC(risk_measure=rm_f, n_clusters=nc, apply_signal=False).fit(frozen_df).transform()
            assert w_frozen["DEAD_COIN"] == 0.0 and np.isclose(w_frozen.sum(), 1.0)

    # MVO: box bound validation + Grinold-Kahn IC scaling produces smooth interior weights instead of slamming +/-0.30 bounds
    with pytest.raises(ValueError):
        MeanVarianceOptimizer(min_weight=0.4, max_weight=0.2)
    z_sig = pd.Series([1.5, 0.5, 0.1, -0.1, -0.5, -1.5], index=cols)
    w_mvo_unscaled = (
        MeanVarianceOptimizer(risk_aversion=30.0, min_weight=-0.30, max_weight=0.30, budget=1.0, dollar_neutral=True, ic=None)
        .fit(sym_df)
        .transform(z_sig)
    )
    w_mvo_ic = (
        MeanVarianceOptimizer(risk_aversion=30.0, min_weight=-0.30, max_weight=0.30, budget=1.0, dollar_neutral=True, ic=0.05)
        .fit(sym_df)
        .transform(z_sig)
    )
    assert np.isclose(float(w_mvo_unscaled.abs().max()), 0.30, atol=1e-4)
    assert abs(w_mvo_ic.sum()) < 1e-8 and 0.01 < float(w_mvo_ic.abs().max()) < 0.25

    # NCO outer cluster capacity: 6-asset low-vol cluster vs 2-asset high-vol cluster with max_weight=0.25
    big_c = sym_df.iloc[:, :4].copy()
    big_c["C1_C"] = sym_df["C1_A"] * 0.9 + rng.normal(0, 0.002, n_obs)
    big_c["C1_D"] = sym_df["C1_B"] * 0.9 + rng.normal(0, 0.002, n_obs)
    w_nco = NCO(objective="min_var", n_clusters=2, min_weight=0.0, max_weight=0.25, apply_signal=False).fit(big_c).transform()
    assert np.isclose(w_nco.sum(), 1.0) and (w_nco <= 0.25 + 1e-6).all()

    # InverseVolatility excludes 1-observation IPO column
    iv_df = sym_df.iloc[:40, :3].copy()
    iv_df["IPO_1D"] = np.nan
    iv_df.iloc[-1, iv_df.columns.get_loc("IPO_1D")] = 0.001
    w_iv = InverseVolatility(risk_estimator="covariance").fit(iv_df).transform()
    assert "IPO_1D" not in w_iv.index and np.isclose(w_iv.sum(), 1.0)

    # Causal rolling turbulence_index under future value perturbation AND future delisting (no row truncation or past mutation!)
    tb_a = RiskMetrics.turbulence_index(sym_df.iloc[:100, :4], window_type="rolling", window_size=20)
    sym_delist = sym_df.iloc[:100, :4].copy()
    sym_delist.iloc[45:, 3] = np.nan  # asset 3 delists at t=45 (< 50% of 100 rows!)
    tb_delist = RiskMetrics.turbulence_index(sym_delist, window_type="rolling", window_size=20)
    assert len(tb_delist) == 100 and tb_delist.iloc[45:].notna().all().all()
    pd.testing.assert_frame_equal(tb_a.iloc[:45], tb_delist.iloc[:45])

    # FMP rejects cross-sectionally varying MultiIndex factors & infers 365 on 60-day daily sample
    panel = _make_panel(60, ("BTC", "ETH", "SOL", "ADA"))
    with pytest.raises(ValueError, match="cross-sectionally varying"):
        FMP(panel["ret"], panel["close"])
    fmp_60 = FMP(sym_df.iloc[:60, :4], sym_df.iloc[:60, 4:], method="mcp", normalize_weights="dollar_neutral", orthogonalize=True)
    w_mcp = fmp_60.get_portfolio_weights()
    assert fmp_60.ann_factor == 365 and np.allclose(w_mcp.sum(axis=0).to_numpy(), 0.0, atol=1e-10)

    # PortfolioSort log-return cross-sectional averaging: +50% and -50% simple returns -> 0.0%, NOT -13.4%
    mi_ps = pd.MultiIndex.from_product([pd.date_range("2025-01-01", periods=4), ["A1", "A2", "B1", "B2"]], names=["date", "ticker"])
    r_log_ps = pd.Series(np.log([1.5, 0.5, 1.1, 0.9] * 4), index=mi_ps, name="ret")
    f_ps = pd.DataFrame({"f": [1.0, 1.0, 2.0, 2.0] * 4}, index=mi_ps)
    ps_out = PortfolioSort(r_log_ps, f_ps, {"f": ("cs", 2)}, lags=0, ret_type="log").compute_quantile_portfolios()
    assert np.allclose(ps_out[1].to_numpy(), 0.0, atol=1e-12) and np.allclose(ps_out[2].to_numpy(), 0.0, atol=1e-12)

    # Weights: n_dates <= lags returns NaN (never leaks unlagged metric!) & rejects SingleIndex 1-col
    w_1d = Weights(metric_col="volume", lags=1).fit(panel).transform(panel.loc[panel.index.get_level_values(0) == panel.index.get_level_values(0).unique()[0]])
    assert w_1d["weight"].isna().all()
    with pytest.raises(ValueError):
        Weights(metric_col="volume", lags=1).fit_transform(panel.xs("BTC", level="ticker"))

    # EqualWeightedMarketReturn rejects SingleIndex OHLCV missing 'ret'
    with pytest.raises(ValueError):
        EqualWeightedMarketReturn(return_col="ret").fit_transform(panel.xs("BTC", level="ticker")[["open", "high", "low", "close", "volume"]])


# ---------------------------------------------------------------------------
# 5. Cost Models, Causal Rebalancer, BacktestEngine, Analytics & Visualization
# ---------------------------------------------------------------------------


def test_causal_rebalancer_backtest_missing_price_freeze_metrics_and_attribution():
    # Causal month_end Rebalancer: truncating future bars or inserting future exchange halts never alters past decisions!
    b_dates = pd.bdate_range("2023-01-02", periods=70)
    # Remove Friday March 31, 2023 (simulate Good Friday / unscheduled halt on last weekday of March!)
    b_dates_halted = b_dates.drop(pd.Timestamp("2023-03-31"))

    class _Cfg:
        rebal_freq = "month_end"
        optimizer = EqualWeighted()

    reb = Rebalancer(_Cfg())
    # Thursday March 30 must NOT peek into the future to know March 31 will be halted; Monday April 3 catches up causally!
    assert reb.is_rebalance_day(pd.Timestamp("2023-03-30"), b_dates_halted) is False
    assert reb.is_rebalance_day(pd.Timestamp("2023-04-03"), b_dates_halted) is True

    # Undated DataFrame cost models use default_* instead of future stored.iloc[-1]
    sp_future = pd.DataFrame({"A": [0.001, 0.099]}, index=pd.date_range("2025-01-01", periods=2))
    scm = SpreadCostModel(spreads=sp_future, default_spread=0.001, half_spread_factor=1.0)
    assert np.isclose(scm.compute_cost(pd.Series({"A": 0.0}), pd.Series({"A": 1.0}), pd.Series({"A": 100.0}), 1000.0), 1.0)

    # BacktestEngine freezes held positions when execution price on date_t_minus_1 is NaN (no phantom free liquidation!)
    panel = _make_panel(35, ("BTC", "ETH"))
    panel["signal"] = 1.0
    dts = panel.index.get_level_values(0).unique().sort_values()
    panel_halt = panel.copy()
    panel_halt.loc[(dts[15], "BTC"), "close"] = np.nan
    panel_halt.loc[(dts[15], "BTC"), "signal"] = np.nan  # missing price & signal while holding BTC!

    class _PassPipe:
        def fit_transform(self, df):
            return df

    strat = Strategy("HaltFreeze", _PassPipe(), EqualWeighted(window_size=5), FixedCommissionModel(0.001), rebal_freq="d")
    bt = BacktestEngine(strat, panel_halt, initial_capital=100_000.0, verbose=False)
    res = bt.run_backtest()
    # On dts[16] (decided at dts[15] when BTC close was NaN), BTC target weight stays frozen > 0 instead of dropping to 0!
    assert res["target_weights"].loc[dts[16], "BTC"] > 0.35
    assert bt.get_summary()["periods"] == float(len(res["returns"]))

    # SingleIndex BacktestEngine support
    single_bt_df = panel.xs("BTC", level="ticker")[["close", "ret", "signal"]].copy()
    res_single = BacktestEngine(strat, single_bt_df, initial_capital=50_000.0, verbose=False).run_backtest()
    assert len(res_single["returns"]) == 30

    # Metrics: Pandas 3.1 [us] irregular holiday BDay ann_factor == 252, profit_factor vs payoff_ratio, single-window rolling appraisal_ratio, causal rf
    irr_dates = pd.bdate_range("2025-01-01", periods=40).drop(pd.Timestamp("2025-01-20")).as_unit("us")
    r_pf = pd.Series([0.01] * 30 + [-0.02] * 9, index=irr_dates, name="strat")
    rf_future = pd.Series([0.10], index=pd.DatetimeIndex([irr_dates[-1]]).as_unit("us"))
    m_pf = Metrics(r_pf, risk_free_rate=rf_future, ret_type="simple")
    assert m_pf.ann_factor == 252
    assert float(m_pf.risk_free_rate.iloc[0]) == 0.0  # no bfill from irr_dates[-1]!
    assert np.isclose(m_pf.profit_factor().iloc[0], 0.30 / 0.18)
    assert np.isclose(m_pf.payoff_ratio().iloc[0], 0.01 / 0.02)

    r_ar = pd.Series(0.001 + 0.015 * np.sin(np.arange(len(irr_dates), dtype=float)), index=irr_dates, name="strat")
    m_roll = Metrics(
        r_ar,
        factor_returns=pd.Series(np.linspace(-0.01, 0.01, len(irr_dates)), index=irr_dates),
        ret_type="simple",
        window_type="rolling",
        window_size=15,
    )
    ar_roll = m_roll.appraisal_ratio()
    cr_roll = m_roll.cumulative_returns()
    assert ar_roll.iloc[:14, 0].isna().all() and np.isfinite(ar_roll.iloc[14, 0])
    assert cr_roll.iloc[:14, 0].isna().all() and np.isfinite(cr_roll.iloc[14, 0])

    # Performance(factors_are_excess=True) & exact Euler risk_return_attribution under factor_exposures override
    rng = np.random.default_rng(77)
    idx_p = pd.date_range("2024-01-01", periods=120, freq="D")
    rf_d = (1.05 ** (1.0 / 365.0)) - 1.0
    zero_cost_f = pd.Series(rng.normal(0.0004, 0.01, 120), index=idx_p, name="HML")
    strat_r = pd.Series(rf_d + 1.5 * zero_cost_f + rng.normal(0.0, 0.005, 120), index=idx_p, name="P")
    perf_obj = Performance(strat_r, risk_free_rate=0.05, factor_returns=zero_cost_f, ret_type="simple", ann_factor=365)
    rra_override = perf_obj.risk_return_attribution(factor_exposures=pd.DataFrame({"HML": [-2.0]}, index=["P"]))
    true_ex_vol = float((strat_r - rf_d).std(ddof=1) * np.sqrt(365.0))
    assert np.isclose(float(rra_override.loc["P", "risk_ann_vol"]), true_ex_vol, rtol=1e-10)
    assert np.isclose(float(rra_override.loc["P", "risk_HML"] + rra_override.loc["P", "risk_idiosyncratic"]), 1.0, atol=1e-10)

    strat_pure = pd.Series(rf_d + 1.5 * zero_cost_f, index=idx_p, name="P0")
    exp_df = Performance(strat_pure, risk_free_rate=0.05, factor_returns=zero_cost_f, ret_type="simple", ann_factor=365).compute_factor_exposure()
    assert abs(float(exp_df.loc["P0", "alpha"])) < 1e-10

    # FactorModel(normalize=True) preserves target return scale by default + check_min_obs drops interior sparse dates + Fama-MacBeth intercept
    p_fm = _make_panel(30, [f"T{i}" for i in range(12)])
    dts_fm = p_fm.index.get_level_values(0).unique().sort_values()
    # Drop 8 tickers on interior date dts_fm[10] so it has only 4 < min_obs=10 tickers
    drop_idx = [(dts_fm[10], f"T{i}") for i in range(8)]
    p_fm_gap = p_fm.drop(index=drop_idx)
    fm = FactorModel(p_fm_gap[["ret"]], p_fm_gap[["close", "volume"]], strategy="cs", normalize=True)
    assert np.isclose(float(fm.ret.iloc[:, 0].std()), float(p_fm_gap["ret"].std()), rtol=1e-6)
    fmb_res = fm.fama_macbeth_regression(min_obs=10, multivariate=True)
    assert dts_fm[10] not in fm.data.index.get_level_values(0)
    assert set(fmb_res.columns) == {"beta", "std_error", "t-stat"}

    # Visualization: monthly_returns_heatmap compounds log returns via expm1 (2 * ln(1.10) -> +21.0%) & modulo palette indexing
    two_log_days = pd.Series([np.log(1.10), np.log(1.10)], index=pd.to_datetime(["2024-05-01", "2024-05-02"]), name="log_strat")
    fig, ax = monthly_returns_heatmap(two_log_days, ret_type="log", logo=False)
    texts = [t.get_text() for t in ax.texts if t.get_text()]
    assert any("21" in txt for txt in texts)
    plot_bar(pd.Series([1.0, 2.0], index=["A", "B"]), color=25, add_line=True, line_color=25)
    mi_tbl = pd.DataFrame(1.0, index=["row1"], columns=pd.MultiIndex.from_tuples([("Grp", "Metric")]))
    plot_table(mi_tbl)
    plt.close("all")
