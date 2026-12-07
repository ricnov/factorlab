"""Comprehensive regression test suite verifying all 94 FactorLab audit fixes."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from factorlab.analytics.attribution import FactorModel
from factorlab.analytics.metrics import Metrics
from factorlab.analytics.performance import Performance
from factorlab.backtesting.engine import BacktestEngine
from factorlab.core.estimators.r2pca import R2PCA as CoreR2PCA
from factorlab.core.pipeline import Pipeline
from factorlab.core.time_series.wrappers import ExpandingTransform, RollingTransform
from factorlab.core.utils.utils import safe_divide, to_dataframe
from factorlab.data.universe.filters import LiquidityFilter
from factorlab.execution.rebalancer import Rebalancer
from factorlab.factors.analysis import (
    compute_ic,
    compute_quantile_returns,
    create_factor_tear_sheet,
    factor_autocorrelation,
    ic_summary,
    quantile_spread,
    quantile_turnover,
)
from factorlab.factors.library.carry.carry import Carry
from factorlab.factors.library.liquidity.amihud import Amihud
from factorlab.factors.library.liquidity.high_low_spread import HighLowSpreadEstimator
from factorlab.factors.library.liquidity.notional_value import NotionalValue as LiquidityNotionalValue
from factorlab.factors.library.low_risk.beta import Beta
from factorlab.factors.library.reversal.idio_deviation import IdiosyncraticDeviation
from factorlab.factors.library.reversal.linear_deviation import LinearDeviation
from factorlab.factors.library.size.size import Size
from factorlab.factors.library.skew._max import Max
from factorlab.factors.library.skew._min import Min
from factorlab.factors.library.skew.max_min import MaxMin
from factorlab.factors.library.trend.adx import ADX
from factorlab.factors.library.trend.divergence import Divergence
from factorlab.factors.library.trend.energy import Energy
from factorlab.factors.library.trend.ewma import EWMA
from factorlab.factors.library.trend.mw_difference import MWDifference
from factorlab.factors.library.trend.price_acceleration import PriceAcceleration
from factorlab.factors.library.trend.rsi import RSI
from factorlab.factors.library.trend.stochastic import Stochastic
from factorlab.factors.library.trend.time_trend import TimeTrend
from factorlab.factors.library.trend.trend import Trend
from factorlab.factors.library.trend.triple_ewma_diff import TripleEWMADifference
from factorlab.factors.library.volatility.garman_klass import GarmanKlass
from factorlab.factors.library.volatility.idio_vol import IVol
from factorlab.factors.library.volatility.parkinson import Parkinson
from factorlab.factors.library.volatility.rogers_satchell import RogersSatchell
from factorlab.features.betas import Betas
from factorlab.features.residuals import IdiosyncraticReturns, Residuals
from factorlab.features.transforms.discretization import Discretize, Quantize
from factorlab.features.transforms.dispersion import AverageTrueRange, StandardDeviation
from factorlab.features.transforms.math import Log
from factorlab.features.transforms.moments import Kurtosis, Skewness
from factorlab.features.transforms.normalization import (
    ATRScaler,
    Center,
    MinMaxScaler,
    ModZScore,
    Percentile,
    PowerTransform,
    RobustZScore,
    ZScore,
)
from factorlab.features.transforms.ranking import Rank
from factorlab.features.transforms.returns import CumulativeReturn
from factorlab.learning.feature_selection import FeatureSelection
from factorlab.learning.param_grid_search import (
    factor_param_grid_search,
    param_heatmap,
    strategy_param_grid_search,
)
from factorlab.learning.sklearn_wrapper import SKLearnWrapper
from factorlab.learning.supervised.supervised_learning import (
    Classification as SubpkgClassification,
    Regression as SubpkgRegression,
)
from factorlab.learning.supervised_learning import Classification, Regression
from factorlab.learning.time_series_analysis import TimeSeriesAnalysis, expanding_window
from factorlab.learning.unsupervised.unsupervised_learning import PCAWrapper, PPCA, R2PCA as LearningR2PCA
from factorlab.portfolio.construction.factor_mimicking import FMP
from factorlab.portfolio.cost_models.fixed import FixedCommissionModel
from factorlab.portfolio.cost_models.funding import FundingCostModel
from factorlab.portfolio.market_returns import EqualWeightedMarketReturn
from factorlab.portfolio.optimization.equal_weighted import EqualWeighted
from factorlab.portfolio.optimization.herc import HERC
from factorlab.portfolio.optimization.inverse_vol import InverseVolatility
from factorlab.portfolio.optimization.min_vol import MinVolOptimizer
from factorlab.portfolio.optimization.mvo import MeanVarianceOptimizer
from factorlab.portfolio.optimization.nco import NCO
from factorlab.portfolio.optimization.signal_weighted import SignalWeighted
from factorlab.research.sota import CryptoC4FactorSuite
from factorlab.risk.estimators.covariance import RiskMetrics
from factorlab.signals.continuous import ScoreSignal
from factorlab.signals.discrete import DiscreteQuantileSignal, DiscreteRankSignal, DiscreteZScoreSignal
from factorlab.signals.generator import SignalGenerator
from factorlab.signals.signal import Signal
from factorlab.strategy.strategy import Strategy
from factorlab.targets.expected_returns import ReturnEstimators
from factorlab.visualization.plot import (
    monthly_returns_heatmap,
    plot_bar,
    plot_heatmap,
    plot_scatter,
    plot_series,
    plot_table,
)


@pytest.fixture
def panel_ohlcv() -> pd.DataFrame:
    """Synthetic MultiIndex (date, ticker) OHLCV + metadata panel."""
    rng = np.random.default_rng(123)
    dates = pd.date_range("2022-01-01", periods=90, freq="D", name="date")
    tickers = ["BTC", "ETH", "SOL", "ADA", "AVAX", "LINK"]
    rows = []
    for j, tkr in enumerate(tickers):
        ret = rng.normal(0.0005 * (j + 1), 0.02 + 0.002 * j, len(dates))
        close = (50.0 * (j + 1)) * np.exp(np.cumsum(ret))
        open_p = close * np.exp(rng.normal(0.0, 0.004, len(dates)))
        high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.01, len(dates))) + 0.002)
        low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.01, len(dates))) - 0.002)
        vol = np.exp(rng.normal(12.0 + 0.3 * j, 0.4, len(dates)))
        rows.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": tkr,
                    "open": open_p,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": vol,
                    "ret": ret,
                    "mkt_cap": close * 1e6 * (j + 1),
                    "funding_rate": rng.normal(0.0001 * (j - 2.5), 0.0002, len(dates)),
                }
            )
        )
    return pd.concat(rows, ignore_index=True).set_index(["date", "ticker"]).sort_index()


# ---------------------------------------------------------------------------
# 1. Core Utilities, R2PCA & Time-Series Wrappers
# ---------------------------------------------------------------------------


def test_to_dataframe_preserves_metadata_columns():
    df = pd.DataFrame({"close": [100.0, 101.5], "sector": ["L1", "DeFi"], "active": [True, False]})
    out = to_dataframe(df)
    assert out["close"].dtype == np.float64
    assert list(out["sector"]) == ["L1", "DeFi"]
    assert list(out["active"]) == [True, False]


def test_safe_divide_single_and_multiindex_alignment():
    idx = pd.date_range("2023-01-01", periods=5, freq="D")
    numer_1col = pd.DataFrame({"trend": [2.0, 4.0, 6.0, 8.0, 10.0]}, index=idx)
    denom_1col = pd.DataFrame({"scale": [1.0, 2.0, 0.0, 4.0, 5.0]}, index=idx)
    res_1col = safe_divide(numer_1col, denom_1col)
    assert res_1col.shape == (5, 1)
    assert np.allclose(res_1col["trend"].iloc[[0, 1, 3, 4]], [2.0, 2.0, 2.0, 2.0])
    assert np.isnan(res_1col["trend"].iloc[2])

    numer_tk = pd.DataFrame({"a": [2.0, 4.0], "b": [6.0, 8.0]}, index=idx[:2])
    denom_s = pd.Series([2.0, 4.0], index=idx[:2])
    res_tk = safe_divide(numer_tk, denom_s)
    assert np.allclose(res_tk.to_numpy(), [[1.0, 3.0], [1.0, 2.0]])

    midx = pd.MultiIndex.from_product([idx[:2], ["BTC", "ETH"]], names=["date", "ticker"])
    m_num = pd.DataFrame({"x": [10.0, 20.0, 30.0, 40.0]}, index=midx)
    m_den = pd.Series([2.0, 5.0, 10.0, 0.0], index=midx)
    res_m = safe_divide(m_num, m_den)
    assert np.allclose(res_m["x"].iloc[:3], [5.0, 4.0, 3.0])
    assert np.isnan(res_m["x"].iloc[3])


def test_r2pca_inverse_permutation_pc1_sign_and_n_components():
    # 3-cycle permutation where forward != inverse: ref = [e0, e1, e2], curr = [e1, e2, -e0]
    ref = np.eye(3, dtype=float)
    curr = np.array(
        [
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=float,
    )
    core_pca = CoreR2PCA(n_components=None)
    core_pca._fitted_params = {
        "eigenvectors_full": curr,
        "target_k": 3,
        "k_eff": 3,
        "expl_var_ratio_raw": np.array([0.5, 0.3, 0.2]),
    }
    core_pca.align({"eigenvectors_aligned": ref, "k_eff": 3})
    assert np.allclose(core_pca._fitted_params["eigenvectors_aligned"], ref, atol=1e-12)
    assert core_pca.n_components is None

    # PC1-only sign correction must not flip PC2/PC3
    win_df = pd.DataFrame(np.ones((10, 3)), columns=["A", "B", "C"])
    ev = np.array([[-0.8, 0.5, 0.1], [-0.6, 0.5, 0.2], [-0.1, 0.7, 0.3]])
    corrected = CoreR2PCA.correct_pc1_sign(ev.copy(), win_df)
    assert np.all(corrected[:, 0] > 0)
    assert np.allclose(corrected[:, 1:], ev[:, 1:])

    # Learning R2PCA 3-cycle alignment + unequal k_eff < ref_k_eff
    rng = np.random.default_rng(7)
    df_ret = pd.DataFrame(rng.normal(0, 0.01, (45, 3)), columns=["A", "B", "C"])
    lr2 = LearningR2PCA(df_ret, n_components=None, window_size=15)
    aligned_lr2, _, _ = lr2.align_and_correct(curr, df_ret.columns, ref)
    assert np.allclose(aligned_lr2, ref, atol=1e-12)
    assert lr2.n_components is None
    aligned_unequal, _, _ = lr2.align_and_correct(curr[:, :2], df_ret.columns, ref)
    assert aligned_unequal.shape == (3, 3) and np.isnan(aligned_unequal[:, 0]).all()


def test_window_transform_preserves_index_and_slices_multiindex_by_date(panel_ohlcv):
    dates = panel_ohlcv.index.get_level_values(0).unique().sort_values()
    n_tickers = panel_ohlcv.index.get_level_values(1).nunique()

    rt = RollingTransform(base_transform=Log(input_cols=["close"]), window_size=10, show_progress=False)
    out = rt.fit_transform(panel_ohlcv[["close"]])
    assert len(out) == (len(dates) - 10 + 1) * n_tickers
    assert out.index.get_level_values(0).min() == dates[9]
    assert out.loc[dates[15], "log_close"].notna().all()

    et = ExpandingTransform(base_transform=Log(input_cols=["close"]), min_obs=5, show_progress=False)
    out_e = et.fit_transform(panel_ohlcv[["close"]])
    assert len(out_e) == (len(dates) - 5 + 1) * n_tickers
    assert out_e.index.get_level_values(0).min() == dates[4]


# ---------------------------------------------------------------------------
# 2. Data, Features & Transforms (Causality, Isolation & MultiIndex)
# ---------------------------------------------------------------------------


def test_center_and_zscore_do_not_clobber_other_columns_and_fixed_ts_works(panel_ohlcv):
    df = panel_ohlcv.copy()
    df["sector"] = "Crypto"

    # Cross-sectional ZScore must preserve close, ret, and string metadata untouched!
    out_cs = ZScore(input_col="ret", output_col="ret_z", axis="cs").compute(df)
    pd.testing.assert_series_equal(out_cs["close"], df["close"])
    pd.testing.assert_series_equal(out_cs["ret"], df["ret"])
    assert (out_cs["sector"] == "Crypto").all()
    assert out_cs["ret_z"].notna().sum() > 0

    # Time-series fixed window on MultiIndex must align by ticker (not 100% NaN) and stay causal OOS
    dates = df.index.get_level_values(0).unique()
    train = df.loc[df.index.get_level_values(0) < dates[50]]
    test = df.loc[df.index.get_level_values(0) >= dates[50]].copy()
    z_fixed = ZScore(input_col="ret", output_col="ret_z", axis="ts", window_type="fixed").fit(train)
    out_oos1 = z_fixed.transform(test)
    assert out_oos1["ret_z"].notna().all()

    test_perturbed = test.copy()
    test_perturbed.iloc[-1, test_perturbed.columns.get_loc("ret")] = 999.0
    out_oos2 = z_fixed.transform(test_perturbed)
    pd.testing.assert_series_equal(out_oos1["ret_z"].iloc[:-1], out_oos2["ret_z"].iloc[:-1])


def test_causal_fixed_state_across_normalizers_rank_quantize_discretize(panel_ohlcv):
    dates = panel_ohlcv.index.get_level_values(0).unique()
    train = panel_ohlcv.loc[panel_ohlcv.index.get_level_values(0) < dates[45]]
    test = panel_ohlcv.loc[panel_ohlcv.index.get_level_values(0) >= dates[45]]

    transforms = [
        Center(input_col="ret", output_col="out", axis="ts", window_type="fixed"),
        RobustZScore(input_col="ret", output_col="out", axis="ts", window_type="fixed"),
        ModZScore(input_col="ret", output_col="out", axis="ts", window_type="fixed"),
        MinMaxScaler(input_col="close", output_col="out", axis="ts", window_type="fixed", centering=False),
        ATRScaler(input_col="close", output_col="out", window_type="fixed", centering=False),
        Percentile(input_col="ret", output_col="out", axis="ts", window_type="fixed"),
        PowerTransform(input_col="close", output_col="out", axis="ts", window_type="fixed", method="box-cox"),
        PowerTransform(input_col="close", output_col="out", axis="cs", method="box-cox"),
        Rank(input_col="ret", output_col="out", axis="ts", window_type="fixed", percentile=True),
        Quantize(input_col="ret", output_col="out", axis="ts", window_type="fixed", bins=5),
        Discretize(input_col="ret", output_col="out", axis="ts", window_type="fixed", bins=4, method="quantile"),
        StandardDeviation(input_col="ret", output_col="out", axis="ts", window_type="fixed"),
        Skewness(input_col="ret", output_col="out", axis="ts", window_type="fixed"),
        Kurtosis(input_col="ret", output_col="out", axis="ts", window_type="fixed"),
    ]
    for tr in transforms:
        tr.fit(train)
        res1 = tr.transform(test)
        assert res1["out"].notna().sum() > 0, f"{tr.__class__.__name__} produced all NaNs"
        if getattr(tr, "axis", "ts") == "ts" and getattr(tr, "window_type", None) == "fixed":
            test_mod = test.copy()
            col = "close" if "close" in tr.inputs else "ret"
            test_mod.iloc[-1, test_mod.columns.get_loc(col)] = 5000.0
            res2 = tr.transform(test_mod)
            pd.testing.assert_series_equal(res1["out"].iloc[:-6], res2["out"].iloc[:-6])


def test_liquidity_filter_non_mutating_and_atr_custom_cols_and_unbalanced_cumret(panel_ohlcv):
    df_lf = panel_ohlcv.copy(deep=True)
    df_lf["signal"] = 1.0
    orig = df_lf.copy(deep=True)
    lf = LiquidityFilter(price_col="close", volume_col="volume", filter_col="signal", thresh=1e7, window_size=5)
    _ = lf.fit_transform(df_lf)
    pd.testing.assert_frame_equal(df_lf, orig)

    renamed = panel_ohlcv.rename(columns={"high": "H", "low": "L", "close": "C"})
    atr_out = AverageTrueRange(high_col="H", low_col="L", close_col="C", output_col="my_atr", window_size=10).compute(
        renamed
    )
    assert "my_atr" in atr_out.columns and atr_out["my_atr"].notna().sum() > 0

    short_row = pd.DataFrame(
        {"close": [10.0, 11.0]},
        index=pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2022-03-01"), "NEW"), (pd.Timestamp("2022-03-02"), "NEW")],
            names=["date", "ticker"],
        ),
    )
    unbalanced = pd.concat([panel_ohlcv[["close"]], short_row]).sort_index()
    cum = CumulativeReturn(input_col="close", base_index=5, output_col="cum").compute(unbalanced)
    assert cum.loc[pd.IndexSlice[:, "NEW"], "cum"].isna().all()
    assert cum.loc[pd.IndexSlice[:, "BTC"], "cum"].notna().sum() > 0


def test_betas_and_residuals_unbiased_under_asymmetric_nans():
    rng = np.random.default_rng(99)
    dates = pd.date_range("2022-01-01", periods=80, freq="D", name="date")
    mkt = rng.normal(0.001, 0.03, 80)
    mkt[:30] *= 4.0  # high-vol early regime where asset is missing!
    true_alpha, true_beta = 0.002, 1.5
    asset = true_alpha + true_beta * mkt
    asset[:30] = np.nan

    midx = pd.MultiIndex.from_product([dates, ["ASSET"]], names=["date", "ticker"])
    df = pd.DataFrame({"ret": asset, "mkt": mkt}, index=midx)

    out_b = Betas(target_col="ret", feature_col="mkt", window_type="expanding", window_size=10).compute(df)
    assert np.isclose(out_b["beta"].iloc[-1], true_beta, atol=1e-10)

    out_r = Residuals(target_col="ret", feature_col="mkt", window_type="expanding", window_size=10).compute(df)
    assert np.allclose(out_r["residual"].dropna().to_numpy(), 0.0, atol=1e-10)

    out_ir = IdiosyncraticReturns(
        return_col="ret", factor_cols="mkt", incl_alpha=True, window_type="expanding", window_size=10
    ).compute(df)
    assert np.allclose(out_ir["idio_ret"].dropna().to_numpy(), true_alpha, atol=1e-10)


# ---------------------------------------------------------------------------
# 3. Factor Library, Factor Analysis, Targets & Signals
# ---------------------------------------------------------------------------


def test_vol_factors_parkinson_formula_and_non_mutating_sign_flip(panel_ohlcv):
    df = panel_ohlcv[["open", "high", "low", "close"]].copy()
    orig = df.copy(deep=True)

    idx = pd.date_range("2023-01-01", periods=25, freq="D")
    det = pd.DataFrame(
        {
            "open": np.full(25, 100.0),
            "high": np.full(25, 100.0 * np.exp(0.05)),
            "low": np.full(25, 100.0 * np.exp(-0.05)),
            "close": np.full(25, 100.0),
        },
        index=idx,
    )
    pk = Parkinson(window_type="rolling", window_size=10, annualize=False, sign_flip=False).compute(det)
    expected_pk = np.sqrt((0.1**2) / (4.0 * np.log(2.0)))
    assert np.isclose(pk.iloc[-1, -1], expected_pk, rtol=1e-12)

    pk_flip = Parkinson(window_type="rolling", window_size=10, annualize=False, sign_flip=True).compute(df)
    pd.testing.assert_frame_equal(df, orig)
    pd.testing.assert_frame_equal(pk_flip[["open", "high", "low", "close"]], orig)
    assert (pk_flip.iloc[:, -1].dropna() < 0).all()

    gk = GarmanKlass(window_type="ewm", window_size=10).compute(df)
    rs = RogersSatchell(window_type="rolling", window_size=10).compute(df)
    assert gk.iloc[:, -1].notna().sum() > 0 and rs.iloc[:, -1].notna().sum() > 0

    df_ivol = panel_ohlcv[["close"]].copy()
    df_ivol["mkt"] = panel_ohlcv["ret"].groupby(level=0).transform("mean")
    ivol_out = IVol(factor_cols=["mkt"], window_size=15).compute(df_ivol)
    assert ivol_out.iloc[:, -1].notna().sum() > 0


def test_corwin_schultz_adx_triple_ewma_linear_and_idio_deviation(panel_ohlcv):
    idx = pd.date_range("2023-01-01", periods=30, freq="D")
    closes = 100.0 * (1.05 ** np.arange(30))
    cs_df = pd.DataFrame(
        {"open": closes, "high": closes * 1.001, "low": closes * 0.999, "close": closes},
        index=idx,
    )
    hls = HighLowSpreadEstimator(window_size=5).compute(cs_df)
    assert (hls["hl_spread"].dropna() < 0.02).all()

    t = np.arange(40, dtype=float)
    inside = pd.DataFrame(
        {"open": 200.0 + 0 * t, "high": 300.0 - 1.0 * t, "low": 100.0 + 2.0 * t, "close": 200.0 + 0 * t},
        index=pd.date_range("2023-01-01", periods=40, freq="D"),
    )
    adx_out = ADX(window_size=10).compute(inside)
    assert np.allclose(adx_out.iloc[:, -1].dropna().to_numpy(), 0.0, atol=1e-12)

    single_btc = panel_ohlcv.loc[:, "BTC", :][["close"]]
    ted = TripleEWMADifference(short_window_size=4, long_window_size=12).compute(single_btc)
    assert ted.iloc[:, -1].notna().sum() > 0

    line_df = pd.DataFrame(
        {"open": np.sin(np.arange(40)) * 50.0, "close": 100.0 + 2.5 * np.arange(40)},
        index=pd.date_range("2023-01-01", periods=40, freq="D"),
    )
    ld = LinearDeviation(input_col="close", window_size=15, scale=False).compute(line_df)
    assert np.allclose(ld.iloc[:, -1].dropna().to_numpy(), 0.0, atol=1e-8)

    df_id = panel_ohlcv[["ret"]].copy()
    df_id["mkt_ret"] = df_id["ret"].groupby(level=0).transform("mean")
    id_panel = IdiosyncraticDeviation(return_col="ret", mkt_ret_col="mkt_ret", window_size=15).compute(df_id)
    id_btc = IdiosyncraticDeviation(return_col="ret", mkt_ret_col="mkt_ret", window_size=15).compute(
        df_id.loc[:, "BTC", :]
    )
    pd.testing.assert_series_equal(
        id_panel.loc[:, "BTC", :].iloc[:, -1],
        id_btc.iloc[:, -1],
        check_names=False,
    )


def test_trend_facade_scale_and_remaining_library_factors(panel_ohlcv):
    tr_panel = Trend(scale=True, window_size=15).compute(panel_ohlcv[["open", "high", "low", "close"]])
    assert tr_panel.iloc[:, -1].notna().sum() > 0

    btc = panel_ohlcv.loc[:, "BTC", :][["open", "high", "low", "close"]].copy()
    tr_single = Trend(scale=True, window_size=15).compute(btc)
    assert tr_single.iloc[:, -1].notna().sum() > 0

    st = Stochastic(stochastic="all", window_size=10).compute(btc)
    assert st.iloc[:, -1].notna().sum() > 0

    btc["px"] = btc["close"]
    for fac in [
        EWMA(input_col="px", window_size=10),
        Divergence(input_col="px", window_size=10),
        RSI(input_col="px", window_size=10),
        TimeTrend(target_col="px", window_size=15),
        PriceAcceleration(target_col="px", window_size=15),
        MWDifference(short_window_size=5, long_window_size=20),
        Energy(window_size=15, mass_method="vol"),
    ]:
        res = fac.compute(btc)
        assert res.iloc[:, -1].notna().sum() > 0, f"{fac.__class__.__name__} failed"

    df_sk = panel_ohlcv[["ret", "close", "volume", "mkt_cap", "funding_rate"]].copy()
    df_sk["tag"] = "spot"
    df_sk.iloc[3, df_sk.columns.get_loc("ret")] = np.nan
    for sk_fac in [Max(window_size=10, n_top=3), Min(window_size=10, n_top=3), MaxMin(window_size=10, n_top=3)]:
        sk_res = sk_fac.compute(df_sk)
        assert sk_res.iloc[:, -1].notna().sum() > 0

    sz = Size(size_col="mkt_cap", log=True, smooth=True, window_size=5).compute(df_sk)
    assert sz.iloc[:, -1].notna().sum() > 0

    nv = LiquidityNotionalValue(window_size=10, smooth=True, output_col="my_nv").compute(df_sk)
    am = Amihud(window_size=10, smooth=True, output_col="my_amihud").compute(df_sk)
    assert "my_nv" in nv.columns and "my_amihud" in am.columns

    df_sk["mkt_ret"] = df_sk["ret"].groupby(level=0).transform("mean")
    bt = Beta(return_col="ret", mkt_ret_col="mkt_ret", window_type="ewm", window_size=15).compute(df_sk)
    assert bt.iloc[:, -1].notna().sum() > 0

    df_carry = panel_ohlcv[["close", "funding_rate"]].copy()
    df_carry["staking_yield"] = 0.05
    c_yield = Carry(method="carry", rate_col="staking_yield", sign_flip=False).compute(df_carry)
    assert (c_yield.iloc[:, -1].dropna() > 0).all()


def test_factor_analysis_module_end_to_end(panel_ohlcv):
    fac = panel_ohlcv["ret"].groupby(level=1).shift(1)
    fwd = panel_ohlcv["ret"]
    ic = compute_ic(fac, fwd, method="spearman")
    summary = ic_summary(ic)
    assert "mean_ic" in summary and len(ic.dropna()) > 10

    q_ret = compute_quantile_returns(fac, fwd, quantiles=3)
    spread = quantile_spread(q_ret)
    ac = factor_autocorrelation(fac, lag=1)
    to = quantile_turnover(fac, quantiles=3)
    tear = create_factor_tear_sheet(fac, fwd, quantiles=3)
    assert q_ret.shape[1] == 3 and len(spread["spread_series"]) == len(q_ret)
    assert len(ac.dropna()) > 10 and len(to.dropna()) > 0
    assert set(tear.keys()) >= {"ic_summary", "quantile_returns"}


def test_return_estimators_idempotency_and_signal_classes(panel_ohlcv):
    rets = panel_ohlcv["ret"].unstack("ticker")
    re_est = ReturnEstimators(rets, risk_free_rate=0.04, as_excess_returns=True, window_size=15, method="rolling_sharpe")
    r1 = re_est.compute_expected_returns().copy()
    r2 = re_est.compute_expected_returns().copy()
    pd.testing.assert_series_equal(r1, r2)

    neg_df = pd.DataFrame({"A": np.full(20, -0.01)}, index=pd.date_range("2023-01-01", periods=20, freq="D"))
    s_neg = ReturnEstimators(neg_df, window_size=10, method="rolling_sortino").compute_expected_returns()
    assert np.isclose(s_neg["A"], -1.0, atol=1e-12)

    ranked = Rank(input_col="ret", output_col="rank", axis="cs").compute(panel_ohlcv[["ret"]])
    drs_cs = DiscreteRankSignal(input_col="rank", n_assets=2, axis="cs").compute(ranked)
    first_day = drs_cs.loc[panel_ohlcv.index.get_level_values(0).unique()[0], "signal"]
    assert int((first_day == 1.0).sum()) == 2 and int((first_day == -1.0).sum()) == 2

    ranked_ts = Rank(input_col="ret", output_col="rank", axis="ts", window_type="rolling", window_size=10).compute(
        panel_ohlcv[["ret"]]
    )
    drs_ts = DiscreteRankSignal(input_col="rank", n_assets=2, axis="ts", window_size=10).compute(ranked_ts)
    assert drs_ts["signal"].notna().sum() > 0

    tie_df = pd.DataFrame(
        {"quantile": [1.0, 1.0, np.nan], "zscore": [2.0, -2.0, np.nan]},
        index=pd.MultiIndex.from_tuples(
            [
                (pd.Timestamp("2023-01-01"), "A"),
                (pd.Timestamp("2023-01-01"), "B"),
                (pd.Timestamp("2023-01-01"), "C"),
            ],
            names=["date", "ticker"],
        ),
    )
    dqs = DiscreteQuantileSignal(input_col="quantile", axis="cs").compute(tie_df)
    assert (dqs["signal"].iloc[:2] == 0.0).all() and np.isnan(dqs["signal"].iloc[2])
    dzs = DiscreteZScoreSignal(input_col="zscore").compute(tie_df)
    assert np.isnan(dzs["signal"].iloc[2])

    sg = SignalGenerator(signal_type="score", input_col="ret").fit(panel_ohlcv[["ret"]])
    assert sg.inputs == ["ret"]
    sig_obj = Signal(panel_ohlcv[["ret"]], returns=panel_ohlcv["ret"], strategy="cross_sectional", window_size=20)
    sigs = sig_obj.compute_signals()
    assert sigs.shape[0] == panel_ohlcv.shape[0]


# ---------------------------------------------------------------------------
# 4. Learning & SOTA Research
# ---------------------------------------------------------------------------


def test_supervised_learning_multiindex_causality_and_zero_lags():
    assert SubpkgRegression is Regression and SubpkgClassification is Classification

    dates = pd.date_range("2023-01-01", periods=25, freq="D", name="date")
    midx = pd.MultiIndex.from_product([dates, ["AAA", "BBB"]], names=["date", "ticker"])
    feat = np.tile(np.linspace(-1.0, 1.0, 25)[:, None], (1, 2)).ravel()
    # Ticker AAA always in [-10, 10], Ticker BBB always in [990, 1010]
    targ = np.where(midx.get_level_values(1) == "AAA", 10.0 * feat, 1000.0 + 10.0 * feat)
    X_df = pd.DataFrame({"f1": feat}, index=midx)
    y_s = pd.Series(targ, index=midx, name="y")

    reg = Regression(target=y_s, features=X_df, method="ridge", target_lookahead=1, feature_lags=0, oos=True)
    aaa_y = reg.target_fcst.xs("AAA", level=1).dropna()
    # Forward target for AAA must NEVER leak BBB's ~1000 values!
    assert (aaa_y.abs() <= 15.0).all()

    preds = reg.rolling_predict(window_size=10)
    assert preds.notna().sum().sum() > 0


def test_sklearn_wrapper_live_unlabeled_nan_and_3class_proba():
    rng = np.random.default_rng(42)
    idx = pd.date_range("2023-01-01", periods=80, freq="D")
    f1 = rng.normal(0.0, 1.0, 80)
    f1[:5] = np.nan
    labels = np.where(f1 > 0.4, 1.0, np.where(f1 < -0.4, -1.0, 0.0))
    labels[:5] = np.nan
    train_df = pd.DataFrame({"f1": f1, "tb_label": labels}, index=idx)

    clf = SKLearnWrapper(
        model=LogisticRegression(),
        feature_cols=["f1"],
        target_col="tb_label",
        output_col="ml_sig",
        prediction_method="predict_proba",
    )
    assert clf.inputs == ["f1"]
    clf.fit(train_df)

    # Live unlabeled DataFrame (no 'tb_label' column!) + leading NaN row
    live_df = pd.DataFrame({"f1": [np.nan, -2.5, 2.5]}, index=pd.date_range("2023-04-01", periods=3, freq="D"))
    pred_df = clf.transform(live_df)
    assert np.isnan(pred_df["ml_sig"].iloc[0])
    assert pred_df["ml_sig"].iloc[1] < -0.3 and pred_df["ml_sig"].iloc[2] > 0.3


def test_time_series_analysis_ppca_feature_selection_grid_search_and_c4(panel_ohlcv):
    btc = panel_ohlcv.loc[:, "BTC", :][["close", "open"]].copy()
    tsa = TimeSeriesAnalysis(btc, log=True, diff=True, trend="c", n_lags=1, window_size=20)
    r_ols1 = tsa.ols()
    r_ols2 = tsa.ols()
    pd.testing.assert_series_equal(r_ols1, r_ols2) if isinstance(r_ols1, pd.Series) else pd.testing.assert_frame_equal(
        r_ols1, r_ols2
    )
    r_roll = tsa.rolling_ols()
    assert r_roll["y_hat"].iloc[:5].isna().all() and np.isfinite(r_roll["y_hat"].iloc[-1])

    ew_res = expanding_window(np.mean, pd.Series(np.arange(15, dtype=float)), min_obs=3, unused_kw=123)
    assert len(ew_res) == 13

    ret_mat = panel_ohlcv["ret"].unstack("ticker").dropna()
    ppca = PPCA(ret_mat, n_components=1)
    pcs1 = ppca.get_pcs().copy()
    pcs2 = ppca.get_pcs().copy()
    pd.testing.assert_frame_equal(pcs1, pcs2)
    evr = ppca.get_expl_var_ratio()
    assert len(evr) == 1 and np.isfinite(evr[0])

    pca_w = PCAWrapper(ret_mat.to_numpy(), n_components=3)
    pcs_w = pca_w.get_pcs()
    assert pcs_w.shape == (len(ret_mat), 3)

    X_fs = panel_ohlcv[["open", "high", "low", "volume"]].groupby(level=1).pct_change().dropna()
    y_fs = panel_ohlcv["ret"].reindex(X_fs.index)
    fs = FeatureSelection(target=y_fs, features=X_fs, n_feat=2)
    imp_kt = fs.kendall_tau()
    imp_cv = fs.cramer_v()
    imp_c2 = fs.chi2()
    assert imp_kt.shape[0] == 2 and len(fs.ranked_features_list) == 4 and imp_cv.shape[0] == 2 and imp_c2.shape[0] == 2

    btc_ohlc = panel_ohlcv.loc[:, "BTC", :][["open", "high", "low", "close"]].copy()
    btc_ret = panel_ohlcv.loc[:, "BTC", :]["ret"]
    gs_df = factor_param_grid_search(
        btc_ohlc,
        btc_ret,
        feature=EWMA,
        algo="compute",
        feat_args={"window_size": [5, 10]},
        algo_args={},
        factor_args={"strategy": "time_series", "window_size": 15},
        ret_args={},
        metric="sharpe_ratio",
        n_jobs=1,
    )
    assert len(gs_df) == 2 and "sharpe_ratio" in gs_df.columns
    strat_gs = strategy_param_grid_search(
        btc_ohlc[["close"]].pct_change(),
        btc_ret,
        factor_args={"strategy": ["time_series"], "window_size": [15, 20]},
        ret_args={},
        metric="sharpe_ratio",
        n_jobs=1,
    )
    assert len(strat_gs) == 2
    plot_params = ["window_size", "strategy"]
    param_heatmap(strat_gs, metric="sharpe_ratio", fixed_params={}, plot_params=plot_params)
    assert plot_params == ["window_size", "strategy"]
    plt.close("all")

    c4_out = CryptoC4FactorSuite.compute(panel_ohlcv)
    last_dt = c4_out.index.get_level_values(0).unique()[-1]
    sub = c4_out.loc[last_dt]
    corr_carry_funding = sub["ccarry_adaptive"].corr(panel_ohlcv.loc[last_dt, "funding_rate"])
    assert corr_carry_funding < 0.0


# ---------------------------------------------------------------------------
# 5. Risk, Portfolio Optimization, FMP, MarketReturns, Execution & Backtesting
# ---------------------------------------------------------------------------


def test_pairwise_nan_covariance_is_psd():
    df = pd.DataFrame(
        {
            "A": [1.0, -1.0, 1.0, -1.0, np.nan, np.nan],
            "B": [1.0, -1.0, np.nan, np.nan, 1.0, -1.0],
            "C": [np.nan, np.nan, -1.0, 1.0, 1.0, -1.0],
        }
    )
    cov = RiskMetrics.covariance(df)
    scov = RiskMetrics.semi_covariance(df)
    assert np.linalg.eigvalsh(cov.to_numpy()).min() >= -1e-10
    assert np.linalg.eigvalsh(scov.to_numpy()).min() >= -1e-10


def test_optimizers_signals_none_vol_target_leverage_nco_bounds_and_herc(panel_ohlcv):
    rets = panel_ohlcv["ret"].unstack("ticker").dropna()

    for opt in [
        EqualWeighted(),
        InverseVolatility(),
        SignalWeighted(),
        MeanVarianceOptimizer(fully_invested=True),
    ]:
        w = opt.fit(rets).transform()
        assert np.all(np.isfinite(w.to_numpy()))
        assert np.isclose(w.abs().sum(), 1.0, atol=1e-5)

    w_l1 = InverseVolatility(vol_target=0.15, leverage=1.0, ann_factor=365).fit(rets).transform()
    w_l2 = InverseVolatility(vol_target=0.15, leverage=2.0, ann_factor=365).fit(rets).transform()
    assert np.allclose(w_l2.to_numpy(), 2.0 * w_l1.to_numpy(), rtol=1e-10)

    gmv = MinVolOptimizer(min_weight=-0.5, max_weight=0.8, budget=1.0).fit(rets)
    w_gmv = gmv.transform()
    assert np.isclose(w_gmv.sum(), 1.0, atol=1e-5)

    nco = NCO(min_weight=0.05, max_weight=0.25, max_clusters=3).fit(rets)
    w_nco = nco.transform()
    assert (w_nco <= 0.25 + 1e-6).all() and (w_nco >= 0.05 - 1e-6).all()
    assert np.isclose(w_nco.sum(), 1.0, atol=1e-6)

    for lk in ["centroid", "median"]:
        w_herc = HERC(linkage_method=lk).fit(rets).transform()
        assert np.isclose(w_herc.sum(), 1.0, atol=1e-6) and (w_herc >= 0.0).all()


def test_fmp_exact_dollar_neutral_and_market_returns_all_nan(panel_ohlcv):
    rets = panel_ohlcv["ret"].unstack("ticker").dropna()
    facs = pd.DataFrame(
        {"F1": rets.mean(axis=1), "F2": rets["BTC"] - rets["ETH"]},
        index=rets.index,
    )
    for method in ["ols-csr", "wls-csr", "ml"]:
        fmp = FMP(rets, facs, method=method, normalize_weights="dollar_neutral")
        W = fmp.get_portfolio_weights()
        _, B, _ = fmp._estimate_exposures(rets, facs)
        assert np.allclose(W.sum(axis=0).to_numpy(), 0.0, atol=1e-8)
        assert np.allclose(B.T @ W.to_numpy(), np.eye(2), atol=1e-7)

    df_mr = panel_ohlcv[["ret"]].copy()
    first_dt = df_mr.index.get_level_values(0).unique()[0]
    df_mr.loc[first_dt, "ret"] = np.nan
    mr = EqualWeightedMarketReturn(return_col="ret", output_col="weighted_return").fit_transform(df_mr)
    assert mr.loc[first_dt, "weighted_return"].isna().all()
    assert mr.loc[df_mr.index.get_level_values(0).unique()[1], "weighted_return"].notna().all()


def test_rebalancer_aliases_and_backtest_engine_causality_funding_and_weights(panel_ohlcv):
    b_dates = pd.bdate_range("2023-01-02", periods=65)  # Jan 1 2023 is Sunday -> Jan 2 is first trading day of month

    class _Cfg:
        def __init__(self, freq):
            self.rebal_freq = freq
            self.optimizer = EqualWeighted()

    for alias in ["d", "w", "weekly", "m", "monthly", "month_start", "month_end", "15th", "quarter_end", "monday"]:
        reb = Rebalancer(_Cfg(alias))
        hits = [d for d in b_dates[1:] if reb.is_rebalance_day(d, b_dates)]
        assert len(hits) >= 1, f"Rebalancer({alias!r}) never triggered!"

    with pytest.raises(ValueError):
        Rebalancer(_Cfg("not_a_valid_frequency")).is_rebalance_day(b_dates[2], b_dates)

    pipe = Pipeline(
        [
            ("z", ZScore(input_col="ret", output_col="z", axis="ts", window_type="fixed")),
            ("sig", ScoreSignal(input_col="z", output_col="signal")),
        ]
    )
    strat = Strategy(
        name="AuditWeekly",
        data_pipeline=pipe,
        optimizer=SignalWeighted(window_size=20),
        cost_model=[FixedCommissionModel(0.0005), FundingCostModel(rates=0.10 / 365.0, mode="short_borrow")],
        rebal_freq="w",
    )
    bt_data = panel_ohlcv.drop(columns=["funding_rate"])
    res = BacktestEngine(strat, bt_data, initial_capital=100_000.0).run_backtest()
    assert "target_weights" in res and "weights" in res
    assert res["target_weights"].abs().sum(axis=1).max() > 0.5
    asset_rets = bt_data["ret"].unstack("ticker").reindex(res["target_weights"].index).fillna(0.0)
    expected_price_ret = (res["target_weights"] * asset_rets).sum(axis=1)
    short_gross = (-res["target_weights"]).clip(lower=0.0).sum(axis=1)
    expected_fund_ret = -(short_gross * (0.10 / 365.0))
    pd.testing.assert_series_equal(res["gross_returns"], expected_price_ret + expected_fund_ret, check_names=False)
    assert (res["funding_pnl"] < 0.0).sum() > 15  # accrues on non-rebalance holding days too!


# ---------------------------------------------------------------------------
# 6. Analytics, Attribution & Headless Visualization
# ---------------------------------------------------------------------------


def test_metrics_unbiased_capm_alpha_with_nonzero_rf():
    rng = np.random.default_rng(2026)
    idx = pd.date_range("2022-01-01", periods=365, freq="D")
    rf_daily = (1.05 ** (1.0 / 365.0)) - 1.0
    mkt_excess = rng.normal(0.0003, 0.015, 365)
    mkt_raw = rf_daily + mkt_excess
    port_raw = rf_daily + 1.2 * mkt_excess

    m = Metrics(
        returns=pd.Series(port_raw, index=idx, name="port"),
        risk_free_rate=0.05,
        factor_returns=pd.Series(mkt_raw, index=idx, name="mkt"),
        ret_type="simple",
        as_excess_returns=True,
        ann_factor=365,
    )
    alpha_out = m.alpha()
    alpha_val = float(alpha_out.iloc[0, 0] if isinstance(alpha_out, pd.DataFrame) else alpha_out.iloc[0])
    assert abs(alpha_val) < 1e-10


def test_performance_series_rolling_delegation_and_attribution(panel_ohlcv):
    rets = panel_ohlcv["ret"].unstack("ticker").dropna()
    btc_s = rets["BTC"]

    perf_s = Performance(btc_s, risk_free_rate=0.02)
    tbl_s = perf_s.get_table()
    assert isinstance(tbl_s, pd.DataFrame) and "Sharpe ratio" in tbl_s.columns
    sr_out = perf_s.sharpe_ratio()
    sr_val = float(sr_out.iloc[0, 0] if isinstance(sr_out, pd.DataFrame) else sr_out.iloc[0])
    assert np.isfinite(sr_val)

    perf_roll = Performance(rets[["BTC", "ETH"]], window_type="rolling", window_size=25)
    tbl_roll = perf_roll.get_table()
    assert isinstance(tbl_roll.index, pd.MultiIndex) and len(tbl_roll) > 0

    facs = rets[["SOL", "ADA"]]
    fm = FactorModel(rets[["BTC"]], facs, strategy="ts", normalize=True, orthogonalize=True)
    assert fm.pooled_regression(multivariate=False) is not None

    perf_attr = Performance(rets[["BTC"]], factor_returns=facs)
    exp = perf_attr.compute_factor_exposure()
    attr = perf_attr.risk_return_attribution()
    assert "alpha" in exp.columns and "ret_total_explained" in attr.columns and "risk_ann_vol" in attr.columns


def test_headless_visualization_functions(panel_ohlcv):
    rets = panel_ohlcv["ret"].unstack("ticker").dropna()
    cum = (1.0 + rets[["BTC", "ETH"]]).cumprod()

    plot_series(cum, title=None, title_font="DejaVu Sans", add_logo=True)
    plot_bar(rets.mean().to_frame("mean_ret"), axis="vertical", title=None, add_logo=True)
    unnamed_tbl = pd.DataFrame({"Sharpe": [1.25, 0.95], "Sortino": [1.80, 1.30]})
    plot_table(unnamed_tbl, title=None, add_logo=True)
    plot_scatter(rets[["BTC", "ETH"]], x="BTC", y="ETH", fit=True, title=None, add_logo=True)
    plot_heatmap(rets.corr(), title=None, subtitle=None, add_logo=True)

    # Verify monthly_returns_heatmap compounds simple returns: two +10% days -> +21.0%, NOT ln(1.1)*2*100 = 19.06%
    two_days = pd.Series([0.10, 0.10], index=pd.to_datetime(["2023-05-01", "2023-05-02"]), name="strat")
    monthly_returns_heatmap(two_days, ret_type="simple", logo=True)
    ax = plt.gca()
    texts = [t.get_text() for t in ax.texts if t.get_text()]
    assert any("21" in txt for txt in texts)
    plt.close("all")


def test_multi_agent_wave1_wave2_regressions(panel_ohlcv):
    from factorlab.features.transforms.normalization import RobustZScore
    from factorlab.learning.supervised_learning import Forecast
    from factorlab.signals.continuous import RankSignal
    from factorlab.signals.signal import Signal

    # Agent 1: unseen OOS IPO ticker must return NaN (never leak future OOS distribution) and leak 0 temp cols
    dts = panel_ohlcv.index.get_level_values(0).unique().sort_values()
    train_df = panel_ohlcv.loc[panel_ohlcv.index.get_level_values(1).isin(["BTC", "ETH"]) & (panel_ohlcv.index.get_level_values(0) < dts[40])]
    rz = RobustZScore(input_col="ret", output_col="rz", axis="ts", window_type="fixed").fit(train_df)
    oos_df = panel_ohlcv.loc[panel_ohlcv.index.get_level_values(0) >= dts[40]]
    out_oos = rz.transform(oos_df)
    assert set(out_oos.columns) == set(oos_df.columns) | {"rz"}
    assert out_oos.xs("SOL", level=1)["rz"].isna().all()

    # Agent 2: Signal(strategy='dual') genuinely combines TS & CS, RankSignal(axis='ts') 1-bar OOS is causal, and Forecast predicts live tail
    sig_dual = Signal(panel_ohlcv[["ret"]].copy(), strategy="dual", window_size=10).compute_dual_signals()
    sig_ts = Signal(panel_ohlcv[["ret"]].copy(), strategy="time_series", window_size=10).compute_signals()
    assert not np.allclose(sig_dual["ret"].dropna().to_numpy(), sig_ts["ret"].dropna().to_numpy())

    btc_df = panel_ohlcv.xs("BTC", level=1)[["close", "ret"]].copy()
    btc_df["rk"] = np.arange(1.0, len(btc_df) + 1.0)
    rs = RankSignal(input_col="rk", output_col="rsig", axis="ts").fit(btc_df.iloc[:30])
    assert rs.transform(btc_df.iloc[[30]])["rsig"].notna().all()

    fc = Forecast(btc_df["ret"], btc_df[["close"]], method="ols", target_lookahead=2, feature_lags=1, window_type="rolling", window_size=15).predict()
    assert btc_df.index[-1] in fc.index


def test_multi_agent_wave3_wave4_regressions():
    from factorlab.data.universe.filters import LiquidityFilter
    from factorlab.portfolio.construction.weights import Weights
    from factorlab.portfolio.market_returns import MarketReturns
    from factorlab.portfolio.optimization.risk_parity import RiskParity

    # Agent 3: box constraints hold under signal tilting & Weights -> MarketReturns uses causal t-1 market caps
    rng = np.random.default_rng(999)
    rets = pd.DataFrame(rng.normal(0.0, 0.015, (80, 5)), index=pd.date_range("2024-01-01", periods=80), columns=[f"A{i}" for i in range(5)])
    rp = RiskParity(min_weight=0.05, max_weight=0.40).fit(rets)
    w_rp = rp.transform(pd.Series([1.0, 0.05, 0.05, 0.05, 0.05], index=rets.columns))
    assert (w_rp >= 0.05 - 1e-5).all() and (w_rp <= 0.40 + 1e-5).all() and np.isclose(w_rp.sum(), 1.0)

    cap_idx = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2025-01-01"), "A"), (pd.Timestamp("2025-01-01"), "B"), (pd.Timestamp("2025-01-02"), "A"), (pd.Timestamp("2025-01-02"), "B")],
        names=["date", "ticker"],
    )
    cap_df = pd.DataFrame({"ret": [0.0, 0.0, 1.0, -0.5], "mkt_cap": [100.0, 100.0, 200.0, 50.0]}, index=cap_idx)
    cap_out = Pipeline([("w", Weights(metric_col="mkt_cap")), ("m", MarketReturns(method="generic_weighted"))]).fit_transform(cap_df)
    assert np.isclose(float(cap_out.loc[(pd.Timestamp("2025-01-02"), "A"), "market"]), 0.25)

    # Agent 4: zero-volume halted asset decays below LiquidityFilter threshold & Metrics handles >100% wipeout and non-excess rf
    dts = pd.date_range("2024-01-01", periods=20, freq="D", name="date")
    halted = pd.DataFrame({"close": 100.0, "volume": [20_000.0] + [0.0] * 19, "signal": 1.0}, index=pd.MultiIndex.from_product([dts, ["HALT"]], names=["date", "ticker"]))
    lf_out = LiquidityFilter(window_type="ewm", window_size=5, thresh=1e6).fit_transform(halted)
    assert lf_out["signal"].iloc[-5:].isna().all()

    wipe_s = pd.Series([0.10, -1.25, -4.0, 0.0], index=pd.date_range("2024-01-01", periods=4, freq="D"))
    m_wipe = Metrics(wipe_s, ret_type="simple")
    assert m_wipe.ann_factor == 365
    assert np.isclose(float(m_wipe.annualized_return().iloc[0]), -1.0)

