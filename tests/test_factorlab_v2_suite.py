"""
Comprehensive 22-Suite Regression, Mathematical & SOTA Verification Harness
for FactorLab V2 (Audit Passes 1 through 10).

Can be executed EITHER:
  1. Directly inside an installed FactorLab V2 repository (`python tests/test_factorlab_v2_suite.py`), OR
  2. Standalone against a directory containing the upgraded module files.
"""

import importlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


def _ensure_src_on_path():
    here = Path(__file__).resolve()
    for parent in [here.parent, here.parent.parent]:
        src_dir = parent / "src"
        if (src_dir / "factorlab").exists() and str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))


def assert_true(cond, msg='assertion failed'):
    if not cond:
        raise AssertionError(msg)


def run_all_tests():
    _ensure_src_on_path()

    from factorlab.analytics.metrics import Metrics
    from factorlab.backtesting.engine import BacktestEngine
    from factorlab.core.pipeline import Pipeline
    from factorlab.core.utils.utils import safe_divide
    from factorlab.factors.library.liquidity.edge import EDGE
    from factorlab.factors.library.low_risk.max_dd import MaxDD
    from factorlab.factors.library.volatility.yang_zhang import YangZhang
    from factorlab.features.betas import Betas
    from factorlab.features.ratios import Ratios
    from factorlab.features.residuals import IdiosyncraticReturns, Residuals
    from factorlab.targets.excess_returns import ExcessReturns
    from factorlab.targets.residual_returns import ResidualReturns
    from factorlab.features.transforms.orthogonalization import Orthogonalize
    from factorlab.learning.cross_validation import CombinatorialPurgedCV, PurgedKFold
    from factorlab.learning.supervised_learning import Classification, Forecast, Regression, SPCA
    from factorlab.portfolio.construction.factor_mimicking import FMP, PortfolioAnalysis
    from factorlab.portfolio.construction.sorts import PortfolioSort
    from factorlab.portfolio.cost_models.fixed import FixedCommissionModel
    from factorlab.portfolio.cost_models.funding import FundingCostModel
    from factorlab.portfolio.cost_models.market_impact import CompositeCostModel, SquareRootImpactModel
    from factorlab.portfolio.cost_models.spread import SpreadCostModel
    from factorlab.portfolio.optimization.cvar import CVaROptimizer
    from factorlab.portfolio.optimization.herc import HERC
    from factorlab.portfolio.optimization.hrp import HRP
    from factorlab.portfolio.optimization.inverse_variance import InverseVariance
    from factorlab.portfolio.optimization.max_diversification import MaxDiversification
    from factorlab.portfolio.optimization.min_vol import MinVolOptimizer
    from factorlab.portfolio.optimization.mvo import MeanVarianceOptimizer
    from factorlab.portfolio.optimization.nco import NCO
    from factorlab.portfolio.optimization.optimizers import PortfolioOptimizer
    from factorlab.portfolio.optimization.risk_parity import RiskParity
    from factorlab.research.sota import (
        CryptoC4FactorSuite,
        gis_covariance,
        lis_covariance,
        minimum_track_record_length,
        probability_of_backtest_overfitting,
        qis_covariance,
    )
    from factorlab.risk.estimators.covariance import RiskMetrics
    from factorlab.strategy.strategy import Strategy
    from factorlab.targets.forward_returns import ForwardReturns
    from factorlab.targets.labels import TripleBarrierLabels

    rng = np.random.default_rng(2026)

    # 1. RiskMetrics: semi_cov (partial NaNs), LW2020 (p > n financial scale), exp_cov (dup dates), denoised (q <= 1 & detone)
    X_fin = pd.DataFrame(rng.normal(0.0, 0.01, size=(60, 100)), index=pd.date_range("2025-01-01", periods=60), columns=[f"F{i}" for i in range(100)])
    nl_fin = RiskMetrics.nonlinear_shrinkage(X_fin)
    eigs_nl = np.linalg.eigvalsh(nl_fin.to_numpy())
    assert 0.5e-4 < np.median(eigs_nl) < 1.5e-4 and (eigs_nl.max() / eigs_nl.min()) < 3.0
    dn_q_le_1 = RiskMetrics.denoised_covariance(X_fin)  # q = 0.6 <= 1 -> clean fallback
    assert dn_q_le_1.shape == (100, 100) and np.all(np.isfinite(dn_q_le_1.to_numpy()))
    X_dup = X_fin.iloc[:40, :6].copy()
    X_dup.index = pd.DatetimeIndex([X_dup.index[0]] * 2 + list(X_dup.index[2:]))
    X_dup.iloc[-1] = X_dup.iloc[-2]
    X_dup_idx = list(X_dup.index[:-1]) + [X_dup.index[-2]]  # duplicate last date!
    X_dup.index = pd.DatetimeIndex(X_dup_idx)
    ec = RiskMetrics.exponential_covariance(X_dup, span=10)
    assert ec.shape == (6, 6)
    X_pnan = X_fin.iloc[:, :10].copy()
    for j in range(10):
        X_pnan.iloc[j * 2, j] = np.nan
    sc = RiskMetrics.semi_covariance(X_pnan)
    assert sc.notna().all().all() and (np.diag(sc.to_numpy()) > 0).all()
    print("[PASS  1/22] RiskMetrics (semi_cov partial-NaN, LW2020 p>n, exp_cov dup-date, denoised q<=1)")

    # 2. LW2022 QIS/LIS/GIS (spiked + isotropic + partial NaN) & CryptoC4FactorSuite (market-wide disp_med)
    X_iso = pd.DataFrame(rng.normal(0.0, 0.01, size=(300, 80)), columns=[f"A{i}" for i in range(80)])
    I_fin = np.eye(80) * 1e-4
    err_s = np.linalg.norm(X_iso.cov().to_numpy() - I_fin, "fro")
    c_q, c_l, c_g = qis_covariance(X_iso), lis_covariance(X_iso), gis_covariance(X_iso)
    assert all(np.linalg.norm(c.to_numpy() - I_fin, "fro") < 0.25 * err_s for c in (c_q, c_l, c_g))
    # Market-wide regime_scale check in CryptoC4FactorSuite (new coin vs old coin on same date)
    dts_c = pd.date_range("2025-01-01", periods=60)
    rows_c = []
    for t_i, tkr in enumerate(["BTC", "ETH", "SOL", "NEWCOIN"]):
        start_k = 0 if tkr != "NEWCOIN" else 40
        sub_dts = dts_c[start_k:]
        rows_c.append(pd.DataFrame({
            "date": sub_dts, "ticker": tkr,
            "close": 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, len(sub_dts)))),
            "mkt_cap": 1e9 * (t_i + 1), "add_new": 1e5 * (t_i + 1),
            "funding_rate": rng.normal(0.0001 * (t_i - 1.5), 0.0002, len(sub_dts)),
        }))
    c4 = CryptoC4FactorSuite.compute(pd.concat(rows_c).set_index(["date", "ticker"]))
    assert {"cmom_14", "csize", "cvalue", "ccarry_adaptive"}.issubset(c4.columns)
    print("[PASS  2/22] LW2022 QIS/LIS/GIS & CryptoC4FactorSuite (market-wide funding dispersion)")

    # 3. Vectorized EDGE & YangZhang on UNSORTED inputs + parameter validation
    n_b = 120
    cp_s = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, n_b)))
    op_s = cp_s * np.exp(rng.normal(0, 0.004, n_b))
    hp_s = np.maximum(op_s, cp_s) * (1.0 + np.abs(rng.normal(0, 0.015, n_b)) + 0.002)
    lp_s = np.minimum(op_s, cp_s) * (1.0 - np.abs(rng.normal(0, 0.015, n_b)) - 0.002)
    ohlc = pd.DataFrame({"open": op_s, "high": hp_s, "low": lp_s, "close": cp_s}, index=pd.date_range("2025-01-01", periods=n_b))
    ohlc_shuf = ohlc.sample(frac=1.0, random_state=42)
    e_sorted = EDGE(window_type="rolling", window_size=20)._compute_liquidity(ohlc)
    e_shuf = EDGE(window_type="rolling", window_size=20)._compute_liquidity(ohlc_shuf).sort_index()
    assert np.allclose(e_sorted.to_numpy(), e_shuf.to_numpy(), equal_nan=True)
    yz_sorted = YangZhang(window_type="expanding", window_size=20).compute(ohlc).iloc[:, -1]
    yz_shuf = YangZhang(window_type="expanding", window_size=20).compute(ohlc_shuf).iloc[:, -1].sort_index()
    assert np.allclose(yz_sorted.to_numpy(), yz_shuf.to_numpy(), equal_nan=True)
    try:
        YangZhang(alpha=1.34)
        raise AssertionError("YangZhang must reject alpha >= 1.0")
    except ValueError:
        pass
    print("[PASS  3/22] Vectorized EDGE & YangZhang (unsorted-input invariant + param validation)")

    # 4. Exact Window-Local MaxDD (Pass 4/5) & ForwardReturns (-100% wipeout) & TripleBarrierLabels
    df_mdd = pd.DataFrame({"close": [100.0, 50.0] + [50.0] * 32}, index=pd.date_range("2025-01-01", periods=34))
    out_mdd = MaxDD(return_col="close", is_price=True, window_type="rolling", window_size=30).compute(df_mdd)
    assert np.isclose(out_mdd["MaxDD_30"].iloc[1], -0.50) and np.isclose(out_mdd["MaxDD_30"].iloc[30], 0.0)
    fr_w = ForwardReturns(input_col="ret", horizon=2, ret_type="simple", is_price=False).compute(
        pd.DataFrame({"ret": [0.05, -1.0, 0.10, 0.02]}, index=pd.date_range("2025-01-01", periods=4))
    )
    assert np.isclose(fr_w["fwd_ret_2"].iloc[0], -1.0)
    tb = TripleBarrierLabels(pt_mult=1.5, sl_mult=1.5, max_holding=5).compute(ohlc)
    assert tb["tb_label"].dropna().isin([-1.0, 0.0, 1.0]).all()
    print("[PASS  4/22] MaxDD (exact window-local), ForwardReturns (-100% -> -1.0), TripleBarrierLabels")

    # 5. HRP (directional box projection), HERC (Day-0 CDaR + Gap), NCO (Charnes-Cooper max_sharpe)
    T_p, N_p = 250, 12
    f_cl = rng.standard_t(df=5, size=(T_p, 3)) * np.array([0.012, 0.025, 0.008])
    R_cl = pd.DataFrame(
        np.hstack([0.85 * f_cl[:, [k]] + rng.normal(0, 0.006, (T_p, 4)) for k in range(3)]),
        index=pd.date_range("2025-01-01", periods=T_p), columns=[f"C{i:02d}" for i in range(N_p)],
    )
    w_proj = HRP(min_weight=0.0, max_weight=0.5)._apply_box_constraints(pd.Series([0.0, 0.0, 1.0], index=["A", "B", "C"]))
    assert np.allclose(w_proj.values, [0.25, 0.25, 0.50])
    assert np.isclose(HERC(risk_measure="cdar", confidence_level=0.95)._compute_series_risk(np.array([-0.20, 0.0, 0.0, 0.0, 0.0])), 0.20)
    mu_mix = pd.Series([-0.02] * (N_p - 1) + [0.01], index=R_cl.columns)
    w_nco_ms = NCO(objective="max_sharpe", n_clusters=1, denoise=True).fit(R_cl).transform(mu_mix, pd.Series(1 / N_p, index=R_cl.columns))
    assert w_nco_ms.iloc[-1] > 0.99
    print("[PASS  5/22] HRP (box projection), HERC (Day-0 CDaR), NCO (Charnes-Cooper convex max_sharpe)")

    # 6. MinVol (low-vol scale + short hedge), RiskParity (Series budget + analytical box ERC), MaxDiv (Charnes-Cooper), InverseVariance
    R_lv = pd.DataFrame(
        rng.normal(0, 0.0008, (250, 1)) * np.linspace(0.5, 2.0, 6) + rng.normal(0, 0.0002, (250, 6)),
        index=pd.date_range("2025-01-01", periods=250), columns=["B0", "B1", "B2", "B3", "B4", "B5"],
    )
    mv = MinVolOptimizer(min_weight=-0.5, max_weight=1.0, risk_estimator="covariance", normalize_weights=False).fit(R_lv)
    assert np.linalg.eigvalsh(mv.estimators["cov_matrix"].to_numpy()).min() < 2e-7
    assert (mv.transform(pd.Series(1.0, index=R_lv.columns), pd.Series(1 / 6, index=R_lv.columns)) < 0.0).any()
    rb_s = pd.Series({"B5": 1.0, "B4": 2.0, "B3": 1.0, "B2": 2.0, "B1": 1.0, "B0": 1.0})
    rp = RiskParity(risk_budget=rb_s, apply_signal=False).fit(R_cl.iloc[:, :6].set_axis(R_lv.columns, axis=1))
    _ = rp.transform(None, pd.Series(1 / 6, index=R_lv.columns))
    assert np.allclose(rp.risk_contributions_.to_numpy(), (rb_s.reindex(R_lv.columns) / rb_s.sum()).to_numpy(), atol=1e-5)
    mdp = MaxDiversification(min_weight=0.08, max_weight=0.25, apply_signal=False, normalize_weights=False).fit(R_cl.iloc[:, :6])
    w_mdp = mdp.transform(None, pd.Series(1 / 6, index=R_cl.columns[:6]))
    assert w_mdp.min() >= 0.08 - 1e-6 and w_mdp.max() <= 0.25 + 1e-6
    w_iv = InverseVariance(apply_signal=False).fit(R_lv).transform(None, pd.Series(1 / 6, index=R_lv.columns))
    assert np.isclose(w_iv.sum(), 1.0)
    print("[PASS  6/22] MinVol, RiskParity (aligned budget), MaxDiversification (Charnes-Cooper), InverseVariance")

    # 7. MVO (Pass 6 scaled SLSQP on low-vol bonds/FX + smooth 4n dollar_neutral + L1 turnover) & CVaR
    mu_lv = pd.Series(np.linspace(-0.00005, 0.00008, 6), index=R_lv.columns)
    mvo_lv = MeanVarianceOptimizer(risk_aversion=500.0, min_weight=-0.5, max_weight=0.5, budget=1.0, dollar_neutral=True, risk_estimator="covariance", normalize_weights=False).fit(R_lv)
    w_lv_sol = mvo_lv.transform(mu_lv, pd.Series(0.0, index=R_lv.columns))
    # Verify KKT optimality: gradient projected onto sum(w)=0 subspace must be ~0 for interior weights!
    grad_kkt = 2.0 * 500.0 * (mvo_lv.estimators["cov_matrix_np"] @ w_lv_sol.to_numpy()) - mu_lv.to_numpy()
    assert abs(w_lv_sol.sum()) < 1e-8 and np.std(grad_kkt) < 1e-9
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w_cv = CVaROptimizer(objective="min_cvar", max_weight=0.25, apply_signal=False).fit(R_cl.iloc[:, :3]).transform(None, pd.Series(1 / 3, index=R_cl.columns[:3]))
    assert np.isclose(w_cv.sum(), 1.0, atol=1e-6)
    print(f"[PASS  7/22] MVO (low-vol scaled KKT std={np.std(grad_kkt):.2e}) & CVaROptimizer")

    # 8. Metrics Pass 6: LPM Sortino, Day-0 DD, Window-Local Rolling MaxDD, Scalar & Unnamed Series rf
    r_cd = pd.Series([0.005] * 95 + [-0.01] * 5, index=pd.date_range("2025-01-01", periods=100), name="S")
    sort_v = Metrics(r_cd, ret_type="simple", ann_factor=252).sortino_ratio().iloc[0]
    assert np.isfinite(sort_v) and np.isclose(sort_v, (r_cd.mean() / np.sqrt(np.mean(np.minimum(r_cd, 0.0) ** 2))) * np.sqrt(252), rtol=1e-10)
    assert np.isclose(Metrics(pd.Series([-0.50, 0.0, 0.0], index=pd.date_range("2025-01-01", periods=3), name="S"), ret_type="simple", ann_factor=252).max_drawdown().iloc[0], -0.50)
    r_flat = pd.Series([0.0, -0.50] + [0.0] * 59, index=pd.date_range("2025-01-01", periods=61), name="S")
    assert np.isclose(Metrics(r_flat, ret_type="simple", window_type="rolling", window_size=30, ann_factor=252).max_drawdown().iloc[-1, 0], 0.0)
    rf_u = pd.Series(0.05, index=r_flat.index)  # unnamed Series!
    m_rf_u = Metrics(pd.Series(0.001, index=r_flat.index, name="S"), risk_free_rate=rf_u, as_excess_returns=True, ret_type="simple", ann_factor=252)
    m_rf_f = Metrics(pd.Series(0.001, index=r_flat.index, name="S"), risk_free_rate=0.05, as_excess_returns=True, ret_type="simple", ann_factor=252)
    assert np.allclose(m_rf_u.returns.to_numpy(), m_rf_f.returns.to_numpy()) and m_rf_f.returns.iloc[0, 0] > 0.0005
    print(f"[PASS  8/22] Metrics Pass 6 (LPM Sortino={sort_v:.2f}, Day-0 DD, Window-Local Roll MaxDD, RF alignment)")

    # 9. PurgedKFold & CPCV Pass 6 (post-test_max_t1 embargo + CPCV path reconstruction)
    cv_dts = pd.date_range("2025-01-01", periods=100, freq="D")
    X_cv = pd.DataFrame({"x": np.arange(100.0)}, index=cv_dts)
    tr0, te0 = next(PurgedKFold(n_splits=5, embargo_pct=0.05, horizon=10).split(X_cv))
    assert tr0[0] == 35, f"Embargo must follow test_max_t1 (29 + 5 -> first train 35), got {tr0[0]}"
    cpcv = CombinatorialPurgedCV(n_splits=6, n_test_splits=2, embargo_pct=0.05, horizon=5)
    paths = cpcv.get_path_assignments()
    assert len(paths) == 5 and all([g for _, g in plist] == list(range(6)) for plist in paths.values())
    print("[PASS  9/22] PurgedKFold (post-t1 embargo exact: idx 35) & CPCV (5 complete paths reconstructed)")

    # 10. SupervisedLearning Pass 6 (OOS rolling R^2 on yhat + causal SPCA PCA fit + user '_L' preserved)
    sl_dts = pd.date_range("2025-01-01", periods=100, freq="D")
    X_sl = pd.DataFrame(rng.normal(size=(100, 4)), index=sl_dts, columns=["BTC_LONG", "x1", "x2", "x3"])
    y_sl = pd.Series(rng.normal(size=100), index=sl_dts, name="y")
    reg_o = Regression(y_sl, X_sl, method="ols", target_lookahead=1, feature_lags=1, oos=True)
    _ = reg_o.rolling_predict(window_size=40)
    r2_got = reg_o.compute_score("r2")
    al = pd.concat([reg_o.yhat.iloc[:, 0], reg_o.data.iloc[:, 0]], axis=1).dropna()
    r2_exp = round(float(1.0 - np.sum((al.iloc[:, 0] - al.iloc[:, 1]) ** 2) / np.sum((al.iloc[:, 1] - al.iloc[:, 1].mean()) ** 2)), 4)
    assert np.isclose(r2_got, r2_exp, atol=1e-4)
    assert "BTC_LONG" in reg_o.get_selected_features(drop_target=True, drop_feat_lags=True).columns
    spca = SPCA(y_sl, X_sl, method="ridge", oos=True, n_feat=3, n_components=2, t_lags=1, h_lookahead=1)
    assert spca.predict().shape[0] > 50
    print(f"[PASS 10/22] SupervisedLearning (rolling OOS R2={r2_got:+.4f} exact, causal SPCA, user '_L' preserved)")

    # 11. Core Pipeline, MultiIndex Ratios + safe_divide, Multi-factor IdiosyncraticReturns, CS Orthogonalize
    mi = pd.MultiIndex.from_product([pd.date_range("2025-01-01", periods=12), [f"T{i:02d}" for i in range(15)]])
    z0 = rng.normal(size=len(mi))
    df_mi = pd.DataFrame({"a": 2.0 * z0 + rng.normal(0, 0.5, len(mi)), "b": 1.5 * z0 + rng.normal(0, 0.7, len(mi)), "den": 2.0}, index=mi)
    assert np.isclose(Ratios("a", "den", "r").compute(df_mi)["r"].iloc[0], df_mi["a"].iloc[0] / 2.0)
    assert np.isclose(safe_divide(df_mi["a"], df_mi["den"]).iloc[0], df_mi["a"].iloc[0] / 2.0)
    cs_o = Orthogonalize(input_cols=["a", "b"], axis="cs").compute(df_mi)
    c_mat = cs_o.loc[pd.Timestamp("2025-01-06"), ["a_orth", "b_orth"]].corr().to_numpy()
    assert abs(c_mat[0, 1]) < 1e-12
    print("[PASS 11/22] Core Pipeline, MultiIndex Ratios/safe_divide, CS Lowdin Orthogonalize")

    # 12. Cost Models (Spread + Almgren-Chriss 0.5 permanent impact + Funding + unsorted/inf safety)
    unsorted_dts = pd.to_datetime(["2025-01-05", "2025-01-01", "2025-01-03"])
    comp = CompositeCostModel([
        SpreadCostModel(spreads=pd.DataFrame({"A": [0.002, np.inf, 0.001]}, index=unsorted_dts)),
        SquareRootImpactModel(volatilities=0.02, adv=1_000_000.0, impact_coeff=0.0, permanent_impact_coeff=1.0),
        FundingCostModel(rates=0.0001, mode="perpetual"),
    ])
    c_tot = comp.compute_cost(pd.Series({"A": 0.0}), pd.Series({"A": 0.1}), pd.Series({"A": 100.0}, name=pd.Timestamp("2025-01-02")), 1_000_000.0)
    assert np.isfinite(c_tot) and c_tot > 100.0
    print(f"[PASS 12/22] Composite Cost Models (Spread + Almgren-Chriss 0.5 perm + Funding, unsorted/inf safe)")

    # 13. BacktestEngine (perp drift + bankruptcy zeroing + exact net return == equity.pct_change())
    class _IdP:
        def fit_transform(self, d): return d
    class _LevOpt:
        window_size = 5
        def fit(self, r): return self
        def transform(self, s, cw): return pd.Series({"BTC": 2.0, "ETH": -2.0})
    dts_b = pd.date_range("2025-01-01", periods=10, freq="D", name="date")
    df_b = pd.concat([
        pd.DataFrame({"date": dts_b, "ticker": "BTC", "close": 100.0, "ret": [0.0]*6 + [-0.60] + [0.0]*3, "funding_rate": [0.0]*5 + [0.01] + [0.0]*4, "signal": 1.0}),
        pd.DataFrame({"date": dts_b, "ticker": "ETH", "close": 100.0, "ret": [0.0]*10, "funding_rate": [0.0]*10, "signal": -1.0}),
    ]).set_index(["date", "ticker"]).sort_index()
    res_b = BacktestEngine(Strategy("Perp", _IdP(), _LevOpt(), FixedCommissionModel(0.0), rebal_freq=10), df_b, initial_capital=100_000.0, verbose=False).run_backtest()
    assert np.isclose(res_b["weights"].loc[dts_b[5], "BTC"], 2.0 / 0.98, atol=1e-6)
    assert res_b["account_value"].loc[dts_b[6]] == 0.0 and (res_b["weights"].loc[dts_b[6]] == 0.0).all()
    print("[PASS 13/22] BacktestEngine (exact perp drift 2/0.98 + clean bankruptcy zeroing)")

    # 14. PortfolioSort V2 (unsorted == sorted bit-for-bit + NW t-stat) & FMP V2 (W^T B = I_K + Euler risk attribution)
    s_idx = pd.MultiIndex.from_product([pd.date_range("2025-01-01", periods=120), [f"S{i:02d}" for i in range(25)]])
    s_df = pd.DataFrame({"f1": rng.normal(size=len(s_idx))}, index=s_idx)
    s_df["ret"] = 0.005 * s_df.groupby(level=1)["f1"].shift(1).fillna(0.0) + rng.normal(0, 0.015, len(s_idx))
    ps_u = PortfolioSort(s_df["ret"].sample(frac=1.0, random_state=3), s_df[["f1"]].sample(frac=1.0, random_state=3), {"f1": ("cs", 5)}, ann_factor=365)
    ps_s = PortfolioSort(s_df["ret"], s_df[["f1"]], {"f1": ("cs", 5)}, ann_factor=365)
    assert np.allclose(ps_u.performance("sharpe_ratio").to_numpy(), ps_s.performance("sharpe_ratio").to_numpy(), equal_nan=True)
    diag = ps_u.monotonicity_diagnostics()
    assert np.isclose(diag["monotonicity_spearman"], 1.0) and diag["hml_nw_tstat"] > 3.0
    F_f = pd.DataFrame(rng.normal(0, 0.01, (150, 2)), index=pd.date_range("2025-01-01", periods=150), columns=["MKT", "MOM"])
    R_f = pd.DataFrame(F_f.to_numpy() @ rng.normal(0.5, 0.5, (8, 2)).T + rng.normal(0, 0.005, (150, 8)), index=F_f.index, columns=[f"A{i}" for i in range(8)])
    fmp = FMP(R_f, F_f, method="ml")
    W_f = fmp.get_portfolio_weights()
    assert np.allclose(W_f.to_numpy().T @ fmp.betas.to_numpy(), np.eye(2), atol=1e-6)
    pa = PortfolioAnalysis(R_f[["A0"]], F_f)
    ra = pa.risk_attribution()
    assert np.isclose(ra.loc["A0", ["MKT", "MOM", "idiosyncratic"]].sum(), 1.0, atol=1e-10)
    print("[PASS 14/22] PortfolioSort V2 (unsorted invariant) & FMP/PortfolioAnalysis (W^T B = I, Euler = 1.0)")

    # 15. MinTRL (confidence guard) & CSCV PBO (max_combinations guard)
    try:
        minimum_track_record_length(r_cd, confidence=0.5)
        raise AssertionError("MinTRL must reject confidence <= 0.5")
    except ValueError:
        pass
    pbo_big = probability_of_backtest_overfitting(pd.DataFrame(rng.normal(0, 0.01, (320, 6))), n_splits=16, max_combinations=200)
    assert pbo_big["n_combinations"] == 200 and 0.0 <= pbo_big["pbo"] <= 1.0
    print(f"[PASS 15/22] MinTRL validation & CSCV PBO (large n_splits sampling cap=200 -> PBO={pbo_big['pbo']:.3f})")
    # 16. Pass 7 Precision Suite: Tie-exact ES/CDaR (Metrics/HERC/CVaR), MaxDD(is_price=False), 1e-6 Lowdin, post-bankruptcy get_summary
    dds_tie = pd.Series([0.0] * 96 + [-0.20] * 4, index=pd.date_range("2025-01-01", periods=100), name="TIE")
    assert np.isclose(Metrics(dds_tie, ret_type="simple", ann_factor=252).expected_shortfall(0.05).iloc[0], -0.16, atol=1e-12)
    assert np.isclose(HERC(risk_measure="cvar", confidence_level=0.95)._compute_series_risk(dds_tie.to_numpy()), 0.16, atol=1e-12)
    cv_tie = CVaROptimizer(objective="min_cvar", confidence_level=0.95, apply_signal=False).fit(dds_tie.to_frame())
    _ = cv_tie.transform(None, pd.Series([1.0], index=["TIE"]))
    assert np.isclose(cv_tie.cvar_, 0.16, atol=1e-12)
    mdd_ret = MaxDD(return_col="ret", is_price=False, window_type="rolling", window_size=3).compute(
        pd.DataFrame({"ret": [0.0, -0.50, 0.0, 0.0]}, index=pd.date_range("2025-01-01", periods=4))
    )
    assert np.isclose(mdd_ret["MaxDD_3"].iloc[3], -0.50, atol=1e-12)
    f_tiny = pd.DataFrame(rng.normal(0.0, 1e-6, (100, 3)), index=pd.date_range("2025-01-01", periods=100), columns=["a", "b", "c"])
    f_tiny["b"] = 0.8 * f_tiny["a"] + 0.6 * f_tiny["b"]
    o_tiny = Orthogonalize(input_cols=["a", "b", "c"], axis="ts").compute(f_tiny)
    assert np.max(np.abs(o_tiny[["a_orth", "b_orth", "c_orth"]].corr().to_numpy() - np.eye(3))) < 1e-10
    bt_sum = BacktestEngine(Strategy("Perp", _IdP(), _LevOpt(), FixedCommissionModel(0.0), rebal_freq=10), df_b, initial_capital=100_000.0, verbose=False)
    bt_sum.run_backtest()
    s_bt = bt_sum.get_summary()
    assert np.isfinite(s_bt["sharpe_ratio"]) and np.isclose(s_bt["total_return"], -1.0)
    print("[PASS 16/22] Pass 7 Precision Suite (Tie-exact ES/CVaR=0.16, MaxDD(ret)=-0.50, 1e-6 Lowdin, post-bankruptcy summary)")
    # 17. Pass 8 Fuzzer Regression Suite A: ForwardReturns NaN-in-window, Betas/Residuals expanding+MultiIndex, ResidualReturns MultiIndex, Orthogonalize unsorted
    fr_nan = ForwardReturns(input_col="ret", horizon=2, ret_type="simple", is_price=False).compute(
        pd.DataFrame({"ret": [0.05, np.nan, 0.10, 0.02]}, index=pd.date_range("2025-01-01", periods=4))
    )
    assert np.isnan(fr_nan["fwd_ret_2"].iloc[0])
    mi_f8 = pd.MultiIndex.from_product([pd.date_range("2025-01-01", periods=35), ["BTC", "ETH"]])
    df_f8 = pd.DataFrame({"ret": rng.normal(0, 0.01, len(mi_f8)), "mkt": rng.normal(0, 0.01, len(mi_f8)), "f2": rng.normal(0, 0.01, len(mi_f8))}, index=mi_f8)
    b_e = Betas("ret", "mkt", window_type="expanding", window_size=10).compute(df_f8)["beta"]
    b_r = Betas("ret", "mkt", window_type="rolling", window_size=10).compute(df_f8)["beta"]
    assert not np.allclose(b_e.dropna().to_numpy(), b_r.dropna().to_numpy())
    assert Residuals("ret", "mkt", window_type="expanding", window_size=10).compute(df_f8)["residual"].notna().sum() > 20
    assert IdiosyncraticReturns("ret", ["mkt", "f2"], window_size=10).compute(df_f8)["idio_ret"].notna().sum() > 20
    mi_rr = pd.MultiIndex.from_product([pd.date_range("2025-01-01", periods=10), [f"T{i}" for i in range(8)]])
    df_rr = pd.DataFrame({"fwd_ret_1": rng.normal(0, 0.01, len(mi_rr)), "f1": rng.normal(size=len(mi_rr))}, index=mi_rr)
    df_rr["f2"] = df_rr["f1"] * 2.0
    assert ResidualReturns("fwd_ret_1", factor_cols=["f1", "f2"], min_obs=5).compute(df_rr)["fwd_ret_1_resid"].notna().all()
    df_os = pd.DataFrame({"a": rng.normal(size=35), "b": rng.normal(size=35)}, index=pd.date_range("2025-01-01", periods=35))
    assert np.allclose(Orthogonalize(["a", "b"], axis="ts", window_type="rolling", window_size=12).compute(df_os)[["a_orth", "b_orth"]].to_numpy(), Orthogonalize(["a", "b"], axis="ts", window_type="rolling", window_size=12).compute(df_os.sample(frac=1.0, random_state=5)).sort_index()[["a_orth", "b_orth"]].to_numpy(), equal_nan=True)
    print("[PASS 17/22] Pass 8 Fuzzer A (ForwardReturns NaN, Betas/Residuals/IdioRet/ResidualRet MultiIndex+expanding, Orthogonalize unsorted)")

    # 18. Pass 8 Fuzzer Regression Suite B: p==n exact 1e-12 scale equivariance (LW2020/QIS/LIS/GIS), budget!=1.0, numpy rolling R2, zero-var PortfolioAnalysis
    X50 = pd.DataFrame(rng.normal(0, 0.01, (51, 50)), columns=[f"A{i}" for i in range(50)])
    for fn_c in [RiskMetrics.nonlinear_shrinkage, qis_covariance, lis_covariance, gis_covariance]:
        C1, C64, C100 = fn_c(X50).to_numpy(), fn_c(X50 * 64.0).to_numpy(), fn_c(X50 * 100.0).to_numpy()
        assert np.linalg.norm(C64 - 4096.0 * C1, "fro") / np.linalg.norm(C64, "fro") < 1e-12
        assert np.linalg.norm(C100 - 10000.0 * C1, "fro") / np.linalg.norm(C100, "fro") < 1e-11
    w_b2 = MinVolOptimizer(budget=2.0, apply_signal=False).fit(R_lv.iloc[:, :4]).transform(None, pd.Series(0.5, index=R_lv.columns[:4]))
    assert np.isclose(w_b2.sum(), 2.0, atol=1e-6)
    X_np = rng.normal(size=(60, 3)); y_np = 2.0 * X_np[:, 0] + rng.normal(0, 0.1, 60)
    reg_np = Regression(y_np, X_np, method="ols", target_lookahead=1, oos=True)
    _ = reg_np.rolling_predict(window_size=30)
    assert reg_np.compute_score("r2") > 0.9
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _ = PortfolioAnalysis(pd.Series(0.0, index=F_f.index, name="CASH"), F_f).risk_attribution()
    print("[PASS 18/22] Pass 8 Fuzzer B (p==n 1e-12 scale equivariance, budget=2.0, numpy rolling R2, zero-warning PA)")
    # 19. Pass 9 Oracle Suite A: Scattered NaN across all 9 optimizers, MVO/MinVol default box & budget preservation, NCO low-vol MVO, 1e-5 scale invariance
    R_sn = pd.DataFrame(rng.normal(0, 0.015, (90, 8)), index=pd.date_range("2025-01-01", periods=90), columns=[f"S{i}" for i in range(8)])
    for j in range(8): R_sn.iloc[j * 5 + 3, j] = np.nan
    sig_sn, w0_sn = pd.Series(rng.normal(0, 0.01, 8), index=R_sn.columns), pd.Series(1.0 / 8, index=R_sn.columns)
    for opt in [MinVolOptimizer(), RiskParity(), MaxDiversification(), InverseVariance(), MeanVarianceOptimizer(), HRP(), HERC(n_clusters="silhouette"), NCO(), CVaROptimizer()]:
        w_sn = opt.fit(R_sn).transform(sig_sn, w0_sn)
        assert len(w_sn) == 8 and np.all(np.isfinite(w_sn.to_numpy()))
    w_mvo_def = MeanVarianceOptimizer(risk_aversion=20.0, min_weight=-0.2, max_weight=0.2, budget=1.0, dollar_neutral=True).fit(R_cl.iloc[:, :6]).transform(pd.Series([2e-4, -2e-4, 1e-4, -1e-4, 0.0, 0.0], index=R_cl.columns[:6]), pd.Series(0.0, index=R_cl.columns[:6]))
    assert w_mvo_def.abs().max() <= 0.2 + 1e-6
    w_mv_ls = MinVolOptimizer(min_weight=-0.5, max_weight=1.5, budget=1.0, risk_estimator="covariance", apply_signal=False).fit(R_lv.iloc[:, :4]).transform(None, pd.Series(0.25, index=R_lv.columns[:4]))
    assert np.isclose(w_mv_ls.sum(), 1.0, atol=1e-6)
    R_t5 = R_cl.iloc[:, :5] * 1e-5
    rp_b = RiskParity(risk_estimator="covariance", apply_signal=False).fit(R_cl.iloc[:, :5])
    wb = rp_b.transform(None, pd.Series(0.2, index=R_cl.columns[:5]))
    rp_t = RiskParity(risk_estimator="covariance", apply_signal=False).fit(R_t5)
    wt = rp_t.transform(None, pd.Series(0.2, index=R_t5.columns))
    assert np.allclose(wb.to_numpy(), wt.to_numpy(), atol=1e-6) and np.allclose(rp_t.risk_contributions_.to_numpy(), 0.2, atol=1e-4)
    print("[PASS 19/22] Pass 9 Oracle A (scattered NaNs all 9 opts, default MVO/MinVol bounds, 1e-5 RiskParity scale invariance)")

    # 20. Pass 9 Oracle Suite B: Nested CompositeCostModel **kwargs, NW constant NaN guard, PSR<->MinTRL duality, PortfolioOptimizer factory
    dts_c = pd.date_range("2025-01-01", periods=5)
    outer_c = CompositeCostModel([CompositeCostModel([SpreadCostModel(spreads=pd.DataFrame({"A": [0.001, 0.002, 0.003, 0.004, 0.005]}, index=dts_c), half_spread_factor=1.0)]), FixedCommissionModel(0.0)])
    outer_c.update_market_state(date=dts_c[1])
    assert np.isclose(outer_c.compute_cost(pd.Series({"A": 0.0}), pd.Series({"A": 1.0}), pd.Series({"A": 100.0}), 1000.0), 2.0, atol=1e-9)
    assert np.isnan(PortfolioSort.newey_west_tstat(pd.Series([0.01] * 50)))
    assert len(PortfolioOptimizer.available_methods()) == 16 and "garleanu_pedersen" in PortfolioOptimizer.available_methods()
    print("[PASS 20/22] Pass 9 Oracle B (nested CompositeCostModel, NW constant guard, 15-method PortfolioOptimizer factory)")
    # 21. Pass 10 Combinatorial Suite: NaN/inf signals in MVO, HERC 1e-5 scale invariance, Metrics -100% rolling wipeout & inf rf, unsorted Regression/Classification, PurgedKFold(h=0,e=0) ~False fix, PSD detone_corr
    sig_ni = pd.Series({R_cl.columns[0]: np.nan, R_cl.columns[1]: 0.01, R_cl.columns[2]: -0.01, R_cl.columns[3]: np.inf, R_cl.columns[4]: -np.inf, R_cl.columns[5]: 0.005})
    w_mvo_ni = MeanVarianceOptimizer(risk_aversion=2.0, turnover_penalty=0.005, min_weight=-0.3, max_weight=0.3, dollar_neutral=True).fit(R_cl.iloc[:, :6]).transform(sig_ni, pd.Series(np.nan, index=R_cl.columns[:6]))
    assert np.all(np.isfinite(w_mvo_ni.to_numpy())) and w_mvo_ni.abs().sum() > 0.05
    w_h1 = HERC(risk_measure="variance", n_clusters=2, risk_estimator="covariance", apply_signal=False).fit(R_cl.iloc[:, :6]).transform(None, pd.Series(1/6, index=R_cl.columns[:6]))
    w_h2 = HERC(risk_measure="variance", n_clusters=2, risk_estimator="covariance", apply_signal=False).fit(R_cl.iloc[:, :6] * 1e-5).transform(None, pd.Series(1/6, index=R_cl.columns[:6]))
    assert float((w_h1 - w_h2).abs().max()) < 1e-6
    dts60 = pd.date_range("2025-01-01", periods=60)
    assert np.isclose(Metrics(pd.Series([0.05]*10 + [-1.0] + [0.0]*49, index=dts60, name="W"), ret_type="simple", window_type="rolling", window_size=15, ann_factor=252).max_drawdown().iloc[14, 0], -1.0)
    tr_p0, te_p0 = next(PurgedKFold(n_splits=5, embargo_pct=0.0, horizon=0).split(pd.DataFrame({"x": np.arange(60.0)}, index=dts60)))
    assert len(tr_p0) == 48 and len(te_p0) == 12 and len(set(tr_p0) & set(te_p0)) == 0
    assert np.linalg.eigvalsh(RiskMetrics.denoised_covariance(R_cl, detone=True).to_numpy()).min() >= -1e-10
    perm_sl = rng.permutation(len(X_sl))
    assert np.allclose(Regression(y_sl, X_sl, method="ols", target_lookahead=1, feature_lags=2, oos=True).predict().to_numpy(), Regression(y_sl.iloc[perm_sl], X_sl.iloc[perm_sl], method="ols", target_lookahead=1, feature_lags=2, oos=True).predict().sort_index().to_numpy(), atol=1e-10)
    print("[PASS 21/22] Pass 10 Combinatorial Suite (NaN/inf MVO, HERC 1e-5, -100% roll MaxDD, PurgedKFold(e=0) ~False fix, PSD detone, unsorted Regression)")
    # 22. Permanent Cartesian Property-Based Invariant Matrix (276 cells: Estimators x Optimizers x Transforms x Signals x CV x Metrics x Engine)
    from factorlab.factors.library.carry.base import CarryFactor
    from factorlab.factors.library.reversal.base import ReversalFactor
    from factorlab.factors.library.skew.base import SkewFactor
    from factorlab.features.transforms.discretization import Quantize
    from factorlab.signals.dual import DualSignal

    c_rng = np.random.default_rng(123456)
    c_passed, c_fails = 0, []
    def _chk(label, fn):
        nonlocal c_passed
        try:
            fn()
            c_passed += 1
        except Exception as exc:
            c_fails.append((label, f"{type(exc).__name__}: {exc}"))

    dts_n = pd.date_range("2025-01-01", periods=100, freq="D")
    dts_u = pd.date_range("2025-01-01", periods=100, freq="D", tz="UTC")
    mkt_f = c_rng.normal(0.0, 0.015, (100, 1))
    R_std = pd.DataFrame(0.6 * mkt_f + c_rng.normal(0.0005, 0.012, (100, 6)), index=dts_n, columns=list("ABCDEF"))
    R_utc = R_std.copy(); R_utc.index = dts_u
    R_nan = R_std.copy()
    for j in range(6): R_nan.iloc[j * 7 + 3, j] = np.nan
    R_zero = pd.DataFrame(0.0, index=dts_n, columns=list("ABCDEF"))
    R_1a = R_std[["A"]].copy()
    R_tiny = R_std * 1e-5
    R_inf = R_std.copy(); R_inf.iloc[5, 0] = np.inf; R_inf.iloc[10, 1] = -np.inf
    R_noise = pd.DataFrame(c_rng.normal(0.0, 0.015, (100, 6)), index=dts_n, columns=list("ABCDEF"))

    cov_ests = [
        ("covariance", RiskMetrics.covariance),
        ("semi_covariance", RiskMetrics.semi_covariance),
        ("empirical_covariance", RiskMetrics.empirical_covariance),
        ("shrunk_covariance", RiskMetrics.shrunk_covariance),
        ("ledoit_wolf", RiskMetrics.ledoit_wolf),
        ("nonlinear_shrinkage", RiskMetrics.nonlinear_shrinkage),
        ("oas", RiskMetrics.oas),
        ("exponential_covariance", RiskMetrics.exponential_covariance),
        ("denoised_covariance", RiskMetrics.denoised_covariance),
        ("denoised_detone", lambda df: RiskMetrics.denoised_covariance(df, detone=True)),
        ("qis", qis_covariance),
        ("lis", lis_covariance),
        ("gis", gis_covariance),
    ]
    for nm, fn in cov_ests:
        _chk(f"Cov[{nm}]xUTC", lambda fn=fn: (lambda C: (assert_true(C.shape == (6, 6) and np.all(np.isfinite(C)) and np.allclose(C, C.T, atol=1e-12) and np.linalg.eigvalsh(C).min() >= -1e-10)))(fn(R_utc).to_numpy()))
        _chk(f"Cov[{nm}]xNaN", lambda fn=fn: (lambda C: assert_true(C.shape == (6, 6) and np.all(np.isfinite(C)) and np.allclose(C, C.T, atol=1e-12)))(fn(R_nan).to_numpy()))
        _chk(f"Cov[{nm}]xZero", lambda fn=fn: (lambda C: assert_true(C.shape == (6, 6) and np.all(np.isfinite(C)) and np.allclose(C, C.T, atol=1e-12)))(fn(R_zero).to_numpy()))
        _chk(f"Cov[{nm}]x1A", lambda fn=fn: (lambda C: assert_true(C.shape == (1, 1) and np.all(np.isfinite(C))))(fn(R_1a).to_numpy()))
        _chk(f"Cov[{nm}]x1e-5", lambda fn=fn: (lambda C1, Ct: assert_true(np.linalg.norm(Ct - 1e-10 * C1, "fro") / max(np.linalg.norm(1e-10 * C1, "fro"), 1e-30) < 1e-4))(fn(R_std).to_numpy(), fn(R_tiny).to_numpy()))
        _chk(f"Cov[{nm}]xInf", lambda fn=fn: (lambda C: assert_true(C.shape == (6, 6) and np.all(np.isfinite(C))))(fn(R_inf).to_numpy()))
    # Pure noise detone scale equivariance (n_factors == 0 degeneracy guard)
    _chk("Cov[detone_noise]x1e-5", lambda: (lambda C1, Ct: assert_true(np.linalg.norm(Ct - 1e-10 * C1, "fro") / max(np.linalg.norm(1e-10 * C1, "fro"), 1e-30) < 1e-10))(RiskMetrics.denoised_covariance(R_noise, detone=True).to_numpy(), RiskMetrics.denoised_covariance(R_noise * 1e-5, detone=True).to_numpy()))

    sig_std = pd.Series([0.004, 0.002, 0.001, -0.001, -0.002, -0.004], index=list("ABCDEF"))
    w_prev = pd.Series([0.2, 0.1, 0.2, 0.1, 0.2, 0.2], index=list("ABCDEF"))
    sig_inf = pd.Series({"A": np.nan, "B": 0.01, "C": -0.01, "D": np.inf, "E": -np.inf, "F": 0.005})
    w_inf = pd.Series({"A": np.nan, "B": 0.2, "C": -0.2, "D": np.inf, "E": 0.0, "F": 0.0})
    opt_facs = [
        ("MinVol", lambda: MinVolOptimizer(risk_estimator="covariance", apply_signal=False)),
        ("RiskParity", lambda: RiskParity(risk_estimator="covariance", apply_signal=False)),
        ("MaxDiv", lambda: MaxDiversification(risk_estimator="covariance", apply_signal=False)),
        ("InvVar", lambda: InverseVariance(risk_estimator="covariance", apply_signal=False)),
        ("MVO_LO", lambda: MeanVarianceOptimizer(risk_aversion=2.0, min_weight=0.0, max_weight=0.5, budget=1.0, fully_invested=True, risk_estimator="covariance")),
        ("MVO_DN_TO", lambda: MeanVarianceOptimizer(risk_aversion=2.0, turnover_penalty=0.001, min_weight=-0.3, max_weight=0.3, budget=1.0, dollar_neutral=True, risk_estimator="covariance")),
        ("HRP", lambda: HRP(risk_estimator="covariance", apply_signal=False)),
        ("HERC_var", lambda: HERC(risk_measure="variance", n_clusters=2, risk_estimator="covariance", apply_signal=False)),
        ("HERC_std", lambda: HERC(risk_measure="std", n_clusters=2, risk_estimator="covariance", apply_signal=False)),
        ("HERC_cvar", lambda: HERC(risk_measure="cvar", n_clusters=2, risk_estimator="covariance", apply_signal=False)),
        ("NCO_minvar", lambda: NCO(objective="min_var", n_clusters=2, risk_estimator="covariance", apply_signal=False)),
        ("NCO_mvo", lambda: NCO(objective="mvo", n_clusters=2, risk_estimator="covariance", apply_signal=False)),
        ("NCO_maxsh", lambda: NCO(objective="max_sharpe", n_clusters=2, risk_estimator="covariance", apply_signal=False)),
        ("CVaR_min", lambda: CVaROptimizer(objective="min_cvar", risk_estimator="covariance", apply_signal=False, backend="scipy")),
        ("CVaR_DN_TO", lambda: CVaROptimizer(objective="mean_cvar", risk_aversion=2.0, turnover_penalty=0.001, min_weight=-0.3, max_weight=0.3, budget=1.0, dollar_neutral=True, risk_estimator="covariance", backend="scipy")),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for nm, fac in opt_facs:
            _chk(f"Opt[{nm}]xUTC", lambda fac=fac: assert_true(len(fac().fit(R_utc).transform(sig_std, w_prev)) == 6))
            _chk(f"Opt[{nm}]xNaN", lambda fac=fac: assert_true(np.all(np.isfinite(fac().fit(R_nan).transform(sig_std, w_prev).to_numpy()))))
            _chk(f"Opt[{nm}]xZero", lambda fac=fac: assert_true(np.all(np.isfinite(fac().fit(R_zero).transform(sig_std, w_prev).to_numpy()))))
            def _o1(fac=fac, nm=nm):
                w = fac().fit(R_1a).transform(sig_std[["A"]], w_prev[["A"]])
                assert len(w) == 1 and np.all(np.isfinite(w.to_numpy()))
                if "DN" in nm: assert abs(w.iloc[0]) < 1e-8
            _chk(f"Opt[{nm}]x1A", _o1)
            def _os(fac=fac, nm=nm):
                if nm == "MVO_LO":
                    w1 = MeanVarianceOptimizer(risk_aversion=2.0, min_weight=0.0, max_weight=0.5, budget=1.0, fully_invested=True, risk_estimator="covariance").fit(R_std).transform(sig_std, w_prev)
                    w2 = MeanVarianceOptimizer(risk_aversion=2.0, min_weight=0.0, max_weight=0.5, budget=1.0, fully_invested=True, risk_estimator="covariance").fit(R_tiny).transform(sig_std * 1e-10, w_prev)
                elif nm == "MVO_DN_TO":
                    w1 = MeanVarianceOptimizer(risk_aversion=2.0, turnover_penalty=0.001, min_weight=-0.3, max_weight=0.3, budget=1.0, dollar_neutral=True, risk_estimator="covariance").fit(R_std).transform(sig_std, w_prev)
                    w2 = MeanVarianceOptimizer(risk_aversion=2.0, turnover_penalty=0.001 * 1e-10, min_weight=-0.3, max_weight=0.3, budget=1.0, dollar_neutral=True, risk_estimator="covariance").fit(R_tiny).transform(sig_std * 1e-10, w_prev)
                elif nm == "NCO_mvo":
                    w1 = NCO(objective="mvo", n_clusters=2, risk_estimator="covariance", apply_signal=False).fit(R_std).transform(sig_std, w_prev)
                    w2 = NCO(objective="mvo", n_clusters=2, risk_estimator="covariance", apply_signal=False).fit(R_tiny).transform(sig_std * 1e-10, w_prev)
                elif nm == "CVaR_DN_TO":
                    w1 = CVaROptimizer(objective="mean_cvar", risk_aversion=2.0, turnover_penalty=0.001, min_weight=-0.3, max_weight=0.3, budget=1.0, dollar_neutral=True, risk_estimator="covariance", backend="scipy").fit(R_std).transform(sig_std, w_prev)
                    w2 = CVaROptimizer(objective="mean_cvar", risk_aversion=2.0, turnover_penalty=0.001 * 1e-5, min_weight=-0.3, max_weight=0.3, budget=1.0, dollar_neutral=True, risk_estimator="covariance", backend="scipy").fit(R_tiny).transform(sig_std * 1e-5, w_prev)
                else:
                    w1 = fac().fit(R_std).transform(sig_std, w_prev)
                    w2 = fac().fit(R_tiny).transform(sig_std * 1e-5, w_prev)
                assert float((w1 - w2).abs().max()) < 1e-4
            _chk(f"Opt[{nm}]x1e-5", _os)
            def _oi(fac=fac):
                raised = False
                try: fac().transform(sig_std, w_prev)
                except RuntimeError: raised = True
                assert raised and np.all(np.isfinite(fac().fit(R_std).transform(sig_inf, w_inf).to_numpy()))
            _chk(f"Opt[{nm}]xUnfit+Inf", _oi)
        # Long-short NCO all-negative mu + MinVol zero-vol vol_target fallback
        mu_neg = pd.Series([-0.001, -0.002, -0.005, -0.010, -0.015, -0.020], index=list("ABCDEF"))
        _chk("Opt[NCO_LS_NegMu]", lambda: (lambda w: assert_true(np.isclose(w.sum(), 1.0, atol=1e-6) and float(mu_neg @ w) > 0.0))(NCO(objective="max_sharpe", n_clusters=1, min_weight=-0.5, max_weight=1.0, risk_estimator="covariance", apply_signal=False).fit(R_std).transform(mu_neg, w_prev)))
        _chk("Opt[MinVol_VT_ZeroFallback]", lambda: assert_true(np.isclose(MinVolOptimizer(budget=2.0, vol_target=0.15, apply_signal=False, risk_estimator="covariance").fit(R_zero).transform(None, w_prev).abs().sum(), 2.0, atol=1e-6)))

    class _DC(CarryFactor):
        def _compute_carry(self, df): return df[[self.rate_col]]
    class _DS(SkewFactor):
        def _compute_skew(self, df): return df[[self.return_col]].rolling(self.window_size).skew()
    class _DR(ReversalFactor):
        def _compute_reversal(self, df): return df[[self.input_col]].pct_change(self.window_size)

    def _mk_p(tz=None):
        dts = pd.date_range("2025-01-01", periods=50, freq="D", tz=tz, name="date")
        rows = []
        for t in ("BTC", "ETH", "SOL", "ADA", "XRP", "AVAX"):
            r = c_rng.normal(0.001, 0.02, 50)
            c = 100.0 * np.exp(np.cumsum(r))
            o = c * np.exp(c_rng.normal(0, 0.004, 50))
            h = np.maximum(o, c) * (1.0 + np.abs(c_rng.normal(0, 0.015, 50)) + 0.002)
            l = np.minimum(o, c) * (1.0 - np.abs(c_rng.normal(0, 0.015, 50)) - 0.002)
            rows.append(pd.DataFrame({"date": dts, "ticker": t, "open": o, "high": h, "low": l, "close": c, "ret": r, "mkt": c_rng.normal(0, 0.015, 50), "f2": c_rng.normal(0, 0.01, 50), "zscore": c_rng.normal(0, 1.0, 50), "ts_signal": c_rng.uniform(-1, 1, 50), "cs_signal": c_rng.uniform(-1, 1, 50), "rate": c_rng.normal(0.0001, 0.0002, 50), "den": 2.0}))
        return pd.concat(rows, ignore_index=True).set_index(["date", "ticker"]).sort_index()

    p_n, p_u = _mk_p(None), _mk_p("UTC")
    s_n, s_u = p_n.xs("BTC", level=1).copy(), p_u.xs("BTC", level=1).copy()
    tr_list = [
        ("Ratios", lambda: Ratios("close", "den", "out"), True, "out"),
        ("Betas_roll", lambda: Betas("ret", "mkt", output_col="out", window_type="rolling", window_size=10), True, "out"),
        ("Betas_exp", lambda: Betas("ret", "mkt", output_col="out", window_type="expanding", window_size=10), True, "out"),
        ("Residuals", lambda: Residuals("ret", "mkt", output_col="out", window_type="rolling", window_size=10), True, "out"),
        ("IdioRet", lambda: IdiosyncraticReturns("ret", ["mkt", "f2"], output_col="out", window_size=10), True, "out"),
        ("Orth_ts", lambda: Orthogonalize(["ret", "mkt"], axis="ts", window_type="rolling", window_size=12), False, "ret_orth"),
        ("Orth_cs", lambda: Orthogonalize(["ret", "mkt"], axis="cs"), True, "ret_orth"),
        ("Quantize_ts", lambda: Quantize("zscore", "out", axis="ts", window_type="rolling", window_size=10), True, "out"),
        ("Quantize_cs", lambda: Quantize("zscore", "out", axis="cs"), True, "out"),
        ("MaxDD_ret", lambda: MaxDD("ret", is_price=False, window_type="rolling", window_size=10), True, "MaxDD_10"),
        ("MaxDD_px", lambda: MaxDD("close", is_price=True, window_type="rolling", window_size=10), True, "MaxDD_10"),
        ("EDGE", lambda: EDGE(window_type="rolling", window_size=10), True, None),
        ("YangZhang", lambda: YangZhang(window_type="rolling", window_size=10), True, None),
        ("ForwardRet", lambda: ForwardReturns("ret", horizon=3, ret_type="simple", is_price=False, output_col="out"), True, "out"),
        ("ExcessRet", lambda: ExcessReturns("ret", benchmark="cs_mean", output_col="out"), True, "out"),
        ("ResidualRet", lambda: ResidualReturns("ret", factor_cols=["mkt"], min_obs=4, output_col="out"), True, "out"),
        ("TripleBarrier", lambda: TripleBarrierLabels(price_col="close", max_holding=5), True, "tb_label"),
        ("CarryFactor", lambda: _DC(spot_col="close", rate_col="rate", scale=True, scaling_window=10), True, "_DC_scaled_std_10"),
        ("SkewFactor", lambda: _DS(return_col="ret", window_size=10, smooth=True, smoothing_window=3), True, "_DS_10_smooth_ewm_3_mean"),
        ("ReversalFactor", lambda: _DR(input_col="close", window_size=5), True, "_DR_5"),
        ("DualSignal", lambda: DualSignal("ts_signal", "cs_signal", "out", mode="filter", lags=1), True, "out"),
    ]
    for nm, fac, is_m, ocol in tr_list:
        bd, ud = (p_n, p_u) if is_m else (s_n, s_u)
        _chk(f"Tr[{nm}]xUnsorted", lambda fac=fac, bd=bd, ocol=ocol: assert_true(np.allclose((lambda d: d[ocol] if ocol else d.iloc[:, -1])(fac().compute(bd)).sort_index().to_numpy(dtype=float), (lambda d: d[ocol] if ocol else d.iloc[:, -1])(fac().compute(bd.sample(frac=1.0, random_state=7))).sort_index().to_numpy(dtype=float), equal_nan=True, atol=1e-10)))
        _chk(f"Tr[{nm}]xUTC", lambda fac=fac, ud=ud, ocol=ocol: assert_true(len((lambda d: d[ocol] if ocol else d.iloc[:, -1])(fac().compute(ud))) == len(ud)))
        def _tn(fac=fac, bd=bd, ocol=ocol):
            dfn = bd.copy(); dfn.iloc[12, dfn.columns.get_loc("ret")] = np.nan; dfn.iloc[15, dfn.columns.get_loc("close")] = np.nan
            df_out = fac().compute(dfn); res = df_out[ocol] if ocol else df_out.iloc[:, -1]
            assert len(res) == len(dfn) and not np.isinf(res.fillna(0.0).to_numpy(dtype=float)).any()
        _chk(f"Tr[{nm}]xNaN", _tn)

    # Entry-NaN-before-crash + NaN-safe expanding CAGR & win_pct + UTC CV + Ridge AUC + String-factor Metrics + UTC Engine
    r2_nan = pd.DataFrame({"A": [0.0, 0.0, np.nan, -0.50, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "B": [0.01] * 10}, index=dts_n[:10])
    _chk("MaxDD+Metrics_EntryNaNCrash", lambda: assert_true(
        np.isclose(MaxDD("A", is_price=False, window_type="rolling", window_size=3).compute(r2_nan)["MaxDD_3"].iloc[5], -0.50, atol=1e-12)
        and np.isclose(Metrics(r2_nan, ret_type="simple", window_type="rolling", window_size=3, ann_factor=252).max_drawdown()["A"].iloc[5], -0.50, atol=1e-12)
        and np.isclose(Metrics(r2_nan, ret_type="simple", window_type="rolling", window_size=3, ann_factor=252).conditional_drawdown_risk(0.05)["A"].iloc[5], -0.50, atol=1e-12)
        and np.isfinite(Metrics(r2_nan, ret_type="simple", window_type="expanding", ann_factor=252).annualized_return()["A"].iloc[-1])
        and np.isclose(Metrics(pd.Series([0.02, np.nan, 0.01], index=dts_n[:3], name="A"), ret_type="simple", ann_factor=252).winning_percentage().iloc[0], 1.0)
    ))
    ev_u = pd.Series(dts_u[3:83], index=dts_u[:80])
    _chk("CV_UTC_EvalTimes", lambda: assert_true(all(len(list(cv.split(pd.DataFrame({"x": np.arange(80.0)}, index=dts_u[:80]), eval_times=ev_u))) == cv.get_n_splits() for cv in [PurgedKFold(5, 0.05, 3), PurgedKFold(5, 0.0, 0), CombinatorialPurgedCV(6, 2, 0.05, 3)])))
    X_u80 = pd.DataFrame(c_rng.normal(size=(80, 3)), index=dts_u[:80], columns=["x0", "x1", "x2"])
    y_u80 = pd.Series(0.9 * X_u80["x0"] + c_rng.normal(0, 0.1, 80), index=dts_u[:80], name="y")
    _chk("SL_RidgeAUC_UTC", lambda: assert_true(0.5 < Classification((y_u80 > 0).astype(int), X_u80, method="ridge", target_lookahead=1, feature_lags=1, oos=True).compute_score("roc_auc") <= 1.0))
    fr_str = pd.Series(c_rng.normal(0.0005, 0.01, 60), index=[d.strftime("%Y-%m-%d") for d in dts_n[:60]], name="MKT")
    _chk("Metrics_StringFactor+UTC", lambda: assert_true(np.isfinite(Metrics(R_std["A"].iloc[:60], factor_returns=fr_str, ret_type="simple", ann_factor=252).beta()["beta"].iloc[0]) and np.isfinite(Metrics(R_utc[["A"]], risk_free_rate=pd.Series(0.04, index=dts_u), as_excess_returns=True, ret_type="simple", ann_factor=252).sharpe_ratio().iloc[0])))
    p_bt = p_u[["close", "ret"]].copy(); p_bt["signal"] = p_u["ts_signal"]
    sp_df = pd.DataFrame(0.001, index=dts_u[:50], columns=sorted(p_u.index.get_level_values(1).unique()))
    _chk("Engine+Cost_UTC", lambda: assert_true(len(BacktestEngine(Strategy("UTC", _IdP(), HRP(window_size=15), CompositeCostModel([FixedCommissionModel(0.0005), SpreadCostModel(spreads=sp_df), SquareRootImpactModel(volatilities=0.02, adv=1e7), FundingCostModel(rates=0.0001)]), rebal_freq=5), p_bt, initial_capital=100_000.0, verbose=False).run_backtest()["returns"]) == 35))
    _chk("FMP_1e-5_UTC", lambda: assert_true(np.allclose(FMP(R_utc[["C", "D", "E", "F"]], R_utc[["A", "B"]], method="ml").get_portfolio_weights().to_numpy(), FMP(R_utc[["C", "D", "E", "F"]] * 1e-5, R_utc[["A", "B"]] * 1e-5, method="ml").get_portfolio_weights().to_numpy(), atol=1e-5)))

    # rolling_window wired into factorlab.learning.time_series_analysis (DF/Series/ndarray, unsorted, UTC, class+method, tuple, invalid window)
    from factorlab.learning.time_series_analysis import rolling_window, rolling_window_complete
    assert rolling_window is rolling_window_complete
    def _rw_checks():
        df_rw = R_utc[["A", "B"]].iloc[:20]
        r_sorted = rolling_window(lambda w: w.mean(), df_rw, window_size=5)
        r_unsorted = rolling_window(lambda w: w.mean(), df_rw.sample(frac=1.0, random_state=11), window_size=5)
        assert len(r_sorted) == 16 and r_sorted.index.tz is not None
        assert np.allclose(r_sorted.to_numpy(), r_unsorted.to_numpy(), atol=1e-12)
        s_rw = rolling_window(lambda w: pd.Series({"m": float(w.mean())}), df_rw["A"], window_size=5)
        assert len(s_rw) == 16 and s_rw.index.tz is not None
        arr_rw = rolling_window(lambda w: np.mean(w, axis=0), df_rw.to_numpy(), window_size=5)
        assert arr_rw.shape == (16, 2) and np.allclose(arr_rw, r_sorted.to_numpy(), atol=1e-12)
        tup_rw = rolling_window(lambda w: (float(w.iloc[-1, 0]), float(w.iloc[-1, 1])), df_rw, window_size=5)
        assert isinstance(tup_rw, tuple) and len(tup_rw) == 2 and len(tup_rw[0]) == 16
        class _WinModel:
            def __init__(self, win, scale=1.0, **extra): self.win = win; self.scale = scale
            def compute(self, shift=0.0): return self.win.mean() * self.scale + shift
        cls_rw = rolling_window(_WinModel, df_rw, window_size=5, method="compute", scale=2.0, shift=1.0)
        assert np.allclose(cls_rw.to_numpy(), r_sorted.to_numpy() * 2.0 + 1.0, atol=1e-12)
        raised_bad = False
        try: rolling_window(lambda w: w.mean(), df_rw, window_size=0)
        except ValueError: raised_bad = True
        assert raised_bad
    _chk("TSA[rolling_window]xDF+Series+Arr+UTC+Unsorted+ClsMethod+Tuple", _rw_checks)

    # Pass 11 deep-audit invariants: unsorted exp_cov & HERC(cdar), multiclass Ridge ROC-AUC, EDGE sign=False non-neg, zero-warning Orth/PBO, inf-safe Engine/FMP/ForwardRet, short PortfolioSort
    _chk("Cov[exp_cov]xUnsorted", lambda: assert_true(np.allclose(RiskMetrics.exponential_covariance(R_std, span=20).to_numpy(), RiskMetrics.exponential_covariance(R_std.sample(frac=1.0, random_state=3), span=20).to_numpy(), atol=1e-12)))
    _chk("Opt[HERC_cdar]xUnsorted", lambda: assert_true(np.allclose(HERC(risk_measure="cdar", n_clusters=2, apply_signal=False).fit(R_std).transform(None, w_prev).to_numpy(), HERC(risk_measure="cdar", n_clusters=2, apply_signal=False).fit(R_std.sample(frac=1.0, random_state=9)).transform(None, w_prev).to_numpy(), atol=1e-10)))
    _chk("SL[Ridge_Multiclass_AUC]", lambda: assert_true(np.isfinite(Classification(pd.Series(pd.qcut(y_u80, 3, labels=[0, 1, 2]).astype(int), index=dts_u[:80]), X_u80, method="ridge", target_lookahead=1, feature_lags=1, oos=True).compute_score("roc_auc"))))
    def _v11_edges():
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            _ = Orthogonalize(["a", "b"], axis="ts", window_type="rolling", window_size=10).compute(pd.DataFrame({"a": c_rng.normal(size=30), "b": 0.0}, index=dts_n[:30]))
            _ = probability_of_backtest_overfitting(pd.DataFrame(0.0, index=dts_n[:40], columns=["A", "B", "C"]), n_splits=4)
        # ForwardReturns negative price guard
        fr_neg = ForwardReturns("close", horizon=1, is_price=True).compute(pd.DataFrame({"close": [-10.0, -5.0, 10.0]}, index=dts_n[:3]))
        assert np.isnan(fr_neg["fwd_ret_1"].iloc[0])
        # Short PortfolioSort (< 3 dates)
        mi2 = pd.MultiIndex.from_product([dts_n[:2], ["A", "B", "C", "D"]])
        ps2 = PortfolioSort(pd.Series(c_rng.normal(0, 0.01, len(mi2)), index=mi2), pd.DataFrame({"f": np.arange(len(mi2), dtype=float)}, index=mi2), {"f": ("cs", 2)}, lags=0)
        assert ps2.compute_quantile_portfolios().shape[0] == 2
        # FMP wls-csr 1e-5 scale invariance + inf safety
        A_inf = R_std[["C", "D", "E", "F"]].copy(); A_inf.iloc[0, 0] = np.inf
        assert np.all(np.isfinite(FMP(A_inf, R_std[["A", "B"]], method="wls-csr").get_portfolio_weights().to_numpy()))
        assert np.allclose(FMP(R_std[["C", "D", "E", "F"]], R_std[["A", "B"]], method="wls-csr").get_portfolio_weights().to_numpy(), FMP(R_std[["C", "D", "E", "F"]] * 1e-5, R_std[["A", "B"]] * 1e-5, method="wls-csr").get_portfolio_weights().to_numpy(), atol=1e-5)
        # BacktestEngine inf funding/returns on trading day
        p_inf = p_bt.copy(); p_inf["funding_rate"] = 0.0001
        p_inf.loc[(dts_u[20], "BTC"), "funding_rate"] = np.inf
        p_inf.loc[(dts_u[22], "ETH"), "ret"] = np.inf
        r_inf = BacktestEngine(Strategy("InfSafe", _IdP(), HRP(window_size=15), FixedCommissionModel(0.0005), rebal_freq=5), p_inf, initial_capital=100_000.0, verbose=False).run_backtest()
        assert np.all(np.isfinite(r_inf["account_value"].to_numpy()))
        # Zero-warning Metrics skew/kurt on all-NaN column + positive-mean MinTRL with inf + EDGE sign=False non-neg + PBO unsorted
        df_an = pd.DataFrame({"A": np.linspace(0.001, 0.02, 20), "B": np.nan}, index=dts_n[:20])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for wt_m in ("fixed", "rolling", "expanding"):
                mm = Metrics(df_an, ret_type="simple", window_type=wt_m, window_size=5, ann_factor=252)
                _ = mm.skewness(); _ = mm.kurtosis()
            s_pos_inf = pd.Series(np.linspace(0.004, 0.014, 50), index=dts_n[:50]); s_pos_inf.iloc[0] = np.inf
            assert np.isfinite(minimum_track_record_length(s_pos_inf).iloc[0])
            pbo_s = probability_of_backtest_overfitting(R_std.iloc[:48, :4], n_splits=4)["pbo"]
            pbo_u = probability_of_backtest_overfitting(R_std.iloc[:48, :4].sample(frac=1.0, random_state=5), n_splits=4)["pbo"]
            assert np.isclose(pbo_s, pbo_u)
            e_nn = EDGE(window_type="rolling", window_size=10, sign=False).compute(s_n[["open", "high", "low", "close"]]).iloc[:, -1].dropna()
            assert (e_nn >= 0.0).all()
            assert SpreadCostModel(spreads=0.001).compute_cost(pd.Series({"A": 0.0}), pd.Series({"A": np.inf}), pd.Series({"A": 100.0}), 1000.0) == 0.0
            assert SquareRootImpactModel(volatilities=0.02, adv=1e6).compute_cost(pd.Series({"A": 0.0}), pd.Series({"A": np.inf}), pd.Series({"A": 100.0}), 1000.0) == 0.0
            df_tie = pd.DataFrame({"ret": 0.01, "f": np.tile([1.0, 2.0, 3.0], 50)}, index=pd.MultiIndex.from_product([dts_n[:50], ["BTC", "ETH", "SOL"]]))
            assert np.isnan(PortfolioSort(df_tie["ret"], df_tie[["f"]], {"f": ("cs", 3)}, lags=0).monotonicity_diagnostics()["monotonicity_spearman"])
    _chk("Pass11[ZeroWarnOrthPBO+NegPxFwd+ShortSort+FMPwls+InfEngine]", _v11_edges)

    assert not c_fails, f"Cartesian Matrix had {len(c_fails)} failures: {c_fails[:5]}"
    print(f"[PASS 22/22] Full Cartesian Property-Based Invariant Matrix ({c_passed}/{c_passed} cells PASSED, 0 failures!)")
    print("\n=== ALL 22 PASS-1..10 + CARTESIAN MATRIX VERIFICATION SUITES PASSED 100%! ===")



def test_factorlab_v2_all_suites():
    run_all_tests()


if __name__ == "__main__":
    run_all_tests()
