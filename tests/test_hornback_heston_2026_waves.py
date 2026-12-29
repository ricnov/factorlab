"""
Comprehensive validation suite for Wave A & Wave B integrations from
Hornback & Heston (Dec 2026, SSRN #7865040):
  - Tier 1A: HarVolatility (HAR-RV / Log-HAR), OHLC range proxies, FactorRiskModel plug-in,
             and Eq. 44 shrunk_log_variance_forecast
  - Tier 1B: Tail-risk (VaR, ES) & distributional forecast evaluation
             (Christoffersen, Fissler-Ziegel, Acerbi-Szekely, Pinball, Winkler, CRPS)
  - Tier 2A: Multi-model & structural pricing-error inference
             (Model Confidence Set, Campbell-Thompson OOS R^2, Diebold-Mariano-HLN,
              Clark-West nested test, GRS spanning test, Hansen-Jagannathan distance)
  - Tier 2B: Walk-forward calibrated Black-Litterman view uncertainty (Omega_t)
             and fail-closed AdmissibilityGate (Eq. 46)
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from factorlab.portfolio.optimization import (
    AdmissibilityGate,
    BlackLittermanOptimizer,
    calibrate_bl_view_uncertainty,
)
from factorlab.research import (
    campbell_thompson_oos_r2,
    clark_west_nested_test,
    diebold_mariano_test,
    grs_spanning_test,
    hansen_jagannathan_distance,
    model_confidence_set,
)
from factorlab.risk import (
    FactorRiskModel,
    GarchVolatility,
    HarVolatility,
    acerbi_szekely_es_test,
    christoffersen_var_backtest,
    crps_score,
    fissler_ziegel_var_es_loss,
    parametric_var_es,
    qlike,
    quantile_pinball_loss,
    realized_variance_proxy,
    shrunk_log_variance_forecast,
    simulate_factor_panel,
    winkler_interval_score,
)


def _simulate_intraday_ohlc(
    daily_vol: np.ndarray,
    overnight_vol: np.ndarray,
    n_substeps: int = 64,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Simulate continuous intraday Brownian paths + overnight jumps producing realistic OHLC bars."""
    rng = np.random.default_rng(seed)
    n_days = len(daily_vol)
    dates = pd.bdate_range("2018-01-02", periods=n_days)

    opens = np.empty(n_days, dtype=float)
    highs = np.empty(n_days, dtype=float)
    lows = np.empty(n_days, dtype=float)
    closes = np.empty(n_days, dtype=float)
    cc_ret = np.empty(n_days, dtype=float)

    prev_close = 100.0
    dt = 1.0 / float(n_substeps)
    for t in range(n_days):
        oj = rng.normal(0.0, overnight_vol[t]) if t > 0 else 0.0
        open_p = prev_close * np.exp(oj)
        dW = rng.normal(0.0, daily_vol[t] * np.sqrt(dt), size=n_substeps)
        log_path = np.concatenate([[0.0], np.cumsum(dW)])
        prices = open_p * np.exp(log_path)
        opens[t] = open_p
        highs[t] = float(np.max(prices))
        lows[t] = float(np.min(prices))
        closes[t] = float(prices[-1])
        cc_ret[t] = float(np.log(closes[t] / prev_close)) if t > 0 else float(log_path[-1])
        prev_close = closes[t]

    ohlc = pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes}, index=dates)
    ret_s = pd.Series(cc_ret, index=dates, name="returns")
    return ohlc, ret_s


# ---------------------------------------------------------------------------
# Wave A — Tier 1A: OHLC Range Proxies, Log-HAR / HAR-RV, Eq. 44 Hybrid Combiner
# ---------------------------------------------------------------------------


def test_ohlc_range_proxies_statistical_efficiency_and_overnight_jumps():
    n = 600
    true_intra_vol = np.full(n, 0.015)
    overnight_vol = np.zeros(n)
    ohlc, ret = _simulate_intraday_ohlc(true_intra_vol, overnight_vol, n_substeps=100, seed=7)
    true_var = true_intra_vol ** 2

    rv_sq = realized_variance_proxy(ret, method="squared_returns").to_numpy()
    rv_pk = realized_variance_proxy(ohlc=ohlc, method="parkinson").to_numpy()
    rv_gk = realized_variance_proxy(ohlc=ohlc, method="garman_klass").to_numpy()
    rv_rs = realized_variance_proxy(ohlc=ohlc, method="rogers_satchell").to_numpy()

    mse_sq = float(np.mean((rv_sq - true_var) ** 2))
    mse_pk = float(np.mean((rv_pk - true_var) ** 2))
    mse_gk = float(np.mean((rv_gk - true_var) ** 2))
    mse_rs = float(np.mean((rv_rs - true_var) ** 2))

    # Range-based OHLC estimators are vastly more efficient than single squared daily returns
    assert mse_pk < 0.45 * mse_sq
    assert mse_gk < 0.35 * mse_sq
    assert mse_rs < 0.40 * mse_sq

    # With overnight jumps added, GKYZ & Yang-Zhang capture total variance (intra + overnight)
    oj_vol = np.full(n, 0.012)
    ohlc_jump, _ = _simulate_intraday_ohlc(true_intra_vol, oj_vol, n_substeps=80, seed=11)
    total_true_var = float(0.015 ** 2 + 0.012 ** 2)
    rv_gk_only = float(realized_variance_proxy(ohlc=ohlc_jump, method="garman_klass").iloc[5:].mean())
    rv_gkyz = float(realized_variance_proxy(ohlc=ohlc_jump, method="gkyz").iloc[5:].mean())
    rv_yz = float(realized_variance_proxy(ohlc=ohlc_jump, method="yang_zhang", yz_window=22).iloc[25:].mean())

    assert abs(rv_gkyz - total_true_var) < abs(rv_gk_only - total_true_var)
    assert abs(rv_yz - total_true_var) < 0.20 * total_true_var

    # Invalid OHLC (high < low) must raise ValueError
    bad_ohlc = ohlc.copy()
    bad_ohlc.iloc[10, bad_ohlc.columns.get_loc("high")] = bad_ohlc.iloc[10]["low"] * 0.95
    with pytest.raises(ValueError, match="high must be >= low"):
        realized_variance_proxy(ohlc=bad_ohlc, method="parkinson")


def test_log_har_multi_horizon_accuracy_and_zero_lookahead():
    rng = np.random.default_rng(123)
    n = 1100
    # Simulate a true 3-scale Corsi cascade (daily + weekly + monthly log-volatility factors)
    f_m = np.zeros(n)
    f_w = np.zeros(n)
    log_v = np.zeros(n)
    base_log_v = np.log(0.012 ** 2)
    for t in range(1, n):
        f_m[t] = 0.985 * f_m[t - 1] + rng.normal(0.0, 0.10)
        f_w[t] = 0.82 * f_w[t - 1] + rng.normal(0.0, 0.22)
        log_v[t] = base_log_v + 0.75 * f_m[t] + 0.55 * f_w[t] + rng.normal(0.0, 0.18)
    true_vol = np.sqrt(np.exp(log_v))
    ohlc, ret = _simulate_intraday_ohlc(true_vol, np.zeros(n), n_substeps=64, seed=99)

    har_ohlc = HarVolatility(log_space=True, asymmetric=True, min_obs=252, refit_every=21).fit(ret, ohlc=ohlc)
    garch = GarchVolatility(asymmetric=True, min_obs=252, refit_every=21).fit(ret)

    for h in (5, 22):
        # Evaluate against true forward mean variance over bars t+1 .. t+h
        true_var_s = pd.Series(true_vol ** 2, index=ret.index)
        fwd_true = pd.Series(
            [true_var_s.iloc[i + 1 : i + 1 + h].mean() for i in range(n - h)],
            index=ret.index[: n - h],
        )
        f_har = har_ohlc.forecast(h).reindex(fwd_true.index)
        f_gar = garch.forecast(h).reindex(fwd_true.index)
        eval_mask = f_har.notna() & f_gar.notna()
        q_har = qlike(np.sqrt(fwd_true[eval_mask]), f_har[eval_mask])
        q_gar = qlike(np.sqrt(fwd_true[eval_mask]), f_gar[eval_mask])
        assert q_har < q_gar, f"Expected Log-HAR+OHLC ({q_har:.4f}) to beat GARCH ({q_gar:.4f}) at horizon={h}"

    # Strict zero-look-ahead truncation test for h = 1, 5, 22
    t_cut = 650
    ret_mut = ret.copy()
    ohlc_mut = ohlc.copy()
    ret_mut.iloc[t_cut + 1 :] = -0.25
    ohlc_mut.iloc[t_cut + 1 :, ohlc_mut.columns.get_loc("high")] *= 4.0
    ohlc_mut.iloc[t_cut + 1 :, ohlc_mut.columns.get_loc("low")] *= 0.25

    har_mut = HarVolatility(log_space=True, asymmetric=True, min_obs=252, refit_every=21).fit(ret_mut, ohlc=ohlc_mut)
    for h in (1, 5, 22):
        orig_slice = har_ohlc.forecast(h).iloc[: t_cut + 1].to_numpy()
        mut_slice = har_mut.forecast(h).iloc[: t_cut + 1].to_numpy()
        np.testing.assert_allclose(orig_slice, mut_slice, rtol=0.0, atol=0.0, equal_nan=True)


def test_har_plugs_into_factor_risk_model_and_shrunk_log_variance_eq44():
    panel, _ = simulate_factor_panel(n_dates=340, n_assets=50, n_industries=3, n_styles=2, seed=17)
    frm = FactorRiskModel(
        style_factors=["style0", "style1"],
        industry_col="industry",
        weight_col="mkt_cap",
        return_col="ret",
        market_vol="log_har",
        horizon=5,
        eigen_adjust=False,
        min_history=60,
    ).fit(panel)
    assert isinstance(frm.market_vol_, HarVolatility)
    cov_last = frm.covariance(panel.index.get_level_values(0).unique()[-1])
    eigs = np.linalg.eigvalsh(cov_last.to_numpy(dtype=float))
    assert float(eigs[0]) > 0.0

    # Test Eq. 44 shrunk_log_variance_forecast: collapses on pure noise, activates on true regime signal
    rng = np.random.default_rng(314)
    n = 500
    dates = pd.bdate_range("2020-01-01", periods=n)
    g_true = rng.normal(0.0, 1.0, size=n)
    g_noise = rng.normal(0.0, 1.0, size=n)
    v_base = pd.Series(np.full(n, 0.01 ** 2), index=dates)
    # Realized variance at t+1 driven strongly by g_true[t]
    rv_real = np.empty(n, dtype=float)
    rv_real[0] = 0.01 ** 2
    rv_real[1:] = (0.01 ** 2) * np.exp(0.85 * g_true[:-1] + rng.normal(0.0, 0.25, size=n - 1))
    rv_s = pd.Series(rv_real, index=dates)

    v_hybrid_noise = shrunk_log_variance_forecast(v_base, rv_s, pd.Series(g_noise, index=dates), min_obs=120)
    v_hybrid_sig = shrunk_log_variance_forecast(v_base, rv_s, pd.Series(g_true, index=dates), min_obs=120)

    assert np.all(v_hybrid_sig.to_numpy() > 0.0)
    # Evaluate OOS QLIKE on bars >= 150 against next-bar rv_real[t+1]
    y_next = np.sqrt(rv_real[151:])
    q_base = qlike(y_next, v_base.iloc[150:-1])
    q_sig = qlike(y_next, v_hybrid_sig.iloc[150:-1])
    q_noise = qlike(y_next, v_hybrid_noise.iloc[150:-1])

    assert q_sig < 0.70 * q_base
    # Noise shrinkage gate protects baseline QLIKE from overfitting
    assert q_noise <= q_base + 0.03


# ---------------------------------------------------------------------------
# Wave A — Tier 1B: Tail-Risk (VaR, ES) & Distributional Forecast Backtesting
# ---------------------------------------------------------------------------


def test_christoffersen_fissler_ziegel_acerbi_szekely_and_crps():
    rng = np.random.default_rng(2026)
    n = 3000
    nu = 4.5
    sigma = 0.015
    scale = sigma * np.sqrt((nu - 2.0) / nu)
    r = pd.Series(rng.standard_t(df=nu, size=n) * scale, index=pd.bdate_range("2014-01-01", periods=n))

    var_true, es_true = parametric_var_es(pd.Series(sigma, index=r.index), alpha=0.05, dist="student_t", df=nu)
    var_under, es_under = parametric_var_es(pd.Series(0.68 * sigma, index=r.index), alpha=0.05, dist="normal")
    var_over, es_over = parametric_var_es(pd.Series(1.45 * sigma, index=r.index), alpha=0.05, dist="student_t", df=nu)

    # 1. Christoffersen test passes true i.i.d. Student-t VaR and rejects under-scaled VaR
    bt_true = christoffersen_var_backtest(r, var_true, alpha=0.05)
    bt_under = christoffersen_var_backtest(r, var_under, alpha=0.05)
    assert bt_true["p_uc"] > 0.05 and bt_true["p_ind"] > 0.05 and bt_true["p_cc"] > 0.05
    assert bt_under["p_uc"] < 1e-4 and bt_under["violation_ratio"] > 1.3

    # Clustered violations with exact nominal 5.0% unconditional rate: p_uc == 1.0, p_ind << 0.01
    r_clust = np.zeros(1000, dtype=float)
    # 50 violations arranged in 5 contiguous 10-day crash clusters -> exact 5% hit rate!
    for start in (50, 250, 450, 650, 850):
        r_clust[start : start + 10] = -0.05
    bt_clust = christoffersen_var_backtest(r_clust, np.full(1000, 0.02), alpha=0.05)
    assert np.isclose(bt_clust["violation_rate"], 0.05)
    assert bt_clust["p_uc"] > 0.95
    assert bt_clust["p_ind"] < 1e-6 and bt_clust["p_cc"] < 1e-6

    # 2. Fissler-Ziegel strictly consistent joint (VaR, ES) loss uniquely favors true DGP
    fz_true = fissler_ziegel_var_es_loss(r, var_true, es_true, alpha=0.05, family="fz0")
    fz_under = fissler_ziegel_var_es_loss(r, var_under, es_under, alpha=0.05, family="fz0")
    fz_over = fissler_ziegel_var_es_loss(r, var_over, es_over, alpha=0.05, family="fz0")
    assert fz_true < fz_under and fz_true < fz_over

    # Return-quantile convention gives identical FZ0 loss
    v_ret, e_ret = parametric_var_es(
        pd.Series(sigma, index=r.index), alpha=0.05, dist="student_t", df=nu, convention="return"
    )
    assert np.isclose(
        fz_true,
        fissler_ziegel_var_es_loss(r, v_ret, e_ret, alpha=0.05, convention="return", family="fz0"),
    )

    # 3. Acerbi-Szekely Z2 ES calibration test
    as_true = acerbi_szekely_es_test(r, var_true, es_true, alpha=0.05, n_boot=1000, random_state=7)
    as_under = acerbi_szekely_es_test(r, var_under, es_under, alpha=0.05, n_boot=1000, random_state=7)
    assert as_true["p_value"] > 0.05 and abs(as_true["z2_stat"]) < 0.15
    assert as_under["z2_stat"] < -0.25 and as_under["p_value_under"] < 0.01

    # 4. Pinball, Winkler interval score, and closed-form vs empirical Student-t CRPS
    pb_true = quantile_pinball_loss(r, -var_true, quantile=0.05)
    pb_bad = quantile_pinball_loss(r, -var_over, quantile=0.05)
    assert pb_true < pb_bad

    q05 = float(stats.t.ppf(0.05, df=nu) * scale)
    q95 = float(stats.t.ppf(0.95, df=nu) * scale)
    wink_true = winkler_interval_score(r, q05, q95, alpha=0.10)
    wink_narrow = winkler_interval_score(r, 0.3 * q05, 0.3 * q95, alpha=0.10)
    wink_wide = winkler_interval_score(r, 2.5 * q05, 2.5 * q95, alpha=0.10)
    assert wink_true["score"] < wink_narrow["score"] and wink_true["score"] < wink_wide["score"]
    assert abs(wink_true["coverage_error"]) < 0.02

    crps_analytic = crps_score(r.iloc[:200], mean=0.0, std=sigma, dist="student_t", df=nu)
    mc_draws = rng.standard_t(df=nu, size=(200, 4000)) * scale
    crps_emp = crps_score(r.iloc[:200], samples=mc_draws)
    assert abs(crps_analytic - crps_emp) < 2e-4


# ---------------------------------------------------------------------------
# Wave B — Tier 2A: MCS, Clark-West Nested Test, GRS & Hansen-Jagannathan
# ---------------------------------------------------------------------------


def test_model_confidence_set_clark_west_diebold_mariano_and_oos_r2():
    rng = np.random.default_rng(77)
    n = 800
    x_sig = rng.normal(0.0, 1.0, size=n)
    x_noise = rng.normal(0.0, 1.0, size=n)
    y = 0.35 * x_sig + rng.normal(0.0, 1.0, size=n)

    y_base = np.zeros(n)
    y_true_model = 0.35 * x_sig
    y_true_clone = 0.34 * x_sig + rng.normal(0.0, 0.03, size=n)
    y_overfit_noise = 0.25 * x_noise
    y_bad = -0.30 * x_sig

    losses = pd.DataFrame(
        {
            "oracle_a": (y - y_true_model) ** 2,
            "oracle_b": (y - y_true_clone) ** 2,
            "zero_bench": (y - y_base) ** 2,
            "noise_overfit": (y - y_overfit_noise) ** 2,
            "wrong_sign": (y - y_bad) ** 2,
        }
    )

    for stat in ("max", "range"):
        mcs = model_confidence_set(losses, alpha=0.10, statistic=stat, n_boot=1000, random_state=19)
        assert set(mcs.included) == {"oracle_a", "oracle_b"}
        assert "wrong_sign" in mcs.eliminated and "zero_bench" in mcs.eliminated

    # Equal Predictive Ability null: 3 models with identical expected MSE
    e1 = rng.normal(0.0, 1.0, size=500)
    epa_losses = pd.DataFrame(
        {
            "m1": (e1 + rng.normal(0.0, 0.1, size=500)) ** 2,
            "m2": (e1 + rng.normal(0.0, 0.1, size=500)) ** 2,
            "m3": (e1 + rng.normal(0.0, 0.1, size=500)) ** 2,
        }
    )
    mcs_epa = model_confidence_set(epa_losses, alpha=0.05, n_boot=1000, random_state=21)
    assert len(mcs_epa.included) == 3

    # Campbell-Thompson OOS R^2, Diebold-Mariano, and Clark-West nested test
    assert campbell_thompson_oos_r2(y, y_true_model, benchmark="zero") > 0.08
    assert campbell_thompson_oos_r2(y, y_overfit_noise, benchmark="zero") < 0.0

    dm = diebold_mariano_test(losses["oracle_a"], losses["zero_bench"], horizon=1, alternative="less")
    assert dm["dm_stat"] < -3.0 and dm["p_value"] < 0.001

    # Nested Clark-West: pure noise addition does NOT reject null, true nested signal DOES reject
    cw_noise = clark_west_nested_test(y, y_base, 0.12 * x_noise, horizon=1)
    cw_sig = clark_west_nested_test(y, y_base, y_true_model, horizon=1)
    assert cw_noise["p_value"] > 0.05
    assert cw_sig["cw_stat"] > 4.0 and cw_sig["p_value"] < 1e-4


def test_grs_spanning_and_hansen_jagannathan_distance():
    rng = np.random.default_rng(404)
    t_obs, n_assets, k_fac = 600, 12, 3
    F = rng.normal(0.0005, 0.01, size=(t_obs, k_fac))
    B = rng.normal(0.5, 0.4, size=(k_fac, n_assets))
    eps = rng.normal(0.0, 0.012, size=(t_obs, n_assets))

    # 1. Exact spanning null (alpha == 0): neither GRS nor HJ-distance rejects
    R_spanned = F @ B + eps
    grs_null = grs_spanning_test(R_spanned, F)
    hj_null = hansen_jagannathan_distance(R_spanned, F, random_state=3)
    assert grs_null["p_value"] > 0.05
    assert hj_null["p_value"] > 0.05

    # 2. Omitted priced 4th factor creates large unspanned cross-sectional pricing errors
    f_missing = rng.normal(0.004, 0.01, size=(t_obs, 1))
    b_missing = np.linspace(-1.2, 1.2, n_assets)[None, :]
    R_mispriced = R_spanned + f_missing @ b_missing

    grs_alt = grs_spanning_test(R_mispriced, F)
    hj_mis = hansen_jagannathan_distance(R_mispriced, F, random_state=3)
    hj_fixed = hansen_jagannathan_distance(R_mispriced, np.column_stack([F, f_missing]), random_state=3)

    assert grs_alt["p_value"] < 1e-4 and grs_alt["grs_stat"] > 3.0
    assert hj_mis["p_value"] < 1e-3
    assert hj_fixed["hj_distance"] < 0.45 * hj_mis["hj_distance"]


# ---------------------------------------------------------------------------
# Wave B — Tier 2B: Calibrated BL View Covariance Omega_t & AdmissibilityGate
# ---------------------------------------------------------------------------


def test_calibrated_bl_omega_cuts_turnover_on_decayed_signal():
    rng = np.random.default_rng(2027)
    n_bars = 260
    n_assets = 10
    assets = [f"A{i}" for i in range(n_assets)]
    dates = pd.bdate_range("2022-01-03", periods=n_bars)

    # Cold-start equivalence check against static Idzorek
    cal_cold = calibrate_bl_view_uncertainty([], [], np.ones(4) * 1e-4, base_confidence=0.60)
    np.testing.assert_allclose(cal_cold.effective_confidence, 0.60)
    np.testing.assert_allclose(np.diag(cal_cold.omega), ((1.0 - 0.60) / 0.60) * 1e-4)

    # Simulate regime shift: bars 0..149 signal predicts next return; bars 150..259 signal is pure noise!
    signals = pd.DataFrame(rng.normal(0.0, 1.0, size=(n_bars, n_assets)), index=dates, columns=assets)
    mkt = rng.normal(0.0003, 0.01, size=(n_bars, 1))
    rets_np = mkt + rng.normal(0.0, 0.012, size=(n_bars, n_assets))
    for t in range(150):
        if t + 1 < 150:
            rets_np[t + 1] += 0.006 * signals.iloc[t].to_numpy()
    returns = pd.DataFrame(rets_np, index=dates, columns=assets)

    opt_static = BlackLittermanOptimizer(
        view_confidence=0.75, omega_mode="idzorek", ic=0.08, max_weight=0.35
    )
    opt_adapt = BlackLittermanOptimizer(
        view_confidence=0.75,
        omega_mode="adaptive_ic",
        omega_halflife=12.0,
        omega_prior_obs=6.0,
        ic=0.08,
        max_weight=0.35,
    )

    w_prev_s = pd.Series(1.0 / n_assets, index=assets)
    w_prev_a = pd.Series(1.0 / n_assets, index=assets)
    to_static_dead: List[float] = []
    to_adapt_dead: List[float] = []
    conf_phase1: List[float] = []
    conf_phase2: List[float] = []

    for t in range(60, n_bars - 1):
        hist_ret = returns.iloc[: t + 1]
        sig_t = signals.iloc[t]
        w_s = opt_static.fit(hist_ret).transform(signals=sig_t, current_weights=w_prev_s)
        w_a = opt_adapt.fit(hist_ret).transform(signals=sig_t, current_weights=w_prev_a)

        mean_eff_conf = float(np.mean(opt_adapt.effective_view_confidence_))
        if 100 <= t < 145:
            conf_phase1.append(mean_eff_conf)
        elif t >= 195:
            conf_phase2.append(mean_eff_conf)
            to_static_dead.append(float((w_s - w_prev_s).abs().sum()))
            to_adapt_dead.append(float((w_a - w_prev_a).abs().sum()))

        w_prev_s, w_prev_a = w_s, w_a

    # Effective confidence drops sharply after the signal dies, slashing unrewarded turnover
    assert float(np.mean(conf_phase2)) < 0.30 * float(np.mean(conf_phase1))
    assert float(np.mean(to_adapt_dead)) < 0.50 * float(np.mean(to_static_dead))


def test_admissibility_gate_eq46_all_five_fail_closed_contracts():
    rng = np.random.default_rng(88)
    assets = ["E1", "E2", "E3", "E4", "E5"]
    dates = pd.bdate_range("2025-01-01", periods=120)
    returns = pd.DataFrame(rng.normal(0.0004, 0.01, size=(120, 5)), index=dates, columns=assets)

    gate = AdmissibilityGate(
        max_staleness="5D",
        min_coverage=0.80,
        max_abs_signal=10.0,
        max_cond=1e8,
        max_active_l1=0.25,
        authority_action="fallback",
    )
    opt = BlackLittermanOptimizer(
        view_confidence=0.80,
        ic=0.10,
        admissibility_gate=gate,
        use_posterior_cov=False,
    ).fit(returns)

    # Baseline equilibrium weights (signals=None)
    w_eq = BlackLittermanOptimizer(view_confidence=0.80, ic=0.10, use_posterior_cov=False).fit(returns).transform(None)

    # 1. G_info look-ahead rejection: signal timestamp in the future (> decision_time)
    sig_future = pd.Series([1.5, -1.0, 0.5, -0.5, 0.0], index=assets)
    sig_future.attrs["as_of"] = dates[-1] + pd.Timedelta(days=2)
    w_fut = opt.transform(signals=sig_future)
    assert not opt.last_gate_decision_.passed and not opt.last_gate_decision_.g_info
    np.testing.assert_allclose(w_fut.to_numpy(), w_eq.to_numpy(), atol=1e-6)

    # 2. G_type corruption rejection: +/-Inf or low coverage
    sig_inf = pd.Series([np.inf, 0.2, -0.1, 0.0, 0.3], index=assets)
    w_inf = opt.transform(signals=sig_inf)
    assert not opt.last_gate_decision_.passed and not opt.last_gate_decision_.g_type
    np.testing.assert_allclose(w_inf.to_numpy(), w_eq.to_numpy(), atol=1e-6)

    # 3. G_fin domain rejection: signal blow-up > max_abs_signal (and direct non-PSD cov check)
    sig_blowup = pd.Series([25.0, -1.0, 0.0, 0.5, -0.5], index=assets)
    w_blow = opt.transform(signals=sig_blowup)
    assert not opt.last_gate_decision_.passed and not opt.last_gate_decision_.g_fin
    np.testing.assert_allclose(w_blow.to_numpy(), w_eq.to_numpy(), atol=1e-6)

    bad_cov = np.diag([1.0, 1.0, -0.5, 1.0, 1.0])
    dec_psd = gate.validate_inputs(pd.Series(0.1, index=assets), assets, cov_matrix=bad_cov)
    assert not dec_psd.passed and not dec_psd.g_fin

    # 4. G_num ill-conditioned covariance check
    ill_cov = np.diag([1.0, 1.0, 1.0, 1.0, 1e-12])
    dec_num = gate.validate_inputs(pd.Series(0.1, index=assets), assets, cov_matrix=ill_cov)
    assert not dec_num.passed and not dec_num.g_num

    # 5. G_auth active deviation authority check: fallback vs convex trust-region clip
    sig_strong = pd.Series([4.0, -4.0, 2.0, -2.0, 0.0], index=assets)
    sig_strong.attrs["as_of"] = dates[-1]
    w_auth_fb = opt.transform(signals=sig_strong)
    assert not opt.last_gate_decision_.passed and not opt.last_gate_decision_.g_auth
    np.testing.assert_allclose(w_auth_fb.to_numpy(), w_eq.to_numpy(), atol=1e-6)

    gate_clip = AdmissibilityGate(max_active_l1=0.20, authority_action="clip")
    opt_clip = BlackLittermanOptimizer(
        view_confidence=0.80, ic=0.10, admissibility_gate=gate_clip, use_posterior_cov=False
    ).fit(returns)
    w_clipped = opt_clip.transform(signals=sig_strong)
    assert opt_clip.last_gate_decision_.passed
    assert np.isclose(float((w_clipped - w_eq).abs().sum()), 0.20, atol=1e-5)
    assert np.isclose(float(w_clipped.sum()), 1.0, atol=1e-6)

    # Staleness rejection under G_info
    sig_stale = pd.Series([0.2, -0.2, 0.1, -0.1, 0.0], index=assets)
    sig_stale.attrs["as_of"] = dates[-1] - pd.Timedelta(days=10)
    w_stale = opt.transform(signals=sig_stale)
    assert not opt.last_gate_decision_.passed and not opt.last_gate_decision_.g_info
    np.testing.assert_allclose(w_stale.to_numpy(), w_eq.to_numpy(), atol=1e-6)


def test_end_to_end_volatility_var_es_to_model_confidence_set_pipeline():
    """End-to-end E3 pipeline: compare Log-HAR, linear HAR-RV, GARCH, and constant vol via FZ0 + MCS."""
    rng = np.random.default_rng(515)
    n = 900
    f_slow = np.zeros(n)
    f_fast = np.zeros(n)
    log_v = np.zeros(n)
    for t in range(1, n):
        f_slow[t] = 0.98 * f_slow[t - 1] + rng.normal(0.0, 0.12)
        f_fast[t] = 0.75 * f_fast[t - 1] + rng.normal(0.0, 0.25)
        log_v[t] = np.log(0.014 ** 2) + 0.8 * f_slow[t] + 0.5 * f_fast[t]
    true_vol = np.sqrt(np.exp(log_v))
    ohlc, ret = _simulate_intraday_ohlc(true_vol, np.zeros(n), n_substeps=48, seed=606)

    log_har = HarVolatility(log_space=True, min_obs=200, refit_every=21).fit(ret, ohlc=ohlc)
    lin_har = HarVolatility(log_space=False, min_obs=200, refit_every=21).fit(ret, ohlc=ohlc)
    const_vol = pd.Series(float(ret.iloc[:200].std(ddof=1)) * 2.2, index=ret.index)

    # Shift 1 bar forward so forecast at t scores return at t + 1
    vol_candidates = {
        "log_har": np.sqrt(log_har.forecast(1).shift(1)),
        "lin_har": np.sqrt(lin_har.forecast(1).shift(1)),
        "misspecified_const": const_vol.shift(1),
    }
    fz_losses = {}
    exp_losses = {}
    for name, v_ser in vol_candidates.items():
        var_s, es_s = parametric_var_es(v_ser.iloc[220:], alpha=0.05, dist="normal")
        fz_losses[name] = fissler_ziegel_var_es_loss(
            ret.iloc[220:], var_s, es_s, alpha=0.05, family="fz0", return_series=True
        )
        exp_losses[name] = fissler_ziegel_var_es_loss(
            ret.iloc[220:], var_s, es_s, alpha=0.05, family="exponential", return_series=True
        )

    mcs_res = model_confidence_set(pd.DataFrame(fz_losses), alpha=0.10, n_boot=800, random_state=4)
    assert "log_har" in mcs_res.included
    assert "misspecified_const" in mcs_res.eliminated
    assert float(exp_losses["log_har"].mean()) < float(exp_losses["misspecified_const"].mean())

    # Multi-horizon DM test (horizon=5) and expanding-mean Campbell-Thompson OOS R^2
    dm5 = diebold_mariano_test(fz_losses["log_har"], fz_losses["misspecified_const"], horizon=5, alternative="less")
    assert dm5["p_value"] < 0.01
    rv_obs = realized_variance_proxy(ohlc=ohlc, method="gkyz")
    r2_exp = campbell_thompson_oos_r2(
        rv_obs.iloc[220:],
        log_har.forecast(1).shift(1).iloc[220:],
        benchmark="expanding_mean",
    )
    r2_bad = campbell_thompson_oos_r2(
        rv_obs.iloc[220:],
        (const_vol.shift(1).iloc[220:] ** 2),
        benchmark="expanding_mean",
    )
    assert r2_exp > 0.05 and r2_exp > r2_bad


def test_bl_realized_error_signal_history_factor_characteristic_and_rewind_causality():
    rng = np.random.default_rng(909)
    n_bars, n_assets = 160, 8
    assets = [f"S{i}" for i in range(n_assets)]
    dates = pd.bdate_range("2024-01-02", periods=n_bars)
    sig_good = pd.DataFrame(rng.normal(0.0, 1.0, size=(n_bars, n_assets)), index=dates, columns=assets)
    sig_dead = pd.DataFrame(rng.normal(0.0, 1.0, size=(n_bars, n_assets)), index=dates, columns=assets)

    rets = rng.normal(0.0002, 0.012, size=(n_bars, n_assets))
    rets[1:] += 0.005 * sig_good.iloc[:-1].to_numpy()
    ret_df = pd.DataFrame(rets, index=dates, columns=assets)

    # 1. Explicit signal_history warm-start in realized_error and factor_characteristic modes
    for v_mode in ("absolute", "factor_characteristic"):
        opt_good = BlackLittermanOptimizer(
            view_mode=v_mode, omega_mode="realized_error", view_confidence=0.50, omega_prior_obs=5.0, ic=0.07
        ).fit(ret_df.iloc[:120], signal_history=sig_good.iloc[:120])
        opt_good.transform(signals=sig_good.iloc[120])

        opt_dead = BlackLittermanOptimizer(
            view_mode=v_mode, omega_mode="realized_error", view_confidence=0.50, omega_prior_obs=5.0, ic=0.07
        ).fit(ret_df.iloc[:120], signal_history=sig_dead.iloc[:120])
        opt_dead.transform(signals=sig_dead.iloc[120])

        c_good = float(np.mean(opt_good.effective_view_confidence_))
        c_dead = float(np.mean(opt_dead.effective_view_confidence_))
        assert c_good > 0.45 and c_dead < 0.05, f"Failed for {v_mode}: c_good={c_good}, c_dead={c_dead}"

    # 2. Rewind causality: fitting on full sample then rewinding to t=100 discards all post-100 outcomes
    opt_seq = BlackLittermanOptimizer(omega_mode="adaptive_ic", omega_prior_obs=5.0, ic=0.07)
    for t in range(60, 140):
        opt_seq.fit(ret_df.iloc[: t + 1]).transform(signals=sig_good.iloc[t])
    # Rewind to t = 100 and check all stored completed view records have realized_time <= dates[100]
    opt_seq.fit(ret_df.iloc[:101])
    assert all(rec["realized_time"] <= dates[100] for rec in opt_seq._completed_view_records)
    assert all(pv["decision_time"] < dates[100] for pv in opt_seq._pending_views)

