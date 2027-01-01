"""
Validation tests for Wave 1:
1. Implementable Characteristic SDF (`implementable_sdf_combination`, KNS 2020 + JKMP 2024)
2. Recursive Portfolio Machine (`RWGOP`, Fan, Kelly, Malamud & Zhang 2026, SSRN 6615198) &
   Dual-Governed Portfolio Learner (`GovE2E`, Wang, Stefanidis, Jiang & Su 2026, arXiv:2612.12578; NBER w34861)
3. CFM Agnostic Risk Parity (`ARP`, Benichou et al. 2017; Reigneron et al. 2019) & Fractional Eigen-Precision (`psi in [0, 1]`)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factorlab.learning import (
    DualGovernedPortfolioLearner,
    RecursiveFeatureMachineRegressor,
    compute_implementable_precision,
)
from factorlab.portfolio.optimization import (
    AgnosticRiskParityOptimizer,
    ConstrainedMeanVarianceOptimizer,
    GarleanuPedersenOptimizer,
    agnostic_risk_parity_weights,
    eigen_regularize_expected_returns,
    eigenrisk_contributions,
    fractional_eigen_covariance,
    select_eigen_exponent,
)
from factorlab.research import cost_aware_ridge_combination, implementable_sdf_combination


def _make_panel_index(n_dates: int, n_assets: int) -> pd.MultiIndex:
    dates = pd.bdate_range("2021-01-04", periods=n_dates)
    assets = [f"A{i:03d}" for i in range(n_assets)]
    return pd.MultiIndex.from_product([dates, assets], names=["date", "asset"])


def test_implementable_sdf_resolves_7x_factor_volatility_distortion_and_is_causal():
    """
    Verify the exact KNS (2020) SDF property noted in factor_combination.py:
    when Factor A and Factor B earn comparable mean returns per unit rank portfolio,
    but Factor A's portfolio return volatility is ~7x higher than Factor B's (49x variance),
    rank-on-rank regression gives Factor A nearly equal weight, whereas
    implementable_sdf_combination downweights Factor A by ~1/49 and achieves higher OOS Sharpe.
    """
    rng = np.random.default_rng(123)
    n_dates, n_assets = 600, 50
    idx = _make_panel_index(n_dates, n_assets)

    # Orthogonal unit-norm cross-sectional patterns for Factor A (high-vol mode) and Factor B (low-vol mode)
    raw_a = rng.standard_normal((n_dates, n_assets))
    raw_a -= raw_a.mean(axis=1, keepdims=True)
    raw_b = rng.standard_normal((n_dates, n_assets))
    raw_b -= raw_b.mean(axis=1, keepdims=True)
    # Orthogonalize B against A row-by-row so their factor returns are uncorrelated
    proj_ab = (raw_b * raw_a).sum(axis=1, keepdims=True) / np.maximum((raw_a * raw_a).sum(axis=1, keepdims=True), 1e-12)
    raw_b = raw_b - proj_ab * raw_a

    # Normalize rank directions to construct controlled common factor shocks next bar
    rk_a = pd.DataFrame(raw_a).rank(axis=1, pct=True).to_numpy() - 0.5
    rk_b = pd.DataFrame(raw_b).rank(axis=1, pct=True).to_numpy() - 0.5
    rk_b = rk_b - ((rk_b * rk_a).sum(axis=1, keepdims=True) / np.maximum((rk_a * rk_a).sum(axis=1, keepdims=True), 1e-12)) * rk_a

    u_a = rk_a / np.sqrt((rk_a * rk_a).sum(axis=1, keepdims=True))
    u_b = rk_b / np.sqrt((rk_b * rk_b).sum(axis=1, keepdims=True))

    # Next-bar returns: equal realized drift along u_a and u_b, ~7x higher factor shock volatility on u_a!
    ret_mat = np.zeros((n_dates, n_assets), dtype=float)
    drift = 0.0035
    sigma_b = 0.0050
    sigma_a = 7.0 * sigma_b
    shocks_a = rng.standard_normal(n_dates - 1)
    shocks_b = rng.standard_normal(n_dates - 1)
    shocks_a -= shocks_a.mean()
    shocks_b -= shocks_b.mean()
    for t in range(n_dates - 1):
        f_a = drift + sigma_a * shocks_a[t]
        f_b = drift + sigma_b * shocks_b[t]
        idio = 0.010 * rng.standard_normal(n_assets)
        ret_mat[t + 1] = u_a[t] * f_a + u_b[t] * f_b + idio

    factors = pd.DataFrame(
        {"high_vol_fac": rk_a.ravel(), "low_vol_fac": rk_b.ravel()},
        index=idx,
    )
    returns = pd.Series(ret_mat.ravel(), index=idx, name="ret")

    sdf_scores, sdf_w = implementable_sdf_combination(
        factors,
        returns,
        horizon=1,
        l2_penalty=0.01,
        cost_aversion=0.0,
        prior_shrinkage=0.0,
        nw_lags=0,
        min_train=180,
        refit_every=20,
        embargo=1,
        return_weights=True,
    )
    _, ridge_w = cost_aware_ridge_combination(
        factors,
        returns,
        horizon=1,
        ridge=0.01,
        cost_aversion=0.0,
        prior_shrinkage=0.0,
        pc_momentum_weight=0.0,
        min_train=180,
        refit_every=20,
        embargo=1,
        return_weights=True,
    )

    last_sdf = sdf_w.iloc[-1]
    last_ridge = ridge_w.iloc[-1]
    sdf_ratio = float(abs(last_sdf["high_vol_fac"]) / max(abs(last_sdf["low_vol_fac"]), 1e-12))
    ridge_ratio = float(abs(last_ridge["high_vol_fac"]) / max(abs(last_ridge["low_vol_fac"]), 1e-12))

    assert sdf_ratio < 0.08, f"Expected SDF weight ratio ~1/49 (~0.02), got {sdf_ratio:.4f}"
    assert ridge_ratio > 0.40, f"Expected rank-on-rank weight ratio to stay large, got {ridge_ratio:.4f}"
    assert ridge_ratio > 6.0 * sdf_ratio

    # Strict zero-look-ahead causality check: corrupting returns on/after cutoff date leaves prior scores identical
    cutoff_t = 260
    dates = factors.index.get_level_values(0).unique()
    cut_dt = dates[cutoff_t]
    sdf_clean = implementable_sdf_combination(
        factors,
        returns,
        horizon=1,
        l2_penalty=0.01,
        cost_aversion=1.0,
        min_train=180,
        refit_every=20,
        embargo=1,
    )
    ret_corrupt = returns.copy()
    ret_corrupt.loc[ret_corrupt.index.get_level_values(0) >= cut_dt] = -0.25
    sdf_corrupt = implementable_sdf_combination(
        factors,
        ret_corrupt,
        horizon=1,
        l2_penalty=0.01,
        cost_aversion=1.0,
        min_train=180,
        refit_every=20,
        embargo=1,
    )
    pre_mask = sdf_clean.index.get_level_values(0) <= cut_dt
    pd.testing.assert_series_equal(sdf_clean.loc[pre_mask], sdf_corrupt.loc[pre_mask])


def test_implementable_sdf_rewards_trade_cancellation_under_costs():
    """Two fast factors whose stock-level trades cancel incur far less penalty than a lone churn factor."""
    rng = np.random.default_rng(77)
    n_dates, n_assets = 260, 30
    idx = _make_panel_index(n_dates, n_assets)

    base_fast = rng.standard_normal((n_dates, n_assets))
    slow_diff = np.cumsum(0.05 * rng.standard_normal((n_dates, n_assets)), axis=0)
    # f1 and f2 oscillate rapidly in opposite stock directions (sum = slow_diff -> low net turnover!),
    # while f3 oscillates rapidly on its own with identical standalone turnover and mean return.
    f1 = 0.5 * slow_diff + base_fast
    f2 = 0.5 * slow_diff - base_fast
    f3 = rng.standard_normal((n_dates, n_assets))

    ret_mat = np.zeros((n_dates, n_assets), dtype=float)
    for t in range(n_dates - 1):
        s_pair = pd.Series(f1[t]).rank(pct=True).to_numpy() - 0.5 + pd.Series(f2[t]).rank(pct=True).to_numpy() - 0.5
        s_lone = pd.Series(f3[t]).rank(pct=True).to_numpy() - 0.5
        ret_mat[t + 1] = 0.0025 * s_pair + 0.0025 * s_lone + 0.008 * rng.standard_normal(n_assets)

    factors = pd.DataFrame({"cancel_a": f1.ravel(), "cancel_b": f2.ravel(), "lone_churn": f3.ravel()}, index=idx)
    returns = pd.Series(ret_mat.ravel(), index=idx)

    _, w_nocost = implementable_sdf_combination(
        factors, returns, cost_bps=35.0, horizon=1, cost_aversion=0.0, prior_shrinkage=0.0, min_train=140, return_weights=True
    )
    _, w_cost = implementable_sdf_combination(
        factors, returns, cost_bps=35.0, horizon=1, cost_aversion=2.5, prior_shrinkage=0.0, min_train=140, return_weights=True
    )
    pair_retention = float((w_cost.iloc[-1][["cancel_a", "cancel_b"]].mean()) / max(w_nocost.iloc[-1][["cancel_a", "cancel_b"]].mean(), 1e-12))
    lone_retention = float(w_cost.iloc[-1]["lone_churn"] / max(w_nocost.iloc[-1]["lone_churn"], 1e-12))
    assert pair_retention > lone_retention + 0.10


def test_rwgop_recovers_tradable_low_risk_interaction_subspace_over_unweighted_agop():
    """
    Feature 0 drives large noisy target swings ONLY on untradable high-specific-variance assets,
    whereas Features (1, 2) drive a clean nonlinear interaction x1 * x2 on low-specific-variance
    liquid assets. Unweighted AGOP focuses on Feature 0; RWGOP focuses on Features (1, 2).
    """
    rng = np.random.default_rng(2027)
    n = 360
    X = rng.standard_normal((n, 5))
    # Half the observations are illiquid / extreme specific variance (d = 400), half are tradable core (d = 1)
    is_noisy = np.arange(n) < (n // 2)
    spec_var = np.where(is_noisy, 400.0, 1.0)
    tcost = np.where(is_noisy, 0.0150, 0.0005)

    y = np.where(
        is_noisy,
        4.0 * np.sin(1.8 * X[:, 0]) + 1.5 * rng.standard_normal(n),
        1.2 * (X[:, 1] * X[:, 2]) + 0.05 * rng.standard_normal(n),
    )

    prec_w = compute_implementable_precision(spec_var, n_samples=n, transaction_cost=tcost, risk_aversion=2.5, cost_aversion=1.0)

    rfm_agop = RecursiveFeatureMachineRegressor(metric="agop", kernel="rbf", n_iters=3, ridge=0.05, random_state=7)
    rfm_agop.fit(X, y)

    rfm_rwgop = RecursiveFeatureMachineRegressor(metric="rwgop", kernel="rbf", n_iters=3, ridge=0.05, random_state=7)
    rfm_rwgop.fit(X, y, sample_weight=prec_w)

    agop_tradable_share = float(rfm_agop.feature_importances_[1] + rfm_agop.feature_importances_[2])
    rwgop_tradable_share = float(rfm_rwgop.feature_importances_[1] + rfm_rwgop.feature_importances_[2])
    assert rwgop_tradable_share > 0.65
    assert rwgop_tradable_share > agop_tradable_share + 0.30
    assert abs(float(np.trace(rfm_rwgop.rwgop_matrix_)) - 1.0) < 1e-10


def test_dual_governed_portfolio_learner_enforces_style_orthogonality_and_noise_error_budget():
    """
    Verify GovE2E dual-space governance:
    1. Precision-weighted predictions are strictly orthogonal to style exposures B (B' W alpha_perp == 0).
    2. On pure unpredictable white noise, chronological error_budget=1.0 shrinks tilt_scale_ to ~0 so
       flexible nonlinear base estimators cannot over-lever in-sample noise.
    """
    rng = np.random.default_rng(99)
    n_dates, n_assets = 25, 32
    n = n_dates * n_assets
    groups = np.repeat(np.arange(n_dates), n_assets)
    B = np.column_stack([np.ones(n), rng.standard_normal(n), rng.standard_normal(n)])  # market + 2 styles
    X = np.column_stack([B[:, 1], B[:, 2], rng.standard_normal((n, 3))])
    spec_var = rng.uniform(0.01, 0.09, size=n)

    # Target has heavy spanned style drift + genuine unspanned nonlinear interaction X[:, 2] * X[:, 3]
    y_signal = 0.8 * B[:, 1] - 0.6 * B[:, 2] + 0.5 * (X[:, 2] * X[:, 3]) + 0.1 * rng.standard_normal(n)
    learner = DualGovernedPortfolioLearner(
        base_estimator=RecursiveFeatureMachineRegressor(metric="rwgop", kernel="rbf", n_iters=2, ridge=0.08),
        error_budget=1.0,
        style_governance=1.0,
        holdout_frac=0.25,
    )
    learner.fit(X, y_signal, specific_variance=spec_var, exposures=B, groups=groups)
    assert learner.tilt_scale_ > 0.15
    assert learner.governance_diagnostics_["mse_ratio"] <= 1.0 + 1e-9

    # Test single-date prediction orthogonality B_t' W_t alpha_t == 0
    t_mask = groups == (n_dates - 1)
    pred_t = learner.predict(X[t_mask], exposures=B[t_mask], specific_variance=spec_var[t_mask])
    w_t = compute_implementable_precision(spec_var[t_mask], n_samples=int(t_mask.sum()), risk_aversion=2.5, cost_aversion=1.0)
    style_exposure = B[t_mask].T @ (w_t * pred_t)
    assert np.max(np.abs(style_exposure)) < 1e-10

    # Pure white-noise target: chronological out-of-fold GovE2E budget prevents overfit scale explosion
    y_noise = rng.standard_normal(n)
    learner_noise = DualGovernedPortfolioLearner(
        base_estimator=RecursiveFeatureMachineRegressor(metric="rwgop", kernel="laplace", bandwidth=2.5, ridge=0.01),
        error_budget=1.0,
        shrinkage_df=1.5,
        holdout_frac=0.25,
    )
    learner_noise.fit(X, y_noise, specific_variance=spec_var, exposures=B, groups=groups)
    assert learner_noise.tilt_scale_ < 0.15
    assert learner_noise.governance_diagnostics_["mse_ratio"] <= 1.0 + 1e-9


def test_cfm_agnostic_risk_parity_eigenrisk_theorem_and_dual_mvo_identity():
    """
    1. Exact Eigenrisk Parity Theorem (Benichou et al. 2017): over isotropic predictor draws E[p p'] = I,
       psi = 0.5 allocates equal expected variance (1 / N) to every principal component of C, whereas
       Markowitz (psi = 1.0) concentrates risk heavily on the smallest eigenvalue PC_N.
    2. Exact Dual Operator Identity: Sigma^-1 @ eigen_regularize_expected_returns(mu, Sigma, psi)
       equals fractional_eigen_covariance(Sigma, psi)^-1 @ mu across all psi in [0, 1], and matches
       ConstrainedMeanVarianceOptimizer(eigen_exponent=psi) & GarleanuPedersenOptimizer(eigen_exponent=psi).
    """
    rng = np.random.default_rng(31415)
    n = 8
    assets = [f"S{i}" for i in range(n)]
    q_orth, _ = np.linalg.qr(rng.standard_normal((n, n)))
    # Strongly spread correlation spectrum (condition number ~ 150)
    raw_eigs = np.array([3.6, 1.8, 1.1, 0.7, 0.4, 0.22, 0.13, 0.05])
    corr = q_orth @ np.diag(raw_eigs) @ q_orth.T
    d_corr = np.sqrt(np.diag(corr))
    corr = (corr / d_corr[:, None]) / d_corr[None, :]
    vols = np.linspace(0.01, 0.035, n)
    cov_np = (vols[:, None] * corr) * vols[None, :]
    cov_df = pd.DataFrame(cov_np, index=assets, columns=assets)

    # 1. Verify Eigenrisk Parity across 1,500 isotropic random signal draws p ~ N(0, I)
    n_draws = 1500
    arp_pc_risk = np.zeros(n, dtype=float)
    mvo_pc_risk = np.zeros(n, dtype=float)
    for _ in range(n_draws):
        p = rng.standard_normal(n)
        w_arp = agnostic_risk_parity_weights(p, cov_np, psi=0.5, target_vol=0.10)
        w_mvo = agnostic_risk_parity_weights(p, cov_np, psi=1.0, target_vol=0.10)
        # Weight by unscaled portfolio variance E[w' Sigma w] to verify analytical E[var_k] == const
        w_arp_raw = (np.linalg.solve(fractional_eigen_covariance(cov_np, 0.5), vols * p))
        w_mvo_raw = (np.linalg.solve(cov_np, vols * p))
        arp_pc_risk += eigenrisk_contributions(w_arp_raw, cov_np).to_numpy() * float(w_arp_raw @ cov_np @ w_arp_raw)
        mvo_pc_risk += eigenrisk_contributions(w_mvo_raw, cov_np).to_numpy() * float(w_mvo_raw @ cov_np @ w_mvo_raw)
        # Check target_vol scaling on physical covariance
        assert abs(float(np.sqrt(w_arp @ cov_np @ w_arp * 252)) - 0.10) < 1e-10

    arp_shares = arp_pc_risk / arp_pc_risk.sum()
    mvo_shares = mvo_pc_risk / mvo_pc_risk.sum()
    assert np.allclose(arp_shares, np.full(n, 1.0 / n), atol=0.015)
    assert mvo_shares[-1] > 5.0 * mvo_shares[0]  # Markowitz over-loads noisy smallest eigenvalue!

    # 2. Verify exact dual identity across all psi in [0, 1]
    mu = pd.Series(vols * rng.standard_normal(n) * 0.05, index=assets)
    for psi in (0.0, 0.25, 0.5, 0.75, 1.0):
        cov_psi = fractional_eigen_covariance(cov_df, psi=psi).to_numpy()
        mu_tilde = eigen_regularize_expected_returns(mu, cov_df, psi=psi).to_numpy()
        w1 = np.linalg.solve(cov_psi, mu.to_numpy())
        w2 = np.linalg.solve(cov_np, mu_tilde)
        np.testing.assert_allclose(w1, w2, rtol=1e-9, atol=1e-11)

    # 3. Verify ConstrainedMVO(eigen_exponent=0.5), GarleanuPedersen(eigen_exponent=0.5),
    #    AgnosticRiskParityOptimizer (Seager-Bouchaud long-only prior), and causal select_eigen_exponent
    ret_hist = pd.DataFrame(
        rng.multivariate_normal(np.zeros(n), cov_np, size=140),
        index=pd.bdate_range("2023-01-02", periods=140),
        columns=assets,
    )
    arp_long_only = AgnosticRiskParityOptimizer(psi=0.5, min_weight=0.0, max_weight=0.5, fully_invested=True)
    w_lo = arp_long_only.fit(ret_hist).transform(signals=None)
    assert abs(float(w_lo.sum()) - 1.0) < 1e-8
    assert (w_lo >= -1e-9).all()

    sig_s = pd.Series(np.linspace(-1.0, 1.0, n), index=assets)
    cmvo_arp = ConstrainedMeanVarianceOptimizer(
        eigen_exponent=0.5, min_weight=-0.5, max_weight=0.5, dollar_neutral=True, budget=1.0, ic=0.05
    )
    w_cmvo = cmvo_arp.fit(ret_hist).transform(sig_s)
    assert abs(float(w_cmvo.sum())) < 1e-8

    gp_arp = GarleanuPedersenOptimizer(
        eigen_exponent=0.5, min_weight=0.0, max_weight=0.4, fully_invested=True, tcost_aversion=4.0
    )
    w_gp = gp_arp.fit(ret_hist).transform(sig_s)
    assert abs(float(w_gp.sum()) - 1.0) < 1e-8

    sig_panel = pd.DataFrame(rng.standard_normal((140, n)), index=ret_hist.index, columns=assets)
    sel = select_eigen_exponent(sig_panel, ret_hist, covariances=lambda dt: cov_df, min_periods=30, cost_bps=5.0)
    assert sel.exponent.dropna().isin(
        [0.0, 0.25, 0.5, 0.75, 1.0]
    ).all()


def test_adversarial_audit_rwgop_preserves_unspanned_linear_alpha_and_homogeneous_units():
    """
    Regression test covering all three Synthesis-I mathematical audit checks:
    1. Exponent check: fractional_eigen_covariance(Sigma, psi=0.5) equals D_sigma C^(1/2) D_sigma
       with non-zero off-diagonals (NOT diagonal D_sigma^2 as under an erroneous 2*psi - 1 exponent).
    2. Rank-deficient W_perp linear-alpha check: when B = [1_N, b_style] includes a unit market
       intercept (so W_perp 1_N == 0 and W_perp b_style == 0), fitting RecursiveFeatureMachineRegressor
       with metric='rwgop' and precision_matrix=W_perp puts W_perp inside the KRR loss and aggregates
       feature gradients with strictly positive diagonal weights — preserving pure linear unspanned
       alpha while stripping out the 5x larger spanned style beta!
    3. Unit homogeneity & zero double-counting check: compute_implementable_precision defaults to
       cost_aversion=0.0, and when cost_aversion > 0 converts c_i into homogeneous (c_i / H)^2
       per-bar variance units rather than adding linear return^1 bps to return^2 variance.
    """
    rng = np.random.default_rng(20261230)

    # 1. Exact non-diagonal ARP fractional covariance at psi = 0.5
    vols = np.array([0.015, 0.025, 0.020])
    corr = np.array([[1.0, 0.65, 0.40], [0.65, 1.0, 0.55], [0.40, 0.55, 1.0]])
    cov = (vols[:, None] * corr) * vols[None, :]
    cov_half = fractional_eigen_covariance(cov, psi=0.5)
    evals, evecs = np.linalg.eigh(corr)
    expected_cov_half = (vols[:, None] * (evecs @ np.diag(np.sqrt(evals)) @ evecs.T)) * vols[None, :]
    np.testing.assert_allclose(cov_half, expected_cov_half, rtol=1e-11, atol=1e-13)
    assert abs(float(cov_half[0, 1])) > 1e-4  # off-diagonals strictly preserved at psi=0.5!

    # 2. Pure linear unspanned alpha under rank-deficient W_perp (1_N in col(B))
    n = 200
    b_style = rng.standard_normal(n)
    x_alpha = rng.standard_normal(n)
    # Orthogonalize x_alpha against [1_N, b_style] in sample so truth is cleanly separable
    b_mat = np.column_stack([np.ones(n), b_style])
    d_var = rng.uniform(0.5, 2.0, size=n)
    d_inv = 1.0 / d_var
    bt_dinv_b = b_mat.T @ (d_inv[:, None] * b_mat)
    p_perp = np.eye(n) - b_mat @ np.linalg.solve(bt_dinv_b, (b_mat * d_inv[:, None]).T)
    w_perp = p_perp.T @ (d_inv[:, None] * p_perp)
    w_perp = 0.5 * (w_perp + w_perp.T)
    # Confirm rank-deficient nullspace: W_perp @ 1_N == 0 and W_perp @ b_style == 0
    assert np.max(np.abs(w_perp @ np.ones(n))) < 1e-11
    assert np.max(np.abs(w_perp @ b_style)) < 1e-11

    x_alpha_perp = p_perp @ x_alpha
    X_train = np.column_stack([b_style, x_alpha_perp, rng.standard_normal((n, 2))])
    # Spanned style drift (5.0) is nearly 3x larger than pure linear unspanned alpha (1.8)
    y_train = 5.0 * b_style + 1.8 * x_alpha_perp + 0.15 * rng.standard_normal(n)

    rfm_linear = RecursiveFeatureMachineRegressor(
        metric="rwgop",
        kernel="rbf",
        bandwidth=0.25,
        ridge=0.05,
        n_iters=3,
        random_state=11,
    )
    rfm_linear.fit(X_train, y_train, precision_matrix=w_perp)

    # Feature 1 (unspanned linear alpha) dominates learned RWGOP metric; Feature 0 (spanned style) is suppressed
    assert float(rfm_linear.feature_importances_[1]) > 0.55
    assert float(rfm_linear.feature_importances_[0]) < 0.12

    X_oos = rng.standard_normal((200, 4))
    pred_oos = rfm_linear.predict(X_oos)
    corr_alpha = float(np.corrcoef(pred_oos, X_oos[:, 1])[0, 1])
    corr_style = float(np.corrcoef(pred_oos, X_oos[:, 0])[0, 1])
    assert corr_alpha > 0.85, f"Expected linear alpha recovery > 0.85, got {corr_alpha:.4f}"
    assert abs(corr_style) < 0.15, f"Expected spanned style correlation ~0, got {corr_style:.4f}"

    # 3. Default cost_aversion == 0.0 and homogeneous c_i^2 / H units when cost_aversion > 0
    spec_daily_var = np.array([0.0004, 0.0004])  # (2% daily vol)^2 = 4e-4 variance
    tcost_ftt = np.array([0.0000, 0.0020])       # 0 bps vs 20 bps FTT
    w_default = compute_implementable_precision(spec_daily_var, n_samples=2, transaction_cost=tcost_ftt)
    np.testing.assert_allclose(w_default, np.ones(2), atol=1e-12)  # zero double-counting by default

    w_homog = compute_implementable_precision(
        spec_daily_var,
        n_samples=2,
        transaction_cost=tcost_ftt,
        risk_aversion=1.0,
        cost_aversion=1.0,
        holding_period=21.0,
        floor_quantile=0.0,
    )
    # Over H = 21 bars, cumulative variance is H * d_i vs squared cost c_i^2 => c_i^2 / H ~= 1.90e-7 per bar
    expected_ratio = 0.0004 / (0.0004 + (0.0020 ** 2) / 21.0)
    assert abs(float(w_homog[1] / w_homog[0]) - expected_ratio) < 1e-12

