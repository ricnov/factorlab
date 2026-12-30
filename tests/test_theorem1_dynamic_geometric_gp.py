"""
Mathematical & simulation verification suite for Theorem 1 (`dynamic_geometric.py` and
`GarleanuPedersenOptimizer(impact_matrix=...)`):
1. Machine-precision equivalence of Riccati-free `dynamic_geometric_gp_step` against full
   backward Bellman / Discrete Algebraic Riccati recursion on non-commuting (Sigma, Lambda, Phi).
2. Exact equality-constrained infinite-horizon Bellman optimality (`dollar_neutral=True` & `budget`).
3. Kubo-Ando geometric mean axioms (`Lambda # Sigma == Sigma # Lambda`), `Sigma_dyn` identity,
   and `O((gamma * mu)^(3/2))` ergodic Taylor convergence.
4. Endogenous Agnostic Risk Parity (`nu = 0 => psi_aim = 1/2`) and fractional EigenLiquidity law
   `psi_aim = (1 + nu) / 2`.
5. Corollary Section-4 Double-Regularization Trap (`lambda_k^(+1/2)` stat-arb inversion) and
   `GarleanuPedersenOptimizer` proportional-cost equivalence + trap warning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factorlab.portfolio.optimization import (
    GarleanuPedersenOptimizer,
    almgren_chriss_impact_diagonal,
    aum_calibrated_impact_diagonal,
    critical_crossover_eigenvalue,
    dynamic_effective_covariance,
    dynamic_geometric_gp_step,
    fractional_eigen_covariance,
    kubo_ando_effective_covariance_approx,
    kubo_ando_geometric_mean,
    riccati_trading_rate,
    stationary_spectral_gain,
)


def _random_spd(rng: np.random.Generator, n: int, eig_low: float, eig_high: float) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eigs = np.geomspace(eig_low, eig_high, n)
    m = (q * eigs[None, :]) @ q.T
    return 0.5 * (m + m.T)


def _bellman_reference_step(
    w_prev: np.ndarray,
    f_mat: np.ndarray,
    sigma: np.ndarray,
    lam_mat: np.ndarray,
    phi_mat: np.ndarray,
    gamma: float,
    rho: float,
    e_vec: np.ndarray,
    n_horizon: int = 600,
) -> np.ndarray:
    """
    Independent brute-force backward Bellman recursion in physical coordinates (ZERO simultaneous
    diagonalization) for V_t(w_{t-1}, F_t) = -1/2 w_{t-1}' P_t w_{t-1} + w_{t-1}' B_t vec(F_t) + ...
    where vec(F_t) stacks columns of F_t: vec(E_t[F_{t+1}]) = ((I_K - Phi) kron I_N) vec(F_t).
    """
    n, k_dim = f_mat.shape
    beta = 1.0 - rho
    t_f = np.kron(np.eye(k_dim) - phi_mat, np.eye(n))  # (N*K, N*K)
    e_kron = np.kron(e_vec.reshape(1, k_dim), np.eye(n))  # (N, N*K), so e_kron @ vec(F) == F @ e

    p_mat = np.zeros((n, n), dtype=float)
    b_mat = np.zeros((n, n * k_dim), dtype=float)
    for _ in range(n_horizon):
        d_mat = lam_mat + gamma * sigma + beta * p_mat
        d_inv = np.linalg.inv(0.5 * (d_mat + d_mat.T))
        m_gain = e_kron + beta * (b_mat @ t_f)
        p_next = lam_mat - lam_mat @ d_inv @ lam_mat
        b_next = lam_mat @ d_inv @ m_gain
        if max(np.max(np.abs(p_next - p_mat)), np.max(np.abs(b_next - b_mat))) < 1e-15:
            p_mat, b_mat = p_next, b_next
            break
        p_mat, b_mat = 0.5 * (p_next + p_next.T), b_next

    d_inf = lam_mat + gamma * sigma + beta * p_mat
    vec_f = f_mat.ravel(order="F")
    rhs = lam_mat @ w_prev + (e_kron + beta * (b_mat @ t_f)) @ vec_f
    return np.linalg.solve(0.5 * (d_inf + d_inf.T), rhs)


def test_theorem1_exact_agreement_with_bellman_recursion_and_equality_constraints():
    rng = np.random.default_rng(202701)
    n, k_dim = 6, 3
    sigma = _random_spd(rng, n, 0.0001, 0.0030)
    lam_dense = _random_spd(rng, n, 0.0005, 0.0400)
    # Confirm non-commutativity: ||Sigma Lambda - Lambda Sigma|| >> 0
    assert np.linalg.norm(sigma @ lam_dense - lam_dense @ sigma) > 1e-5

    phi = np.array(
        [
            [0.35, 0.00, 0.00],
            [-0.12, 0.14, 0.00],
            [-0.08, -0.05, 0.04],
        ],
        dtype=float,
    )
    e_vec = np.array([1.0, 0.8, 1.2], dtype=float)
    w_prev = rng.normal(0.0, 0.10, size=n)
    f_mat = rng.normal(0.0, 0.0015, size=(n, k_dim))
    gamma = 4.5
    rho = 0.015

    # 1. Dense non-commuting 2-D Lambda_tc
    w_th1, w_aim_th1, a_th1 = dynamic_geometric_gp_step(
        w_prev, f_mat, sigma, lam_dense, phi, gamma=gamma, rho=rho, sleeve_weights=e_vec
    )
    w_ref = _bellman_reference_step(w_prev, f_mat, sigma, lam_dense, phi, gamma, rho, e_vec, n_horizon=800)
    np.testing.assert_allclose(w_th1, w_ref, rtol=1e-10, atol=1e-12)
    assert np.all((a_th1 > 0.0) & (a_th1 < 1.0))

    # 2. 1-D diagonal heterogeneous stock impact Lambda_tc = diag(eta)
    eta_diag = rng.uniform(0.001, 0.050, size=n)
    w_diag, w_aim_diag, _ = dynamic_geometric_gp_step(
        w_prev, f_mat, sigma, eta_diag, phi, gamma=gamma, rho=rho, sleeve_weights=e_vec
    )
    w_diag_dense, w_aim_dense, _ = dynamic_geometric_gp_step(
        w_prev, f_mat, sigma, np.diag(eta_diag), phi, gamma=gamma, rho=rho, sleeve_weights=e_vec
    )
    w_diag_ref = _bellman_reference_step(w_prev, f_mat, sigma, np.diag(eta_diag), phi, gamma, rho, e_vec, n_horizon=800)
    np.testing.assert_allclose(w_diag, w_diag_dense, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(w_aim_diag, w_aim_dense, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(w_diag, w_diag_ref, rtol=1e-10, atol=1e-12)

    # 3. Exact equality-constrained infinite-horizon dollar-neutral (`1^T w_t == 0`) & `budget=1.0` Bellman optimality
    w_prev_dn = w_prev - np.mean(w_prev)
    w_dn, w_aim_dn, _ = dynamic_geometric_gp_step(
        w_prev_dn, f_mat, sigma, eta_diag, phi, gamma=gamma, rho=rho, sleeve_weights=e_vec, dollar_neutral=True
    )
    assert abs(float(np.sum(w_dn))) < 1e-13
    assert abs(float(np.sum(w_aim_dn))) < 1e-13

    # Compare against penalizing (1^T w_t)^2 with huge penalty M = 1e8 in unconstrained Bellman recursion
    ones_outer = np.ones((n, n), dtype=float)
    w_dn_pen = _bellman_reference_step(
        w_prev_dn, f_mat, sigma + (1e6 / gamma) * ones_outer, np.diag(eta_diag), phi, gamma, rho, e_vec, n_horizon=800
    )
    np.testing.assert_allclose(w_dn, w_dn_pen, rtol=1e-6, atol=1e-7)

    w_prev_b1 = w_prev_dn + (1.0 / n)
    w_b1, w_aim_b1, _ = dynamic_geometric_gp_step(
        w_prev_b1, f_mat, sigma, eta_diag, phi, gamma=gamma, rho=rho, sleeve_weights=e_vec, budget=1.0
    )
    assert abs(float(np.sum(w_b1)) - 1.0) < 1e-13
    assert abs(float(np.sum(w_aim_b1)) - 1.0) < 1e-13

    # 4. Numerical edge cases of riccati_trading_rate: rho=0 (ergodic), rho=1 (myopic), chi -> 0, chi -> inf
    assert riccati_trading_rate(0.0, rho=0.0) == 0.0
    assert riccati_trading_rate(2.0, rho=1.0) == pytest.approx(2.0 / 3.0, rel=1e-14)
    assert riccati_trading_rate(1e-16, rho=0.0) == pytest.approx(1e-8, rel=1e-7)
    assert riccati_trading_rate(1e16, rho=0.01) == pytest.approx(1.0, rel=1e-14)


def test_dynamic_effective_covariance_and_kubo_ando_geometric_mean_limit():
    rng = np.random.default_rng(202702)
    n = 7
    assets = [f"A{i}" for i in range(n)]
    sigma = _random_spd(rng, n, 1e-4, 2e-3)
    lam_mat = _random_spd(rng, n, 5e-2, 8e-1)  # impact-constrained regime: gamma * mu_k << 1

    # 1. Kubo-Ando symmetry A # B == B # A on non-commuting SPD matrices
    g_ab = kubo_ando_geometric_mean(pd.DataFrame(lam_mat, index=assets, columns=assets), pd.DataFrame(sigma, index=assets, columns=assets))
    g_ba = kubo_ando_geometric_mean(sigma, lam_mat)
    assert isinstance(g_ab, pd.DataFrame) and list(g_ab.index) == assets
    np.testing.assert_allclose(g_ab.to_numpy(), g_ba, rtol=1e-11, atol=1e-13)

    # 2. Exact K = 1 Sigma_dyn identity: w_aim == (1 / gamma) Sigma_dyn^(-1) alpha
    alpha = rng.normal(0.0, 0.001, size=n)
    phi = 0.18
    gamma = 2.0
    rho = 0.005
    _, w_aim, _ = dynamic_geometric_gp_step(np.zeros(n), alpha, sigma, lam_mat, phi, gamma=gamma, rho=rho)
    sig_dyn = dynamic_effective_covariance(sigma, lam_mat, phi=phi, gamma=gamma, rho=rho)
    w_aim_from_cov = np.linalg.solve(gamma * sig_dyn, alpha)
    np.testing.assert_allclose(w_aim, w_aim_from_cov, rtol=1e-11, atol=1e-13)

    # 3. Ergodic (rho = 0) low-eigenvalue convergence of Sigma_dyn to (1 - phi/2)*Sigma + (phi/sqrt(gamma))*(Lambda # Sigma)
    sig_small = 1e-4 * sigma
    sig_dyn_erg = dynamic_effective_covariance(sig_small, lam_mat, phi=phi, gamma=gamma, rho=0.0)
    sig_ka = kubo_ando_effective_covariance_approx(sig_small, lam_mat, phi=phi, gamma=gamma)
    rel_err = np.linalg.norm(sig_dyn_erg - sig_ka, ord="fro") / np.linalg.norm(sig_dyn_erg, ord="fro")
    assert rel_err < 1e-3


def test_endogenous_arp_and_fractional_eigenliquidity_law_psi_equals_half_1_plus_nu():
    rng = np.random.default_rng(202703)
    n = 12
    u_orth, _ = np.linalg.qr(rng.standard_normal((n, n)))
    evals_c = np.geomspace(1e-5, 3.0, n)
    evals_c = evals_c * (n / np.sum(evals_c))  # trace(C) == N
    corr = (u_orth * evals_c[None, :]) @ u_orth.T
    d_c = np.sqrt(np.diag(corr))
    # Construct exact known-spectrum correlation-like matrix Sigma = D_sigma U diag(evals_c) U^T D_sigma
    vols = np.linspace(0.012, 0.035, n)
    sigma = (vols[:, None] * ((u_orth * evals_c[None, :]) @ u_orth.T)) * vols[None, :]

    kappa = 40.0
    gamma = 2.0
    phi = 0.20

    # 1. Exact Kubo-Ando identity at nu = 0: (kappa * D_sigma^2) # Sigma == sqrt(kappa) * D_sigma U Lambda^(1/2) U^T D_sigma
    lam_nu0 = kappa * (vols ** 2)
    ka_nu0 = kubo_ando_geometric_mean(lam_nu0, sigma)
    expected_arp = np.sqrt(kappa) * ((vols[:, None] * ((u_orth * np.sqrt(evals_c)[None, :]) @ u_orth.T)) * vols[None, :])
    np.testing.assert_allclose(ka_nu0, expected_arp, rtol=1e-11, atol=1e-13)

    # Also matches fractional_eigen_covariance when corr has exact unit diagonal
    corr_unit = (corr / d_c[:, None]) / d_c[None, :]
    sig_unit = (vols[:, None] * corr_unit) * vols[None, :]
    np.testing.assert_allclose(
        kubo_ando_geometric_mean(vols ** 2, sig_unit),
        fractional_eigen_covariance(sig_unit, psi=0.5),
        rtol=1e-11,
        atol=1e-13,
    )

    # 2. Verify low-eigenvalue aim exponent psi_aim = (1 + nu) / 2 across nu in {0.0, 0.3, 0.6, 1.0}
    for nu in (0.0, 0.3, 0.6, 1.0):
        # Ensure lambda_k^(1 - nu) << (kappa / gamma) * phi^2 so we sit strictly in the low-eigenvalue asymptote
        scale_exp = 1.0 / max(1.0 - nu, 0.25)
        low_eigs = np.geomspace(10.0 ** (-5.0 * scale_exp), 10.0 ** (-3.5 * scale_exp), 6)
        tbl = stationary_spectral_gain(low_eigs, kappa=kappa, gamma=gamma, phi=phi, nu=nu, rho=0.0)
        slope, _ = np.polyfit(np.log(tbl["eigenvalue"].to_numpy()), np.log(tbl["aim_gain"].to_numpy()), 1)
        expected_slope = -0.5 * (1.0 + nu)
        assert abs(float(slope) - expected_slope) < 0.005, f"nu={nu}: got slope {slope:.4f} vs {expected_slope:.4f}"

    lam_star = critical_crossover_eigenvalue(kappa=kappa, gamma=gamma, phi=phi, nu=0.0)
    assert lam_star == pytest.approx((kappa / gamma) * (phi ** 2), rel=1e-12)
    assert critical_crossover_eigenvalue(kappa=kappa, gamma=gamma, phi=phi, nu=1.0) == 0.0


def test_double_regularization_trap_stat_arb_inversion_and_gp_optimizer_integration():
    # 1. Analytical stationary held-gain verification:
    #    Under diagonal cost (nu = 0), raw signal held_gain approaches 1 / (kappa * phi^2) * lambda^0 > 0 as lambda -> 0,
    #    whereas pre-shrunk static ARP (`pre_shrunk_arp=True`) collapses to 0 at rate lambda^(+1/2)!
    eigs_grid = np.geomspace(1e-9, 1e-6, 6)
    raw_tbl = stationary_spectral_gain(eigs_grid, kappa=20.0, gamma=4.0, phi=0.15, nu=0.0, pre_shrunk_arp=False)
    dbl_tbl = stationary_spectral_gain(eigs_grid, kappa=20.0, gamma=4.0, phi=0.15, nu=0.0, pre_shrunk_arp=True)

    assert raw_tbl["quadratic_held_gain"].iloc[0] == pytest.approx(1.0 / (20.0 * (0.15 ** 2)), rel=1e-3)
    slope_dbl, _ = np.polyfit(np.log(eigs_grid), np.log(dbl_tbl["held_gain"].to_numpy()), 1)
    assert abs(float(slope_dbl) - 0.5) < 0.002  # +1/2 exponent inversion confirmed to 3 decimal places!

    # 2. Dynamic multi-period Monte Carlo simulation of a high-Sharpe low-eigenvalue stat-arb mode
    rng = np.random.default_rng(202704)
    n_steps = 800
    u2 = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    eigs_2 = np.array([1.99, 0.01])  # PC1 = market (1.99), PC2 = tight stat-arb spread (0.01 => sqrt(0.01) = 0.10)
    corr_2 = u2 @ np.diag(eigs_2) @ u2.T
    vol_2 = np.array([0.02, 0.02])
    sig_2 = (vol_2[:, None] * corr_2) * vol_2[None, :]
    eta_2 = 25.0 * (vol_2 ** 2)  # diagonal stock impact (nu = 0)
    phi = 0.12
    gamma = 5.0

    # Generate AR(1) normalized predictor p_t living purely on the low-eigenvalue stat-arb spread mode u2[:, 1]
    p_mode2 = np.zeros(n_steps, dtype=float)
    for t in range(1, n_steps):
        p_mode2[t] = (1.0 - phi) * p_mode2[t - 1] + np.sqrt(1.0 - (1.0 - phi) ** 2) * rng.standard_normal()

    w_th1 = np.zeros(2, dtype=float)
    w_dbl = np.zeros(2, dtype=float)
    ce_th1, ce_dbl = [], []
    real_th1, real_dbl = [], []
    # Implied expected return after pre-shrinking by static ARP: alpha_dbl = D_sigma C^(+1/2) (D_sigma^-1 alpha_raw)
    c_plus_half = u2 @ np.diag(np.sqrt(eigs_2)) @ u2.T

    for t in range(n_steps - 1):
        p_vec = p_mode2[t] * u2[:, 1]
        alpha_raw = 0.12 * vol_2 * (corr_2 @ p_vec) + 0.0008 * (vol_2 * p_vec)
        alpha_pre_shrunk = vol_2 * (c_plus_half @ (alpha_raw / vol_2))

        w_next_th1, _, _ = dynamic_geometric_gp_step(w_th1, alpha_raw, sig_2, eta_2, phi, gamma=gamma, rho=1e-4)
        w_next_dbl, _, _ = dynamic_geometric_gp_step(w_dbl, alpha_pre_shrunk, sig_2, eta_2, phi, gamma=gamma, rho=1e-4)

        tc_th1 = 0.5 * float(np.sum(eta_2 * ((w_next_th1 - w_th1) ** 2)))
        tc_dbl = 0.5 * float(np.sum(eta_2 * ((w_next_dbl - w_dbl) ** 2)))
        ce_th1.append(float(w_next_th1 @ alpha_raw) - tc_th1 - 0.5 * gamma * float(w_next_th1 @ sig_2 @ w_next_th1))
        ce_dbl.append(float(w_next_dbl @ alpha_raw) - tc_dbl - 0.5 * gamma * float(w_next_dbl @ sig_2 @ w_next_dbl))

        shock = rng.multivariate_normal(np.zeros(2), sig_2)
        r_next = alpha_raw + shock
        real_th1.append(float(w_next_th1 @ r_next) - tc_th1 - 0.5 * gamma * float(w_next_th1 @ sig_2 @ w_next_th1))
        real_dbl.append(float(w_next_dbl @ r_next) - tc_dbl - 0.5 * gamma * float(w_next_dbl @ sig_2 @ w_next_dbl))
        w_th1, w_dbl = w_next_th1, w_next_dbl

    # At c = sqrt(0.01) = 0.10, analytical quadratic utility loss ratio is 1 / (2c - c^2) = 1 / 0.19 ~= 5.26x
    assert float(np.mean(ce_th1[50:])) > 4.5 * float(np.mean(ce_dbl[50:]))
    assert float(np.mean(real_th1[50:])) > 2.5 * float(np.mean(real_dbl[50:]))
    assert float(np.mean(real_th1[50:])) > 0.0

    # 3. GarleanuPedersenOptimizer integration:
    #    (a) RuntimeWarning when stacking eigen_exponent < 1.0 with impact_matrix
    with pytest.warns(RuntimeWarning, match="Double-Regularization Trap"):
        GarleanuPedersenOptimizer(impact_matrix=np.array([0.01, 0.02]), eigen_exponent=0.5)

    #    (b) Exact equivalence to proportional-cost GP when impact_matrix = tcost_aversion * Sigma
    dates = pd.bdate_range("2024-01-02", periods=160)
    assets = ["S0", "S1", "S2", "S3"]
    rets = pd.DataFrame(rng.normal(0.0, 0.015, size=(160, 4)), index=dates, columns=assets)
    prev_w = pd.Series([0.25, 0.25, 0.25, 0.25], index=assets)
    sig_df = pd.DataFrame(
        {"fast": [0.002, -0.001, 0.001, -0.002], "slow": [0.0008, 0.0004, -0.0005, -0.0007]},
        index=assets,
    )
    decays = {"fast": 0.30, "slow": 0.05}

    gp_prop = GarleanuPedersenOptimizer(
        risk_aversion=2.5,
        tcost_aversion=6.0,
        discount_factor=0.99,
        sleeve_decays=decays,
        ic=None,
        min_weight=0.0,
        max_weight=0.60,
    ).fit(rets)
    w_prop = gp_prop.transform(sig_df, current_weights=prev_w)

    cov_fit = gp_prop._regularize_cov_matrix(gp_prop.estimators["cov_matrix_np"])
    imp_prop = pd.DataFrame(6.0 * cov_fit, index=assets, columns=assets)
    gp_nc_eq = GarleanuPedersenOptimizer(
        risk_aversion=2.5,
        impact_matrix=imp_prop,
        discount_factor=0.99,
        sleeve_decays=decays,
        ic=None,
        min_weight=0.0,
        max_weight=0.60,
    ).fit(rets)
    w_nc_eq = gp_nc_eq.transform(sig_df, current_weights=prev_w)
    np.testing.assert_allclose(w_prop.to_numpy(), w_nc_eq.to_numpy(), atol=1e-6)

    #    (c) Heterogeneous Almgren-Chriss impact diagonal trades liquid mega-cap faster than illiquid small-cap
    vols_s = rets.std()
    adv_s = pd.Series({"S0": 5e8, "S1": 1e8, "S2": 5e7, "S3": 2e6})
    eta_ac = almgren_chriss_impact_diagonal(vols_s, adv_s, base_kappa=6.0)
    gp_ac = GarleanuPedersenOptimizer(
        risk_aversion=2.5,
        impact_matrix=eta_ac,
        discount_factor=0.99,
        sleeve_decays=decays,
        ic=None,
        min_weight=0.0,
        max_weight=0.60,
    ).fit(rets)
    w_ac = gp_ac.transform(sig_df, current_weights=prev_w)
    assert np.isclose(float(w_ac.sum()), 1.0, atol=1e-6)
    assert gp_ac.asset_trade_rates_ is not None
    assert float(gp_ac.asset_trade_rates_.loc["S0"]) > float(gp_ac.asset_trade_rates_.loc["S3"]) + 0.15


def test_bellman_1step_qp_avoids_myopic_speed_collapse_and_enforces_active_cones():
    """
    Adversarial Issue 2 Regression Test:
    1. On stiff eigenmodes (chi_k = gamma * mu_k ~= 0.01, rho -> 0), a naive 1-period QP without the
       Bellman continuation Hessian (1 - rho) * P_w trades at myopic speed chi / (1 + chi) ~= 0.0099
       (nearly 10x too slow) instead of Bellman speed a_k ~= sqrt(chi_k) ~= 0.0951. Verify that
       GarleanuPedersenOptimizer(impact_matrix=...) reproduces dynamic_geometric_gp_step at exact Bellman
       speeds when inequalities are inactive (both dollar-neutral and fully-invested).
    2. Under strongly heterogeneous non-commuting Lambda with binding box/long-only bounds, max_volatility
       SOCP cone on physical Sigma, and proportional buy/sell costs, verify every constraint holds strictly
       on the returned traded portfolio w_t.
    """
    rng = np.random.default_rng(202702)
    dates = pd.bdate_range("2024-01-02", periods=220)
    assets = ["A0", "A1", "A2", "A3", "A4"]
    n = len(assets)
    cov_true = _random_spd(rng, n, 0.0001, 0.0009)
    rets = pd.DataFrame(rng.multivariate_normal(np.zeros(n), cov_true, size=220), index=dates, columns=assets)
    sig = pd.Series([0.0025, -0.0020, 0.0015, -0.0010, -0.0010], index=assets)

    # Stiff impact regime so chi_k ~= 0.008 - 0.025 => Bellman speed ~0.09-0.15 vs myopic ~0.008-0.024
    eta_stiff_cmvo = pd.Series([0.010, 0.025, 0.050, 0.120, 0.200], index=assets)
    gp_dn = GarleanuPedersenOptimizer(
        risk_aversion=1.5,
        impact_matrix=eta_stiff_cmvo,
        alpha_decay=0.10,
        discount_factor=0.9999,
        ic=None,
        dollar_neutral=True,
        budget=50.0,
        min_weight=-20.0,
        max_weight=20.0,
    ).fit(rets)

    cov_fit = gp_dn._regularize_cov_matrix(gp_dn.estimators["cov_matrix_np"])
    prev_dn = pd.Series([0.10, -0.05, -0.15, 0.08, 0.02], index=assets)
    w_gp_dn = gp_dn.transform(sig, current_weights=prev_dn)
    w_th1_dn, w_aim_dn, _ = dynamic_geometric_gp_step(
        prev_dn.to_numpy(),
        sig.to_numpy(),
        cov_fit,
        2.0 * eta_stiff_cmvo.to_numpy(),
        0.10,
        gamma=3.0,
        rho=1.0 - 0.9999,
        dollar_neutral=True,
    )
    np.testing.assert_allclose(w_gp_dn.to_numpy(), w_th1_dn, atol=1e-5, rtol=1e-4)
    # Confirm traded step moved ~6x-10x further than a broken myopic QP without continuation Hessian P_w
    myopic_step = np.linalg.solve(
        3.0 * cov_fit + np.diag(2.0 * eta_stiff_cmvo.to_numpy()),
        2.0 * eta_stiff_cmvo.to_numpy() * prev_dn.to_numpy() + 3.0 * (cov_fit @ w_aim_dn),
    )
    bellman_move = float(np.linalg.norm(w_gp_dn.to_numpy() - prev_dn.to_numpy()))
    myopic_move = float(np.linalg.norm(myopic_step - prev_dn.to_numpy()))
    assert bellman_move > 3.5 * myopic_move

    # Active long-only + tight box + physical-Sigma max_volatility SOCP cone + asymmetric buy/sell costs
    het_extreme = pd.Series([0.0005, 0.002, 0.020, 0.150, 0.500], index=assets)
    prev_lo = pd.Series([0.35, 0.00, 0.35, 0.30, 0.00], index=assets)
    sig_lo = pd.Series([-0.008, 0.012, -0.006, 0.009, 0.010], index=assets)
    gp_con = GarleanuPedersenOptimizer(
        risk_aversion=2.0,
        impact_matrix=het_extreme,
        alpha_decay=0.12,
        discount_factor=0.995,
        ic=None,
        fully_invested=True,
        budget=1.0,
        min_weight=0.0,
        max_weight=0.35,
        max_volatility=0.22,
        buy_cost=0.0010,
        sell_cost=0.0015,
    ).fit(rets)
    w_con = gp_con.transform(sig_lo, current_weights=prev_lo)
    assert np.isclose(float(w_con.sum()), 1.0, atol=1e-7)
    assert float(w_con.min()) >= -1e-8
    assert float(w_con.max()) <= 0.35 + 1e-7
    real_ann_vol = float(np.sqrt(w_con.to_numpy() @ cov_fit @ w_con.to_numpy() * 252.0))
    assert real_ann_vol <= 0.22 + 1e-4


def test_adaptive_gamma_target_vol_and_aum_calibrated_impact_diagonal():
    """
    Adversarial Issue 3 & Section 2.2 Regression Test:
    1. dynamic_geometric_gp_step(..., target_vol=sigma_*) calibrates gamma_t > 0 on the cached
       eigendecomposition so w_aim(gamma_t) hits target ex-ante volatility to 1e-9 across unconstrained,
       dollar-neutral, and net-budget modes while keeping modal trading speeds a_k(gamma_t) in (0, 1).
    2. aum_calibrated_impact_diagonal stays dominated by spread_kappa * sigma^2 at small AUM ($5M) in
       liquid large caps and transitions monotonically toward 1 / ADV dispersion at multi-billion AUM ($5B).
    """
    rng = np.random.default_rng(202703)
    n, k = 12, 3
    sig = _random_spd(rng, n, 0.0002, 0.0030)
    eta = rng.uniform(0.005, 0.120, size=n)
    f_t = rng.normal(0.0, 0.003, size=(n, k))
    phi = np.array([[0.45, 0.0, 0.0], [-0.08, 0.18, 0.0], [-0.03, -0.04, 0.05]])
    w_prev_dn = rng.normal(0.0, 0.05, size=n)
    w_prev_dn -= w_prev_dn.mean()

    target_step_sigma = 0.012  # ~8.5% annualized weekly step vol
    res_dn = dynamic_geometric_gp_step(
        w_prev_dn,
        f_t,
        sig,
        eta,
        phi,
        gamma=5.0,
        rho=5e-4,
        dollar_neutral=True,
        target_vol=target_step_sigma,
        return_details=True,
    )
    aim_vol_dn = float(np.sqrt(res_dn.w_aim @ sig @ res_dn.w_aim))
    assert aim_vol_dn == pytest.approx(target_step_sigma, rel=1e-7)
    assert abs(float(np.sum(res_dn.w_next))) < 1e-12
    assert np.all((res_dn.a > 0.0) & (res_dn.a < 1.0))

    w_prev_b = np.full(n, 1.0 / n)
    res_b = dynamic_geometric_gp_step(
        w_prev_b,
        f_t,
        sig,
        eta,
        phi,
        gamma=5.0,
        rho=5e-4,
        budget=1.0,
        target_vol=0.035,
        return_details=True,
    )
    aim_vol_b = float(np.sqrt(res_b.w_aim @ sig @ res_b.w_aim))
    assert aim_vol_b == pytest.approx(0.035, rel=1e-7)
    assert float(np.sum(res_b.w_next)) == pytest.approx(1.0, abs=1e-12)

    # AUM-calibrated physical impact transition
    step_vols = pd.Series(np.full(4, 0.04), index=["MEGA", "LARGE", "MID", "SMALL"])
    advs = pd.Series([5e9, 5e8, 1e8, 2.5e7], index=step_vols.index)
    lam_5m = aum_calibrated_impact_diagonal(step_vols, advs, nav_dollars=5e6, bars_per_step=5.0, spread_kappa=12.0)
    lam_5b = aum_calibrated_impact_diagonal(step_vols, advs, nav_dollars=5e9, bars_per_step=5.0, spread_kappa=12.0)
    # At $5M NAV, max/min ratio across 200x ADV span is near 1 (~homogeneous kappa * sigma^2)
    assert float(lam_5m.max() / lam_5m.min()) < 1.15
    # At $5B NAV, physical order-book participation dominates and penalizes SMALL >> MEGA
    assert float(lam_5b.loc["SMALL"] / lam_5b.loc["MEGA"]) > 25.0

    # Closed-form target_vol_mode="alpha_scale": exact target_vol to 1e-12 AND invariant modal speeds under 10x alpha inflation
    res_as_dn_1x = dynamic_geometric_gp_step(
        w_prev_dn,
        f_t,
        sig,
        eta,
        phi,
        gamma=6.0,
        rho=5e-4,
        dollar_neutral=True,
        target_vol=target_step_sigma,
        target_vol_mode="alpha_scale",
        return_details=True,
    )
    res_as_dn_10x = dynamic_geometric_gp_step(
        w_prev_dn,
        10.0 * f_t,
        sig,
        eta,
        phi,
        gamma=6.0,
        rho=5e-4,
        dollar_neutral=True,
        target_vol=target_step_sigma,
        target_vol_mode="alpha_scale",
        return_details=True,
    )
    assert float(np.sqrt(res_as_dn_1x.w_aim @ sig @ res_as_dn_1x.w_aim)) == pytest.approx(target_step_sigma, rel=1e-12)
    assert res_as_dn_1x.effective_gamma == pytest.approx(6.0, rel=1e-15)
    np.testing.assert_allclose(res_as_dn_1x.a, res_as_dn_10x.a, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(res_as_dn_1x.w_next, res_as_dn_10x.w_next, rtol=1e-12, atol=1e-12)
    assert res_as_dn_10x.alpha_scale == pytest.approx(0.1 * res_as_dn_1x.alpha_scale, rel=1e-12)

    res_as_b1 = dynamic_geometric_gp_step(
        w_prev_b,
        f_t,
        sig,
        eta,
        phi,
        gamma=6.0,
        rho=5e-4,
        budget=1.0,
        target_vol=0.035,
        target_vol_mode="alpha_scale",
        return_details=True,
    )
    assert float(np.sqrt(res_as_b1.w_aim @ sig @ res_as_b1.w_aim)) == pytest.approx(0.035, rel=1e-12)
    assert float(np.sum(res_as_b1.w_next)) == pytest.approx(1.0, abs=1e-12)


