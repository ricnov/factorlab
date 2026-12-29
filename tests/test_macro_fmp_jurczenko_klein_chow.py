"""
Validation suite for Jurczenko & Teiletche (2020 / 2023, SSRN #3363598)
PC-IV and Supervised Target-PCA Macro Factor-Mimicking Portfolios (MFMPs)
and Klein & Chow (2013) Symmetric Orthogonal R^2 Systematic Risk Decomposition.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factorlab.portfolio.construction import (
    FMP,
    MacroFMP,
    PortfolioAnalysis,
    bai_ng_num_factors,
    lowdin_orthogonalize,
)


def test_pc_iv_eliminates_eiv_attenuation_bias_and_preserves_fmp_invariants():
    """PC-IV recovers true loadings and avoids weight blowup under noisy macro surprises."""
    rng = np.random.default_rng(2020)
    t_total = 260
    t_train = 180
    n_assets = 10
    dates = pd.date_range("2004-01-31", periods=t_total, freq="ME")
    assets = [f"ETF_{i}" for i in range(n_assets)]

    # True latent macro innovations (Growth, Inflation)
    f_true = rng.normal(0.0, 0.015, size=(t_total, 2))
    B_true = np.column_stack(
        [
            np.linspace(1.4, -0.6, n_assets),
            np.array([-0.7, -0.5, 1.3, 1.1, 0.9, -0.4, 0.2, -0.8, 0.6, 0.1]),
        ]
    )
    ret_np = f_true @ B_true.T + rng.normal(0.0, 0.008, size=(t_total, n_assets))

    # Observable macro surprises have heavy measurement noise (SNR = 0.25 -> 5x OLS attenuation!)
    f_obs_np = f_true + rng.normal(0.0, 0.030, size=(t_total, 2))

    ret_df = pd.DataFrame(ret_np, index=dates, columns=assets)
    f_obs_df = pd.DataFrame(f_obs_np, index=dates, columns=["Growth", "Inflation"])

    # Verify Bai & Ng (2002) factor count recovery on standardized training returns
    z_train = (ret_np[:t_train] - ret_np[:t_train].mean(0)) / ret_np[:t_train].std(0)
    k_hat = bai_ng_num_factors(z_train, min_factors=1)
    assert k_hat in {2, 3}

    fmp_ols_gls = FMP(ret_df.iloc[:t_train], f_obs_df.iloc[:t_train], method="ml").fit()
    fmp_pciv = FMP(ret_df.iloc[:t_train], f_obs_df.iloc[:t_train], method="pc-iv", n_pc="bai_ng").fit()

    # 1. PC-IV strongly reduces errors-in-variables beta attenuation MSE vs classical first-pass OLS
    mse_b_ols = float(np.mean((fmp_ols_gls.betas.to_numpy() - B_true) ** 2))
    mse_b_pciv = float(np.mean((fmp_pciv.betas.to_numpy() - B_true) ** 2))
    assert mse_b_pciv < 0.25 * mse_b_ols

    # 2. PC-IV avoids inverse-attenuation portfolio leverage explosion and beats GLS-CSR out of sample
    w_gls = fmp_ols_gls.weights.to_numpy()
    w_pciv = fmp_pciv.weights.to_numpy()
    assert float(np.linalg.norm(w_pciv)) < 0.45 * float(np.linalg.norm(w_gls))

    oos_ret = ret_np[t_train:]
    oos_true = f_true[t_train:]
    oos_mse_gls = float(np.mean((oos_ret @ w_gls - oos_true) ** 2))
    oos_mse_pciv = float(np.mean((oos_ret @ w_pciv - oos_true) ** 2))
    assert oos_mse_pciv < 0.35 * oos_mse_gls

    # 3. Exact FMP structural invariants: W' B == I_K, dollar_neutral 1' W == 0, and 1e-5 scale invariance
    np.testing.assert_allclose(w_pciv.T @ fmp_pciv.betas.to_numpy(), np.eye(2), atol=1e-6)

    fmp_dn = FMP(
        ret_df.iloc[:t_train],
        f_obs_df.iloc[:t_train],
        method="pc-iv",
        normalize_weights="dollar_neutral",
        orthogonalize=True,
    ).fit()
    np.testing.assert_allclose(fmp_dn.weights.sum(axis=0).to_numpy(), 0.0, atol=1e-10)

    fmp_scaled = FMP(
        ret_df.iloc[:t_train] * 1e-5,
        f_obs_df.iloc[:t_train] * 1e-5,
        method="pc-iv",
    ).fit()
    np.testing.assert_allclose(w_pciv, fmp_scaled.weights.to_numpy(), rtol=1e-4, atol=1e-5)


def test_target_pca_lasso_iv_recovers_localized_weak_macro_factor_missed_by_unsupervised_pca():
    """Supervised Target-PCA isolates inflation-sensitive base assets when equity PCs dominate total variance."""
    rng = np.random.default_rng(3363598)
    t_total, t_train = 240, 160
    dates = pd.date_range("2005-01-31", periods=t_total, freq="ME")

    # 14 noisy equity sector portfolios driven by 2 strong orthogonal equity factors + 2 dedicated inflation-hedge ETFs
    eq_names = [f"EQ_SEC_{i}" for i in range(14)]
    inf_names = ["TIPS", "COMMODITY"]
    all_assets = eq_names + inf_names

    f_eq = rng.normal(0.0, 0.045, size=(t_total, 2))
    b_eq = np.column_stack([np.ones(14), np.linspace(-1.2, 1.2, 14)])
    r_eq = f_eq @ b_eq.T + rng.normal(0.0, 0.015, size=(t_total, 14))

    f_inf_true = rng.normal(0.0, 0.012, size=t_total)
    b_inf = np.array([1.25, 1.40])
    r_inf = np.outer(f_inf_true, b_inf) + rng.normal(0.0, 0.004, size=(t_total, 2))

    ret_df = pd.DataFrame(np.hstack([r_eq, r_inf]), index=dates, columns=all_assets)
    # Noisy observable inflation surprise
    inf_obs = pd.DataFrame(
        {"Inflation": f_inf_true + rng.normal(0.0, 0.018, size=t_total)},
        index=dates,
    )

    # Unsupervised PC-IV with n_pc=2 extracts only the 2 dominant equity PCs -> misses localized Inflation!
    fmp_unsup = FMP(ret_df.iloc[:t_train], inf_obs.iloc[:t_train], method="pc-iv", n_pc=2).fit()
    fmp_target = FMP(ret_df.iloc[:t_train], inf_obs.iloc[:t_train], method="target-pca", n_pc=1).fit()

    selected = set(fmp_target.selected_assets_["Inflation"])
    # LASSO subset selection must discover the true inflation-hedging base assets
    assert {"TIPS", "COMMODITY"}.issubset(selected)

    oos_ret = ret_df.iloc[t_train:].to_numpy()
    oos_true = f_inf_true[t_train:]
    pred_unsup = (oos_ret @ fmp_unsup.weights.to_numpy()).ravel()
    pred_target = (oos_ret @ fmp_target.weights.to_numpy()).ravel()

    corr_unsup = abs(float(np.corrcoef(pred_unsup, oos_true)[0, 1]))
    corr_target = float(np.corrcoef(pred_target, oos_true)[0, 1])
    assert corr_target > 0.80 and corr_target > corr_unsup + 0.35


def test_macro_fmp_mixed_frequency_daily_projection_and_publication_lag_causality():
    """MacroFMP projects monthly macro surprises onto daily ETF returns without release look-ahead."""
    rng = np.random.default_rng(777)
    daily_dates = pd.bdate_range("2018-01-02", "2024-12-31")
    n_days = len(daily_dates)
    assets = ["EQUITY", "GOVT_BOND", "TIPS", "CREDIT", "GOLD", "COMMODITY"]

    # Daily correlated latent Growth & Inflation innovations (corr ~ 0.40)
    z1 = rng.normal(0.0, 0.004, size=n_days)
    z2 = 0.40 * z1 + np.sqrt(1.0 - 0.16) * rng.normal(0.0, 0.004, size=n_days)
    f_daily = np.column_stack([z1, z2])
    B_daily = np.array(
        [
            [1.4, -0.3],
            [-0.7, -0.8],
            [-0.1, 0.9],
            [0.9, -0.2],
            [0.1, 1.1],
            [0.8, 1.3],
        ]
    )
    r_daily_np = f_daily @ B_daily.T + rng.normal(0.0, 0.003, size=(n_days, len(assets)))
    daily_ret = pd.DataFrame(r_daily_np, index=daily_dates, columns=assets)

    # Monthly observable macro surprises (sum of daily latent shocks + measurement noise)
    macro_m = (
        pd.DataFrame(f_daily, index=daily_dates, columns=["Growth", "Inflation"])
        .resample("ME")
        .sum()
    )
    macro_m += rng.normal(0.0, 0.010, size=macro_m.shape)

    # Pass daily_ret directly as base_returns with 15-day publication lag and 1% monthly target_vol
    mfmp = MacroFMP(
        macro_m,
        daily_ret,
        method="target-pca",
        orthogonalize=True,
        target_vol=0.01,
        publication_lag="15D",
    )
    daily_mfmp = mfmp.get_mfmp(frequency="daily", window_type="expanding", window_size=24)
    monthly_mfmp = mfmp.get_mfmp(frequency="monthly", window_type="expanding", window_size=24)

    assert len(daily_mfmp) > 800
    assert len(monthly_mfmp) > 40
    assert list(daily_mfmp.columns) == ["Growth", "Inflation"]
    # Orthogonalized macro factors have exact zero sample correlation on full fit
    mfmp_fixed = MacroFMP(macro_m, daily_ret, method="target-pca", orthogonalize=True).fit()
    orth_corr = mfmp_fixed.orthogonal_factors_.corr().iloc[0, 1]
    assert abs(float(orth_corr)) < 1e-10

    # Strict publication-lag zero-look-ahead test:
    # Macro observation for 2022-06-30 with publication_lag="15D" becomes available on 2022-07-15
    # (tradeable starting strictly AFTER 2022-07-15, i.e., from 2022-07-18 onward).
    cutoff_period = pd.Timestamp("2022-06-30")
    release_day = cutoff_period + pd.Timedelta("15D")  # 2022-07-15

    macro_mut = macro_m.copy()
    macro_mut.loc[macro_mut.index >= cutoff_period] = -99.0
    daily_mut = daily_ret.copy()
    daily_mut.loc[daily_mut.index > release_day] *= -5.0

    mfmp_mut = MacroFMP(
        macro_mut,
        daily_mut,
        method="target-pca",
        orthogonalize=True,
        target_vol=0.01,
        publication_lag="15D",
    )
    daily_mfmp_mut = mfmp_mut.get_mfmp(frequency="daily", window_type="expanding", window_size=24)

    # Every daily MFMP return on or before 2022-07-15 must be 100% unchanged!
    pre_orig = daily_mfmp.loc[daily_mfmp.index <= release_day]
    pre_mut = daily_mfmp_mut.loc[daily_mfmp_mut.index <= release_day]
    pd.testing.assert_frame_equal(pre_orig, pre_mut, check_exact=False, rtol=1e-12, atol=1e-12)
    # While post-release days reflect the mutated June macro surprise
    post_day = daily_mfmp.index[daily_mfmp.index > release_day][5]
    assert not np.allclose(daily_mfmp.loc[post_day].to_numpy(), daily_mfmp_mut.loc[post_day].to_numpy())


def test_klein_chow_2013_orthogonal_r2_risk_decomposition_nonnegativity_and_order_invariance():
    """Klein & Chow (2013) R^2 shares are strictly >= 0, sum to R^2, and are order- & scale-invariant."""
    rng = np.random.default_rng(2013)
    n = 400
    idx = pd.bdate_range("2022-01-03", periods=n)

    f1 = rng.normal(0.0, 0.015, size=n)
    # Highly correlated f2 (rho ~ 0.80) and f3 (rho ~ 0.60)
    f2 = 0.80 * f1 + 0.60 * rng.normal(0.0, 0.015, size=n)
    f3 = 0.50 * f1 + 0.40 * f2 + 0.70 * rng.normal(0.0, 0.015, size=n)

    # Portfolio loads positively on f1 and negatively on correlated f2 so raw Euler attribution goes negative!
    port_a = 1.5 * f1 - 0.5 * f2 + 0.3 * f3 + rng.normal(0.0, 0.008, size=n)
    port_b = -0.4 * f1 + 1.2 * f2 + 0.8 * f3 + rng.normal(0.0, 0.010, size=n)

    rets = pd.DataFrame({"PortA": port_a, "PortB": port_b}, index=idx)
    facs = pd.DataFrame({"MKT": f1, "SMB": f2, "HML": f3}, index=idx)

    pa = PortfolioAnalysis(rets, facs)
    euler = pa.risk_attribution()
    # Confirm raw Euler has a negative variance share on SMB for PortA due to factor collinearity
    assert float(euler.loc["PortA", "SMB"]) < 0.0

    kc = pa.klein_chow_risk_decomposition()
    for p_name in ("PortA", "PortB"):
        shares = kc.loc[p_name, ["MKT", "SMB", "HML"]].to_numpy(dtype=float)
        assert np.all(shares >= 0.0)
        assert np.isclose(float(np.sum(shares)), float(kc.loc[p_name, "systematic_r2"]), atol=1e-12)
        assert np.isclose(float(kc.loc[p_name, "systematic_r2"]), float(pa._r2[p_name]), atol=1e-10)
        assert np.isclose(
            float(kc.loc[p_name, "systematic_r2"] + kc.loc[p_name, "idiosyncratic"]),
            1.0,
            atol=1e-12,
        )

    # 1. Order-permutation invariance (democratic Schweinler-Wigner / Löwdin property)
    perm_cols = ["HML", "MKT", "SMB"]
    kc_perm = PortfolioAnalysis(rets, facs[perm_cols]).klein_chow_risk_decomposition()
    pd.testing.assert_frame_equal(
        kc[["MKT", "SMB", "HML", "systematic_r2", "idiosyncratic"]],
        kc_perm[["MKT", "SMB", "HML", "systematic_r2", "idiosyncratic"]],
        check_exact=False,
        rtol=1e-11,
        atol=1e-12,
    )

    # 2. Unit-rescaling invariance across 1e8 factor unit spread
    facs_scaled = facs.copy()
    facs_scaled["MKT"] *= 1e5
    facs_scaled["HML"] *= 1e-3
    kc_scaled = PortfolioAnalysis(rets, facs_scaled).klein_chow_risk_decomposition()
    pd.testing.assert_frame_equal(
        kc[["MKT", "SMB", "HML", "systematic_r2", "idiosyncratic"]],
        kc_scaled[["MKT", "SMB", "HML", "systematic_r2", "idiosyncratic"]],
        check_exact=False,
        rtol=1e-10,
        atol=1e-11,
    )

    # 3. Direct PortfolioAnalysis(orthogonalize=True) produces identical risk_attribution to klein_chow_risk_decomposition
    pa_orth = PortfolioAnalysis(rets, facs, orthogonalize=True)
    euler_orth = pa_orth.risk_attribution()
    pd.testing.assert_frame_equal(
        euler_orth[["MKT", "SMB", "HML", "idiosyncratic", "ann_vol"]],
        kc[["MKT", "SMB", "HML", "idiosyncratic", "ann_vol"]],
        check_exact=False,
        rtol=1e-11,
        atol=1e-12,
    )
    assert np.allclose(lowdin_orthogonalize(facs).std().to_numpy(), facs.std().to_numpy(), rtol=1e-12)
