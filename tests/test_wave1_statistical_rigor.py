"""
Tests and pre-registered validation gates for Wave 1 integrations:
  - Jacquier et al. (2025, 2026) Bayesian selected Sharpe posterior & alpha decay
  - Qu, Chen & Wang (2026) causal AR(1) pre-whitening, retirement e-detector & online e-BH
  - Ivo Welch (2025) multi-horizon compounded risk-reward tradeoffs
  - Bilokon (2025) attribution-based residual decomposition & overfitting detection
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factorlab.analytics.capital import growth_optimal_volatility, horizon_compounded_metrics
from factorlab.research.anytime import (
    betting_test,
    online_ebh_discoveries,
    prewhiten_causal_ar1,
    retirement_betting_test,
)
from factorlab.research.overfitting import residual_attribution_overfitting
from factorlab.research.sharpe_statistics import (
    bayesian_selected_sharpe,
    bayesian_selected_sharpe_table,
    linear_signal_oos_sharpe_decay,
)
from factorlab.research.signal_trial import SignalTrial, TrialData, TrialSignal


def test_linear_signal_oos_sharpe_decay_double_descent_and_optimal_ridge():
    # At P = T (c = 1), ridgeless OLS OOS Sharpe collapses to 0 while optimal ridge rescues it
    at_peak = linear_signal_oos_sharpe_decay(r2_true=0.10, n_features=200, n_obs=200, ridge=0.0)
    assert at_peak["true_sharpe"] > 5.0
    assert at_peak["expected_oos_sharpe"] == 0.0

    rescued = linear_signal_oos_sharpe_decay(
        r2_true=0.10, n_features=200, n_obs=200, ridge=at_peak["optimal_ridge"]
    )
    assert rescued["expected_oos_sharpe"] > 0.3 * rescued["true_sharpe"]
    assert 0.0 < rescued["retention_ratio"] < 1.0
    assert rescued["expected_is_sharpe"] > rescued["expected_oos_sharpe"]

    zero_skill = linear_signal_oos_sharpe_decay(r2_true=0.0, n_features=20, n_obs=250, ridge=1.0)
    assert zero_skill["true_sharpe"] == 0.0 and zero_skill["expected_oos_sharpe"] == 0.0


def test_bayesian_selected_sharpe_moments_selection_and_decay():
    base = bayesian_selected_sharpe(sharpe=1.5, n_obs=504, prior_sd=0.4, alpha_decay=1.0)
    # Non-normal negative skew + fat tails + positive AR(1) widen SE and shrink harder toward 0
    heavy = bayesian_selected_sharpe(
        sharpe=1.5, n_obs=504, skew=-1.0, kurtosis=8.0, autocorr=0.25, prior_sd=0.4, alpha_decay=1.0
    )
    assert heavy["std_error"] > base["std_error"]
    assert heavy["posterior_is_sharpe"] < base["posterior_is_sharpe"]

    # Winner of 50 trials shrinks harder than single trial
    winner = bayesian_selected_sharpe(sharpe=1.5, n_obs=504, prior_sd=0.4, n_trials=50, avg_correlation=0.2)
    assert winner["posterior_is_sharpe"] < base["posterior_is_sharpe"]

    # Explicit selection hurdle deflates single survivor and computes sigmoid acceptance probability
    hurdle = bayesian_selected_sharpe(sharpe=1.5, n_obs=504, prior_sd=0.4, selection_t_threshold=2.0)
    assert 0.0 < hurdle["selection_prob"] < 1.0
    assert hurdle["posterior_is_sharpe"] < base["posterior_is_sharpe"]

    # Alpha decay scales posterior OOS Sharpe and propagates decay uncertainty
    decayed = bayesian_selected_sharpe(sharpe=1.5, n_obs=504, prior_sd=0.4, alpha_decay=0.4, alpha_decay_sd=0.1)
    assert decayed["posterior_oos_sharpe"] == pytest.approx(0.4 * base["posterior_is_sharpe"], rel=1e-6)
    assert decayed["posterior_oos_sd"] > 0.4 * base["posterior_is_sd"]


def test_bayesian_selected_sharpe_table_validation_gate_rmse_reduction():
    """Validation Gate: >50% OOS Sharpe RMSE reduction when post-selection alpha decay is present."""
    rng = np.random.default_rng(123)
    n_trials = 160
    t_is, t_oos = 1260, 5040  # 5y IS selection, 20y OOS evaluation (matching 2005-2025 post-publication window)
    true_sr_ann = rng.normal(0.35, 0.35, size=n_trials)
    true_decay = 0.30  # 70% post-publication alpha decay (McLean & Pontiff / JKP US regime)

    is_mat = {}
    oos_mat = {}
    true_oos_map = {}
    for i in range(n_trials):
        mu_is = true_sr_ann[i] / np.sqrt(252.0)
        mu_oos = (true_decay * true_sr_ann[i]) / np.sqrt(252.0)
        r_is = rng.normal(mu_is, 1.0, size=t_is)
        # Keep only strategies surviving t >= 1.8 in-sample
        t_val = r_is.mean() / (r_is.std(ddof=1) / np.sqrt(t_is))
        if t_val >= 1.8:
            key = f"S{i:02d}"
            is_mat[key] = r_is
            oos_mat[key] = rng.normal(mu_oos, 1.0, size=t_oos)
            true_oos_map[key] = true_decay * true_sr_ann[i]

    df_is = pd.DataFrame(is_mat)
    df_oos = pd.DataFrame(oos_mat)
    assert df_is.shape[1] >= 20

    no_decay_tbl = bayesian_selected_sharpe_table(df_is, selection_t_threshold=1.8, alpha_decay=1.0)
    joint_tbl = bayesian_selected_sharpe_table(df_is, df_oos, selection_t_threshold=1.8, alpha_decay=None)

    realized = joint_tbl["realized_oos_sharpe"]
    true_oos = pd.Series(true_oos_map).reindex(joint_tbl.index)
    rmse_raw = float(np.sqrt(np.mean((joint_tbl["observed_sharpe"] - realized) ** 2)))
    rmse_no_decay = float(np.sqrt(np.mean((no_decay_tbl.loc[joint_tbl.index, "posterior_oos_sharpe"] - realized) ** 2)))
    rmse_joint = float(np.sqrt(np.mean((joint_tbl["posterior_oos_sharpe"] - realized) ** 2)))
    rmse_true_no_decay = float(np.sqrt(np.mean((no_decay_tbl.loc[joint_tbl.index, "posterior_oos_sharpe"] - true_oos) ** 2)))
    rmse_true_joint = float(np.sqrt(np.mean((joint_tbl["posterior_oos_sharpe"] - true_oos) ** 2)))

    assert 0.15 <= joint_tbl.attrs["alpha_decay"] <= 0.50
    assert rmse_joint < 0.50 * rmse_raw
    assert rmse_joint < 0.55 * rmse_no_decay
    assert rmse_true_joint < 0.40 * rmse_true_no_decay


def test_prewhiten_causal_ar1_strict_prefix_invariance_and_type1_control():
    rng = np.random.default_rng(7)
    x = np.zeros(300)
    for t in range(1, 300):
        x[t] = np.clip(0.35 * x[t - 1] + 0.25 * rng.standard_normal(), -0.99, 0.99)
    s = pd.Series(x, index=pd.bdate_range("2024-01-01", periods=300))

    full = prewhiten_causal_ar1(s, null_mean=0.0, lower=-1.0, upper=1.0)
    prefix = prewhiten_causal_ar1(s.iloc[:150], null_mean=0.0, lower=-1.0, upper=1.0)
    pd.testing.assert_frame_equal(full.iloc[:150], prefix)

    # Validation Gate: Type-I error <= alpha (with binomial slack) under AR(1) rho = 0.35 marginal null
    rejects = 0
    n_mc = 200
    for sim in range(n_mc):
        r_sim = np.random.default_rng(1000 + sim)
        z = np.zeros(400)
        for t in range(1, 400):
            z[t] = np.clip(0.35 * z[t - 1] + 0.22 * r_sim.standard_normal(), -0.99, 0.99)
        wh = prewhiten_causal_ar1(z, null_mean=0.0, lower=-1.0, upper=1.0)
        if betting_test(wh["whitened"], null_mean=0.0, lower=-1.0, upper=1.0, alpha=0.05).rejected:
            rejects += 1
    assert rejects / n_mc <= 0.08  # nominal 5% + 2*SE (~1.5%)


def test_retirement_betting_test_ville_validity_and_decay_detection():
    # 1) Intact edge above viability_mean=0.05: Ville false-alarm rate must stay <= alpha (0.05)
    n_mc = 200
    false_retire = 0
    for sim in range(n_mc):
        rng = np.random.default_rng(2000 + sim)
        x_intact = np.clip(0.06 + 0.25 * rng.standard_normal(600), -1.0, 1.0)
        res = retirement_betting_test(x_intact, viability_mean=0.05, lower=-1.0, upper=1.0, alpha=0.05)
        if res.rejected:
            false_retire += 1
    assert false_retire / n_mc <= 0.06

    # 2) Strong boom for 400 bars (+0.14) followed by decay (-0.08) for 400 bars:
    # single-start agrapa fails or lags severely while retirement_betting_test retires promptly!
    retired_new = 0
    retired_old = 0
    for sim in range(80):
        rng = np.random.default_rng(3000 + sim)
        boom = 0.14 + 0.22 * rng.standard_normal(400)
        dead = -0.06 + 0.22 * rng.standard_normal(350)
        stream = np.clip(np.concatenate([boom, dead]), -1.0, 1.0)
        if retirement_betting_test(stream, viability_mean=0.02, lower=-1.0, upper=1.0, alpha=0.05).rejected:
            retired_new += 1
        if betting_test(stream, null_mean=0.02, lower=-1.0, upper=1.0, alternative="less", bets="agrapa", alpha=0.05).rejected:
            retired_old += 1
    assert retired_new > 0.75 * 80
    assert retired_new > retired_old + 25


def test_online_ebh_discoveries_and_signal_trial_integration():
    # Nulls have e-values <= 3, two real discoveries have large e-values
    e_vals = {"sig_a": 120.0, "sig_b": 65.0, "null_1": 1.4, "null_2": 0.4, "null_3": 0.8}
    tbl = online_ebh_discoveries(e_vals, alpha=0.05)
    assert list(tbl.index[tbl["discovered"]]) == ["sig_a", "sig_b"]
    assert tbl.attrs["n_discoveries"] == 2

    # With a large campaign slot budget n_slots=50, threshold rises to 50 / (0.05 * k) = 1000 / k -> 0 discoveries
    tbl_budgeted = online_ebh_discoveries(e_vals, alpha=0.05, n_slots=50)
    assert tbl_budgeted.attrs["n_discoveries"] == 0

    # End-to-end SignalTrial integration check
    rng = np.random.default_rng(42)
    stocks = [f"S{i:02d}" for i in range(30)]
    sessions = pd.bdate_range("2026-11-02", periods=120)
    ret = pd.DataFrame(0.01 * rng.standard_normal((120, 30)), index=sessions, columns=stocks)
    ret.iloc[0] = np.nan
    cap = pd.DataFrame(1e10, index=sessions, columns=stocks)
    sig_vals = pd.DataFrame(rng.standard_normal((120, 30)), index=sessions, columns=stocks)
    data = TrialData(ret, cap, lambda d: stocks, {"v": sig_vals})
    sig = TrialSignal("v", "Value", "desc", lambda d, day: d.fields["v"].loc[day], 1.0, 0.1, 0.03, "2016-2025", "2026-12")
    trial = SignalTrial([sig])
    trial.advance(data)
    ev = trial.evidence("v")
    assert "retirement_odds" in ev and "retired" in ev
    disc = trial.discoveries()
    assert "v" in disc.index


def test_welch_horizon_compounded_metrics_and_capital_alpha_decay():
    tbl = horizon_compounded_metrics(sharpe=0.60, volatility=0.55, horizons=(1, 5, 10, 20, 30))
    # Naive sqrt(H) Sharpe grows monotonically to 3.286, while true compounded wealth Sharpe collapses toward 0!
    assert tbl.loc[30.0, "sqrt_h_sharpe"] > 3.0
    assert tbl.loc[30.0, "compounded_wealth_sharpe"] < 0.05
    assert tbl.loc[30.0, "median_wealth"] < tbl.loc[30.0, "mean_wealth"]

    # Excess kurtosis lowers geometric log growth rate
    tbl_fat = horizon_compounded_metrics(sharpe=0.60, volatility=0.25, horizons=(10,), excess_kurtosis=6.0)
    tbl_norm = horizon_compounded_metrics(sharpe=0.60, volatility=0.25, horizons=(10,), excess_kurtosis=0.0)
    assert tbl_fat.loc[10.0, "log_growth_rate"] < tbl_norm.loc[10.0, "log_growth_rate"]

    # growth_optimal_volatility scales optimal target vol by alpha_decay
    g_full = growth_optimal_volatility(1.0, years=10.0, alpha_decay=1.0)
    g_half = growth_optimal_volatility(1.0, years=10.0, alpha_decay=0.5)
    assert g_half["volatility"] == pytest.approx(0.5 * g_full["volatility"], rel=1e-9)


def test_bilokon_residual_attribution_overfitting_flags_spurious_features():
    rng = np.random.default_rng(99)
    n_tr, n_te = 120, 400
    x_tr = rng.standard_normal((n_tr, 4))
    x_te = rng.standard_normal((n_te, 4))
    # Feature 0 is genuinely predictive in both IS and OOS; Feature 1 was lucky in IS only (pure overfit!)
    noise_tr = rng.standard_normal(n_tr)
    # Plant spurious IS correlation between x_tr[:, 1] and noise_tr
    x_tr[:, 1] = 0.45 * noise_tr + 0.89 * rng.standard_normal(n_tr)
    y_tr = 0.6 * x_tr[:, 0] + noise_tr
    y_te = 0.6 * x_te[:, 0] + rng.standard_normal(n_te)

    cols = ["true_alpha", "spurious_is", "noise_a", "noise_b"]
    res = residual_attribution_overfitting(
        pd.DataFrame(x_tr, columns=cols),
        y_tr,
        pd.DataFrame(x_te, columns=cols),
        y_te,
        ridge=0.01,
    )
    assert bool(res.loc["spurious_is", "overfit"]) is True
    assert res.loc["spurious_is", "oos_mse_harm"] > 0.0
    assert res.loc["spurious_is", "shrinkage_weight"] < 0.7
    assert res.loc["true_alpha", "shrinkage_weight"] > 0.8
    assert res.attrs["oos_r2_shrunk"] > res.attrs["oos_r2"]
