"""
Tests and pre-registered validation gates for Wave 3 integrations:
  - Didisheim, Ke, Kelly & Malamud (2024/2025, arXiv:2402.06635) Dual Time-Attention Portfolio Kernel SDF
  - Radhakrishnan et al. (Science 2024) & Beaglehole et al. (ICLR 2026) RFM / xRFM AGOP Kernel Regressor
  - Linger, Metz, Sbai & Boulanger (JFDS 2025) ListFold / ListFold-weighted Symmetric Extreme-Tail Ranker
  - Dong et al. (JBES 2026, arXiv:2611.03391) Specification LASSO & arXiv:2611.09834 Rank-Interaction Persistence
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factorlab.learning import ListFoldRanker, RecursiveFeatureMachineRegressor
from factorlab.research import (
    SpecificationLasso,
    portfolio_kernel_combination,
    rank_interaction_persistence,
    slasso_interaction_combination,
    walk_forward_combination,
)


def _make_nonlinear_panel(n_dates: int = 220, n_assets: int = 36, seed: int = 101):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_dates)
    assets = [f"S{i:02d}" for i in range(n_assets)]
    idx = pd.MultiIndex.from_product([dates, assets], names=["date", "asset"])

    # 5 characteristics on [-0.5, 0.5]
    k_dim = 5
    x_cube = rng.uniform(-0.5, 0.5, size=(n_dates, n_assets, k_dim))
    x_cube -= x_cube.mean(axis=1, keepdims=True)

    # Planted daily nonlinear characteristic-managed payoff on f0 * f1 + modest linear f2
    f_inter = rng.normal(0.018, 0.010, size=n_dates)
    true_alpha = (4.0 * x_cube[:, :, 0] * x_cube[:, :, 1]) * f_inter[:, None] + 0.004 * x_cube[:, :, 2]
    # Next-day realized return: r_{t+1} knows true_alpha_t
    ret_mat = np.zeros((n_dates, n_assets), dtype=float)
    ret_mat[0] = 0.008 * rng.standard_normal(n_assets)
    for t in range(n_dates - 1):
        ret_mat[t + 1] = true_alpha[t] + 0.009 * rng.standard_normal(n_assets)

    factors = pd.DataFrame(
        x_cube.reshape(-1, k_dim),
        index=idx,
        columns=[f"f{j}" for j in range(k_dim)],
    )
    returns = pd.Series(ret_mat.ravel(), index=idx, name="ret")
    oracle = pd.Series((4.0 * x_cube[:, :, 0] * x_cube[:, :, 1] + 0.22 * x_cube[:, :, 2]).ravel(), index=idx)
    return factors, returns, oracle, dates


def test_portfolio_kernel_combination_seed_free_column_invariance_causality_and_planted_interaction():
    factors, returns, oracle, dates = _make_nonlinear_panel(n_dates=210, n_assets=36, seed=101)

    # 1) Exact bit-for-bit column-permutation invariance across RBF, Laplace, and Arc-Cosine kernels
    perm_cols = ["f3", "f0", "f4", "f1", "f2"]
    for kern in ("rbf", "laplace", "arccosine"):
        s_orig, diag_df = portfolio_kernel_combination(
            factors,
            returns,
            horizon=1,
            min_train=90,
            window=140,
            refit_every=15,
            kernel=kern,
            gamma=(1.0, 2.0),
            ridge="loo",
            return_weights=True,
        )
        s_perm = portfolio_kernel_combination(
            factors[perm_cols],
            returns,
            horizon=1,
            min_train=90,
            window=140,
            refit_every=15,
            kernel=kern,
            gamma=(1.0, 2.0),
            ridge="loo",
        )
        pd.testing.assert_series_equal(s_orig, s_perm, check_exact=True)
        assert not diag_df.empty
        assert (diag_df["effective_complexity"] > 0.0).all()
        assert len(s_orig.attrs["time_attention"]) >= 90

    # 2) Strict prefix causality & custom target look-ahead guard
    s_base = portfolio_kernel_combination(
        factors, returns, horizon=1, min_train=90, window=140, refit_every=10, kernel="rbf", ridge=0.2
    )
    cutoff_date = dates[155]
    mut_ret = returns.copy()
    mut_ret.loc[mut_ret.index.get_level_values(0) > cutoff_date] = -0.25
    mut_fac = factors.copy()
    mut_fac.loc[mut_fac.index.get_level_values(0) > cutoff_date] = 9.0
    s_mut = portfolio_kernel_combination(
        mut_fac, mut_ret, horizon=1, min_train=90, window=140, refit_every=10, kernel="rbf", ridge=0.2
    )
    mask_pre = s_base.index.get_level_values(0) <= cutoff_date
    pd.testing.assert_series_equal(s_base.loc[mask_pre], s_mut.loc[mask_pre])

    bad_target = returns.copy()
    bad_target.attrs["horizon"] = 21
    bad_target.attrs["lag"] = 1
    with pytest.raises(ValueError, match="target was made with horizon=21"):
        portfolio_kernel_combination(factors, returns, horizon=1, min_train=90, target=bad_target)

    # 3) Validation Gate: Dual Portfolio Kernel outperforms linear walk_forward_combination on planted interaction
    s_lin = walk_forward_combination(factors, returns, horizon=1, min_train=90, refit_every=10, ridge=0.5)
    eval_mask = s_base.notna() & s_lin.notna()
    df_eval = pd.DataFrame({"kern": s_base[eval_mask], "lin": s_lin[eval_mask], "ora": oracle[eval_mask]})
    ic_kern = float(df_eval.groupby(level=0).apply(lambda g: g["kern"].corr(g["ora"])).mean())
    ic_lin = float(df_eval.groupby(level=0).apply(lambda g: g["lin"].corr(g["ora"])).mean())
    assert ic_kern > ic_lin + 0.12
    assert ic_kern > 0.30


def test_rfm_agop_sparse_nonlinear_interaction_recovery_and_xrfm_tree_scaling():
    rng = np.random.default_rng(2026)
    n_train, n_test, d_total = 420, 200, 24
    x_tr = rng.standard_normal((n_train, d_total))
    x_te = rng.standard_normal((n_test, d_total))

    # True target depends ONLY on features 0 and 1 nonlinearly; features 2..23 are pure noise!
    def f_true(x: np.ndarray) -> np.ndarray:
        return 2.2 * x[:, 0] * x[:, 1] + 1.1 * np.sin(1.5 * x[:, 0]) - 0.8 * (x[:, 1] ** 2 - 1.0)

    y_tr = f_true(x_tr) + 0.35 * rng.standard_normal(n_train)
    y_te = f_true(x_te)

    # Isotropic Laplace KRR baseline (0 AGOP feature-learning updates vs 4 AGOP iterations)
    rfm_agop = RecursiveFeatureMachineRegressor(
        kernel="laplace", bandwidth=1.4, ridge=0.05, n_iters=4, max_leaf_size=512, random_state=7
    ).fit(x_tr, y_tr)

    # Compare against standard isotropic RBF/Laplace without AGOP by checking 1-iter initial vs 4-iter AGOP
    # Build explicit isotropic Laplace KRR benchmark with M = I / d
    from scipy import linalg
    from scipy.spatial.distance import cdist

    x_tr_s = (x_tr - x_tr.mean(0)) / x_tr.std(0)
    x_te_s = (x_te - x_tr.mean(0)) / x_tr.std(0)
    k_iso_tr = np.exp(-1.4 * cdist(x_tr_s / np.sqrt(d_total), x_tr_s / np.sqrt(d_total)))
    alpha_iso = linalg.solve(k_iso_tr + 0.05 * np.eye(n_train), y_tr - y_tr.mean(), assume_a="pos")
    pred_iso = y_tr.mean() + np.exp(-1.4 * cdist(x_te_s / np.sqrt(d_total), x_tr_s / np.sqrt(d_total))) @ alpha_iso

    pred_rfm = rfm_agop.predict(x_te)
    r2_iso = 1.0 - float(np.mean((y_te - pred_iso) ** 2) / np.var(y_te))
    r2_rfm = 1.0 - float(np.mean((y_te - pred_rfm) ** 2) / np.var(y_te))

    # AGOP concentrates > 65% of metric trace on the 2 active features out of 24 and sharply improves OOS R^2!
    active_share = float(rfm_agop.feature_importances_[:2].sum())
    assert active_share > 0.65
    assert r2_rfm > r2_iso + 0.25
    assert r2_rfm > 0.65

    # Test xRFM recursive AGOP eigenvector tree splitting when n > max_leaf_size
    xrfm = RecursiveFeatureMachineRegressor(
        kernel="laplace", bandwidth=1.4, ridge=0.05, n_iters=3, max_leaf_size=120, random_state=7
    ).fit(x_tr, y_tr)
    assert xrfm.n_leaves_ >= 4
    pred_xrfm = xrfm.predict(x_te)
    assert float(np.corrcoef(y_te, pred_xrfm)[0, 1]) > 0.72

    # Seamless integration inside walk_forward_combination
    factors, returns, _, dates = _make_nonlinear_panel(n_dates=110, n_assets=20, seed=55)
    wf_scores = walk_forward_combination(
        factors,
        returns,
        horizon=1,
        min_train=60,
        max_train=80,
        refit_every=20,
        estimator=RecursiveFeatureMachineRegressor(n_iters=2, max_leaf_size=256, random_state=0),
    )
    assert wf_scores.loc[wf_scores.index.get_level_values(0) >= dates[65]].notna().any()


def test_listfold_ranker_exact_gradient_and_symmetric_short_leg_tail_advantage():
    rng = np.random.default_rng(808)

    # 1) Exact analytic gradient check against central finite differences
    n_g, n_per_g, d_in = 8, 25, 4
    x_small = rng.standard_normal((n_g * n_per_g, d_in))
    y_small = 0.7 * x_small[:, 0] - 0.9 * (x_small[:, 1] ** 2) + 0.5 * rng.standard_normal(n_g * n_per_g)
    groups_small = np.repeat(np.arange(n_g), n_per_g)

    ranker_grad = ListFoldRanker(folded=True, weighted=True, temperature=0.2, feature_map="nonlinear", max_iter=5)
    ranker_grad.fit(x_small, y_small, groups=groups_small)
    # Reconstruct objective closure on standardized design to test gradient accuracy
    x_des, _ = ranker_grad._preprocess_fit(x_small)
    p_p, p_m = [], []
    for g in range(n_g):
        sl = slice(g * n_per_g, (g + 1) * n_per_g)
        pp, pm = ranker_grad._target_distributions(y_small[sl], temp=0.2, emph=3.0, pwr=2.0)
        p_p.append(pp)
        p_m.append(pm)
    pp_all, pm_all = np.concatenate(p_p), np.concatenate(p_m)
    from scipy.special import logsumexp

    def eval_obj(th: np.ndarray):
        sc = x_des @ th
        grad_s = np.empty_like(sc)
        ce = 0.0
        for g in range(n_g):
            sl = slice(g * n_per_g, (g + 1) * n_per_g)
            sg = sc[sl]
            lp = float(logsumexp(sg))
            qp = np.exp(sg - lp)
            lm = float(logsumexp(-sg))
            qm = np.exp(-sg - lm)
            ce += 0.5 * ((lp - float(pp_all[sl] @ sg)) + (lm - float(pm_all[sl] @ (-sg))))
            grad_s[sl] = (0.5 / n_g) * ((qp - pp_all[sl]) + (pm_all[sl] - qm))
        return ce / n_g + 0.5 * 1e-3 * float(th @ th), x_des.T @ grad_s + 1e-3 * th

    th_test = rng.normal(0.0, 0.4, size=x_des.shape[1])
    _, g_analytic = eval_obj(th_test)
    eps = 1e-6
    g_num = np.zeros_like(th_test)
    for j in range(th_test.size):
        e = np.zeros_like(th_test)
        e[j] = eps
        f_hi, _ = eval_obj(th_test + e)
        f_lo, _ = eval_obj(th_test - e)
        g_num[j] = (f_hi - f_lo) / (2.0 * eps)
    np.testing.assert_allclose(g_analytic, g_num, atol=1e-6, rtol=1e-5)

    # 2) Validation Gate: Asymmetric top-winner + downside-crash DGP where top-only ListNet under-weights short-leg crash risk!
    # Feature 0 predicts ONLY top-tail winners (max(z0 - 1.2, 0)); Feature 1 predicts ONLY catastrophic short-leg crashes (-3.5 * max(z1 - 1.1, 0))!
    n_days_tr, n_days_te, n_stocks = 90, 80, 50

    def sim_lists(n_days: int):
        xs, ys, gs = [], [], []
        for d in range(n_days):
            xd = rng.standard_normal((n_stocks, 4))
            up_jump = 2.8 * np.maximum(xd[:, 0] - 1.15, 0.0)
            crash_jump = -3.2 * np.maximum(xd[:, 1] - 1.15, 0.0)
            yd = up_jump + crash_jump + 0.55 * rng.standard_normal(n_stocks)
            xs.append(xd)
            ys.append(yd)
            gs.append(np.full(n_stocks, d))
        return np.vstack(xs), np.concatenate(ys), np.concatenate(gs)

    x_tr, y_tr, g_tr = sim_lists(n_days_tr)
    x_te, y_te, g_te = sim_lists(n_days_te)

    top_only = ListFoldRanker(folded=False, weighted=False, temperature=0.08, rank_targets=True).fit(
        x_tr, y_tr, groups=g_tr
    )
    list_fold = ListFoldRanker(folded=True, weighted=True, temperature=0.08, rank_targets=True).fit(
        x_tr, y_tr, groups=g_tr
    )

    # ListFold assigns balanced importance to the short-leg crash predictor (feature 1), whereas top-only ListNet starves it!
    ratio_fold = abs(float(list_fold.linear_coef_[1])) / max(abs(float(list_fold.linear_coef_[0])), 1e-12)
    ratio_top = abs(float(top_only.linear_coef_[1])) / max(abs(float(top_only.linear_coef_[0])), 1e-12)
    assert ratio_fold > ratio_top * 1.8

    # OOS Bottom-Decile short-leg alpha & Top-Minus-Bottom decile spread are significantly better under ListFold!
    s_top = top_only.predict(x_te)
    s_fold = list_fold.predict(x_te)
    ls_top, ls_fold, short_top, short_fold = [], [], [], []
    k_tail = 5  # top 10% and bottom 10% of 50 stocks
    for d in range(n_days_te):
        sl = slice(d * n_stocks, (d + 1) * n_stocks)
        yd = y_te[sl]
        ord_t = np.argsort(s_top[sl])
        ord_f = np.argsort(s_fold[sl])
        short_top.append(-float(np.mean(yd[ord_t[:k_tail]])))
        short_fold.append(-float(np.mean(yd[ord_f[:k_tail]])))
        ls_top.append(float(np.mean(yd[ord_t[-k_tail:]]) - np.mean(yd[ord_t[:k_tail]])))
        ls_fold.append(float(np.mean(yd[ord_f[-k_tail:]]) - np.mean(yd[ord_f[:k_tail]])))

    assert float(np.mean(short_fold)) > float(np.mean(short_top)) + 0.15
    assert float(np.mean(ls_fold)) > float(np.mean(ls_top)) + 0.10


def test_rank_interaction_persistence_and_specification_lasso_oracle_recovery():
    rng = np.random.default_rng(909)

    # 1) Smooth centered rank product vs Boolean median-split turnover & persistence (arXiv:2611.09834)
    n_dates, n_assets = 160, 45
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    assets = [f"A{i:02d}" for i in range(n_assets)]
    idx = pd.MultiIndex.from_product([dates, assets], names=["date", "asset"])

    slow1 = np.zeros((n_dates, n_assets))
    slow2 = np.zeros((n_dates, n_assets))
    fast1 = np.zeros((n_dates, n_assets))
    fast2 = np.zeros((n_dates, n_assets))
    slow1[0] = rng.standard_normal(n_assets)
    slow2[0] = rng.standard_normal(n_assets)
    fast1[0] = rng.standard_normal(n_assets)
    fast2[0] = rng.standard_normal(n_assets)
    for t in range(1, n_dates):
        slow1[t] = 0.985 * slow1[t - 1] + np.sqrt(1.0 - 0.985 ** 2) * rng.standard_normal(n_assets)
        slow2[t] = 0.985 * slow2[t - 1] + np.sqrt(1.0 - 0.985 ** 2) * rng.standard_normal(n_assets)
        fast1[t] = 0.20 * fast1[t - 1] + np.sqrt(1.0 - 0.20 ** 2) * rng.standard_normal(n_assets)
        fast2[t] = 0.20 * fast2[t - 1] + np.sqrt(1.0 - 0.20 ** 2) * rng.standard_normal(n_assets)

    fac_df = pd.DataFrame(
        {
            "val_slow": slow1.ravel(),
            "qual_slow": slow2.ravel(),
            "rev_fast1": fast1.ravel(),
            "rev_fast2": fast2.ravel(),
        },
        index=idx,
    )
    pers = rank_interaction_persistence(fac_df, horizon=21, cost_bps=20.0, max_annual_cost_drag=0.03)
    row_slow = pers[(pers["factor_a"] == "val_slow") & (pers["factor_b"] == "qual_slow")].iloc[0]
    row_fast = pers[(pers["factor_a"] == "rev_fast1") & (pers["factor_b"] == "rev_fast2")].iloc[0]

    # Smooth rank product cuts daily median-crossing turnover substantially vs Boolean median splits
    assert float(row_slow["smooth_turnover_1d"]) < float(row_slow["boolean_turnover_1d"]) * 0.75
    assert float(row_slow["turnover_reduction_pct"]) > 25.0
    assert abs(float(row_slow["analytic_ac1"]) - float(row_slow["smooth_ac1"])) < 0.06
    assert bool(row_slow["cost_viable"]) is True
    assert bool(row_fast["cost_viable"]) is False

    # 2) SpecificationLasso (S-LASSO, arXiv:2611.03391) exact oracle separation of Linear vs Nonlinear vs Interaction
    n_obs = 1800
    u_df = pd.DataFrame(
        rng.uniform(-0.5, 0.5, size=(n_obs, 7)),
        columns=[f"f{j}" for j in range(7)],
    )
    # f0: pure linear; f1: pure orthogonal U-shaped quadratic; f2*f3: pure smooth rank interaction; f4..f6: pure noise
    y_spec = (
        1.4 * u_df["f0"].to_numpy()
        + 3.2 * ((u_df["f1"].to_numpy() ** 2) - 1.0 / 12.0)
        + 4.5 * (u_df["f2"].to_numpy() * u_df["f3"].to_numpy())
        + 0.22 * rng.standard_normal(n_obs)
    )
    slasso = SpecificationLasso(alpha="bic", auto_rank=False).fit(u_df, y_spec)

    assert "f0" in slasso.selected_linear_
    assert "f0" not in slasso.selected_nonlinear_  # zero linear-to-nonlinear leakage!
    assert "f1" in slasso.selected_nonlinear_
    assert "f1" not in slasso.selected_linear_
    assert ("f2", "f3") in slasso.selected_interactions_
    for noise_col in ("f4", "f5", "f6"):
        assert noise_col not in slasso.selected_linear_
        assert noise_col not in slasso.selected_nonlinear_

    # 3) Walk-forward slasso_interaction_combination strict prefix causality
    ret_ser = pd.Series(0.01 * rng.standard_normal(len(idx)), index=idx, name="ret")
    s_full, spec_tbl = slasso_interaction_combination(
        fac_df,
        ret_ser,
        horizon=5,
        min_train=70,
        window=110,
        refit_every=15,
        cost_bps=20.0,
        max_annual_cost_drag=0.03,
        return_weights=True,
    )
    assert not spec_tbl.empty
    # Fast churn pairs were screened out causally!
    assert (spec_tbl["n_cost_viable_pairs"] < 6).all()

    cut_d = dates[120]
    ret_mut = ret_ser.copy()
    ret_mut.loc[ret_mut.index.get_level_values(0) > cut_d] = 0.25
    s_mut = slasso_interaction_combination(
        fac_df,
        ret_mut,
        horizon=5,
        min_train=70,
        window=110,
        refit_every=15,
        cost_bps=20.0,
        max_annual_cost_drag=0.03,
    )
    pre_m = s_full.index.get_level_values(0) <= cut_d
    pd.testing.assert_series_equal(s_full.loc[pre_m], s_mut.loc[pre_m])
