"""
Tests and pre-registered validation gates for Wave 2 integrations:
  - Gabaix, Koijen, Richmond & Yogo (2025) 13F institutional holdings Asset Embeddings
  - Engle & Campos-Martins (2023) Global COVOL equicorrelation test & CovolSpecificRiskOverlay
  - Bosancic, Nie & Mulvey (2024/2025) / Nystrup et al. (2021) Sparse Jump Model & AllocationRegimeForecaster
  - Sepp, Ossa & Kastenholz (2026) Sign-Constrained Hierarchical Clustering Group Lasso (HCGL)
  - Konstantinov & Fabozzi (2026) 2-Wasserstein network & Forman-Ricci curvature contagion diagnostics
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from factorlab.data.sources.sec_13f import FundBooks, filing_deadline_13f
from factorlab.research.regime import AllocationRegimeForecaster, StatisticalJumpModel
from factorlab.risk.asset_embeddings import (
    asset_embedding_panel,
    embedding_implied_valuation,
    embedding_peer_similarity,
    holdings_asset_embeddings,
)
from factorlab.risk.contagion import (
    ricci_contagion_diagnostics,
    rolling_ricci_contagion,
    wasserstein_distance_matrix,
)
from factorlab.risk.covol import (
    CovolSpecificRiskOverlay,
    covol_equicorrelation_test,
    estimate_global_covol,
)
from factorlab.risk.evaluation import qlike
from factorlab.risk.factor_model import FactorRiskModel
from factorlab.risk.hcgl import (
    cluster_tradable_factors,
    fit_hcgl_loadings,
    hcgl_multi_asset_covariance,
)


def _make_synthetic_13f_books(n_quarters: int = 5, seed: int = 0) -> FundBooks:
    """
    30 stocks split into 2 latent clientele clusters (A: S00..S14, B: S15..S29) held by 24 managers
    (12 specialized in cluster A, 12 specialized in cluster B, with light overlap so graph is connected).
    """
    rng = np.random.default_rng(seed)
    assets = pd.Index([f"S{i:02d}" for i in range(30)], name="asset")
    managers = pd.Index([f"M{m:03d}" for m in range(24)], name="manager")
    periods = pd.date_range("2024-03-31", periods=n_quarters, freq="QE")

    caps_mat = rng.uniform(5e9, 5e10, size=(n_quarters, 30))
    cap_df = pd.DataFrame(caps_mat, index=periods, columns=assets)
    ownership = {}
    weight = {}
    pos_mat = np.zeros((n_quarters, 24), dtype=float)

    pref_picks = [
        rng.choice(np.arange(0, 15) if m < 12 else np.arange(15, 30), size=12, replace=False)
        for m in range(24)
    ]
    oth_picks = [
        rng.choice(np.arange(15, 30) if m < 12 else np.arange(0, 15), size=4, replace=False)
        for m in range(24)
    ]

    for q_idx, period in enumerate(periods):
        w_dense = np.zeros((24, 30), dtype=float)
        for m in range(24):
            preferred = np.arange(0, 15) if m < 12 else np.arange(15, 30)
            if q_idx > 0 and rng.random() < 0.5:
                avail = np.setdiff1d(preferred, pref_picks[m])
                pref_picks[m][int(rng.integers(0, 12))] = rng.choice(avail)
            w_dense[m, pref_picks[m]] = rng.uniform(0.055, 0.095, size=12)
            w_dense[m, oth_picks[m]] = rng.uniform(0.006, 0.012, size=4)
            w_dense[m] /= w_dense[m].sum()
            pos_mat[q_idx, m] = float((w_dense[m] > 0).sum())
        # Convert book weights to company ownership shares assuming each manager runs $2B
        own_dense = (w_dense * 2e9) / caps_mat[q_idx][None, :]
        weight[period] = sparse.csr_matrix(w_dense)
        ownership[period] = sparse.csr_matrix(own_dense)

    positions_df = pd.DataFrame(pos_mat, index=periods, columns=managers)
    names_ser = pd.Series([f"Manager {m}" for m in range(24)], index=managers)
    return FundBooks(
        assets=assets,
        managers=managers,
        ownership=ownership,
        weight=weight,
        cap=cap_df,
        positions=positions_df,
        names=names_ser,
    )


def test_holdings_asset_embeddings_peer_recovery_procrustes_and_pit_deadline():
    books = _make_synthetic_13f_books(n_quarters=4, seed=11)
    res = holdings_asset_embeddings(books, n_components=2, min_positions=10, min_holders=3)

    assert res.embedding_columns == ["asset_emb_1", "asset_emb_2"]
    assert (res.explained_variance_ratio.dropna() > 0.25).all()

    # 1) Peer similarity recovers true clientele cluster (S00..S14 vs S15..S29)
    peers = embedding_peer_similarity(res, top_k=5)
    top1 = peers[peers["rank"] == 1]
    same_cluster = [
        (int(row["asset"][1:]) < 15) == (int(row["peer"][1:]) < 15)
        for _, row in top1.iterrows()
    ]
    assert np.mean(same_cluster) >= 0.90

    # 2) Procrustes alignment prevents sign flips across quarters
    q0 = res.embeddings.xs(books.periods[0], level=0)["asset_emb_1"]
    q1 = res.embeddings.xs(books.periods[1], level=0)["asset_emb_1"]
    q2 = res.embeddings.xs(books.periods[2], level=0)["asset_emb_1"]
    assert float(q0.corr(q1)) > 0.80
    assert float(q1.corr(q2)) > 0.80

    # 3) Strict point-in-time SEC 45-day deadline enforcement (zero look-ahead)
    first_q = books.periods[0]
    deadline = filing_deadline_13f(first_q)
    sessions = pd.bdate_range(first_q - pd.Timedelta(days=5), deadline + pd.Timedelta(days=10))
    p_idx = pd.MultiIndex.from_product([sessions, books.assets], names=["date", "asset"])
    panel_emb = asset_embedding_panel(p_idx, res)

    on_or_before = panel_emb.loc[panel_emb.index.get_level_values(0) <= deadline, "asset_emb_1"]
    after = panel_emb.loc[panel_emb.index.get_level_values(0) > deadline, "asset_emb_1"]
    assert on_or_before.isna().all()
    assert after.notna().all()

    # 4) Implied relative valuation isolates planted cheapness within clientele cluster
    last_day = sessions[-1]
    sub_panel = panel_emb.loc[[last_day]].copy()
    true_val = 2.0 + 0.8 * sub_panel["asset_emb_1"].to_numpy()
    # Make S00 artificially cheap (+1.5 yield above clientele peers)
    true_val[0] += 1.5
    sub_panel["ey"] = true_val
    val_out = embedding_implied_valuation(sub_panel, "ey", ridge=0.05)
    assert val_out["embedding_valuation_residual"].idxmax()[1] == "S00"
    assert float(val_out.loc[(last_day, "S00"), "embedding_valuation_residual"]) > 0.9


def test_asset_embeddings_risk_model_validation_gate_against_placebos():
    """
    Validation Gate: When a broad sector label misses a 2-subindustry split that 13F institutional
    clienteles reveal, adding 13F asset embeddings to FactorRiskModel reduces OOS narrow-basket variance
    error and beats all 5 random placebo embeddings!
    """
    rng = np.random.default_rng(21)
    books = _make_synthetic_13f_books(n_quarters=6, seed=21)
    emb_res = holdings_asset_embeddings(books, n_components=2, min_positions=10, min_holders=3)

    sessions = pd.bdate_range("2024-06-01", periods=380)
    assets = list(books.assets)
    n_t, n_a = len(sessions), len(assets)

    # All 30 stocks sit in ONE broad industry ("Tech"), with equal cap distribution inside both sub-clusters,
    # while true returns have a strong sub-cluster clientele factor!
    mkt = 0.01 * rng.standard_normal(n_t)
    sub_factor = 0.016 * rng.standard_normal(n_t)
    cluster_sign = np.array([1.0 if i < 15 else -1.0 for i in range(n_a)])
    ret_mat = mkt[:, None] + sub_factor[:, None] * cluster_sign[None, :] + 0.010 * rng.standard_normal((n_t, n_a))

    within_cluster_size = np.concatenate([np.linspace(-1.5, 1.5, 15), np.linspace(-1.5, 1.5, 15)])
    within_cluster_cap = np.concatenate([np.linspace(5e9, 4e10, 15), np.linspace(5e9, 4e10, 15)])
    idx = pd.MultiIndex.from_product([sessions, assets], names=["date", "asset"])
    panel = pd.DataFrame(
        {
            "ret": ret_mat.ravel(),
            "mkt_cap": np.tile(within_cluster_cap, n_t),
            "industry": "Tech",
            "size": np.tile(within_cluster_size, n_t),
        },
        index=idx,
    )
    emb_panel = asset_embedding_panel(idx, emb_res, max_age_days=250)
    panel["asset_emb_1"] = emb_panel["asset_emb_1"]
    panel["asset_emb_2"] = emb_panel["asset_emb_2"]

    base_rm = FactorRiskModel(
        style_factors=["size"],
        industry_col="industry",
        weight_col="mkt_cap",
        specific_min_obs=60,
        corr_half_life=63.0,
        vol_half_life=42.0,
    ).fit(panel)
    emb_rm = FactorRiskModel(
        style_factors=["size", "asset_emb_1", "asset_emb_2"],
        industry_col="industry",
        weight_col="mkt_cap",
        specific_min_obs=60,
        corr_half_life=63.0,
        vol_half_life=42.0,
    ).fit(panel)

    # Evaluate OOS QLIKE on an equal-weighted basket of cluster-A stocks (S00..S14) over the last 120 days
    w_cluster_a = np.array([1.0 / 15.0 if i < 15 else 0.0 for i in range(n_a)])
    eval_dates = sessions[-120:-1]

    def basket_qlike(rm: FactorRiskModel) -> float:
        r_list, v_list = [], []
        for d in eval_dates:
            next_d = sessions[sessions.get_loc(d) + 1]
            cov = rm.covariance(d, assets).to_numpy(dtype=float)
            v_list.append(float(w_cluster_a @ cov @ w_cluster_a))
            r_list.append(float(ret_mat[sessions.get_loc(next_d)] @ w_cluster_a))
        return float(qlike(np.asarray(r_list), np.asarray(v_list)))

    q_base = basket_qlike(base_rm)
    q_emb = basket_qlike(emb_rm)
    assert q_emb < q_base - 0.15

    # Compare against 5 random placebo embeddings of identical cross-sectional shape
    placebo_qlikes = []
    for p_seed in range(5):
        p_rng = np.random.default_rng(500 + p_seed)
        p_panel = panel.copy()
        perm = p_rng.permutation(n_a)
        p_panel["p1"] = panel["asset_emb_1"].unstack()[np.array(assets)[perm]].stack().to_numpy()
        p_panel["p2"] = panel["asset_emb_2"].unstack()[np.array(assets)[perm]].stack().to_numpy()
        p_rm = FactorRiskModel(
            style_factors=["size", "p1", "p2"],
            industry_col="industry",
            weight_col="mkt_cap",
            specific_min_obs=60,
            corr_half_life=63.0,
            vol_half_life=42.0,
        ).fit(p_panel)
        placebo_qlikes.append(basket_qlike(p_rm))

    assert q_emb < min(placebo_qlikes) - 0.10


def test_global_covol_test_causality_and_overlay_validation_gate():
    rng = np.random.default_rng(77)
    t_len, n_a = 450, 35
    dates = pd.bdate_range("2024-01-02", periods=t_len)
    assets = [f"A{i:02d}" for i in range(n_a)]

    # 1) Pure IID normal standardized residuals: equicorrelation test does NOT fire
    iid_df = pd.DataFrame(rng.standard_normal((t_len, n_a)), index=dates, columns=assets)
    res_null = covol_equicorrelation_test(iid_df)
    assert abs(res_null.z_statistic) < 3.0

    # 2) Persistent multiplicative global COVOL shock x_t (AR(1) in log-vol) with heterogeneous s_i
    s_true = np.linspace(0.3, 1.7, n_a)
    log_x = np.zeros(t_len)
    for t in range(1, t_len):
        log_x[t] = 0.82 * log_x[t - 1] + 0.45 * rng.standard_normal()
    x_shock = np.exp(log_x) / np.mean(np.exp(log_x))
    mult_true = np.sqrt(1.0 + s_true[None, :] * (x_shock[:, None] - 1.0).clip(min=-0.55))
    e_covol = pd.DataFrame(mult_true * rng.standard_normal((t_len, n_a)), index=dates, columns=assets)

    res_alt = covol_equicorrelation_test(e_covol)
    assert res_alt.z_statistic > 15.0
    assert res_alt.pct_positive_pairs > 80.0
    assert float(res_alt.sensitivities.corr(pd.Series(s_true, index=assets))) > 0.65

    # 3) Strict prefix causality of estimate_global_covol
    state_full, mult_full = estimate_global_covol(e_covol, lookback=120, min_obs=60, shock_halflife=3.0)
    mutated = e_covol.copy()
    mutated.iloc[300:] = 7.0
    state_mut, mult_mut = estimate_global_covol(mutated, lookback=120, min_obs=60, shock_halflife=3.0)
    pd.testing.assert_frame_equal(mult_full.iloc[:300], mult_mut.iloc[:300])
    pd.testing.assert_series_equal(state_full["covol_ema"].iloc[:300], state_mut["covol_ema"].iloc[:300])

    # 4) CovolSpecificRiskOverlay end-to-end QLIKE validation gate on FactorRiskModel
    mkt = 0.008 * rng.standard_normal(t_len)
    spec_base_sd = 0.012
    ret_mat = mkt[:, None] + spec_base_sd * e_covol.to_numpy()
    idx = pd.MultiIndex.from_product([dates, assets], names=["date", "asset"])
    panel = pd.DataFrame(
        {
            "ret": ret_mat.ravel(),
            "mkt_cap": np.tile(np.geomspace(2e9, 8e10, n_a), t_len),
            "industry": np.tile(["IndA" if i % 2 == 0 else "IndB" for i in range(n_a)], t_len),
            "size": np.tile(np.linspace(-1.0, 1.0, n_a), t_len),
        },
        index=idx,
    )
    # Use slow specific-var halflife so baseline misses fast 3-day heterogeneous COVOL bursts
    rm_base = FactorRiskModel(
        style_factors=["size"],
        industry_col="industry",
        weight_col="mkt_cap",
        specific_min_obs=60,
        specific_half_life=126.0,
    ).fit(panel)
    rm_covol = CovolSpecificRiskOverlay(rm_base, lookback=150, min_obs=60, shock_halflife=3.0, damping=0.65)

    # Compare next-day specific-variance QLIKE over last 220 bars
    spec_rets = rm_base.specific_returns_
    q_b, q_c = [], []
    for t_i in range(220, t_len - 1):
        d_now = dates[t_i]
        d_nxt = dates[t_i + 1]
        _, _, own_b = rm_base.factor_structure(d_now, assets)
        _, _, own_c = rm_covol.factor_structure(d_now, assets)
        r_nxt = spec_rets.loc[d_nxt, assets].to_numpy(dtype=float)
        q_b.append(float(qlike(r_nxt, own_b.to_numpy(dtype=float))))
        q_c.append(float(qlike(r_nxt, own_c.to_numpy(dtype=float))))
    assert float(np.mean(q_c)) < float(np.mean(q_b))


def test_sparse_jump_model_feature_selection_and_allocation_regime_forecaster():
    rng = np.random.default_rng(33)
    t_len = 360
    dates = pd.bdate_range("2024-01-02", periods=t_len)
    # Persistent true regime: 0 (Bull) for [0..120), 1 (Bear) for [120..240), 0 (Bull) for [240..360)
    true_state = np.zeros(t_len, dtype=int)
    true_state[120:240] = 1

    # 2 informative features (ret_sig, vol_sig) + 10 pure noise features
    data = {
        "ret_sig": np.where(true_state == 0, 1.4, -1.4) + 0.55 * rng.standard_normal(t_len),
        "vol_sig": np.where(true_state == 0, -1.3, 1.5) + 0.55 * rng.standard_normal(t_len),
    }
    for j in range(10):
        data[f"noise_{j}"] = rng.standard_normal(t_len)
    feat_df = pd.DataFrame(data, index=dates)

    sjm_dense = StatisticalJumpModel(n_states=2, jump_penalty=15.0, max_features_l1=None, random_state=0).fit(feat_df)
    sjm_sparse = StatisticalJumpModel(n_states=2, jump_penalty=15.0, max_features_l1=1.45, random_state=0).fit(feat_df)

    w = sjm_sparse.feature_weights_
    sig_share = float((w[["ret_sig", "vol_sig"]] ** 2).sum())
    assert sig_share > 0.85
    assert int((w[[f"noise_{j}" for j in range(10)]] == 0.0).sum()) >= 7

    acc_sparse = float((sjm_sparse.states_.to_numpy() == true_state).mean())
    acc_dense = float((sjm_dense.states_.to_numpy() == true_state).mean())
    assert acc_sparse >= acc_dense and acc_sparse > 0.90

    # Strictly causal 1-step-ahead AllocationRegimeForecaster
    ret_series = pd.Series(
        np.where(true_state == 0, 0.002, -0.003) + np.where(true_state == 0, 0.007, 0.022) * rng.standard_normal(t_len),
        index=dates,
        name="factor_ret",
    )
    forecaster = AllocationRegimeForecaster(jump_penalty=15.0, max_features_l1=1.8, min_train_obs=90, refit_every=15)
    fc_full = forecaster.walk_forward_forecast(ret_series)

    # Prefix causality check
    mut_ret = ret_series.copy()
    mut_ret.iloc[260:] = -0.08
    fc_mut = forecaster.walk_forward_forecast(mut_ret)
    pd.testing.assert_frame_equal(fc_full.iloc[:260], fc_mut.iloc[:260])

    valid_fc = fc_full.dropna()
    bull_days = valid_fc.index.isin(dates[true_state == 0])
    bear_days = valid_fc.index.isin(dates[true_state == 1])
    assert float(valid_fc.loc[bull_days, "forecast_bull_prob_t1"].mean()) > float(
        valid_fc.loc[bear_days, "forecast_bull_prob_t1"].mean()
    ) + 0.25


def test_hcgl_multi_asset_sign_constraints_and_group_sparsity():
    rng = np.random.default_rng(55)
    dates = pd.bdate_range("2024-01-02", periods=300)
    # Two correlated equity factors, one rate factor, and two pure noise factors
    f_eq = 0.01 * rng.standard_normal(300)
    factors = pd.DataFrame(
        {
            "EQ_US": f_eq + 0.002 * rng.standard_normal(300),
            "EQ_EU": 0.85 * f_eq + 0.004 * rng.standard_normal(300),
            "RATES": 0.005 * rng.standard_normal(300),
            "NOISE_1": 0.008 * rng.standard_normal(300),
            "NOISE_2": 0.80 * (0.008 * rng.standard_normal(300)),
        },
        index=dates,
    )
    clusters = cluster_tradable_factors(factors, corr_threshold=0.6)
    assert clusters["EQ_US"] == clusters["EQ_EU"]
    assert clusters["RATES"] != clusters["EQ_US"]

    assets = pd.DataFrame(
        {
            "SPY_ETF": 1.0 * factors["EQ_US"] + 0.003 * rng.standard_normal(300),
            "GOV_BOND": 0.9 * factors["RATES"] - 0.15 * factors["EQ_US"] + 0.002 * rng.standard_normal(300),
        },
        index=dates,
    )
    # Enforce non-negative equity loading on GOV_BOND (preventing negative equity hedge) and zero noise exposure
    res = hcgl_multi_asset_covariance(
        assets,
        factors,
        group_lasso=0.06,
        sign_constraints={("GOV_BOND", "EQ_US"): 1, ("GOV_BOND", "EQ_EU"): 1, ("SPY_ETF", "RATES"): 0},
    )
    assert res.loadings.loc["GOV_BOND", "EQ_US"] >= 0.0
    assert res.loadings.loc["GOV_BOND", "EQ_EU"] >= 0.0
    assert res.loadings.loc["SPY_ETF", "RATES"] == 0.0
    assert res.loadings.loc["SPY_ETF", "NOISE_1"] == 0.0
    eigvals = np.linalg.eigvalsh(res.covariance.to_numpy())
    assert (eigvals > 0.0).all()


def test_wasserstein_and_forman_ricci_curvature_contagion_diagnostics():
    rng = np.random.default_rng(88)
    dates = pd.bdate_range("2024-01-02", periods=160)
    # Two tight cliques of 4 nodes each, connected weakly -> bridge edges have negative Forman-Ricci curvature!
    c1 = rng.standard_normal(160)
    c2 = rng.standard_normal(160)
    cols = {}
    for i in range(4):
        cols[f"A{i}"] = c1 + 0.12 * rng.standard_normal(160)
    for i in range(4):
        cols[f"B{i}"] = c2 + 0.12 * rng.standard_normal(160)
    df = pd.DataFrame(cols, index=dates)

    w2 = wasserstein_distance_matrix(df, standardize=True)
    assert np.allclose(w2.to_numpy(), w2.to_numpy().T)
    assert np.allclose(np.diag(w2.to_numpy()), 0.0)
    # Triangle inequality check
    d = w2.to_numpy()
    assert d[0, 5] <= d[0, 1] + d[1, 5] + 1e-12

    snap = ricci_contagion_diagnostics(df, top_k_neighbors=3, standardize=True)
    edges = snap.edge_curvature
    same_clique = edges["node_u"].str[0] == edges["node_v"].str[0]
    bridge = ~same_clique
    assert bridge.any() and same_clique.any()
    assert float(edges.loc[bridge, "ricci_curvature"].mean()) < float(edges.loc[same_clique, "ricci_curvature"].mean())
    assert float(edges.loc[bridge, "ricci_curvature"].min()) < 0.0

    roll = rolling_ricci_contagion(df, window=40, step=10)
    assert "min_ricci_curvature" in roll.columns
    assert roll["min_ricci_curvature"].iloc[39:].notna().all()
