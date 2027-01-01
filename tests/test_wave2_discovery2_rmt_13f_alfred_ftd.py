"""
Validation tests for Wave 2 (Subspace-Projected BBP Cross-Covariance Cleaning, RIE Covariance,
RMT-Cleaned Principal Portfolios, Focused-Manager Form 13F Asset Embeddings, ALFRED Macro Vintage Surprises,
CFTC TFF Positioning, SEC Fails-to-Deliver, Form 8-K Catalyst/Voluntary Factors, Peters-Taylor Intangibles,
and Credit Impulse Diffusion).
"""
from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from factorlab.data.sources.cftc import cftc_positioning_features, parse_cftc_tff_table
from factorlab.data.sources.fred import FredClient, parse_alfred_vintages
from factorlab.data.sources.sec_13f import (
    FundBooks,
    filing_deadline_13f,
    focused_managers,
    fund_asset_embeddings,
    fund_embedding_panel,
)
from factorlab.data.sources.sec_fails import (
    estimate_ftd_borrow_bps,
    ftd_available_date,
    sec_fails_panel,
)
from factorlab.factors.library.equity import (
    EQUITY_FACTORS,
    SEC_PANEL_COLUMNS,
    catalyst_8k_flags,
    compute_equity_factors,
    sec_filing_panel,
    simulate_equity_panel,
    voluntary_8k_delta,
)
from factorlab.research.factor_combination import principal_portfolios
from factorlab.risk.rmt_cleaning import (
    bbp_clean_cross_covariance,
    bbp_clean_subspace_cross_covariance,
    bbp_singular_value_edge,
    rie_correlation,
    rie_covariance,
)


def test_bbp_singular_value_edge_analytical_limits_and_cross_cleaning():
    # 1. Small aspect ratios q1, q2 -> 0: s_+ -> sqrt(q1) + sqrt(q2)
    q1_small, q2_small = 1e-6, 4e-6
    assert bbp_singular_value_edge(q1_small, q2_small) == pytest.approx(
        np.sqrt(q1_small) + np.sqrt(q2_small), rel=2e-3
    )
    # 2. Fuss-Catalan exact constant at q1 = q2 = 1: s_+(1, 1) = 3 * sqrt(3) / 2
    assert bbp_singular_value_edge(1.0, 1.0) == pytest.approx(1.5 * np.sqrt(3.0), rel=1e-12)
    # 3. Rectangular limit q2 -> inf: s_+(q1, q2) / sqrt(q2) -> 1 + sqrt(q1)
    q1_rect, q2_rect = 0.25, 1e5
    assert bbp_singular_value_edge(q1_rect, q2_rect) / np.sqrt(q2_rect) == pytest.approx(
        1.0 + np.sqrt(q1_rect), rel=1e-3
    )

    # 4. Pure white noise cross-covariance has 0 retained singular values under known unit noise_scale
    rng = np.random.default_rng(42)
    t_obs, n1, n2 = 240, 36, 36
    y_null = rng.normal(0.0, 1.0, (t_obs, n1))
    x_null = rng.normal(0.0, 1.0, (t_obs, n2))
    pi_null = (y_null.T @ x_null) / float(t_obs)
    clean_null = bbp_clean_cross_covariance(pi_null, n_obs=t_obs, noise_scale=1.0)
    assert clean_null.n_retained <= 1
    assert np.linalg.norm(clean_null.cleaned) < 0.25 * np.linalg.norm(pi_null)

    # 5. Planted rank-2 asymmetric cross-predictability matrix is recovered with much lower MSE than raw sample
    u_true, _ = np.linalg.qr(rng.normal(size=(n1, 2)))
    v_true, _ = np.linalg.qr(rng.normal(size=(n2, 2)))
    pi_true = u_true @ np.diag([1.35, 1.05]) @ v_true.T
    x_sig = rng.normal(0.0, 1.0, (t_obs, n2))
    y_sig = x_sig @ pi_true.T + rng.normal(0.0, 1.0, (t_obs, n1))
    pi_hat = (y_sig.T @ x_sig) / float(t_obs)
    res_sig = bbp_clean_cross_covariance(
        pd.DataFrame(pi_hat, index=[f"Y{i}" for i in range(n1)], columns=[f"X{j}" for j in range(n2)]),
        n_obs=t_obs,
    )
    assert isinstance(res_sig.cleaned, pd.DataFrame)
    assert res_sig.n_retained >= 2
    err_raw = np.linalg.norm(pi_hat - pi_true, ord="fro")
    err_bbp = np.linalg.norm(res_sig.cleaned.to_numpy() - pi_true, ord="fro")
    assert err_bbp < 0.55 * err_raw


def test_rie_correlation_and_covariance_spd_under_rank_deficiency():
    rng = np.random.default_rng(7)
    t_obs, n_assets = 35, 60  # N > T: sample covariance is severely rank-deficient
    f_mkt = rng.normal(0.0, 0.015, (t_obs, 1))
    betas = rng.uniform(0.6, 1.4, (1, n_assets))
    vols = np.linspace(0.008, 0.030, n_assets)
    rets = f_mkt @ betas + rng.normal(0.0, 1.0, (t_obs, n_assets)) * vols[None, :]
    cols = [f"A{i:02d}" for i in range(n_assets)]
    ret_df = pd.DataFrame(rets, columns=cols)

    c_rie = rie_correlation(ret_df, is_returns=True)
    assert isinstance(c_rie, pd.DataFrame) and list(c_rie.columns) == cols
    np.testing.assert_allclose(np.diag(c_rie.to_numpy()), 1.0, atol=1e-12)
    evals_c = np.linalg.eigvalsh(c_rie.to_numpy())
    assert evals_c.min() > 0.05  # strictly SPD despite N=60 > T=35

    cov_rie = rie_covariance(ret_df, is_returns=True)
    sample_stds = ret_df.std(ddof=1).to_numpy()
    np.testing.assert_allclose(np.sqrt(np.diag(cov_rie.to_numpy())), sample_stds, rtol=1e-10)
    assert np.linalg.eigvalsh(cov_rie.to_numpy()).min() > 0.0


def test_principal_portfolios_bbp_cleaning_suppresses_noise_and_keeps_planted_lead_lag():
    rng = np.random.default_rng(99)
    n_dates, n_assets = 420, 16
    dates = pd.bdate_range("2022-01-03", periods=n_dates)
    cols = [f"P{i:02d}" for i in range(n_assets)]

    # Pure white noise: BBP cleaning zeroes out spurious cross-predictability positions
    s_null = pd.DataFrame(rng.normal(size=(n_dates, n_assets)), index=dates, columns=cols)
    r_null = pd.DataFrame(rng.normal(0.0, 0.01, size=(n_dates, n_assets)), index=dates, columns=cols)
    w_raw_null = principal_portfolios(
        s_null, r_null, horizon=1, window=180, min_obs=120, refit_every=20, sv_cleaning="none"
    )
    w_bbp_null = principal_portfolios(
        s_null, r_null, horizon=1, window=180, min_obs=120, refit_every=20, sv_cleaning="bbp", whiten_returns=True
    )
    assert w_bbp_null.abs().sum(axis=1).mean() < 0.35 * w_raw_null.abs().sum(axis=1).mean()

    # Planted rank-1 cross-asset lead-lag + heteroskedastic noise: BBP + whiten captures positive OOS pnl & is causal
    s_sig = rng.normal(size=(n_dates, n_assets))
    u_vec = np.zeros(n_assets)
    v_vec = np.zeros(n_assets)
    u_vec[:4] = 0.5
    v_vec[4:8] = 0.5
    het_vol = np.linspace(0.005, 0.035, n_assets)
    r_sig = rng.normal(0.0, 1.0, (n_dates, n_assets)) * het_vol[None, :]
    r_sig[1:] += 0.018 * np.outer(s_sig[:-1] @ v_vec, u_vec)

    s_df = pd.DataFrame(s_sig, index=dates, columns=cols)
    r_df = pd.DataFrame(r_sig, index=dates, columns=cols)
    w_bbp = principal_portfolios(
        s_df, r_df, horizon=1, window=180, min_obs=120, refit_every=20, sv_cleaning="bbp", whiten_returns=True
    )
    oos_pnl = (w_bbp.shift(1) * r_df).sum(axis=1).iloc[185:]
    assert float(oos_pnl.mean()) > 0.0

    # Strict causality check
    r_corrupt = r_df.copy()
    r_corrupt.iloc[300:] = -5.0 * r_corrupt.iloc[300:]
    w_bbp_corrupt = principal_portfolios(
        s_df, r_corrupt, horizon=1, window=180, min_obs=120, refit_every=20, sv_cleaning="bbp", whiten_returns=True
    )
    np.testing.assert_allclose(w_bbp.iloc[:299].to_numpy(), w_bbp_corrupt.iloc[:299].to_numpy(), equal_nan=True)


def test_alfred_vintage_macro_surprises_prevent_benchmark_revision_lookahead():
    # Construct synthetic monthly ALFRED observations for 18 months where month 15 is massively revised 3 months LATER
    obs = []
    base = 100.0
    for m in range(18):
        obs_dt = (pd.Timestamp("2023-01-01") + pd.DateOffset(months=m)).strftime("%Y-%m-%d")
        rel_dt = (pd.Timestamp("2023-01-01") + pd.DateOffset(months=m + 1) + pd.Timedelta(days=4)).strftime("%Y-%m-%d")
        val = base * (1.0 + 0.005 * (m + 1) + (0.002 if m % 2 == 0 else -0.001))
        if m == 15:
            # First print on rel_dt, then huge benchmark revision 90 days later (after month 16 was already released!)
            later_rev_dt = (pd.Timestamp(rel_dt) + pd.Timedelta(days=90)).strftime("%Y-%m-%d")
            day_before_rev = (pd.Timestamp(later_rev_dt) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            obs.append({"date": obs_dt, "realtime_start": rel_dt, "realtime_end": day_before_rev, "value": f"{val:.4f}"})
            obs.append({"date": obs_dt, "realtime_start": later_rev_dt, "realtime_end": "9999-12-31", "value": f"{val * 1.50:.4f}"})
        else:
            obs.append({"date": obs_dt, "realtime_start": rel_dt, "realtime_end": "9999-12-31", "value": f"{val:.4f}"})

    payload_revised = json.dumps({"observations": obs})
    obs_unrevised = [r for r in obs if not (r["date"] == "2024-04-01" and r["realtime_end"] == "9999-12-31")]
    for r in obs_unrevised:
        if r["date"] == "2024-04-01":
            r = dict(r, realtime_end="9999-12-31")
    obs_clean = [
        (dict(r, realtime_end="9999-12-31") if r["date"] == "2024-04-01" else r)
        for r in obs
        if not (r["date"] == "2024-04-01" and float(r["value"]) > 130.0)
    ]
    payload_unrevised = json.dumps({"observations": obs_clean})

    vint_df = parse_alfred_vintages(payload_revised, "INDPRO")
    assert len(vint_df) == 19
    assert vint_df["realtime_end"].notna().all()  # 9999-12-31 mapped cleanly without ns overflow

    from factorlab.data.sources._http import HttpClient

    c_rev = FredClient(api_key="test_key", http=HttpClient(cache_dir=None, transport=lambda url, h, t: payload_revised.encode("utf-8")))
    c_unrev = FredClient(api_key="test_key", http=HttpClient(cache_dir=None, transport=lambda url, h, t: payload_unrevised.encode("utf-8")))

    tbl = c_rev.first_release_table("INDPRO")
    row_15 = tbl.loc[tbl["date"] == pd.Timestamp("2024-04-01")].iloc[0]
    assert row_15["revision"] > 40.0  # revision captured in diagnostic column

    # Month 16 surprise (released 2024-06-05, BEFORE month 15's August benchmark revision!) must be IDENTICAL
    s_rev = c_rev.alfred_macro_surprises(series={"ip": "INDPRO"}, z_window=12, min_periods=6)
    s_unrev = c_unrev.alfred_macro_surprises(series={"ip": "INDPRO"}, z_window=12, min_periods=6)
    pd.testing.assert_frame_equal(s_rev, s_unrev)


def test_cftc_tff_parser_and_causal_dissemination_lag():
    with pytest.raises(ValueError, match="publication_lag_days must be >= 3"):
        parse_cftc_tff_table("dummy", publication_lag_days=2)

    rows = ["Market_and_Exchange_Names,Report_Date_as_YYYY-MM-DD,Open_Interest_All,Asset_Mgr_Positions_Long_All,Asset_Mgr_Positions_Short_All,Lev_Money_Positions_Long_All,Lev_Money_Positions_Short_All"]
    tuesdays = pd.date_range("2025-01-07", periods=22, freq="W-TUE")
    for k, dt in enumerate(tuesdays):
        oi = 2_000_000
        am_l = 900_000 + k * 10_000
        am_s = 400_000
        lm_l = 250_000
        lm_s = 550_000 + k * 5_000
        rows.append(f"E-MINI S&P 500 - CHICAGO MERCANTILE EXCHANGE,{dt:%Y-%m-%d},{oi},{am_l},{am_s},{lm_l},{lm_s}")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("FinFutYY.txt", "\n".join(rows))

    parsed = parse_cftc_tff_table(buf.getvalue(), publication_lag_days=4)
    assert len(parsed) == 22
    # An ordinary week: published on Friday, available the day after (Tuesday + 4 days). The report of 7 January 2025
    # came out on Monday 13 January, because the government was closed on Thursday 9 January (day of mourning).
    lag_days = (parsed["available_date"] - parsed["report_date"]).dt.days
    assert lag_days.iloc[0] == 7
    assert (lag_days.iloc[1:] == 4).all()

    cal = pd.bdate_range("2025-01-06", "2025-06-16")
    feats = cftc_positioning_features(parsed, contracts={"sp500": "E-MINI S&P 500"}, z_window=16, min_periods=6, calendar=cal)
    # The report of Tuesday 2025-01-07 is published at 15:30 ET on Monday 2025-01-13: first visible on Tuesday 14
    assert feats.loc["2025-01-10", "sp500_asset_mgr_net"] != feats.loc["2025-01-10", "sp500_asset_mgr_net"]
    assert feats.loc["2025-01-13", "sp500_asset_mgr_net"] != feats.loc["2025-01-13", "sp500_asset_mgr_net"]
    assert feats.loc["2025-01-14", "sp500_asset_mgr_net"] > 0.20
    assert feats.loc["2025-01-20", "sp500_asset_mgr_net"] > feats.loc["2025-01-17", "sp500_asset_mgr_net"]
    assert feats["sp500_asset_mgr_z"].dropna().iloc[-1] > 1.0


def test_sec_fails_panel_dissemination_lag_cleared_fails_and_borrow_proxy():
    # Day 4 in first half-month -> available 15th + 17 days = Feb 1
    av = ftd_available_date(pd.DatetimeIndex(["2025-01-06", "2025-01-22"]), dissemination_lag_days=17)
    assert av[0] == pd.Timestamp("2025-02-01")
    assert av[1] == pd.Timestamp("2025-02-17")

    fails = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-06", "2025-01-14", "2025-01-14"]),
            "cusip": ["111111100", "222222200", "111111100"],
            "symbol": ["AAA", "BBB", "AAA"],
            "fails": [50_000.0, 200_000.0, 80_000.0],
            "price": [20.0, 30.0, 21.0],
        }
    )
    # Add a third ticker CCC that failed on Jan 6 and CLEARED before Jan 14 (the max settlement date of the batch)
    fails = pd.concat(
        [
            fails,
            pd.DataFrame(
                {
                    "date": [pd.Timestamp("2025-01-06")],
                    "cusip": ["333333300"],
                    "symbol": ["CCC"],
                    "fails": [120_000.0],
                    "price": [15.0],
                }
            ),
        ],
        ignore_index=True,
    )
    sessions = pd.bdate_range("2025-01-06", "2025-02-10")
    idx = pd.MultiIndex.from_product([sessions, ["AAA", "BBB", "CCC"]], names=["date", "ticker"])
    panel_ftd = sec_fails_panel(idx, fails, dissemination_lag_days=17)

    # Strictly NaN through Friday Jan 31 (before Feb 1 dissemination)
    assert panel_ftd.loc[: pd.Timestamp("2025-01-31")]["ftd_shares"].isna().all()
    # Visible starting Monday Feb 3; CCC cleared by Jan 14 so its open fails at end of batch is 0.0, not 120,000!
    feb3 = panel_ftd.xs(pd.Timestamp("2025-02-03"), level=0)
    assert feb3.loc["AAA", "ftd_shares"] == 80_000.0
    assert feb3.loc["BBB", "ftd_shares"] == 200_000.0
    assert feb3.loc["CCC", "ftd_shares"] == 0.0

    borrow = estimate_ftd_borrow_bps(np.array([0.0, 0.005, 0.05]))
    assert borrow[0] == pytest.approx(35.0)
    assert borrow[0] < borrow[1] < borrow[2] <= 2500.0


def test_13f_asset_embeddings_procrustes_pit_and_all_13_new_wave2_factors():
    # 1. Test fund_asset_embeddings & fund_embedding_panel PIT deadline gating on a 2-quarter FundBooks
    assets = pd.Index([f"S{i:02d}" for i in range(10)], name="asset")
    managers = pd.Index([f"M{m:02d}" for m in range(8)], name="manager")
    periods = pd.DatetimeIndex(["2024-03-31", "2024-06-30"])
    rng = np.random.default_rng(123)
    w_q1 = np.zeros((8, 10))
    w_q1[:4, :5] = rng.uniform(0.12, 0.24, (4, 5))
    w_q1[4:, 5:] = rng.uniform(0.12, 0.24, (4, 5))
    w_q1 = w_q1 / w_q1.sum(axis=1, keepdims=True)
    w_q2 = np.clip(w_q1 + rng.normal(0.0, 0.01, (8, 10)), 0.0, None)
    w_q2 = w_q2 / w_q2.sum(axis=1, keepdims=True)

    ownership_dict = {periods[0]: sparse.csr_matrix(w_q1 * 0.05), periods[1]: sparse.csr_matrix(w_q2 * 0.05)}
    weight_dict = {periods[0]: sparse.csr_matrix(w_q1), periods[1]: sparse.csr_matrix(w_q2)}
    cap_table = pd.DataFrame(1e9, index=periods, columns=assets)
    pos_table = pd.DataFrame(5.0, index=periods, columns=managers)
    mgr_names = pd.Series([f"Mgr {m}" for m in range(8)], index=managers)
    books = FundBooks(assets, managers, ownership_dict, weight_dict, cap_table, pos_table, mgr_names)

    emb_tbl = fund_asset_embeddings(books, n_components=3, min_holders=2)
    assert list(emb_tbl.columns) == ["asset_emb_1", "asset_emb_2", "asset_emb_3"]
    e1 = emb_tbl.xs(periods[0], level=0).to_numpy()
    e2 = emb_tbl.xs(periods[1], level=0).to_numpy()
    # Procrustes keeps Q1 and Q2 coordinates closely aligned when books barely move
    assert np.corrcoef(e1[:, 0], e2[:, 0])[0, 1] > 0.90

    sessions = pd.bdate_range("2024-04-01", "2024-09-10")
    p_idx = pd.MultiIndex.from_product([sessions, assets], names=["date", "asset"])
    emb_panel = fund_embedding_panel(p_idx, emb_tbl)
    q1_deadline = filing_deadline_13f(periods[0])
    assert emb_panel.loc[emb_panel.index.get_level_values(0) <= q1_deadline].isna().all().all()
    assert emb_panel.loc[emb_panel.index.get_level_values(0) > q1_deadline].notna().any().all()

    # 2. Test 8-K catalyst & voluntary helpers + sec_filing_panel
    f_sessions = pd.bdate_range("2024-06-03", periods=10)
    filings = pd.DataFrame(
        {
            "accession": ["a1", "a2", "a3"],
            "form": ["8-K", "8-K", "8-K"],
            "items": ["1.01,8.01", "2.02,7.01", "7.01"],
            "filed": ["2024-06-04", "2024-06-05", "2024-06-06"],
            "accepted": ["2024-06-04 08:30:00", "2024-06-05 07:00:00", "2024-06-06 17:15:00"],
        }
    )
    cat_flags = catalyst_8k_flags(filings, f_sessions)
    # a1 (1.01,8.01 before open) -> 2024-06-04; a2 has 2.02 (earnings) -> excluded; a3 after 16:00 -> next session 2024-06-07
    assert list(cat_flags.index[cat_flags == 1.0]) == [pd.Timestamp("2024-06-04"), pd.Timestamp("2024-06-07")]
    v_delta = voluntary_8k_delta(filings, f_sessions, window=126)
    assert v_delta.iloc[-1] == 3.0  # a1(8.01), a2(7.01), a3(7.01) all in recent 126d vs 0 in prior 126d
    assert {"sec_catalyst_8k", "sec_voluntary_8k_delta"} <= set(SEC_PANEL_COLUMNS)

    # 3. Verify all 11 retained Wave 2 catalogue factors compute cleanly without warnings
    new_wave2_names = [
        "knowledge_capital_yield",
        "intangible_roe",
        "total_q_investment",
        "sec_8k_catalyst_drift",
        "sec_voluntary_8k_delta",
        "bbp_intraday_network_lead",
        "credit_impulse_lead",
        "fails_to_deliver_ratio",
        "abnormal_fails_to_deliver",
        "emb_peer_intraday_lead",
        "emb_implied_valuation_gap",
    ]
    assert set(new_wave2_names) <= set(EQUITY_FACTORS)
    assert "vol_window_rolloff_pressure" not in EQUITY_FACTORS
    assert "emb_peer_day_night_spread" not in EQUITY_FACTORS
    sim_panel = simulate_equity_panel(n_dates=420, n_assets=24, seed=21)
    fac_vals = compute_equity_factors(sim_panel, new_wave2_names, universe_col="in_universe")
    assert list(fac_vals.columns) == new_wave2_names
    assert (fac_vals.notna().mean() > 0.25).all()
    assert (fac_vals.groupby(level=0).std().mean() > 0.0).all()


def test_adversarial_audit_subspace_bbp_rescues_n500_t252_and_13f_excludes_passive_giants():
    """
    Regression test covering both Synthesis-II adversarial audit checks:
    1. At N = 500, T = 252 (q = N / T ~= 1.98), raw N x N BBP thresholding requires daily residual
       RMS(IC) > 1 / sqrt(252) ~= 0.063 (bulk edge s_+(2, 2) ~= 4.20) and collapses realistic equity
       cross-cluster lead-lag signals (stock-level RMS(IC) ~= 0.025-0.032) to the 500 x 500 zero matrix.
       Subspace-projected BBP (`bbp_clean_subspace_cross_covariance`, projecting strictly onto an
       x_past-measurable K = 16 orthonormal basis so q_K = 16 / 252 ~= 0.063) preserves exact null
       rejection under pure noise while cleanly recovering the planted lead-lag mode!
    2. `fund_asset_embeddings(..., focused_only=True)` excludes a 250-stock low-churn passive index
       giant via `focused_managers(books)` when active focused managers are present.
    """
    rng = np.random.default_rng(20261231)
    t_obs, n_assets, n_clusters = 252, 500, 12

    # 1a. Pure independent white noise at N = 500, T = 252: exact zero false positives
    x_null = rng.standard_normal((t_obs, n_assets))
    y_null = rng.standard_normal((t_obs, n_assets))
    sub_null = bbp_clean_subspace_cross_covariance(x_null, y_null, max_subspace_dim=16, max_aspect_ratio=0.15)
    assert sub_null.n_retained == 0
    assert float(np.linalg.norm(sub_null.cleaned)) == 0.0

    # 1b. Exact RMT phase-transition check at N = 500, T = 252 (q ~= 1.98, sigma_crit = sqrt(500/252) ~= 1.41):
    #     Isotropic specific residuals X ~ N(0, I_500) with planted rank-1 cross-cluster lead-lag spike
    #     sigma_true = 0.75 (daily stock-level RMS(IC) = 0.75 / sqrt(500) ~= 0.0335 < 1/sqrt(252) ~= 0.0630).
    q_clusters, _ = np.linalg.qr(rng.standard_normal((n_assets, n_clusters)))  # (500, 12) orthonormal clusters
    x_iso = rng.standard_normal((t_obs, n_assets))
    lead_signal = x_iso @ q_clusters[:, 0]
    y_iso = 0.75 * np.outer(lead_signal, q_clusters[:, 1]) + rng.standard_normal((t_obs, n_assets))

    xc_iso = (x_iso - x_iso.mean(axis=0)) / x_iso.std(axis=0)
    yc_iso = (y_iso - y_iso.mean(axis=0)) / y_iso.std(axis=0)
    raw_cross_500 = (xc_iso.T @ yc_iso) / float(t_obs)
    raw_bbp = bbp_clean_cross_covariance(raw_cross_500, n_obs=t_obs, noise_scale=1.0)
    assert raw_bbp.n_retained == 0  # Raw 500x500 BBP collapses completely below sigma_crit ~= 1.41!

    planted_dir = np.outer(q_clusters[:, 0], q_clusters[:, 1])
    sub_basis = bbp_clean_subspace_cross_covariance(
        x_iso, y_iso, basis=q_clusters, max_subspace_dim=16, max_aspect_ratio=0.15
    )
    assert sub_basis.n_retained >= 1  # Subspace BBP (q_K = 12/252 ~= 0.048) rescues the planted spike!
    assert float(np.sum(np.asarray(sub_basis.cleaned) * planted_dir)) > 0.25

    # 1c. Clustered X_past without exogenous basis (`basis=None`):
    #     Contemporaneous cluster covariance in X_past causes raw 500x500 isotropic BBP to emit false
    #     positives even against PURE WHITE-NOISE Y, whereas subspace BBP whitens the top-K X_past
    #     basis portfolios (`ux / std(ux)`), giving 0 false positives under noise and clean recovery under signal!
    f_past = rng.standard_normal((t_obs, n_clusters))
    x_clustered = 2.2 * (f_past @ q_clusters.T) + rng.standard_normal((t_obs, n_assets))
    y_pure_noise = rng.standard_normal((t_obs, n_assets))
    xc_cl = (x_clustered - x_clustered.mean(axis=0)) / x_clustered.std(axis=0)
    yc_noise = (y_pure_noise - y_pure_noise.mean(axis=0)) / y_pure_noise.std(axis=0)
    assert bbp_clean_cross_covariance((xc_cl.T @ yc_noise) / float(t_obs), n_obs=t_obs, noise_scale=1.0).n_retained > 0
    assert (
        bbp_clean_subspace_cross_covariance(
            x_clustered, y_pure_noise, basis=None, max_subspace_dim=16, max_aspect_ratio=0.15
        ).n_retained
        == 0
    )

    y_clustered = 0.85 * np.outer(f_past[:, 0], q_clusters[:, 1]) + y_pure_noise
    sub_auto = bbp_clean_subspace_cross_covariance(
        x_clustered, y_clustered, basis=None, max_subspace_dim=16, max_aspect_ratio=0.15
    )
    assert sub_auto.n_retained >= 1
    assert float(np.sum(np.asarray(sub_auto.cleaned) * planted_dir)) > 0.20

    # 2. Focused-manager filter excludes a 250-position zero-churn passive index giant in 13F embeddings
    assets = pd.Index([f"EQ{i:03d}" for i in range(250)], name="asset")
    managers = pd.Index(["PASSIVE_GIANT", "ACT_1", "ACT_2", "ACT_3", "ACT_4", "ACT_5"], name="manager")
    periods = pd.DatetimeIndex(["2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31", "2024-03-31", "2024-06-30"])
    caps = np.linspace(2e11, 2e9, len(assets))
    w_mkt = caps / caps.sum()

    own_all, w_all = {}, {}
    own_act, w_act = {}, {}
    pos_rows = []
    for q_idx, per in enumerate(periods):
        w_q = np.zeros((len(managers), len(assets)), dtype=float)
        # Manager 0: cap-weighted passive giant holding all 250 names every quarter with ~0 churn
        w_q[0, :] = w_mkt
        # Managers 1..5: focused active funds (25 positions each, > 20% quarterly churn)
        for m in range(1, len(managers)):
            start = ((m - 1) * 35 + q_idx * 8) % (len(assets) - 25)
            sel_idx = np.arange(start, start + 25)
            tilts = rng.uniform(0.5, 1.5, size=25)
            w_q[m, sel_idx] = tilts / tilts.sum()
        own_all[per] = sparse.csr_matrix(w_q * 0.08)
        w_all[per] = sparse.csr_matrix(w_q)
        own_act[per] = sparse.csr_matrix(w_q[1:] * 0.08)
        w_act[per] = sparse.csr_matrix(w_q[1:])
        pos_rows.append([250.0, 25.0, 25.0, 25.0, 25.0, 25.0])

    cap_df = pd.DataFrame(np.broadcast_to(caps[None, :], (len(periods), len(assets))), index=periods, columns=assets)
    pos_df = pd.DataFrame(pos_rows, index=periods, columns=managers)
    names_s = pd.Series(["Passive Index Giant", "Active 1", "Active 2", "Active 3", "Active 4", "Active 5"], index=managers)
    books_all = FundBooks(assets, managers, own_all, w_all, cap_df, pos_df, names_s)
    books_act = FundBooks(assets, managers[1:], own_act, w_act, cap_df, pos_df.iloc[:, 1:], names_s.iloc[1:])

    foc = focused_managers(books_all)
    last_p = periods[-1]
    assert not bool(foc.loc[last_p, "PASSIVE_GIANT"])
    assert bool(foc.loc[last_p, ["ACT_1", "ACT_2", "ACT_3", "ACT_4", "ACT_5"]].all())

    emb_focused = fund_asset_embeddings(books_all, n_components=3, min_holders=1, focused_only=True)
    emb_active_only = fund_asset_embeddings(books_act, n_components=3, min_holders=1, focused_only=True)
    # On the post-burn-in quarter where focused_managers is active, PASSIVE_GIANT has zero influence
    e_foc_last = emb_focused.xs(last_p, level=0).dropna()
    e_act_last = emb_active_only.xs(last_p, level=0).dropna()
    assert list(e_foc_last.index) == list(e_act_last.index)
    # Compare column subspaces (up to Procrustes rotation from earlier burn-in quarters)
    p_foc = e_foc_last.to_numpy() @ np.linalg.pinv(e_foc_last.to_numpy())
    p_act = e_act_last.to_numpy() @ np.linalg.pinv(e_act_last.to_numpy())
    np.testing.assert_allclose(p_foc, p_act, atol=1e-10)


def test_zca_exogenous_basis_whitening_and_singular_rie_nullspace_calibration():
    """
    1. Exogenous cluster basis with strong off-diagonal factor correlations (rho = 0.70 across K = 12
       projected cluster portfolios): full K x K ZCA whitening eliminates false-positive spikes under
       independent X_past and Y_next (n_retained == 0), while recovering a planted cross-cluster signal.
    2. Singular-regime RIE correlation (N = 200 > T = 100, q = 2.0): Ledoit-Wolf (2020) analytical
       nullspace shrinkage recovers true bulk eigenvalue ~0.65 on 1-factor ground truth (C = 0.35 * 1 1' + 0.65 * I)
       and ~1.0 on isotropic white noise (C = I_200), rather than collapsing nullspace eigenvalues below 0.25.
    """
    rng = np.random.default_rng(202701)
    t_obs, n_assets, k_cl = 252, 400, 12
    q_exog, _ = np.linalg.qr(rng.standard_normal((n_assets, k_cl)))

    # Strongly correlated cluster factor drives both X_past and independent Y_next contemporaneously
    m_x = rng.standard_normal((t_obs, 1))
    m_y = rng.standard_normal((t_obs, 1))
    cl_x = np.sqrt(0.75) * m_x + np.sqrt(0.25) * rng.standard_normal((t_obs, k_cl))
    cl_y_null = np.sqrt(0.75) * m_y + np.sqrt(0.25) * rng.standard_normal((t_obs, k_cl))
    x_corr_cl = 2.5 * (cl_x @ q_exog.T) + rng.standard_normal((t_obs, n_assets))
    y_corr_null = 2.5 * (cl_y_null @ q_exog.T) + rng.standard_normal((t_obs, n_assets))

    res_exog_null = bbp_clean_subspace_cross_covariance(
        x_corr_cl, y_corr_null, basis=q_exog, max_subspace_dim=16, max_aspect_ratio=0.15
    )
    assert res_exog_null.n_retained == 0
    assert float(np.linalg.norm(res_exog_null.cleaned)) == 0.0

    # Planted cross-cluster lead-lag from cluster 0 -> cluster 1 under the same correlated market factor
    y_corr_sig = y_corr_null + 1.15 * np.outer(cl_x[:, 0], q_exog[:, 1])
    res_exog_sig = bbp_clean_subspace_cross_covariance(
        x_corr_cl, y_corr_sig, basis=q_exog, max_subspace_dim=16, max_aspect_ratio=0.15
    )
    assert res_exog_sig.n_retained >= 1
    assert float(np.sum(np.asarray(res_exog_sig.cleaned) * np.outer(q_exog[:, 0], q_exog[:, 1]))) > 0.15

    # Singular-regime RIE (N = 200, T = 100 => q ~= 2.02, 101 nullspace zero sample eigenvalues)
    t_sing, n_sing = 100, 200
    x_iso_sing = rng.standard_normal((t_sing, n_sing))
    ev_iso = np.linalg.eigvalsh(np.asarray(rie_correlation(x_iso_sing, is_returns=True)))
    assert float(ev_iso[:101].mean()) == pytest.approx(1.0, abs=0.18)

    f_1 = rng.standard_normal((t_sing, 1))
    x_1f = np.sqrt(0.35) * f_1 + np.sqrt(0.65) * rng.standard_normal((t_sing, n_sing))
    ev_1f = np.linalg.eigvalsh(np.asarray(rie_correlation(x_1f, is_returns=True)))
    # True bulk eigenvalue is 0.65 (previous heuristic floor collapsed nullspace below ~0.20)
    assert float(ev_1f[:101].mean()) == pytest.approx(0.65, abs=0.15)


def test_structured_characteristic_rie_covariance_and_cca_slope_calibration():
    """
    Round-2/3 Section 3.1 & 3.4 Regression Tests:
    1. Sub-critical characteristic factor shrinkage in unsupervised RIE: at N = 300, T = 150 (q = 2.0,
       BBP threshold lambda_crit = 1 + sqrt(2) ~= 2.41), 3 tradable style characteristics each explaining
       ~0.85% of total variance sit inside/near the Marchenko-Pastur bulk and get shrunk toward 1.0 by
       unsupervised rie_covariance (underestimating a characteristic-tilted portfolio's volatility by >1.45x),
       whereas structured_characteristic_rie_covariance estimates Omega_F explicitly and calibrates
       ex-ante portfolio volatility accurately against population truth.
    2. Unbiased canonical-correlation slope scale in bbp_clean_subspace_cross_covariance: verify lifting
       via rel_sqrt_y restores exact conditional-expectation scale without (1 - rho_raw^2)^(-1/2) inflation.
    """
    from factorlab.risk.rmt_cleaning import structured_characteristic_rie_covariance

    rng = np.random.default_rng(202705)
    t_obs, n_assets = 150, 300
    b_chars = rng.standard_normal((n_assets, 3))
    b_chars -= b_chars.mean(axis=0, keepdims=True)
    b_chars /= b_chars.std(axis=0, keepdims=True)

    sigma_mkt = 0.012
    sigma_char = 0.0022  # per-unit char daily vol; N * sigma_char^2 / sigma_eps^2 ~= 300 * 4.84e-6 / 4e-4 ~= 3.63 (near bulk edge)
    sigma_eps = 0.020
    f_mkt = rng.normal(0.0, sigma_mkt, size=(t_obs, 1))
    f_char = rng.normal(0.0, sigma_char, size=(t_obs, 3))
    eps = rng.normal(0.0, sigma_eps, size=(t_obs, n_assets))
    rets = f_mkt + f_char @ b_chars.T + eps

    cov_true = (
        (sigma_mkt ** 2) * np.ones((n_assets, n_assets))
        + (sigma_char ** 2) * (b_chars @ b_chars.T)
        + (sigma_eps ** 2) * np.eye(n_assets)
    )
    # Dollar-neutral portfolio directly tilted onto the 3 tradable characteristics
    w_char = b_chars @ np.array([1.0, -0.8, 0.6])
    w_char -= w_char.mean()
    w_char /= np.sum(np.abs(w_char))  # unit L1 gross leverage

    true_vol = float(np.sqrt(w_char @ cov_true @ w_char))
    cov_unsup = np.asarray(rie_covariance(rets, is_returns=True), dtype=float)
    cov_struct = np.asarray(
        structured_characteristic_rie_covariance(
            pd.DataFrame(rets), pd.DataFrame(b_chars), add_intercept=True, gls=True
        ),
        dtype=float,
    )
    unsup_vol = float(np.sqrt(w_char @ cov_unsup @ w_char))
    struct_vol = float(np.sqrt(w_char @ cov_struct @ w_char))

    # Unsupervised RIE shrinks sub-critical characteristic directions into the bulk (underestimating true_vol)
    assert true_vol / unsup_vol > 1.35
    # Structured characteristic + RIE residual covariance tracks population true_vol within ~15%
    assert struct_vol == pytest.approx(true_vol, rel=0.16)
    assert float(np.min(np.linalg.eigvalsh(cov_struct))) > 0.0

    # Section 3.4: Unbiased large-sample subspace slope check (mode="hard") without (1 - rho^2)^(-1/2) inflation
    t_large, n_sub, k_sub = 1600, 120, 6
    q_b, _ = np.linalg.qr(rng.standard_normal((n_sub, k_sub)))
    x_lg = rng.standard_normal((t_large, n_sub))
    beta_true = 0.80
    y_lg = beta_true * np.outer(x_lg @ q_b[:, 0], q_b[:, 1]) + rng.standard_normal((t_large, n_sub))
    res_hard = bbp_clean_subspace_cross_covariance(
        x_lg, y_lg, basis=q_b, max_subspace_dim=8, max_aspect_ratio=0.15, mode="hard"
    )
    recovered_slope = float(np.sum(np.asarray(res_hard.cleaned) * np.outer(q_b[:, 0], q_b[:, 1])))
    # True standardized cross-covariance is ~0.80 / sqrt(1 + 0.80^2 / 120) ~= 0.798 (not inflated ~1.28x to ~1.02)
    assert recovered_slope == pytest.approx(beta_true, rel=0.12)



