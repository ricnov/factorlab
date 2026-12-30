from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from factorlab.portfolio.optimization import (
    ConstrainedMeanVarianceOptimizer,
    GarleanuPedersenOptimizer,
    TaxAwarePortfolioOptimizer,
    TaxLot,
    compute_wash_sale_bounds,
    parse_tax_lots,
)
from factorlab.research import (
    AdaptiveConformalAlpha,
    conformal_cost_gate,
)
from factorlab.risk import (
    CROWDING_FACTOR,
    CrowdingConditionedRiskModel,
    FactorRiskModel,
    factor_comomentum,
    simulate_factor_panel,
)


def _make_returns(n_dates: int = 160, n_assets: int = 6, seed: int = 17) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    assets = [f"A{i}" for i in range(n_assets)]
    mkt = rng.normal(0.0003, 0.010, size=(n_dates, 1))
    idio = rng.normal(0.0, 0.012, size=(n_dates, n_assets))
    betas = np.linspace(0.7, 1.3, n_assets)[None, :]
    return pd.DataFrame(mkt * betas + idio, index=dates, columns=assets)


def test_matrix_gp_diagonal_equivalence_migration_boost_and_liquidity_rates():
    rets = _make_returns(n_dates=160, n_assets=6, seed=11)
    assets = list(rets.columns)

    decays = {"fast": 0.35, "med": 0.12, "slow": 0.03}
    phi_diag = pd.DataFrame(
        np.diag([decays["fast"], decays["med"], decays["slow"]]),
        index=["fast", "med", "slow"],
        columns=["fast", "med", "slow"],
    )

    # 1. Exact diagonal equivalence of M(Phi) to scalar step_multiplier
    m_diag = GarleanuPedersenOptimizer.compute_matrix_persistence_multiplier(
        phi_diag, gamma=2.5, kappa=6.0, rho=0.99, bars_per_step=5.0, signal_horizon=21.0
    )
    expected_diag = np.diag(
        [
            GarleanuPedersenOptimizer.step_multiplier(
                decays[k], gamma=2.5, kappa=6.0, rho=0.99, bars_per_step=5.0, signal_horizon=21.0
            )
            for k in ("fast", "med", "slow")
        ]
    )
    np.testing.assert_allclose(m_diag, expected_diag, rtol=1e-10, atol=1e-11)

    signals = pd.DataFrame(
        {
            "fast": [0.0020, -0.0015, 0.0005, -0.0005, 0.0002, -0.0007],
            "med": [0.0004, 0.0003, -0.0006, 0.0002, -0.0002, -0.0001],
            "slow": [-0.0002, 0.0008, 0.0001, -0.0004, 0.0003, -0.0006],
        },
        index=assets,
    )
    prev_w = pd.Series(1.0 / len(assets), index=assets)

    gp_scalar = GarleanuPedersenOptimizer(
        risk_aversion=2.5,
        tcost_aversion=6.0,
        discount_factor=0.99,
        sleeve_decays=decays,
        ic=None,
        min_weight=0.0,
        max_weight=0.50,
    ).fit(rets)
    w_scalar = gp_scalar.transform(signals, current_weights=prev_w)

    gp_mat_diag = GarleanuPedersenOptimizer(
        risk_aversion=2.5,
        tcost_aversion=6.0,
        discount_factor=0.99,
        sleeve_decays=decays,
        decay_matrix=phi_diag,
        ic=None,
        min_weight=0.0,
        max_weight=0.50,
    ).fit(rets)
    w_mat_diag = gp_mat_diag.transform(signals, current_weights=prev_w)
    np.testing.assert_allclose(w_scalar.to_numpy(), w_mat_diag.to_numpy(), atol=1e-7)

    # 2. Cross-horizon migration boost: fast signal migrating positively into persistent slow signal (Phi_{slow, fast} < 0)
    phi_coupled = phi_diag.copy()
    phi_coupled.loc["slow", "fast"] = -0.18
    m_coupled = GarleanuPedersenOptimizer.compute_matrix_persistence_multiplier(
        phi_coupled, gamma=2.5, kappa=6.0, rho=0.99
    )
    eff_weights_diag = np.ones(3) @ GarleanuPedersenOptimizer.compute_matrix_persistence_multiplier(
        phi_diag, gamma=2.5, kappa=6.0, rho=0.99
    )
    eff_weights_coupled = np.ones(3) @ m_coupled
    assert eff_weights_coupled[0] > eff_weights_diag[0] + 0.05

    gp_coupled = GarleanuPedersenOptimizer(
        risk_aversion=2.5,
        tcost_aversion=6.0,
        discount_factor=0.99,
        sleeve_decays=decays,
        decay_matrix=phi_coupled,
        ic=None,
        min_weight=0.0,
        max_weight=0.60,
    ).fit(rets)
    gp_coupled.transform(signals, current_weights=prev_w)
    # Asset A0 has the strongest positive 'fast' signal, so coupled aim tilts more heavily into A0
    assert float(gp_coupled.aim_weights_.loc["A0"]) > float(gp_mat_diag.aim_weights_.loc["A0"]) + 1e-3

    # 3. Causal vector-AR(1) decay matrix estimation & Schur stability
    rng = np.random.default_rng(29)
    n_t = 140
    dates = rets.index[:n_t]
    idx = pd.MultiIndex.from_product([dates, assets], names=["date", "asset"])
    z_state = np.zeros((n_t, len(assets), 3), dtype=float)
    t_true = np.array([[0.70, 0.0, 0.0], [0.10, 0.88, 0.0], [0.08, 0.05, 0.96]])
    for t in range(1, n_t):
        z_state[t] = z_state[t - 1] @ t_true.T + rng.normal(0.0, 0.35, size=(len(assets), 3))
    panel_sleeves = pd.DataFrame(
        z_state.reshape(-1, 3),
        index=idx,
        columns=["fast", "med", "slow"],
    )
    cutoff = dates[100]
    dm_1 = GarleanuPedersenOptimizer.estimate_sleeve_decay_matrix(
        panel_sleeves, as_of=cutoff, prior_decays=decays
    )
    panel_mut = panel_sleeves.copy()
    panel_mut.loc[panel_mut.index.get_level_values(0) > cutoff] = 999.0
    dm_2 = GarleanuPedersenOptimizer.estimate_sleeve_decay_matrix(
        panel_mut, as_of=cutoff, prior_decays=decays
    )
    pd.testing.assert_frame_equal(dm_1, dm_2)
    # Default structure='lower_triangular' zeroes reverse slow-to-fast upper-triangular transitions
    assert float(dm_1.loc["fast", "med"]) == 0.0
    assert float(dm_1.loc["fast", "slow"]) == 0.0
    assert float(dm_1.loc["med", "slow"]) == 0.0
    spec_radius = float(np.max(np.abs(np.linalg.eigvals(np.eye(3) - dm_1.to_numpy()))))
    assert spec_radius <= 0.9901

    # 4. Heterogeneous per-asset liquidity trade rates
    tcost_scale = pd.Series({"A0": 0.20, "A1": 0.50, "A2": 1.0, "A3": 1.0, "A4": 2.5, "A5": 5.0})
    gp_het = GarleanuPedersenOptimizer(
        risk_aversion=2.5,
        tcost_aversion=6.0,
        discount_factor=0.99,
        sleeve_decays=decays,
        asset_tcost_scale=tcost_scale,
        ic=None,
        min_weight=0.0,
        max_weight=0.60,
    ).fit(rets)
    w_het = gp_het.transform(signals, current_weights=prev_w)
    assert gp_het.asset_trade_rates_ is not None
    assert float(gp_het.asset_trade_rates_.loc["A0"]) > float(gp_het.asset_trade_rates_.loc["A5"])
    assert np.isclose(float(w_het.sum()), 1.0, atol=1e-6)


def test_boyd_two_pass_tax_aware_optimizer_loss_harvesting_hifo_and_wash_sales():
    rets = _make_returns(n_dates=180, n_assets=4, seed=42)
    assets = list(rets.columns)  # A0, A1, A2, A3
    as_of = pd.Timestamp("2025-06-30")
    prices = pd.Series({"A0": 100.0, "A1": 100.0, "A2": 100.0, "A3": 100.0})

    # A0 carries a deep underwater ST loss lot (bought at $160 -> now $100);
    # A1 carries an appreciated ST gain lot (bought at $55 -> now $100);
    # A2 & A3 are unheld replacement candidates with positive alpha.
    lots = [
        TaxLot(asset="A0", shares=300.0, cost_basis=160.0, acquired_date=pd.Timestamp("2025-01-15"), lot_id="A0_LOSS"),
        TaxLot(asset="A1", shares=300.0, cost_basis=55.0, acquired_date=pd.Timestamp("2025-01-15"), lot_id="A1_GAIN"),
    ]
    # Equal zero alpha on A0 and A1, positive alpha on A2 and A3, plus $40,000 cash (total NAV = $100,000)
    signals = pd.Series({"A0": 0.0, "A1": 0.0, "A2": 0.0012, "A3": 0.0012})

    tax_opt = TaxAwarePortfolioOptimizer(
        risk_aversion=2.0,
        short_term_tax_rate=0.37,
        long_term_tax_rate=0.20,
        tax_aversion=1.5,
        ic=None,
        min_weight=0.0,
        max_weight=0.55,
        holding_period=21,
    ).fit(rets)
    w_opt = tax_opt.optimize_with_lots(
        signals=signals,
        tax_lots=lots,
        prices=prices,
        as_of=as_of,
        cash=40_000.0,
    )
    assert np.isclose(float(w_opt.sum()), 1.0, atol=1e-6)
    # Must harvest underwater A0 aggressively while deferring ST gain on A1!
    assert float(w_opt.loc["A0"]) < float(w_opt.loc["A1"]) - 0.10
    assert tax_opt.tax_summary_["harvested_losses"] > 5_000.0
    assert tax_opt.tax_summary_["net_tax_savings"] > 1_500.0

    # Multi-lot HIFO / tax-optimal disposal order on partial trim of A0
    multi_lots = [
        TaxLot(asset="A0", shares=200.0, cost_basis=50.0, acquired_date=pd.Timestamp("2025-02-01"), lot_id="A0_ST_GAIN"),
        TaxLot(asset="A0", shares=200.0, cost_basis=70.0, acquired_date=pd.Timestamp("2023-02-01"), lot_id="A0_LT_GAIN"),
        TaxLot(asset="A0", shares=200.0, cost_basis=145.0, acquired_date=pd.Timestamp("2025-01-10"), lot_id="A0_ST_LOSS"),
    ]
    # Constrain A0 max_weight=0.35 from initial 0.60 ($60k of $100k NAV) so at least $25k (250 shares) must be sold
    tax_hifo = TaxAwarePortfolioOptimizer(
        risk_aversion=2.0,
        tax_aversion=2.0,
        ic=None,
        min_weight=0.0,
        max_weight=0.45,
        asset_bounds={"A0": (0.25, 0.35)},
        holding_period=21,
    ).fit(rets)
    tax_hifo.optimize_with_lots(
        signals=pd.Series({"A0": 0.0005, "A1": 0.0005, "A2": 0.0005, "A3": 0.0005}),
        tax_lots=multi_lots,
        prices=prices,
        as_of=as_of,
        cash=40_000.0,
    )
    lt_df = tax_hifo.lot_trades_.set_index("lot_id")
    # Underwater ST loss lot must sell completely (200 sh) before LT gain, and high-tax ST gain lot stays untouched (0 sh)!
    assert np.isclose(float(lt_df.loc["A0_ST_LOSS", "shares_to_sell"]), 200.0, atol=1e-3)
    assert float(lt_df.loc["A0_LT_GAIN", "shares_to_sell"]) > 40.0
    assert float(lt_df.loc["A0_ST_GAIN", "shares_to_sell"]) < 1e-4

    # 30-day IRS §1091 wash-sale buy-block from recent realized loss trade
    recent_trades = pd.DataFrame(
        [{"date": "2025-06-18", "ticker": "A2", "action": "SELL", "shares": 50.0, "realized_gain": -800.0}]
    )
    ws = compute_wash_sale_bounds(lots, as_of=as_of, recent_trades=recent_trades, wash_window_days=30)
    assert "A2" in ws["buy_blocked"]
    w_ws = tax_opt.optimize_with_lots(
        signals=pd.Series({"A0": 0.0, "A1": 0.0, "A2": 0.0050, "A3": 0.0005}),
        tax_lots=lots,
        prices=prices,
        as_of=as_of,
        cash=40_000.0,
        recent_trades=recent_trades,
    )
    # A2 had 0 current shares and a realized loss 12 days ago -> buy-blocked to 0 weight despite huge alpha!
    assert float(w_ws.loc["A2"]) <= 1e-8
    assert "A2" in tax_opt.tax_summary_["wash_sale_buy_blocked"]


def test_factor_comomentum_and_crowding_conditioned_risk_model_causality_and_deleveraging():
    panel, _ = simulate_factor_panel(n_dates=260, n_assets=24, seed=7)
    style_cols = [c for c in panel.columns if c.startswith("style")][:3]
    base_rm = FactorRiskModel(
        style_factors=style_cols,
        market_factor=True,
        eigen_adjust=False,
        min_history=60,
        specific_min_obs=40,
    ).fit(panel)

    ret_wide = panel["ret"].unstack()
    dates = ret_wide.index
    assets = list(ret_wide.columns)

    # Construct a persistent cross-sectional signal and inject a strong crowding comomentum burst in the final 70 bars
    sig_vec = np.linspace(-1.5, 1.5, len(assets))
    sig_wide = pd.DataFrame(np.broadcast_to(sig_vec[None, :], ret_wide.shape), index=dates, columns=assets)

    rng = np.random.default_rng(123)
    ret_crowded = ret_wide.copy()
    crowd_shock = rng.normal(0.0, 0.028, size=80)
    # Top 5 and bottom 5 stocks co-move strongly on an unspanned arbitrage factor in the final 80 days
    ret_crowded.iloc[-80:, -5:] += crowd_shock[:, None]
    ret_crowded.iloc[-80:, :5] -= crowd_shock[:, None]

    comom = factor_comomentum(ret_crowded, sig_wide, window=42, min_periods=30, quantile=0.20, z_window=120)
    assert list(comom.columns) == ["comomentum_long", "comomentum_short", "comomentum", "comomentum_z"]
    # Crowded late regime has strictly higher comomentum than uncrowded early regime
    early_c = float(comom["comomentum"].iloc[60:140].mean())
    late_c = float(comom["comomentum"].iloc[-40:].mean())
    assert late_c > early_c + 0.25

    # Strict causality check on factor_comomentum
    ret_mut = ret_crowded.copy()
    sig_mut = sig_wide.copy()
    t_cut = 190
    ret_mut.iloc[t_cut + 1 :] = rng.normal(0.0, 0.25, size=ret_mut.iloc[t_cut + 1 :].shape)
    sig_mut.iloc[t_cut + 1 :] = -99.0
    comom_mut = factor_comomentum(ret_mut, sig_mut, window=42, min_periods=30, quantile=0.20, z_window=120)
    pd.testing.assert_frame_equal(comom.iloc[: t_cut + 1], comom_mut.iloc[: t_cut + 1])

    # CrowdingConditionedRiskModel drop-in compatibility & crowding risk charge
    crowd_rm = CrowdingConditionedRiskModel(
        base_rm,
        signals=sig_wide,
        returns=ret_crowded,
        window=42,
        min_periods=30,
        z_threshold=0.25,
        crowding_scale=0.80,
        z_window=120,
    )
    eval_dt = dates[-1]
    assert float(crowd_rm.crowding_variance_.loc[eval_dt]) > 0.10
    B_aug, F_aug, d_aug = crowd_rm.factor_structure(eval_dt)
    assert CROWDING_FACTOR in B_aug.columns
    assert float(F_aug.loc[CROWDING_FACTOR, CROWDING_FACTOR]) > 0.10

    # Optimizer tilts less aggressively into the crowded signal under CrowdingConditionedRiskModel than base_rm
    sig_series = pd.Series(sig_vec, index=assets)
    opt_base = ConstrainedMeanVarianceOptimizer(
        risk_model=base_rm,
        risk_aversion=3.0,
        dollar_neutral=True,
        fully_invested=False,
        min_weight=-0.15,
        max_weight=0.15,
        budget=1.0,
    ).fit(ret_crowded)
    w_base = opt_base.transform(sig_series)

    opt_crowd = ConstrainedMeanVarianceOptimizer(
        risk_model=crowd_rm,
        risk_aversion=3.0,
        dollar_neutral=True,
        fully_invested=False,
        min_weight=-0.15,
        max_weight=0.15,
        budget=1.0,
    ).fit(ret_crowded)
    w_crowd = opt_crowd.transform(sig_series)

    assert float(w_crowd @ sig_series) < float(w_base @ sig_series)
    decomp = crowd_rm.decompose(w_crowd, eval_dt)
    assert "crowding" in decomp["group_contribution"].index
    assert np.isclose(float(decomp["asset_contribution"].sum()), 1.0, atol=1e-6)


def test_adaptive_conformal_alpha_purged_causality_shift_coverage_and_cost_gate():
    rng = np.random.default_rng(99)
    n_t, n_a = 320, 25
    horizon = 10
    dates = pd.bdate_range("2023-01-02", periods=n_t)
    assets = [f"S{i:02d}" for i in range(n_a)]

    # Heavy-tailed Student-t(4) forward returns with a 2.5x volatility jump halfway through
    f_mat = rng.normal(0.0, 0.015, size=(n_t, n_a))
    scale_profile = np.where(np.arange(n_t)[:, None] < 160, 0.025, 0.0625)
    noise = rng.standard_t(df=4, size=(n_t, n_a)) * scale_profile
    y_fwd = f_mat + noise

    forecasts_df = pd.DataFrame(f_mat, index=dates, columns=assets)
    realized_fwd_df = pd.DataFrame(y_fwd, index=dates, columns=assets)

    aci = AdaptiveConformalAlpha(
        target_alpha=0.20,
        gamma_aci=0.04,
        horizon=horizon,
        calibration_window=120,
        min_calibration_bars=15,
        vol_window=30,
        cost_hurdle=0.005,
        gate_mode="soft",
    )
    res = aci.fit_predict(forecasts_df, realized_forward_returns=realized_fwd_df)

    # 1. Strict horizon-purged causality: at bar t_check, mutating forecasts > t_check OR realized_fwd > t_check - horizon
    #    (which have not matured by t_check!) must have ZERO effect on row t_check!
    t_check = 200
    f_mut = forecasts_df.copy()
    y_mut = realized_fwd_df.copy()
    f_mut.iloc[t_check + 1 :] = 50.0
    y_mut.iloc[t_check - horizon + 1 :] = -50.0  # s = t_check - horizon + 1 matures at t_check + 1, NOT t_check!
    res_mut = aci.fit_predict(f_mut, realized_forward_returns=y_mut)

    pd.testing.assert_frame_equal(res.lower.iloc[: t_check + 1], res_mut.lower.iloc[: t_check + 1])
    pd.testing.assert_frame_equal(res.upper.iloc[: t_check + 1], res_mut.upper.iloc[: t_check + 1])
    pd.testing.assert_series_equal(res.effective_alpha.iloc[: t_check + 1], res_mut.effective_alpha.iloc[: t_check + 1])

    # 2. Post-warmup empirical coverage stays well-calibrated near 80% despite Student-t4 + 2.5x vol jump
    eval_slice = slice(60, n_t - horizon)
    covered = (
        (realized_fwd_df.iloc[eval_slice] >= res.lower.iloc[eval_slice])
        & (realized_fwd_df.iloc[eval_slice] <= res.upper.iloc[eval_slice])
    )
    emp_cov = float(covered.to_numpy().mean())
    assert 0.72 <= emp_cov <= 0.88

    # 3. Cost-hurdle gate properties
    f_s = pd.Series([0.002, 0.012, 0.040, -0.040], index=["inside", "straddle", "clear_pos", "clear_neg"])
    lo_s = f_s - 0.015
    hi_s = f_s + 0.015
    soft = conformal_cost_gate(f_s, lo_s, hi_s, hurdle=0.005, mode="soft")
    hard = conformal_cost_gate(f_s, lo_s, hi_s, hurdle=0.005, mode="hard")
    assert float(soft.loc["inside"]) == 0.0
    assert 0.0 < float(soft.loc["straddle"]) < float(f_s.loc["straddle"])
    assert np.isclose(float(soft.loc["clear_pos"]), 0.040)
    assert np.isclose(float(soft.loc["clear_neg"]), -0.040)
    assert float(hard.loc["straddle"]) == 0.0
    assert np.isclose(float(hard.loc["clear_pos"]), 0.040)


def test_daily_alpha_runner_end_to_end_wave3_imp_sdf_conformal_tax_lots_and_micro_blotter(tmp_path: Path):
    import warnings

    runner_path = Path(__file__).resolve().parents[1] / "examples" / "daily_alpha_forecast_and_portfolio.py"
    spec = importlib.util.spec_from_file_location("daily_alpha_wave3_runner", runner_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["daily_alpha_wave3_runner"] = mod
    spec.loader.exec_module(mod)

    lots_csv = tmp_path / "tax_lots.csv"
    lots_csv.write_text(
        "ticker,shares,cost_basis,acquired_date,lot_id\n"
        "AAPL,40,320.0,2025-01-15,AAPL_LOSS\n"
        "MSFT,25,95.0,2023-03-10,MSFT_GAIN\n",
        encoding="utf-8",
    )
    rep_dir = tmp_path / "report_wave3"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = mod.main(
            [
                "--market",
                "us",
                "--tickers",
                "AAPL,MSFT,NVDA,GOOGL,AMZN,META,JPM,XOM",
                "--start",
                "2023-06-01",
                "--as-of",
                "2025-06-30",
                "--offline",
                "--n-boot",
                "50",
                "--ic-prior",
                "literature",
                "--tax-lots",
                str(lots_csv),
                "--capital",
                "100000",
                "--report-dir",
                str(rep_dir),
                "--quiet",
            ]
        )

    assert "wf_imp_sdf_21d" in out["alphas"]["combinations"].columns
    ft = pd.read_csv(rep_dir / "latest_forecasts.csv", index_col=0)
    for col in ("conformal_low_21d_pct", "conformal_high_21d_pct", "conformal_half_width_21d_pct", "adv_20d"):
        assert col in ft.columns
        assert ft[col].notna().all()
    assert (ft["conformal_high_21d_pct"] >= ft["conformal_low_21d_pct"]).all()

    orders = pd.read_csv(rep_dir / "latest_orders.csv", index_col=0)
    for col in ("adv_20d", "pct_adv", "pred_impact_bps", "urgency", "exec_style"):
        assert col in orders.columns

    dm = out["portfolio"]["gp_decay_matrix"]
    assert isinstance(dm, pd.DataFrame) and dm.shape == (3, 3)
    assert out["portfolio"]["tax_summary"] is not None
    assert (rep_dir / "latest_tax_lot_disposals.csv").is_file()

    payload = json.loads((rep_dir / "latest.json").read_text(encoding="utf-8"))
    assert payload["conformal_diagnostics"] is not None
    assert payload["tax_summary"] is not None
