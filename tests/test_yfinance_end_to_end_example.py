"""
Automated End-to-End Integration Test for `examples/equities_etf_end_to_end_yfinance.py`
========================================================================================

Verifies all 10 stages of the FactorLab US Multi-Sector Equities, US Style/Macro ETFs,
SEC +60d filing-lagged fundamentals, and 13-Week US Treasury Bill (`^IRX`) end-to-end
pipeline sourced live from Yahoo Finance via `yfinance` (strictly zero crypto assets).
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_FILE = REPO_ROOT / "examples" / "equities_etf_end_to_end_yfinance.py"

TEST_US_EQUITIES = (
    "AAPL",
    "MSFT",
    "JPM",
    "UNH",
    "AMZN",
    "PG",
    "CAT",
    "XOM",
    "GOOGL",
    "NEE",
)


def _load_yfinance_example_module():
    spec = importlib.util.spec_from_file_location("equities_etf_end_to_end_yfinance", EXAMPLE_FILE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["equities_etf_end_to_end_yfinance"] = mod
    spec.loader.exec_module(mod)
    return mod


def _fake_yahoo_frame(symbols, dates, lost=()):
    fields = ["Adj Close", "Close", "Dividends", "High", "Low", "Open", "Volume"]
    frame = pd.DataFrame(1.0, index=dates, columns=pd.MultiIndex.from_product([fields, list(symbols)]))
    for sym in lost:
        frame.loc[:, (slice(None), sym)] = np.nan
    return frame


def test_symbols_that_fail_in_the_batch_download_are_retried_one_at_a_time(monkeypatch) -> None:
    """Offline: a symbol Yahoo dropped from the batch is fetched again alone; one that stays missing is reported."""
    mod = _load_yfinance_example_module()
    dates = pd.bdate_range("2024-01-01", periods=30)
    calls = []

    def fake_download(tickers, **kwargs):
        calls.append((tickers, kwargs.get("threads")))
        if tickers == "USMV":
            return _fake_yahoo_frame(["USMV"], dates) * 2.0
        if tickers == "QUAL":
            return _fake_yahoo_frame(["QUAL"], dates).droplevel(1, axis=1) * 3.0  # older yfinance: flat columns
        return pd.DataFrame()

    monkeypatch.setattr(mod.yf, "download", fake_download)
    raw = _fake_yahoo_frame(["SPY", "USMV", "QUAL", "GONE"], dates, lost=("USMV", "QUAL", "GONE"))
    still_missing = mod._retry_failed_downloads(raw, ["SPY", "USMV", "QUAL", "GONE"], "2024-01-01", "2024-03-01")
    assert still_missing == ["GONE"]
    assert (raw["Close"]["USMV"] == 2.0).all() and (raw["Volume"]["QUAL"] == 3.0).all()
    assert (raw["Close"]["SPY"] == 1.0).all() and raw["Close"]["GONE"].isna().all()
    assert calls == [("USMV", False), ("QUAL", False), ("GONE", False)]


def test_a_style_etf_without_data_stops_the_example_with_a_clear_error(monkeypatch) -> None:
    """Offline: the style factors must not be built from an all-NaN ETF series."""
    mod = _load_yfinance_example_module()
    dates = pd.bdate_range("2024-01-01", periods=30)

    def fake_download(tickers, **kwargs):
        if isinstance(tickers, str):
            return pd.DataFrame()  # the retry finds nothing either
        return _fake_yahoo_frame(tickers, dates, lost=("USMV",))

    monkeypatch.setattr(mod.yf, "download", fake_download)
    with pytest.raises(RuntimeError, match="yfinance returned no data for .*USMV"):
        mod.fetch_yfinance_equities_and_macro_factors(equities=("AAPL", "MSFT"), start="2024-01-01", end="2024-03-01")


def test_equities_etf_end_to_end_yfinance_showcase(tmp_path: Path) -> None:
    """Runs all 11 stages of `run_end_to_end_yfinance_showcase` on live non-crypto `yfinance` US equities & ETFs."""
    mod = _load_yfinance_example_module()

    cache_dir = tmp_path / "yf_cache"
    chart_dir = tmp_path / "yf_charts"
    report_dir = tmp_path / "yf_report"

    # Execute live yfinance download first so genuine offline network sandboxes skip cleanly,
    # whereas any FactorLab pipeline / optimizer / analytics defect fails loudly.
    try:
        panel_raw, fb_raw, spy_raw, rf_raw = mod.fetch_yfinance_equities_and_macro_factors(
            equities=TEST_US_EQUITIES,
            start="2023-01-01",
            end="2026-12-01",
            cache_dir=str(cache_dir),
        )
    except Exception as exc:
        if any(tok in str(exc).lower() for tok in ("yfinance", "yahoo", "connection", "network", "dns", "timeout")):
            pytest.skip(f"Yahoo Finance network endpoint unreachable in current environment: {exc}")
        raise

    # Verify dependency-free .csv.gz cache round-trip equivalence
    assert (cache_dir / "yf_equity_panel.csv.gz").is_file()
    assert (cache_dir / "yf_style_factors.csv.gz").is_file()
    panel_cached, fb_cached, _, _ = mod.fetch_yfinance_equities_and_macro_factors(
        equities=TEST_US_EQUITIES,
        start="2023-01-01",
        end="2026-12-01",
        cache_dir=str(cache_dir),
    )
    assert panel_cached.index.equals(panel_raw.index)
    assert np.allclose(panel_cached["close"].to_numpy(), panel_raw["close"].to_numpy(), rtol=1e-10, atol=1e-10)
    assert np.allclose(
        fb_cached.dropna().to_numpy(),
        fb_raw.dropna().to_numpy(),
        rtol=1e-10,
        atol=1e-10,
    )

    # Run full 11-stage FactorLab showcase end-to-end
    out = mod.run_end_to_end_yfinance_showcase(
        equities=TEST_US_EQUITIES,
        start="2023-01-01",
        eval_start="2025-01-02",
        end="2026-12-01",
        output_dir=str(chart_dir),
        report_dir=str(report_dir),
        cache_dir=str(cache_dir),
        verbose=False,
    )

    # ------------------------------------------------------------------
    # Stage 1: Live Non-Crypto US Equities, Style ETFs, ^IRX & PIT SEC Data
    # ------------------------------------------------------------------
    panel = out["panel"]
    factor_bench = out["factor_bench"]
    spy_ret = out["spy_ret"]
    rf_annual = out["rf_annual"]

    assert isinstance(panel.index, pd.MultiIndex)
    assert list(panel.index.names) == ["date", "ticker"]
    tickers = set(panel.index.get_level_values("ticker").unique())
    assert tickers == set(TEST_US_EQUITIES)
    forbidden_crypto = {"BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE"}
    assert tickers.isdisjoint(forbidden_crypto)
    assert all(not t.endswith(("-USD", "USDT")) for t in tickers)

    assert (panel["close"] > 0.0).all()
    assert (panel["raw_close"] > 0.0).all()
    assert (panel["high"] + 1e-8 >= panel["low"]).all()
    assert (panel["high"] + 1e-8 >= panel["close"]).all()
    assert (panel["close"] + 1e-8 >= panel["low"]).all()
    assert (panel["mkt_cap"].dropna() > 0.0).all()
    assert (panel["pit_book_equity"].dropna() > 0.0).all()
    assert (panel["pit_revenue"].dropna() > 0.0).all()
    # Cash dividends on their ex-dates and total assets, which the risk model's styles are built from
    assert panel["dividends"].notna().all() and (panel["dividends"] >= 0.0).all()
    payments = (panel["dividends"] > 0.0).groupby(level="ticker").sum()
    assert (payments >= 8).sum() >= 6                                    # most of the ten pay every quarter
    assert (panel["pit_total_assets"].dropna() > 0.0).all()
    latest_day = panel.xs(panel.index.get_level_values(0).max(), level=0)
    assert latest_day["pit_total_assets"].notna().sum() >= 8
    both = latest_day[["pit_total_assets", "pit_book_equity"]].dropna()
    assert (both["pit_total_assets"] > both["pit_book_equity"]).all()
    assert 3e12 < latest_day.loc["JPM", "pit_total_assets"] < 7e12 and 2e11 < latest_day.loc["AAPL", "pit_total_assets"] < 6e11

    assert list(factor_bench.columns) == ["MKT_RF", "SMB", "HML", "MOM", "BAB", "QUAL", "TERM"]
    assert factor_bench.dropna().shape[0] > 400
    assert spy_ret.dropna().shape[0] > 400
    assert (rf_annual >= 0.0).all() and (rf_annual < 0.20).all()

    # ------------------------------------------------------------------
    # Stage 2: Core Pipeline, Universe Filter & Rolling R2PCA OOS Continuity
    # ------------------------------------------------------------------
    stage2 = out["stage2_core_features"]
    assert stage2["n_pipeline_cols"] >= 35
    assert stage2["r2pca_oos_max_diff"] < 1e-12
    w_sums = panel["mcap_weight_lag1"].dropna().groupby(level=0).sum()
    assert len(w_sums) > 400
    assert np.allclose(w_sums.to_numpy(), 1.0, atol=1e-10)

    # ------------------------------------------------------------------
    # Stage 3: All 40 Non-Crypto Equity Factors (9 Families) & Symmetric Lowdin Orthogonalization
    # ------------------------------------------------------------------
    expected_factors = [
        "mom_126_21", "trend_ewma_42", "trend_tewma_30", "trend_intensity_42", "trend_breakout_63",
        "trend_adx_14", "trend_rsi_14", "alpha_mom_63", "trend_snr_42", "trend_slope_63",
        "overnight_intraday_63", "fip_mom_126_21", "high_52w_252",
        "rev_lindev_21", "rev_idiodev_21", "rev_rsidet_21",
        "val_bm_pit", "val_ep_pit", "val_rev_resid",
        "carry_div_yield",
        "yz_vol_21", "gk_vol_21", "park_vol_21", "rs_vol_21", "atr_14", "ivol_63",
        "lowrisk_beta_63", "downside_beta_63", "maxdd_63",
        "edge_spread_21", "hl_spread_21", "amihud_21", "ps_liquidity_63", "roll_spread_21",
        "skew_63", "iskew_63", "maxmin_21", "salience_21", "coskewness_63",
        "size_smb_score",
    ]
    for f_col in expected_factors:
        assert f_col in panel.columns, f"Missing factor column: {f_col}"
        assert panel[f_col].dropna().shape[0] > 100

    orth_cols = [
        "sleeve_momentum_orth",
        "sleeve_value_orth",
        "sleeve_carry_orth",
        "sleeve_quality_orth",
        "sleeve_low_risk_orth",
        "sleeve_reversal_orth",
    ]
    sample_dt = panel[orth_cols].dropna().index.get_level_values(0)[-1]
    cs_corr = panel.xs(sample_dt, level=0)[orth_cols].corr().to_numpy()
    off_diag = cs_corr - np.eye(len(orth_cols))
    assert np.max(np.abs(off_diag)) < 1e-10

    # ------------------------------------------------------------------
    # Stage 4: Targets, Newey-West HAC IC Tear-Sheet, Double Sorts & Dollar-Neutral FMP
    # ------------------------------------------------------------------
    stage4 = out["stage4_factor_analysis"]
    assert set(panel["tb_label"].dropna().unique()).issubset({-1.0, 0.0, 1.0})
    ic_tbl = stage4["ic_table"]
    assert ic_tbl.shape[0] == 7
    assert np.isfinite(ic_tbl[["mean_ic", "std_ic", "icir", "t_stat", "hit_rate"]].to_numpy(dtype=float)).all()
    assert list(stage4["single_sort_rets"].columns) == [1, 2, 3, 4, 5, "HML"]
    assert np.allclose(
        stage4["single_sort_rets"]["HML"].dropna().to_numpy(),
        (stage4["single_sort_rets"][5] - stage4["single_sort_rets"][1]).dropna().to_numpy(),
        atol=1e-12,
    )
    assert stage4["double_sort_rets"].shape[1] == 6

    fmp_w = stage4["fmp_weights"]
    assert list(fmp_w.columns) == ["SMB", "HML", "MOM", "BAB"]
    assert np.allclose(fmp_w.sum(axis=0).to_numpy(), 0.0, atol=1e-10)
    assert (fmp_w.abs().sum(axis=0).to_numpy() > 0.05).all()

    # ------------------------------------------------------------------
    # Stage 5 & Stage 6: Bounded Signals, OptimalICFactorCombiner & Leakage-Free ML (IPCA, RFF)
    # ------------------------------------------------------------------
    sig_vals = panel["signal"].dropna()
    assert len(sig_vals) > 1000
    assert (sig_vals >= -1.0 - 1e-12).all() and (sig_vals <= 1.0 + 1e-12).all()
    assert "ic_optimal_alpha" in panel.columns and panel["ic_optimal_alpha"].notna().sum() > 500
    stage5 = out["stage5_signals"]
    assert not stage5["ic_combiner_weights_tail"].empty

    stage6 = out["stage6_learning"]
    assert -1.0 <= stage6["purged_kfold_mean_oos_ic"] <= 1.0
    assert stage6["cpcv_n_splits"] == 15
    assert stage6["cpcv_n_paths"] == 5
    assert np.isfinite(stage6["ipca_total_r2"]) and stage6["ipca_rolling_preds"] > 100
    assert stage6["rff_complexity_ratio"] > 0.0 and stage6["rff_rolling_preds"] > 100
    ppca_sum = float(np.sum(stage6["ppca_expl_var_ratio"]))
    assert 0.0 < ppca_sum <= 1.0
    assert np.isfinite(stage6["spca_live_tail_pred"])
    assert 0.0 <= float(stage6["classification_roc_auc"]) <= 1.0

    # ------------------------------------------------------------------
    # Stage 7: Risk Shrinkage (LW2020, LW2022 QIS/LIS/GIS, Gerber GS2), Tail Dep, Turbulence & SJM
    # ------------------------------------------------------------------
    stage7 = out["stage7_risk"]
    cov_cmp = stage7["covariance_comparison"]
    assert "Gerber_GS2" in cov_cmp.index
    full_rank_covs = cov_cmp.drop(index="MP_Detoned")
    assert (full_rank_covs["MinEig"] > 0.0).all()
    assert np.isfinite(full_rank_covs["OOS_GMV_AnnVol"].to_numpy()).all()
    assert (full_rank_covs["OOS_GMV_AnnVol"] > 0.0).all()
    assert cov_cmp.loc["MP_Detoned", "MinEig"] >= -1e-10

    lt_dep = stage7["lower_tail_dependence"]
    assert np.allclose(lt_dep.to_numpy(), lt_dep.to_numpy().T, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(lt_dep.to_numpy()))) >= -1e-10

    # The structural factor risk model, sized to ten stocks: the market and the styles they can carry
    risk = stage7["factor_risk_model"]
    assert "skipped" not in risk, risk.get("skipped")
    risk_info = risk["structure"]
    assert 6 <= risk_info["n_names"] <= 10 and 2 <= risk_info["n_free_factors"] <= risk_info["max_free_factors"] <= 3
    assert list(risk["model"].factors_) == ["market", *risk_info["styles"]] and risk_info["styles"]
    assert set(risk_info["styles"]) <= set(mod.RISK_STYLE_PRIORITY) and "reversal" not in risk_info["styles"]
    risk_split = risk["risk_decomposition"]
    risk_shares = [c for c in risk_split.columns if c in mod.RISK_GROUP_LABELS.values()]
    assert np.allclose(risk_split[risk_shares].astype(float).sum(axis=1).to_numpy(), 1.0, atol=1e-8)
    assert risk_split["predicted_vol"].astype(float).between(0.03, 1.0).all()
    assert risk_split.loc["Equal-weighted universe", "Market"] > 0.3
    assert abs(risk_split.loc["Long-short on composite_alpha", "Market"]) < 1e-8
    if risk["covariance_row"] is not None:
        assert "FactorRiskModel" in cov_cmp.index
    risk_card = risk["scorecard"]
    assert risk_card is not None and "FactorRiskModel" in risk_card.index.get_level_values(0)
    assert risk_card.loc["FactorRiskModel", "bias"].dropna().between(0.3, 3.0).all()

    sjm_reg = stage7["sjm_online_regimes"]
    assert not sjm_reg.empty
    assert set(sjm_reg.columns) == {"regime_state", "bull_prob", "regime_exposure"}
    assert sjm_reg["bull_prob"].between(0.0, 1.0).all()

    turb = stage7["turbulence_panel"]
    assert list(turb.columns) == ["turbulence", "correlation_surprise", "magnitude_surprise"]
    assert np.isfinite(turb.to_numpy()).all()
    pos_mag = turb["magnitude_surprise"] > 1e-12
    assert np.allclose(
        turb.loc[pos_mag, "turbulence"],
        turb.loc[pos_mag, "correlation_surprise"] * turb.loc[pos_mag, "magnitude_surprise"],
        rtol=1e-6,
        atol=1e-8,
    )

    # ------------------------------------------------------------------
    # Stage 8: Event-Driven BacktestEngine Across All 15 Optimizer Configs
    # ------------------------------------------------------------------
    stage8 = out["stage8_backtesting"]
    ret_mat = stage8["returns_matrix"]
    eq_mat = stage8["equity_matrix"]
    assert ret_mat.shape[1] == 15
    assert eq_mat.shape[1] == 15
    assert {"MinVol(Gerber)", "CDaR(Mean-95%)", "BlackLitterman(IC)"}.issubset(set(ret_mat.columns))
    assert (eq_mat.dropna(how="any") > 0.0).all().all()
    assert not np.allclose(ret_mat["EqualWeighted"].to_numpy(), ret_mat["SignalWeighted"].to_numpy())
    assert stage8["engine_summaries"]["MVO(LongOnly-IC)"]["total_tcost_dollars"] > 0.0
    assert stage8["engine_summaries"]["MVO(LongOnly-IC)"]["total_funding_dollars"] == 0.0
    assert stage8["engine_summaries"]["BlackLitterman(IC)"]["total_tcost_dollars"] > 0.0
    assert stage8["engine_summaries"]["CDaR(Mean-95%)"]["total_tcost_dollars"] > 0.0
    assert stage8["engine_summaries"]["SignalWeighted"]["total_funding_dollars"] > 0.0
    assert stage8["engine_summaries"]["MVO(MktNeutral-LS)"]["total_tcost_dollars"] > 0.0
    assert stage8["engine_summaries"]["MVO(MktNeutral-LS)"]["total_funding_dollars"] > 0.0

    # ------------------------------------------------------------------
    # Stage 9: Metrics, PSR/DSR/PBO, Romano-Wolf FWER/FDR, Euler 5-Factor Attribution & Fama-MacBeth
    # ------------------------------------------------------------------
    stage9 = out["stage9_analytics"]
    perf_tbl = stage9["performance_table"]
    assert perf_tbl.shape[0] == 16
    assert "SPY_Benchmark" in perf_tbl.index
    assert np.isclose(perf_tbl.loc["SPY_Benchmark", "Beta"], 1.0, atol=1e-6)
    assert np.isclose(perf_tbl.loc["SPY_Benchmark", "Alpha"], 0.0, atol=1e-6)
    assert ((perf_tbl["PSR(0)"] >= 0.0) & (perf_tbl["PSR(0)"] <= 1.0)).all()
    assert ((perf_tbl["DSR(N=15)"] >= 0.0) & (perf_tbl["DSR(N=15)"] <= 1.0)).all()

    pbo_stats = stage9["pbo_stats"]
    assert 0.0 <= float(pbo_stats["pbo"]) <= 1.0
    assert int(pbo_stats["n_combinations"]) == 70

    rw_tbl = stage9["romano_wolf_table"]
    assert rw_tbl.shape[0] == 15
    assert (rw_tbl["p_val_romano_wolf"] >= rw_tbl["p_val_naive"] - 1e-12).all()
    assert rw_tbl["q_val_bhy_hlz"].between(0.0, 1.0).all()

    attr = stage9["risk_return_attribution"]
    risk_share_cols = ["risk_MKT_RF", "risk_SMB", "risk_HML", "risk_MOM", "risk_BAB", "risk_idiosyncratic"]
    assert np.allclose(attr[risk_share_cols].sum(axis=1).to_numpy(), 1.0, atol=1e-10)
    ret_part_cols = ["ret_MKT_RF", "ret_SMB", "ret_HML", "ret_MOM", "ret_BAB", "ret_alpha"]
    assert np.allclose(attr[ret_part_cols].sum(axis=1).to_numpy(), attr["ret_total_return"].to_numpy(), atol=1e-10)

    fm_cs = stage9["fama_macbeth_cs"]
    assert fm_cs.shape == (6, 3)
    assert np.isfinite(fm_cs[["beta", "std_error", "t-stat"]].to_numpy()).all()

    # ------------------------------------------------------------------
    # Stage 10: Headless Publication-Quality PNG Charts
    # ------------------------------------------------------------------
    charts = out["stage10_charts"]
    assert len(charts) == 20 and os.path.basename(charts[-1]) == "20_factor_risk_sources.png"
    for chart_path in charts:
        assert os.path.isfile(chart_path)
        assert os.path.getsize(chart_path) > 4096
        with open(chart_path, "rb") as fh:
            assert fh.read(8) == b"\x89PNG\r\n\x1a\n"

    # ------------------------------------------------------------------
    # Stage 11: Daily Signal Report (what is new since the previous run)
    # ------------------------------------------------------------------
    monitor = out["stage11_signal_monitor"]
    report = monitor["report"]
    last_day = out["panel"].index.get_level_values(0).max()
    as_of = pd.Timestamp(report.as_of)
    assert last_day - pd.Timedelta(days=7) <= as_of <= last_day and report.previous_as_of is None
    # Every factor is scored against realised 21-day returns only: the last 21 trading days are not used.
    evidence = report.evidence
    assert len(evidence) == len(mod.FACTOR_ALIASES) + 9
    assert evidence["last_date"].max() < last_day - pd.Timedelta(days=21)
    tested = evidence[evidence["t_stat"].notna()]
    assert len(tested) >= 20
    assert np.isfinite(tested[["mean_ic", "t_stat", "p_value", "q_value"]].to_numpy()).all()
    assert tested["q_value"].between(0.0, 1.0).all() and (tested["q_value"] >= tested["p_value"] - 1e-12).all()
    # The static ticker list is survivors only, and the report must say so on every run.
    warned = [item["text"] for item in report.news if item["level"] == "warning"]
    assert any(text.startswith("Survivor-only universe") for text in warned)
    assert not any(text.startswith("SIMULATED DATA") for text in warned)
    assert set(report.snapshot.index) <= set(TEST_US_EQUITIES) and len(report.snapshot) >= 8
    assert (report.snapshot["side"] == "long").sum() >= 1 and (report.snapshot["side"] == "short").sum() >= 1
    assert np.isfinite(monitor["signal_portfolio"]["net_sharpe"])
    for name in ("latest.html", "latest.json", "whats_new.md", "signal_state.json"):
        assert (report_dir / name).is_file()
    page = (report_dir / "latest.html").read_text(encoding="utf-8")
    assert "What is new" in page and page.count("data:image/png;base64,") >= 5
    # The predicted risk of the two groups held long and short, from the factor risk model of Stage 7
    assert report.risk is not None and 0.03 < report.risk["volatility"] < 1.5
    assert abs(sum(report.risk["sources"].values()) - 1.0) < 1e-4 and report.risk["source_names"]["specific"] == "Stock-specific"
    assert any(item["kind"] == "risk" for item in report.news) and "Risk of the long-short portfolio" in page
    state = mod.load_signal_state(report_dir / "signal_state.json")
    assert [run["as_of"] for run in state["runs"]] == [report.as_of]
    assert state["runs"][-1]["risk"]["volatility"] == report.risk["volatility"]      # stored for the next run's comparison
