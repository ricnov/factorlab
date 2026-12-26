"""
Tests of ``examples/equity_factor_zoo_real_prices.py`` without network.

The real run downloads the S&P 500 panel, so it cannot be a test. What is tested here: the whole chain on a
simulated market with one planted effect (``--offline``), the cost model and the industry scores on small cases
where the right answer is known, and the assembly of the real panel with the SEC replaced by a stand-in.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factorlab.factors.library.equity import EQUITY_FACTORS, SEC_PANEL_COLUMNS, simulate_equity_panel
from factorlab.research.factor_zoo import VERDICTS

EXAMPLE_FILE = Path(__file__).resolve().parents[1] / "examples" / "equity_factor_zoo_real_prices.py"
OFFLINE = ["--offline", "--n-dates", "760", "--n-assets", "60", "--seed", "2", "--n-boot", "8200"]


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("equity_factor_zoo_real_prices", EXAMPLE_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["equity_factor_zoo_real_prices"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def run(example, tmp_path_factory):
    saved = tmp_path_factory.mktemp("zoo") / "zoo.pkl"
    registry = tmp_path_factory.mktemp("zoo") / "trials"
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        out = example.main(OFFLINE + ["--save", str(saved), "--registry", str(registry)])
    out.update(printed=printed.getvalue(), saved=saved, registry_dir=registry)
    return out


# ------------------------------------------------------------------------------------------------ the offline run
def test_every_candidate_is_traded_logged_and_judged(example, run):
    table = run["table"]
    names = list(EQUITY_FACTORS) + list(example.COMBINATIONS)
    n_expected = len(names)
    assert set(table.index) == set(names) and len(table) == n_expected and n_expected == 145
    assert set(table["verdict"]) <= set(VERDICTS)
    assert (table.loc[list(example.COMBINATIONS), "origin"] == "new").all()
    assert (table.loc[list(example.COMBINATIONS), "holding_bars"] == example.COMBINATION_HOLDING).all()
    assert table.loc["short_term_reversal", "holding_bars"] == 5 and table.loc["size", "sign"] == -1
    assert table.loc["principal_industry_momentum", "weighting"] == "rank"
    settings = run["settings"]
    assert settings["n_trials_registry"] == n_expected and settings["n_boot"] == 8200 and settings["q_floor"] < 0.10
    assert len(run["result"].registry) == n_expected
    assert table[["ann_gross", "ann_net", "net_sharpe", "ann_turnover", "q_bhy", "p_romano_wolf"]].notna().all().all()
    assert (table["ann_net"] < table["ann_gross"]).all()                 # everything pays to trade


def test_the_planted_effect_is_found_and_noise_is_not(example, run):
    table = run["table"]
    planted = ["gross_profitability", "operating_profitability", "cash_operating_profitability"]
    assert set(planted) <= set(table.index[:10])
    assert table.loc[planted, "verdict"].isin(VERDICTS[:2]).all() and (table.loc[planted, "q_bhy"] <= 0.10).all()
    assert (run["by_period"].loc[planted, ["first half", "second half"]] > 0).all().all()
    # factors the simulation gives no return to: filing structure, red flags, turnover, accruals
    noise = ["filing_tag_change", "filing_restatement_share", "sec_red_flags", "share_turnover", "accruals", "asset_growth"]
    assert not table.loc[noise, "verdict"].isin(VERDICTS[:2]).any()
    # combinations fitted on the past find it too; the principal portfolios of industries have nothing to find
    # (the ridge on 132 inputs is a noisy number on 1.5 years, where a Sharpe ratio has a standard error of 0.8: it went
    # from 1.17 to 0.95 when one input, the trend factor, changed its definition. So: clearly positive, in both halves.)
    assert table.loc["combo_ridge", "net_sharpe"] > 0.75 and table.loc["combo_post2005_survivors", "net_sharpe"] > 1.0
    assert (run["by_period"].loc["combo_ridge", ["first half", "second half"]] > 0.5).all()
    assert table.loc["combo_cost_aware_sdf", "net_sharpe"] > 1.0
    assert table.loc["combo_nonlinear_rff_sdf", "net_sharpe"] > 0.5
    assert table.loc["principal_industry_momentum", "verdict"] in VERDICTS[2:]
    weights = run["details"]["ridge_weights"]
    assert len(weights) > 5 and weights.iloc[-1][planted].sum() > 0


def test_report_and_saved_file(example, run):
    n_expected = len(EQUITY_FACTORS) + len(example.COMBINATIONS)
    printed = run["printed"]
    for text in ("Verdicts (false discovery rate 10%", "All candidates, best net Sharpe ratio first", "Median by origin",
                 "Net Sharpe ratio by period", "What the ridge combination leans on", "One-way cost per trade",
                 "Factor momentum went with the published direction"):
        assert text in printed
    with open(run["saved"], "rb") as handle:
        saved = pickle.load(handle)
    assert set(saved) >= {
        "table",
        "by_period",
        "settings",
        "net_returns",
        "gross_returns",
        "ridge_weights",
        "cost_sdf_weights",
        "rff_sdf_weights",
        "costs",
    }
    assert saved["net_returns"].shape == (run["settings"]["n_dates"], n_expected)
    pd.testing.assert_frame_equal(saved["table"], run["table"])
    assert any(run["registry_dir"].iterdir())                            # the trials are on disk for the next study
    flat = example.net_at_flat_cost(run["table"], 10.0)
    row = run["table"].iloc[0]
    assert flat.iloc[0] == pytest.approx(row["ann_gross"] - row["ann_turnover"] * 0.001 - example.BORROW_BPS / 1e4)


# ------------------------------------------------------------------------------------------------ the pieces
def test_trading_costs_follow_volatility_and_the_tick(example):
    dates = pd.bdate_range("2024-01-01", periods=120)
    index = pd.MultiIndex.from_product([dates, ["CALM", "WILD", "PENNY"]], names=["date", "ticker"])
    rng = np.random.default_rng(0)
    ret = np.column_stack([rng.normal(0, 0.01, 120), rng.normal(0, 0.05, 120), rng.normal(0, 0.01, 120)])
    panel = pd.DataFrame({"ret": ret.ravel(), "close": 100.0, "close_unadj": np.tile([100.0, 100.0, 2.0], 120)}, index=index)
    costs = example.trading_costs(panel).unstack()
    last = costs.iloc[-1]
    vol = pd.DataFrame(ret, index=dates, columns=["CALM", "WILD", "PENNY"]).rolling(63, min_periods=21).std().shift(1).iloc[-1]
    assert last["CALM"] == pytest.approx(example.COMMISSION_BPS + 0.01 * vol["CALM"] * 1e4)      # about 1 bp of spread
    assert last["WILD"] == pytest.approx(example.COMMISSION_BPS + 0.01 * vol["WILD"] * 1e4)      # about 5 bp
    assert last["PENNY"] == pytest.approx(example.COMMISSION_BPS + 0.5 * 0.01 / 2.0 * 1e4)       # half a cent on $2: 25 bp
    assert costs.notna().all().all() and (costs >= example.COMMISSION_BPS + example.SPREAD_FLOOR_BPS).all().all()
    assert (costs <= example.COMMISSION_BPS + example.SPREAD_CAP_BPS).all().all()
    # yesterday's volatility sets today's cost: a jump today does not change it
    shocked = panel.copy()
    shocked.loc[(dates[-1], "CALM"), "ret"] = 0.5
    assert example.trading_costs(shocked).unstack().iloc[-1]["CALM"] == pytest.approx(last["CALM"])


def test_industry_scores_are_one_position_per_industry(example):
    panel = simulate_equity_panel(n_dates=500, n_assets=36, seed=4)
    scores = example.industry_principal_scores(panel, window=250, min_obs=120)
    assert scores.index.equals(panel.index) and scores.name == "principal_industry_momentum"
    live = scores.dropna()
    spread = live.groupby([live.index.get_level_values(0), panel.loc[live.index, "industry"]]).nunique()
    assert (spread == 1).all()                                           # the same value for every stock of an industry
    by_day = live.groupby(level=0).apply(lambda x: x.groupby(panel.loc[x.index, "industry"]).first().abs().sum())
    assert np.allclose(by_day, 1.0)                                      # positions over the industries sum to one
    assert scores.loc[panel.index.get_level_values(0).unique()[:120]].isna().all()


def test_real_panel_assembly_with_a_stand_in_for_the_sec(example, monkeypatch, tmp_path):
    panel = simulate_equity_panel(n_dates=60, n_assets=4, seed=1).drop(columns=list(SEC_PANEL_COLUMNS))
    tickers = list(panel.index.get_level_values(1).unique())
    info = {"cik": pd.DataFrame({"cik": ["0000000001", "0000000002", "0000000003", None]}, index=tickers)}
    calls = {"build": [], "filings": []}

    class Risk:
        PREDECESSOR_CIKS = {tickers[1]: ["0000000009"]}
        GENERIC_AGENT = "python-factorlab"

        @staticmethod
        def build_panel(start, end, tiingo_requests, refresh, **kwargs):
            calls["build"].append(kwargs)
            return panel, info

    class Client:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def filings(self, cik, start=None):
            calls["filings"].append(cik)
            day = panel.index.get_level_values(0).unique()[10]
            return pd.DataFrame({"accession": [f"{cik}-1"], "form": ["8-K"], "items": ["2.02"], "filed": [day],
                                 "accepted": [day + pd.Timedelta(hours=7)]})

        def company_facts(self, cik):
            return pd.DataFrame()

    import factorlab.data.sources as sources

    monkeypatch.setenv("FACTORLAB_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(example, "risk_example", lambda: Risk)
    monkeypatch.setattr(sources, "EdgarClient", Client)
    with contextlib.redirect_stdout(io.StringIO()):
        built, _ = example.build_research_panel("2019-01-01", None)
    assert calls["build"][0]["store_name"] == "sp500_factor_panel"
    assert {"inventory", "depreciation", "revenue"} <= set(calls["build"][0]["fundamentals"])
    assert calls["build"][0]["fiscal_period_of"] == example.FISCAL_PERIOD_OF
    assert calls["filings"] == ["0000000001", "0000000002", "0000000009", "0000000003"]    # predecessors too
    assert set(SEC_PANEL_COLUMNS) <= set(built.columns) and built.index.equals(panel.index)
    flags = built["earnings_announcement"].unstack()
    assert (flags[tickers[:3]].sum() == 1).all() and flags[tickers[3]].isna().all()       # no SEC number: missing
    # the second call reads the cache and asks the SEC nothing
    calls["filings"].clear()
    again, _ = example.build_research_panel("2019-01-01", None)
    assert calls["filings"] == [] and again[list(SEC_PANEL_COLUMNS)].equals(built[list(SEC_PANEL_COLUMNS)])
