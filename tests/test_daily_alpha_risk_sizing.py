"""
The risk model of ``examples/daily_alpha_forecast_and_portfolio.py`` is sized to its universe.

A factor return is estimated from one day's cross-section of stocks, so 20 stocks cannot carry the
factors 500 can. The example leaves the choice to ``factorlab.risk.size_factor_structure`` (one free
regression parameter per three stocks: the market, the industries and countries with five stocks,
then the styles that are known and last a month). These tests run its Stage 3 on the three offline
markets and on short ticker lists and pin down what the model gets, that the choice is reported, and
that the later stages still find what they read from it.
"""
from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factorlab.risk import STYLE_PRIORITY, FactorStructure

DAILY_SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "daily_alpha_forecast_and_portfolio.py"
TODAY = "2026-12-11"
START = "2024-06-01"


@pytest.fixture(scope="module")
def daily_runner():
    name = "daily_alpha_forecast_and_portfolio_sizing"
    spec = importlib.util.spec_from_file_location(name, DAILY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _stage3(daily_runner, market, tickers=None, panel_edit=None, **options):
    """Stages 1 and 3 on the simulated market: the panel, and the risk model fitted on it."""
    yahoo = daily_runner.build_offline_yahoo(market, seed=7, today=TODAY, split_tickers={})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ing = daily_runner.ingest_market_and_pit_panel(market=market, tickers=tickers, start=START, as_of=TODAY, yf_module=yahoo)
        panel = ing["panel"] if panel_edit is None else panel_edit(ing["panel"].copy())
        bundle = daily_runner.fit_fundamental_risk_model_and_regimes(
            panel, ing["market"], ing["benchmark_ret"], ing["latest_date"], **options
        )
    return ing, bundle


@pytest.fixture(scope="module")
def us_twenty(daily_runner):
    return _stage3(daily_runner, "us")


def _free_parameters(model, bundle):
    """The market, one less than the labels of each group, and the styles."""
    factors = list(model.factor_returns_.columns)
    structure = bundle["risk_structure"]
    labels = sum(len(info["labels"]) for info in structure.group_info.values())
    assert len(factors) == 1 + labels + len(bundle["style_columns"])
    return 1 + sum(len(info["labels"]) - 1 for info in structure.group_info.values()) + len(bundle["style_columns"])


def test_twenty_stocks_get_the_market_and_five_styles(us_twenty):
    """13 parameters for 20 stocks left a day's regression seven degrees of freedom; the budget gives six."""
    ing, bundle = us_twenty
    structure, model = bundle["risk_structure"], bundle["risk_model"]

    assert isinstance(structure, FactorStructure)
    assert (structure.n_names, structure.max_free_factors, structure.n_free_factors) == (20, 6, 6)
    assert structure.describe() == "market, 5 styles"
    # the styles come in the library's order of priority; the 21-day reversal does not last a month
    styles = bundle["style_columns"]
    assert styles == list(structure.style_factors) and len(styles) == 5
    assert styles[:3] == ["beta", "momentum", "size"]
    assert styles == [name for name in STYLE_PRIORITY if name in styles]
    assert "reversal" not in styles and structure.left_out["reversal"].startswith("unstable")
    # no sector of the 20 has five stocks, and a single pooled label would repeat the market
    assert structure.groups == {} and structure.left_out["industry"] == "no industry has 5 stocks"
    assert model.industry_col is None and model.country_col is None
    assert "risk_industry" not in bundle["risk_panel"].columns

    assert list(model.factor_returns_.columns) == ["market"] + styles
    assert _free_parameters(model, bundle) == 6
    assert model.min_assets == structure.min_assets == 15           # 2.5 stocks for each parameter
    assert model.weight_col == "reg_weight" and structure.weights_known
    # every stock is covered on the latest date, with a finite and positive forecast
    covariance = bundle["cov_latest"]
    assert covariance.shape == (20, 20) and np.isfinite(covariance.to_numpy()).all()
    assert (np.diag(covariance.to_numpy()) > 0.0).all()
    assert set(bundle["exposures_latest"].columns) >= {"beta", "size"}   # what the optimizers bound
    assert bundle["spec_vol_ann"].between(0.02, 2.0).all()


def test_the_run_reports_the_structure(us_twenty):
    """`main` prints the choice from these two pieces, and the report's style chart reads `style_columns`."""
    _, bundle = us_twenty
    structure = bundle["risk_structure"]
    line = f"{structure.describe()} ({structure.n_free_factors} free factors for {structure.n_names} stocks)"
    assert line == "market, 5 styles (6 free factors for 20 stocks)"
    assert set(bundle["style_columns"]) <= set(bundle["exposures_latest"].columns)
    # every characteristic that is not a factor has its reason
    assert set(STYLE_PRIORITY) - set(bundle["style_columns"]) <= set(structure.left_out)


@pytest.mark.parametrize("market", ["us_50", "eurozone"])
def test_fifty_stocks_spend_sixteen_parameters(daily_runner, market):
    ing, bundle = _stage3(daily_runner, market)
    structure, model = bundle["risk_structure"], bundle["risk_model"]

    assert (structure.n_names, structure.max_free_factors) == (50, 16)
    assert _free_parameters(model, bundle) == structure.n_free_factors <= 16
    assert structure.n_free_factors >= 14                            # the budget is used, not left over
    assert model.min_assets == structure.min_assets == int(np.ceil(2.5 * structure.n_free_factors))

    # sectors with five stocks are factors, the others share one pooled label
    industry = structure.group_info["industry"]
    assert "Other industries" in industry["labels"] and len(industry["pooled"]) >= 2
    assert all(count >= 5 for label, count in industry["names"].items() if label != "Other industries")
    assert model.industry_col == "risk_industry"
    today = bundle["risk_panel"].xs(ing["latest_date"], level=0)
    assert set(today["risk_industry"].dropna().unique()) <= set(industry["labels"])

    if market == "eurozone":
        country = structure.group_info["country"]
        assert {"France", "Germany"} <= set(country["labels"]) and "Other countries" in country["labels"]
        assert all(count >= 5 for label, count in country["names"].items() if label != "Other countries")
        assert model.country_col == "risk_country" and model.max_stale_bars == 3
    else:
        assert "country" not in structure.group_info and model.country_col is None and model.max_stale_bars == 0

    assert bundle["style_columns"][:3] == ["beta", "momentum", "size"]
    assert "reversal" not in bundle["style_columns"]
    covariance = bundle["cov_latest"]
    assert covariance.shape == (50, 50) and np.isfinite(covariance.to_numpy()).all()


@pytest.mark.parametrize("n_tickers, free, min_assets", [(6, 2, 5), (10, 3, 8)])
def test_a_short_list_of_tickers_gets_a_smaller_model(daily_runner, n_tickers, free, min_assets):
    tickers = ["AAPL", "MSFT", "JPM", "UNH", "AMZN", "PG", "CAT", "XOM", "GOOGL", "NEE"][:n_tickers]
    _, bundle = _stage3(daily_runner, "us_50", tickers=tickers)
    structure, model = bundle["risk_structure"], bundle["risk_model"]
    assert (structure.n_names, structure.max_free_factors, structure.n_free_factors) == (n_tickers, free, free)
    assert bundle["style_columns"][0] == "beta" and len(bundle["style_columns"]) == free - 1
    assert list(model.factor_returns_.columns) == ["market"] + bundle["style_columns"]
    assert model.min_assets == min_assets
    covariance = bundle["cov_latest"]
    assert covariance.shape == (n_tickers, n_tickers) and np.isfinite(covariance.to_numpy()).all()
    assert structure.left_out["momentum" if free == 2 else "size"] == f"no room: {n_tickers} stocks carry {free} free factors"


def test_equal_weights_when_most_capitalizations_are_unknown(daily_runner):
    """A regression weighted by capitalization drops the stocks without one, so the count and the weights go together."""
    def without_caps(panel):
        tickers = panel.index.get_level_values(1)
        names = list(tickers.unique())
        panel.loc[tickers.isin(names[:12]), "mkt_cap"] = np.nan         # 12 of the 20 stocks
        return panel

    _, bundle = _stage3(daily_runner, "us", panel_edit=without_caps)
    structure, model = bundle["risk_structure"], bundle["risk_model"]
    assert not structure.weights_known and structure.n_names == 20
    assert model.weight_col is None
    assert structure.n_free_factors <= 6
    covariance = bundle["cov_latest"]
    assert covariance.shape == (20, 20) and np.isfinite(covariance.to_numpy()).all()


def test_the_market_forecast_setting_is_passed_on(daily_runner):
    _, own = _stage3(daily_runner, "us", market_vol="none")
    _, garch = _stage3(daily_runner, "us", market_vol="garch")
    assert own["market_vol"] == "none" and own["risk_model"].market_vol is None
    assert garch["market_vol"] == "garch" and garch["risk_model"].market_vol == "garch"
    # the structure does not depend on it
    assert own["style_columns"] == garch["style_columns"]
    assert own["risk_structure"].n_free_factors == garch["risk_structure"].n_free_factors == 6
    with pytest.raises(ValueError, match="market_vol must be"):
        daily_runner.fit_fundamental_risk_model_and_regimes(
            pd.DataFrame(), None, pd.Series(dtype=float), pd.Timestamp(TODAY), market_vol="ewma"
        )


def test_fifty_stocks_keep_their_sectors_when_finer_industries_are_known(daily_runner):
    """
    Where SIC codes are known the panel carries the 49 industries and stage 3 offers them to the model. Fifty
    stocks have no room for them beside the styles, so their model is the one of the sectors, and the run says why.
    """
    def with_industries(panel):
        # the technology and financial stocks of the simulated market as two industries of ten and five stocks
        fine = panel["industry"].map({"Tech": "Softw", "Financials": "Banks"}).astype(object)
        assets = panel.index.get_level_values(1)
        two_banks = sorted(assets[(panel["industry"] == "Financials").to_numpy()].unique())[:2]
        fine[assets.isin(two_banks)] = "Softw"
        return panel.assign(industry_fine=fine)

    ing, plain = _stage3(daily_runner, "us_50")
    assert "industry_fine" not in ing["panel"].columns                # the simulated market has no SIC codes
    _, bundle = _stage3(daily_runner, "us_50", panel_edit=with_industries)
    structure, before = bundle["risk_structure"], plain["risk_structure"]
    assert not structure.fine_industries
    assert structure.left_out["fine industries"].startswith("50 stocks leave no room for ")
    assert structure.group_info == before.group_info and bundle["style_columns"] == plain["style_columns"]
    assert structure.n_free_factors == before.n_free_factors == 16
    pd.testing.assert_frame_equal(bundle["cov_latest"], plain["cov_latest"])


def test_chip_makers_are_an_industry_of_their_own(daily_runner):
    """Semiconductor makers leave the electronic equipment industry of the 49; everything else is the published table."""
    from factorlab.data.sources import sic_to_industry

    codes = pd.Series({"chip maker": 3674, "defence electronics": 3812, "connectors": 3678, "software": "7372",
                       "bank": 6021.0, "no code": np.nan})
    fine = daily_runner.fine_industries_from_sic(codes)
    assert fine.drop("no code").to_dict() == {
        "chip maker": "Semis", "defence electronics": "Chips", "connectors": "Chips", "software": "Softw", "bank": "Banks",
    }
    assert pd.isna(fine["no code"]) and fine.index.equals(codes.index)
    assert daily_runner.FINE_INDUSTRY_OWN_CODES == {3674: "Semis"}
    every = pd.Series(range(10000))
    published = sic_to_industry(every, scheme="ff49")
    ours = daily_runner.fine_industries_from_sic(every)
    assert (ours[every != 3674] == published[every != 3674]).all() and ours[3674] == "Semis" and published[3674] == "Chips"
