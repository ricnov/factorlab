"""
The release-day risk of ``examples/daily_alpha_forecast_and_portfolio.py``: the second fit of the risk model that
knows the calendar of results, and the sentences the reports make of it.

The fit is tested on a simulated market (``factorlab.risk.simulate_factor_panel``) where every share reports each 63
bars and moves with a known multiple of its ordinary variance on that bar.
"""
from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factorlab.risk import FactorRiskModel, simulate_factor_panel

DAILY_SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "daily_alpha_forecast_and_portfolio.py"
MODEL = dict(style_factors=["style0", "style1", "style2"], industry_col="industry", weight_col="mkt_cap")
MULTIPLE = 16.0


@pytest.fixture(scope="module")
def daily_runner():
    spec = importlib.util.spec_from_file_location("daily_alpha_forecast_and_portfolio", DAILY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["daily_alpha_forecast_and_portfolio"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def market(daily_runner):
    """A market with release days, as the script's stages hand it on: the panel with the flag, the Stage 3 bundle."""
    panel, truth = simulate_factor_panel(
        n_dates=900, n_assets=150, seed=11, event_every=63, event_multiple=MULTIPLE, event_after=2.0, event_spread=0.5
    )
    flags = truth["event_bars"].stack()
    flags.index.names = panel.index.names
    panel[daily_runner.RELEASE_COL] = flags.reindex(panel.index).astype(float)
    panel["in_universe"] = True
    risk_panel = panel.drop(columns=["bars_to_event"])     # the script's panel has the flag, not the countdown
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = FactorRiskModel(**MODEL).fit(risk_panel)
    bundle = {"risk_model": plain, "risk_model_kwargs": dict(MODEL), "risk_panel": risk_panel}
    return panel, truth, bundle


def test_release_day_risk_finds_the_multiple_and_repairs_the_forecast(daily_runner, market):
    panel, truth, bundle = market
    latest = panel.index.get_level_values(0).max()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = daily_runner.release_day_risk(panel, bundle, latest)
    assert found is not None and found["found"]
    # the common multiple of the release bar and of the bar after it
    assert abs(found["multiples"][0] / MULTIPLE - 1.0) < 0.25
    assert 1.3 < found["multiples"][1] < 3.0
    # the model without the calendar is far too low on release days, the one with it is right
    check = found["check"]
    assert check["release_days"] > 1000
    assert check["plain"] > 2.5 and abs(check["calendar"] - 1.0) < 0.12
    assert found["shares_with_dates"] == found["shares"] == 150

    table = found["table"]
    assert (table["release_day_vol"] > table["ordinary_day_vol"]).all()
    assert (table["releases"] >= 10).all()
    # the ordinary-day volatility is the true one of the last bar, and shares that move more on their release days
    # are told apart from those that move less
    true_ordinary = truth["specific_volatility"].iloc[-1].reindex(table.index)
    assert abs(float(np.median(table["ordinary_day_vol"] / true_ordinary)) - 1.0) < 0.10
    true_multiple = truth["event_multiples"].reindex(table.index)
    assert float(np.corrcoef(np.log(table["release_multiple"]), np.log(true_multiple))[0, 1]) > 0.5
    ratio = np.sqrt(table["release_multiple"] / true_multiple)
    assert 0.8 < float(ratio.median()) < 1.25


def test_release_day_risk_is_silent_without_dates_and_ignores_the_first_session(daily_runner, market):
    panel, _, bundle = market
    latest = panel.index.get_level_values(0).max()
    assert daily_runner.release_day_risk(panel.drop(columns=[daily_runner.RELEASE_COL]), bundle, latest) is None
    assert daily_runner.release_day_risk(panel, {k: v for k, v in bundle.items() if k != "risk_model_kwargs"}, latest) is None
    few = panel.copy()
    few[daily_runner.RELEASE_COL] = 0.0
    first = few.index.get_level_values(0).min()
    # releases from before the panel are flagged on its first session: they are no release days
    few.loc[few.index.get_level_values(0) == first, daily_runner.RELEASE_COL] = 1.0
    assert daily_runner.release_day_risk(few, bundle, latest) is None


def test_the_dates_must_mark_larger_moves(daily_runner, market):
    """Dates that mark nothing (simulated data, a wrong calendar) give the check and no figure per share."""
    panel, _, bundle = market
    latest = panel.index.get_level_values(0).max()
    shuffled = panel.copy()
    flags = shuffled[daily_runner.RELEASE_COL].unstack(level=1)
    shuffled[daily_runner.RELEASE_COL] = flags.shift(20).fillna(0.0).stack().reindex(shuffled.index)   # 20 bars late
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = daily_runner.release_day_risk(shuffled, bundle, latest)
    assert found is not None and not found["found"] and found["table"].empty
    assert found["multiples"][0] < daily_runner.RELEASE_MIN_MULTIPLE
    sentence = daily_runner.release_check_sentence(found)
    assert "move no more than ordinary days" in sentence and "nothing is said per share" in sentence
    plain = "AAA reports earnings on 2027-01-05: expect a much larger move than usual on that day."
    assert daily_runner.describe_release("AAA", pd.Timestamp("2027-01-05"), found, weight=0.1, account_value=3000.0) == plain


def test_release_sentences(daily_runner):
    table = pd.DataFrame(
        {
            "ordinary_day_vol": [0.012, 0.020, 0.010], "release_day_vol": [0.050, 0.081, 0.040],
            "release_multiple": [17.4, 16.4, 16.0], "releases": [12, 9, 0],
        },
        index=["AAA", "BBB", "NEW"],
    )
    found = {
        "table": table, "found": True, "multiples": {0: 16.0, 1: 2.0}, "check": {"release_days": 842, "plain": 2.72, "calendar": 1.07},
        "shares_with_dates": 44, "shares": 50,
    }
    latest = pd.Timestamp("2026-12-30")
    line = daily_runner.describe_release("AAA", pd.Timestamp("2027-01-05"), found, weight=0.13, account_value=3000.0, currency="EUR")
    assert "AAA reports earnings on 2027-01-05" in line
    assert "the share has moved about 5.0% up or down" in line and "against 1.2% on an ordinary day" in line
    assert line.endswith("At 13% of the account that is 0.7% of it, about 20 EUR.")            # 0.13 x 0.050 x 3,000
    # a small position keeps two decimals, and the plain report speaks of the portfolio
    small = daily_runner.describe_release("AAA", pd.Timestamp("2027-01-05"), found, weight=0.01, account_value=100000.0, currency="EUR", whole="portfolio")
    assert small.endswith("At 1% of the portfolio that is 0.05% of it, about 50 EUR.")
    # a share without a past release in the data gets the multiple of the others, and the sentence says so
    new = daily_runner.describe_release("NEW", pd.Timestamp("2027-01-05"), found)
    assert "none of its past results are in the data" in new and "about 4.0% up or down" in new and "has moved" not in new
    # a share the calendar fit does not know keeps the plain warning, and so does a run without the fit
    plain = "ZZZ reports earnings on 2027-01-05: expect a much larger move than usual on that day."
    assert daily_runner.describe_release("ZZZ", pd.Timestamp("2027-01-05"), found) == plain
    assert daily_runner.describe_release("ZZZ", pd.Timestamp("2027-01-05"), None) == plain
    # a position of no weight gets the size of the move and nothing about the account
    assert "of the account" not in daily_runner.describe_release("BBB", pd.Timestamp("2027-01-05"), found, weight=0.0)

    soon, later = daily_runner.release_lines(
        {"BBB": pd.Timestamp("2027-02-20"), "AAA": pd.Timestamp("2027-01-05"), "ZZZ": pd.Timestamp("2027-01-09"), "YYY": pd.Timestamp("2027-02-01")},
        found, latest, {"AAA": 0.13, "BBB": 0.10}, 3000.0, "EUR",
    )
    assert [text.split()[0] for text in soon] == ["AAA", "ZZZ"]       # within ten days, earliest first, a sentence each
    assert later == (
        "Results further ahead, within 45 days, with the share's move on such a day against an ordinary day: "
        "YYY on 2027-02-01; BBB on 2027-02-20 (8.1% against 2.0%)."
    )
    assert daily_runner.release_lines({"AAA": pd.Timestamp("2027-01-05")}, found, latest, {}, None, "")[1] is None
    assert daily_runner.release_lines({"NEW": pd.Timestamp("2027-02-05")}, found, latest, {}, None, "")[1].endswith(
        "NEW on 2027-02-05 (4.0% against 1.0%, from the other shares' results: none of its own are in the data)."
    )
    assert daily_runner.release_lines({"ZZZ": pd.Timestamp("2027-02-05")}, None, latest, {}, None, "")[1] == (
        "Results further ahead, within 45 days: ZZZ on 2027-02-05."
    )

    sentence = daily_runner.release_check_sentence(found, " (US shares)")
    assert sentence.startswith("Days of results (US shares): on the day of its results a share moves about 4.0 times")
    assert "842 such days" in sentence and "2.7 times" in sentence and "1.07 times" in sentence and "44 of 50 shares" in sentence
    assert daily_runner.release_check_sentence(None) is None
    assert daily_runner.release_check_sentence({"check": {"release_days": 0}, "multiples": {}}) is None


def test_weights_after_orders(daily_runner):
    blotter = pd.DataFrame(
        {"target_weight_pct": [5.0, 3.0, 0.0], "executed_weight_pct": [4.8, 0.0, 0.0]}, index=["AAA", "BBB", "CCC"]
    )
    assert daily_runner.weights_after_orders(blotter).round(6).to_dict() == {"AAA": 0.048}
    assert daily_runner.weights_after_orders(blotter[["target_weight_pct"]]).round(6).to_dict() == {"AAA": 0.05, "BBB": 0.03}
