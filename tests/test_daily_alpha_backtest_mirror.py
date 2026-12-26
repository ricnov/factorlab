"""
The example's ``--backtest`` follows the rules of the daily run: forecasts sized by the IC known on each date,
the broker's minimum commission, the live index (never an index of the few stocks with a known share count).
"""
from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources import cap_weight_basis

DAILY_SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "daily_alpha_forecast_and_portfolio.py"
US_SUBSET = ("AAPL", "MSFT", "JPM", "UNH", "AMZN", "PG", "CAT", "XOM", "GOOGL", "NEE", "LIN", "PLD")
AS_OF = "2026-12-11"


@pytest.fixture(scope="module")
def daily_runner():
    spec = importlib.util.spec_from_file_location("daily_alpha_forecast_and_portfolio", DAILY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["daily_alpha_forecast_and_portfolio"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def backtest_run(daily_runner, tmp_path_factory):
    """One offline long-only run with the walk-forward backtest."""
    yahoo = daily_runner.build_offline_yahoo("us_50", seed=7, today=AS_OF, split_tickers={})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return daily_runner.run_daily_alpha_forecast_and_portfolio(
            market="us_50",
            tickers=US_SUBSET,
            start="2023-01-02",
            as_of=AS_OF,
            portfolio_mode="long_only",
            primary_optimizer="constrained_mvo",
            capital=50_000.0,
            yf_module=yahoo,
            report_dir=str(tmp_path_factory.mktemp("backtest_report")),
            n_boot=40,
            run_backtest=True,
            verbose=False,
        )


def _rerun_backtest(daily_runner, run, panel=None, **kwargs):
    from factorlab.data import get_market

    args = dict(portfolio_mode="long_only", primary_optimizer="constrained_mvo", capital=50_000.0, commission_rate=0.0002)
    args.update(kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return daily_runner.run_walk_forward_backtest_validation(
            run["panel"] if panel is None else panel,
            run["alphas"],
            run["risk"],
            run["forecasts"],
            get_market(run["market"]),
            run["benchmark_ret"],
            run["rf_annual"],
            run["latest_date"],
            **args,
        )


# ---------------------------------------------------------------------------
# 1. The IC a run on each date would have used
# ---------------------------------------------------------------------------
def _score_and_returns(n_dates=320, n_names=12, ic=0.15, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    index = pd.MultiIndex.from_product([dates, [f"S{i:02d}" for i in range(n_names)]], names=["date", "ticker"])
    score = pd.Series(rng.standard_normal(len(index)), index=index)
    fwd = pd.Series(ic * score.to_numpy() + np.sqrt(1.0 - ic ** 2) * rng.standard_normal(len(index)), index=index)
    return dates, score, fwd


def test_causal_ic_path_uses_only_the_ics_known_on_each_date(daily_runner):
    horizon = 21
    dates, score, fwd = _score_and_returns()
    fwd.loc[dates[-horizon:]] = np.nan                               # no forward return yet for the last bars
    path = daily_runner.causal_ic_path(score, fwd, horizon, dates, prior_ic=0.0, ic_floor=0.0)
    assert list(path.index) == list(dates)

    # Nothing is known for the first ``horizon`` bars and too little for 14 more: the prior, zero
    assert (path.iloc[: horizon + 14] == 0.0).all()
    assert path.iloc[horizon + 14] != 0.0
    assert path.iloc[-1] > 0.03                                      # the record of a signal with skill builds up

    # The value on a date is the Stage 5 calibration on what was known then
    for pos in (horizon + 14, 150, len(dates) - 1):
        known = dates[: pos - horizon + 1]
        expected = daily_runner._shrunk_oos_ic(score.loc[known], fwd.loc[known], horizon, prior_ic=0.0)["shrunk_ic"]
        assert path.iloc[pos] == pytest.approx(expected, abs=1e-12)
    # ... so the last value is the IC that sizes today's forecasts
    today = daily_runner._shrunk_oos_ic(score, fwd, horizon, prior_ic=0.0)["shrunk_ic"]
    assert path.iloc[-1] == pytest.approx(today, abs=1e-12)

    # No look-ahead: what happens after a date does not change the path up to ``horizon`` bars later
    cut = 180
    later = score.index.get_level_values(0) > dates[cut]
    score_2, fwd_2 = score.copy(), fwd.copy()
    score_2[later] = -score_2[later]
    fwd_2[later] = fwd_2[later] * 3.0
    path_2 = daily_runner.causal_ic_path(score_2, fwd_2, horizon, dates, prior_ic=0.0, ic_floor=0.0)
    pd.testing.assert_series_equal(path.iloc[: cut + horizon + 1], path_2.iloc[: cut + horizon + 1])
    assert not np.allclose(path.iloc[cut + horizon + 1 :], path_2.iloc[cut + horizon + 1 :])


def test_causal_ic_path_follows_the_prior_and_the_floor_of_the_run(daily_runner):
    horizon = 21
    dates, score, fwd = _score_and_returns(ic=0.0, seed=5, n_names=40)
    literature = daily_runner.causal_ic_path(score, fwd, horizon, dates, prior_ic=0.03, ic_floor=0.012)
    assert (literature.iloc[: horizon + 14] == 0.03).all()            # the prior until there is a record
    assert (literature >= 0.012).all()                                # and never under the floor
    sceptical = daily_runner.causal_ic_path(score, fwd, horizon, dates, prior_ic=0.0, ic_floor=0.0)
    assert (sceptical >= 0.0).all()
    assert float(sceptical.iloc[-100:].max()) < 0.02                  # a signal without skill ends with no size

    # The live calibration prefers the sessions on which the models were live once they span 120 dates
    live = pd.Series(score.index.get_level_values(0) >= dates[100], index=score.index)
    preferred = daily_runner.causal_ic_path(score, fwd, horizon, dates, prior_ic=0.0, ic_floor=0.0, preferred=live)
    switch = 100 + 120 - 1
    pd.testing.assert_series_equal(preferred.iloc[:switch], sceptical.iloc[:switch])
    known = dates[100 : switch - horizon + 1]
    expected = daily_runner._shrunk_oos_ic(score.loc[known], fwd.loc[known], horizon, prior_ic=0.0)["shrunk_ic"]
    assert preferred.iloc[switch] == pytest.approx(expected, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. The index
# ---------------------------------------------------------------------------
def test_benchmark_weights_follow_the_coverage_rule_of_the_library(daily_runner):
    names = list("ABCDEF")
    full = pd.Series([10.0, 20.0, 60.0, 5.0, 100.0, 5.0], index=names)
    np.testing.assert_allclose(daily_runner.benchmark_weights_from_caps(full).to_numpy(), full / full.sum())

    # A stock without a share count weighs as the median stock, and stays in the index
    one_missing = full.copy()
    one_missing["E"] = np.nan
    weights = daily_runner.benchmark_weights_from_caps(one_missing)
    filled = one_missing.fillna(one_missing.median())
    np.testing.assert_allclose(weights.to_numpy(), (filled / filled.sum()).to_numpy())
    assert weights["E"] > 0.0 and weights.sum() == pytest.approx(1.0)

    # Under half known: equal weights, not an index of the two stocks that have reported
    two_known = pd.Series([10.0, np.nan, np.nan, np.nan, 100.0, np.nan], index=names)
    np.testing.assert_allclose(daily_runner.benchmark_weights_from_caps(two_known).to_numpy(), 1.0 / 6.0)
    np.testing.assert_allclose(daily_runner.benchmark_weights_from_caps(pd.Series(np.nan, index=names)).to_numpy(), 1.0 / 6.0)

    # The same numbers as the library's rule on a panel of one date
    index = pd.MultiIndex.from_product([[pd.Timestamp("2026-12-11")], names], names=["date", "ticker"])
    basis = cap_weight_basis(pd.DataFrame({"mkt_cap": one_missing.to_numpy()}, index=index), universe_col=None)
    np.testing.assert_allclose(weights.to_numpy(), (basis / basis.sum()).to_numpy())
