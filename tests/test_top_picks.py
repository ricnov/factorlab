"""
Tests of `factorlab.research.top_picks`: the list rule by hand, its accounting against `net_portfolio_returns`, no use of
the future, and a market in which one score picks stocks and another only picks risk.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from factorlab.factors.analysis.net_of_cost import net_portfolio_returns
from factorlab.research import TrialRegistry, walk_forward_combination
from factorlab.research.factor_combination import _Grid
from factorlab.research.hedged_learning import hedged_labels
from factorlab.research.top_picks import _matched_returns, buy_only_list, compare_picks, multi_horizon_scores
from tests.test_hedged_learning import Exposures


def panel(values, dates=None, names=None):
    values = np.asarray(values, dtype=float)
    dates = pd.bdate_range("2024-01-01", periods=values.shape[0]) if dates is None else dates
    names = [f"S{i:03d}" for i in range(values.shape[1])] if names is None else names
    index = pd.MultiIndex.from_product([dates, names], names=["date", "ticker"])
    return pd.Series(values.ravel(), index=index)


@pytest.fixture(scope="module")
def risky_market():
    """Beta is paid, and so is the slowly moving score ``skill``; ``noise`` is paid nothing."""
    rng = np.random.default_rng(4)
    n_t, n_a = 900, 160
    dates, names = pd.bdate_range("2015-01-01", periods=n_t), [f"S{i:03d}" for i in range(n_a)]
    beta, vol = np.linspace(0.4, 1.8, n_a), 0.01 + 0.01 * rng.random(n_a)
    skill = rng.normal(size=(n_t, n_a))
    for t in range(1, n_t):
        skill[t] = 0.99 * skill[t - 1] + np.sqrt(1 - 0.99 ** 2) * skill[t]
    r = np.zeros((n_t, n_a))
    r[1:] = (0.0012 + 0.008 * rng.normal(size=(n_t - 1, 1))) * beta + vol * (0.04 * skill[:-1] + rng.normal(size=(n_t - 1, n_a)))
    b = np.broadcast_to(np.column_stack([np.ones(n_a), (beta - beta.mean()) / beta.std()]), (n_t, n_a, 2)).copy()
    model = Exposures(dates, names, ["market", "beta"], b, np.broadcast_to(np.diag([1e-4, 1e-5]), (n_t, 2, 2)).copy(),
                      np.broadcast_to(vol ** 2, (n_t, n_a)).copy())
    scores = {"noise": rng.normal(size=(n_t, n_a)), "skill": skill, "beta in disguise": beta + 0.05 * rng.normal(size=(n_t, n_a))}
    return {k: panel(v, dates, names) for k, v in scores.items()}, panel(r, dates, names), model


# -------------------------------------------------------------------------------------------------------------- the list
def test_the_rule_by_hand():
    r = np.zeros((6, 6))
    r[2, 0] = 1.0                                                             # S000 doubles: its weight drifts to 2/3
    rank = np.array([[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6], [3, 4, 1, 2, 5, 6], [1, 5, 2, 3, 4, 6], [6, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]])
    out = buy_only_list(panel(-rank), panel(r), n=2, exit_share=0.5, review_every=1, lag=1, cost_bps=100.0)
    w = out.weights.to_numpy()
    assert np.allclose(w[0], [0.5, 0.5, 0, 0, 0, 0]) and np.allclose(w[1], [2 / 3, 1 / 3, 0, 0, 0, 0])
    assert np.allclose(w[2], [2 / 3, 0, 1 / 3, 0, 0, 0])                      # rank 4 of 6 is below the half: sold for the best not held
    assert np.allclose(w[3], w[2])                                            # S000 first, S002 second
    assert np.allclose(w[4], [0, 2 / 3, 1 / 3, 0, 0, 0])                      # S000 fell to rank 6, S001 is the best
    assert np.allclose(out.returns["turnover"].iloc[1:], [0.0, 2 / 3, 0.0, 4 / 3])
    assert np.allclose(out.returns["net"].iloc[1:], [0.5, 0.0, -2 / 3 * 0.01, 0.0])
    sales = out.trades[out.trades["change"] < 0]
    assert sales["asset"].tolist() == ["S001", "S000"] and sales["rank"].tolist() == [4.0, 6.0]
    assert out.holding_bars == pytest.approx(4 * 2 / 2)                       # two names over four bars, two sales
    renewed = buy_only_list(panel(-rank), panel(r), n=2, exit_share=0.0, review_every=1, lag=1)
    assert np.allclose(renewed.weights.iloc[2], [0, 0, 0.5, 0.5, 0, 0])       # both sold, the money in equal parts
    late = buy_only_list(panel(-rank), panel(r), n=2, exit_share=0.5, review_every=1, lag=2).weights
    assert late.index[0] == out.weights.index[1] and np.allclose(late.iloc[1:3], [[0.5, 0.5, 0, 0, 0, 0], [0.5, 0, 0.5, 0, 0, 0]])  # one bar later


def test_a_stock_that_cannot_be_traded_or_scored_is_left_alone_and_one_that_left_is_sold():
    rng = np.random.default_rng(0)
    r = rng.normal(0.0, 0.01, (40, 12))
    score = np.tile(-np.arange(12.0), (40, 1))
    score[10:, 0] = -99.0                                                     # S000 becomes the worst on bar 10
    closed = r.copy()
    closed[11:14, 0] = np.nan                                                 # and cannot be sold before bar 14
    out = buy_only_list(panel(score), panel(closed), n=3, review_every=1, lag=1)
    assert out.weights["S000"].iloc[:13].gt(0).all() and out.weights["S000"].loc[out.weights.index >= panel(r).index.levels[0][14]].eq(0).all()
    gone = r.copy()
    gone[20:, 1] = np.nan
    out = buy_only_list(panel(score), panel(gone), n=3, review_every=1, lag=1)
    assert out.trades.query("asset == 'S001' and change < 0")["date"].tolist() == [panel(r).index.levels[0][24]]    # after five bars
    assert buy_only_list(panel(score[:23]), panel(gone[:23]), n=3, review_every=1).weights["S001"].iloc[-1] > 0.0   # not on the first
    rows = panel(closed).drop([(d, "S000") for d in panel(r).index.levels[0][11:14]])                              # no row at all
    absent = buy_only_list(panel(np.tile(-np.arange(12.0), (40, 1))), rows, n=3, review_every=1, universe=pd.Series(True, index=rows.index))
    assert (absent.weights["S000"] > 0.0).all() and absent.returns["turnover"].sum() == 0.0
    unscored = score.copy()
    unscored[15:, 2] = np.nan
    out = buy_only_list(panel(unscored), panel(r), n=3, review_every=1, lag=1)
    assert out.weights["S002"].iloc[-1] > 0.0                                 # no opinion is no reason to sell
    universe = panel(np.ones((40, 12))).astype(bool)
    universe[(universe.index.get_level_values(0) >= universe.index.levels[0][15]) & (universe.index.get_level_values(1) == "S002")] = False
    out = buy_only_list(panel(unscored), panel(r), n=3, review_every=1, lag=1, universe=universe)
    sale = out.trades.query("asset == 'S002' and change < 0")
    assert sale["date"].tolist() == [panel(r).index.levels[0][16]] and sale["rank"].isna().all()
    assert np.allclose(out.weights.sum(axis=1), 1.0)


def test_the_accounting_is_that_of_the_rest_of_the_library(risky_market):
    scores, returns, _ = risky_market
    cost = pd.Series(np.random.default_rng(1).uniform(1.0, 40.0, len(returns)), index=returns.index)
    out = buy_only_list(scores["skill"], returns, n=15, exit_share=0.3, review_every=5, cost_bps=cost)
    on = pd.DatetimeIndex(out.trades["date"].unique())
    same = net_portfolio_returns(out.weights.loc[on], returns, cost_bps=cost)
    assert np.allclose(same["net_series"].loc[out.returns.index[1]:], out.returns["net"].iloc[1:], atol=1e-12)
    assert np.allclose(same["turnover_series"].loc[out.returns.index[1]:], out.returns["turnover"].iloc[1:], atol=1e-12)
    assert (out.weights.gt(0).sum(axis=1) == 15).all() and 2.0 < out.returns["turnover"].mean() * 252 < 40.0


def test_the_list_does_not_know_the_future(risky_market):
    scores, returns, _ = risky_market
    dates = returns.index.levels[0]
    late = returns.index.get_level_values(0) > dates[500]
    full = buy_only_list(scores["skill"], returns, n=10)
    other = buy_only_list(scores["skill"].where(~late, 0.0), returns.where(~late, 0.01), n=10)
    pd.testing.assert_frame_equal(full.weights.loc[:dates[500]], other.weights.loc[:dates[500]])


def test_what_cannot_be_asked_is_refused(risky_market):
    scores, returns, model = risky_market
    for wrong in ({"n": 0}, {"exit_share": 1.5}, {"review_every": 0}, {"lag": -1}, {"cost_bps": -1.0}, {"cost_bps": returns * np.nan}):
        with pytest.raises(ValueError):
            buy_only_list(scores["skill"], returns, **wrong)
    with pytest.raises(ValueError, match="No list was bought"):
        buy_only_list(scores["skill"], returns, n=161)
    with pytest.raises(ValueError, match="at least twice"):
        compare_picks(scores, returns, model, n=50)
    with pytest.raises(ValueError, match="no factor"):
        compare_picks(scores, returns, model, match=("size",))
    missing = returns.abs().where(returns.index.get_level_values(1) != "S003")
    with pytest.warns(RuntimeWarning, match="have no cost"):
        buy_only_list(scores["skill"], returns, cost_bps=missing)


# -------------------------------------------------------------------------------------------------------- the comparison
def test_the_matched_return_is_that_of_the_exposures_without_the_stock_itself():
    rng = np.random.default_rng(2)
    n_t, n_a = 6, 90
    dates, names = pd.bdate_range("2024-01-01", periods=n_t), [f"S{i:03d}" for i in range(n_a)]
    b = rng.normal(size=(n_t, n_a, 3))
    b[:, :, 0] = 1.0                                                          # a market, whose exposures say nothing
    d = np.exp(rng.normal(-8.0, 0.5, (n_t, n_a)))
    d[2:, 7] = np.nan                                                         # the model loses a stock
    model = Exposures(dates, names, ["market", "beta", "size"], b, np.broadcast_to(np.eye(3), (n_t, 3, 3)).copy(), d)
    r = rng.normal(size=(n_t, n_a))
    r[4, 5] = np.nan
    grid = _Grid(panel(r, dates, names).index)
    member = rng.random((n_t, n_a)) > 0.1
    average = np.full(n_t, 7.0)
    measures, same, everything = _matched_returns(model, grid, r, member, average, ["beta", "specific risk"])
    assert (same[0] == 7.0).all() and np.allclose(measures["beta"][1], b[1, :, 1]) and np.isnan(measures["specific risk"][3, 7])
    for t, i in ((1, 0), (3, 40), (4, 5), (5, 7)):
        seen = 1 if i == 7 else t - 1                                         # the last exposures it had
        for out, x, own in ((same, np.column_stack([b[t - 1, :, 1], 0.5 * np.log(d[t - 1])]), [b[seen, i, 1], 0.5 * np.log(d[seen, i])]),
                            (everything, b[t - 1, :, 1:], b[seen, i, 1:])):
            others = member[t - 1] & np.isfinite(r[t]) & np.isfinite(d[t - 1])
            others[i] = False
            fit = np.linalg.lstsq(np.column_stack([np.ones(others.sum()), x[others]]), r[t, others], rcond=None)[0]
            assert out[t, i] == pytest.approx(fit @ np.r_[1.0, own])
    few = np.zeros((n_t, n_a), dtype=bool)
    few[:, :15] = True
    assert (_matched_returns(model, grid, r, few, average, ["beta"])[1] == 7.0).all()


def test_skill_is_selection_and_beta_is_style(risky_market):
    scores, returns, model = risky_market
    registry = TrialRegistry()
    out = compare_picks(scores, returns, model, n=(8, 15), review_every=5, cost_bps=5.0, n_splits=6, registry=registry)
    t = out.table
    assert np.allclose(t["active"], t["style"] + t["selection"])
    assert list(t.index.get_level_values(0).unique()) == [*scores, "control: highest beta", "control: highest specific risk"]
    for n in (8, 15):
        skill, hidden, noise = (t.loc[(k, n)] for k in ("skill", "beta in disguise", "noise"))
        assert skill["t"] > 3.0 and skill["selection"] > 3.0 * abs(skill["style"])
        assert hidden["style"] > 0.05 and hidden["selection"] < 0.02 and hidden["beta"] > 1.4
        assert hidden["active"] == pytest.approx(t.loc[("control: highest beta", n), "active"], abs=0.05)
        assert abs(noise["selection"]) < 0.1
        assert skill["specific_net"] == pytest.approx(skill["selection_net"], abs=0.02)      # beta is the only factor here
        assert skill["turnover"] < noise["turnover"] / 2.0 and skill["holding_years"] > noise["holding_years"]
        assert t.loc[("skill", n), "five_best"] > 0.0
    assert t.loc[("skill", 8), "tracking_error"] > t.loc[("skill", 15), "tracking_error"]
    a = out.against.set_index(["score", "n"])
    assert a.loc[("skill", 8), "selection_net"] > 3.0 * a.loc[("skill", 8), "selection_std_error"]
    x, y = out.returns[("skill", 8)], out.returns[("noise", 8)]
    assert a.loc[("skill", 8), "net"] == pytest.approx((x["net"] - y["net"]).mean() * 252)
    assert len(registry) == 6                                                 # three scores, two sizes; controls are not trials


def test_one_list_on_all_stocks_agrees_with_the_list_itself(risky_market):
    scores, returns, model = risky_market
    out = compare_picks({"skill": scores["skill"]}, returns, model, n=10, n_splits=0, review_every=1, cost_bps=5.0, controls=False)
    direct = buy_only_list(scores["skill"], returns, n=10, review_every=1, cost_bps=5.0).returns["net"]
    mine = out.returns[("skill", 10)]["net"]
    assert np.allclose(mine, direct.reindex(mine.index), atol=1e-12)
    average = returns.unstack().mean(axis=1)
    against = compare_picks({"skill": scores["skill"]}, returns, model, n=10, n_splits=0, review_every=1, cost_bps=5.0, controls=False, benchmark=average)
    assert against.table["above_benchmark"].iloc[0] == pytest.approx(against.table["active_net"].iloc[0])
    assert np.allclose(out.returns[("skill", 10)]["average"], average.reindex(mine.index))


def test_the_comparison_on_a_panel_with_gaps_and_a_changing_universe(risky_market):
    """Every list against `buy_only_list`, the average by hand, the controls on exposures of the day, nothing after ``end``."""
    rng = np.random.default_rng(8)
    n_t, n_a = 420, 70
    dates, names = pd.bdate_range("2020-01-01", periods=n_t), [f"S{i:03d}" for i in range(n_a)]
    r = rng.normal(0.0005, 0.02, (n_t, n_a))
    r[rng.random((n_t, n_a)) < 0.03] = np.nan
    b = np.dstack([np.ones((n_t, n_a)), rng.normal(size=(n_t, n_a)).cumsum(axis=0) / 20.0])
    model = Exposures(dates, names, ["market", "beta"], b, np.broadcast_to(np.eye(2) * 1e-4, (n_t, 2, 2)).copy(), np.full((n_t, n_a), 4e-4))
    inside = np.ones((n_t, n_a), dtype=bool)
    for i in range(20):                                                       # twenty stocks join or leave
        inside[(slice(200 + i, None) if i % 2 else slice(None, 150 + i)), i] = False
    returns, universe = panel(r, dates, names), panel(inside, dates, names).astype(bool)
    score = panel(rng.normal(size=(n_t, n_a)).cumsum(axis=0), dates, names)
    ask = dict(n=6, exit_share=0.4, review_every=3, lag=2, cost_bps=30.0, universe=universe)
    out = compare_picks({"a": score}, returns, model, n_splits=0, match=("beta",), end=dates[330], **ask)
    exposure = panel(b[:, :, 1], dates, names)
    for label, table in (("a", score), ("control: highest beta", exposure)):
        mine = out.returns[(label, 6)]
        assert mine.index[-1] == dates[335]                                   # held for one more review period, no longer
        each = [buy_only_list(table.where(returns.notna()), returns, start=dates[k], end=dates[330], **ask).returns["net"] for k in range(3)]
        assert np.allclose(mine["net"], np.mean([x.reindex(mine.index) for x in each], axis=0), atol=1e-12)
        before = np.vstack([np.zeros((1, n_a), dtype=bool), (inside & np.isfinite(r))[:-1]])
        assert np.allclose(mine["average"], pd.Series(np.nanmean(np.where(before, r, np.nan)[1:], axis=1), index=dates[1:]).reindex(mine.index))
    future = returns.index.get_level_values(0) > dates[335]
    other = compare_picks({"a": score.where(~future, 0.0)}, returns.where(~future, 0.5), model, n_splits=0, match=("beta",), end=dates[330], **ask)
    pd.testing.assert_frame_equal(out.table, other.table)
    fixed = panel(np.tile(-np.arange(70.0), (n_t, 1)), dates, names)          # five stocks for ever: they are the whole selection
    rising = panel(np.nan_to_num(r) + np.where(np.arange(n_a) < 5, 0.01, 0.0), dates, names)
    five = compare_picks({"a": fixed}, rising, model, match=("beta",), end=dates[330], n=5, n_splits=0, cost_bps=0.0, controls=False).table.iloc[0]
    assert five["five_best"] == pytest.approx(five["selection"]) and five["turnover"] == 0.0 and np.isnan(five["holding_years"])
    pairs = compare_picks({"a": score, "b": fixed}, returns, model, match=("specific risk",), n=5, n_splits=2, controls=False)
    assert np.allclose(pairs.returns[("a", 5)]["matched"], pairs.returns[("a", 5)]["average"], atol=2e-3)      # all stocks are equally risky here
    diff = [pairs.returns[("b", 5)][c] - pairs.returns[("a", 5)][c] for c in ("net", "same_factors")]
    assert pairs.against.iloc[0]["specific_net"] == pytest.approx((diff[0] - diff[1]).mean() * 252)


def test_a_benchmark_without_some_days_is_reported(risky_market):
    scores, returns, model = risky_market
    index, ask = returns.unstack().mean(axis=1), dict(n=10, n_splits=0, controls=False)
    with pytest.warns(RuntimeWarning, match="benchmark has no return on"):
        compare_picks({"skill": scores["skill"]}, returns, model, benchmark=index.iloc[600:], **ask)
    with pytest.raises(ValueError, match="benchmark has no return"):
        compare_picks({"skill": scores["skill"]}, returns, model, benchmark=index.set_axis(index.index + pd.Timedelta(hours=16)), **ask)


# ------------------------------------------------------------------------------------------------------------ the scores
def test_long_horizons_on_two_exchanges_and_stocks_that_leave(risky_market):
    scores, returns, model = risky_market
    day, stock = returns.index.codes
    closed = returns.where((day + 20 * (stock % 2)) % 40 != 0)                # each half is closed one day in forty, on other days
    factors = pd.DataFrame({"a": scores["skill"], "b": scores["noise"]})
    member = pd.Series(~((stock == 3) & (day >= 700)), index=returns.index)
    kw = dict(horizons=(63,), min_train=120, ridge=1.0, universe=member)
    with pytest.raises(ValueError, match="no finite value"):
        multi_horizon_scores(factors, closed, model, **kw)
    out = multi_horizon_scores(factors, closed, model, allow_closed_bars=5, **kw).unstack()
    assert out.iloc[650].notna().all() and out.iloc[700:]["S003"].isna().all() and out.iloc[700:].drop(columns="S003").notna().all(axis=None)


def test_the_multi_horizon_score_is_the_average_of_its_models(risky_market):
    scores, returns, model = risky_market
    factors = pd.DataFrame({"a": scores["skill"], "b": scores["noise"]})
    kw = dict(min_train=120, ridge=1.0)
    out, parts = multi_horizon_scores(factors, returns, model, horizons=(5, 21), smooth=1, return_parts=True, **kw)
    byhand = []
    for h in (5, 21):
        s = walk_forward_combination(factors, returns, horizon=h, lag=1, target=hedged_labels(returns, model, h, 1), **kw).unstack()
        byhand.append(s.sub(s.mean(axis=1), axis=0).div(s.std(axis=1), axis=0))
    expected = ((byhand[0] + byhand[1]) / 2.0).stack(future_stack=True).reindex(out.index)
    assert np.allclose(out, expected, equal_nan=True) and list(parts.columns) == [5, 21]
    assert out.first_valid_index()[0] == byhand[1].dropna(how="all").index[0]        # the longer horizon starts later
    smooth = multi_horizon_scores(factors, returns, model, horizons=(5, 21), smooth=10, **kw)
    wide = out.unstack()
    t = wide.dropna(how="all").index[50]
    assert np.allclose(smooth.loc[t], wide.loc[:t].iloc[-10:].mean())
    late = returns.index.get_level_values(0) > returns.index.levels[0][600]
    changed = multi_horizon_scores(factors, returns.where(~late, 0.02), model, horizons=(5, 21), smooth=10, **kw)
    assert np.allclose(smooth[~late], changed[~late], equal_nan=True)
    for wrong in ({"horizons": ()}, {"horizons": (5, 5)}, {"smooth": 0}):
        with pytest.raises(ValueError):
            multi_horizon_scores(factors, returns, model, **wrong)


def test_nothing_warns_on_a_clean_panel(risky_market):
    scores, returns, model = risky_market
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compare_picks({"skill": scores["skill"]}, returns, model, n=8, n_splits=2)
