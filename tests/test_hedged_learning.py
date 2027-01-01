"""
Tests of `factorlab.research.hedged_learning`: the identity that ties the label to the portfolio, closed forms on one
day, planted effects, and for every function that a change in the future never changes a value of the past.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from factorlab.factors.analysis.net_of_cost import factor_portfolio_weights, net_factor_returns, net_portfolio_returns
from factorlab.research import TrialRegistry, evaluate_factor_zoo, walk_forward_combination
from factorlab.research.hedged_learning import (
    LADDER_RUNGS, constant_risk_weights, design_ladder, hedged_labels, hedged_portfolio_weights,
)
from factorlab.risk.factor_model import FactorRiskModel


class Exposures:
    """The reading interface of a fitted FactorRiskModel over given arrays (dates x assets x factors)."""

    def __init__(self, dates, assets, factors, b, f, d, groups=None):
        self.dates_, self._assets, self.factors_ = pd.DatetimeIndex(dates), pd.Index(assets), list(factors)
        self.factor_groups_ = groups or {"market": ["market"], "style": [x for x in factors if x != "market"]}
        self._b, self._f, self._v = b, f, d

    def _rows(self, date, assets):
        t = self.dates_.get_loc(date)
        pos = self._assets.get_indexer(self._assets if assets is None else pd.Index(assets))
        return t, pos[(pos >= 0) & np.isfinite(self._v[t, pos])]

    def exposures(self, date, assets=None, on_missing="raise"):
        t, pos = self._rows(date, assets)
        return pd.DataFrame(self._b[t, pos], index=self._assets[pos], columns=self.factors_)

    def specific_variance(self, date, assets=None, on_missing="raise"):
        t, pos = self._rows(date, assets)
        return pd.Series(self._v[t, pos], index=self._assets[pos])

    def factor_structure(self, date, assets=None, on_missing="raise"):
        t, _ = self._rows(date, assets)
        if not np.isfinite(self._f[t]).all():
            raise ValueError("No factor covariance yet.")
        return (self.exposures(date, assets), pd.DataFrame(self._f[t], index=self.factors_, columns=self.factors_),
                self.specific_variance(date, assets))


def world(n_dates=420, n_assets=60, seed=0, premium=0.10, calm=0.008, storm=0.03):
    """
    A market whose volatility jumps for 60 days out of every 120, betas around 1, and one signal ``a`` that pays
    ``premium`` specific standard deviations a day and is also correlated with beta. ``b`` is noise.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    names = [f"A{i:02d}" for i in range(n_assets)]
    index = pd.MultiIndex.from_product([dates, names], names=["date", "ticker"])
    beta = rng.normal(0.0, 1.0, n_assets)
    beta = (beta - beta.mean()) / beta.std()
    vol = np.exp(rng.normal(np.log(0.015), 0.4, n_assets))
    a = rng.normal(size=(n_dates, n_assets))
    for t in range(1, n_dates):
        a[t] = 0.98 * a[t - 1] + np.sqrt(1 - 0.98 ** 2) * a[t]
    a = 0.7 * a + 0.7 * beta
    b = rng.normal(size=(n_dates, n_assets))
    sd = np.where((np.arange(n_dates) // 60) % 2 == 1, storm, calm)
    market = sd * rng.normal(size=n_dates)
    r = np.zeros((n_dates, n_assets))
    r[1:] = market[1:, None] * (1.0 + 0.4 * beta) + vol * (premium * a[:-1] + rng.normal(size=(n_dates - 1, n_assets)))
    ahead = np.append(sd[1:], sd[-1])                                         # the model knows tomorrow's volatility
    exposures = np.broadcast_to(np.column_stack([np.ones(n_assets), beta]), (n_dates, n_assets, 2)).copy()
    f = ahead[:, None, None] ** 2 * np.array([[1.0, 0.4], [0.4, 0.16]])
    model = Exposures(dates, names, ["market", "beta"], exposures, f, np.broadcast_to(vol ** 2, (n_dates, n_assets)).copy())
    factors = pd.DataFrame({"a": a.ravel(), "b": b.ravel()}, index=index)
    return factors, pd.Series(r.ravel(), index=index, name="ret"), model


@pytest.fixture(scope="module")
def market():
    return world()


# ------------------------------------------------------------------------------------------------- the two maps
def test_what_the_portfolio_earns_is_the_score_times_the_label(market):
    factors, returns, model = market
    dates = model.dates_
    scores = factors["b"]
    label = hedged_labels(returns, model, horizon=5, lag=1, standardize=False, clip=None)
    weights = hedged_portfolio_weights(scores, model, target_vol=None, transform="none")
    for t in (30, 200, 400):
        s = scores.xs(dates[t]).to_numpy()
        z = label.xs(dates[t]).to_numpy()
        w = weights.loc[dates[t]].to_numpy()
        window = returns.unstack().iloc[t + 2:t + 7].to_numpy()
        earned = np.prod(1.0 + window, axis=0) - 1.0
        d = model._v[t] * 5
        unscaled = w / np.abs(w).sum() * 2.0
        assert np.allclose(unscaled, w)
        # w = c * D^(-1/2) P s with one number c for the day
        b = model._b[t]
        q = np.linalg.qr(b / np.sqrt(d)[:, None])[0]
        s = s - s.mean()
        direct = (s - q @ (q.T @ s)) / np.sqrt(d)
        c = w @ direct / (direct @ direct)
        assert np.allclose(w, c * direct)
        assert w @ earned == pytest.approx(c * (s @ z), abs=1e-12)
        assert np.allclose(b.T @ w, 0.0, atol=1e-12)


def test_label_closed_form_and_units():
    dates, names = pd.bdate_range("2024-01-01", periods=4), list("abcdefgh")
    index = pd.MultiIndex.from_product([dates, names])
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.02, (4, 8))
    d = np.tile(np.linspace(1e-4, 9e-4, 8), (4, 1))
    b = np.ones((4, 8, 1))
    model = Exposures(dates, names, ["market"], b, np.full((4, 1, 1), 1e-4), d)
    label = hedged_labels(pd.Series(r.ravel(), index=index), model, horizon=1, lag=0, hedge="market", standardize=False,
                          clip=None, min_assets=3)
    # hedging the market in this metric is the residual of a regression on a constant with weights 1/d
    mean = (r[1] / d[0]).sum() / (1.0 / d[0]).sum()
    assert np.allclose(label.xs(dates[0]), (r[1] - mean) / np.sqrt(d[0]))
    assert label.xs(dates[3]).isna().all()                                    # nothing is known after the last bar
    plain = hedged_labels(pd.Series(r.ravel(), index=index), model, horizon=1, lag=0, hedge="market", specific_risk=False,
                          standardize=False, clip=None, min_assets=3)
    assert np.allclose(plain.xs(dates[0]), (r[1] - r[1].mean()) / np.sqrt(np.median(d[0])))
    none = hedged_labels(pd.Series(r.ravel(), index=index), model, horizon=1, lag=0, hedge=None, standardize=False,
                         clip=None, min_assets=3)
    assert np.allclose(none.xs(dates[0]), r[1] / np.sqrt(d[0]))
    sized = hedged_labels(pd.Series(r.ravel(), index=index), model, horizon=1, lag=0, hedge="market", clip=1.2, min_assets=3)
    first = sized.xs(dates[0]).to_numpy()
    raw = label.xs(dates[0]).to_numpy()
    assert np.allclose(first, np.clip(raw / np.sqrt(np.mean(raw ** 2)), -1.2, 1.2))


def test_forecast_risk_is_the_target_and_gross_exposure_is_bounded(market):
    factors, returns, model = market
    dates = model.dates_
    weights = hedged_portfolio_weights(factors["a"], model, target_vol=0.12, ann_factor=252)
    plain = constant_risk_weights(factor_portfolio_weights(factors["a"], weighting="rank"), model, target_vol=0.12)
    for table in (weights, plain):
        for t in (0, 100, 419):
            w = table.loc[dates[t]].to_numpy()
            cov = model._b[t] @ model._f[t] @ model._b[t].T + np.diag(model._v[t])
            assert np.sqrt(w @ cov @ w * 252) == pytest.approx(0.12)
    assert np.allclose(weights.sum(axis=1), 0.0, atol=1e-10)                  # the market is hedged
    shape = factor_portfolio_weights(factors["a"], weighting="rank")
    ratio = (plain / shape).to_numpy()
    assert np.allclose(ratio, ratio[:, :1])                                   # one number a day
    capped = hedged_portfolio_weights(factors["a"], model, target_vol=0.12, max_gross=1.0)
    assert (capped.abs().sum(axis=1) <= 1.0 + 1e-12).all()
    unsized = hedged_portfolio_weights(factors["a"], model, target_vol=None)
    assert np.allclose(unsized.abs().sum(axis=1), 2.0)


def test_kinds_of_factors_can_be_hedged_by_name():
    dates, names = pd.bdate_range("2024-01-01", periods=2), [f"s{i:02d}" for i in range(12)]
    rng = np.random.default_rng(0)
    b = np.zeros((2, 12, 4))
    b[:, :, 0] = 1.0
    b[:, :6, 1], b[:, 6:, 2] = 1.0, 1.0
    b[:, :, 3] = rng.normal(size=12)
    model = Exposures(dates, names, ["market", "tech", "banks", "value"], b, np.tile(np.eye(4) * 1e-4, (2, 1, 1)),
                      np.full((2, 12), 4e-4), {"market": ["market"], "industry": ["tech", "banks"], "style": ["value"]})
    scores = pd.Series(rng.normal(size=24), index=pd.MultiIndex.from_product([dates, names]))
    w = hedged_portfolio_weights(scores, model, hedge=("industry",), min_assets=5).to_numpy()[0]
    assert np.allclose(b[0, :, :3].T @ w, 0.0, atol=1e-12) and abs(b[0, :, 3] @ w) > 1e-4
    everything = hedged_portfolio_weights(scores, model, hedge="all", min_assets=5).to_numpy()[0]
    assert np.allclose(b[0].T @ everything, 0.0, atol=1e-12)                  # collinear exposures are not a problem
    with pytest.raises(ValueError, match="no factor or kind of factor 'momentum'"):
        hedged_portfolio_weights(scores, model, hedge=("momentum",))


# ------------------------------------------------------------------------------------------------ what is missing
def test_missing_values_dates_and_stocks(market):
    factors, returns, model = market
    dates = model.dates_
    scores = factors["a"].copy()
    scores.loc[(dates[10], "A03")] = np.nan
    scores.loc[(dates[11], slice(None))] = np.nan
    scores.loc[(dates[12], slice(None))] = 1.0
    members = pd.Series(True, index=scores.index)
    members.loc[(slice(None), ["A05", "A06"])] = False
    weights = hedged_portfolio_weights(scores, model, universe=members)
    assert weights.loc[dates[10], "A03"] == 0.0 and weights.loc[dates[10], "A04"] != 0.0
    assert weights.loc[dates[11]].isna().all() and weights.loc[dates[12]].isna().all()
    assert (weights[["A05", "A06"]].dropna() == 0.0).all().all()
    label = hedged_labels(returns, model, universe=members)
    assert label.loc[(slice(None), ["A05", "A06"])].isna().all() and label.xs(dates[50]).notna().sum() == 58
    assert weights.shape == (len(dates), 60)

    # a stock the model does not cover gets nothing, and a date it does not have gets no portfolio
    hole = world()[2]
    hole._v[20, 7] = np.nan
    assert hedged_portfolio_weights(factors["a"], hole).loc[dates[20], "A07"] == 0.0
    assert np.isnan(hedged_labels(returns, hole).loc[(dates[20], "A07")])
    late = Exposures(dates[100:], hole._assets, hole.factors_, hole._b[100:], hole._f[100:], hole._v[100:])
    assert hedged_portfolio_weights(factors["a"], late).loc[:dates[99]].isna().all().all()
    assert hedged_labels(returns, late).loc[:dates[99]].isna().all()
    hole._f[:50] = np.nan
    assert hedged_portfolio_weights(factors["a"], hole).loc[:dates[49]].isna().all().all()

    plain = factor_portfolio_weights(factors["a"], weighting="rank")
    sized = constant_risk_weights(plain, hole)
    assert sized.loc[:dates[49]].isna().all().all() and sized.loc[dates[50]].notna().all()
    hole._v[60, :30] = np.nan
    assert constant_risk_weights(plain, hole).loc[dates[60]].isna().all()     # half of the portfolio has no forecast
    assert constant_risk_weights(plain, hole, min_coverage=0.2).loc[dates[60]].notna().all()


def test_bad_arguments(market):
    factors, returns, model = market
    for kwargs in ({"horizon": 0}, {"lag": -1}, {"clip": -1.0}, {"standardize": False}):
        with pytest.raises(ValueError):
            hedged_labels(returns, model, **kwargs)
    for kwargs in ({"target_vol": 0.0}, {"max_gross": -1.0}):
        with pytest.raises(ValueError):
            hedged_portfolio_weights(factors["a"], model, **kwargs)
    with pytest.raises(ValueError):
        constant_risk_weights(factor_portfolio_weights(factors["a"]), model, min_coverage=0.0)
    with pytest.raises(ValueError, match="fitted FactorRiskModel"):
        hedged_labels(returns, type("Empty", (), {"factors_": ["market", "beta"]})())
    with pytest.raises(ValueError, match="without duplicate rows"):
        walk_forward_combination(factors, returns, target=pd.concat([returns, returns]))
    with pytest.raises(ValueError, match="no finite value"):
        walk_forward_combination(factors, returns, target=returns * np.nan)


# ------------------------------------------------------------------------------------------------ no look-ahead
def test_the_future_does_not_change_the_past(market):
    factors, returns, model = market
    dates = model.dates_
    cut = 300
    later = returns.index.get_level_values(0) > dates[cut]
    changed_returns, changed_scores = returns.copy(), factors["a"].copy()
    rng = np.random.default_rng(5)
    changed_returns[later] = rng.normal(0, 0.05, later.sum())
    changed_scores[later] = rng.normal(size=later.sum())
    horizon, lag = 5, 1
    one, two = hedged_labels(returns, model, horizon, lag), hedged_labels(changed_returns, model, horizon, lag)
    known = returns.index.get_level_values(0) <= dates[cut - horizon - lag]
    assert np.allclose(one[known], two[known], equal_nan=True)
    first_unknown = returns.index.get_level_values(0) == dates[cut - horizon - lag + 1]
    assert not np.allclose(one[first_unknown], two[first_unknown])
    assert np.allclose(hedged_portfolio_weights(factors["a"], model).iloc[:cut + 1],
                       hedged_portfolio_weights(changed_scores, model).iloc[:cut + 1])
    kw = dict(horizon=horizon, lag=lag, min_train=100, refit_every=10)
    assert np.allclose(walk_forward_combination(factors, returns, target=one, **kw)[~later],
                       walk_forward_combination(factors, changed_returns, target=two, **kw)[~later], equal_nan=True)


def test_target_replaces_the_return_rank_and_nothing_else(market):
    factors, returns, _ = market
    from factorlab.factors.library.equity._wide import cs_rank
    from sklearn.linear_model import LinearRegression

    wide = np.log1p(returns.unstack())
    ahead = wide.rolling(5).sum().shift(-5)
    rank = pd.DataFrame(cs_rank(ahead.to_numpy()), index=ahead.index, columns=ahead.columns).stack(future_stack=True)
    kw = dict(horizon=5, min_train=100, refit_every=20)
    assert np.allclose(walk_forward_combination(factors, returns, **kw),
                       walk_forward_combination(factors, returns, target=rank.sample(frac=1.0, random_state=0), **kw), equal_nan=True)
    closed, weights = walk_forward_combination(factors, returns, target=2.0 * rank, return_weights=True, **kw)
    assert np.allclose(weights, 2.0 * walk_forward_combination(factors, returns, return_weights=True, **kw)[1])
    linear = LinearRegression(fit_intercept=False)
    assert np.allclose(walk_forward_combination(factors, returns, target=rank, ridge=0.0, **kw),
                       walk_forward_combination(factors, returns, target=rank, estimator=linear, **kw), equal_nan=True, atol=1e-6)


# -------------------------------------------------------------------------------------------------- planted effects
def test_the_hedged_label_teaches_more_and_the_ladder_sees_every_step(market):
    factors, returns, model = market
    kw = dict(horizon=5, lag=1, min_train=100, refit_every=10)
    labels = hedged_labels(returns, model, horizon=5, lag=1)
    scores = {"raw": walk_forward_combination(factors, returns, **kw),
              "hedged": walk_forward_combination(factors, returns, target=labels, **kw)}
    registry = TrialRegistry()
    ladder = design_ladder(scores, returns, model, cost_bps=0.0, holding_period=5, lag=1, registry=registry)
    sharpe = ladder.table["net_sharpe"]
    for name in scores:
        assert sharpe[(name, "constant risk")] > sharpe[(name, "rank weights")]
        assert sharpe[(name, "hedged")] > sharpe[(name, "constant risk")]
        assert sharpe[(name, "specific risk")] > sharpe[(name, "hedged")] - 0.3
        assert sharpe[(name, "score size")] > sharpe[(name, "specific risk")] - 0.1    # the planted premium is linear
    vol = ladder.table["ann_vol"]
    assert vol[("raw", "specific risk")] == pytest.approx(0.10, abs=0.02)
    assert list(ladder.table.loc["raw"].index) == list(LADDER_RUNGS)
    steps = ladder.steps
    assert list(steps["kind"].value_counts().reindex(["portfolio", "score", "whole"])) == [10, 6, 1]
    row = steps[(steps["kind"] == "whole")].iloc[0]
    assert row["difference"] == pytest.approx(sharpe[("hedged", "slow trading")] - sharpe[("raw", "rank weights")], rel=0.01)
    assert row["p_value"] < 0.05
    assert len(registry) == 12
    turnover = ladder.table["ann_turnover"].unstack()
    assert (turnover["slow trading"] < 0.5 * turnover["score size"]).all()
    assert len({len(x) for x in ladder.returns.values()}) == 1                # all on the same dates


def test_ladder_arguments(market):
    factors, returns, model = market
    one = design_ladder(factors["a"], returns, model, holding_period=5, start="2020-06-01", end="2021-01-31")
    assert set(one.steps["kind"]) == {"portfolio", "whole"}
    span = one.returns[("a", "hedged")].index
    assert span[0] >= pd.Timestamp("2020-06-01") and span[-1] <= pd.Timestamp("2021-01-31")
    table = design_ladder(factors, returns, model, holding_period=5).table
    assert set(table.index.get_level_values(0)) == {"a", "b"}
    fee = design_ladder(factors["a"], returns, model, holding_period=5, borrow_bps=100.0).table
    free = design_ladder(factors["a"], returns, model, holding_period=5).table
    paid = (free["ann_net"] - fee["ann_net"]) / (free["gross_exposure"] / 2.0)
    assert np.allclose(paid, 0.01, rtol=0.05)                                 # 1% a year on the short side
    with pytest.raises(ValueError):
        design_ladder({}, returns, model)
    with pytest.raises(ValueError):
        design_ladder(factors["a"], returns, model, borrow_bps=-1.0)
    with pytest.raises(ValueError, match="Fewer than 30 dates"):
        design_ladder(factors["a"], returns, model, start="2021-08-01")


def test_with_a_fitted_risk_model():
    factors, returns, _ = world(n_dates=330, n_assets=50, seed=3)
    beta = factors["a"].groupby(level=1).transform("mean")
    panel = pd.DataFrame({"ret": returns, "beta": beta})
    model = FactorRiskModel(style_factors=["beta"], regression_weights="equal", market_vol=None, min_history=60).fit(panel)
    weights = hedged_portfolio_weights(factors["b"], model)
    formed = weights.dropna(how="all")
    assert formed.index[0] == model.first_date()
    for date in (formed.index[0], formed.index[-1]):
        w = formed.loc[date]
        assert np.sqrt(w @ model.covariance(date, w.index) @ w * 252) == pytest.approx(0.10)
        assert np.allclose(model.exposures(date, w.index).T @ w, 0.0, atol=1e-9)
    labels = hedged_labels(returns, model, horizon=5)
    assert labels.groupby(level=0).apply(lambda x: np.sqrt((x ** 2).mean())).dropna().between(0.8, 1.0 + 1e-9).all()
    res = net_portfolio_returns(weights, returns, cost_bps=0.0, lag=1)
    assert res["gross_series"].std() * np.sqrt(252) == pytest.approx(0.10, abs=0.02)


# ----------------------------------------------------------------------------------------- returns of given weights
def test_net_portfolio_returns_agrees_with_net_factor_returns(market):
    factors, returns, _ = market
    rng = np.random.default_rng(0)
    cost = pd.Series(rng.uniform(1.0, 20.0, len(returns)), index=returns.index)
    plain = factor_portfolio_weights(factors["a"], quantiles=5)
    for costs in (12.0, cost):
        a = net_factor_returns(factors["a"], returns, cost_bps=costs, holding_period=5, lag=1)
        b = net_portfolio_returns(plain, returns, cost_bps=costs, holding_period=5, lag=1)
        for key in ("gross_series", "net_series", "turnover_series", "cost_series"):
            pd.testing.assert_series_equal(a[key], b[key])
        assert a["net_sharpe"] == b["net_sharpe"]
    assert b["exposure_series"].dropna().between(0.0, 2.0 + 1e-12).all()


def test_net_portfolio_returns_by_hand():
    dates, names = pd.bdate_range("2024-01-01", periods=4), ["x", "y"]
    r = pd.DataFrame([[0.0, 0.0], [0.10, 0.0], [0.0, -0.10], [0.05, 0.05]], index=dates, columns=names)
    w = pd.DataFrame([[1.0, -1.0], [np.nan, np.nan], [0.5, np.nan], [np.nan, np.nan]], index=dates, columns=names)
    out = net_portfolio_returns(w, r.stack(), cost_bps=0.0, borrow_bps=252.0)
    assert np.allclose(out["gross_series"], [np.nan, 0.10, 0.1 / 1.1, 0.025], equal_nan=True)
    fee = out["gross_series"] - out["net_series"]
    assert np.allclose(fee, [np.nan, 1e-4, 1e-4 / 1.1, 0.0], equal_nan=True)
    assert np.allclose(out["exposure_series"], [np.nan, 2.0, 1.0 + 1.0 / 1.1, 0.5], equal_nan=True)  # what is held, drift included
    with pytest.raises(ValueError, match="not among the dates"):
        net_portfolio_returns(w.set_index(dates + pd.Timedelta(days=60)), r.stack())
    for kwargs in ({"borrow_bps": -1.0}, {"holding_period": 0}, {"lag": -1}, {"delisting_return": -2.0}):
        with pytest.raises(ValueError):
            net_portfolio_returns(w, r.stack(), **kwargs)


def test_trading_part_of_the_way_by_hand():
    dates, names = pd.bdate_range("2024-01-01", periods=4), ["x", "y"]
    r = pd.DataFrame([[0.0, 0.0], [0.10, 0.0], [0.0, 0.0], [0.05, np.nan]], index=dates, columns=names)
    w = pd.DataFrame([[1.0, -1.0], [0.0, -1.0], [0.0, -1.0], [0.0, 0.0]], index=dates, columns=names)
    out = net_portfolio_returns(w, r.stack(future_stack=True), cost_bps=10.0, trade_rate=0.25)
    first = np.array([1.0, -1.0])                                                         # the first book is bought whole
    drifted = first * np.array([1.1, 1.0]) / 1.1
    second = drifted + 0.25 * (np.array([0.0, -1.0]) - drifted)
    third = second + 0.25 * (np.array([0.0, -1.0]) - second)
    assert np.allclose(out["gross_series"], [np.nan, 0.10, 0.0, 0.05 * third[0]], equal_nan=True)
    last = third * np.array([1.05, 1.0]) / (1.0 + 0.05 * third[0])
    turnover = [np.nan, np.abs(second - drifted).sum(), np.abs(third - second).sum(), 0.25 * last[0] + abs(last[1])]
    assert np.allclose(out["turnover_series"], turnover, equal_nan=True)                  # y has no price any more: closed
    assert np.allclose(out["exposure_series"], [np.nan, 2.0, np.abs(second).sum(), np.abs(third).sum()], equal_nan=True)
    assert np.allclose(out["cost_series"], np.asarray(turnover) * 1e-3, equal_nan=True)


def test_trade_rate_of_one_changes_nothing_and_less_trades_less(market):
    factors, returns, _ = market
    plain = factor_portfolio_weights(factors["a"], quantiles=5)
    full = net_portfolio_returns(plain, returns, cost_bps=5.0, lag=1)
    same = net_portfolio_returns(plain, returns, cost_bps=5.0, lag=1, trade_rate=1.0)
    pd.testing.assert_series_equal(full["net_series"], same["net_series"])
    used = [net_portfolio_returns(plain, returns, cost_bps=5.0, lag=1, trade_rate=x)["ann_turnover"] for x in (1.0, 0.3, 0.05)]
    assert used[0] > 2.0 * used[1] > 4.0 * used[2]
    a = net_factor_returns(factors["a"], returns, cost_bps=5.0, lag=1, trade_rate=0.3)
    b = net_portfolio_returns(plain, returns, cost_bps=5.0, lag=1, trade_rate=0.3)
    pd.testing.assert_series_equal(a["net_series"], b["net_series"])
    for bad in (0.0, 1.1, -0.1, np.nan):
        with pytest.raises(ValueError, match="trade_rate"):
            net_portfolio_returns(plain, returns, trade_rate=bad)


# ------------------------------------------------------------------------------------------ what is done to the scores
def test_the_three_ways_to_enter_the_scores(market):
    factors, _, model = market
    raw = factors["a"].copy()
    kw = dict(hedge=None, specific_risk=False, target_vol=None)
    date = model.dates_[80]
    day = raw.xs(date, level="date")
    z = ((day - day.mean()) / day.std(ddof=0)).clip(-3.0, 3.0)
    got = hedged_portfolio_weights(raw, model, transform="zscore", **kw).loc[date]
    assert np.corrcoef(got.reindex(z.index), z)[0, 1] == pytest.approx(1.0)
    got = hedged_portfolio_weights(raw, model, transform="rank", **kw).loc[date]
    assert np.corrcoef(got.reindex(z.index), day.rank())[0, 1] == pytest.approx(1.0)
    # an outlier rules the book only when the scores enter as they are
    wild = raw.copy()
    wild.loc[(date, day.index[0])] = 1e6
    share = {t: hedged_portfolio_weights(wild, model, transform=t, **kw).loc[date].abs().pipe(lambda x: x[day.index[0]] / x.sum())
             for t in ("zscore", "rank", "none")}
    assert share["none"] == pytest.approx(0.5, abs=0.01) and share["rank"] < 0.06
    assert hedged_portfolio_weights(3.0 * raw + 1.0, model, **kw).loc[date].to_numpy() == pytest.approx(
        hedged_portfolio_weights(raw, model, **kw).loc[date].to_numpy())
    with pytest.raises(ValueError, match="transform"):
        hedged_portfolio_weights(raw, model, transform="ranks")


# -------------------------------------------------------------------------------------------------- the factor zoo
def test_factor_zoo_with_hedged_portfolios():
    factors, returns, model = world(n_dates=600, premium=0.03, seed=2)
    kw = dict(holding_bars=5, cost_bps=0.0, borrow_bps=0.0, start="2020-03-02", n_boot=200)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        plain = evaluate_factor_zoo(factors, returns, **kw)
        hedged = evaluate_factor_zoo(factors, returns, risk_model=model, **kw)
    assert hedged.table.loc["a", "net_t"] > plain.table.loc["a", "net_t"] + 1.0
    assert set(hedged.table["weighting"]) == {"hedged"} and hedged.settings["portfolio"] == "hedged"
    assert plain.settings["portfolio"] == "quantiles" and set(plain.table["weighting"]) == {"top-bottom 1/5"}
    weights = hedged_portfolio_weights(factors["a"], model, transform="rank")
    direct = net_portfolio_returns(weights, returns, cost_bps=0.0, holding_period=5, lag=1)
    assert np.allclose(hedged.net_returns["a"], direct["net_series"].reindex(hedged.net_returns.index))
    assert (hedged.net_returns["a"].std() * np.sqrt(252)) == pytest.approx(0.10, abs=0.02)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        slow = [evaluate_factor_zoo(factors, returns, risk_model=m, **{**kw, "holding_bars": 1}, trade_rate=0.1) for m in (None, model)]
    direct = net_portfolio_returns(weights, returns, cost_bps=0.0, lag=1, trade_rate=0.1)
    assert np.allclose(slow[1].net_returns["a"], direct["net_series"].reindex(slow[1].net_returns.index))
    assert (slow[0].table["ann_turnover"] < plain.table["ann_turnover"]).all() and slow[0].settings["trade_rate"] == 0.1


# ---------------------------------------------------------------------------------------------- what may go wrong quietly
def test_a_kind_without_factors_is_refused(market):
    factors, _, model = market
    bare = Exposures(model.dates_, model._assets, model.factors_, model._b, model._f, model._v,
                     groups={"market": [], "industry": [], "style": ["beta"]})
    with pytest.raises(ValueError, match="no factor or kind of factor 'industry'"):
        hedged_portfolio_weights(factors["a"], bare, hedge="industry")
    no_market = Exposures(model.dates_, model._assets, ["size", "beta"], model._b, model._f, model._v,
                          groups={"market": [], "style": ["size", "beta"]})
    with pytest.raises(ValueError, match="'market'"):                         # the default hedge on a model without a market
        hedged_portfolio_weights(factors["a"], no_market)


def test_no_label_and_no_portfolio_before_the_hedge_can_be_measured(market):
    factors, returns, model = market
    b = model._b.copy()
    b[:100, :, 1] = 0.0                                                       # beta still waits for its window
    b[60:100, :10, 1] = 1.0                                                   # and ten stocks of sixty are not enough
    young = Exposures(model.dates_, model._assets, model.factors_, b, model._f, model._v)
    first = model.dates_[100]
    labels = hedged_labels(returns, young, horizon=5)
    weights = hedged_portfolio_weights(factors["a"], young)
    assert labels[labels.index.get_level_values(0) < first].isna().all() and labels.loc[first].notna().all()
    assert weights.loc[: model.dates_[99]].isna().all(axis=None) and weights.loc[first].notna().all()
    assert hedged_labels(returns, young, horizon=5, hedge="market").loc[model.dates_[0]].notna().all()
    # a factor that comes with its kind is left out until it starts, and a group of stocks may have no member
    for hedge in ("all", ("market", "style")):
        assert hedged_portfolio_weights(factors["a"], young, hedge=hedge).loc[model.dates_[0]].notna().all()
    grouped = Exposures(model.dates_, model._assets, model.factors_, b, model._f, model._v,
                        groups={"market": ["market"], "industry": ["beta"]})
    assert hedged_portfolio_weights(factors["a"], grouped, hedge=("market", "beta")).loc[model.dates_[0]].notna().all()


def test_a_flat_portfolio_stays_flat(market):
    factors, returns, model = market
    weights = factor_portfolio_weights(factors["a"], weighting="rank")
    weights.iloc[50:60] = 0.0
    weights.iloc[70:80] = np.nan
    sized = constant_risk_weights(weights, model)
    assert (sized.iloc[50:60] == 0.0).all(axis=None) and sized.iloc[70:80].isna().all(axis=None)
    net = net_portfolio_returns(sized, returns, cost_bps=0.0)["net_series"]
    assert (net.iloc[52:60] == 0.0).all()


def test_event_forecasts_for_another_horizon_raise_a_warning(market):
    factors, returns, model = market
    model = Exposures(model.dates_, model._assets, model.factors_, model._b, model._f, model._v)
    model.event_col, model.horizon = "bars_to_event", 1
    model.event_multipliers = lambda: pd.DataFrame(1.0, index=model.dates_, columns=model._assets)
    with pytest.warns(RuntimeWarning, match="horizon=21"):
        hedged_labels(returns, model, horizon=21)
    with pytest.warns(RuntimeWarning, match="horizon=5"):
        design_ladder({"a": factors["a"]}, returns, model, holding_period=5)
    model.horizon = 21
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hedged_labels(returns, model, horizon=21)


def test_a_universe_too_small_for_the_hedge_is_said(market):
    factors, returns, model = market
    few = factors.index.get_level_values(1).isin([f"A{i:02d}" for i in range(15)])
    with pytest.raises(ValueError, match="never forms"):
        design_ladder({"a": factors["a"][few]}, returns, model)
    small = design_ladder({"a": factors["a"][few]}, returns, model, min_assets=10)
    assert small.table["net_sharpe"].notna().all()
    with pytest.warns(RuntimeWarning, match="never form"):
        result = evaluate_factor_zoo(factors[few], returns, risk_model=model, n_boot=50)
    assert (result.table["coverage"] == 0.0).all()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*never form.*")
        result = evaluate_factor_zoo(factors[few], returns, risk_model=model, n_boot=50, min_assets=10)
    assert (result.table["coverage"] > 0.5).all()


def test_a_score_the_hedge_explains_has_no_portfolio(market):
    factors, returns, model = market
    beta = pd.Series(np.tile(model._b[0, :, 1], len(model.dates_)), index=factors.index)
    with pytest.warns(RuntimeWarning, match="no portfolio on any date"):
        weights = hedged_portfolio_weights(beta, model, transform="none", specific_risk=False)
    assert weights.isna().all(axis=None)                                      # rounding error, not a portfolio
    halves = np.repeat([[1.0, 0.0]], 60, axis=0)
    halves[::2] = halves[::2, ::-1]
    grouped = Exposures(model.dates_, model._assets, ["market", "one"], np.broadcast_to(np.column_stack([np.ones(60), halves[:, 0]]), model._b.shape),
                        model._f, model._v, groups={"market": ["market"], "industry": ["one"]})
    industry = pd.Series(np.tile(halves[:, 0], len(model.dates_)), index=factors.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(ValueError, match="explain the score"):
            design_ladder({"beta": industry}, returns, grouped, hedge=("market", "industry"))


def test_a_book_that_is_no_longer_renewed_does_not_count(market):
    factors, returns, model = market
    ended = Exposures(model.dates_[:250], model._assets, model.factors_, model._b[:250], model._f[:250], model._v[:250])
    with pytest.warns(RuntimeWarning, match="not formed again"):
        ladder = design_ladder({"a": factors["a"]}, returns, ended, holding_period=5, lag=1)
    last = max(x.index[-1] for x in ladder.returns.values())
    assert last == model.dates_[249 + 5 + 1]                                  # formed on 249, held 5 bars from one bar later
    with pytest.warns(RuntimeWarning, match="no hedged portfolio was formed again"):
        result = evaluate_factor_zoo(factors[["a"]], returns, risk_model=ended, n_boot=50, holding_bars=5)
    assert result.table.loc["a", "coverage"] == pytest.approx((249 + 5 + 1 - 1) / len(model.dates_), abs=2.0 / len(model.dates_))
    assert (result.net_returns["a"].loc[model.dates_[256]:] == 0.0).all()


@pytest.mark.parametrize("every, held", [(5, 1), (5, 5), (21, 1), (21, 21)])
def test_a_score_given_once_a_week_or_month_keeps_all_its_days(market, every, held):
    factors, returns, model = market
    sparse = factors["a"].unstack().iloc[::every].stack()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ladder = design_ladder({"a": sparse}, returns, model, holding_period=held, lag=1)
    first = ladder.returns[("a", "hedged")].index[0]
    assert len(ladder.returns[("a", "hedged")]) == len(model.dates_) - list(model.dates_).index(first) >= len(model.dates_) - 25
    ended = Exposures(model.dates_[:250], model._assets, model.factors_, model._b[:250], model._f[:250], model._v[:250])
    with pytest.warns(RuntimeWarning, match="not formed again"):
        cut = design_ladder({"a": sparse}, returns, ended, holding_period=held, lag=1)
    assert cut.returns[("a", "hedged")].index[-1] <= model.dates_[min(250 + every + held + 1, len(model.dates_) - 1)]


def test_the_event_moves_with_the_label():
    """With a lag the label starts later than the model's forecast: an event tomorrow is not in it, one just after is."""
    rng = np.random.default_rng(3)
    n_dates, n_assets, lag, horizon = 420, 50, 1, 5
    dates, names = pd.bdate_range("2020-01-01", periods=n_dates), [f"A{i:02d}" for i in range(n_assets)]
    place = (np.arange(n_dates)[:, None] - 7 * np.arange(n_assets)[None, :]) % 63        # 0 on an event bar
    r = rng.normal(0.0, 0.015, (n_dates, n_assets)) + rng.normal(0.0, 0.01, (n_dates, 1)) + np.where(place == 0, rng.normal(0.0, 0.08, place.shape), 0.0)
    index = pd.MultiIndex.from_product([dates, names], names=["date", "ticker"])
    to_go = np.where(place == 0, 63, 63 - place)
    panel = pd.DataFrame({"ret": r.ravel(), "to_go": to_go.ravel().astype(float), "mkt_cap": 1.0}, index=index)
    model = FactorRiskModel(style_factors=[], industry_col=None, weight_col="mkt_cap", event_col="to_go", horizon=horizon).fit(panel)
    labels = hedged_labels(panel["ret"], model, horizon, lag, hedge="market", standardize=False, clip=None)
    late = (index.get_level_values(0) >= dates[250]) & labels.notna().to_numpy()
    size = {k: float(np.sqrt(np.mean(labels[late & (panel["to_go"] == k).to_numpy()] ** 2))) for k in (1, 3, horizon + lag, 30)}
    assert all(0.75 < x < 1.3 for x in size.values()), size                   # 0.4 and 2.2 on the first and third before


def test_a_target_made_for_a_longer_horizon_is_refused(market):
    factors, returns, model = market
    labels = hedged_labels(returns, model, horizon=21, lag=1)
    assert labels.attrs == {"horizon": 21, "lag": 1}
    with pytest.raises(ValueError, match="cannot know yet"):
        walk_forward_combination(factors, returns, target=labels, horizon=5, lag=1, min_train=60)
    walk_forward_combination(factors, returns, target=labels, horizon=21, lag=1, min_train=60)
    walk_forward_combination(factors, returns, target=labels, horizon=63, min_train=60)       # longer than needed is allowed


def test_labels_on_some_days_only_reach_the_estimator(market):
    from sklearn.linear_model import Ridge

    factors, returns, model = market
    labels = hedged_labels(returns, model, horizon=5, lag=1)
    day = labels.index.get_level_values(0)
    kept = labels.where(model.dates_.get_indexer(day) % 5 == 1)
    score = walk_forward_combination(factors, returns, target=kept, horizon=5, lag=1, min_train=30, estimator=Ridge(), train_step=5)
    assert score.loc[model.dates_[300]].notna().all()


def test_the_same_hedged_trial_is_counted_once(market):
    factors, returns, model = market
    registry = TrialRegistry()
    for quantiles in (5, 10):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            evaluate_factor_zoo(factors[["a"]], returns, risk_model=model, n_boot=50, quantiles=quantiles, registry=registry)
    assert len(registry) == 1


def test_slow_trading_leaves_a_closed_exchange_alone_and_a_gone_stock_behind():
    rng = np.random.default_rng(5)
    dates, names = pd.bdate_range("2020-01-01", periods=300), [f"A{i}" for i in range(10)]
    r = pd.DataFrame(rng.normal(0.0, 0.01, (300, 10)), index=dates, columns=names)
    target = pd.DataFrame(np.tile(np.where(np.arange(10) < 5, 0.2, -0.2), (300, 1)), index=dates, columns=names)
    target.iloc[150:] *= -1.0
    full = net_portfolio_returns(target, r.stack(), cost_bps=10.0, lag=1, trade_rate=0.05)["turnover_series"]
    closed = r.copy()
    closed.iloc[155:290:9, :5] = np.nan                                       # five stocks on an exchange with its own holidays
    closed.iloc[200] = np.nan                                                 # and a day on which nobody trades
    out = net_portfolio_returns(target, closed.stack(future_stack=True), cost_bps=10.0, lag=1, trade_rate=0.05)["turnover_series"]
    assert out.iloc[200] == 0.0 and out.max() < 1.1 * full.max()              # the whole gap was traded on such days before
    assert out.iloc[155] == pytest.approx(full.iloc[155] / 2.0, rel=0.15)     # the other five stocks trade on
    gone = r.copy()
    gone.iloc[153:, 0] = np.nan                                               # held on, while its target has changed sides
    held = net_portfolio_returns(target, gone.stack(future_stack=True), cost_bps=10.0, lag=1, trade_rate=0.05)
    assert held["turnover_series"].iloc[153] == pytest.approx(full.iloc[153] * 0.9 + 0.17, abs=0.03)      # closed once, at what was left
    assert held["exposure_series"].max() < 2.1


def test_the_speed_of_slow_trading_does_not_depend_on_how_often_there_is_a_target(market):
    factors, returns, model = market
    daily = factor_portfolio_weights(factors["a"].unstack().rolling(21).mean().stack(future_stack=True), weighting="rank")
    turnover = [net_portfolio_returns(daily.iloc[::k], returns, cost_bps=5.0, lag=1, trade_rate=0.05)["ann_turnover"] for k in (1, 5, 21)]
    assert max(turnover) < 1.25 * min(turnover), turnover                     # a third and a tenth of it before
    one = net_portfolio_returns(daily.iloc[[100, 101]].mul([1.0, -1.0], axis=0), returns, cost_bps=5.0, trade_rate=0.05)
    assert (one["turnover_series"].iloc[101:150] > 0.0).all()             # the last target is pursued on days without a new one


def test_a_position_that_outlives_its_target_keeps_its_own_cost():
    dates, names = pd.bdate_range("2020-01-01", periods=60), ["dear", "cheap", "other"]
    r = pd.DataFrame(0.0, index=dates, columns=names)
    w = pd.DataFrame([[0.5, -0.5, 0.0]] * 10 + [[0.0, -0.5, 0.5]] * 50, index=dates, columns=names)
    cost = pd.DataFrame({"dear": 50.0, "cheap": 2.0, "other": 2.0}, index=dates)
    cost.iloc[10:, 0] = np.nan                                                # it left the universe: no cost data any more
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = net_portfolio_returns(w, r.stack(), cost_bps=cost.stack(), trade_rate=0.1)
    sold = 0.5 * (1.0 - 0.9 ** 50)
    assert out["cost_series"].sum() == pytest.approx(sold * (50.0 + 2.0) / 1e4, rel=1e-6)
    cost["dear"] = np.nan
    with pytest.warns(RuntimeWarning, match="no cost data"):
        net_portfolio_returns(w, r.stack(), cost_bps=cost.stack(), trade_rate=0.1)


@pytest.mark.parametrize("hedged", [False, True])
def test_a_factor_that_ends_is_not_held_for_ever(market, hedged):
    factors, returns, model = market
    dates = model.dates_
    ended = factors["a"].unstack().iloc[:200].stack()
    ladder = design_ladder({"a": ended}, returns, model, holding_period=5, lag=1)
    assert ladder.returns[("a", "hedged")].index[-1] == dates[199 + 5 + 1]
    table = {}
    for rate, hold in ((1.0, 5), (0.1, 1)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = evaluate_factor_zoo(pd.DataFrame({"a": ended}), returns, risk_model=model if hedged else None, n_boot=50,
                                         holding_bars=hold, trade_rate=rate, borrow_bps=100.0)
        table[rate] = result
        last = 199 + (5 if rate == 1.0 else 10) + 1
        assert (result.net_returns["a"].loc[dates[last + 1]:] == 0.0).all() and result.net_returns["a"].loc[dates[last]] != 0.0


def test_the_slow_quintile_spread_pays_the_borrow_fee_on_what_it_holds_short(market):
    factors, returns, model = market
    kw = dict(n_boot=50, holding_bars=1, trade_rate=0.05, cost_bps=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        free, dear = (evaluate_factor_zoo(factors[["a"]], returns, borrow_bps=b, **kw).net_returns["a"] for b in (0.0, 100.0))
    paid = float((free - dear).iloc[50:].mean() * 252 * 1e4)
    weights = factor_portfolio_weights(factors["a"], lag=1)
    held = net_portfolio_returns(weights, returns, cost_bps=0.0, trade_rate=0.05)["exposure_series"].iloc[50:].mean() / 2.0
    assert held < 0.95 and paid == pytest.approx(100.0 * held, rel=0.05)
