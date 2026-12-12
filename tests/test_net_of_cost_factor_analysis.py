"""Tests for net-of-cost factor evaluation: IC decay, factor portfolio simulation, cost sensitivity."""

import warnings

import numpy as np
import pandas as pd
import pytest

from factorlab.factors.analysis import (
    compute_quantile_returns,
    cost_sensitivity,
    create_factor_tear_sheet,
    factor_portfolio_weights,
    ic_decay,
    net_factor_returns,
    quantile_spread,
)


def _index(n_dates, n_assets):
    dates = pd.bdate_range("2021-01-01", periods=n_dates)
    tickers = [f"S{i:02d}" for i in range(n_assets)]
    return dates, tickers, pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])


def _alpha_panel(n_dates=400, n_assets=40, persistence=0.95, strength=0.001, seed=0):
    """Factor follows an AR(1); the return of bar t+1 loads on the factor value of bar t."""
    rng = np.random.default_rng(seed)
    dates, tickers, idx = _index(n_dates, n_assets)
    alpha = np.zeros((n_dates, n_assets))
    eps = rng.normal(0, 1, (n_dates, n_assets))
    for t in range(1, n_dates):
        alpha[t] = persistence * alpha[t - 1] + eps[t]
    alpha /= alpha.std()
    rets = np.zeros((n_dates, n_assets))
    rets[1:] = strength * alpha[:-1] + rng.normal(0, 0.02, (n_dates - 1, n_assets))
    return pd.Series(alpha.ravel(), index=idx, name="f"), pd.Series(rets.ravel(), index=idx, name="ret")


def test_ic_decay_recovers_a_one_bar_signal():
    rng = np.random.default_rng(1)
    dates, tickers, idx = _index(200, 30)
    f = rng.normal(0, 1, (200, 30))
    rets = np.zeros((200, 30))
    rets[1:] = 0.01 * f[:-1] + rng.normal(0, 0.002, (199, 30))  # information lasts exactly one bar
    dec = ic_decay(pd.Series(f.ravel(), index=idx), pd.Series(rets.ravel(), index=idx), horizons=(1, 2, 5))
    assert list(dec.index) == [1, 2, 5]
    assert dec.loc[1, "marginal_ic"] > 0.9 and dec.loc[1, "mean_ic"] == pytest.approx(dec.loc[1, "marginal_ic"])
    assert abs(dec.loc[2, "marginal_ic"]) < 0.05 and abs(dec.loc[5, "marginal_ic"]) < 0.05
    assert dec.loc[1, "mean_ic"] > dec.loc[2, "mean_ic"] > dec.loc[5, "mean_ic"] > 0.0
    assert dec.loc[5, "n_obs"] == 195
    with pytest.raises(ValueError):
        ic_decay(pd.Series(f.ravel(), index=idx), pd.Series(rets.ravel(), index=idx), horizons=(0,))


def test_portfolio_weights_are_dollar_neutral_with_unit_legs():
    f, _ = _alpha_panel(n_dates=30, n_assets=20)
    for weighting in ("equal", "rank"):
        w = factor_portfolio_weights(f, quantiles=5, weighting=weighting)
        assert w.iloc[0].isna().all()  # the factor is constant on the first date: no portfolio can be formed
        w = w.iloc[1:]
        assert np.allclose(w.sum(axis=1), 0.0, atol=1e-12)
        assert np.allclose(w.clip(lower=0).sum(axis=1), 1.0) and np.allclose(w.clip(upper=0).sum(axis=1), -1.0)
    w_eq = factor_portfolio_weights(f, quantiles=5)
    assert (w_eq.iloc[1:].ne(0).sum(axis=1) == 8).all()  # 4 names long, 4 names short out of 20
    w_lo = factor_portfolio_weights(f, quantiles=5, long_only=True).iloc[1:]
    assert (w_lo >= 0).all().all() and np.allclose(w_lo.sum(axis=1), 1.0)
    w_lag = factor_portfolio_weights(f, quantiles=5, lag=2)
    assert w_lag.iloc[:3].isna().all().all()
    pd.testing.assert_frame_equal(w_lag.iloc[2:].reset_index(drop=True), w_eq.iloc[:-2].reset_index(drop=True))
    # Averaging the last 5 cohorts keeps the legs at unit size and spreads them over more names
    w_h5 = factor_portfolio_weights(f, quantiles=5, holding_period=5).iloc[1:]
    assert np.allclose(w_h5.sum(axis=1), 0.0, atol=1e-12)
    assert (w_h5.abs().sum(axis=1) <= 2.0 + 1e-9).all()  # cohorts can net against each other
    assert w_h5.ne(0).sum(axis=1).iloc[10:].mean() > 8
    # Too few names to form quantiles on a date: no portfolio on that date
    sparse = f.copy()
    d5 = sparse.index.get_level_values(0).unique()[5]
    on_d5 = sparse.index.get_level_values(0) == d5
    sparse[on_d5 & (sparse.index.get_level_values(1) > "S02")] = np.nan
    assert factor_portfolio_weights(sparse, quantiles=5).loc[d5].isna().all()
    with pytest.raises(ValueError):
        factor_portfolio_weights(f, weighting="value")


def test_gross_return_equals_the_quantile_spread():
    f, r = _alpha_panel()
    res = net_factor_returns(f, r, cost_bps=0.0)
    fwd1 = r.unstack().shift(-1).stack(future_stack=True)
    spread = quantile_spread(compute_quantile_returns(f, fwd1))["spread_series"]
    gross_at_formation = res["gross_series"].shift(-1).reindex(spread.index)
    assert np.allclose(gross_at_formation, spread, atol=1e-12)
    assert np.allclose(res["net_series"].dropna(), res["gross_series"].dropna())  # zero cost
    assert res["mean_gross"] > 0 and res["gross_t_stat"] > 3


def test_turnover_and_cost_are_exact_for_a_flipping_factor():
    dates, tickers, idx = _index(12, 4)
    sign = np.where(np.arange(12) % 2 == 0, 1.0, -1.0)
    f = pd.Series((sign[:, None] * np.array([1.0, 2.0, 3.0, 4.0])[None, :]).ravel(), index=idx)
    r = pd.Series(0.0, index=idx)  # no drift, so turnover is exactly the change in targets
    res = net_factor_returns(f, r, quantiles=2, cost_bps=25.0)
    to = res["turnover_series"]
    assert np.isnan(to.iloc[0])  # the initial build is neither counted nor charged
    assert np.allclose(to.iloc[1:], 4.0)  # both legs fully reversed: 2 names x |2 * 0.5| per leg
    assert np.allclose(res["cost_series"].iloc[1:], 4.0 * 25e-4)
    assert np.isclose(res["net_series"].iloc[1], 0.0)  # first return period follows the uncharged build
    assert np.allclose(res["net_series"].iloc[2:], -4.0 * 25e-4)
    assert res["mean_turnover"] == pytest.approx(4.0)


def test_static_factor_trades_only_to_offset_drift():
    dates, tickers, idx = _index(60, 10)
    f = pd.Series(np.tile(np.arange(10.0), 60), index=idx)
    flat = net_factor_returns(f, pd.Series(0.0, index=idx), quantiles=5, cost_bps=10.0)
    assert np.allclose(flat["turnover_series"].iloc[1:], 0.0)
    rng = np.random.default_rng(3)
    moving = net_factor_returns(f, pd.Series(rng.normal(0, 0.02, len(idx)), index=idx), quantiles=5, cost_bps=10.0)
    drift_to = moving["turnover_series"].iloc[1:]
    assert (drift_to > 0).all() and drift_to.mean() < 0.1  # small rebalancing trades back to equal weight


def test_breakeven_cost_sets_the_average_net_return_to_zero():
    f, r = _alpha_panel()
    base = net_factor_returns(f, r, cost_bps=10.0)
    assert base["mean_net"] < base["mean_gross"]
    assert base["cost_drag_ann"] == pytest.approx(base["mean_turnover"] * 10e-4 * 252, rel=0.02)
    at_be = net_factor_returns(f, r, cost_bps=base["breakeven_cost_bps"])
    assert abs(at_be["mean_net"]) < 0.02 * base["mean_gross"]


def test_longer_holding_periods_trade_less():
    f, r = _alpha_panel()
    to = {h: net_factor_returns(f, r, holding_period=h)["mean_turnover"] for h in (1, 5, 21)}
    assert to[21] < to[5] < to[1]
    assert to[5] < 0.6 * to[1]
    with pytest.raises(ValueError):
        net_factor_returns(f, r, holding_period=0)


def test_cost_sensitivity_shows_the_cost_and_holding_period_trade_off():
    f, r = _alpha_panel()
    cs = cost_sensitivity(f, r, cost_grid_bps=(0, 10, 50), holding_periods=(1, 5, 21))
    net = cs["ann_net_return"]
    assert net.shape == (3, 3) and list(net.index) == [1, 5, 21] and list(net.columns) == [0.0, 10.0, 50.0]
    assert (net.diff(axis=1).iloc[:, 1:] < 0).all().all()  # more cost, less return
    assert net.loc[1, 0.0] == pytest.approx(cs["ann_gross_return"].loc[1])
    # A fast rebalance wins before costs and loses after high costs
    assert net.loc[1, 0.0] > net.loc[21, 0.0] and net.loc[1, 50.0] < net.loc[21, 50.0]
    assert cs["breakeven_cost_bps"].loc[21] > cs["breakeven_cost_bps"].loc[1]
    single = net_factor_returns(f, r, cost_bps=10.0, holding_period=5)
    assert net.loc[5, 10.0] == pytest.approx(single["ann_net"])
    assert cs["net_sharpe"].loc[5, 10.0] == pytest.approx(single["net_sharpe"])


def test_per_asset_costs_and_missing_cost_warning():
    f, r = _alpha_panel(n_dates=120, n_assets=20)
    uniform = net_factor_returns(f, r, cost_bps=10.0)
    as_panel = net_factor_returns(f, r, cost_bps=pd.Series(10.0, index=f.index))
    assert np.allclose(uniform["net_series"].dropna(), as_panel["net_series"].dropna())
    expensive = pd.Series(10.0, index=f.index)
    expensive[expensive.index.get_level_values(1) < "S10"] = 100.0
    assert net_factor_returns(f, r, cost_bps=expensive)["mean_net"] < uniform["mean_net"]
    holes = pd.Series(10.0, index=f.index)
    holes.iloc[::7] = np.nan
    with pytest.warns(RuntimeWarning, match="no cost data"):
        patched = net_factor_returns(f, r, cost_bps=holes)
    assert np.allclose(patched["net_series"].dropna(), uniform["net_series"].dropna())
    # Cost data that stops when an asset leaves the portfolio must not make the exit trade free
    held_only = pd.Series(10.0, index=f.index).where(factor_portfolio_weights(f).stack(future_stack=True).reindex(f.index) != 0.0)
    with pytest.warns(RuntimeWarning, match="no cost data"):
        exits = net_factor_returns(f, r, cost_bps=held_only)
    assert np.allclose(exits["net_series"].dropna(), uniform["net_series"].dropna())
    with pytest.raises(ValueError, match="no finite value"):
        net_factor_returns(f, r, cost_bps=pd.Series(np.nan, index=f.index))
    with pytest.raises(ValueError):
        net_factor_returns(f, r, cost_bps=-1.0)


def test_lag_delays_trading_by_one_bar():
    f, r = _alpha_panel()
    lagged = net_factor_returns(f, r, cost_bps=5.0, lag=1)
    manual = net_factor_returns(f.groupby(level=1).shift(1), r, cost_bps=5.0, lag=0)
    assert np.allclose(lagged["net_series"].dropna(), manual["net_series"].dropna())
    assert lagged["mean_gross"] < net_factor_returns(f, r, cost_bps=5.0)["mean_gross"]


def test_delisting_return_is_applied_once_on_the_first_missing_bar():
    dates, tickers, idx = _index(20, 4)
    f = pd.Series(np.tile([1.0, 2.0, 3.0, 4.0], 20), index=idx)  # long S02 and S03, short S00 and S01
    r = pd.Series(0.0, index=idx)
    gone = (r.index.get_level_values(1) == "S03") & (r.index.get_level_values(0) >= dates[10])
    r[gone] = np.nan
    frozen = net_factor_returns(f, r, quantiles=2, cost_bps=0.0)
    assert np.allclose(frozen["gross_series"].dropna(), 0.0)
    hit = net_factor_returns(f, r, quantiles=2, cost_bps=0.0, delisting_return=-1.0)
    g = hit["gross_series"]
    assert g.loc[dates[10]] == pytest.approx(-0.5)  # S03 is half of the long leg
    assert np.allclose(g.drop(dates[10]).dropna(), 0.0)  # applied once, not on every missing bar
    with pytest.raises(ValueError):
        net_factor_returns(f, r, delisting_return=-2.0)


def test_net_results_do_not_depend_on_future_data():
    f, r = _alpha_panel(n_dates=200, n_assets=25, seed=4)
    dates = f.index.get_level_values(0).unique()
    cut = dates[140]
    f2, r2 = f.copy(), r.copy()
    late = f2.index.get_level_values(0) > cut
    f2[late] = -f2[late] * 3.0
    r2[late] = r2[late] + 0.05
    a = net_factor_returns(f, r, cost_bps=10.0, holding_period=5)
    b = net_factor_returns(f2, r2, cost_bps=10.0, holding_period=5)
    for key in ("gross_series", "net_series", "turnover_series"):
        pd.testing.assert_series_equal(a[key].loc[:cut], b[key].loc[:cut])


def test_tear_sheet_adds_net_of_cost_sections_only_when_asked():
    f, r = _alpha_panel(n_dates=150, n_assets=20)
    fwd1 = r.unstack().shift(-1).stack(future_stack=True)
    plain = create_factor_tear_sheet(f, fwd1)
    assert "net_spread_stats" not in plain and "ic_decay" not in plain
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        full = create_factor_tear_sheet(f, fwd1, returns=r, cost_bps=10.0, holding_period=5, decay_horizons=(1, 5))
    assert list(full["ic_decay"].index) == [1, 5]
    assert full["net_spread_stats"]["breakeven_cost_bps"] > 0
    assert set(plain).issubset(set(full))
    decay_only = create_factor_tear_sheet(f, fwd1, returns=r)
    assert "ic_decay" in decay_only and "net_spread_stats" not in decay_only
