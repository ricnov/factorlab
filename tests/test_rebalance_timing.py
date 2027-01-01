"""
Tests of `factorlab.research.rebalance_timing`: schedules, tranche portfolios, the timing luck table and
the sweep over offsets.
"""

import numpy as np
import pandas as pd
import pytest

from factorlab.research.rebalance_timing import (
    rebalance_schedules,
    timing_luck,
    timing_luck_sweep,
    tranche_returns,
)


def _asset_returns(n_days=1300, n_assets=30, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2015-01-01", periods=n_days)
    return pd.DataFrame(rng.normal(0.0003, 0.02, (n_days, n_assets)), index=index)


def _strategy(returns, period, offset, lookback=20, k=5):
    """Equal weights in the `k` assets with the highest trailing return, chosen every `period` bars."""
    signal = returns.rolling(lookback).sum().shift(1)            # known before the bar it is used on
    dates = returns.index[lookback + offset::period]
    weights = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    rank = signal.loc[dates].rank(axis=1, ascending=False, method="first")
    weights.loc[dates] = (rank <= k).astype(float) / k
    weights = weights.ffill()
    return (weights * returns).sum(axis=1).where(weights.notna().all(axis=1))


def _by_offset(period=20, **kwargs):
    returns = _asset_returns(**kwargs)
    return pd.DataFrame({o: _strategy(returns, period, o) for o in range(period)})


# ---------------------------------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------------------------------
def test_schedules_are_evenly_spaced_and_cover_every_offset_once():
    schedules = rebalance_schedules(20, 5)
    assert schedules[0] == (0, 4, 8, 12, 16)
    assert schedules[1] == (1, 5, 9, 13, 17)
    assert len(schedules) == 4
    assert sorted(o for s in schedules for o in s) == list(range(20))
    assert rebalance_schedules(20, 1) == [(o,) for o in range(20)]
    assert rebalance_schedules(20, 20) == [tuple(range(20))]


@pytest.mark.parametrize("period, n_tranches", [(20, 3), (20, 0), (0, 1), (5, 10)])
def test_schedules_refuse_a_number_of_tranches_that_does_not_divide_the_period(period, n_tranches):
    with pytest.raises(ValueError):
        rebalance_schedules(period, n_tranches)


# ---------------------------------------------------------------------------------------------------
# Tranche portfolios
# ---------------------------------------------------------------------------------------------------
def test_tranche_portfolio_is_the_average_of_the_wealth_paths():
    index = pd.bdate_range("2020-01-01", periods=4)
    mat = pd.DataFrame({"a": [0.10, 0.00, -0.05, 0.02], "b": [0.00, 0.20, 0.05, -0.10]}, index=index)
    out = tranche_returns(mat)
    wealth = ((1.0 + mat["a"]).cumprod() + (1.0 + mat["b"]).cumprod()) / 2.0
    assert np.allclose((1.0 + out).cumprod(), wealth)
    assert out.iloc[0] == pytest.approx(0.05)
    # no capital moves between the parts: after the first bar the part that gained weighs more
    assert out.iloc[1] == pytest.approx((1.10 * 0.00 + 1.00 * 0.20) / 2.10)
    assert np.allclose(tranche_returns(mat, ["b"]), mat["b"])


def test_tranche_portfolio_uses_only_dates_on_which_every_schedule_has_a_return():
    index = pd.bdate_range("2020-01-01", periods=5)
    mat = pd.DataFrame({0: [np.nan, 0.01, 0.02, np.inf, 0.01], 1: [0.03, 0.01, -0.02, 0.01, 0.00]}, index=index)
    out = tranche_returns(mat)
    assert list(out.index) == [index[1], index[2], index[4]]


def test_tranche_portfolio_refuses_bad_input():
    index = pd.bdate_range("2020-01-01", periods=3)
    mat = pd.DataFrame({0: [0.01, 0.02, 0.01], 1: [0.03, 0.01, -0.02]}, index=index)
    with pytest.raises(KeyError):
        tranche_returns(mat, [0, 7])
    with pytest.raises(KeyError):
        tranche_returns(mat, [])
    with pytest.raises(TypeError):
        tranche_returns(mat[0])
    with pytest.raises(ValueError, match="-100%"):
        tranche_returns(mat.assign(**{"2": [0.0, -1.0, 0.0]}))
    with pytest.raises(ValueError, match="duplicate"):
        tranche_returns(pd.concat([mat[[0]], mat[[0]]], axis=1))
    with pytest.raises(ValueError, match="Fewer than two"):
        tranche_returns(mat.iloc[:1])


# ---------------------------------------------------------------------------------------------------
# The luck table
# ---------------------------------------------------------------------------------------------------
def test_identical_schedules_have_no_luck():
    r = _strategy(_asset_returns(), 20, 0).dropna()
    mat = pd.DataFrame({o: r for o in range(4)})
    res = timing_luck(mat)
    luck = res["luck"]
    assert luck["sharpe_range"] == pytest.approx(0.0, abs=1e-12)
    assert luck["tracking_error"] == pytest.approx(0.0, abs=1e-12)
    assert luck["wealth_ratio"] == pytest.approx(1.0)
    assert luck["luck_to_noise"] == pytest.approx(0.0, abs=1e-12)
    assert luck["sharpe_std_error"] > 0.0
    assert np.allclose(res["by_offset"]["sharpe"], res["by_offset"]["sharpe"].iloc[0])


def test_luck_table_on_a_strategy_whose_schedules_differ():
    mat = _by_offset(20)
    res = timing_luck(mat)
    by_offset, by_tranches, luck = res["by_offset"], res["by_tranches"], res["luck"]

    assert list(by_offset.index) == list(range(20)) + ["all offsets"]
    assert list(by_tranches.index) == [1, 2, 4, 5, 10, 20]
    assert list(by_tranches["n_schedules"]) == [20, 10, 5, 4, 2, 1]
    assert luck["n_offsets"] == 20

    # the row of one tranche is the summary of the single schedules
    single = by_offset.drop(index="all offsets")
    assert by_tranches.loc[1, "sharpe_range"] == pytest.approx(single["sharpe"].max() - single["sharpe"].min())
    assert luck["sharpe_range"] == pytest.approx(by_tranches.loc[1, "sharpe_range"])
    assert luck["sharpe_std"] == pytest.approx(single["sharpe"].std(ddof=1))
    assert luck["luck_to_noise"] == pytest.approx(luck["sharpe_std"] / luck["sharpe_std_error"])
    assert luck["sharpe_range"] > 0.1                       # twenty calendars of one rule do differ

    # all offsets in one portfolio: one schedule, nothing left to be lucky about
    last = by_tranches.loc[20]
    assert last["sharpe_range"] == 0.0 and last["sharpe_std"] == 0.0 and last["ann_return_std"] == 0.0
    assert last["tracking_error"] == pytest.approx(0.0, abs=1e-12)
    assert last["wealth_ratio"] == pytest.approx(1.0)
    assert last["sharpe_mean"] == pytest.approx(by_offset.loc["all offsets", "sharpe"])

    # more tranches, less distance from the portfolio of all schedules
    te = by_tranches["tracking_error"]
    assert (np.diff(te.to_numpy()) < 0.0).all()
    assert by_tranches["sharpe_range"].iloc[0] > by_tranches["sharpe_range"].iloc[2] > 0.0

    # the returns come back cleaned, with the portfolio of all schedules
    out = res["returns"]
    assert not out.isna().any().any()
    assert np.allclose(out["all offsets"], tranche_returns(mat))
    assert by_offset.loc["all offsets", "tracking_error"] == 0.0
    assert by_offset.loc[3, "tracking_error"] == pytest.approx(
        float((out[3] - out["all offsets"]).std(ddof=1) * np.sqrt(252)))


def test_luck_table_statistics_of_one_schedule():
    mat = _by_offset(5, n_days=700)
    res = timing_luck(mat, ann_factor=252)
    r = res["returns"][2]
    row = res["by_offset"].loc[2]
    wealth = (1.0 + r).cumprod()
    assert row["final_wealth"] == pytest.approx(wealth.iloc[-1])
    assert row["ann_return"] == pytest.approx(wealth.iloc[-1] ** (252 / len(r)) - 1.0)
    assert row["volatility"] == pytest.approx(r.std(ddof=1) * np.sqrt(252))
    assert row["sharpe"] == pytest.approx(r.mean() * 252 / (r.std(ddof=1) * np.sqrt(252)))
    assert row["max_drawdown"] == pytest.approx((wealth / wealth.cummax() - 1.0).min())
    assert row["max_drawdown"] < 0.0


def test_luck_table_takes_a_choice_of_tranches_and_refuses_one_that_does_not_divide():
    mat = _by_offset(10, n_days=500)
    res = timing_luck(mat, tranches=[5, 1, 5])
    assert list(res["by_tranches"].index) == [1, 5]
    with pytest.raises(ValueError, match="must divide"):
        timing_luck(mat, tranches=[3])
    with pytest.raises(ValueError, match="ann_factor"):
        timing_luck(mat, ann_factor=0)


def test_one_schedule_alone_gives_a_table_without_luck():
    r = _strategy(_asset_returns(n_days=400), 20, 0)
    res = timing_luck(r.to_frame(0))
    assert res["luck"]["sharpe_std"] == 0.0
    assert res["luck"]["sharpe_range"] == 0.0
    assert list(res["by_tranches"].index) == [1]


# ---------------------------------------------------------------------------------------------------
# The sweep
# ---------------------------------------------------------------------------------------------------
def test_sweep_runs_every_offset_and_gives_the_same_table():
    returns = _asset_returns(n_days=600)
    calls = []

    def run(offset):
        calls.append(offset)
        return _strategy(returns, 10, offset)

    res = timing_luck_sweep(run, 10)
    assert calls == list(range(10))
    direct = timing_luck(pd.DataFrame({o: _strategy(returns, 10, o) for o in range(10)}))
    pd.testing.assert_frame_equal(res["by_offset"], direct["by_offset"])
    pd.testing.assert_frame_equal(res["by_tranches"], direct["by_tranches"])


def test_sweep_on_a_subset_of_offsets_and_a_start_date():
    returns = _asset_returns(n_days=600)
    start = returns.index[100]
    res = timing_luck_sweep(lambda o: _strategy(returns, 20, o), 20, offsets=range(0, 20, 4), start=start,
                            tranches=[1, 5])
    assert list(res["by_offset"].index) == [0, 4, 8, 12, 16, "all offsets"]
    assert res["returns"].index[0] == start
    assert list(res["by_tranches"]["n_schedules"]) == [5, 1]


def test_sweep_refuses_offsets_that_are_not_evenly_spaced_and_results_that_are_not_series():
    returns = _asset_returns(n_days=300)
    run = lambda o: _strategy(returns, 20, o)          # noqa: E731
    with pytest.raises(ValueError, match="evenly spaced"):
        timing_luck_sweep(run, 20, offsets=[0, 1, 10])
    with pytest.raises(ValueError, match="distinct integers"):
        timing_luck_sweep(run, 20, offsets=[0, 20])
    with pytest.raises(ValueError, match="distinct integers"):
        timing_luck_sweep(run, 20, offsets=[3, 3])
    with pytest.raises(TypeError, match="pandas Series"):
        timing_luck_sweep(lambda o: run(o).to_numpy(), 20)
    with pytest.raises(ValueError):
        timing_luck_sweep(run, 0)
