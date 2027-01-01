"""
Tests of `factorlab.research.rebalance_timing`: schedules, tranche portfolios, the timing luck table and
the sweep over offsets.
"""

import numpy as np
import pandas as pd
import pytest

from factorlab.research.sharpe_statistics import sharpe_moments, sharpe_variance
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


@pytest.mark.parametrize("period, n_tranches", [(20, 3), (20, 0), (0, 1), (5, 10), (20.9, 2), (20, 2.9), ("x", 1)])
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
    # a date that appears twice would be compounded twice
    with pytest.raises(ValueError, match="repeated dates"):
        tranche_returns(pd.concat([mat, mat.iloc[[1]]]))
    # a schedule named twice would weigh double
    with pytest.raises(ValueError, match="more than once"):
        tranche_returns(mat, [0, 0, 1])


def test_tranche_portfolio_takes_one_label_as_one_schedule():
    index = pd.bdate_range("2020-01-01", periods=3)
    mat = pd.DataFrame({"ab": [0.01, 0.02, 0.01], "a": [0.03, 0.01, -0.02], "b": [0.0, 0.01, 0.02]}, index=index)
    assert np.allclose(tranche_returns(mat, "ab"), mat["ab"])          # not the schedules "a" and "b"
    assert np.allclose(tranche_returns(mat.rename(columns={"ab": 7}), 7), mat["ab"])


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
    path = np.concatenate([[1.0], wealth.to_numpy()])           # the capital before the first bar counts as a peak
    assert row["max_drawdown"] == pytest.approx((path / np.maximum.accumulate(path) - 1.0).min())
    assert row["max_drawdown"] < 0.0


def test_a_loss_from_the_first_bar_is_a_drawdown():
    index = pd.bdate_range("2021-01-01", periods=6)
    mat = pd.DataFrame({0: [-0.10, -0.05, 0.02, 0.01, 0.03, 0.01], 1: [-0.08, -0.06, 0.03, 0.00, 0.02, 0.02]}, index=index)
    res = timing_luck(mat)
    assert res["by_offset"].loc[0, "max_drawdown"] == pytest.approx(0.90 * 0.95 - 1.0)
    assert res["by_offset"].loc[1, "max_drawdown"] == pytest.approx(0.92 * 0.94 - 1.0)


def _own_stats(r, ann):
    path = np.concatenate([[1.0], np.cumprod(1.0 + r.to_numpy())])
    return {
        "ann_return": path[-1] ** (ann / len(r)) - 1.0,
        "sharpe": r.mean() / r.std(ddof=1) * np.sqrt(ann),
        "final_wealth": path[-1],
    }


def test_every_column_of_the_tables_against_an_independent_computation():
    ann = 52.0
    mat = _by_offset(12, n_days=700, seed=3).dropna()
    res = timing_luck(mat, ann_factor=ann)
    by_offset, by_tranches, luck = res["by_offset"], res["by_tranches"], res["luck"]
    everything = tranche_returns(mat)

    # one row of the tranche table, strictly between one tranche and the period: 3 tranches, 4 schedules
    schedules = rebalance_schedules(12, 3)
    assert schedules[1] == (1, 5, 9)                      # evenly spaced, not neighbours
    stats = pd.DataFrame([_own_stats(tranche_returns(mat, list(sch)), ann) for sch in schedules])
    te = [float((tranche_returns(mat, list(sch)) - everything).std(ddof=1) * np.sqrt(ann)) for sch in schedules]
    row = by_tranches.loc[3]
    assert row["n_schedules"] == 4 and row["n_possible"] == 4
    expected = {
        "ann_return_mean": stats["ann_return"].mean(), "ann_return_min": stats["ann_return"].min(),
        "ann_return_max": stats["ann_return"].max(),
        "ann_return_range": stats["ann_return"].max() - stats["ann_return"].min(),
        "ann_return_std": stats["ann_return"].std(ddof=1),
        "sharpe_mean": stats["sharpe"].mean(), "sharpe_min": stats["sharpe"].min(), "sharpe_max": stats["sharpe"].max(),
        "sharpe_range": stats["sharpe"].max() - stats["sharpe"].min(), "sharpe_std": stats["sharpe"].std(ddof=1),
        "wealth_ratio": stats["final_wealth"].max() / stats["final_wealth"].min(),
        "tracking_error": float(np.mean(te)),
    }
    for key, value in expected.items():
        assert row[key] == pytest.approx(value, rel=1e-9), key
    assert row["sharpe_min"] < row["sharpe_mean"] < row["sharpe_max"] and row["wealth_ratio"] > 1.0

    # the luck of single schedules, from the per-offset statistics
    single = pd.DataFrame({o: _own_stats(mat[o], ann) for o in mat.columns}).T
    assert luck["n_offsets"] == 12 and luck["period"] == 12
    assert luck["sharpe_range"] == pytest.approx(single["sharpe"].max() - single["sharpe"].min())
    assert luck["sharpe_std"] == pytest.approx(single["sharpe"].std(ddof=1))
    assert luck["ann_return_range"] == pytest.approx(single["ann_return"].max() - single["ann_return"].min())
    assert luck["ann_return_std"] == pytest.approx(single["ann_return"].std(ddof=1))
    assert luck["wealth_ratio"] == pytest.approx(single["final_wealth"].max() / single["final_wealth"].min())
    assert luck["wealth_ratio"] > 1.0
    assert luck["tracking_error"] == pytest.approx(
        np.mean([float((mat[o] - everything).std(ddof=1) * np.sqrt(ann)) for o in mat.columns]))
    assert by_offset.loc[5, "volatility"] == pytest.approx(mat[5].std(ddof=1) * np.sqrt(ann))

    # the standard error is that of the portfolio of all schedules, with its higher moments, in annual units
    m = sharpe_moments(everything)
    se = np.sqrt(sharpe_variance(m["sharpe"], m["n_obs"], m["skew"], m["kurtosis"], m["autocorr"]) * ann)
    assert luck["sharpe_std_error"] == pytest.approx(se, rel=1e-9)
    per_bar = everything.mean() / everything.std(ddof=1)
    anchor = np.sqrt((1.0 + per_bar ** 2 / 2.0) / len(everything) * ann)      # near-normal returns: close to this
    assert luck["sharpe_std_error"] == pytest.approx(anchor, rel=0.25)
    first = sharpe_moments(mat[0])
    assert luck["sharpe_std_error"] != pytest.approx(
        np.sqrt(sharpe_variance(first["sharpe"], first["n_obs"], first["skew"], first["kurtosis"], first["autocorr"]) * ann), rel=1e-6)
    assert luck["luck_to_noise"] == pytest.approx(single["sharpe"].std(ddof=1) / se, rel=1e-9)

    # the order of the rows does not matter
    shuffled = timing_luck(mat.sample(frac=1.0, random_state=1), ann_factor=ann)
    pd.testing.assert_frame_equal(shuffled["by_tranches"], by_tranches)


def test_luck_table_takes_a_choice_of_tranches_and_refuses_one_that_does_not_divide():
    mat = _by_offset(10, n_days=500)
    res = timing_luck(mat, tranches=[5, 1, 5])
    assert list(res["by_tranches"].index) == [1, 5]
    with pytest.raises(ValueError, match="must divide"):
        timing_luck(mat, tranches=[3])
    with pytest.raises(ValueError, match="ann_factor"):
        timing_luck(mat, ann_factor=0)
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="ann_factor"):
            timing_luck(mat, ann_factor=bad)
    with pytest.raises(ValueError, match="whole number"):
        timing_luck(mat, tranches=[2.9])


def test_luck_table_refuses_input_it_would_misread():
    mat = _by_offset(4, n_days=300).dropna()
    res = timing_luck(mat)
    # the frame it returns has the portfolio column: given back, that column would count as a fifth schedule
    with pytest.raises(ValueError, match="all offsets"):
        timing_luck(res["returns"])
    assert timing_luck(res["returns"].drop(columns="all offsets"))["luck"]["n_offsets"] == 4
    # integer offsets out of order would build other tranches
    with pytest.raises(ValueError, match="ascending"):
        timing_luck(mat[[0, 2, 1, 3]])
    # a schedule that never moves has no Sharpe ratio: it is named, not left out of the spread
    flat = mat.copy()
    flat[2] = 0.0
    with pytest.raises(ValueError, match=r"do not vary.*\[2\]"):
        timing_luck(flat)
    constant = mat.copy()
    constant[1] = 0.001                                   # its standard deviation is rounding noise, not zero
    with pytest.raises(ValueError, match="do not vary"):
        timing_luck(constant)
    with pytest.raises(ValueError, match="at least 4"):
        timing_luck(mat.iloc[:3])
    with pytest.raises(ValueError, match="multiple"):
        timing_luck(mat, period=6)


def test_one_schedule_alone_gives_a_table_without_luck():
    r = _strategy(_asset_returns(n_days=400), 20, 0)
    res = timing_luck(r.to_frame(0))
    assert res["luck"]["sharpe_std"] == 0.0
    assert res["luck"]["sharpe_range"] == 0.0
    assert list(res["by_tranches"].index) == [1]
    # one offset of a strategy with twenty: nothing is known about the luck, which is not the same as none
    one_of_many = timing_luck(r.to_frame(0), period=20)
    assert np.isnan(one_of_many["luck"]["sharpe_std"]) and np.isnan(one_of_many["luck"]["luck_to_noise"])
    assert np.isnan(one_of_many["luck"]["tracking_error"]) and np.isnan(one_of_many["luck"]["wealth_ratio"])
    assert one_of_many["by_tranches"].loc[1, "n_possible"] == 20
    assert np.isnan(one_of_many["by_tranches"].loc[1, "sharpe_range"])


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
    table = res["by_tranches"]
    assert list(table["n_schedules"]) == [5, 1] and list(table["n_possible"]) == [20, 4]
    assert res["luck"]["n_offsets"] == 5 and res["luck"]["period"] == 20
    # five tranches of a 20-bar strategy have four schedules and one was run: the spread is unknown, not zero
    for key in ("sharpe_range", "sharpe_std", "ann_return_range", "ann_return_std", "wealth_ratio", "tracking_error"):
        assert np.isnan(table.loc[5, key]), key
        assert table.loc[1, key] > 0.0, key
    assert np.isfinite(table.loc[5, "sharpe_mean"])
    # on all twenty offsets the same row has a spread
    full = timing_luck_sweep(lambda o: _strategy(returns, 20, o), 20, start=start, tranches=[5])
    assert full["by_tranches"].loc[5, "n_schedules"] == 4 and full["by_tranches"].loc[5, "sharpe_range"] > 0.0
    alone = timing_luck_sweep(lambda o: _strategy(returns, 20, o), 20, offsets=[7], start=start)
    assert np.isnan(alone["luck"]["sharpe_std"]) and np.isnan(alone["luck"]["tracking_error"])


def test_sweep_reads_a_start_date_in_the_timezone_of_the_returns():
    returns = _asset_returns(n_days=300)
    aware = returns.copy()
    aware.index = aware.index.tz_localize("UTC")
    start = returns.index[80]
    res = timing_luck_sweep(lambda o: _strategy(aware, 5, o), 5, start=start)
    assert res["returns"].index[0] == start.tz_localize("UTC")
    plain = timing_luck_sweep(lambda o: _strategy(returns, 5, o), 5, start=start)
    assert np.allclose(res["by_offset"].to_numpy(), plain["by_offset"].to_numpy())
    with pytest.raises(ValueError, match="timezone"):
        timing_luck_sweep(lambda o: _strategy(returns, 5, o), 5, start=start.tz_localize("UTC"))


def test_sweep_refuses_offsets_that_are_not_evenly_spaced_and_results_that_are_not_series():
    returns = _asset_returns(n_days=300)
    run = lambda o: _strategy(returns, 20, o)          # noqa: E731
    with pytest.raises(ValueError, match="evenly spaced"):
        timing_luck_sweep(run, 20, offsets=[0, 1, 10])
    with pytest.raises(ValueError, match="evenly spaced"):
        timing_luck_sweep(run, 20, offsets=[0, 5, 10])          # the gap across the end of the period is 10
    with pytest.raises(ValueError, match="whole number"):
        timing_luck_sweep(run, 20, offsets=[0.9, 10.9])
    with pytest.raises(ValueError, match=r"run\(0\) returned repeated dates"):
        timing_luck_sweep(lambda o: pd.concat([run(o), run(o).iloc[-3:]]), 20)
    with pytest.raises(ValueError, match="distinct integers"):
        timing_luck_sweep(run, 20, offsets=[0, 20])
    with pytest.raises(ValueError, match="distinct integers"):
        timing_luck_sweep(run, 20, offsets=[3, 3])
    with pytest.raises(TypeError, match="pandas Series"):
        timing_luck_sweep(lambda o: run(o).to_numpy(), 20)
    with pytest.raises(ValueError):
        timing_luck_sweep(run, 0)
