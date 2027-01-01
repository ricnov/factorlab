"""The rolling turbulence index when the assets are many for the length of the window."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factorlab.risk.estimators.covariance import RiskMetrics


def _returns(n_days: int, n_assets: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    market = rng.standard_normal((n_days, 1)) * rng.uniform(0.5, 1.5, n_assets)
    data = 0.01 * (market + rng.standard_normal((n_days, n_assets)))
    return pd.DataFrame(data, index=pd.bdate_range("2020-01-01", periods=n_days), columns=[f"S{i:03d}" for i in range(n_assets)])


def _turbulence(returns: pd.DataFrame, window: int, window_type: str = "rolling") -> pd.Series:
    return RiskMetrics.turbulence_index(returns, window_type=window_type, window_size=window)["turbulence"].dropna()


def _reading(past: np.ndarray, today: np.ndarray, weight: float) -> float:
    """The index on one day from its definition, with a given weight on the diagonal of the covariance."""
    cov = np.cov(past, rowvar=False, ddof=1)
    gap = today - past.mean(axis=0)
    return float(gap @ np.linalg.pinv((1.0 - weight) * cov + weight * np.diag(np.diag(cov))) @ gap / len(today))


def _weight(n_assets: int, n_days: int) -> float:
    """Zero up to one asset for three days, then in a straight line to one half at as many assets as days."""
    return min(0.5, max(0.0, 0.75 * (n_assets / n_days - 1.0 / 3.0)))


def test_no_step_where_the_shrinkage_of_the_covariance_starts():
    # With a window of 126 days the covariance is shrunk towards its diagonal from 42 assets on. The weight used
    # to start at 1/6: the index averaged 1.5 with 41 assets and 1.0 with 42, so that one stock without a return
    # on a holiday moved the day from the 40th to the 90th percentile of its own history.
    returns = _returns(420, 60)
    level = {n: float(_turbulence(returns.iloc[:, :n], 126).mean()) for n in (40, 41, 42, 43, 46)}
    for few, more in ((40, 41), (41, 42), (42, 43), (43, 46)):
        assert abs(level[more] / level[few] - 1.0) < 0.05, (few, more, level)

    # one stock of 42 has no return on five days: those days are read on the 41 others, as if it were not there,
    # and keep their place in the history of the index (the place moved by 0.33 on average with the old weight)
    holed = returns.iloc[:, :42].copy()
    days = holed.index[[200, 250, 300, 350, 400]]
    holed.loc[days, "S000"] = np.nan
    own = _turbulence(holed, 126)
    assert np.allclose(own[days], _turbulence(returns.iloc[:, 1:42], 126)[days])
    with_all = _turbulence(returns.iloc[:, :42], 126)
    rank = lambda series, day: float((series <= series[day]).mean())                      # noqa: E731
    moved = [abs(rank(own, day) - rank(with_all, day)) for day in days]
    assert max(moved) < 0.15 and float(np.mean(moved)) < 0.08, moved

    # the same above the start of the shrinkage, where the weight depends on the number of assets with a return
    holed = returns.iloc[:, :46].copy()
    holed.loc[days, "S000"] = np.nan
    assert np.allclose(_turbulence(holed, 126)[days], _turbulence(returns.iloc[:, 1:46], 126)[days])


def test_the_weight_on_the_diagonal_from_a_third_of_the_window_to_as_many_assets_as_days():
    returns = _returns(160, 70)
    t = 100
    # the whole line: just above its start (a weight of 0.0125 is applied like any other), the middle, just below
    # as many assets as days (not yet one half), and beyond (one half and no more, however many the assets)
    cases = ((60, 19), (60, 20), (60, 21), (60, 22), (60, 26), (60, 45), (60, 57), (60, 60), (60, 70), (60, 80),
             (20, 5), (20, 12), (20, 19), (20, 30), (12, 5),
             (6, 4), (5, 3), (4, 2), (3, 2), (2, 2))                    # few assets and few days follow the same line
    for window, n_assets in cases:
        some = returns.iloc[:, :n_assets]
        past, today = some.iloc[t - window:t].to_numpy(), some.iloc[t].to_numpy()
        want = _reading(past, today, _weight(n_assets, window))
        assert np.isclose(_turbulence(some, window).loc[returns.index[t]], want, rtol=1e-9), (window, n_assets)
        if _weight(n_assets, window) > 0.0:                             # and no other weight gives that reading
            for other in (0.0, 0.05, 0.25, 0.5, 0.9):
                if not np.isclose(other, _weight(n_assets, window)):
                    assert not np.isclose(_reading(past, today, other), want, rtol=1e-6), (window, n_assets, other)
    assert _weight(19, 60) == 0.0 and _weight(20, 60) == 0.0 and np.isclose(_weight(26, 60), 0.75 * 6 / 60)
    assert np.isclose(_weight(21, 60), 0.0125) and 0.45 < _weight(57, 60) < 0.5 and _weight(19, 20) < 0.5
    assert _weight(60, 60) == 0.5 and _weight(70, 60) == 0.5 and _weight(80, 60) == 0.5 and _weight(30, 20) == 0.5
    assert _weight(5, 20) == 0.0 and _weight(5, 12) > 0.0
    assert np.isclose(_weight(4, 6), 0.25) and np.isclose(_weight(3, 5), 0.2) and np.isclose(_weight(2, 4), 0.125)

    # a stock listed 56 days ago leaves 56 complete days of the 60: the weight follows the days that are used
    late = returns.iloc[:, :26].copy()
    late.iloc[:t - 56, 0] = np.nan
    want = _reading(late.iloc[t - 56:t].to_numpy(), late.iloc[t].to_numpy(), _weight(26, 56))
    assert np.isclose(_turbulence(late, 60).loc[returns.index[t]], want)
    assert not np.isclose(_weight(26, 56), _weight(26, 60))

    # an expanding window: all the days before the reading, with the same line and the same cap of one half
    for n_assets, day in ((40, 100), (60, 80), (70, 75)):
        some = returns.iloc[:, :n_assets]
        want = _reading(some.iloc[:day].to_numpy(), some.iloc[day].to_numpy(), _weight(n_assets, day))
        assert np.isclose(_turbulence(some, 60, "expanding").loc[returns.index[day]], want), (n_assets, day)
    assert np.isclose(_weight(60, 80), 0.3125) and np.isclose(_weight(70, 75), 0.45)


def test_the_three_components_are_read_on_the_same_shrunk_covariance():
    # magnitude surprise: the distance with every correlation set to zero; correlation surprise: turbulence over it
    returns = _returns(160, 45)
    t, window = 100, 60
    past, today = returns.iloc[t - window:t].to_numpy(), returns.iloc[t].to_numpy()
    turbulence, magnitude = _reading(past, today, _weight(45, window)), _reading(past, today, 1.0)
    got = {name: float(RiskMetrics.turbulence_index(returns, component=name, window_type="rolling", window_size=window)
                       [name].loc[returns.index[t]])
           for name in ("turbulence", "magnitude_surprise", "correlation_surprise")}
    assert np.isclose(got["turbulence"], turbulence) and np.isclose(got["magnitude_surprise"], magnitude)
    assert np.isclose(got["correlation_surprise"], turbulence / magnitude)
    assert not np.isclose(turbulence / magnitude, _reading(past, today, 0.0) / magnitude, rtol=0.05)   # not the unshrunk one


@pytest.mark.parametrize("window, most", [(20, 0.12), (60, 0.06)])
def test_one_asset_more_never_moves_the_level_by_much(window, most):
    # From four assets to half as many again as the days, the average reading with n + 1 assets is close to the
    # one with n: no count of assets at which the rule changes regime. (The weight that began at 1/6 took a
    # third off at a third of the window.) The level itself is not flat: it rises to about 1.5 at one asset
    # for three days and comes down again under the shrinkage.
    returns = _returns(window + 160, int(1.5 * window))
    counts = list(range(4, int(1.5 * window) + 1))
    level = np.array([float(_turbulence(returns.iloc[:, :n], window).mean()) for n in counts])
    moves = np.abs(level[1:] / level[:-1] - 1.0)
    assert float(moves.max()) < most, (counts[int(moves.argmax())], float(moves.max()))     # 0.07 and 0.034 here
    third = counts.index(window // 3)
    assert 1.3 < level[third] < 1.9 and level[-1] < 0.8 * level[third], (level[third], level[-1])


def test_a_newly_listed_stock_is_counted_once_it_has_nine_tenths_of_the_window():
    # The history of a reading is the days on which every counted stock has a return. A stock that was counted
    # with half the window halved the history of all the others: 25 stocks on 60 days read a quarter lower on
    # the day the 26th came in (and 50 real stocks on 126 days a fifth lower). It now waits for 54 of the 60.
    window, listed = 60, 120
    moved, moved_at_half = [], []
    for seed in range(4):
        returns = _returns(260, 26, seed=seed)
        late = returns.copy()
        late.iloc[:listed, 0] = np.nan
        own, others = _turbulence(late, window), _turbulence(returns.iloc[:, 1:], window)
        first = listed + 54                                            # the first day with 54 of its 60 days
        before = returns.index[window:first]
        assert np.allclose(own[before], others[before])                 # until then the 25 others, as if it were not there
        want = _reading(late.iloc[listed:first].to_numpy(), late.iloc[first].to_numpy(), _weight(26, 54))
        assert np.isclose(own[returns.index[first]], want)
        after = returns.index[first:first + 10]
        moved.append(float(own[after].mean() / others[after].mean() - 1.0))

        # with half the window, as it was: 30 days of history on the day it comes in
        half = RiskMetrics.turbulence_index(late, window_type="rolling", window_size=window, min_coverage=0.5)["turbulence"]
        day = listed + 30
        want = _reading(late.iloc[listed:day].to_numpy(), late.iloc[day].to_numpy(), _weight(26, 30))
        assert np.isclose(half[returns.index[day]], want)
        after = returns.index[day:day + 10]
        moved_at_half.append(float(half[after].mean() / others[after].mean() - 1.0))
    assert abs(float(np.mean(moved))) < 0.08 and max(abs(m) for m in moved) < 0.15, moved
    assert float(np.mean(moved_at_half)) < -0.15, moved_at_half

    with pytest.raises(ValueError, match="min_coverage"):
        RiskMetrics.turbulence_index(returns, window_type="rolling", window_size=window, min_coverage=0.0)
    with pytest.raises(ValueError, match="min_coverage"):
        RiskMetrics.turbulence_index(returns, window_type="rolling", window_size=window, min_coverage=1.5)


def test_a_stock_not_yet_counted_does_not_enter_the_weight():
    # 27 stocks have a return on the day and one of them was listed 20 days ago: the reading is that of the 26
    # others, with the weight of 26 assets on 60 days and not of 27
    returns = _returns(160, 27)
    t, window = 100, 60
    late = returns.copy()
    late.iloc[:t - 20, 0] = np.nan
    others = returns.iloc[:, 1:]
    want = _reading(others.iloc[t - window:t].to_numpy(), others.iloc[t].to_numpy(), _weight(26, window))
    assert np.isclose(_turbulence(late, window).loc[returns.index[t]], want)
    assert not np.isclose(_reading(others.iloc[t - window:t].to_numpy(), others.iloc[t].to_numpy(), _weight(27, window)), want)

    # nine tenths of 25 days are 22.5: a stock with 22 of them is not counted yet, one with 23 is
    window = 25
    for days, counted in ((22, False), (23, True)):
        late = returns.iloc[:, :9].copy()
        late.iloc[:t - days, 0] = np.nan
        some = late.iloc[t - days:] if counted else late.iloc[t - window:, 1:]
        want = _reading(some.iloc[:-(len(late) - t)].to_numpy(), late.iloc[t, 0 if counted else 1:].to_numpy(),
                        _weight(9 if counted else 8, days if counted else window))
        assert np.isclose(_turbulence(late, window).loc[returns.index[t]], want), days

    # an expanding window: nine tenths of all the days before the reading, not of `window_size`
    for listed, counted in ((8, True), (12, False)):
        late = returns.iloc[:, :9].copy()
        late.iloc[:listed, 0] = np.nan
        past = late.iloc[listed:t] if counted else late.iloc[:t, 1:]
        want = _reading(past.to_numpy(), late.iloc[t, 0 if counted else 1:].to_numpy(), 0.0)
        assert np.isclose(_turbulence(late, 60, "expanding").loc[returns.index[t]], want), listed


@pytest.mark.parametrize("window, n_assets", [(2, 2), (3, 2), (4, 3)])
def test_two_to_four_days_of_history_give_a_number_and_not_a_reading(window, n_assets):
    # accepted, finite, and not on the scale of the other readings: the median day is well above one and one
    # day in a hundred reads in the tens or the thousands
    index = _turbulence(_returns(1500, n_assets, seed=1), window)
    assert len(index) == 1500 - window and np.isfinite(index).all()
    assert float(index.median()) > 1.4 and float(index.quantile(0.99)) > 30.0


def test_more_assets_than_days_still_gives_a_reading_of_order_one():
    # the reason for the shrinkage: with more assets than days the sample covariance has no inverse
    returns = _returns(120, 45)
    index = _turbulence(returns, 20)
    assert np.isfinite(index).all() and 0.7 < float(index.mean()) < 3.0                  # 0.4 without the shrinkage


@pytest.mark.parametrize("window, n_assets", [(7, 6), (8, 6), (10, 6), (10, 10), (6, 6), (17, 17), (8, 5), (7, 5), (12, 6)])
def test_a_short_window_is_shrunk_before_the_assets_are_as_many_as_the_days(window, n_assets):
    # Six assets on seven days: the covariance is all but singular, and unshrunk the index averaged above 1,000.
    # Five assets on seven days were never shrunk: the median day read 4.3 and one day in thirty above 100 (the
    # reading has no stable average there). The weight follows the assets per day.
    returns = _returns(600, n_assets, seed=3)
    index = _turbulence(returns, window)
    assert np.isfinite(index).all() and float(index.median()) < 2.0 and float(index.mean()) < 3.0, (index.median(), index.mean())
    t = 300
    want = _reading(returns.iloc[t - window:t].to_numpy(), returns.iloc[t].to_numpy(), _weight(n_assets, window))
    assert np.isclose(index.loc[returns.index[t]], want)
    assert _weight(n_assets, window) > 0.1
