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
    for window, n_assets in ((60, 19), (60, 20), (60, 26), (60, 45), (60, 60), (60, 70), (20, 5), (20, 12), (12, 5)):
        some = returns.iloc[:, :n_assets]
        want = _reading(some.iloc[t - window:t].to_numpy(), some.iloc[t].to_numpy(), _weight(n_assets, window))
        assert np.isclose(_turbulence(some, window).loc[returns.index[t]], want), (window, n_assets)
    assert _weight(19, 60) == 0.0 and _weight(20, 60) == 0.0 and np.isclose(_weight(26, 60), 0.75 * 6 / 60)
    assert _weight(60, 60) == 0.5 and _weight(70, 60) == 0.5 and _weight(5, 20) == 0.0 and _weight(5, 12) > 0.0

    # a stock listed 50 days ago leaves 50 complete days of the 60: the weight follows the days that are used
    late = returns.iloc[:, :26].copy()
    late.iloc[:t - 50, 0] = np.nan
    want = _reading(late.iloc[t - 50:t].to_numpy(), late.iloc[t].to_numpy(), _weight(26, 50))
    assert np.isclose(_turbulence(late, 60).loc[returns.index[t]], want)
    assert not np.isclose(_weight(26, 50), _weight(26, 60))

    # an expanding window: all the days before the reading
    some = returns.iloc[:, :40]
    want = _reading(some.iloc[:t].to_numpy(), some.iloc[t].to_numpy(), _weight(40, t))
    assert np.isclose(_turbulence(some, 60, "expanding").loc[returns.index[t]], want)


def test_more_assets_than_days_still_gives_a_reading_of_order_one():
    # the reason for the shrinkage: with more assets than days the sample covariance has no inverse
    returns = _returns(120, 45)
    index = _turbulence(returns, 20)
    assert np.isfinite(index).all() and 0.7 < float(index.mean()) < 3.0                  # 0.4 without the shrinkage


@pytest.mark.parametrize("window, n_assets", [(7, 6), (8, 6), (10, 6), (10, 10), (6, 6), (17, 17), (8, 5), (7, 5), (12, 6)])
def test_a_short_window_is_shrunk_before_the_assets_are_as_many_as_the_days(window, n_assets):
    # Six assets on seven days: the covariance is all but singular, and unshrunk the index averaged above 1,000.
    # Five assets on seven days were never shrunk and averaged 200. The weight follows the assets per day.
    returns = _returns(600, n_assets, seed=3)
    index = _turbulence(returns, window)
    assert np.isfinite(index).all() and float(index.median()) < 2.0 and float(index.mean()) < 3.0, (index.median(), index.mean())
    t = 300
    want = _reading(returns.iloc[t - window:t].to_numpy(), returns.iloc[t].to_numpy(), _weight(n_assets, window))
    assert np.isclose(index.loc[returns.index[t]], want)
    assert _weight(n_assets, window) > 0.1
