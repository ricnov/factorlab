"""What a list did when macroeconomic series moved: the reading, its error margins and how much of it to expect."""
import json

import numpy as np
import pandas as pd
import pytest

from factorlab.risk import MacroReading, backcast_returns, macro_reading
from factorlab.risk.macro_reading import TRUST_BY_T, _overlap_covariance, trust_of


def world(seed=0, days=420, slopes=(0.05, -0.06), noise=0.006, clustering=True):
    """A market, two series and a list whose return has known slopes on them."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=days)
    vol = np.ones(days)
    if clustering:                      # calm and stormy months, common to everything, as in real markets
        state = np.zeros(days)
        for t in range(1, days):
            state[t] = 0.97 * state[t - 1] + 0.25 * rng.standard_normal()
        vol = np.exp(0.5 * state)
    market = pd.Series(0.01 * vol * rng.standard_normal(days), dates)
    shocks = pd.DataFrame({"rate": 0.05 * vol * rng.standard_normal(days), "oil": 0.02 * vol * rng.standard_normal(days)}, index=dates)
    shocks["rate"] += 1.5 * market                       # yields rise with the market, so the market must be held
    held = 0.9 * market + slopes[0] * shocks["rate"] + slopes[1] * shocks["oil"] + noise * vol * rng.standard_normal(days)
    return held, shocks, market


def test_backcast_is_the_weighted_return_and_scales_over_what_has_a_price():
    dates = pd.bdate_range("2026-01-05", periods=4)
    returns = pd.DataFrame({"A": [0.01, 0.02, np.nan, 0.01], "B": [0.03, -0.01, 0.02, np.nan], "C": [0.0, 0.0, 0.01, np.nan]}, index=dates)
    out = backcast_returns(pd.Series({"A": 2.0, "B": 1.0, "C": 1.0}), returns, min_weight=0.5)
    assert out.iloc[0] == pytest.approx(0.5 * 0.01 + 0.25 * 0.03)
    assert out.iloc[2] == pytest.approx((0.25 * 0.02 + 0.25 * 0.01) / 0.5)        # A has no return: the rest is scaled up
    assert out.iloc[3] == pytest.approx(0.01)                                       # exactly half of the weights
    assert np.isnan(backcast_returns(pd.Series({"A": 2.0, "B": 1.0, "C": 1.0}), returns, min_weight=0.9).iloc[2])
    # an asset the table does not know counts as missing on every day
    assert backcast_returns(pd.Series({"A": 1.0, "Z": 1.0}), returns, min_weight=0.5).iloc[0] == pytest.approx(0.01)
    assert backcast_returns(pd.Series({"Z": 1.0}), returns).isna().all()
    with pytest.raises(ValueError, match="long only"):
        backcast_returns(pd.Series({"A": 1.0, "B": -0.5}), returns)
    with pytest.raises(ValueError, match="no position"):
        backcast_returns(pd.Series({"A": 0.0}), returns)


def test_the_planted_slopes_come_back_with_the_market_held():
    held, shocks, market = world(seed=3, days=900, noise=0.001)
    r = macro_reading(held, shocks, market, window=800)
    assert isinstance(r, MacroReading) and list(r.table.index) == ["rate", "oil"]
    for name, truth in (("rate", 0.05), ("oil", -0.06)):
        row = r.table.loc[name]
        assert abs(row["slope"] - truth) < 3.0 * row["std_error"] and abs(row["t_stat"]) > 4.0
        assert row["effect"] == pytest.approx(row["slope"] * row["typical_move"]) and row["effect_error"] == pytest.approx(row["std_error"] * row["typical_move"])
        assert row["expected"] == pytest.approx(row["effect"] * row["trust"]) and row["trust"] == 0.70 and row["direction_held"] == 0.92
    assert r.market_beta == pytest.approx(0.9, abs=0.05) and r.observations == 800 and 0.3 < r.share_explained < 1.0
    # one standard deviation of the series over a month
    sums = shocks["oil"].iloc[-804:].rolling(5).sum().dropna()
    assert r.table.at["oil", "typical_move"] == pytest.approx(float(sums.std(ddof=0)) * np.sqrt(21 / 5), rel=1e-9)
    # without the market the yield's slope repeats the list's beta: it is far above what was planted
    alone = macro_reading(held, shocks, window=800)
    assert np.isnan(alone.market_beta) and alone.table.at["rate", "slope"] > 0.05 + 5.0 * r.table.at["rate", "std_error"]


def test_only_the_window_up_to_the_day_is_read():
    held, shocks, market = world(seed=5, days=420)
    day = held.index[350]
    a = macro_reading(held, shocks, market, as_of=day)
    later = held.copy()
    later.iloc[351:] = 0.5                       # the future
    later.iloc[: 351 - 256] = -0.5               # and what is older than the window with its first sums
    shocked = shocks.copy()
    shocked.iloc[351:] = 9.0
    b = macro_reading(later, shocked, market, as_of=day)
    pd.testing.assert_frame_equal(a.table, b.table)
    assert a.end == day and a.observations == 252 and b.start == a.start == held.index[350 - 251]
    # the last day with a return is the default
    assert macro_reading(held.iloc[:351], shocks, market).table.equals(a.table)


def test_the_margins_of_error_hold_when_there_is_nothing_to_find():
    # lists that have nothing to do with the series, volatility that comes and goes, one year of weekly sums
    t = []
    for seed in range(150):
        held, shocks, market = world(seed=100 + seed, days=262, slopes=(0.0, 0.0))
        t.extend(macro_reading(held, shocks, market, trust=None).table["t_stat"])
    t = np.asarray(t)
    assert 0.85 < t.std() < 1.12
    assert 0.02 < float(np.mean(np.abs(t) > 1.96)) < 0.085


def test_without_overlap_the_covariance_is_hc3():
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(60), rng.standard_normal((60, 2))])
    e = rng.standard_normal(60) * (1.0 + np.abs(X[:, 1]))
    bread = np.linalg.inv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, bread, X)
    hc3 = bread @ (X.T * (e / (1.0 - h)) ** 2) @ X @ bread
    np.testing.assert_allclose(_overlap_covariance(X, e, 0), hc3, rtol=1e-10)
    # sums of five bars: wider than ignoring the overlap, and never a negative variance
    y = pd.Series(rng.standard_normal(300)).rolling(5).sum().dropna().to_numpy()
    Z = np.column_stack([np.ones(len(y)), pd.Series(rng.standard_normal(300)).rolling(5).sum().dropna().to_numpy()])
    resid = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    wide, narrow = _overlap_covariance(Z, resid, 4), _overlap_covariance(Z, resid, 0)
    assert (np.diag(wide) >= np.diag(narrow)).all() and np.diag(wide)[1] > 1.5 * np.diag(narrow)[1]


def test_missing_shocks_leave_their_bars_out_and_too_few_bars_are_refused():
    held, shocks, market = world(seed=8, days=420)
    late = shocks.copy()
    late.iloc[-6:, late.columns.get_loc("oil")] = np.nan          # the oil price comes a week late
    r = macro_reading(held, late, market)
    assert r.observations == 252 - 6 and r.end == held.index[-7]
    gaps = shocks.copy()
    gaps.iloc[-200:, 0] = np.nan
    with pytest.raises(ValueError, match="Only"):
        macro_reading(held, gaps, market)
    flat = shocks.assign(oil=0.0)
    with pytest.raises(ValueError, match="do not move"):
        macro_reading(held, flat, market)
    with pytest.raises(ValueError, match="one column per series"):
        macro_reading(held, shocks[[]], market)
    with pytest.raises(ValueError, match="names of their own"):
        macro_reading(held, pd.concat([shocks, shocks[["oil"]]], axis=1), market)
    with pytest.raises(ValueError, match="return_bars"):
        macro_reading(held, shocks, market, window=10)
    with pytest.raises(ValueError, match="no value"):
        macro_reading(held * np.nan, shocks, market)


def test_what_to_expect_of_a_reading_follows_the_measured_table():
    assert trust_of(0.4) == (0.55, 0.57) and trust_of(-2.5) == (0.55, 0.77) and trust_of(7.0) == (0.70, 0.92)
    share, held = trust_of(np.array([1.0, -3.2, np.nan]))
    np.testing.assert_allclose(share, [0.55, 0.55, np.nan])
    np.testing.assert_allclose(held, [0.68, 0.83, np.nan])
    assert [row[0] for row in TRUST_BY_T] == sorted(row[0] for row in TRUST_BY_T) and all(0.5 <= row[2] <= 1.0 and 0.0 < row[1] <= 1.0 for row in TRUST_BY_T)
    own = ((0.0, 0.2, 0.5), (2.0, 0.9, 0.8))
    assert trust_of(1.9, own) == (0.2, 0.5) and trust_of(2.0, own) == (0.9, 0.8)
    held_, shocks, market = world(seed=2)
    plain = macro_reading(held_, shocks, market, trust=None).table
    assert (plain["trust"] == 1.0).all() and plain["direction_held"].isna().all() and np.allclose(plain["expected"], plain["effect"])


def test_the_reading_goes_into_a_json_file():
    held, shocks, market = world(seed=4)
    r = macro_reading(held, shocks, market)
    note = json.loads(json.dumps(r.to_dict()))
    assert set(note["series"]) == {"rate", "oil"} and note["observations"] == 252 and note["window"] == 252 and note["return_bars"] == 5
    assert note["series"]["rate"]["slope"] == pytest.approx(r.table.at["rate", "slope"]) and note["end"] == str(held.index[-1].date())
    assert json.loads(json.dumps(macro_reading(held, shocks, trust=None).to_dict()))["market_beta"] is None
