"""Growth, drawdowns and account size (factorlab.analytics.capital)."""
import numpy as np
import pandas as pd
import pytest

from factorlab.analytics import (
    drawdown_control_exposure,
    drawdown_odds,
    growth_optimal_volatility,
    growth_rate,
    smallest_account,
)


def test_growth_is_highest_at_the_sharpe_ratio_and_gone_at_twice_it():
    v = np.linspace(0.01, 1.2, 1191)
    g = growth_rate(0.5, v)
    assert v[np.argmax(g)] == pytest.approx(0.5, abs=1e-3)
    assert growth_rate(0.5, 1.0) == pytest.approx(0.0)


def test_posterior_volatility_beats_the_measured_one_on_average():
    """Many strategies drawn from the prior, each measured over ten years: the posterior mean earns the most growth."""
    rng = np.random.default_rng(0)
    truth = rng.normal(0.1, 0.3, 40_000)
    seen = truth + rng.standard_normal(len(truth)) / np.sqrt(10.0)
    plug = np.maximum(seen, 0.0)
    best = np.array([growth_optimal_volatility(s, 10.0, prior_mean=0.1, prior_sd=0.3)["volatility"] for s in seen[:4000]])
    t = truth[:4000]
    of = lambda v: float(np.mean(t * v - 0.5 * v ** 2))
    assert of(best) > of(plug[:4000]) + 0.01
    assert of(best) > of(0.7 * best) and of(best) > of(1.4 * best)


def test_a_better_daily_record_never_gets_less_risk():
    """The error of an annual Sharpe ratio from daily returns hardly grows with the ratio."""
    rng = np.random.default_rng(3)
    r = 2.0 / np.sqrt(252) + rng.standard_normal((4000, 5 * 252))
    seen = r.mean(axis=1) / r.std(axis=1, ddof=1) * np.sqrt(252)
    out = growth_optimal_volatility(2.0, 5.0, prior_sd=1e3)
    assert (out["high"] - out["low"]) / (2 * 1.6449) == pytest.approx(seen.std(), rel=0.03)
    best = [growth_optimal_volatility(s, 5.0)["volatility"] for s in np.linspace(0.0, 4.0, 41)]
    assert np.all(np.diff(best) > 0.0)
    assert growth_optimal_volatility(1.0, 5.0, periods_per_year=1)["volatility"] < growth_optimal_volatility(1.0, 5.0)["volatility"]


def test_posterior_volatility_limits():
    long = growth_optimal_volatility(0.8, 1e6)
    assert long["volatility"] == pytest.approx(0.8, abs=1e-3)
    short = growth_optimal_volatility(0.8, 1.0)
    assert 0.0 < short["volatility"] < 0.1
    assert short["growth_plug_in"] < 0.0 < short["growth"]
    assert growth_optimal_volatility(-0.5, 5.0)["volatility"] == 0.0
    with pytest.raises(ValueError):
        growth_optimal_volatility(0.5, 0.0)


def test_mean_time_to_a_fall_matches_simulation():
    """Closed form against paths that run until the fall, looked at once a day."""
    sharpe, vol, limit = 0.5, 0.2, 0.15
    rng = np.random.default_rng(1)
    n = 4000
    level, peak, hit = np.zeros(n), np.zeros(n), np.zeros(n)
    drift = (sharpe * vol - 0.5 * vol ** 2) / 252
    alive = np.ones(n, bool)
    for t in range(1, 252 * 40):
        level[alive] += drift + vol / np.sqrt(252) * rng.standard_normal(int(alive.sum()))
        peak = np.maximum(peak, level)
        fallen = alive & (peak - level >= -np.log(1 - limit))
        hit[fallen] = t / 252
        alive &= ~fallen
        if not alive.any():
            break
    assert not alive.any()
    told = drawdown_odds(sharpe, vol, [limit], years=1.0, paths=100)["mean_years"].iloc[0]
    assert told == pytest.approx(hit.mean(), abs=4 * hit.std() / np.sqrt(n))


def test_mean_time_is_continuous_where_the_drift_vanishes():
    vol = 0.2
    around = [drawdown_odds(vol / 2 + e, vol, [0.2], years=0.1, paths=100)["mean_years"].iloc[0] for e in (-1e-3, -1e-7, 0.0, 1e-7, 1e-3)]
    assert np.ptp(around) / around[2] < 0.01


def test_odds_rise_with_time_and_fall_with_depth_and_skill():
    a = drawdown_odds(0.5, 0.15, years=2.0, paths=4000)
    b = drawdown_odds(0.5, 0.15, years=10.0, paths=4000)
    c = drawdown_odds(1.0, 0.15, years=10.0, paths=4000)
    assert a["probability"].is_monotonic_decreasing and (b["probability"] >= a["probability"]).all()
    assert (c["probability"] <= b["probability"]).all()
    assert b.loc[0.1, "probability"] > 0.9
    fat = drawdown_odds(0.5, 0.15, years=2.0, df=4.0, paths=4000)
    assert (fat["probability"] - a["probability"]).abs().max() < 0.1
    for bad in ({"limits": [1.2]}, {"limits": []}, {"df": 2.0}, {"paths": 5}):
        with pytest.raises(ValueError):
            drawdown_odds(0.5, 0.15, **bad)


def test_drawdown_rule_holds_the_limit_and_costs_the_stated_growth():
    """Growth-optimal exposure with a limit of 40%: the fall stays inside, the growth is 40% of the unrestricted."""
    sharpe, vol, limit = 1.0, 0.2, 0.4
    rng = np.random.default_rng(2)
    n, per = 400, 2520
    years = 30
    wealth, peak, worst = np.zeros(n), np.zeros(n), np.zeros(n)
    for _ in range(years * per):
        fall = 1.0 - np.exp(wealth - peak)
        x = sharpe / vol * np.maximum(1.0 - (1.0 - limit) / (1.0 - fall), 0.0)
        wealth += np.log1p(x * (sharpe * vol / per + vol / np.sqrt(per) * rng.standard_normal(n)))
        peak = np.maximum(peak, wealth)
        worst = np.maximum(worst, peak - wealth)
    assert (1.0 - np.exp(-worst)).max() < limit + 0.005
    assert (wealth / years).mean() == pytest.approx(limit * 0.5 * sharpe ** 2, abs=0.025)
    assert drawdown_control_exposure(0.0, 0.3) == pytest.approx(0.3)
    assert drawdown_control_exposure(-0.3, 0.3, 2.0) == pytest.approx(0.0)
    s = drawdown_control_exposure(pd.Series([0.0, 0.1, 0.5]), 0.2, 1.5)
    assert s.is_monotonic_decreasing and s.iloc[-1] == 0.0
    with pytest.raises(ValueError):
        drawdown_control_exposure(0.1, 1.0)


def test_smallest_account():
    te, ir = 0.10, 0.3
    w = smallest_account(24, 3.5, ir, te)
    assert w * growth_rate(ir, te) == pytest.approx(24 * 3.5)
    assert smallest_account(24, 3.5, ir, te, kept=0.75) == pytest.approx(4 * w)
    assert smallest_account(24, 3.5, 0.04, te) == np.inf
    assert smallest_account(0, 3.5, ir, te) == 0.0
