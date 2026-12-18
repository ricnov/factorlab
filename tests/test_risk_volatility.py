"""
Tests of the GARCH volatility forecasts (`factorlab.risk.volatility`).

The returns are simulated from a GARCH process whose parameters and variance path are known, so the estimates,
the recursion, the forecasts over a horizon and their out-of-sample property can each be checked against the
truth. Thresholds were chosen to hold for any random seed, not only for `SEED`.
"""

import numpy as np
import pandas as pd
import pytest

from factorlab.risk import GarchParameters, GarchVolatility, fit_garch, garch_horizon_variance, garch_variance

SEED = 11
LEVEL = 1e-4                       # long-run variance per bar: a daily volatility of 1%


def simulate(n, alpha, beta, gamma=0.0, seed=SEED, level=LEVEL, start=None):
    """Returns of a GARCH(1,1) process and the variance each one was drawn with."""
    rng = np.random.default_rng(seed)
    omega = level * (1.0 - alpha - 0.5 * gamma - beta)
    s = level if start is None else start
    r, var = np.empty(n), np.empty(n)
    for t in range(n):
        var[t] = s
        r[t] = np.sqrt(s) * rng.standard_normal()
        s = omega + (alpha + gamma * (r[t] < 0.0)) * r[t] ** 2 + beta * s
    return r, var


def qlike(realised, forecast):
    x = np.asarray(realised) / np.asarray(forecast)
    return float(np.mean(x - np.log(x) - 1.0))


def ewma(r2, half_life):
    lam = 0.5 ** (1.0 / half_life)
    out, s = np.empty(len(r2)), float(np.mean(r2[:60]))
    for i, v in enumerate(r2):
        s = lam * s + (1.0 - lam) * v
        out[i] = s
    return out


def test_fit_recovers_the_parameters_of_a_garch_process():
    r, _ = simulate(6000, alpha=0.10, beta=0.85)
    p = fit_garch(r)
    assert p.gamma == 0.0 and p.n_obs == 6000
    assert p.alpha == pytest.approx(0.10, abs=0.04)
    assert p.beta == pytest.approx(0.85, abs=0.06)
    assert p.persistence == pytest.approx(0.95, abs=0.04)
    assert p.long_run_variance == pytest.approx(float(np.mean(r ** 2)))            # variance targeting
    assert np.sqrt(p.long_run_variance) == pytest.approx(0.01, rel=0.15)
    assert p.omega == pytest.approx(p.long_run_variance * (1.0 - p.persistence))
    assert p.half_life == pytest.approx(np.log(0.5) / np.log(p.persistence))
    # a starting value does not move the estimate
    again = fit_garch(r, start=GarchParameters(alpha=0.3, beta=0.3, gamma=0.0, long_run_variance=LEVEL))
    assert (again.alpha, again.beta) == pytest.approx((p.alpha, p.beta), abs=2e-3)
    # a given long-run variance is used as it is
    fixed = fit_garch(r, long_run_variance=2.0 * LEVEL)
    assert fixed.long_run_variance == 2.0 * LEVEL


def test_asymmetric_fit_finds_what_negative_returns_add():
    r, _ = simulate(6000, alpha=0.03, beta=0.85, gamma=0.16)
    p = fit_garch(r, asymmetric=True)
    assert p.gamma == pytest.approx(0.16, abs=0.08)
    assert p.alpha < 0.09
    assert p.persistence == pytest.approx(0.96, abs=0.04)
    # the symmetric model has to spread the effect over all returns
    assert fit_garch(r).alpha > p.alpha + 0.03
    # on a symmetric process the extra parameter stays small
    sym, _ = simulate(6000, alpha=0.10, beta=0.85)
    q = fit_garch(sym, asymmetric=True)
    assert q.gamma < 0.07 and q.alpha + 0.5 * q.gamma == pytest.approx(0.10, abs=0.04)


def test_recursion_and_horizon_formula_against_a_plain_loop():
    r, var = simulate(400, alpha=0.06, beta=0.88, gamma=0.04)
    p = GarchParameters(alpha=0.06, beta=0.88, gamma=0.04, long_run_variance=LEVEL)
    assert p.persistence == pytest.approx(0.96)
    nxt = garch_variance(r, p)
    # the forecast after return t is the variance return t + 1 was drawn with
    assert np.allclose(nxt[:-1], var[1:], rtol=1e-10, atol=0.0)
    assert np.array_equal(garch_variance(pd.Series(r), p), nxt)
    with_gap = np.insert(r, 200, np.nan)
    assert np.allclose(garch_variance(with_gap, p), nxt, rtol=1e-12)               # a missing return is skipped

    assert garch_horizon_variance(nxt, p, 1) is nxt
    for h in (2, 5, 21, 250):
        expected = np.zeros(len(nxt))
        step = nxt.copy()
        for _ in range(h):
            expected += step / h
            step = LEVEL + p.persistence * (step - LEVEL)
        got = garch_horizon_variance(nxt, p, h)
        assert np.allclose(got, expected, rtol=1e-10)
        # closer to the long-run variance than the next bar's variance, on the same side
        assert np.all(np.abs(got - LEVEL) <= np.abs(nxt - LEVEL) + 1e-18)
        assert np.all((got - LEVEL) * (nxt - LEVEL) >= 0.0)
    assert float(garch_horizon_variance(4.0 * LEVEL, p, 5000)) == pytest.approx(LEVEL, rel=0.02)
    assert float(garch_horizon_variance(4.0 * LEVEL, p, 21)) < float(garch_horizon_variance(4.0 * LEVEL, p, 5)) < 4.0 * LEVEL
    # without a level to return to (persistence 1, an exponentially weighted average) every horizon has the same forecast
    flat = GarchParameters(alpha=0.06, beta=0.94, gamma=0.0, long_run_variance=LEVEL)
    assert flat.half_life == float("inf")
    assert float(garch_horizon_variance(4.0 * LEVEL, flat, 21)) == 4.0 * LEVEL
    with pytest.raises(ValueError, match="horizon"):
        garch_horizon_variance(nxt, p, 0)


def test_horizon_forecast_is_the_mean_variance_of_simulated_futures():
    alpha, beta, h = 0.12, 0.84, 21
    p = GarchParameters(alpha=alpha, beta=beta, gamma=0.0, long_run_variance=LEVEL)
    for start in (4.0 * LEVEL, 0.3 * LEVEL):
        realised = []
        for k in range(4000):
            r, _ = simulate(h, alpha, beta, seed=[SEED, k], start=start)
            realised.append(float(np.mean(r ** 2)))
        forecast = float(garch_horizon_variance(start, p, h))
        # 4,000 paths: the mean is known within about 1%
        assert np.mean(realised) == pytest.approx(forecast, rel=0.05)
        # the variance of the next bar alone would be far off over a month
        assert abs(np.mean(realised) / start - 1.0) > 0.15


def test_forecasts_are_made_out_of_sample():
    r, _ = simulate(1200, alpha=0.10, beta=0.85)
    dates = pd.bdate_range("2015-01-01", periods=len(r))
    series = pd.Series(r, index=dates)
    full = GarchVolatility(min_obs=300, refit_every=50).fit(series)
    part = GarchVolatility(min_obs=300, refit_every=50).fit(series.iloc[:777])

    assert full.variance_.iloc[:299].isna().all() and full.variance_.iloc[299:].notna().all()
    assert list(full.parameters_.index[:3]) == [dates[299], dates[349], dates[399]]
    assert list(full.parameters_["n_obs"].iloc[:3]) == [300, 350, 400]
    # returns that come later change nothing before them: neither the estimates nor the forecasts
    for h in (1, 21):
        assert np.array_equal(full.forecast(h).iloc[:777].to_numpy(), part.forecast(h).to_numpy(), equal_nan=True)
    assert full.parameters_.loc[: dates[776]].equals(part.parameters_)
    # each estimate is the plain fit on the returns up to its date, warm-started from the one before
    first = fit_garch(r[:300])
    assert full.parameters_["alpha"].iloc[0] == pytest.approx(first.alpha, abs=1e-12)
    assert full.parameters_["beta"].iloc[0] == pytest.approx(first.beta, abs=1e-12)
    # and the forecast of a date is the recursion with the latest estimate, run on the returns up to that date
    row = full.parameters_.iloc[2]
    p = GarchParameters(alpha=row["alpha"], beta=row["beta"], gamma=row["gamma"], long_run_variance=row["long_run_variance"])
    assert full.variance_.iloc[420] == pytest.approx(garch_variance(r[:421], p)[-1], rel=1e-12)
    assert full.forecast(21).iloc[420] == pytest.approx(float(garch_horizon_variance(full.variance_.iloc[420], p, 21)), rel=1e-12)
    assert np.array_equal(full.forecast(1).to_numpy(), full.variance_.to_numpy(), equal_nan=True)


def test_missing_returns_are_skipped_and_their_dates_carry_the_last_forecast():
    r, _ = simulate(700, alpha=0.10, beta=0.85)
    dates = pd.bdate_range("2015-01-01", periods=len(r) + 3)
    holes = [100, 450, 451]
    keep = np.setdiff1d(np.arange(len(dates)), holes)
    series = pd.Series(np.nan, index=dates)
    series.iloc[keep] = r
    gappy = GarchVolatility(min_obs=252).fit(series)
    dense = GarchVolatility(min_obs=252).fit(pd.Series(r, index=dates[keep]))
    assert np.array_equal(gappy.variance_.iloc[keep].to_numpy(), dense.variance_.to_numpy(), equal_nan=True)
    assert gappy.variance_.iloc[450] == gappy.variance_.iloc[449] == gappy.variance_.iloc[451]
    assert gappy.parameters_.equals(dense.parameters_)
    # a plain array works too
    assert np.array_equal(GarchVolatility(min_obs=252).fit(r).variance_.to_numpy(), dense.variance_.to_numpy(), equal_nan=True)


def test_constant_volatility_gives_a_flat_forecast():
    rng = np.random.default_rng(SEED)
    r = 0.01 * rng.standard_normal(1500)
    g = GarchVolatility().fit(r)
    v = g.variance_.dropna()
    assert len(v) == 1500 - 251
    # nothing to learn from the latest return: the forecast stays near the variance of the history so far
    assert qlike(1e-4, v.to_numpy()) < 0.02
    assert float((np.sqrt(v.iloc[-750:]) / 0.01).std()) < 0.08
    assert float(np.sqrt(v.iloc[-1])) == pytest.approx(0.01, rel=0.08)
    assert float(np.sqrt(g.forecast(21).iloc[-1])) == pytest.approx(0.01, rel=0.08)


def test_garch_forecasts_beat_moving_averages_on_a_garch_process():
    r, var = simulate(3000, alpha=0.12, beta=0.84)
    g = GarchVolatility().fit(r)
    one = g.variance_.to_numpy()
    t = np.arange(600, len(r) - 22)
    truth_next = var[t + 1]
    q_garch = qlike(truth_next, one[t])
    q_fast, q_slow = qlike(truth_next, ewma(r ** 2, 21)[t]), qlike(truth_next, ewma(r ** 2, 84)[t])
    assert q_garch < 0.5 * min(q_fast, q_slow)
    # over a month: the mean variance along the realised path, against the horizon forecast and the one-day forecast
    c = np.concatenate([[0.0], np.cumsum(var)])
    month = (c[t + 22] - c[t + 1]) / 21.0
    month_forecast = g.forecast(21).to_numpy()[t]
    assert qlike(month, month_forecast) < qlike(month, one[t])
    # the one-day forecast is too low for the month that follows a calm day; the horizon forecast is not
    calm = one[t] < np.median(one[t])
    assert np.mean(month[calm] / one[t][calm]) > 1.1
    assert np.mean(month[calm] / month_forecast[calm]) == pytest.approx(1.0, abs=0.17)
    assert np.mean(month[calm] / one[t][calm]) - np.mean(month[~calm] / one[t][~calm]) > 0.1


def test_short_histories_and_invalid_arguments():
    r, _ = simulate(200, alpha=0.10, beta=0.85)
    g = GarchVolatility(min_obs=252).fit(r)
    assert g.variance_.isna().all() and len(g.parameters_) == 0
    assert list(g.parameters_.columns) == ["alpha", "beta", "gamma", "persistence", "long_run_variance", "n_obs"]
    assert g.forecast(5).isna().all()
    with pytest.raises(RuntimeError, match="fit"):
        GarchVolatility().forecast(1)
    with pytest.raises(ValueError, match="horizon"):
        g.forecast(0)
    with pytest.raises(ValueError, match="min_obs"):
        GarchVolatility(min_obs=5)
    with pytest.raises(ValueError, match="refit_every"):
        GarchVolatility(refit_every=0)
    with pytest.raises(ValueError, match="max_persistence"):
        GarchVolatility(max_persistence=1.0)
    with pytest.raises(ValueError, match="max_persistence"):
        fit_garch(r, max_persistence=1.5)
    with pytest.raises(ValueError, match="At least"):
        fit_garch(r[:10])
    with pytest.raises(ValueError, match="long-run variance"):
        fit_garch(np.zeros(100))
    # the bound on the persistence holds
    assert fit_garch(np.cumsum(r) * 0.2 + r, max_persistence=0.9).persistence <= 0.9 + 1e-12
