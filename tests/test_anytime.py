"""
Tests for factorlab.research.anytime (tests and confidence bands that stay valid under daily reading).

The guarantees are checked where they are exact (hand calculations, predictability of the bets) and by
simulation where they are statements about probabilities (false alarms at any time, coverage at all times,
time to a decision).
"""
import math

import numpy as np
import pandas as pd
import pytest

from factorlab.research.anytime import (
    AnytimeTest,
    agrapa_bets,
    betting_confidence_sequence,
    betting_log_wealth,
    betting_test,
    mixture_log_wealth,
    observations_to_decision,
    variance_forecast_test,
)


def _ic_like(rng, n, mean=0.0, sd=0.15):
    """Daily rank-IC-like observations: fat tails and a volatility that wanders."""
    vol = sd * np.exp(0.3 * np.sin(np.arange(n) / 40.0))
    return np.clip(mean + vol * rng.standard_t(5, n) / math.sqrt(5.0 / 3.0), -1.0, 1.0)


# ---------------------------------------------------------------------------
# 1. The capital process
# ---------------------------------------------------------------------------


def test_log_wealth_matches_the_product_of_the_payoffs():
    x = np.array([0.2, -0.1, 0.4, 0.0])
    bets = np.array([0.0, 0.5, 0.5, 1.0])
    path = betting_log_wealth(x, null_mean=0.0, bets=bets, lower=-1.0, upper=1.0)
    u, m = (x + 1.0) / 2.0, 0.5
    expected = np.cumprod(1.0 + bets * (u - m))
    np.testing.assert_allclose(np.exp(path.to_numpy()), expected, rtol=1e-12)
    # A bet of zero leaves the capital where it was
    assert path.iloc[0] == pytest.approx(0.0, abs=1e-15)


def test_bets_that_can_lose_everything_and_observations_out_of_bounds_are_refused():
    with pytest.raises(ValueError, match="Bets must lie strictly between"):
        betting_log_wealth([0.1, 0.2], null_mean=0.5, bets=[2.0, 0.0])
    with pytest.raises(ValueError, match="Observations must lie in"):
        betting_log_wealth([0.1, 1.2], null_mean=0.5, bets=[0.1, 0.1])
    with pytest.raises(ValueError, match="null_mean"):
        betting_test([0.1, 0.2], null_mean=0.0)
    with pytest.raises(ValueError, match="non-negative"):
        betting_test([0.1, 0.2], null_mean=0.5, bets=[0.1, -0.1])
    with pytest.raises(ValueError, match="one entry per observation"):
        betting_log_wealth([0.1, 0.2, 0.3], null_mean=0.5, bets=[0.1, 0.1])


def test_agrapa_bets_use_only_the_past():
    rng = np.random.default_rng(3)
    x = _ic_like(rng, 300, mean=0.03)
    bets = agrapa_bets(x, 0.0, -1.0, 1.0)
    changed = x.copy()
    changed[150:] = -changed[150:]  # rewrite the future from observation 150 on
    bets_changed = agrapa_bets(changed, 0.0, -1.0, 1.0)
    # The bet on observation 150 is fixed before it is seen, so the first 151 bets are untouched
    np.testing.assert_array_equal(bets.to_numpy()[:151], bets_changed.to_numpy()[:151])
    assert not np.array_equal(bets.to_numpy()[151:], bets_changed.to_numpy()[151:])
    assert bets.iloc[0] == 0.0
    assert (bets >= 0.0).all() and (bets <= 0.5 / 0.5 + 1e-12).all()
    assert (agrapa_bets(x, 0.0, -1.0, 1.0, alternative="less") <= 0.0).all()


def test_mixture_is_the_average_capital_of_its_constant_bets():
    rng = np.random.default_rng(4)
    x = rng.uniform(0.0, 1.0, 200)
    m, c = 0.4, 0.5
    path = mixture_log_wealth(x, m, n_bets=2, max_fraction=c)
    lam = np.array([0.5, 1.0]) * c / m
    direct = np.mean([np.cumprod(1.0 + lam_j * (x - m)) for lam_j in lam], axis=0)
    np.testing.assert_allclose(np.exp(path.to_numpy()), direct, rtol=1e-10)
    two = mixture_log_wealth(x, m, alternative="two-sided", n_bets=2)
    down = mixture_log_wealth(x, m, alternative="less", n_bets=2)
    np.testing.assert_allclose(np.exp(two.to_numpy()), 0.5 * (np.exp(path.to_numpy()) + np.exp(down.to_numpy())))


# ---------------------------------------------------------------------------
# 2. The test: false alarms at any time, time to a decision
# ---------------------------------------------------------------------------


def test_false_alarms_stay_under_alpha_when_the_record_is_read_every_day():
    rng = np.random.default_rng(11)
    n, sims = 1500, 300
    ever = {"mixture": 0, "agrapa": 0}
    t_ever = 0
    for _ in range(sims):
        x = _ic_like(rng, n)
        for rule in ever:
            ever[rule] += betting_test(x, 0.0, -1.0, 1.0, bets=rule).rejected
        k = np.arange(1, n + 1)
        mean = np.cumsum(x) / k
        sd = np.sqrt(np.maximum(np.cumsum(x ** 2) / k - mean ** 2, 1e-12))
        t_ever += bool((mean[20:] / (sd[20:] / np.sqrt(k[20:])) > 1.645).any())
    # Ville's inequality: at most 5% of null records ever reach 20 (three standard errors of slack on 300 runs)
    assert ever["mixture"] / sims <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / sims)
    assert ever["agrapa"] / sims <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / sims)
    # The same records, with a one-sided 5% t-test read after every observation
    assert t_ever / sims > 0.25


def test_a_real_effect_is_found_in_about_the_time_the_arithmetic_gives():
    rng = np.random.default_rng(12)
    mean, sd, n = 0.012, 0.15, 6000
    theory = observations_to_decision(mean, sd)
    assert theory == pytest.approx(2.0 * math.log(20.0) * sd ** 2 / mean ** 2)
    first = []
    for _ in range(60):
        res = betting_test(np.clip(mean + sd * rng.standard_normal(n), -1.0, 1.0), 0.0, -1.0, 1.0)
        first.append(res.first_rejection if res.rejected else np.nan)
    found = np.mean(~np.isnan(first))
    assert found >= 0.9
    assert 0.5 * theory < np.nanmedian(first) < 2.5 * theory
    assert observations_to_decision(0.0, sd) == float("inf")
    assert observations_to_decision(-0.01, sd) == float("inf")


def test_result_object_and_sides():
    rng = np.random.default_rng(13)
    idx = pd.bdate_range("2026-01-01", periods=800)
    x = pd.Series(np.clip(-0.04 + 0.15 * rng.standard_normal(800), -1.0, 1.0), index=idx)
    x.iloc[[5, 17]] = np.nan  # a day without an observation is a day without a bet
    up = betting_test(x, 0.0, -1.0, 1.0, alternative="greater")
    down = betting_test(x, 0.0, -1.0, 1.0, alternative="less")
    both = betting_test(x, 0.0, -1.0, 1.0, alternative="two-sided")
    assert isinstance(up, AnytimeTest) and up.n == 798
    assert not up.rejected and up.first_rejection is None and up.e_value < 1.0
    assert up.p_value == pytest.approx(min(1.0, 1.0 / up.max_e_value))
    assert down.rejected and down.first_rejection in idx and down.p_value <= 0.05
    assert both.rejected and both.first_rejection >= down.first_rejection  # half the capital, later or equal
    # The path can only have reached the level on or before the day reported
    assert math.exp(down.log_wealth.loc[down.first_rejection]) >= 20.0 - 1e-9
    assert (np.exp(down.log_wealth.loc[: down.first_rejection].iloc[:-1]) < 20.0).all()
    summary = down.summary()
    assert summary["rejected"] is True and summary["threshold"] == 20.0 and summary["n"] == 798
    assert isinstance(summary["first_rejection"], str)
    # No observations: no evidence either way
    empty = betting_test([], 0.0, -1.0, 1.0)
    assert empty.n == 0 and empty.e_value == 1.0 and empty.p_value == 1.0 and not empty.rejected


# ---------------------------------------------------------------------------
# 3. The confidence sequence
# ---------------------------------------------------------------------------


def test_confidence_sequence_holds_the_mean_at_all_times_and_only_tightens():
    rng = np.random.default_rng(21)
    truth, sims, n = 0.0213, 120, 700  # a mean that falls between two grid points
    missed = 0
    for _ in range(sims):
        x = np.clip(truth + 0.12 * rng.standard_normal(n), -1.0, 1.0)
        band = betting_confidence_sequence(x, -1.0, 1.0, grid=200)
        missed += bool(((band["lower"] > truth) | (band["upper"] < truth)).any())
    assert missed / sims <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / sims)

    x = np.clip(truth + 0.12 * rng.standard_normal(1500), -1.0, 1.0)
    for rule in ("mixture", "agrapa"):
        band = betting_confidence_sequence(x, -1.0, 1.0, bets=rule)
        assert (band["lower"].diff().dropna() >= -1e-12).all() and (band["upper"].diff().dropna() <= 1e-12).all()
        assert (band["lower"] <= band["upper"]).all()
        assert band["lower"].iloc[0] == -1.0 and band["upper"].iloc[0] == 1.0  # one observation settles nothing
        last = band.iloc[-1]
        assert last["lower"] <= truth <= last["upper"]
        # About twice as wide as the interval of a single look at the end, never narrower
        half_fixed = 1.96 * 0.12 / math.sqrt(1500)
        assert 2 * half_fixed < last["upper"] - last["lower"] < 8 * half_fixed


def test_confidence_sequence_agrees_with_the_test():
    rng = np.random.default_rng(22)
    idx = pd.bdate_range("2025-01-01", periods=900)
    x = pd.Series(np.clip(0.05 + 0.12 * rng.standard_normal(900), -1.0, 1.0), index=idx)
    band = betting_confidence_sequence(x, -1.0, 1.0, alpha=0.10, grid=200)
    assert band.index.equals(idx)
    # The band at 10% uses a one-sided bettor at 5% for each candidate: zero has left it once that bettor wins
    res = betting_test(x, 0.0, -1.0, 1.0, alternative="greater", alpha=0.05)
    assert res.rejected
    assert band["lower"].loc[res.first_rejection] >= -0.01 - 1e-12  # zero is on the grid; the bound sits one step below
    assert band["lower"].iloc[-1] > 0.0
    with pytest.raises(ValueError):
        betting_confidence_sequence(x, -1.0, 1.0, bets="custom")

    # A fine grid where the mean is expected gives the same band to within its own steps, and reports the
    # bound of the variable while its outermost candidate still stands
    fine = betting_confidence_sequence(x, -1.0, 1.0, alpha=0.10, grid=np.linspace(-0.2, 0.2, 401))
    assert fine["lower"].iloc[0] == -1.0 and fine["upper"].iloc[0] == 1.0
    assert abs(fine["lower"].iloc[-1] - band["lower"].iloc[-1]) <= 0.011
    assert abs(fine["upper"].iloc[-1] - band["upper"].iloc[-1]) <= 0.011
    assert fine["lower"].iloc[-1] <= 0.05 <= fine["upper"].iloc[-1]
    assert fine["upper"].iloc[-1] - fine["lower"].iloc[-1] <= band["upper"].iloc[-1] - band["lower"].iloc[-1] + 1e-12
    with pytest.raises(ValueError, match="strictly between"):
        betting_confidence_sequence(x, -1.0, 1.0, grid=[-1.0, 0.0, 0.5])


# ---------------------------------------------------------------------------
# 4. Is risk under-predicted?
# ---------------------------------------------------------------------------


def test_variance_forecast_test_flags_under_predicted_risk_only():
    rng = np.random.default_rng(31)
    n, sims = 500, 150
    calibrated = under = 0
    days = []
    for _ in range(sims):
        vol = 0.01 * np.exp(0.4 * np.sin(np.arange(n) / 25.0))  # forecasts that move through time
        z = rng.standard_t(5, n) / math.sqrt(5.0 / 3.0)  # unit variance, fat tails
        calibrated += variance_forecast_test(vol * z, vol).rejected
        res = variance_forecast_test(1.3 * vol * z, vol)
        under += res.rejected
        days.append(res.n if not res.rejected else int(np.flatnonzero(res.log_wealth.to_numpy() >= math.log(20.0))[0]))
    assert calibrated / sims <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / sims)
    assert under / sims >= 0.95
    assert np.median(days) < 200  # 30% too little volatility shows within a year
    # Over-predicted risk gives no evidence of under-prediction
    over = variance_forecast_test(0.7 * 0.01 * rng.standard_normal(n), np.full(n, 0.01))
    assert not over.rejected and over.e_value < 1.0
    with pytest.raises(ValueError, match="cap"):
        variance_forecast_test([0.01], [0.01], cap=1.0)
    # Days without a forecast are skipped
    r = pd.Series([0.01, -0.02, 0.005, 0.0])
    v = pd.Series([0.01, np.nan, 0.0, 0.01])
    assert variance_forecast_test(r, v).n == 2
