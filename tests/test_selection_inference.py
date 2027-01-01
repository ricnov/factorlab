"""Tests of factorlab.research.selection_inference (inference on the best of several trials)."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.stats import norm, truncnorm

from factorlab.research.sharpe_statistics import sharpe_moments, sharpe_variance
from factorlab.research.selection_inference import (
    _projection_critical_value,
    _truncated_normal_cdf,
    _truncated_normal_sf,
    sharpe_vector_covariance,
    sharpe_winner_inference,
    winner_inference,
)


# --------------------------------------------------------------------------------- truncated normal
@pytest.mark.parametrize(
    "x, mu, sigma, lower, upper",
    [(0.3, 0.0, 1.0, -1.0, 2.0), (1.5, 2.0, 0.5, 1.0, np.inf), (-0.2, 0.4, 2.0, -np.inf, 0.1), (5.2, 0.0, 1.0, 5.0, 6.0)],
)
def test_truncated_normal_cdf_matches_scipy(x, mu, sigma, lower, upper):
    expected = truncnorm.cdf(x, (lower - mu) / sigma, (upper - mu) / sigma, loc=mu, scale=sigma)
    assert _truncated_normal_cdf(x, mu, sigma, lower, upper) == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_truncated_normal_cdf_is_stable_far_in_the_tails():
    # mean 60 standard deviations below the truncation range: the plain formula is 0 / 0
    lower, upper = 0.0, 1.0
    values = [_truncated_normal_cdf(x, -60.0, 1.0, lower, upper) for x in (0.001, 0.01, 0.05, 0.5)]
    assert all(0.0 < v <= 1.0 for v in values)
    assert values == sorted(values)
    # far in the tail the truncated normal is an exponential with rate (lower - mu) / sigma^2
    assert values[1] == pytest.approx(1.0 - np.exp(-0.01 * 60.0), rel=1e-3)
    # and decreasing in the mean, on both sides
    grid = np.linspace(-80.0, 80.0, 161)
    cdf = np.array([_truncated_normal_cdf(0.4, m, 1.0, lower, upper) for m in grid])
    assert np.all(np.diff(cdf) <= 1e-12)
    assert cdf[0] > 0.999 and cdf[-1] < 0.001


def test_truncated_normal_upper_tail_keeps_its_digits():
    for x, mu, sigma, lower, upper in [(0.3, 0.0, 1.0, -1.0, 2.0), (1.5, 2.0, 0.5, 1.0, np.inf), (5.2, 0.0, 1.0, 5.0, 6.0)]:
        expected = truncnorm.sf(x, (lower - mu) / sigma, (upper - mu) / sigma, loc=mu, scale=sigma)
        assert _truncated_normal_sf(x, mu, sigma, lower, upper) == pytest.approx(expected, rel=1e-9)
        assert _truncated_normal_sf(x, mu, sigma, lower, upper) + _truncated_normal_cdf(x, mu, sigma, lower, upper) == pytest.approx(1.0)
    # 12 and 30 standard deviations out, where one minus the distribution function is exactly zero
    for d in (8.5, 12.0, 30.0):
        assert _truncated_normal_sf(d, 0.0, 1.0, 0.0, np.inf) == pytest.approx(2.0 * norm.sf(d), rel=1e-9, abs=0.0)
    # with an upper point: P(xi >= 9 | 2 <= xi <= 9.01)
    expected = (norm.sf(9.0) - norm.sf(9.01)) / (norm.sf(2.0) - norm.sf(9.01))
    assert _truncated_normal_sf(9.0, 0.0, 1.0, 2.0, 9.01) == pytest.approx(expected, rel=1e-9, abs=0.0)
    assert _truncated_normal_sf(1.0, 0.0, 1.0, 2.0, 3.0) == 1.0 and _truncated_normal_sf(3.5, 0.0, 1.0, 2.0, 3.0) == 0.0


def test_projection_critical_value_one_trial_and_independent_trials():
    assert _projection_critical_value(np.array([[2.0]]), 0.95, 1000, 0) == pytest.approx(norm.ppf(0.975))
    k = 6
    exact = norm.ppf(0.5 + 0.95 ** (1.0 / k) / 2.0)       # P(max |xi_j| <= c) = (2 Phi(c) - 1)^k
    assert _projection_critical_value(np.eye(k) * 3.0, 0.95, 200_000, 1) == pytest.approx(exact, abs=0.02)
    # perfectly correlated trials are one trial
    assert _projection_critical_value(np.ones((k, k)), 0.95, 200_000, 1) == pytest.approx(norm.ppf(0.975), abs=0.02)


# --------------------------------------------------------------------------------- the general result
def test_single_trial_gives_the_usual_interval():
    out = winner_inference(np.array([1.3]), np.array([[0.25]]))
    low, high = 1.3 - norm.ppf(0.975) * 0.5, 1.3 + norm.ppf(0.975) * 0.5
    assert out["conditional_estimate"] == pytest.approx(1.3, abs=1e-9)
    assert (out["conditional_low"], out["conditional_high"]) == pytest.approx((low, high), abs=1e-8)
    assert out["hybrid_estimate"] == pytest.approx(1.3, abs=1e-9)
    assert (out["hybrid_low"], out["hybrid_high"]) == pytest.approx((low, high), abs=1e-8)
    assert out["p_value"] == pytest.approx(1.0 - norm.cdf(1.3 / 0.5), rel=1e-9)
    assert out["truncation_low"] == -np.inf and out["truncation_high"] == np.inf


def test_clear_winner_is_hardly_corrected():
    out = winner_inference(np.array([6.0, 0.0, -0.5, 0.2]), np.eye(4))
    assert out["winner"] == 0 and out["margin_se"] > 5.0
    assert out["conditional_estimate"] == pytest.approx(6.0, abs=1e-4)
    assert out["conditional_low"] == pytest.approx(out["naive_low"], abs=1e-3)
    # the hybrid spends beta on the projection interval, so it is a little wider than the usual one (1.99 against 1.96)
    assert out["naive_low"] - 0.05 < out["hybrid_low"] < out["naive_low"]
    assert out["naive_high"] < out["hybrid_high"] < out["naive_high"] + 0.05
    assert out["hybrid_estimate"] == pytest.approx(6.0, abs=1e-4)


def test_close_race_is_corrected_downwards_and_hybrid_is_bounded():
    out = winner_inference(np.array([2.00, 1.98, 1.0, 0.5]), np.eye(4))
    assert out["margin_se"] == pytest.approx(0.02, abs=1e-9)
    assert out["truncation_low"] == pytest.approx(1.98)
    # barely ahead: the conditional estimate is far below the estimate, the hybrid stays in the projection interval
    assert out["conditional_estimate"] < out["estimate"] - 10.0
    assert out["projection_low"] <= out["hybrid_low"] <= out["hybrid_estimate"] <= out["hybrid_high"] <= out["projection_high"]
    assert out["hybrid_estimate"] < out["estimate"]
    assert out["hybrid_high"] - out["hybrid_low"] <= out["projection_high"] - out["projection_low"] + 1e-9
    assert out["conditional_low"] <= out["conditional_estimate"] <= out["conditional_high"]


def test_truncation_bounds_keep_the_winner_the_winner():
    # variances 1 and 4, correlation 0.9: cov(0, 1) = 1.8 > var(0), so trial 0 wins only below an upper bound
    cov = np.array([[1.0, 1.8, 0.2], [1.8, 4.0, 0.0], [0.2, 0.0, 1.0]])
    x = np.array([1.0, 0.4, -0.3])
    out = winner_inference(x, cov)
    assert out["winner"] == 0
    assert np.isfinite(out["truncation_high"]) and np.isfinite(out["truncation_low"])
    assert out["truncation_low"] <= 1.0 <= out["truncation_high"]
    # move the winner's estimate along the direction that leaves Z unchanged: it stays the winner exactly inside the range
    z = x - cov[:, 0] / cov[0, 0] * x[0]
    for value, wins in [(out["truncation_low"] + 1e-6, True), (out["truncation_high"] - 1e-6, True),
                        (out["truncation_low"] - 1e-3, False), (out["truncation_high"] + 1e-3, False)]:
        moved = z + cov[:, 0] / cov[0, 0] * value
        assert (int(np.argmax(moved)) == 0) is wins


def _reference(x, sigma, lower, upper, target, half=None):
    """The mean at which the truncated normal distribution function at x equals target, by scipy alone."""
    def f(mu):
        lo, hi = (lower, upper) if half is None else (max(lower, mu - half), min(upper, mu + half))
        return truncnorm.cdf(x, (lo - mu) / sigma, (hi - mu) / sigma, loc=mu, scale=sigma) - target
    if half is None:
        return brentq(f, x - 40.0 * sigma, x + 40.0 * sigma, xtol=1e-13)
    return brentq(f, x - half + 1e-9, x + half - 1e-9, xtol=1e-13)


def test_a_rival_that_bounds_the_winner_from_above_enters_every_value():
    # variances 1 and 4, correlation 0.9: trial 0 wins only while its own estimate is below an upper point
    cov = np.array([[1.0, 1.8], [1.8, 4.0]])
    x = np.array([-1.0, -1.24])
    out = winner_inference(x, cov, null_value=-0.5)
    upper = (x[1] - 1.8 * x[0]) / (1.0 - 1.8)                   # Proposition 1 by hand: -0.7
    assert upper == pytest.approx(-0.7)
    assert out["winner"] == 0 and out["truncation_low"] == -np.inf
    assert out["truncation_high"] == pytest.approx(upper)
    # the margin is the distance to the nearer point, which here is the upper one, and the correction is upwards
    assert out["margin_se"] == pytest.approx(upper - x[0])
    assert out["margin_side"] == "above" and out["margin_trial"] == 1
    assert out["conditional_estimate"] > out["estimate"] and out["hybrid_estimate"] > out["estimate"]
    for key, target in [("conditional_estimate", 0.5), ("conditional_low", 0.975), ("conditional_high", 0.025)]:
        assert out[key] == pytest.approx(_reference(x[0], 1.0, -np.inf, upper, target), abs=1e-6)
    half = out["projection_high"] - out["estimate"]
    tail = (0.05 - 0.005) / (2.0 * (1.0 - 0.005))
    for key, target in [("hybrid_estimate", 0.5), ("hybrid_low", 1.0 - tail), ("hybrid_high", tail)]:
        assert out[key] == pytest.approx(_reference(x[0], 1.0, -np.inf, upper, target, half), abs=1e-6)
    assert out["p_value"] == pytest.approx(truncnorm.sf(x[0], -np.inf, upper + 0.5, loc=-0.5, scale=1.0), rel=1e-8)
    # an ordinary race is bounded from below and named so
    below = winner_inference(np.array([2.0, 1.5, 1.9]), np.eye(3))
    assert below["margin_side"] == "below" and below["margin_trial"] == 2 and below["margin_se"] == pytest.approx(0.1)


def test_p_value_tests_the_null_value_given_and_keeps_its_digits_far_out():
    out = winner_inference(np.array([2.0, 1.2, 0.1]), np.eye(3), null_value=0.7)
    assert out["p_value"] == pytest.approx(truncnorm.sf(2.0, 1.2 - 0.7, np.inf, loc=0.7, scale=1.0), rel=1e-9)
    assert out["p_value"] != pytest.approx(winner_inference(np.array([2.0, 1.2, 0.1]), np.eye(3))["p_value"], rel=0.05)
    far = winner_inference(np.array([12.0, 0.0]), np.eye(2))
    assert far["p_value"] == pytest.approx(2.0 * norm.sf(12.0), rel=1e-9, abs=0.0)      # 1 - cdf is exactly 0 here


def test_a_tie_for_first_place_warns_and_returns_the_limits():
    with pytest.warns(RuntimeWarning, match="tied with trial 1"):
        out = winner_inference(np.array([1.0, 1.0, 0.3]), np.eye(3))
    assert out["margin_se"] == 0.0 and out["p_value"] == 1.0
    assert out["conditional_estimate"] == -np.inf and out["conditional_high"] == -np.inf
    assert out["hybrid_low"] == out["hybrid_estimate"] == out["hybrid_high"] == out["projection_low"]
    # a tie against a rival that bounds from above: the same limits on the other side
    cov = np.array([[1.0, 1.8], [1.8, 4.0]])
    with pytest.warns(RuntimeWarning, match="tied"):
        up = winner_inference(np.array([0.0, 0.0]), cov)
    assert up["conditional_estimate"] == np.inf and up["hybrid_estimate"] == up["projection_high"] and up["p_value"] == 0.0
    # one rounding step away from the tie there is a result and no error from the root finder
    rng = np.random.default_rng(5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for _ in range(300):
            k = int(rng.integers(2, 6))
            a = rng.standard_normal((k, k + 2))
            c = a @ a.T
            x = rng.standard_normal(k)
            x[int(rng.integers(k))] = x.max() * (1.0 + float(rng.choice([0.0, 1e-16, -1e-16, 3e-16])))
            near = winner_inference(x, c, n_sims=1000)
            assert near["projection_low"] - 1e-9 <= near["hybrid_low"] <= near["hybrid_high"] <= near["projection_high"] + 1e-9


def test_results_do_not_depend_on_the_unit_or_the_level():
    x = np.array([0.50, 0.45, 0.10, -0.20])
    cov = np.diag([0.04, 0.05, 0.03, 0.06]) + 0.01
    base = winner_inference(x, cov)
    keys = ["conditional_estimate", "conditional_low", "conditional_high", "hybrid_estimate", "hybrid_low", "hybrid_high"]
    for scale in (1e-12, 1e-6, 1e9):
        out = winner_inference(x * scale, cov * scale ** 2)
        assert out["margin_se"] == pytest.approx(base["margin_se"], rel=1e-9)
        assert out["p_value"] == pytest.approx(base["p_value"], rel=1e-8)
        for key in keys[:3]:
            assert out[key] / scale == pytest.approx(base[key], rel=1e-8, abs=1e-9)
        for key in keys[3:]:                       # the simulated critical value may differ in its last digits
            assert out[key] / scale == pytest.approx(base[key], abs=0.02 * base["std_error"])
    # a race at a high level: the correction is the same as at level zero
    shifted = winner_inference(x + 1e6, cov, null_value=1e6)        # the inputs themselves keep ten digits of the gaps
    assert shifted["conditional_estimate"] - 1e6 == pytest.approx(base["conditional_estimate"], abs=1e-7)
    assert shifted["conditional_low"] - 1e6 == pytest.approx(base["conditional_low"], abs=1e-7)
    assert shifted["p_value"] == pytest.approx(base["p_value"], rel=1e-6)
    # an asymmetric covariance is refused whatever its unit
    bad = np.array([[1.0, 0.5], [0.1, 1.0]]) * 1e-14
    with pytest.raises(ValueError, match="symmetric"):
        winner_inference(np.array([1e-7, 2e-7]), bad)


def test_a_copy_of_the_winner_with_rounding_noise_does_not_enter_the_race():
    rng = np.random.default_rng(2)
    t_obs = 1500
    r = pd.DataFrame(rng.standard_normal((t_obs, 5)) * 0.01 + np.array([8e-4, 2e-4, 0.0, 1e-4, 3e-4]), columns=list("abcde"))
    plain = sharpe_winner_inference(r)
    stored = r.copy()
    stored["a_rounded"] = r["a"].round(6)           # the same trial read back from a file with six decimals
    with_copy = sharpe_winner_inference(stored)
    assert plain["n_copies"] == 0 and with_copy["n_copies"] == 1
    assert with_copy["winner"] in ("a", "a_rounded")
    for key in ("margin_se", "conditional_estimate", "p_value"):
        assert with_copy[key] == pytest.approx(plain[key], rel=5e-3, abs=5e-3)
    for key in ("hybrid_low", "hybrid_estimate", "hybrid_high"):
        assert with_copy[key] == pytest.approx(plain[key], abs=0.05 * plain["std_error"])
    # a real variant, correlated 0.999 with the winner, is a rival and not a copy
    variant = r.copy()
    variant["a_variant"] = r["a"] + rng.standard_normal(t_obs) * 0.01 * 0.045
    assert sharpe_winner_inference(variant)["n_copies"] == 0


def test_the_simulated_critical_value_follows_the_seed_and_has_enough_draws():
    x, cov = np.array([2.0, 1.9, 1.0, 0.5, 0.2]), np.eye(5)
    one = winner_inference(x, cov, random_state=1)
    assert winner_inference(x, cov, random_state=1)["projection_low"] == one["projection_low"]
    other = winner_inference(x, cov, random_state=2)
    assert other["projection_low"] != one["projection_low"]
    assert other["projection_low"] == pytest.approx(one["projection_low"], abs=0.05)
    assert np.isfinite(winner_inference(x, cov, random_state=None)["hybrid_estimate"])
    # a small n_sims is raised to 50 / beta draws: the bound is then close to the exact one, not a sample maximum
    exact = norm.ppf(0.5 + (1.0 - 1e-4) ** (1.0 / 5) / 2.0)
    small = winner_inference(x, cov, alpha=1e-3, n_sims=1000)
    assert (small["projection_high"] - small["estimate"]) == pytest.approx(exact, abs=0.1)
    with pytest.raises(ValueError, match="simulated draws"):
        winner_inference(x, cov, alpha=1e-6)


def test_labels_are_aligned_and_results_scale():
    est = pd.Series({"a": 0.2, "b": 1.1, "c": 0.9})
    cov = pd.DataFrame([[1.0, 0.3, 0.1], [0.3, 0.5, 0.2], [0.1, 0.2, 0.8]], index=list("abc"), columns=list("abc")) / 10.0
    out = winner_inference(est, cov)
    shuffled = winner_inference(est, cov.loc[["c", "a", "b"], ["c", "a", "b"]])
    assert out["winner"] == "b" and shuffled["winner"] == "b"
    keys = ["conditional_estimate", "conditional_low", "conditional_high", "hybrid_estimate", "hybrid_low", "hybrid_high", "p_value"]
    assert [shuffled[k] for k in keys] == pytest.approx([out[k] for k in keys], rel=1e-9)
    scaled = winner_inference(est * 4.0, cov * 16.0)
    for k in keys[:-1]:
        assert scaled[k] == pytest.approx(4.0 * out[k], rel=1e-6)
    assert scaled["p_value"] == pytest.approx(out["p_value"], rel=1e-6)


def test_input_errors():
    with pytest.raises(ValueError, match="2 x 2"):
        winner_inference(np.array([1.0, 2.0]), np.eye(3))
    with pytest.raises(ValueError, match="finite"):
        winner_inference(np.array([1.0, np.nan]), np.eye(2))
    with pytest.raises(ValueError, match="symmetric"):
        winner_inference(np.array([1.0, 2.0]), np.array([[1.0, 0.5], [0.1, 1.0]]))
    with pytest.raises(ValueError, match="zero variance"):
        winner_inference(np.array([1.0, 2.0]), np.array([[1.0, 0.0], [0.0, 0.0]]))
    with pytest.raises(ValueError, match="beta"):
        winner_inference(np.array([1.0, 2.0]), np.eye(2), alpha=0.05, beta=0.05)
    with pytest.raises(ValueError, match="alpha"):
        winner_inference(np.array([1.0, 2.0]), np.eye(2), alpha=1.0)
    with pytest.raises(ValueError, match="null_value"):
        winner_inference(np.array([1.0, 2.0]), np.eye(2), null_value=np.nan)
    # correlations of -0.9 among three trials, and a correlation of 2: not covariance matrices
    with pytest.raises(ValueError, match="positive semi-definite"):
        winner_inference(np.array([1.0, 2.0, 0.5]), np.full((3, 3), -0.9) + 1.9 * np.eye(3))
    with pytest.raises(ValueError, match="positive semi-definite"):
        winner_inference(np.array([1.0, 2.0]), np.array([[1.0, 2.0], [2.0, 1.0]]))


@pytest.mark.parametrize("rho, means", [(0.0, np.zeros(5)), (0.5, np.array([0.5, 0.0, 0.0, -0.5, 0.3]))])
def test_coverage_given_selection_in_simulation(rho, means):
    """The naive interval under-covers; the conditional one covers given any winner; the hybrid covers overall."""
    k = means.size
    cov = np.full((k, k), rho) + (1.0 - rho) * np.eye(k)
    chol = np.linalg.cholesky(cov)
    rng = np.random.default_rng(12)
    n = 3000
    rows = []
    for _ in range(n):
        x = means + chol @ rng.standard_normal(k)
        out = winner_inference(x, cov, n_sims=2000, random_state=3)
        truth = means[out["winner"]]
        rows.append((
            out["winner"],
            out["naive_low"] <= truth <= out["naive_high"],
            out["conditional_low"] <= truth <= out["conditional_high"],
            out["hybrid_low"] <= truth <= out["hybrid_high"],
            out["conditional_estimate"] >= truth,
            out["hybrid_estimate"] >= truth,
            out["estimate"] >= truth,
            out["hybrid_high"] - out["hybrid_low"] <= out["projection_high"] - out["projection_low"] + 1e-9,
        ))
    table = pd.DataFrame(rows, columns=["winner", "naive", "cond", "hybrid", "cond_above", "hybrid_above", "naive_above", "shorter"])
    naive, cond, hybrid, cond_above, hybrid_above, naive_above, shorter = table.drop(columns="winner").mean()
    # given each winner, not only pooled over the winners: every trial that wins often enough is checked on its own
    by_winner = table.groupby("winner")[["cond", "cond_above"]].agg(["mean", "size"])
    often = by_winner[by_winner[("cond", "size")] >= 200]
    assert len(often) >= 2
    for _, row in often.iterrows():
        wins = row[("cond", "size")]
        assert row[("cond", "mean")] == pytest.approx(0.95, abs=3.5 * np.sqrt(0.95 * 0.05 / wins))
        assert row[("cond_above", "mean")] == pytest.approx(0.5, abs=3.5 * np.sqrt(0.25 / wins))
    assert cond == pytest.approx(0.95, abs=0.014)               # standard error 0.004
    assert 0.93 <= hybrid <= 0.975
    assert cond_above == pytest.approx(0.5, abs=0.032)           # median-unbiased; standard error 0.009
    assert hybrid_above == pytest.approx(0.5, abs=0.05)
    assert naive_above > 0.6                                     # the plain estimate is biased upwards
    assert shorter == 1.0
    if rho == 0.0:
        assert naive < 0.92                                      # 0.975 ** 5 = 0.88 for five equal trials


# --------------------------------------------------------------------------------- Sharpe ratios
def test_sharpe_covariance_matches_the_closed_forms():
    rng = np.random.default_rng(5)
    t = 4000
    common = rng.standard_normal(t)
    r = pd.DataFrame({
        "a": 0.05 + 0.6 * common + 0.8 * rng.standard_normal(t),
        "b": 0.00 + 0.6 * common + 0.8 * rng.standard_normal(t),
        "c": 0.10 + rng.standard_normal(t),
    }) * 0.01
    sr, cov = sharpe_vector_covariance(r, lags=0)
    assert sr["a"] == pytest.approx(r["a"].mean() / r["a"].std(ddof=1))
    # normal returns: variance (1 + SR^2 / 2) / T, covariance of two Sharpe ratios near zero: correlation / T
    for name in r.columns:
        assert cov.loc[name, name] == pytest.approx((1.0 + sr[name] ** 2 / 2.0) / t, rel=0.08)
    assert cov.loc["a", "b"] == pytest.approx(r["a"].corr(r["b"]) / t, rel=0.1)
    assert abs(cov.loc["a", "c"]) < 0.06 / t
    assert np.linalg.eigvalsh(cov.to_numpy()).min() > -1e-15


def test_sharpe_covariance_agrees_with_the_moment_formula_for_skewed_fat_tailed_returns():
    rng = np.random.default_rng(8)
    t = 6000
    x = pd.Series(0.08 + (rng.exponential(1.0, t) - 1.0) * -0.7 + 0.5 * rng.standard_t(6, t))   # negative skew, fat tails
    sr, cov = sharpe_vector_covariance(x.to_frame("x"), lags=0)
    m = sharpe_moments(x)
    expected = sharpe_variance(m["sharpe"], m["n_obs"], m["skew"], m["kurtosis"], 0.0)
    assert cov.iloc[0, 0] == pytest.approx(expected, rel=0.01)
    assert m["skew"] < -0.3 and m["kurtosis"] > 4.0
    assert cov.iloc[0, 0] > (1.0 + sr.iloc[0] ** 2 / 2.0) / t      # larger than the normal formula


def test_sharpe_covariance_sees_serial_correlation():
    rng = np.random.default_rng(2)
    t = 5000
    e = rng.standard_normal(t)
    ar = np.zeros(t)
    for i in range(1, t):
        ar[i] = 0.3 * ar[i - 1] + e[i]
    frame = pd.DataFrame({"ar": ar + 0.02})
    plain = sharpe_vector_covariance(frame, lags=0)[1].iloc[0, 0]
    hac = sharpe_vector_covariance(frame)[1].iloc[0, 0]
    assert hac > 1.4 * plain            # (1 + rho) / (1 - rho) = 1.86 in the limit; Newey-West with few lags gets most of it


def test_sharpe_covariance_errors():
    frame = pd.DataFrame(np.random.default_rng(0).standard_normal((100, 2)), columns=["a", "b"])
    with pytest.raises(TypeError):
        sharpe_vector_covariance(frame.to_numpy())
    with pytest.raises(ValueError, match="common|every trial"):
        sharpe_vector_covariance(frame.iloc[:20])
    flat = frame.assign(c=0.01)
    with pytest.raises(ValueError, match="constant"):
        sharpe_vector_covariance(flat)
    with pytest.raises(ValueError, match="lags"):
        sharpe_vector_covariance(frame, lags=-1)


def test_sharpe_winner_among_noise_is_not_distinguishable_from_zero():
    rng = np.random.default_rng(21)
    dates = pd.bdate_range("2016-01-04", periods=2520)
    r = pd.DataFrame(rng.standard_normal((2520, 40)) * 0.01, index=dates, columns=[f"t{i}" for i in range(40)])
    out = sharpe_winner_inference(r, n_sims=20_000)
    assert out["estimate"] > 0.5                       # the best of 40 pure-noise trials looks like a strategy
    assert out["naive_low"] > -0.2                     # and its usual interval hardly reaches zero
    assert out["hybrid_estimate"] < out["estimate"]
    assert out["hybrid_low"] < 0.0 < out["hybrid_high"]
    assert out["p_value"] > 0.05
    assert out["n_obs"] == 2520 and out["n_trials"] == 40
    assert out["runner_up"] != out["winner"] and out["runner_up"] in r.columns


def test_sharpe_winner_with_one_real_strategy_is_recognised():
    rng = np.random.default_rng(22)
    dates = pd.bdate_range("2016-01-04", periods=2520)
    r = pd.DataFrame(rng.standard_normal((2520, 40)) * 0.01, index=dates, columns=[f"t{i}" for i in range(40)])
    r["t7"] += 0.01 * 2.0 / np.sqrt(252)               # annual Sharpe ratio 2
    out = sharpe_winner_inference(r, n_sims=20_000)
    assert out["winner"] == "t7"
    assert out["margin_se"] > 2.5
    assert out["hybrid_estimate"] == pytest.approx(out["estimate"], abs=0.1)
    assert out["hybrid_low"] > 0.8
    assert out["p_value"] < 1e-4
    # annual units: the standard error of an annual Sharpe ratio over ten years is about sqrt(1 / 10)
    assert out["std_error"] == pytest.approx(np.sqrt((1.0 + out["estimate"] ** 2 / 2.0 / 252.0) / 10.0), rel=0.1)


def test_registry_reports_the_winner_with_its_name():
    from factorlab.research import TrialRegistry, sharpe_winner_inference, winner_inference  # noqa: F401

    rng = np.random.default_rng(5)
    index = pd.bdate_range("2018-01-01", periods=900)
    reg = TrialRegistry(ann_factor=252)
    series = {}
    for i, drift in enumerate((0.0, 0.0002, 0.0012, 0.0004)):
        series[f"variant_{i}"] = pd.Series(rng.normal(drift, 0.01, len(index)), index=index)
        reg.log(series[f"variant_{i}"], name=f"variant_{i}", params={"i": i})
    out = reg.winner_inference()
    direct = sharpe_winner_inference(reg.returns_matrix("inner"), ann_factor=252)
    assert out["winner_name"] == "variant_2"
    assert out["runner_up_name"] in {"variant_0", "variant_1", "variant_3"}
    assert out["hybrid_estimate"] == pytest.approx(direct["hybrid_estimate"])
    assert out["hybrid_low"] <= out["hybrid_estimate"] <= out["hybrid_high"]
    assert out["n_trials"] == 4
    with pytest.raises(ValueError):
        solo = TrialRegistry()
        solo.log(series["variant_0"], name="only")
        solo.winner_inference()
