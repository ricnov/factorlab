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


def test_sharpe_covariance_is_the_average_product_of_the_influence_functions_over_the_sample_size():
    rng = np.random.default_rng(6)
    t = 300
    r = pd.DataFrame(rng.standard_normal((t, 3)) * 0.01 + [0.001, 0.0, -0.0005], columns=list("abc"))
    z = (r - r.mean()) / r.std(ddof=1)
    sr = r.mean() / r.std(ddof=1)
    psi = z - 0.5 * sr * (z ** 2 - 1.0)
    psi = psi - psi.mean()
    _, cov = sharpe_vector_covariance(r, lags=0)
    assert np.allclose(cov.to_numpy(), psi.to_numpy().T @ psi.to_numpy() / t / t, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("t, lags", [(250, 4), (1000, 6), (3000, 8)])
def test_the_default_number_of_lags_grows_slowly_with_the_sample(t, lags):
    rng = np.random.default_rng(t)
    r = pd.DataFrame(_ar_columns(rng, t, 2, 0.2, 0.3) * 0.01 + 0.0004)
    default = sharpe_vector_covariance(r)[1].to_numpy()
    assert np.array_equal(default, sharpe_vector_covariance(r, lags=lags)[1].to_numpy())      # floor(4 (T / 100) ** (2 / 9))
    for other in (lags - 1, lags + 1):
        assert not np.allclose(default, sharpe_vector_covariance(r, lags=other)[1].to_numpy(), rtol=1e-9)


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


def _ar_columns(rng, t, k, phi, rho):
    """Unit-variance AR(1) columns whose shocks are correlated ``rho``."""
    shocks = rng.standard_normal((t, k)) @ np.linalg.cholesky(np.full((k, k), rho) + (1.0 - rho) * np.eye(k)).T
    x = np.empty_like(shocks)
    x[0] = shocks[0]
    for i in range(1, t):
        x[i] = phi * x[i - 1] + np.sqrt(1.0 - phi ** 2) * shocks[i]
    return x


def test_sharpe_covariance_uses_only_the_dates_common_to_all_trials():
    rng = np.random.default_rng(31)
    dates = pd.bdate_range("2019-01-01", periods=400)
    r = pd.DataFrame(rng.standard_normal((400, 3)) * 0.01 + 0.0005, index=dates, columns=["a", "late", "gap"])
    r.iloc[:120, 1] = np.nan                        # a late starter
    r.iloc[200:230, 2] = np.nan                     # a gap
    clean = r.dropna(how="any")
    assert len(clean) == 250
    sr, cov = sharpe_vector_covariance(r)
    sr_clean, cov_clean = sharpe_vector_covariance(clean)
    assert np.allclose(sr, sr_clean, rtol=1e-12) and np.allclose(cov, cov_clean, rtol=1e-12)
    assert sr["a"] == pytest.approx(clean["a"].mean() / clean["a"].std(ddof=1))       # not the 400 rows of "a"
    assert cov.loc["a", "a"] == pytest.approx(1.0 / 250, rel=0.25)                     # and divided by 250, not 400
    out = sharpe_winner_inference(r, n_sims=20_000)
    assert out["n_obs"] == 250
    assert out["hybrid_estimate"] == pytest.approx(sharpe_winner_inference(clean, n_sims=20_000)["hybrid_estimate"], rel=1e-9)


@pytest.mark.parametrize("prewhiten", [True, False])
@pytest.mark.parametrize("kind", ["persistent", "reverting"])
def test_sharpe_covariance_is_positive_semidefinite_with_lags_and_many_trials(prewhiten, kind):
    # 40 trials on 120 days: a lag sum without declining weights has negative eigenvalues here, above all when returns
    # revert (first differences of noise, whose long-run variance is zero)
    rng = np.random.default_rng(32)
    if kind == "persistent":
        r = pd.DataFrame(_ar_columns(rng, 120, 40, 0.3, 0.2) * 0.01 + 0.001)
    else:
        r = pd.DataFrame(np.diff(rng.standard_normal((121, 40)), axis=0) * 0.01 + 0.001)
    _, cov = sharpe_vector_covariance(r, prewhiten=prewhiten)
    eig = np.linalg.eigvalsh(cov.to_numpy())
    assert eig[0] > -1e-10 * eig[-1]
    _, plain = sharpe_vector_covariance(r, lags=0)
    assert not np.allclose(cov, plain, rtol=0.05)            # the lags were used


def _long_run_entry_by_entry(u, lags):
    n, k = u.shape
    out = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            total = sum(u[s, i] * u[s, j] for s in range(n))
            for lag in range(1, lags + 1):
                cross = sum(u[s, i] * u[s - lag, j] + u[s, j] * u[s - lag, i] for s in range(lag, n))
                total += (1.0 - lag / (lags + 1.0)) * cross
            out[i, j] = total / n
    return out


def test_sharpe_covariance_equals_a_long_run_covariance_computed_entry_by_entry():
    rng = np.random.default_rng(42)
    t = 150
    r = pd.DataFrame(_ar_columns(rng, t, 3, 0.3, 0.4) * 0.01 + 0.0005)
    x = r.to_numpy()
    sr = x.mean(axis=0) / x.std(axis=0, ddof=1)
    z = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    psi = z - 0.5 * sr * (z ** 2 - 1.0)
    psi = psi - psi.mean(axis=0)
    _, plain = sharpe_vector_covariance(r, lags=3, prewhiten=False)
    assert np.allclose(plain, _long_run_entry_by_entry(psi, 3) / t, rtol=1e-10, atol=0.0)
    phi = np.array([np.sum(psi[1:, i] * psi[:-1, i]) / np.sum(psi[:-1, i] ** 2) for i in range(3)])
    resid = psi[1:] - phi * psi[:-1]
    resid = resid - resid.mean(axis=0)
    expected = _long_run_entry_by_entry(resid, 3) / np.outer(1.0 - phi, 1.0 - phi) / t
    _, filtered = sharpe_vector_covariance(r, lags=3)
    assert np.allclose(filtered, expected, rtol=1e-10, atol=0.0)
    assert not np.allclose(filtered, plain, rtol=0.01)


def test_sharpe_covariance_sees_a_trial_that_follows_another_with_a_delay():
    rng = np.random.default_rng(33)
    t = 4000
    a = rng.standard_normal(t + 1)
    r = pd.DataFrame({"first": a[1:], "day_late": 0.8 * a[:-1] + 0.6 * rng.standard_normal(t)}) * 0.01 + 0.0004
    _, same = sharpe_vector_covariance(r, lags=0)
    _, long = sharpe_vector_covariance(r, lags=4, prewhiten=False)
    _, filtered = sharpe_vector_covariance(r, lags=4)
    assert abs(same.loc["first", "day_late"]) < 0.06 / t     # unrelated within a day
    # Bartlett weight of lag 1 with 4 lags is 0.8, times the correlation of 0.8 at that lag
    assert long.loc["first", "day_late"] == pytest.approx(0.8 * 0.8 / t, rel=0.12)
    assert filtered.loc["first", "day_late"] == pytest.approx(0.8 * 0.8 / t, rel=0.15)
    assert long.loc["first", "first"] == pytest.approx(1.0 / t, rel=0.12)


def test_the_filter_recovers_what_a_few_lags_miss_and_is_limited():
    rng = np.random.default_rng(34)
    t = 6000
    frame = pd.DataFrame({"ar": _ar_columns(rng, t, 1, 0.3, 0.0)[:, 0] * 0.01 + 0.0002})
    plain = sharpe_vector_covariance(frame, lags=0)[1].iloc[0, 0]
    lags_only = sharpe_vector_covariance(frame, prewhiten=False)[1].iloc[0, 0]
    filtered = sharpe_vector_covariance(frame)[1].iloc[0, 0]
    assert filtered / plain == pytest.approx(1.3 / 0.7, rel=0.08)          # (1 + rho) / (1 - rho) = 1.86
    assert 1.03 * lags_only < filtered                                      # Bartlett weights alone reach 1.74
    assert sharpe_vector_covariance(frame, lags=0, prewhiten=True)[1].iloc[0, 0] == plain   # no lags, no filter
    # strong serial correlation: the filter still recovers the factor (1 + 0.8) / (1 - 0.8) = 9, the lags alone about 5.4
    strong = pd.DataFrame({"ar": _ar_columns(rng, t, 1, 0.8, 0.0)[:, 0] * 0.01 + 0.0002})
    base = sharpe_vector_covariance(strong, lags=0)[1].iloc[0, 0]
    assert 7.0 < sharpe_vector_covariance(strong)[1].iloc[0, 0] / base < 11.0
    assert sharpe_vector_covariance(strong, prewhiten=False)[1].iloc[0, 0] / base < 6.5
    # a nearly integrated series: the coefficient of the filter stops at 0.97, so the scaling back stops at (1 / 0.03) ** 2
    walk = pd.DataFrame({"slow": _ar_columns(rng, 3000, 1, 0.999, 0.0)[:, 0]})
    one_lag = sharpe_vector_covariance(walk, lags=1)[1].iloc[0, 0]
    resid_var = float(np.var(np.diff(walk["slow"].to_numpy()) + 0.03 * walk["slow"].to_numpy()[:-1]))
    assert one_lag < 3.0 * resid_var / walk["slow"].var() / 0.03 ** 2 / 3000


def test_runner_up_is_the_second_best_and_never_the_winner():
    rng = np.random.default_rng(35)
    dates = pd.bdate_range("2017-01-02", periods=1500)
    base = pd.DataFrame(rng.standard_normal((1500, 5)) * 0.01, index=dates, columns=list("abcde"))
    base = base - base.mean()
    base["c"] += 0.0012
    base["e"] += 0.0007
    out = sharpe_winner_inference(base, n_sims=20_000)
    ranked = (base.mean() / base.std()).sort_values(ascending=False).index
    assert (out["winner"], out["runner_up"]) == (ranked[0], ranked[1]) == ("c", "e")
    # the same returns logged twice: the copy is the runner-up whichever comes first, never the winner itself
    for names in (["c", "twin", "a", "b"], ["a", "twin", "b", "c"], ["twin", "a", "c", "b"]):
        frame = base.assign(twin=base["c"])[names]
        res = sharpe_winner_inference(frame, n_sims=20_000)
        assert {res["winner"], res["runner_up"]} == {"c", "twin"}
        assert res["n_copies"] == 1
    assert sharpe_winner_inference(base[["c"]], n_sims=20_000)["runner_up"] is None
    # among many trials a sort does not keep the order of equal values: with the copy in these places it names the
    # winner as its own runner-up
    many = pd.DataFrame(np.random.default_rng(35).standard_normal((300, 40)) * 0.01, columns=[f"t{i}" for i in range(40)])
    many = many - many.mean()
    many["t7"] += 0.002
    for place in (0, 5, 6, 20, 40):
        columns = list(many.columns)
        columns.insert(place, "twin")
        res = sharpe_winner_inference(many.assign(twin=many["t7"])[columns], n_sims=20_000)
        assert {res["winner"], res["runner_up"]} == {"t7", "twin"}, place


def test_sharpe_winner_passes_its_arguments_on_in_annual_units():
    rng = np.random.default_rng(36)
    r = pd.DataFrame(_ar_columns(rng, 700, 6, 0.15, 0.3) * 0.02 + np.linspace(0.0, 0.002, 6))
    out = sharpe_winner_inference(r, alpha=0.10, ann_factor=52, lags=0, null_value=0.6, beta=0.02, n_sims=30_000, random_state=4)
    sr, cov = sharpe_vector_covariance(r, lags=0)
    direct = winner_inference(sr * np.sqrt(52), cov * 52, alpha=0.10, null_value=0.6, beta=0.02, n_sims=30_000, random_state=4)
    for key in ("estimate", "std_error", "naive_low", "hybrid_low", "hybrid_estimate", "hybrid_high", "conditional_low",
                "projection_high", "p_value", "truncation_low", "margin_se"):
        assert out[key] == pytest.approx(direct[key], rel=1e-10), key
    usual = sharpe_winner_inference(r, ann_factor=52, lags=0, n_sims=30_000, random_state=4)
    assert usual["naive_high"] - usual["naive_low"] > out["naive_high"] - out["naive_low"]     # 95% against 90%
    assert usual["p_value"] < out["p_value"]                                                   # null 0 against null 0.6
    assert usual["projection_high"] != pytest.approx(out["projection_high"], rel=1e-3)         # beta
    with_lags = sharpe_winner_inference(r, ann_factor=52, n_sims=30_000, random_state=4)
    assert with_lags["std_error"] > 1.05 * usual["std_error"]                                  # lags
    assert sharpe_winner_inference(r, ann_factor=52, prewhiten=False, n_sims=30_000, random_state=4)["std_error"] != pytest.approx(
        with_lags["std_error"], rel=1e-4)
    for dependence in ("auto", "same_period", "long_run"):
        with pytest.raises(ValueError, match="at least 701"):
            sharpe_winner_inference(r, min_periods=701, dependence=dependence)


def test_same_period_dependence_is_the_one_period_matrix_at_the_winners_long_run_level():
    rng = np.random.default_rng(37)
    r = pd.DataFrame(_ar_columns(rng, 900, 8, 0.25, 0.5) * 0.01 + 0.0003, columns=[f"v{i}" for i in range(8)])
    sr, long = sharpe_vector_covariance(r)
    _, same = sharpe_vector_covariance(r, lags=0)
    w = sr.idxmax()
    assert long.loc[w, w] > 1.3 * same.loc[w, w]
    out = sharpe_winner_inference(r, dependence="same_period", n_sims=30_000)
    assert out["n_long_run"] == 0
    by_hand = winner_inference(sr * np.sqrt(252), same * (long.loc[w, w] / same.loc[w, w]) * 252, n_sims=30_000)
    full = winner_inference(sr * np.sqrt(252), long * 252, n_sims=30_000)
    for key in ("std_error", "hybrid_low", "hybrid_estimate", "hybrid_high", "truncation_low", "margin_se", "p_value"):
        assert out[key] == pytest.approx(by_hand[key], rel=1e-10), key
    assert out["std_error"] == pytest.approx(full["std_error"], rel=1e-12)          # the winner's own error is the long-run one
    assert out["truncation_low"] != pytest.approx(full["truncation_low"], rel=1e-6)
    everything = sharpe_winner_inference(r, dependence="long_run", n_sims=30_000)
    assert everything["truncation_low"] == pytest.approx(full["truncation_low"], rel=1e-10)
    assert everything["n_long_run"] == 7
    # without lags there is one covariance only
    flat = [sharpe_winner_inference(r, lags=0, dependence=d, n_sims=30_000) for d in ("auto", "same_period", "long_run")]
    assert flat[0]["hybrid_low"] == flat[1]["hybrid_low"] == flat[2]["hybrid_low"]
    with pytest.raises(ValueError, match="dependence"):
        sharpe_winner_inference(r, dependence="none")


def test_near_copies_do_not_move_the_winner_up():
    # thirty variants of one strategy, correlated 0.995, one year: with every entry from the long-run covariance the
    # noise of the lag terms files some variant as a bound from above, and the corrected value can exceed the estimate
    flipped = moved_up = from_long_run = 0
    for seed in range(12):
        rng = np.random.default_rng(100 + seed)
        r = pd.DataFrame(_ar_columns(rng, 250, 30, 0.0, 0.995) * 0.01 + 0.0006)
        for dependence in ("auto", "same_period"):
            out = sharpe_winner_inference(r, dependence=dependence, n_sims=20_000)
            assert not np.isfinite(out["truncation_high"])
            assert out["margin_side"] == "below"
            assert out["hybrid_estimate"] <= out["estimate"] + 1e-9
            assert out["conditional_estimate"] <= out["estimate"] + 1e-9
            assert dependence == "auto" or out["n_long_run"] == 0
            from_long_run += out["n_long_run"]
        long = sharpe_winner_inference(r, dependence="long_run", n_sims=20_000)
        flipped += bool(np.isfinite(long["truncation_high"]))
        moved_up += bool(long["hybrid_estimate"] > long["estimate"] + 1e-9)
    assert flipped >= 8 and moved_up >= 1
    assert from_long_run <= 0.02 * 12 * 29           # the rule per rival lets few of the 348 rivals in by chance


def test_a_trial_that_follows_the_winner_with_a_delay_is_closer_to_it_under_long_run_dependence():
    rng = np.random.default_rng(38)
    t = 3000
    a = rng.standard_normal(t + 1)
    r = pd.DataFrame({"first": a[1:] + 0.045, "day_late": 0.8 * a[:-1] + 0.6 * rng.standard_normal(t) + 0.03}) * 0.01
    same = sharpe_winner_inference(r, dependence="same_period", n_sims=20_000)
    long = sharpe_winner_inference(r, dependence="long_run", n_sims=20_000)
    assert same["winner"] == long["winner"] == "first"
    # the rival's Sharpe ratio moves about 0.6 for one with the winner's over time and not at all within a day, so its
    # gap counts for 1 / (1 - 0.6) times as much
    assert long["margin_se"] > 1.8 * same["margin_se"]
    assert same["std_error"] == pytest.approx(long["std_error"], rel=1e-12)
    # the default sees that the lags matter for this rival and reads it from the long-run covariance
    auto = sharpe_winner_inference(r, n_sims=20_000)
    assert auto["n_long_run"] == 1
    for key in ("truncation_low", "margin_se", "conditional_estimate", "conditional_low", "p_value", "std_error"):
        assert auto[key] == pytest.approx(long[key], rel=1e-9), key


def test_a_slow_rival_bounds_a_fast_winner_from_above_and_the_default_sees_it():
    # three slow trials (autocorrelation 0.4) and three fast ones with shocks correlated 0.8: over time a slow trial's
    # Sharpe ratio moves 0.8 * sqrt(1 - 0.16) / 0.6 = 1.22 for one with a fast one's, within a day 0.73 for one
    rng = np.random.default_rng(43)
    t, k = 2000, 6
    shocks = rng.standard_normal((t, k)) @ np.linalg.cholesky(np.full((k, k), 0.8) + 0.2 * np.eye(k)).T
    x = shocks.copy()
    for i in range(1, t):
        x[i, :3] = 0.4 * x[i - 1, :3] + np.sqrt(1.0 - 0.16) * shocks[i, :3]
    x = x - x.mean(axis=0)
    x[:, 4] += 0.06                                              # a fast trial wins
    r = pd.DataFrame(x * 0.01, columns=["slow0", "slow1", "slow2", "fast0", "fast1", "fast2"])
    auto = sharpe_winner_inference(r, n_sims=20_000)
    same = sharpe_winner_inference(r, dependence="same_period", n_sims=20_000)
    long = sharpe_winner_inference(r, dependence="long_run", n_sims=20_000)
    assert auto["winner"] == "fast1"
    assert not np.isfinite(same["truncation_high"])
    assert np.isfinite(long["truncation_high"]) and np.isfinite(auto["truncation_high"])
    assert auto["n_long_run"] >= 3                               # the three slow rivals at least
    sr, cov = sharpe_vector_covariance(r)
    _, one = sharpe_vector_covariance(r, lags=0)
    assert (cov.loc[["slow0", "slow1", "slow2"], "fast1"] > cov.loc["fast1", "fast1"]).all()
    assert (one.loc[["slow0", "slow1", "slow2"], "fast1"] < one.loc["fast1", "fast1"]).all()
    # the bound from above is the long-run one: the nearest of (x_j - b_j x_w) / (1 - b_j) over the slow rivals
    b = cov.loc[["slow0", "slow1", "slow2"], "fast1"] / cov.loc["fast1", "fast1"]
    bounds = (sr[b.index] - b * sr["fast1"]) / (1.0 - b) * np.sqrt(252)
    assert auto["truncation_high"] == pytest.approx(bounds.min(), rel=1e-9)
    assert auto["truncation_high"] == pytest.approx(long["truncation_high"], rel=1e-9)


def test_the_rule_per_rival_takes_each_covariance_from_the_side_its_test_names():
    from factorlab.research.selection_inference import _lag_part_statistics

    rng = np.random.default_rng(44)
    t = 1200
    a = rng.standard_normal(t + 1)
    frame = pd.DataFrame({
        "lead": a[1:] + 0.07,
        "late": 0.8 * a[:-1] + 0.6 * rng.standard_normal(t) + 0.02,        # follows the winner by a day
        "twin": a[1:] + 0.1 * rng.standard_normal(t) + 0.04,               # a near-copy
        "other": rng.standard_normal(t),
    }) * 0.01
    out = sharpe_winner_inference(frame, n_sims=20_000)
    assert out["winner"] == "lead" and out["n_long_run"] == 1
    sr, long = sharpe_vector_covariance(frame)
    _, one = sharpe_vector_covariance(frame, lags=0)
    level = long.loc["lead", "lead"] / one.loc["lead", "lead"]
    column = one["lead"] * level
    column["late"] = long.loc["late", "lead"]
    b = column.drop("lead") / long.loc["lead", "lead"]
    bounds = (sr[b.index] - b * sr["lead"]) / (1.0 - b) * np.sqrt(252)
    assert (b < 1.0).all()
    assert out["truncation_low"] == pytest.approx(bounds.max(), rel=1e-9)
    assert out["std_error"] == pytest.approx(np.sqrt(long.loc["lead", "lead"] * 252), rel=1e-12)
    # the test itself: lag part of the covariance of psi_w with psi_w - psi_j against its white-noise standard error
    x = frame.to_numpy()
    s = x.mean(axis=0) / x.std(axis=0, ddof=1)
    z = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    psi = z - 0.5 * s * (z ** 2 - 1.0)
    psi = psi - psi.mean(axis=0)
    lags = 6                                                               # the default for 1,200 days
    stats = []
    for j in range(1, 4):
        d = psi[:, 0] - psi[:, j]
        part = sum((1.0 - lag / (lags + 1.0)) * (np.sum(psi[lag:, 0] * d[:-lag]) + np.sum(d[lag:] * psi[:-lag, 0])) / t
                   for lag in range(1, lags + 1))
        spread = np.sqrt(2.0 / t * (np.mean(psi[:, 0] ** 2) * np.mean(d ** 2) + np.mean(psi[:, 0] * d) ** 2)
                         * sum((1.0 - lag / (lags + 1.0)) ** 2 for lag in range(1, lags + 1)))
        stats.append(abs(part) / spread)
    critical = norm.ppf(1.0 - 0.05 / (2 * 3))
    assert stats[0] > 2.0 * critical and max(stats[1:]) < critical
    assert np.allclose(_lag_part_statistics(psi, 0, lags), [0.0] + stats, rtol=1e-10, atol=0.0)
    assert not _lag_part_statistics(psi, 0, 0).any() and not _lag_part_statistics(psi[:, :1], 0, lags).any()
    # an exact copy of the winner has no difference to test
    assert _lag_part_statistics(np.column_stack([psi[:, 0], psi[:, 0], psi[:, 3]]), 0, lags)[1] == 0.0


def test_the_lag_test_is_at_five_percent_over_all_rivals_together():
    from factorlab.research.selection_inference import _lag_part_statistics, _sharpe_influence

    # a rival that follows the winner faintly: 2.25 standard errors, enough alone (1.96), not among three rivals (2.39)
    rng = np.random.default_rng(1174)
    t = 1200
    a = rng.standard_normal(t + 1)
    frame = pd.DataFrame({
        "lead": a[1:] + 0.07,
        "late": 0.09 * a[:-1] + rng.standard_normal(t) + 0.02,
        "x": rng.standard_normal(t),
        "y": rng.standard_normal(t) - 0.01,
    }) * 0.01
    _, _, psi, _ = _sharpe_influence(frame, 60)
    stats = _lag_part_statistics(psi, 0, 6)
    assert norm.ppf(1.0 - 0.05 / 2) < stats[1] < norm.ppf(1.0 - 0.05 / 6)
    assert stats[1] == pytest.approx(2.248, abs=0.001) and stats[2:].max() < 1.0
    assert sharpe_winner_inference(frame[["lead", "late"]], n_sims=20_000)["n_long_run"] == 1
    assert sharpe_winner_inference(frame, n_sims=20_000)["n_long_run"] == 0


def test_the_winners_column_given_apart_sets_the_truncation_points_and_is_checked():
    from factorlab.research.selection_inference import _winner_inference

    cov = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.1], [0.2, 0.1, 1.0]])
    x = np.array([1.0, 0.6, 0.1])
    plain = winner_inference(x, cov, n_sims=20_000)
    same = _winner_inference(x, cov, cov[:, 0], n_sims=20_000)
    for key in ("truncation_low", "truncation_high", "hybrid_estimate", "hybrid_low", "p_value", "margin_se"):
        assert same[key] == plain[key], key
    # rival 1 now moves 1.4 for one with the winner: it bounds from above at (0.6 - 1.4) / (1 - 1.4) = 2; the
    # winner's own entry of the column is not used
    moved = _winner_inference(x, cov, np.array([123.0, 1.4, 0.2]), n_sims=20_000)
    assert moved["std_error"] == 1.0 and moved["projection_high"] == plain["projection_high"]
    assert moved["truncation_high"] == pytest.approx(2.0)
    assert moved["truncation_low"] == pytest.approx((0.1 - 0.2) / (1.0 - 0.2))
    assert moved["margin_trial"] == 1 and moved["margin_side"] == "above"
    assert moved["hybrid_estimate"] > plain["hybrid_estimate"]
    for bad in (np.array([1.0, 0.5]), np.array([1.0, np.nan, 0.2]), np.array([1.0, np.inf, 0.2])):
        with pytest.raises(ValueError, match="winner_column"):
            _winner_inference(x, cov, bad)


def test_a_trial_that_never_traded_leaves_the_race_or_enters_it_at_zero():
    rng = np.random.default_rng(39)
    dates = pd.bdate_range("2018-01-01", periods=1000)
    r = pd.DataFrame(rng.standard_normal((1000, 3)) * 0.01, index=dates, columns=["weak", "bad", "worse"])
    r["weak"] += 0.0003 - r["weak"].mean()            # an annual Sharpe ratio near 0.5
    r["bad"] -= 0.004 + r["bad"].mean()
    r["worse"] -= 0.006 + r["worse"].mean()
    r["idle"] = 0.0
    sr, cov = sharpe_vector_covariance(r)
    assert sr["idle"] == 0.0
    assert (cov.loc["idle"] == 0.0).all() and (cov["idle"] == 0.0).all()
    # default: out of the race, and the result is the one without it
    without = sharpe_winner_inference(r.drop(columns="idle"), n_sims=20_000)
    out = sharpe_winner_inference(r[["idle", "weak", "bad", "worse"]], n_sims=20_000)
    assert out["winner"] == "weak" and out["n_trials"] == 3 and out["n_idle"] == 1 and without["n_idle"] == 0
    for key in ("estimate", "std_error", "hybrid_estimate", "hybrid_low", "truncation_low", "margin_se", "p_value"):
        assert out[key] == pytest.approx(without[key], rel=1e-12), key
    assert out["margin_trial"] == "bad" and out["runner_up"] == "bad"
    # idle="zero": it competes at exactly zero, and winning means having beaten it
    zero = sharpe_winner_inference(r, idle="zero", n_sims=20_000)
    assert zero["winner"] == "weak" and zero["n_trials"] == 4 and zero["n_idle"] == 1
    assert zero["truncation_low"] == 0.0 and zero["margin_trial"] == "idle" and zero["runner_up"] == "idle"
    assert zero["margin_se"] == pytest.approx(zero["estimate"] / zero["std_error"])
    assert zero["hybrid_estimate"] < out["hybrid_estimate"] and zero["p_value"] > out["p_value"]
    assert without["margin_se"] > 3.0 * zero["margin_se"]
    # when no trial that traded is above zero: the least bad one wins by default, and idle="zero" has no winner
    losers = sharpe_winner_inference(r.drop(columns="weak"), n_sims=20_000)
    assert losers["winner"] == "bad" and losers["estimate"] < 0.0 and losers["n_trials"] == 2
    with pytest.raises(ValueError, match="zero throughout"):
        sharpe_winner_inference(r.drop(columns="weak"), idle="zero", n_sims=20_000)
    with pytest.raises(ValueError, match="Every trial"):
        sharpe_winner_inference(r[["idle"]].assign(also=0.0))
    with pytest.raises(ValueError, match="idle must be"):
        sharpe_winner_inference(r, idle="keep")
    with pytest.raises(ValueError, match="constant"):
        sharpe_vector_covariance(r.assign(flat=0.001))


def test_sharpe_inputs_are_checked():
    rng = np.random.default_rng(40)
    dates = pd.bdate_range("2020-01-01", periods=300)
    r = pd.DataFrame(rng.standard_normal((300, 3)) * 0.01, index=dates, columns=["a", "b", "c"])
    broken = r.copy()
    broken.iloc[17, 1] = np.inf
    with pytest.raises(ValueError, match=r"infinite returns: \['b'\]"):
        sharpe_vector_covariance(broken)
    with pytest.raises(ValueError, match=r"infinite returns: \['b'\]"):
        sharpe_winner_inference(broken)
    with pytest.raises(ValueError, match="time order"):
        sharpe_vector_covariance(r.iloc[::-1])
    shuffled = r.sample(frac=1.0, random_state=0)
    with pytest.raises(ValueError, match="time order"):
        sharpe_winner_inference(shuffled)
    # without lags the order of the rows is not used, so a resample with its rows in any order is accepted
    _, ordered = sharpe_vector_covariance(r, lags=0)
    _, mixed = sharpe_vector_covariance(shuffled, lags=0)
    assert np.allclose(ordered, mixed, rtol=1e-10)
    assert sharpe_winner_inference(shuffled, lags=0, n_sims=20_000)["std_error"] == pytest.approx(
        sharpe_winner_inference(r, lags=0, n_sims=20_000)["std_error"], rel=1e-10)
    for bad in (0, -252, np.nan, np.inf):
        with pytest.raises(ValueError, match="ann_factor"):
            sharpe_winner_inference(r, ann_factor=bad)
    assert sharpe_winner_inference(r.reset_index(drop=True), n_sims=20_000)["n_obs"] == 300


def test_the_nearest_of_several_bounds_from_above_is_the_one_used():
    # trials 1 and 2 both have a covariance with the winner above its variance: each gives a bound from above
    cov = np.array([[1.0, 1.8, 1.4, 0.1], [1.8, 4.0, 2.0, 0.0], [1.4, 2.0, 3.0, 0.0], [0.1, 0.0, 0.0, 1.0]])
    assert np.linalg.eigvalsh(cov).min() > 0
    x = np.array([1.0, 0.7, 0.2, -0.5])
    out = winner_inference(x, cov)
    bounds = [(x[j] - cov[j, 0] * x[0]) / (1.0 - cov[j, 0]) for j in (1, 2)]
    assert sorted(bounds) == pytest.approx([1.375, 3.0])
    assert out["truncation_high"] == pytest.approx(1.375)
    assert out["truncation_low"] == pytest.approx((x[3] - cov[3, 0] * x[0]) / (1.0 - cov[3, 0]))
    assert out["margin_trial"] == 1 and out["margin_side"] == "above"


def test_conditional_values_hold_for_a_trial_that_rarely_wins_and_hybrid_values_do_not():
    # two independent trials with true values 0 and -4.5: the weak one wins 7 times in 10,000. Samples are drawn given
    # that it won: its margin D = X2 - X1 is a normal truncated to positive values, independent of the sum X1 + X2.
    rng = np.random.default_rng(41)
    n = 400
    margin = truncnorm.rvs((0.0 + 4.5) / np.sqrt(2.0), np.inf, loc=-4.5, scale=np.sqrt(2.0), size=n, random_state=rng)
    total = rng.normal(-4.5, np.sqrt(2.0), n)
    cond = hyb = above = 0
    for d, s in zip(margin, total):
        out = winner_inference(np.array([(s - d) / 2.0, (s + d) / 2.0]), np.eye(2), n_sims=20_000)
        assert out["winner"] == 1
        cond += out["conditional_low"] <= -4.5 <= out["conditional_high"]
        hyb += out["hybrid_low"] <= -4.5 <= out["hybrid_high"]
        above += out["conditional_estimate"] >= -4.5
    assert 0.92 <= cond / n <= 0.98                  # 95% given the winner
    assert 0.42 <= above / n <= 0.58                 # median unbiased given the winner
    assert hyb / n < 0.88                            # the hybrid is valid on average, not for this winner


def test_registry_reports_the_winner_with_its_name():
    from factorlab.research import TrialRegistry, sharpe_winner_inference, winner_inference  # noqa: F401

    rng = np.random.default_rng(5)
    index = pd.date_range("2012-01-06", periods=700, freq="W-FRI")
    reg = TrialRegistry(ann_factor=52)
    series = {}
    starts = (0, 40, 0, 90)                           # warm-up periods of different lengths
    for i, drift in enumerate((0.0, 0.0011, 0.0034, 0.0022)):
        noise = rng.normal(0.0, 0.02, len(index))
        noise -= noise[90:].mean()                    # the drift is exact on the common dates, so the ranking is known
        series[f"variant_{i}"] = pd.Series(noise + drift, index=index).iloc[starts[i]:]
        reg.log(series[f"variant_{i}"], name=f"variant_{i}", params={"i": i})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = reg.winner_inference()
        tuned = reg.winner_inference(alpha=0.10, null_value=0.4, lags=2, dependence="long_run", random_state=3)
    common = reg.returns_matrix("inner")
    assert len(common) == 610
    direct = sharpe_winner_inference(common, ann_factor=52)
    assert out["n_obs"] == 610 and out["common_share"] == pytest.approx(610 / 700)
    assert (out["winner_name"], out["runner_up_name"]) == ("variant_2", "variant_3")
    assert out["margin_trial_name"] in {"variant_0", "variant_1", "variant_3"}
    for key in ("estimate", "std_error", "hybrid_low", "hybrid_estimate", "hybrid_high", "p_value", "margin_se"):
        assert out[key] == pytest.approx(direct[key], rel=1e-10), key
    # weekly data: ten years of 52 weeks give a standard error near sqrt(1 / (610 / 52)), not that of daily data
    assert out["std_error"] == pytest.approx(np.sqrt(52 / 610), rel=0.15)
    assert out["hybrid_low"] <= out["hybrid_estimate"] <= out["hybrid_high"]
    assert out["n_trials"] == 4
    direct_tuned = sharpe_winner_inference(common, ann_factor=52, alpha=0.10, null_value=0.4, lags=2, dependence="long_run", random_state=3)
    for key in ("std_error", "hybrid_low", "hybrid_high", "p_value", "truncation_low"):
        assert tuned[key] == pytest.approx(direct_tuned[key], rel=1e-10), key
    assert tuned["p_value"] > out["p_value"] and tuned["hybrid_high"] - tuned["hybrid_low"] < out["hybrid_high"] - out["hybrid_low"]
    with pytest.raises(ValueError):
        solo = TrialRegistry()
        solo.log(series["variant_0"], name="only")
        solo.winner_inference()


def test_registry_warns_when_one_short_trial_decides_the_sample_and_the_winner():
    from factorlab.research import TrialRegistry

    rng = np.random.default_rng(6)
    index = pd.bdate_range("2015-01-01", periods=2000)
    reg = TrialRegistry(ann_factor=252)
    reg.log(pd.Series(rng.normal(0.0009, 0.01, 2000), index=index), name="real", params={"k": 0})
    noise = rng.normal(0.0, 0.01, (2000, 3))
    noise[-120:, 1] += 0.004 - noise[-120:, 1].mean()          # lucky in the last 120 days only
    noise[:-120, 1] -= noise[:-120, 1].mean()
    for j in range(3):
        reg.log(pd.Series(noise[:, j], index=index), name=f"noise_{j}", params={"k": j + 1})
    reg.log(pd.Series(rng.normal(0.0, 0.01, 120), index=index[-120:]), name="short", params={"k": 9})
    assert reg._meta[reg.best()]["name"] == "real"
    with pytest.warns(RuntimeWarning) as caught:
        out = reg.winner_inference(n_sims=20_000)
    messages = [str(w.message) for w in caught]
    assert any("Only 120 dates are common" in m and "2000 for the longest" in m and "'short'" in m for m in messages)
    assert any("'noise_1'" in m and "'real'" in m and "best()" in m for m in messages)
    assert out["n_obs"] == 120 and out["common_share"] == pytest.approx(0.06)
    assert out["winner_name"] == "noise_1"


def test_registry_leaves_out_a_trial_that_never_traded_and_names_trials_in_errors():
    from factorlab.research import TrialRegistry

    rng = np.random.default_rng(7)
    index = pd.bdate_range("2019-01-01", periods=800)
    reg = TrialRegistry(ann_factor=252)
    for j, drift in enumerate((0.0006, -0.003, -0.005)):
        noise = rng.normal(0.0, 0.01, 800)
        reg.log(pd.Series(noise - noise.mean() + drift, index=index), name=f"threshold_{j}", params={"j": j})
    before = reg.winner_inference(n_sims=20_000)
    reg.log(pd.Series(0.0, index=index), name="never_met", params={"j": 99})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = reg.winner_inference(n_sims=20_000)
    # as for best(), a trial without a Sharpe ratio is not a candidate: the result is the one before it was logged
    assert out["n_trials"] == 3 and out["n_idle"] == 1 and out["winner_name"] == "threshold_0"
    assert out["margin_trial_name"] == "threshold_1"
    for key in ("hybrid_estimate", "hybrid_low", "truncation_low", "p_value"):
        assert out[key] == pytest.approx(before[key], rel=1e-12), key
    zero = reg.winner_inference(idle="zero", n_sims=20_000)
    assert zero["n_trials"] == 4 and zero["margin_trial_name"] == "never_met" and zero["truncation_low"] == 0.0
    reg.log(pd.Series(0.0002, index=index), name="cash_rate", params={"j": 100})
    with pytest.raises(ValueError, match=r"constant returns.*'cash_rate' \("):
        reg.winner_inference(n_sims=20_000)
