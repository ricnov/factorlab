"""Tests of factorlab.research.selection_inference (inference on the best of several trials)."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, truncnorm

from factorlab.research.sharpe_statistics import sharpe_moments, sharpe_variance
from factorlab.research.selection_inference import (
    _projection_critical_value,
    _truncated_normal_cdf,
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


@pytest.mark.parametrize("rho, means", [(0.0, np.zeros(5)), (0.5, np.array([0.5, 0.0, 0.0, -0.5, 0.3]))])
def test_coverage_given_selection_in_simulation(rho, means):
    """The naive interval under-covers; the conditional one covers given any winner; the hybrid covers overall."""
    k = means.size
    cov = np.full((k, k), rho) + (1.0 - rho) * np.eye(k)
    chol = np.linalg.cholesky(cov)
    rng = np.random.default_rng(11)
    n = 1500
    rows = []
    for _ in range(n):
        x = means + chol @ rng.standard_normal(k)
        out = winner_inference(x, cov, n_sims=2000, random_state=3)
        truth = means[out["winner"]]
        rows.append((
            out["naive_low"] <= truth <= out["naive_high"],
            out["conditional_low"] <= truth <= out["conditional_high"],
            out["hybrid_low"] <= truth <= out["hybrid_high"],
            out["conditional_estimate"] >= truth,
            out["hybrid_estimate"] >= truth,
            out["estimate"] >= truth,
            out["hybrid_high"] - out["hybrid_low"] <= out["projection_high"] - out["projection_low"] + 1e-9,
        ))
    naive, cond, hybrid, cond_above, hybrid_above, naive_above, shorter = np.mean(rows, axis=0)
    assert cond == pytest.approx(0.95, abs=0.02)                # standard error 0.006
    assert 0.93 <= hybrid <= 0.975
    assert cond_above == pytest.approx(0.5, abs=0.045)           # median-unbiased; standard error 0.013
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
