"""Tests of the Sharpe ratio inference under non-normal, serially correlated returns."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from factorlab.research.sharpe_inference import (
    fdr_critical_sharpe,
    max_normal_moments,
    observed_fdr,
    planned_fdr,
    sharpe_critical_value,
    sharpe_inference,
    sharpe_inference_table,
    sharpe_min_track_record,
    sharpe_moments,
    sharpe_power,
    sharpe_psr,
    sharpe_variance,
)


def _ar1(rng, n_paths, n_obs, rho, skewed):
    burn = 200
    if skewed:
        e = -(rng.gamma(2.0, 1.0, size=(n_paths, n_obs + burn)) - 2.0) / np.sqrt(2.0)
    else:
        e = rng.standard_normal((n_paths, n_obs + burn))
    u = np.zeros_like(e)
    for t in range(1, e.shape[1]):
        u[:, t] = rho * u[:, t - 1] + e[:, t]
    return u[:, burn:]


def test_variance_reduces_to_the_textbook_formulas():
    sr, t = 0.12, 480
    assert sharpe_variance(sr, t) == pytest.approx((1.0 + 0.5 * sr ** 2) / t)
    # Mertens / Opdyke: 1 - g3 SR + (g4 - 1) / 4 SR^2
    assert sharpe_variance(sr, t, skew=-1.5, kurtosis=9.0) == pytest.approx((1.0 + 1.5 * sr + 2.0 * sr ** 2) / t)
    # Under a zero null only the serial correlation matters: (1 + rho) / (1 - rho) / T
    assert sharpe_variance(0.0, t, skew=-3.0, kurtosis=20.0, autocorr=0.25) == pytest.approx((1.25 / 0.75) / t)


def test_variance_reproduces_the_authors_numerical_example():
    # Numerical example of Lopez de Prado, Lipton and Zoonekynd's companion code: monthly mean 3.6%,
    # volatility 7.9%, skewness -2.448, kurtosis 10.164, 24 months. Standard error 0.329 against 0.214
    # under iid normal returns.
    sr = 0.036 / 0.079
    assert np.sqrt(sharpe_variance(sr, 24, skew=-2.448, kurtosis=10.164)) == pytest.approx(0.329, abs=5e-4)
    assert np.sqrt(sharpe_variance(sr, 24)) == pytest.approx(0.214, abs=5e-4)


@pytest.mark.parametrize(
    "rho, sr, skewed",
    [(0.0, 0.10, False), (0.3, 0.10, False), (0.3, 0.30, True), (-0.2, 0.20, True)],
)
def test_variance_matches_simulated_ar1_returns(rho, sr, skewed):
    rng = np.random.default_rng(11)
    n_obs = 400
    u = _ar1(rng, 12000, n_obs, rho, skewed)
    u = u / u.std()
    estimates = (u + sr).mean(axis=1) / (u + sr).std(axis=1, ddof=1)
    flat = u.ravel()
    g3, g4 = float(np.mean(flat ** 3)), float(np.mean(flat ** 4))
    predicted = sharpe_variance(sr, n_obs, g3, g4, rho)
    assert estimates.var() == pytest.approx(predicted, rel=0.06)
    if rho > 0:
        # ignoring the serial correlation understates the variance by a wide margin
        assert sharpe_variance(sr, n_obs, g3, g4, 0.0) < 0.75 * estimates.var()


def test_variance_rejects_impossible_inputs():
    with pytest.raises(ValueError):
        sharpe_variance(0.1, 0)
    with pytest.raises(ValueError):
        sharpe_variance(0.1, 100, kurtosis=0.5)
    with pytest.raises(ValueError):
        sharpe_variance(0.1, 100, autocorr=1.0)


def test_max_normal_moments_against_known_values_and_simulation():
    assert max_normal_moments(1) == (0.0, 1.0)
    mean2, var2 = max_normal_moments(2)
    assert mean2 == pytest.approx(1.0 / np.sqrt(np.pi), abs=1e-6)
    assert var2 == pytest.approx(1.0 - 1.0 / np.pi, abs=1e-6)

    rng = np.random.default_rng(5)
    z = rng.standard_normal((200000, 10))
    mean10, var10 = max_normal_moments(10)
    assert mean10 == pytest.approx(z.max(axis=1).mean(), abs=0.01)
    assert var10 == pytest.approx(z.max(axis=1).var(), abs=0.01)

    # equicorrelated trials: one common factor plus independent parts
    x = np.sqrt(0.5) * rng.standard_normal((200000, 1)) + np.sqrt(0.5) * z
    mean_c, var_c = max_normal_moments(10, avg_correlation=0.5)
    assert mean_c == pytest.approx(x.max(axis=1).mean(), abs=0.01)
    assert var_c == pytest.approx(x.max(axis=1).var(), abs=0.01)
    # perfectly correlated trials are one trial
    assert max_normal_moments(50, avg_correlation=1.0) == pytest.approx((0.0, 1.0))
    # fractional trial counts interpolate
    assert max_normal_moments(2)[0] < max_normal_moments(2.5)[0] < max_normal_moments(3)[0]
    with pytest.raises(ValueError):
        max_normal_moments(0.5)


def test_psr_uses_the_variance_under_the_null():
    sr, t = 0.15, 250
    z = sr / np.sqrt(sharpe_variance(0.0, t, -1.0, 8.0, 0.2))
    assert sharpe_psr(sr, t, 0.0, -1.0, 8.0, 0.2) == pytest.approx(norm.cdf(z))
    # at the critical value the PSR equals 1 - alpha, also for the best of several trials
    for k, c in [(1, 0.0), (25, 0.0), (25, 0.4)]:
        crit = sharpe_critical_value(t, 0.0, 0.05, -1.0, 8.0, 0.2, k, c)
        assert sharpe_psr(crit, t, 0.0, -1.0, 8.0, 0.2, k, c) == pytest.approx(0.95)
    # more trials need a higher Sharpe ratio; correlated trials less so than independent ones
    one = sharpe_critical_value(t, n_trials=1)
    corr = sharpe_critical_value(t, n_trials=50, avg_correlation=0.6)
    indep = sharpe_critical_value(t, n_trials=50)
    assert one < corr < indep


def test_single_trial_test_has_the_stated_size_under_serial_correlation():
    rng = np.random.default_rng(3)
    n_obs, rho = 500, 0.3
    u = _ar1(rng, 8000, n_obs, rho, skewed=True)
    estimates = u.mean(axis=1) / u.std(axis=1, ddof=1)
    flat = (u / u.std()).ravel()
    g3, g4 = float(np.mean(flat ** 3)), float(np.mean(flat ** 4))
    crit = sharpe_critical_value(n_obs, 0.0, 0.05, g3, g4, rho)
    assert float(np.mean(estimates > crit)) == pytest.approx(0.05, abs=0.012)
    # the iid normal threshold rejects far too often
    assert float(np.mean(estimates > sharpe_critical_value(n_obs, 0.0, 0.05))) > 0.09


def test_deflated_test_has_the_stated_size_for_the_best_of_many_trials():
    rng = np.random.default_rng(8)
    n_obs, k, n_sims = 250, 20, 4000
    r = rng.standard_normal((n_sims, n_obs, k))
    best = (r.mean(axis=1) / r.std(axis=1, ddof=1)).max(axis=1)
    crit = sharpe_critical_value(n_obs, n_trials=k)
    # the normal approximation to the maximum is slightly liberal in the right tail
    assert 0.03 < float(np.mean(best > crit)) < 0.085
    assert float(np.mean(best > sharpe_critical_value(n_obs))) > 0.5


def test_min_track_record_and_power_are_consistent():
    sr, t = 0.1, 600
    args = dict(skew=-0.8, kurtosis=6.0, autocorr=0.1)
    need = sharpe_min_track_record(sr, 0.0, 0.05, **args)
    # with exactly that many observations the estimate sits on the critical value
    assert sharpe_critical_value(need, 0.0, 0.05, **args) == pytest.approx(sr)
    # the same identity for the best of 40 correlated trials, which needs a longer record
    many = sharpe_min_track_record(sr, 0.0, 0.05, n_trials=40, avg_correlation=0.3, **args)
    assert many > need
    assert sharpe_critical_value(many, 0.0, 0.05, n_trials=40, avg_correlation=0.3, **args) == pytest.approx(sr)
    assert sharpe_min_track_record(-0.05) == float("inf")
    assert sharpe_min_track_record(0.1, benchmark=0.1) == float("inf")
    # power of the null itself is the size; power grows with the alternative and the sample
    assert sharpe_power(0.0, t, 0.0, 0.05, **args) == pytest.approx(0.05)
    assert sharpe_power(0.05, t, **args) < sharpe_power(0.10, t, **args) < sharpe_power(0.10, 4 * t, **args)


def test_false_discovery_rates():
    # one true strategy in twenty, 5% test, 50% power: 0.05 * 0.95 / (0.05 * 0.95 + 0.5 * 0.05)
    assert planned_fdr(0.05, 0.05, 0.5) == pytest.approx(0.0475 / 0.0725)
    assert planned_fdr(0.5, 0.05, 1.0) == pytest.approx(0.05 / 1.05)
    with pytest.raises(ValueError):
        planned_fdr(0.0, 0.05, 0.5)

    t, sr1, prior = 120, 0.2, 0.1
    low = observed_fdr(0.10, t, sr1, prior)
    high = observed_fdr(0.35, t, sr1, prior)
    assert 0.0 < high < low < 1.0
    with pytest.raises(ValueError):
        observed_fdr(0.1, t, alternative=0.0, prior_h1=prior)

    out = fdr_critical_sharpe(0.2, t, sr1, prior, skew=-1.0, kurtosis=7.0)
    crit = out["critical_sharpe"]
    # the planned rate at the implied size and power is the requested one
    assert planned_fdr(prior, out["alpha"], out["power"]) == pytest.approx(0.2, abs=1e-8)
    assert observed_fdr(crit, t, sr1, prior, skew=-1.0, kurtosis=7.0) == pytest.approx(0.2, abs=1e-8)
    # a stricter rate needs a higher threshold
    assert fdr_critical_sharpe(0.05, t, sr1, prior, skew=-1.0, kurtosis=7.0)["critical_sharpe"] > crit
    # a rate above the share of false strategies is met by any threshold
    assert fdr_critical_sharpe(0.95, t, sr1, prior)["critical_sharpe"] == float("-inf")


def test_fdr_matches_a_simulated_population_of_strategies():
    rng = np.random.default_rng(21)
    n_obs, n_strategies, prior, sr1 = 250, 40000, 0.1, 0.15
    is_true = rng.random(n_strategies) < prior
    # estimated Sharpe ratios drawn from their sampling distribution under each hypothesis
    sd0, sd1 = np.sqrt(sharpe_variance(0.0, n_obs)), np.sqrt(sharpe_variance(sr1, n_obs))
    est = np.where(is_true, sr1 + sd1 * rng.standard_normal(n_strategies), sd0 * rng.standard_normal(n_strategies))
    out = fdr_critical_sharpe(0.25, n_obs, sr1, prior)
    selected = est > out["critical_sharpe"]
    assert float(np.mean(~is_true[selected])) == pytest.approx(0.25, abs=0.03)


def test_sharpe_inference_report_from_returns():
    rng = np.random.default_rng(2)
    u = _ar1(rng, 1, 1500, 0.2, skewed=True)[0]
    r = pd.Series(0.0006 + 0.01 * u / u.std(), index=pd.bdate_range("2019-01-01", periods=1500), name="strategy")
    rep = sharpe_inference(r, alternative_sr=1.0, prior_h1=0.1)
    m = sharpe_moments(r)
    assert rep.name == "strategy"
    assert rep["sharpe"] == pytest.approx(m["sharpe"] * np.sqrt(252))
    assert rep["autocorr"] == pytest.approx(0.2, abs=0.08)
    assert rep["skew"] < -0.5 and rep["kurtosis"] > 3.5
    # negative skew and positive autocorrelation both widen the standard error
    assert rep["std_error"] > 1.15 * rep["std_error_iid_normal"]
    assert rep["dsr"] == pytest.approx(rep["psr"])
    assert {"power", "planned_fdr", "observed_fdr", "critical_sharpe", "min_track_record", "p_value"} <= set(rep.index)

    no_rho = sharpe_inference(r, autocorr=0.0)
    assert no_rho["autocorr"] == 0.0 and no_rho["psr"] > rep["psr"]
    deflated = sharpe_inference(r, n_trials=30, avg_correlation=0.2)
    assert deflated["dsr"] < deflated["psr"] and deflated["critical_sharpe"] > rep["critical_sharpe"]
    assert "power" not in sharpe_inference(r).index
    with pytest.raises(ValueError):
        sharpe_inference(r, autocorr="newey")
    with pytest.raises(ValueError):
        sharpe_inference(r.iloc[:3])


def test_sharpe_inference_table():
    rng = np.random.default_rng(4)
    idx = pd.bdate_range("2020-01-01", periods=600)
    mat = pd.DataFrame(0.01 * rng.standard_normal((600, 3)) + [0.0, 0.0005, 0.001], index=idx, columns=["a", "b", "c"])
    mat["short"] = np.nan
    mat.iloc[:2, 3] = 0.01
    table = sharpe_inference_table(mat, n_trials=3)
    assert list(table.index) == ["a", "b", "c", "short"]
    assert table.loc["short"].isna().all()
    assert (table.loc[["a", "b", "c"], "dsr"] <= table.loc[["a", "b", "c"], "psr"]).all()
    assert table.loc["c", "sharpe"] == pytest.approx(sharpe_inference(mat["c"])["sharpe"])
    with pytest.raises(ValueError):
        sharpe_inference_table(mat["a"])
