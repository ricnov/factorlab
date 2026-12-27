"""Tests of the Rademacher bounds, the empirical-Bayes shrinkage of trials and the FDR estimates."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from factorlab.research.data_snooping import (
    easy_fdr_bound,
    empirical_bayes_sharpe,
    empirical_bayes_shrinkage,
    rademacher_antiserum,
    rademacher_complexity,
    simultaneous_bounds,
    storey_qvalues,
)
from factorlab.research.overfitting import TrialRegistry
from factorlab.research.sharpe_statistics import max_normal_moments


# ---------------------------------------------------------------------------------------------------
# Rademacher complexity and Anti-Serum
# ---------------------------------------------------------------------------------------------------
def test_complexity_is_zero_for_one_trial_and_for_copies():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((500, 1))
    assert rademacher_complexity(x) == pytest.approx(0.0, abs=1e-12)
    assert rademacher_complexity(np.repeat(x, 40, axis=1)) == pytest.approx(0.0, abs=1e-12)


def test_complexity_of_independent_trials_is_the_expected_maximum_of_noise():
    rng = np.random.default_rng(1)
    t_obs, n_trials = 1000, 200
    x = rng.standard_normal((t_obs, n_trials))
    r_hat = rademacher_complexity(x, n_sims=2000, random_state=3)
    # each projection is close to N(0, 1 / T), so the maximum is E[max of N normals] / sqrt(T)
    assert r_hat * np.sqrt(t_obs) == pytest.approx(max_normal_moments(n_trials)[0], rel=0.03)
    massart = np.sqrt((x ** 2).sum(axis=0).max()) * np.sqrt(2.0 * np.log(n_trials)) / t_obs
    assert 0.0 < r_hat < massart
    # the same number of highly correlated trials can fit much less noise
    common = rng.standard_normal((t_obs, 1))
    correlated = np.sqrt(0.8) * common + np.sqrt(0.2) * x
    assert rademacher_complexity(correlated, random_state=3) < 0.55 * r_hat
    # reproducible, and grows with the number of trials
    assert rademacher_complexity(x, random_state=3) == r_hat
    assert rademacher_complexity(x[:, :20], random_state=3) < r_hat


def test_complexity_rejects_bad_input():
    with pytest.raises(ValueError):
        rademacher_complexity(np.ones(10))
    with pytest.raises(ValueError):
        rademacher_complexity(np.array([[1.0, np.nan], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        rademacher_complexity(np.ones((10, 2)), n_sims=1)


def test_antiserum_sharpe_bound_terms_and_no_false_positives():
    rng = np.random.default_rng(2)
    t_obs, n_trials, delta = 1000, 200, 0.05
    returns = pd.DataFrame(0.01 * rng.standard_normal((t_obs, n_trials)))
    out = rademacher_antiserum(returns, kind="sharpe", delta=delta, random_state=1)
    expected_error = 3.0 * np.sqrt(2.0 * np.log(2.0 / delta) / t_obs) + np.sqrt(2.0 * np.log(2.0 * n_trials / delta) / t_obs)
    assert out["estimation_error"].iloc[0] == pytest.approx(expected_error)
    assert out["data_snooping"].iloc[0] == pytest.approx(2.0 * out.attrs["complexity"])
    sharpe = returns.mean() / returns.std(ddof=1)
    np.testing.assert_allclose(out["estimate"], sharpe)
    np.testing.assert_allclose(out["lower_bound"], sharpe - out["data_snooping"] - expected_error)
    np.testing.assert_allclose(out["haircut_only"], sharpe - out["data_snooping"])
    assert not out["significant"].any()
    # pure noise: even the less strict reading (haircut only) passes nothing here
    assert (out["haircut_only"] < 0.0).all()
    assert out.attrs["n_obs"] == t_obs and out.attrs["n_trials"] == n_trials
    assert out.attrs["complexity"] <= out.attrs["massart_bound"]

    annual = rademacher_antiserum(returns, kind="sharpe", delta=delta, random_state=1, ann_factor=252)
    np.testing.assert_allclose(annual["lower_bound"], out["lower_bound"] * np.sqrt(252))


def test_antiserum_detects_a_strong_trial_and_holds_simultaneously():
    rng = np.random.default_rng(5)
    t_obs, n_trials = 1500, 60
    true_sharpe = np.zeros(n_trials)
    true_sharpe[0] = 0.75
    hits, covered = 0, 0
    for seed in range(20):
        local = np.random.default_rng(100 + seed)
        returns = pd.DataFrame(local.standard_normal((t_obs, n_trials)) + true_sharpe)
        out = rademacher_antiserum(returns, kind="sharpe", n_sims=400, random_state=seed)
        hits += int(out["significant"].iloc[0])
        covered += int((out["lower_bound"].to_numpy() <= true_sharpe).all())
        assert not out["significant"].iloc[1:].any()
    assert hits >= 18
    assert covered == 20


def test_antiserum_bounded_measures():
    rng = np.random.default_rng(7)
    t_obs, n_trials, delta = 2000, 30, 0.05
    ic = pd.DataFrame(np.clip(0.05 * rng.standard_normal((t_obs, n_trials)), -0.2, 0.2))
    ic[0] = np.clip(ic[0] + 0.06, -0.2, 0.2)
    out = rademacher_antiserum(ic, kind="bounded", bound=0.2, delta=delta)
    assert out["estimation_error"].iloc[0] == pytest.approx(3.0 * 0.2 * np.sqrt(2.0 * np.log(2.0 / delta) / t_obs))
    assert bool(out["significant"].iloc[0]) and not out["significant"].iloc[1:].any()
    assert out.attrs["bound"] == 0.2 and out.attrs["bound_from_data"] is False

    from_data = rademacher_antiserum(ic, kind="bounded")
    assert from_data.attrs["bound_from_data"] is True
    assert from_data.attrs["bound"] == pytest.approx(float(ic.abs().to_numpy().max()))
    with pytest.raises(ValueError):
        rademacher_antiserum(ic, kind="bounded", bound=0.05)


def test_antiserum_input_checks_and_missing_rows():
    rng = np.random.default_rng(9)
    returns = pd.DataFrame(rng.standard_normal((300, 4)))
    with pytest.raises(ValueError):
        rademacher_antiserum(returns, kind="ic")
    with pytest.raises(ValueError):
        rademacher_antiserum(returns, delta=1.5)
    with pytest.raises(ValueError):
        rademacher_antiserum(returns.iloc[:10])
    flat = returns.copy()
    flat[0] = 0.0
    with pytest.raises(ValueError):
        rademacher_antiserum(flat)
    holes = returns.copy()
    holes.iloc[:25, 1] = np.nan
    with pytest.warns(UserWarning, match="dropped 25"):
        out = rademacher_antiserum(holes)
    assert out.attrs["n_obs"] == 275


# ---------------------------------------------------------------------------------------------------
# Empirical-Bayes shrinkage
# ---------------------------------------------------------------------------------------------------
def test_normal_prior_recovers_the_shrinkage_factor_and_removes_selection_bias():
    rng = np.random.default_rng(11)
    n, prior_sd = 6000, 1.5
    mu = rng.normal(0.0, prior_sd, n)
    t = pd.Series(mu + rng.standard_normal(n), index=[f"trial_{i}" for i in range(n)])
    out = empirical_bayes_shrinkage(t)
    assert list(out.index) == list(t.index)
    assert out.attrs["shrinkage_factor"] == pytest.approx(prior_sd ** 2 / (1.0 + prior_sd ** 2), abs=0.02)
    np.testing.assert_allclose(out["posterior_mean"], out.attrs["shrinkage_factor"] * t.to_numpy())
    assert out["posterior_std"].iloc[0] == pytest.approx(np.sqrt(out.attrs["shrinkage_factor"]))
    # the best decile overstates its true value by about half; the posterior mean does not
    top = (t > t.quantile(0.9)).to_numpy()
    assert t[top].mean() > 1.3 * mu[top].mean()
    assert out["posterior_mean"][top].mean() == pytest.approx(mu[top].mean(), rel=0.06)
    assert np.mean((out["posterior_mean"] - mu) ** 2) < 0.75 * np.mean((t - mu) ** 2)
    # posterior probability of no edge is calibrated
    doubtful = ((out["prob_nonpositive"] > 0.4) & (out["prob_nonpositive"] < 0.6)).to_numpy()
    assert np.mean(mu[doubtful] <= 0.0) == pytest.approx(0.5, abs=0.06)


def test_normal_prior_shrinks_pure_noise_to_nothing():
    rng = np.random.default_rng(12)
    t = rng.standard_normal(400) * 0.97
    out = empirical_bayes_shrinkage(t)
    assert out.attrs["shrinkage_factor"] == 0.0
    assert (out["posterior_mean"] == 0.0).all()
    assert (out["prob_nonpositive"] == 1.0).all()


def test_normal_prior_with_estimated_mean():
    rng = np.random.default_rng(13)
    n = 4000
    mu = rng.normal(2.0, 1.0, n)
    t = mu + rng.standard_normal(n)
    zero = empirical_bayes_shrinkage(t)
    est = empirical_bayes_shrinkage(t, prior_mean="estimate")
    assert est.attrs["prior_mean"] == pytest.approx(2.0, abs=0.06)
    assert est.attrs["shrinkage_factor"] == pytest.approx(0.5, abs=0.04)
    np.testing.assert_allclose(est["posterior_mean"], est.attrs["prior_mean"] + est.attrs["shrinkage_factor"] * (t - est.attrs["prior_mean"]))
    assert np.mean((est["posterior_mean"] - mu) ** 2) < np.mean((zero["posterior_mean"] - mu) ** 2)


def test_an_estimated_prior_mean_keeps_its_standard_error():
    """No dispersion beyond noise: every trial gets the average, known to its standard error, not a certainty."""
    rng = np.random.default_rng(15)
    n_trials = 200
    for kw, n_sets in ((dict(prior_mean="estimate"), 300), (dict(prior="mixture"), 80)):
        sure_positive, degenerate = 0, 0
        for _ in range(n_sets):
            out = empirical_bayes_shrinkage(rng.standard_normal(n_trials), **kw)
            prob = out["prob_nonpositive"].to_numpy()
            degenerate += bool(((prob == 0.0) | (prob == 1.0)).any()) or bool((out["posterior_std"] <= 0.0).any())
            sure_positive += bool((prob < 0.05).all())
        assert degenerate == 0
        # all trials called positive at the 5% level about once in twenty sets of pure noise, not once in four
        assert sure_positive / n_sets < 0.10
    # collapsed case in closed form: posterior = average t-statistic with standard error 1 / sqrt(n)
    out = empirical_bayes_shrinkage(0.9 * rng.standard_normal(100) + 0.1, prior_mean="estimate")
    assert out.attrs["shrinkage_factor"] == 0.0
    np.testing.assert_allclose(out["posterior_mean"], out.attrs["prior_mean"])
    np.testing.assert_allclose(out["posterior_std"], 0.1)
    np.testing.assert_allclose(out["prob_nonpositive"], norm.cdf(-out.attrs["prior_mean"] / 0.1))
    flat = empirical_bayes_shrinkage([1.2] * 6, prior_mean="estimate")
    assert flat["posterior_std"].iloc[0] == pytest.approx(1.0 / np.sqrt(6.0)) and 0.0 < flat["prob_nonpositive"].iloc[0] < 0.01
    # with real dispersion the extra term is 1 / (Var[t] n): small, and the zero-mean prior has none
    wide = rng.normal(2.0, 1.0, 400) + rng.standard_normal(400)
    est = empirical_bayes_shrinkage(wide, prior_mean="estimate")
    factor, var_t = est.attrs["shrinkage_factor"], est.attrs["var_t"]
    assert est["posterior_std"].iloc[0] == pytest.approx(np.sqrt(factor + 1.0 / (var_t * 400)))
    zero = empirical_bayes_shrinkage(wide)
    assert zero["posterior_std"].iloc[0] == pytest.approx(np.sqrt(zero.attrs["shrinkage_factor"]))


def test_signed_noise_is_shrunk_to_nothing_by_the_zero_mean_prior():
    """Trials signed to a positive in-sample mean: the default removes the luck, an estimated mean cannot."""
    rng = np.random.default_rng(16)
    r = pd.DataFrame(0.01 * rng.standard_normal((1000, 200)), index=pd.bdate_range("2018-01-01", periods=1000))
    signed = r * np.sign(r.mean())
    in_sample = signed.mean() / signed.std() * np.sqrt(252)
    out = empirical_bayes_sharpe(signed)
    assert in_sample.min() > 0.0 and in_sample.max() > 1.0
    assert out.attrs["shrinkage_factor"] < 0.2 and out["shrunk_sharpe"].max() < 0.25 * in_sample.max()
    assert (out["prob_nonpositive"] > 0.2).all()
    # the documented trap: a fitted prior mean hands the average of |t| to every trial
    trap = empirical_bayes_sharpe(signed, prior_mean="estimate")
    assert trap["shrunk_sharpe"].min() > 0.25


def test_mixture_prior_recovers_a_minority_of_true_strategies():
    rng = np.random.default_rng(14)
    n = 20000
    is_true = rng.random(n) < 0.15
    mu = np.where(is_true, rng.normal(3.0, 1.0, n), 0.0)
    t = mu + rng.standard_normal(n)
    out = empirical_bayes_shrinkage(t, prior="mixture")
    a = out.attrs
    null_first = a["mean_1"] < a["mean_2"]
    w_null = a["weight"] if null_first else 1.0 - a["weight"]
    mean_true, var_true = (a["mean_2"], a["var_2"]) if null_first else (a["mean_1"], a["var_1"])
    assert w_null == pytest.approx(0.85, abs=0.03)
    assert mean_true == pytest.approx(3.0, abs=0.3)
    assert var_true == pytest.approx(2.0, abs=0.4)
    assert min(a["var_1"], a["var_2"]) >= 1.0

    normal = empirical_bayes_shrinkage(t)
    top = t > np.quantile(t, 0.95)
    assert out["posterior_mean"][top].mean() == pytest.approx(mu[top].mean(), rel=0.05)
    # a single normal prior shrinks the strong minority far too much
    assert normal["posterior_mean"][top].mean() < 0.85 * mu[top].mean()
    assert np.mean((out["posterior_mean"] - mu) ** 2) < 0.6 * np.mean((normal["posterior_mean"] - mu) ** 2)
    # probability of no edge separates the two groups
    assert out["prob_nonpositive"][is_true].median() < 0.05 < 0.4 < out["prob_nonpositive"][~is_true].median()

    # Tweedie's formula: posterior mean = t + d/dt log f(t) for the fitted marginal density f
    def log_density(x):
        return np.log(
            a["weight"] * norm.pdf(x, a["mean_1"], np.sqrt(a["var_1"]))
            + (1.0 - a["weight"]) * norm.pdf(x, a["mean_2"], np.sqrt(a["var_2"]))
        )

    grid = np.array([-1.0, 0.5, 2.0, 3.5, 5.0])
    h = 1e-5
    tweedie = grid + (log_density(grid + h) - log_density(grid - h)) / (2.0 * h)
    fitted = np.interp(grid, np.sort(t), out["posterior_mean"].to_numpy()[np.argsort(t)])
    np.testing.assert_allclose(fitted, tweedie, atol=0.02)


def test_shrinkage_input_checks():
    with pytest.raises(ValueError):
        empirical_bayes_shrinkage([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        empirical_bayes_shrinkage(np.arange(10.0), prior="spike")
    with pytest.raises(ValueError):
        empirical_bayes_shrinkage(np.arange(10.0), prior_mean="median")
    with pytest.raises(ValueError):
        empirical_bayes_shrinkage(np.arange(10.0), prior="mixture")


def test_empirical_bayes_sharpe_ranks_and_shrinks_a_ledger():
    rng = np.random.default_rng(15)
    n_obs, n_trials = 1500, 150
    idx = pd.bdate_range("2019-01-01", periods=n_obs)
    true_daily = rng.normal(0.0, 0.04, n_trials)
    r = pd.DataFrame(0.01 * (rng.standard_normal((n_obs, n_trials)) + true_daily), index=idx, columns=[f"s{i}" for i in range(n_trials)])
    r["too_short"] = np.nan
    r.iloc[:30, -1] = 0.01 * rng.standard_normal(30)
    out = empirical_bayes_sharpe(r)
    assert "too_short" not in out.index and len(out) == n_trials
    assert out["shrunk_sharpe"].is_monotonic_decreasing
    # true t-statistics have variance 0.04^2 * 1500 = 2.4, so 2.4 / 3.4 of an estimate survives
    assert out.attrs["shrinkage_factor"] == pytest.approx(2.4 / 3.4, abs=0.1)
    # every estimate is pulled toward zero by the same factor
    np.testing.assert_allclose(out["shrunk_t_stat"], out.attrs["shrinkage_factor"] * out["t_stat"])
    assert (out["shrunk_sharpe"].abs() <= out["sharpe"].abs() * 1.2 + 1e-9).all()
    # the best fifteen observed Sharpe ratios overstate the truth; the shrunk ones are close to it
    best = out.sort_values("sharpe", ascending=False).index[:15]
    truth = pd.Series(true_daily * np.sqrt(252), index=r.columns[:n_trials])[best].mean()
    assert out.loc[best, "sharpe"].mean() > 1.15 * truth
    assert out.loc[best, "shrunk_sharpe"].mean() == pytest.approx(truth, rel=0.15)
    with pytest.raises(ValueError):
        empirical_bayes_sharpe(r.iloc[:, :3])


def test_empirical_bayes_sharpe_uses_autocorrelation_robust_t_stats():
    rng = np.random.default_rng(16)
    n_obs, n_trials, rho = 2000, 30, 0.5
    e = rng.standard_normal((n_obs, n_trials))
    u = np.zeros_like(e)
    for t in range(1, n_obs):
        u[t] = rho * u[t - 1] + e[t]
    r = pd.DataFrame(0.01 * u)
    plain_t = r.mean() / (r.std(ddof=1) / np.sqrt(n_obs))
    out = empirical_bayes_sharpe(r)
    # with rho = 0.5 the naive t-statistic is inflated by sqrt(3); the Newey-West one mostly is not
    assert plain_t.std() > 1.5
    assert out["t_stat"].std() < 0.8 * plain_t.std()


# ---------------------------------------------------------------------------------------------------
# False discovery rate estimates
# ---------------------------------------------------------------------------------------------------
def _bh(p):
    p = np.asarray(p, dtype=float)
    m = p.size
    order = np.argsort(p)
    ranked = m * p[order] / np.arange(1, m + 1)
    q = np.empty(m)
    q[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    return q


def test_storey_qvalues_against_benjamini_hochberg_and_simulated_truth():
    rng = np.random.default_rng(17)
    m = 20000
    is_true = rng.random(m) < 0.2
    z = rng.standard_normal(m) + np.where(is_true, 3.0, 0.0)
    p = pd.Series(norm.sf(z), index=[f"t{i}" for i in range(m)])
    q = storey_qvalues(p)
    assert q.name == "q_value" and list(q.index) == list(p.index)
    pi0 = q.attrs["pi0"]
    assert pi0 == pytest.approx(0.8, abs=0.03)
    np.testing.assert_allclose(q.to_numpy(), np.minimum(pi0 * _bh(p.to_numpy()), 1.0))
    # monotone in the p-value
    assert (np.diff(q.to_numpy()[np.argsort(p.to_numpy(), kind="mergesort")]) >= -1e-15).all()
    discovered = (q < 0.10).to_numpy()
    assert np.mean(~is_true[discovered]) == pytest.approx(0.10, abs=0.02)
    assert discovered.sum() > (_bh(p.to_numpy()) < 0.10).sum()

    # lam = 0 is plain Benjamini-Hochberg; all nulls give pi0 near one and no discovery
    np.testing.assert_allclose(storey_qvalues(p, lam=0.0).to_numpy(), _bh(p.to_numpy()))
    nulls = storey_qvalues(rng.random(5000))
    assert nulls.attrs["pi0"] > 0.93 and (nulls > 0.2).all()


def test_storey_qvalues_edge_cases():
    q = storey_qvalues(pd.Series([0.01, np.nan, 0.04, 0.9], index=list("abcd")))
    assert np.isnan(q["b"]) and q.drop("b").between(0.0, 1.0).all()
    tiny = storey_qvalues([1e-6, 1e-5, 1e-4])
    assert tiny.attrs["pi0"] > 0.0 and (tiny <= 1e-4).all()
    with pytest.raises(ValueError):
        storey_qvalues([0.2, 1.2])
    with pytest.raises(ValueError):
        storey_qvalues([0.2, 0.4], lam=1.0)
    with pytest.raises(ValueError):
        storey_qvalues([np.nan])


def test_easy_fdr_bound():
    rng = np.random.default_rng(18)
    m = 20000
    is_true = rng.random(m) < 0.15
    t = rng.standard_normal(m) + np.where(is_true, 3.0, 0.0)
    bound = easy_fdr_bound(t, 2.0)
    realised = np.mean(~is_true[np.abs(t) > 2.0])
    assert realised <= bound <= realised + 0.08
    assert bound == pytest.approx(2.0 * norm.sf(2.0) / np.mean(np.abs(t) > 2.0))
    # pure noise: the bound says every discovery may be false
    assert easy_fdr_bound(rng.standard_normal(5000), 2.0) > 0.9
    assert np.isnan(easy_fdr_bound([0.1, -0.3, 0.5], 2.0))
    with pytest.raises(ValueError):
        easy_fdr_bound([1.0, 2.0], threshold=0.0)


def test_no_warnings_on_ordinary_input():
    rng = np.random.default_rng(19)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        empirical_bayes_shrinkage(np.append(rng.standard_normal(60) * 2.0, 0.0))
        empirical_bayes_shrinkage(np.append(rng.standard_normal(60) * 2.0, 0.0), prior="mixture")
        storey_qvalues(rng.random(50))
        rademacher_antiserum(pd.DataFrame(rng.standard_normal((100, 5))))


def test_trial_registry_shortcuts():
    from factorlab.research import TrialRegistry

    rng = np.random.default_rng(20)
    idx = pd.bdate_range("2020-01-01", periods=750)
    reg = TrialRegistry()
    for i in range(12):
        drift = 0.0012 if i == 0 else 0.0
        reg.log(pd.Series(0.01 * rng.standard_normal(750) + drift, index=idx), name=f"trial_{i}", params={"i": i})

    report = reg.sharpe_inference(alternative_sr=1.0, prior_h1=0.1)
    assert len(report) == 12 and {"std_error", "psr", "dsr", "critical_sharpe", "observed_fdr"} <= set(report.columns)
    # deflated as the best of the trials logged: stricter than one trial alone
    alone = reg.sharpe_inference(deflate=False)
    assert (report["dsr"] < alone["dsr"]).all() and (report["critical_sharpe"] > alone["critical_sharpe"]).all()
    np.testing.assert_allclose(report["psr"], alone["psr"])
    np.testing.assert_allclose(reg.sharpe_inference(n_trials=1)["dsr"], alone["dsr"])
    # the registry passes its trial count with the average correlation of the trials, not an effective count
    from factorlab.research.sharpe_statistics import sharpe_inference_table

    mat = reg.returns_matrix()
    corr = mat.corr().to_numpy()
    avg = max(float((corr.sum() - 12) / (12 * 11)), 0.0)
    direct = sharpe_inference_table(mat, ann_factor=reg.ann_factor, n_trials=12, avg_correlation=avg)
    np.testing.assert_allclose(reg.sharpe_inference()["p_value"], direct["p_value"], rtol=1e-9)
    np.testing.assert_allclose(reg.sharpe_inference(avg_correlation=0.5)["dsr"], alone["dsr"])   # own inputs are kept
    best = report["sharpe"].idxmax()
    assert best == reg.best()

    shrunk = reg.shrunk_sharpe()
    assert len(shrunk) == 12 and (shrunk["shrunk_sharpe"].abs() <= shrunk["sharpe"].abs() + 1e-9).all()
    bounds = reg.rademacher(n_sims=300)
    assert len(bounds) == 12 and (bounds["lower_bound"] < bounds["estimate"]).all()
    assert bounds.attrs["n_obs"] == 750
    with pytest.raises(ValueError):
        TrialRegistry().sharpe_inference()



def test_registry_deflation_keeps_its_size_for_correlated_trials():
    """The best of 30 unskilled trials with a correlation of 0.7 passes the deflated test about 5% of the time."""
    from factorlab.research import TrialRegistry

    rng = np.random.default_rng(41)
    idx = pd.bdate_range("2021-01-01", periods=250)
    n_sims, passed = 300, 0
    for _ in range(n_sims):
        common = rng.standard_normal((250, 1))
        mat = 0.01 * (np.sqrt(0.7) * common + np.sqrt(0.3) * rng.standard_normal((250, 30)))
        reg = TrialRegistry()
        for i in range(30):
            reg.log(pd.Series(mat[:, i], index=idx), name=f"t{i}")
        passed += float(reg.sharpe_inference()["p_value"].min()) < 0.05
    assert passed / n_sims == pytest.approx(0.05, abs=0.035)


# ---------------------------------------------------------------------------------------------------
# Simultaneous bounds from the distribution of the largest error
# ---------------------------------------------------------------------------------------------------
def _trials(seed, t_obs=1000, n=100, rho=0.5, sharpe=0.0, good=0):
    rng = np.random.default_rng(seed)
    x = np.sqrt(rho) * rng.standard_normal((t_obs, 1)) + np.sqrt(1.0 - rho) * rng.standard_normal((t_obs, n))
    x[:, :good] += sharpe
    return pd.DataFrame(x, columns=[f"s{i}" for i in range(n)])


def test_bounds_hold_for_all_trials_at_once_and_find_what_the_antiserum_cannot():
    held, found, found_ras = 0, [], []
    truth = np.where(np.arange(60) < 10, 0.12, 0.0)
    for seed in range(120):
        x = _trials(seed, n=60, sharpe=0.12, good=10)
        out = simultaneous_bounds(x, n_boot=500, random_state=seed)
        held += bool((out["lower_bound"].to_numpy() <= truth).all())
        found.append(out["significant"].iloc[:10].mean())
        if seed < 5:
            found_ras.append(rademacher_antiserum(x, n_sims=200)["significant"].iloc[:10].mean())
    assert held / 120 >= 0.95 - 2.5 * np.sqrt(0.95 * 0.05 / 120)
    assert np.mean(found) > 0.5
    assert np.mean(found_ras) == 0.0


def test_critical_value_runs_from_one_trial_to_many_unrelated_ones():
    x = _trials(1, t_obs=2000, n=100, rho=0.0)
    alone = simultaneous_bounds(x[["s0"]], n_boot=20000, block=1)
    assert alone.attrs["critical_value"] == pytest.approx(norm.isf(0.05), abs=0.05)
    assert alone["lower_bound"].iloc[0] == pytest.approx(alone["lower_bound_alone"].iloc[0], abs=0.002)
    copies = pd.concat({i: x["s0"] * (1.0 + i) for i in range(50)}, axis=1)
    assert simultaneous_bounds(copies, n_boot=20000, block=1).attrs["critical_value"] == pytest.approx(alone.attrs["critical_value"], abs=1e-9)
    many = simultaneous_bounds(x, n_boot=20000, block=1)
    assert many.attrs["critical_value"] == pytest.approx(norm.isf(1.0 - 0.95 ** (1.0 / 100.0)), abs=0.1)
    # a p-value below delta and a positive bound are the same statement
    assert ((many["p_value"] <= 0.05) == many["significant"]).mean() > 0.98


def test_standard_errors_are_those_of_a_sharpe_ratio_and_of_a_dependent_mean():
    rng = np.random.default_rng(3)
    x = pd.DataFrame({"a": rng.standard_normal(20000) + 0.5})
    out = simultaneous_bounds(x, block=1)
    assert out["std_error"].iloc[0] == pytest.approx(np.sqrt((1.0 + 0.5 ** 2 / 2.0) / 20000), rel=0.03)
    ann = simultaneous_bounds(x, block=1, ann_factor=252)
    assert ann["lower_bound"].iloc[0] == pytest.approx(out["lower_bound"].iloc[0] * np.sqrt(252.0))
    e = rng.standard_normal(20000)
    y = np.empty(20000)
    y[0] = e[0]
    for t in range(1, 20000):
        y[t] = 0.5 * y[t - 1] + e[t]
    dep = simultaneous_bounds(pd.DataFrame({"y": y}), kind="mean")
    assert dep.attrs["block"] > 5
    assert dep["std_error"].iloc[0] == pytest.approx(2.0 / np.sqrt(20000), rel=0.12)     # 1 / (1 - 0.5)
    assert simultaneous_bounds(pd.DataFrame({"y": y}), kind="mean", block=1)["std_error"].iloc[0] < 0.65 * 2.0 / np.sqrt(20000)


def test_trials_with_different_histories_and_short_ones():
    x = _trials(4, n=4)
    x.loc[:399, "s1"] = np.nan
    x.loc[100:, "s2"] = np.nan
    x["flat"] = 0.001
    out = simultaneous_bounds(x, block=1)
    assert out["lower_bound"].isna().tolist() == [False, False, True, False, True]
    assert out["std_error"]["s1"] == pytest.approx(out["std_error"]["s0"] * np.sqrt(1000 / 600), rel=0.05)
    assert not out["significant"]["s2"]
    assert out.attrs["n_trials"] == 3
    assert (out["estimate"]["s1"] == pytest.approx(x["s1"].mean() / x["s1"].std()))


def test_bounds_reject_bad_input():
    x = _trials(5, n=3)
    for kwargs in ({"kind": "median"}, {"delta": 1.5}, {"n_boot": 10}, {"block": 0}, {"kind": "mean", "ann_factor": 252}):
        with pytest.raises(ValueError):
            simultaneous_bounds(x, **kwargs)
    with pytest.raises(ValueError):
        simultaneous_bounds(x.iloc[:20])
    with pytest.raises(ValueError):
        simultaneous_bounds(x.iloc[:200])                     # fewer than min_periods
    with pytest.warns(UserWarning, match="blocks"):
        simultaneous_bounds(x, block=50)


def test_registry_has_the_bounds():
    x = _trials(6, n=3) / 100.0
    x.index = pd.bdate_range("2020-01-01", periods=len(x))
    registry = TrialRegistry()
    for name in x:
        registry.log(x[name], params={"name": name}, name=name)
    out = registry.simultaneous_bounds()
    assert len(out) == 3 and (out["lower_bound"] < out["estimate"]).all()


def test_antiserum_with_overlapping_periods_needs_blocks():
    """21-day information coefficients read every day: without blocks the search looks smaller than it is."""
    rng = np.random.default_rng(11)
    hits, hits_block = 0, 0
    for _ in range(10):
        daily = pd.DataFrame(rng.standard_normal((1521, 60)) * 0.05)
        overlapping = daily.rolling(21).mean().dropna().reset_index(drop=True)
        with pytest.warns(UserWarning, match="not independent"):
            plain = rademacher_antiserum(overlapping, kind="bounded", n_sims=200)
        blocks = rademacher_antiserum(overlapping, kind="bounded", n_sims=200, block=42)
        assert blocks.attrs["block"] == 42 and blocks.attrs["n_obs"] == len(overlapping) // 42
        hits += int((plain["haircut_only"] > 0).any())
        hits_block += int((blocks["haircut_only"] > 0).any())
    assert hits >= 8 and hits_block <= 1


def test_antiserum_blocks_keep_the_estimate_and_scale_the_error():
    rng = np.random.default_rng(12)
    returns = pd.DataFrame(rng.standard_normal((2000, 30)) * 0.01 + 0.0005)
    one, ten = rademacher_antiserum(returns, n_sims=400), rademacher_antiserum(returns, n_sims=400, block=10)
    np.testing.assert_allclose(one["estimate"], ten["estimate"], rtol=1e-9)
    assert ten["estimation_error"].iloc[0] == pytest.approx(one["estimation_error"].iloc[0], rel=0.25)
    with pytest.raises(ValueError, match="block"):
        rademacher_antiserum(returns, block=200)


def test_simultaneous_bounds_give_no_bound_to_a_trial_with_few_blocks_of_its_own():
    """Late trials of overlapping returns: with the standard error of a handful of blocks they would pass for skill."""
    rng = np.random.default_rng(5)
    wrong = 0
    for _ in range(40):
        e = rng.standard_normal((2020, 30))
        x = pd.DataFrame(e).rolling(21).mean().dropna().reset_index(drop=True)
        x.iloc[:-300, :15] = np.nan
        with pytest.warns(UserWarning, match="15 trial"):
            out = simultaneous_bounds(x, kind="mean", block=42, n_boot=400)
        assert out["lower_bound"].iloc[:15].isna().all() and out["lower_bound"].iloc[15:].notna().all()
        assert not out["significant"].iloc[:15].any() and out.attrs["n_trials"] == 15
        wrong += bool(out["significant"].any())
    assert wrong <= 6                                          # 5% of 40 samples, with room for luck


def test_a_shorter_trial_pays_a_higher_critical_value():
    rng = np.random.default_rng(6)
    x = pd.DataFrame(rng.standard_normal((2000, 6)))
    x.iloc[:-300, 0] = np.nan
    out = simultaneous_bounds(x, kind="mean", block=10, n_boot=4000)
    paid = (out["estimate"] - out["lower_bound"]) / out["std_error"]
    assert paid[0] > paid[1] + 0.05
    assert np.allclose(paid[1:], out.attrs["critical_value"])


def test_bounds_put_the_dates_in_order_and_refuse_doubles():
    rng = np.random.default_rng(7)
    x = pd.DataFrame(rng.standard_normal((1200, 5)), index=pd.bdate_range("2020-01-01", periods=1200)).rolling(21).mean().dropna()
    mixed = x.sample(frac=1.0, random_state=1)
    pd.testing.assert_frame_equal(simultaneous_bounds(x, kind="mean", block=24), simultaneous_bounds(mixed, kind="mean", block=24))
    pd.testing.assert_frame_equal(
        rademacher_antiserum(x, kind="bounded", block=42), rademacher_antiserum(mixed, kind="bounded", block=42)
    )
    with pytest.raises(ValueError, match="same date"):
        simultaneous_bounds(pd.concat([x, x.iloc[:1]]))


def test_bounds_say_when_the_sample_is_too_short_for_its_blocks():
    rng = np.random.default_rng(8)
    x = pd.DataFrame(rng.standard_normal((620, 20))).rolling(21).mean().dropna()
    with pytest.warns(UserWarning, match="too narrow"):
        out = simultaneous_bounds(x, kind="mean")
    assert out.attrs["block"] == 15 < out.attrs["block_wanted"]


def test_rademacher_blocks_keep_the_latest_periods():
    x = pd.DataFrame({"a": np.r_[np.full(39, -1.0), np.tile([0.5, -0.5], 480)]})
    out = rademacher_antiserum(x, kind="bounded", block=48)
    assert out.attrs["n_left_out"] == 39 and out["estimate"].iloc[0] == pytest.approx(0.0, abs=1e-12)
