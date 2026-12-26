"""
Tests of the portfolio shrinkage module: the closed-form leave-one-out returns of ridge portfolios
against refits, Universal Portfolio Shrinkage (mixture, shrunk eigenvalues, reduction to one ridge),
its time-averaged variant, the three-fund rule of Lassance, Vanderveken and Vrins against the printed
formulas and their limits, and the walk-forward harness (manual recomputation, no look-ahead, scaling).
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from sklearn.covariance import ledoit_wolf

from factorlab.research.overfitting import TrialRegistry, sharpe_difference_test
from factorlab.research.portfolio_shrinkage import (
    WALK_FORWARD_METHODS,
    ThreeFundResult,
    UPSAResult,
    avg_upsa_mixture,
    default_ridge_grid,
    ridge_loo_returns,
    three_fund_rule,
    upsa_weights,
    walk_forward_portfolios,
)


# ---------------------------------------------------------------------------------------------------
# Simulated worlds
# ---------------------------------------------------------------------------------------------------
def _factor_world(seed, n=60):
    """Four strong factors (large variance, monthly Sharpe 0.15-0.25) and n - 4 weak ones (Sharpe near zero)."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    var = np.concatenate([[0.02, 0.012, 0.008, 0.005], np.geomspace(0.002, 0.00005, n - 4)])
    sharpe = np.concatenate([[0.25, 0.2, 0.15, 0.15], rng.normal(0.0, 0.03, n - 4)])
    return q @ (sharpe * np.sqrt(var)), (q * var) @ q.T


def _asset_world(seed, n=10):
    """Assets with one common factor and positive expected returns."""
    rng = np.random.default_rng(seed)
    beta = rng.uniform(0.6, 1.4, n)
    cov = np.outer(beta, beta) * 0.045**2 + np.diag(rng.uniform(0.03, 0.06, n) ** 2)
    return 0.005 * beta + rng.normal(0.0, 0.002, n), cov


def _true_sharpe(w, mu, cov):
    variance = float(w @ cov @ w)
    return float(w @ mu / np.sqrt(variance)) if variance > 0.0 else 0.0


def _frame(values, start="1980-01"):
    dates = pd.period_range(start, periods=len(values), freq="M").to_timestamp(how="end").normalize()
    return pd.DataFrame(values, index=dates, columns=[f"f{i}" for i in range(values.shape[1])])


def _factor_frame(seed, n=12, t=200):
    mu, cov = _factor_world(seed, n)
    return _frame(np.random.default_rng(1000 + seed).multivariate_normal(mu, cov, size=t))


def _altered_after(frame, cut, seed):
    """Copy of `frame` with every row after position `cut` replaced by different numbers."""
    other = frame.copy()
    rng = np.random.default_rng(seed)
    other.iloc[cut + 1 :] = rng.standard_normal(other.iloc[cut + 1 :].shape) * 0.2 + 0.05
    return other


def _ridge_portfolio(f, z):
    t, n = f.shape
    return np.linalg.solve(f.T @ f / t + z * np.eye(n), f.mean(axis=0))


# ---------------------------------------------------------------------------------------------------
# Leave-one-out returns of ridge portfolios
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(12, 4), (9, 15)])
def test_leave_one_out_closed_form_equals_refitting_without_each_row(shape):
    t, n = shape
    rng = np.random.default_rng(1)
    f = rng.standard_normal((t, n)) * 0.05 + 0.01
    grid = [1e-4, 1e-3, 1e-2, 0.1]
    loo = ridge_loo_returns(_frame(f), grid)
    assert loo.shape == (t, 4) and list(loo.columns) == grid and loo.index.equals(_frame(f).index)
    refit_same_divisor = np.empty((t, 4))
    refit_own_moments = np.empty((t, 4))
    for row in range(t):
        rest = np.delete(f, row, axis=0)
        for j, z in enumerate(grid):
            # the fit without the row, moments still divided by T
            pi = np.linalg.solve(rest.T @ rest / t + z * np.eye(n), rest.sum(axis=0) / t)
            refit_same_divisor[row, j] = f[row] @ pi
            # the ridge portfolio of the other T - 1 rows with their own moments, at the penalty z T / (T - 1)
            refit_own_moments[row, j] = f[row] @ _ridge_portfolio(rest, z * t / (t - 1))
    assert np.allclose(loo.to_numpy(), refit_same_divisor, rtol=1e-9, atol=1e-12)
    assert np.allclose(loo.to_numpy(), refit_own_moments, rtol=1e-9, atol=1e-12)
    # an array works too and the in-sample return differs from the leave-one-out one
    assert np.allclose(ridge_loo_returns(f, grid).to_numpy(), loo.to_numpy())
    in_sample = np.column_stack([f @ _ridge_portfolio(f, z) for z in grid])
    assert loo.to_numpy().mean(axis=0)[0] < in_sample.mean(axis=0)[0]


def test_default_grid_covers_the_nonzero_eigenvalues_and_scales_with_the_data():
    rng = np.random.default_rng(2)
    for t, n in ((80, 20), (30, 50)):
        f = rng.standard_normal((t, n)) * 0.03 + 0.002
        eig = np.linalg.eigvalsh(f.T @ f / t)
        nonzero = eig[eig > 1e-10 * eig.max()]
        assert len(nonzero) == min(t, n)
        grid = default_ridge_grid(f)
        assert len(grid) == 10 and np.all(np.diff(grid) > 0.0)
        assert grid[0] == pytest.approx(nonzero.min() / 10.0) and grid[-1] == pytest.approx(eig.max() * 10.0)
        assert np.allclose(np.diff(np.log(grid)), np.diff(np.log(grid))[0])       # log-spaced
        wide = default_ridge_grid(f, n_ridge=5, pad=100.0)
        assert len(wide) == 5 and wide[0] == pytest.approx(nonzero.min() / 100.0)
        assert np.allclose(default_ridge_grid(100.0 * f), 1e4 * grid)                # penalties are in squared return units


# ---------------------------------------------------------------------------------------------------
# UPSA
# ---------------------------------------------------------------------------------------------------
def test_with_a_one_point_grid_upsa_is_that_ridge_portfolio():
    f = _factor_frame(seed=3, n=8, t=90)
    z = 0.004
    pi = _ridge_portfolio(f.to_numpy(), z)
    loo = ridge_loo_returns(f, [z]).to_numpy()[:, 0]
    assert loo.mean() > 0.0
    plain = upsa_weights(f, ridge_grid=[z], normalize="none")
    assert isinstance(plain, UPSAResult) and plain.weights.index.equals(f.columns)
    # one ridge: the best size is mean / second moment of its leave-one-out returns
    assert plain.mixture.iloc[0] == pytest.approx(loo.mean() / np.mean(loo**2))
    assert np.allclose(plain.weights, plain.mixture.iloc[0] * pi)
    # with the trace normalisation the size of the mixture drops out
    eig = np.linalg.eigvalsh(f.to_numpy().T @ f.to_numpy() / len(f))
    traced = upsa_weights(f, ridge_grid=[z])
    assert np.allclose(traced.weights, pi * (eig.sum() + len(eig) * z) / eig.sum())
    assert np.allclose(traced.eigenvalues["shrunk"].to_numpy()[::-1], (eig + z) * eig.sum() / (eig.sum() + len(eig) * z))
    assert traced.details["best_ridge"] == z and traced.details["n_obs"] == 90 and traced.details["n_assets"] == 8


def test_mixture_is_non_negative_and_maximises_the_leave_one_out_utility():
    rng = np.random.default_rng(4)
    for seed, (t, n) in enumerate(((60, 20), (40, 70), (120, 12))):
        f = np.random.default_rng(seed).standard_normal((t, n)) * 0.05 + 0.01 * rng.standard_normal(n)
        res = upsa_weights(f, normalize="none")
        a = res.mixture.to_numpy()
        assert np.all(a >= 0.0) and np.any(a > 0.0)
        loo = ridge_loo_returns(f, res.mixture.index.to_numpy()).to_numpy()
        mean, second = loo.mean(axis=0), loo.T @ loo / t

        def utility(x):
            return float(x @ mean - 0.5 * x @ second @ x)

        assert res.details["loo_utility"] == pytest.approx(utility(a))
        # first-order conditions of max utility subject to a >= 0
        gradient = mean - second @ a
        scale = np.abs(mean).max()
        assert np.all(np.abs(gradient[a > 0.0]) < 1e-7 * scale) and np.all(gradient[a == 0.0] < 1e-7 * scale)
        # and no other non-negative mixture does better
        others = np.abs(rng.standard_normal((300, len(a)))) * a.max()
        slack = 1e-9 * abs(utility(a))
        assert utility(a) >= max(utility(x) for x in others) - slack
        # nor the best size of any single ridge
        assert utility(a) >= max(utility(np.eye(len(a))[j] * max(mean[j], 0.0) / second[j, j]) for j in range(len(a))) - slack


def test_shrunk_eigenvalues_reproduce_the_portfolio_and_keep_the_trace():
    f = _factor_frame(seed=5, n=15, t=100).to_numpy()
    t = len(f)
    values, vectors = np.linalg.eigh(f.T @ f / t)
    values, vectors = values[::-1], vectors[:, ::-1]
    mean = f.mean(axis=0)
    for normalize in ("trace", "none"):
        res = upsa_weights(f, normalize=normalize)
        sample, shrunk = res.eigenvalues["sample"].to_numpy(), res.eigenvalues["shrunk"].to_numpy()
        assert np.allclose(sample, values)
        # the portfolio is the Markowitz portfolio of a covariance with the shrunk eigenvalues
        assert np.allclose(res.weights, vectors @ ((vectors.T @ mean) / shrunk))
        assert np.all(np.diff(shrunk) <= 1e-15)                                     # order of the eigenvalues is kept
        grid, a = res.mixture.index.to_numpy(), res.mixture.to_numpy()
        inverse = (a[None, :] / (values[:, None] + grid[None, :])).sum(axis=1)       # f(lambda) = sum a_i / (lambda + z_i)
        if normalize == "trace":
            assert shrunk.sum() == pytest.approx(sample.sum())
            assert np.allclose(shrunk, 1.0 / (res.details["scale"] * inverse))
        else:
            assert res.details["scale"] == 1.0 and np.allclose(shrunk, 1.0 / inverse)
            assert np.allclose(res.weights, sum(a_i * _ridge_portfolio(f, z) for a_i, z in zip(a, grid)))
    # a given mixture is used as it is; under "trace" only its shape matters
    res = upsa_weights(f)
    again = upsa_weights(f, ridge_grid=res.mixture.index, mixture=3.0 * res.mixture.to_numpy())
    assert np.allclose(again.weights, res.weights) and np.allclose(again.mixture, 3.0 * res.mixture)
    # the result does not depend on the unit of the returns
    scaled = upsa_weights(100.0 * f)
    assert np.allclose(scaled.weights, res.weights / 100.0) and np.allclose(scaled.mixture.to_numpy(), res.mixture.to_numpy())


def _simplex_shortfall(loo, a):
    """Upper bound on the squared-error shortfall of a mixture on the simplex, relative to its squared error."""
    residual = loo @ a - 1.0
    gradient = loo.T @ residual
    return float(a @ gradient - gradient.min()) / (0.5 * float(residual @ residual))


def test_sum_to_one_mixture_is_optimal_when_a_penalty_lies_far_above_the_eigenvalues():
    """Grids whose largest penalty dwarfs the sample's eigenvalues: one column of tiny leave-one-out returns."""
    f = 0.02 * np.random.default_rng(0).normal(size=(30, 5)) + 0.004
    grid = np.array([1e-6, 1e-4, 1e-3, 1e-2, 1.0])
    assert grid[-1] > 1000 * np.linalg.eigvalsh(f.T @ f / 30).max()
    a = upsa_weights(f, grid, sum_to_one=True).mixture.to_numpy()
    assert a.sum() == pytest.approx(1.0, abs=1e-12) and np.all(a >= 0.0)
    np.testing.assert_allclose(a, [0.0, 0.4465, 0.5535, 0.0, 0.0], atol=5e-5)     # the QP optimum (SLSQP, CVXPY)
    loo = ridge_loo_returns(f, grid).to_numpy()
    assert _simplex_shortfall(loo, a) < 1e-10
    assert _simplex_shortfall(loo, np.array([0.0, 0.0, 1.0, 0.0, 0.0])) > 0.05   # what a rescaled iterate gave
    # many shapes, scales and grids: the optimality certificate holds everywhere
    rng = np.random.default_rng(1)
    for _ in range(40):
        t, n = int(rng.integers(20, 200)), int(rng.integers(3, 40))
        scale = 10.0 ** rng.uniform(-3.0, -1.0)
        panel = scale * rng.normal(size=(t, n)) + scale * rng.uniform(0.0, 0.3)
        for wide in (10.0 ** np.arange(-8, 1), np.logspace(-10, 2, 13)):
            mix = upsa_weights(panel, wide, sum_to_one=True).mixture.to_numpy()
            assert mix.sum() == pytest.approx(1.0, abs=1e-12) and np.all(mix >= 0.0)
            assert _simplex_shortfall(ridge_loo_returns(panel, wide).to_numpy(), mix) < 1e-9


def test_sum_to_one_mixture_lies_on_the_simplex_and_is_optimal_there():
    rng = np.random.default_rng(6)
    for seed, (t, n) in enumerate(((60, 20), (40, 70))):
        f = np.random.default_rng(10 + seed).standard_normal((t, n)) * 0.05 + 0.01 * rng.standard_normal(n)
        res = upsa_weights(f, sum_to_one=True, normalize="none")
        a = res.mixture.to_numpy()
        assert a.sum() == pytest.approx(1.0, abs=1e-12) and np.all(a >= 0.0)
        loo = ridge_loo_returns(f, res.mixture.index.to_numpy()).to_numpy()
        mean, second = loo.mean(axis=0), loo.T @ loo / t
        gradient = mean - second @ a                    # equal on the support, not larger elsewhere
        support = a > 1e-10
        scale = np.abs(gradient).max()
        assert np.ptp(gradient[support]) < 1e-6 * scale
        assert np.all(gradient[~support] <= gradient[support].min() + 1e-6 * scale)

        def utility(x):
            return float(x @ mean - 0.5 * x @ second @ x)

        simplex = rng.dirichlet(np.ones(len(a)), size=300)
        slack = 1e-9 * abs(utility(a))
        assert utility(a) >= max(utility(x) for x in simplex) - slack and utility(a) >= max(utility(e) for e in np.eye(len(a))) - slack
        free = upsa_weights(f, normalize="none")
        assert free.details["loo_utility"] >= res.details["loo_utility"] - 1e-12     # a constraint cannot help


def test_upsa_beats_markowitz_and_matches_a_single_ridge_on_strong_and_weak_factors():
    # 60 factors, 120 months. The Sharpe ratio of each portfolio is computed with the true moments.
    upsa, markowitz, ridge_loo, ridge_all = [], [], [], []
    for seed in range(20):
        mu, cov = _factor_world(seed)
        f = np.random.default_rng(10_000 + seed).multivariate_normal(mu, cov, size=120)
        res = upsa_weights(f)
        grid = res.mixture.index.to_numpy()
        sample = np.cov(f, rowvar=False)
        upsa.append(_true_sharpe(res.weights.to_numpy(), mu, cov))
        markowitz.append(_true_sharpe(np.linalg.solve(sample, f.mean(axis=0)), mu, cov))
        each = [_true_sharpe(_ridge_portfolio(f, z), mu, cov) for z in grid]
        ridge_all.append(each)
        ridge_loo.append(each[list(grid).index(res.details["best_ridge"])])
    upsa, markowitz, ridge_loo = np.array(upsa), np.array(markowitz), np.array(ridge_loo)
    assert upsa.mean() > markowitz.mean() + 0.08 and (upsa > markowitz).mean() >= 0.9
    # the ridge chosen by the same leave-one-out criterion is as good, within noise
    assert abs(upsa.mean() - ridge_loo.mean()) < 0.03
    # and UPSA is close to the single penalty that is best on average, which is known only with hindsight
    assert upsa.mean() > 0.9 * np.mean(ridge_all, axis=0).max()


def test_upsa_finds_nothing_in_pure_noise():
    sharpes, flat = [], 0
    for seed in range(30):
        rng = np.random.default_rng(seed)
        f = rng.standard_normal((120, 40)) * 0.03                       # no factor has a mean
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res = upsa_weights(f)
        fresh = rng.standard_normal((2000, 40)) * 0.03 @ res.weights.to_numpy()
        flat += int(not (res.mixture > 0.0).any())
        sharpes.append(fresh.mean() / fresh.std() if fresh.std() > 0.0 else 0.0)
    assert abs(np.mean(sharpes)) < 0.02 and np.max(np.abs(sharpes)) < 0.1
    assert flat >= 3                                                    # in a share of the samples it holds nothing at all
    # a sample in which every ridge portfolio loses out of sample: zero mixture, zero weights, a warning
    f = np.random.default_rng(0).standard_normal((40, 10)) * 0.03
    f = f - f.mean(axis=0) + 1e-6
    with pytest.warns(RuntimeWarning, match="no ridge portfolio has a positive leave-one-out mean"):
        res = upsa_weights(f)
    assert (res.mixture == 0.0).all() and (res.weights == 0.0).all() and res.eigenvalues["shrunk"].isna().all()
    assert res.details["loo_utility"] == 0.0 and np.isnan(res.details["scale"])


# ---------------------------------------------------------------------------------------------------
# AvgUPSA
# ---------------------------------------------------------------------------------------------------
def test_averaged_mixture_is_the_running_mean_of_the_mixtures_of_all_calibrations_so_far():
    f = _factor_frame(seed=7, n=10, t=90)
    average, single = avg_upsa_mixture(f, window=40, step=5)
    assert list(average.index) == list(f.index[39::5]) and average.index.equals(single.index)
    grid = default_ridge_grid(f.iloc[:40])                                # the grid of the first window, kept
    assert np.allclose(average.columns.to_numpy(dtype=float), grid) and average.columns.equals(single.columns)
    shares = []
    for k, t in enumerate(range(39, 90, 5)):
        window = f.iloc[t - 39 : t + 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            a = upsa_weights(window, ridge_grid=grid).mixture.to_numpy()
        assert np.allclose(single.iloc[k], a)
        shares.append(a / a.sum() if a.sum() > 0.0 else a)
        assert np.allclose(average.iloc[k], np.mean(shares, axis=0))
    assert np.all(average.to_numpy() >= 0.0) and average.sum(axis=1).max() <= 1.0 + 1e-12
    # the AvgUPSA portfolio of a window is UPSA with the averaged mixture
    last = f.iloc[-45:-5]
    portfolio = upsa_weights(last, ridge_grid=grid, mixture=average.loc[last.index[-1]])
    by_hand = sum(a * _ridge_portfolio(last.to_numpy(), z) for a, z in zip(average.loc[last.index[-1]], grid))
    assert np.allclose(portfolio.weights / portfolio.details["scale"], by_hand)
    # with the constraint of Ruelloux et al. the mixtures already sum to one and the average is their plain mean
    average_1, single_1 = avg_upsa_mixture(f, window=40, step=5, sum_to_one=True)
    assert np.allclose(single_1.sum(axis=1), 1.0) and np.allclose(average_1, single_1.expanding().mean())
    # expanding window
    expanding, _ = avg_upsa_mixture(f, window=None, min_periods=60, step=10, ridge_grid=[1e-4, 1e-3, 1e-2])
    assert list(expanding.index) == list(f.index[59::10]) and list(expanding.columns) == [1e-4, 1e-3, 1e-2]


def test_averaged_mixture_never_looks_ahead():
    f = _factor_frame(seed=8, n=10, t=120)
    cut = 80
    other = _altered_after(f, cut, seed=9)
    for kwargs in (dict(window=40, step=3), dict(window=None, min_periods=30, step=7), dict(window=40, sum_to_one=True)):
        a, m = avg_upsa_mixture(f, **kwargs)
        b, n = avg_upsa_mixture(other, **kwargs)
        assert a.loc[: f.index[cut]].equals(b.loc[: f.index[cut]]) and m.loc[: f.index[cut]].equals(n.loc[: f.index[cut]])
        assert len(a.loc[: f.index[cut]]) > 5 and not a.loc[f.index[cut + 1] :].equals(b.loc[f.index[cut + 1] :])
        short, _ = avg_upsa_mixture(f.iloc[: cut + 1], **kwargs)
        assert short.equals(a.loc[: f.index[cut]])


# ---------------------------------------------------------------------------------------------------
# Three-fund rule
# ---------------------------------------------------------------------------------------------------
def _incomplete_beta(x, a, b):
    return quad(lambda y: y ** (a - 1.0) * (1.0 - y) ** (b - 1.0), 0.0, x)[0]


def test_three_fund_rule_equals_the_printed_formulas_computed_step_by_step():
    mu, cov = _asset_world(seed=1, n=6)
    f = np.random.default_rng(2).multivariate_normal(mu, cov, size=50)
    t, n, gamma = 50, 6, 4.0
    res = three_fund_rule(_frame(f), gamma)
    assert isinstance(res, ThreeFundResult) and list(res.weights.index) == [f"f{i}" for i in range(n)]
    det = res.details
    m = f.mean(axis=0)
    scatter = (f - m).T @ (f - m)
    w_smv = np.linalg.solve(scatter / (t - n - 2), m) / gamma
    s_ml = scatter / t
    w_ew = np.full(n, 1.0 / n)
    mu_ew, sigma2_ew = w_ew @ m, w_ew @ s_ml @ w_ew
    th, th_ew = m @ np.linalg.solve(s_ml, m), mu_ew**2 / sigma2_ew
    ps = th - th_ew
    for name, value in (("mu_ew", mu_ew), ("sigma2_ew", sigma2_ew), ("theta2", th), ("theta2_ew", th_ew), ("psi2", ps),
                        ("gamma_ew", mu_ew / sigma2_ew), ("smv_net", w_smv.sum())):
        assert det[name] == pytest.approx(value, rel=1e-9), name
    # adjusted estimators as printed (Kan-Zhou 2007; Kan-Wang 2023), the incomplete beta function by quadrature
    th_adj = ((t - n - 2) * th - n) / t + 2.0 * th ** (n / 2) * (1.0 + th) ** (-(t - 2) / 2) / (
        t * _incomplete_beta(th / (1.0 + th), n / 2, (t - n) / 2))
    ps_adj = ((t - n - 2) * ps - (n - 1) * (1.0 + th_ew)) / t + 2.0 * (1.0 + th_ew) ** ((t - n) / 2) * ps ** ((n - 1) / 2) * (
        1.0 + th) ** ((3 - t) / 2) / (t * _incomplete_beta(ps / (1.0 + th), (n - 1) / 2, (t - n) / 2))
    assert det["theta2_adj"] == pytest.approx(th_adj, rel=1e-7) and det["psi2_adj"] == pytest.approx(ps_adj, rel=1e-7)
    assert th_adj > ((t - n - 2) * th - n) / t and th_adj > 0.0 and ps_adj > 0.0
    c = (t - n - 2) * (t - 2) / ((t - n - 1) * (t - n - 4))
    d = c * n / t + (c - 1.0) * th_adj
    k1 = ps_adj / (ps_adj + d)
    k2_raw = (mu_ew / sigma2_ew) / gamma * (1.0 - k1)
    ell = np.sqrt(sigma2_ew) * (gamma - mu_ew / sigma2_ew)
    delta = 1.0 / (1.0 + t * ell**2)
    k2 = (1.0 - delta) * k2_raw + delta * (1.0 - k1)
    assert det["c"] == pytest.approx(c) and det["d"] == pytest.approx(d, rel=1e-7) and det["delta"] == pytest.approx(delta)
    assert res.kappa_smv == pytest.approx(k1, rel=1e-7) and res.kappa_ew == pytest.approx(k2, rel=1e-7)
    assert np.allclose(res.weights, k1 * w_smv + k2 * w_ew, rtol=1e-7)
    assert res.cash == pytest.approx(1.0 - res.weights.sum())
    # the other two rules
    plain = three_fund_rule(f, gamma, rule="unconstrained")
    assert plain.kappa_smv == pytest.approx(k1, rel=1e-7) and plain.kappa_ew == pytest.approx(k2_raw, rel=1e-7)
    assert plain.kappa_ew == pytest.approx(det["kappa_ew_unshrunk"])
    tied = three_fund_rule(f, gamma, rule="constrained")
    assert tied.kappa_smv == pytest.approx((ps_adj + ell**2) / (ps_adj + ell**2 + d), rel=1e-7)
    assert tied.kappa_smv + tied.kappa_ew == pytest.approx(1.0) and tied.kappa_smv >= k1
    # at gamma = gamma_ew the three rules are the same portfolio (the paper's remark after its Proposition 1)
    at_ew = [three_fund_rule(f, det["gamma_ew"], rule=r) for r in ("shrinkage", "unconstrained", "constrained")]
    assert at_ew[0].details["delta"] == pytest.approx(1.0)
    assert np.allclose(at_ew[0].weights, at_ew[1].weights) and np.allclose(at_ew[0].weights, at_ew[2].weights)


def test_three_fund_coefficients_stay_in_sensible_ranges():
    for seed in range(30):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(2, 30))
        t = n + 5 + int(rng.integers(0, 150))
        mu, cov = _asset_world(seed, n)
        f = rng.multivariate_normal(mu if seed % 3 else np.zeros(n), cov, size=t)
        gamma = float(rng.choice([1.0, 5.0, 15.0]))
        res = three_fund_rule(f, gamma)
        det = res.details
        assert 0.0 <= res.kappa_smv < 1.0 and 0.0 <= det["delta"] <= 1.0
        assert det["theta2_adj"] >= 0.0 and det["psi2_adj"] >= 0.0 and det["d"] > 0.0 and det["c"] >= 1.0
        low, high = sorted([det["kappa_ew_unshrunk"], 1.0 - res.kappa_smv])
        assert low - 1e-12 <= res.kappa_ew <= high + 1e-12              # between the raw coefficient and its target
        assert np.all(np.isfinite(res.weights)) and res.cash == pytest.approx(1.0 - res.weights.sum())
        tied = three_fund_rule(f, gamma, rule="constrained")
        assert 0.0 <= tied.kappa_ew <= 1.0 and tied.kappa_smv >= res.kappa_smv - 1e-12


def test_three_fund_rule_tends_to_mean_variance_with_long_samples_and_to_equal_weight_and_cash_with_short_ones():
    gamma = 5.0
    for world in (3, 4):
        mu, cov = _asset_world(seed=world, n=5)
        rng = np.random.default_rng(4)
        medium = three_fund_rule(rng.multivariate_normal(mu, cov, size=4000), gamma)
        long = three_fund_rule(rng.multivariate_normal(mu, cov, size=400_000), gamma)
        assert medium.kappa_smv < long.kappa_smv and long.kappa_smv > 0.99 and abs(long.kappa_ew) < 0.01
        assert long.details["d"] < 2e-5 < medium.details["d"]
        assert np.allclose(long.weights, np.linalg.solve(cov, mu) / gamma, atol=0.05)   # the true mean-variance portfolio
        assert long.cash == pytest.approx(1.0 - (np.linalg.solve(cov, mu) / gamma).sum(), abs=0.1)
    # T = N + 5: the estimation risk d is at least c N / T = 13.8 and the optimizer gets almost nothing
    mu, cov = _asset_world(seed=5, n=20)
    short, longer = [], []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        res = three_fund_rule(rng.multivariate_normal(mu, cov, size=25), gamma)
        assert res.details["c"] == pytest.approx(17.25) and res.details["d"] > 13.8
        assert res.kappa_smv < 0.06                                   # below 1 / c
        assert abs(res.kappa_ew - (1.0 - res.kappa_smv)) <= abs(res.details["kappa_ew_unshrunk"] - (1.0 - res.kappa_smv)) + 1e-12
        short.append(res.kappa_smv)
        longer.append(three_fund_rule(rng.multivariate_normal(mu, cov, size=60), gamma).kappa_smv)
    assert np.mean(short) < 0.03 and np.mean(short) < 0.3 * np.mean(longer)


def test_three_fund_theory_holds_in_simulation_and_the_estimated_rule_avoids_the_losses_of_mean_variance():
    # With the true coefficients k1 and k2 the expected out-of-sample utility of k1 w_smv + k2 w_ew is
    # theta^2 / (2 gamma) - d k1 / (2 gamma), where w_smv uses the covariance divided by T - N - 2.
    # A Monte Carlo mean that agrees with it confirms c, d, k1, k2 and that scaling together.
    n, t, gamma = 10, 120, 5.0
    mu, cov = _asset_world(seed=1, n=n)
    ew = np.full(n, 1.0 / n)
    theta2 = mu @ np.linalg.solve(cov, mu)
    psi2 = theta2 - (ew @ mu) ** 2 / (ew @ cov @ ew)
    c = (t - n - 2) * (t - 2) / ((t - n - 1) * (t - n - 4))
    d = c * n / t + (c - 1.0) * theta2
    k1 = psi2 / (psi2 + d)
    k2 = (ew @ mu) / (ew @ cov @ ew) / gamma * (1.0 - k1)

    def utility(w):
        return float(w @ mu - 0.5 * gamma * w @ cov @ w)

    rng = np.random.default_rng(99)
    oracle, estimated, sample_mv, theta_unbiased, kappa_estimated = [], [], [], [], []
    for _ in range(1200):
        f = rng.multivariate_normal(mu, cov, size=t)
        plain = three_fund_rule(f, gamma, rule="unconstrained")
        m = f.mean(axis=0)
        w_smv = np.linalg.solve((f - m).T @ (f - m) / (t - n - 2), m) / gamma
        oracle.append(utility(k1 * w_smv + k2 * ew))
        sample_mv.append(utility(w_smv))
        fitted = three_fund_rule(f, gamma)
        estimated.append(utility(fitted.weights.to_numpy()))
        kappa_estimated.append(fitted.kappa_smv)
        theta_unbiased.append(((t - n - 2) * plain.details["theta2"] - n) / t)
    theory = theta2 / (2.0 * gamma) - d * k1 / (2.0 * gamma)
    error = np.std(oracle, ddof=1) / np.sqrt(len(oracle))
    assert abs(np.mean(oracle) - theory) < 4.0 * error and error < 0.1 * theory
    # the first term of the Kan-Zhou estimator is unbiased when theta^2 uses the maximum-likelihood covariance
    assert abs(np.mean(theta_unbiased) - theta2) < 4.0 * np.std(theta_unbiased, ddof=1) / np.sqrt(len(theta_unbiased))
    # with estimated coefficients the rule is below the oracle but avoids the losses of plain mean-variance
    assert np.mean(sample_mv) < -2.0 * theory
    assert np.mean(sample_mv) + 2.0 * theory < np.mean(estimated) < np.mean(oracle)
    assert np.mean(estimated) > 3.0 * np.std(estimated, ddof=1) / np.sqrt(len(estimated))       # and above holding cash
    # the adjusted estimators are biased upward here, so the estimated coefficient exceeds the oracle one on average
    assert np.mean(kappa_estimated) > k1


# ---------------------------------------------------------------------------------------------------
# Walk-forward harness
# ---------------------------------------------------------------------------------------------------
def _scaled_to(w, cov, target):
    return w * target / np.sqrt(w @ cov @ w)


def test_walk_forward_equals_a_manual_computation_at_a_rebalance():
    f = _factor_frame(seed=11, n=8, t=150)
    out = walk_forward_portfolios(f, window=60, step=4, risk_aversion=3.0)
    assert list(out.columns) == list(WALK_FORWARD_METHODS) and out.index.equals(f.index)
    assert out.iloc[:60].isna().all().all() and out.iloc[60:].notna().all().all()
    weights, details = out.attrs["weights"], out.attrs["details"]
    rebalances = f.index[59:149:4]
    grid = np.array(out.attrs["ridge_grid"])
    assert np.allclose(grid, default_ridge_grid(f.iloc[:60]))
    shares = []
    for k, date in enumerate(rebalances):
        pos = f.index.get_loc(date)
        window = f.iloc[pos - 59 : pos + 1]
        x = window.to_numpy()
        yardstick = ledoit_wolf(x)[0]
        ew = np.full(8, 1.0 / 8.0)
        target = np.sqrt(ew @ yardstick @ ew)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            upsa = upsa_weights(window, ridge_grid=grid)
        a = upsa.mixture.to_numpy()
        shares.append(a / a.sum() if a.sum() > 0.0 else a)
        if k not in (0, 7, len(rebalances) - 1):
            continue
        expected = {
            "equal_weight": ew,
            "markowitz": _scaled_to(np.linalg.solve(np.cov(x, rowvar=False), x.mean(axis=0)), yardstick, target),
            "ridge": _scaled_to(_ridge_portfolio(x, upsa.details["best_ridge"]), yardstick, target),
            "three_fund": three_fund_rule(window, 3.0).weights.to_numpy(),
        }
        if a.sum() > 0.0:
            expected["upsa"] = _scaled_to(upsa.weights.to_numpy(), yardstick, target)
        average = np.mean(shares, axis=0)
        if average.sum() > 0.0:
            expected["avg_upsa"] = _scaled_to(upsa_weights(window, ridge_grid=grid, mixture=average).weights.to_numpy(), yardstick, target)
        for method, w in expected.items():
            assert list(weights[method].index) == list(rebalances)
            assert np.allclose(weights[method].loc[date], w, rtol=1e-7, atol=1e-10), method
            held = f.iloc[pos + 1 : pos + 5].to_numpy() @ w                # held over the next four rows
            assert np.allclose(out[method].iloc[pos + 1 : pos + 5], held, rtol=1e-7, atol=1e-12), method
        assert details["ridge_penalty"].loc[date] == upsa.details["best_ridge"]
        assert np.allclose(details["mixture"].loc[date], a) and np.allclose(details["avg_mixture"].loc[date], average)
        fund = three_fund_rule(window, 3.0)
        assert np.allclose(details["three_fund"].loc[date], [fund.kappa_smv, fund.kappa_ew, fund.cash])
    assert np.allclose(out["equal_weight"].iloc[60:], f.iloc[60:].mean(axis=1))
    # the averaged mixture of the harness is the one of avg_upsa_mixture on the same schedule
    average, single = avg_upsa_mixture(f, window=60, step=4)
    assert average.index.equals(details["avg_mixture"].index)
    assert np.allclose(average, details["avg_mixture"]) and np.allclose(single, details["mixture"])
    assert out.attrs["settings"] == {"window": 60, "step": 4, "min_periods": 60, "vol_target": None, "sum_to_one": False,
                                     "risk_aversion": 3.0, "three_fund": "shrinkage", "scale_cov": "ledoit_wolf"}


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(window=50),
        dict(window=50, step=5, vol_target=0.02, scale_cov="sample"),
        dict(window=None, min_periods=40, step=3, sum_to_one=True),
        dict(window=50, min_periods=30, ridge_grid=[1e-5, 1e-4, 1e-3, 1e-2], three_fund="constrained"),
    ],
)
def test_walk_forward_never_looks_ahead(kwargs):
    f = _factor_frame(seed=12, n=9, t=130)
    f.iloc[:70, 3] = np.nan                                               # a factor that starts late
    cut = 95
    other = _altered_after(f, cut, seed=13)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        a = walk_forward_portfolios(f, **kwargs)
        b = walk_forward_portfolios(other, **kwargs)
        short = walk_forward_portfolios(f.iloc[: cut + 1], **kwargs)
    date = f.index[cut]
    assert a.loc[:date].equals(b.loc[:date])                              # returns realised up to the cut
    assert a.loc[:date].notna().sum().min() > 20 and not a.loc[f.index[cut + 1] :].equals(b.loc[f.index[cut + 1] :])
    for method in WALK_FORWARD_METHODS:                                   # and the weights decided up to the cut
        assert a.attrs["weights"][method].loc[:date].equals(b.attrs["weights"][method].loc[:date]), method
    for name, table in a.attrs["details"].items():
        assert table.loc[:date].equals(b.attrs["details"][name].loc[:date]), name
    assert a.attrs["ridge_grid"] == b.attrs["ridge_grid"]
    # the sample that ends at the cut gives the same history (it has one rebalance less when the last
    # row is a rebalance row, because nothing is earned after it)
    assert short.equals(a.loc[:date])
    for method in WALK_FORWARD_METHODS:
        early = short.attrs["weights"][method]
        assert early.equals(a.attrs["weights"][method].iloc[: len(early)]), method


def test_walk_forward_scales_every_free_portfolio_to_the_same_ex_ante_volatility():
    f = _factor_frame(seed=14, n=10, t=140)
    out = walk_forward_portfolios(f, window=60, step=10)
    weights, details = out.attrs["weights"], out.attrs["details"]
    for date in weights["upsa"].index:
        window = f.loc[:date].iloc[-60:].to_numpy()
        yardstick = ledoit_wolf(window)[0]
        held = {m: weights[m].loc[date].to_numpy() for m in WALK_FORWARD_METHODS}
        vol = {m: float(np.sqrt(w @ yardstick @ w)) for m, w in held.items()}
        for method in ("markowitz", "ridge", "upsa", "avg_upsa"):
            if np.any(weights[method].loc[date] != 0.0):
                assert vol[method] == pytest.approx(vol["equal_weight"], rel=1e-9), method
        assert weights["equal_weight"].loc[date].sum() == pytest.approx(1.0)
        # the three-fund rule keeps the cash share its own rule chose
        assert np.allclose(weights["three_fund"].loc[date], three_fund_rule(f.loc[:date].iloc[-60:], 5.0).weights)
        assert details["ex_ante_vol"].loc[date, "equal_weight"] == pytest.approx(vol["equal_weight"])
    assert details["scale"]["equal_weight"].isna().all() and details["scale"]["three_fund"].isna().all()
    assert np.allclose(details["scale"]["markowitz"] * details["ex_ante_vol"]["markowitz"], details["ex_ante_vol"]["equal_weight"])
    # with a target every method, equal weight and the three-fund rule included, has that ex-ante volatility
    fixed = walk_forward_portfolios(f, window=60, step=10, vol_target=0.03, scale_cov="sample")
    for date in fixed.attrs["weights"]["upsa"].index:
        sample = np.cov(f.loc[:date].iloc[-60:].to_numpy(), rowvar=False)
        for method in WALK_FORWARD_METHODS:
            w = fixed.attrs["weights"][method].loc[date].to_numpy()
            if np.any(w != 0.0):
                assert float(np.sqrt(w @ sample @ w)) == pytest.approx(0.03, rel=1e-9), method
    # a callable yardstick; scaling the returns scales the returns of the scaled portfolios and nothing else
    diagonal = walk_forward_portfolios(f, methods=("equal_weight", "upsa"), window=60, scale_cov=lambda x: np.diag(x.var(axis=0, ddof=1)))
    assert diagonal.attrs["settings"]["scale_cov"] == "<lambda>" and diagonal["upsa"].iloc[60:].notna().all()
    free = ["equal_weight", "markowitz", "ridge", "upsa", "avg_upsa"]
    bigger = walk_forward_portfolios(10.0 * f, methods=free, window=60, step=10)
    assert np.allclose(bigger.iloc[60:], 10.0 * out[free].iloc[60:], rtol=1e-6)


def test_walk_forward_handles_late_factors_missing_returns_and_expanding_windows():
    f = _factor_frame(seed=15, n=6, t=100)
    f.iloc[:55, 2] = np.nan                                               # starts late
    f.iloc[90, 4] = np.nan                                                # one missing month of a held factor
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = walk_forward_portfolios(f, methods=("equal_weight", "upsa", "three_fund"), window=30)
    w = out.attrs["weights"]["equal_weight"]
    late = w["f2"]
    assert late.loc[: f.index[83]].isna().all() and late.loc[f.index[84] : f.index[89]].notna().all()   # 30 complete rows at row 84
    assert np.allclose(w.loc[f.index[40]].dropna(), 1.0 / 5.0) and np.allclose(w.loc[f.index[85]].dropna(), 1.0 / 6.0)
    assert out[["equal_weight", "three_fund"]].iloc[90].isna().all()      # a held factor has no return: unknown
    assert np.isnan(out["upsa"].iloc[90]) or (out.attrs["weights"]["upsa"].loc[f.index[89], "f4"] == 0.0)
    assert w["f4"].loc[f.index[90] : f.index[98]].isna().all()            # then it is out until its window is complete again
    assert out.iloc[91:].notna().all().all()
    # expanding window, first fit after 40 rows, rebalanced every 12 rows
    grown = walk_forward_portfolios(_factor_frame(seed=16, n=6, t=100), window=None, min_periods=40, step=12, methods=("markowitz",))
    dates = grown.attrs["weights"]["markowitz"].index
    assert list(dates) == list(grown.index[39:99:12]) and grown.iloc[:40].isna().all().all() and grown.iloc[40:].notna().all().all()
    x = _factor_frame(seed=16, n=6, t=100).iloc[:52].to_numpy()             # second rebalance uses all 52 rows so far
    direction = np.linalg.solve(np.cov(x, rowvar=False), x.mean(axis=0))
    held = grown.attrs["weights"]["markowitz"].iloc[1].to_numpy()
    assert np.allclose(held / np.abs(held).sum(), direction / np.abs(direction).sum())


def test_walk_forward_with_more_factors_than_months_warns_and_still_ranks_shrinkage_above_markowitz():
    upsa, markowitz, ridge, avg = [], [], [], []
    for seed in range(3):
        mu, cov = _factor_world(seed, n=70)
        f = _frame(np.random.default_rng(500 + seed).multivariate_normal(mu, cov, size=220))
        with pytest.warns(RuntimeWarning) as caught:
            out = walk_forward_portfolios(f, window=60)
        messages = " | ".join(str(c.message) for c in caught)
        assert "'markowitz' used the pseudo-inverse" in messages and "'three_fund' could not be computed at 160 of 160" in messages
        assert out["three_fund"].isna().all() and out.attrs["details"]["three_fund"].isna().all().all()
        sharpe = out.mean() / out.std()
        upsa.append(sharpe["upsa"]), markowitz.append(sharpe["markowitz"]), ridge.append(sharpe["ridge"]), avg.append(sharpe["avg_upsa"])
        assert (out.attrs["details"]["mixture"].fillna(0.0) >= 0.0).all().all()
    assert np.mean(upsa) > np.mean(markowitz) + 0.05 and np.mean(avg) > np.mean(markowitz) + 0.03
    assert np.mean(upsa) > np.mean(ridge) - 0.1


def test_walk_forward_attrs_survive_copies_and_concatenation():
    f = _factor_frame(seed=17, n=5, t=80)
    a = walk_forward_portfolios(f, methods=("equal_weight", "ridge"), window=40)
    b = walk_forward_portfolios(f, methods=("equal_weight", "ridge"), window=50)
    assert a.copy().attrs["weights"] is a.attrs["weights"]                # shared, not deep-copied at every operation
    stacked = pd.concat([a, b])                                           # pandas compares attrs here; it must not raise
    assert len(stacked) == 160
    assert set(a.attrs) == {"weights", "details", "ridge_grid", "settings"} and set(a.attrs["weights"]) == {"equal_weight", "ridge"}
    assert set(a.attrs["details"]) == {"ridge_penalty", "ex_ante_vol", "scale"}
    assert a.attrs["details"]["ridge_penalty"].isin(a.attrs["ridge_grid"]).all()


def test_walk_forward_columns_can_be_logged_as_trials_and_compared_with_the_library_tests():
    mu, cov = _factor_world(seed=21, n=30)
    f = _frame(np.random.default_rng(22).multivariate_normal(mu, cov, size=300))
    out = walk_forward_portfolios(f, window=60)
    registry = TrialRegistry(ann_factor=12)
    for method in out.columns:                                           # every method is a trial, not only the best one
        registry.log(out[method], name=f"shrinkage_{method}", params=dict(out.attrs["settings"], method=method))
    assert registry.n_trials == len(WALK_FORWARD_METHODS)
    matrix = registry.returns_matrix(how="inner")
    assert matrix.shape == (240, 6) and np.allclose(matrix.to_numpy(), out.iloc[60:].to_numpy())
    monthly = out.mean() / out.std()
    assert np.allclose(registry.trials["sharpe"].to_numpy(), monthly.to_numpy() * np.sqrt(12.0))
    # the library's test of a Sharpe-ratio difference (Ledoit-Wolf 2008) on two of the columns
    test = sharpe_difference_test(out["upsa"], out["markowitz"], ann_factor=12)
    assert test["n_obs"] == 240 and test["difference"] == pytest.approx((monthly["upsa"] - monthly["markowitz"]) * np.sqrt(12.0), rel=1e-2)
    assert test["difference"] > 0.0 and 0.0 <= test["p_value"] <= 1.0


# ---------------------------------------------------------------------------------------------------
# Bad input
# ---------------------------------------------------------------------------------------------------
def test_functions_reject_bad_input():
    f = _factor_frame(seed=18, n=5, t=40)
    with pytest.raises(TypeError, match="must be a DataFrame or a 2-D array"):
        ridge_loo_returns([[0.1, 0.2]], [0.1])
    with pytest.raises(ValueError, match="contains NaN or infinite"):
        upsa_weights(f.where(f > -0.01))
    with pytest.raises(ValueError, match="at least 2 rows"):
        upsa_weights(f.iloc[:1])
    with pytest.raises(ValueError, match="strictly positive penalties, got 0.0"):
        ridge_loo_returns(f, [0.0, 0.1])
    with pytest.raises(ValueError, match="strictly positive penalties, got -1.0"):
        upsa_weights(f, ridge_grid=[0.1, -1.0])
    with pytest.raises(ValueError, match="duplicated penalties"):
        upsa_weights(f, ridge_grid=[0.1, 0.1])
    with pytest.raises(ValueError, match="ridge_grid is empty"):
        upsa_weights(f, ridge_grid=[])
    with pytest.raises(ValueError, match="normalize must be 'trace' or 'none', got 'unit'"):
        upsa_weights(f, normalize="unit")
    with pytest.raises(ValueError, match="mixture has 2 entries for 3 ridge penalties"):
        upsa_weights(f, ridge_grid=[0.1, 0.2, 0.3], mixture=[0.5, 0.5])
    with pytest.raises(ValueError, match="non-negative"):
        upsa_weights(f, ridge_grid=[0.1, 0.2], mixture=[1.5, -0.5])
    with pytest.raises(ValueError, match="n_ridge must be at least 2, got 1"):
        default_ridge_grid(f, n_ridge=1)
    with pytest.raises(ValueError, match="pad must be at least 1, got 0.5"):
        default_ridge_grid(f, pad=0.5)
    with pytest.raises(ValueError, match="all zero"):
        default_ridge_grid(np.zeros((10, 3)))
    with pytest.raises(ValueError, match="window must be at least 2, got 1"):
        avg_upsa_mixture(f, window=1)
    with pytest.raises(ValueError, match="Give min_periods when window is None"):
        avg_upsa_mixture(f, window=None)
    with pytest.raises(ValueError, match="fewer than the 120 needed"):
        avg_upsa_mixture(f)
    with pytest.raises(TypeError, match="returns must be a DataFrame"):
        avg_upsa_mixture(f.to_numpy(), window=20)
    with pytest.raises(ValueError, match="needs T > N \\+ 4 observations, got T=9 for N=5"):
        three_fund_rule(f.iloc[:9], 5.0)
    with pytest.raises(ValueError, match="at least 2 assets, got 1"):
        three_fund_rule(f.iloc[:, :1], 5.0)
    with pytest.raises(ValueError, match="risk_aversion must be finite and > 0, got -1"):
        three_fund_rule(f, -1)
    with pytest.raises(TypeError, match="risk_aversion must be a positive number"):
        three_fund_rule(f, "5")
    with pytest.raises(ValueError, match="rule must be 'shrinkage', 'unconstrained' or 'constrained', got 'kz'"):
        three_fund_rule(f, 5.0, rule="kz")
    collinear = f.copy()
    collinear["f4"] = collinear["f0"] + collinear["f1"]
    with pytest.raises(ValueError, match="singular"):
        three_fund_rule(collinear, 5.0)


def test_walk_forward_rejects_bad_input():
    f = _factor_frame(seed=19, n=5, t=60)
    with pytest.raises(TypeError, match="returns must be a DataFrame"):
        walk_forward_portfolios(f.to_numpy(), window=20)
    with pytest.raises(ValueError, match=r"Unknown method\(s\) \['hrp'\]"):
        walk_forward_portfolios(f, methods=("upsa", "hrp"), window=20)
    with pytest.raises(ValueError, match="no duplicates"):
        walk_forward_portfolios(f, methods=("upsa", "upsa"), window=20)
    with pytest.raises(ValueError, match="at least 2 columns, got 1"):
        walk_forward_portfolios(f.iloc[:, :1], window=20)
    with pytest.raises(ValueError, match="unique, increasing index"):
        walk_forward_portfolios(f.iloc[::-1], window=20)
    with pytest.raises(ValueError, match="at least 121 are needed"):
        walk_forward_portfolios(f)
    with pytest.raises(ValueError, match=r"min_periods \(30\) cannot exceed window \(20\)"):
        walk_forward_portfolios(f, window=20, min_periods=30)
    with pytest.raises(ValueError, match="step must be at least 1, got 0"):
        walk_forward_portfolios(f, window=20, step=0)
    with pytest.raises(TypeError, match="window must be an integer, got 20.5"):
        walk_forward_portfolios(f, window=20.5)
    with pytest.raises(ValueError, match="vol_target must be finite and > 0, got 0"):
        walk_forward_portfolios(f, window=20, vol_target=0)
    with pytest.raises(ValueError, match="scale_cov must be 'ledoit_wolf', 'sample' or a callable, got 'oas'"):
        walk_forward_portfolios(f, window=20, scale_cov="oas")
    with pytest.raises(ValueError, match="three_fund must be"):
        walk_forward_portfolios(f, window=20, three_fund="tu_zhou")
    with pytest.raises(ValueError, match="scale_cov returned shape"):
        walk_forward_portfolios(f, window=20, scale_cov=lambda x: np.eye(2))
    with pytest.raises(ValueError, match="strictly positive penalties"):
        walk_forward_portfolios(f, window=20, ridge_grid=[0.0])
