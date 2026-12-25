"""
Tests of Enhanced Portfolio Optimization (Pedersen, Babu and Levine 2021): the shrunk covariance, the
simple and the anchored closed forms checked against the paper's equations, the principal-component
reading of the shrinkage, the out-of-sample choice of the shrinkage (causal, and equal to a brute-force
computation), and EnhancedPortfolioOptimizer inside the optimizer framework and the backtest engine.
"""

import copy
import warnings

import numpy as np
import pandas as pd
import pytest

from factorlab.backtesting.engine import BacktestEngine
from factorlab.core.base_transform import BaseTransform
from factorlab.portfolio.optimization import MeanVarianceOptimizer
from factorlab.portfolio.optimization.epo import (
    DEFAULT_SHRINKAGE_GRID,
    EnhancedPortfolioOptimizer,
    EPOSelection,
    epo_covariance,
    epo_weights,
    select_epo_shrinkage,
)
from factorlab.research import describe_backtest
from factorlab.risk import simulate_factor_panel
from factorlab.strategy.strategy import Strategy


class PassThrough(BaseTransform):
    is_stateful = False

    def __init__(self):
        super().__init__(name="PassThrough")

    def fit(self, X, y=None):
        self._is_fitted = True
        return self

    def transform(self, X):
        return X


def _random_cov(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n))
    return a @ a.T / n + np.diag(rng.uniform(0.5, 1.5, n))


def _market(seed, n=40):
    """Three-factor covariance and expected returns that mostly come from the factors."""
    rng = np.random.default_rng(seed)
    load = rng.normal(1.0, 0.4, (n, 3)) * np.array([0.04, 0.02, 0.015])
    cov = load @ load.T + np.diag(rng.uniform(0.02, 0.05, n) ** 2)
    mu = load @ np.array([0.04, 0.03, 0.02]) + rng.normal(0.0, 0.002, n)
    return mu, cov


def _signal_panel(seed, n_dates=420, n_assets=12, predictive=True):
    """Monthly returns whose mean is a persistent state; the signal is that state seen with noise."""
    rng = np.random.default_rng(seed)
    load = rng.normal(1.0, 0.4, (n_assets, 2)) * np.array([0.04, 0.02])
    cov = load @ load.T + np.diag(rng.uniform(0.02, 0.05, n_assets) ** 2)
    vol = np.sqrt(np.diag(cov))
    state = np.zeros((n_dates, n_assets))
    shocks = rng.standard_normal((n_dates, n_assets))
    for i in range(1, n_dates):
        state[i] = 0.9 * state[i - 1] + np.sqrt(1.0 - 0.81) * shocks[i]
    mean = 0.15 * vol * state if predictive else np.zeros((n_dates, n_assets))
    noise = rng.multivariate_normal(np.zeros(n_assets), cov, size=n_dates)
    ret = np.zeros((n_dates, n_assets))
    ret[1:] = mean[:-1] + noise[1:]                       # the return of bar t has the mean known at t - 1
    sig = mean + 0.1 * vol * rng.standard_normal((n_dates, n_assets))
    dates = pd.period_range("1990-01", periods=n_dates, freq="M").to_timestamp(how="end").normalize()
    cols = [f"a{i}" for i in range(n_assets)]
    return pd.DataFrame(sig, index=dates, columns=cols), pd.DataFrame(ret, index=dates, columns=cols)


@pytest.fixture(scope="module")
def window():
    rng = np.random.default_rng(11)
    n_dates, n_assets = 300, 12
    load = rng.standard_normal((n_assets, 3)) * 0.01
    values = rng.standard_normal((n_dates, 3)) @ load.T + rng.standard_normal((n_dates, n_assets)) * 0.01
    returns = pd.DataFrame(values, index=pd.bdate_range("2020-01-01", periods=n_dates),
                           columns=[f"a{i}" for i in range(n_assets)])
    signal = pd.Series(rng.standard_normal(n_assets) * 0.001, index=returns.columns)
    return returns, signal


# ---------------------------------------------------------------------------------------------------
# Covariance and closed forms
# ---------------------------------------------------------------------------------------------------
def test_shrunk_covariance_multiplies_correlations_and_keeps_variances():
    cov = pd.DataFrame([[4.0, 2.0, -1.0], [2.0, 9.0, 3.0], [-1.0, 3.0, 16.0]], index=list("abc"), columns=list("abc"))
    before = cov.copy()
    shrunk = epo_covariance(cov, 0.25)
    assert isinstance(shrunk, pd.DataFrame) and shrunk.index.equals(cov.index) and shrunk.columns.equals(cov.columns)
    expected = np.array([[4.0, 1.5, -0.75], [1.5, 9.0, 2.25], [-0.75, 2.25, 16.0]])
    assert np.allclose(shrunk.to_numpy(), expected)
    vol = np.sqrt(np.diag(cov))
    assert np.allclose(shrunk.to_numpy() / np.outer(vol, vol), 0.75 * (cov.to_numpy() / np.outer(vol, vol)) + 0.25 * np.eye(3))
    pd.testing.assert_frame_equal(cov, before)                          # the input is not modified
    assert np.allclose(epo_covariance(cov.to_numpy(), 0.0), cov.to_numpy())
    assert np.allclose(epo_covariance(cov.to_numpy(), 1.0), np.diag([4.0, 9.0, 16.0]))
    assert isinstance(epo_covariance(cov.to_numpy(), 0.5), np.ndarray)


def test_two_asset_case_worked_by_hand():
    cov = np.array([[4.0, 2.0], [2.0, 9.0]])
    signal = np.array([1.0, 3.0])
    assert np.allclose(epo_weights(signal, cov, 0.0), [3.0 / 32.0, 10.0 / 32.0])     # inverse of [[4, 2], [2, 9]]
    assert np.allclose(epo_weights(signal, cov, 0.5), [6.0 / 35.0, 11.0 / 35.0])     # inverse of [[4, 1], [1, 9]]
    assert np.allclose(epo_weights(signal, cov, 1.0), [1.0 / 4.0, 3.0 / 9.0])
    assert np.allclose(epo_weights(signal, cov, 0.5, risk_aversion=4.0), np.array([6.0, 11.0]) / 35.0 / 4.0)


def test_zero_shrinkage_is_mean_variance_and_full_shrinkage_is_signal_over_variance():
    cov = _random_cov(7, seed=1)
    signal = np.random.default_rng(2).standard_normal(7) * 0.01
    assert np.allclose(epo_weights(signal, cov, 0.0, risk_aversion=3.0), np.linalg.solve(cov, signal) / 3.0)
    assert np.allclose(epo_weights(signal, cov, 1.0, risk_aversion=3.0), signal / np.diag(cov) / 3.0)
    for w in (0.2, 0.75):
        direct = np.linalg.solve(epo_covariance(cov, w), signal) / 3.0
        assert np.allclose(epo_weights(signal, cov, w, risk_aversion=3.0), direct)
    # labels: a Series signal in another order is aligned to the covariance
    names = list("gfedcba")
    labelled = epo_weights(pd.Series(signal, index=names).iloc[::-1], pd.DataFrame(cov, index=names, columns=names), 0.3)
    assert isinstance(labelled, pd.Series) and list(labelled.index) == names
    assert np.allclose(labelled.to_numpy(), epo_weights(signal, cov, 0.3))


def test_anchored_formula_reduces_to_the_simple_one_for_the_anchor_signal_over_variance():
    cov = _random_cov(6, seed=3)
    rng = np.random.default_rng(4)
    signal = rng.standard_normal(6) * 0.01
    gamma = 2.5
    natural_anchor = signal / np.diag(cov) / gamma                       # the paper's a = V^-1 s / gamma
    for w in (0.0, 0.3, 0.75, 1.0):
        assert np.allclose(epo_weights(signal, cov, w, gamma, anchor=natural_anchor), epo_weights(signal, cov, w, gamma))
    # any anchor: no shrinkage is mean-variance, full shrinkage is the anchor itself
    anchor = rng.dirichlet(np.ones(6))
    assert np.allclose(epo_weights(signal, cov, 0.0, gamma, anchor=anchor), np.linalg.solve(cov, signal) / gamma)
    assert np.allclose(epo_weights(signal, cov, 1.0, gamma, anchor=anchor), anchor)
    # named anchors
    vol = np.sqrt(np.diag(cov))
    assert np.allclose(epo_weights(signal, cov, 1.0, gamma, anchor="equal_weight"), np.full(6, 1.0 / 6.0))
    assert np.allclose(epo_weights(signal, cov, 1.0, gamma, anchor="inverse_volatility"), (1.0 / vol) / (1.0 / vol).sum())
    assert np.allclose(epo_weights(signal, cov, 1.0, gamma, anchor="inverse_variance"), (1.0 / vol**2) / (1.0 / vol**2).sum())
    assert np.allclose(epo_weights(signal, cov, 0.4, gamma, anchor="none"), epo_weights(signal, cov, 0.4, gamma))


def test_anchored_weights_equal_the_general_bayesian_solution_of_the_paper():
    # equation 17: x = (tau S + L)^-1 (tau s + gamma L a) / gamma with L = lambda V and w = lambda / (tau + lambda)
    cov = _random_cov(5, seed=5)
    rng = np.random.default_rng(6)
    signal, anchor = rng.standard_normal(5) * 0.02, rng.dirichlet(np.ones(5))
    tau, lam, gamma = 0.7, 2.1, 3.0
    uncertainty = lam * np.diag(np.diag(cov))
    general = np.linalg.solve(tau * cov + uncertainty, tau * signal + gamma * uncertainty @ anchor) / gamma
    assert np.allclose(epo_weights(signal, cov, lam / (tau + lam), gamma, anchor=anchor), general)


def test_risk_aversion_from_the_anchor_gives_the_signal_portfolio_the_variance_of_the_anchor():
    cov = _random_cov(6, seed=7)
    rng = np.random.default_rng(8)
    signal, anchor = rng.standard_normal(6), rng.dirichlet(np.ones(6))    # a score without a unit
    w = 0.6
    shrunk = epo_covariance(cov, w)
    base = np.linalg.solve(shrunk, signal)
    gamma = np.sqrt(base @ cov @ base / (anchor @ cov @ anchor))          # equation 21
    assert (base / gamma) @ cov @ (base / gamma) == pytest.approx(anchor @ cov @ anchor)
    expected = np.linalg.solve(shrunk, (1.0 - w) * signal / gamma + w * np.diag(cov) * anchor)   # equation 22
    weights = epo_weights(signal, cov, w, risk_aversion="anchor", anchor=anchor)
    assert np.allclose(weights, expected)
    # the result does not depend on the scale of the signal, and a zero signal leaves the anchor term only
    assert np.allclose(epo_weights(1000.0 * signal, cov, w, "anchor", anchor=anchor), weights)
    zero = epo_weights(np.zeros(6), cov, w, "anchor", anchor=anchor)
    assert np.allclose(zero, np.linalg.solve(shrunk, w * np.diag(cov) * anchor))


def test_shrinkage_cuts_positions_in_low_variance_principal_components_and_raises_the_others():
    # The paper's reading: in the principal components of the correlation matrix (variances D), mean-variance
    # holds z = D^-1 s_P / gamma, EPO holds [(1 - w) D + w]^-1 s_P / gamma. Checked on a 6-asset example.
    rng = np.random.default_rng(9)
    load = rng.normal(1.0, 0.3, (6, 1))
    corr_like = load @ load.T + np.diag(rng.uniform(0.2, 0.6, 6))
    vol = rng.uniform(0.1, 0.3, 6)
    d = np.sqrt(np.diag(corr_like))
    cov = corr_like / np.outer(d, d) * np.outer(vol, vol)
    signal = rng.standard_normal(6) * 0.01
    variances, components = np.linalg.eigh(cov / np.outer(vol, vol))
    assert variances.min() < 1.0 < variances.max()
    w = 0.75
    z_mvo = components.T @ (vol * epo_weights(signal, cov, 0.0))
    z_epo = components.T @ (vol * epo_weights(signal, cov, w))
    signal_p = components.T @ (signal / vol)
    assert np.allclose(z_mvo, signal_p / variances)
    assert np.allclose(z_epo, signal_p / ((1.0 - w) * variances + w))
    ratio = z_epo / z_mvo
    assert np.allclose(ratio, variances / ((1.0 - w) * variances + w))
    assert np.all(ratio[variances < 1.0] < 1.0) and np.all(ratio[variances > 1.0] > 1.0)
    assert np.all(np.diff(ratio[np.argsort(variances)]) > 0.0)           # the riskier the component, the less it is cut
    # the Sharpe ratio the optimizer attributes to a component, |s_P| / volatility, falls where D < 1
    sharpe_mvo = np.abs(signal_p) / np.sqrt(variances)
    sharpe_epo = np.abs(signal_p) / np.sqrt((1.0 - w) * variances + w)
    assert np.all(sharpe_epo[variances < 1.0] < sharpe_mvo[variances < 1.0])
    # so the lowest-variance component carries the largest share of mean-variance risk reduction
    assert np.argmin(ratio) == np.argmin(variances)


def test_with_noisy_means_and_few_observations_shrinkage_beats_plain_mean_variance_out_of_sample():
    # 40 assets, 48 observations for the covariance, signal = true mean + independent noise (the paper's
    # model of measurement error). The Sharpe ratio is computed with the true moments, so it is out of sample.
    def true_sharpe(x, mu, cov):
        return float(x @ mu / np.sqrt(x @ cov @ x))

    gain, shrunk_sharpe, plain_sharpe = [], [], []
    for seed in range(40):
        mu, cov = _market(seed)
        rng = np.random.default_rng(100_000 + seed)
        sample = rng.multivariate_normal(mu, cov, size=48)
        estimate = np.cov(sample, rowvar=False)
        signal = mu + 0.1 * np.sqrt(np.diag(cov)) * rng.standard_normal(len(mu))
        plain_sharpe.append(true_sharpe(epo_weights(signal, estimate, 0.0), mu, cov))
        shrunk_sharpe.append(true_sharpe(epo_weights(signal, estimate, 0.75), mu, cov))
        gain.append(shrunk_sharpe[-1] - plain_sharpe[-1])
    gain = np.array(gain)
    assert np.mean(shrunk_sharpe) > np.mean(plain_sharpe) + 0.02
    assert (gain > 0.0).mean() >= 0.7
    assert gain.mean() / gain.std(ddof=1) * np.sqrt(len(gain)) > 3.0


def test_singular_covariance_is_solved_with_the_pseudo_inverse_and_warns():
    rng = np.random.default_rng(12)
    sample = rng.standard_normal((5, 8)) * 0.02                           # fewer observations than assets
    cov = np.cov(sample, rowvar=False)
    signal = rng.standard_normal(8) * 0.01
    with pytest.warns(RuntimeWarning, match="singular"):
        weights = epo_weights(signal, cov, 0.0)
    assert np.allclose(weights, np.linalg.pinv(cov, rcond=1e-10, hermitian=True) @ signal)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                    # any shrinkage makes it invertible
        shrunk = epo_weights(signal, cov, 0.1)
    assert np.allclose(shrunk, np.linalg.solve(epo_covariance(cov, 0.1), signal))


# ---------------------------------------------------------------------------------------------------
# Choice of the shrinkage
# ---------------------------------------------------------------------------------------------------
def test_selection_equals_a_brute_force_walk_forward_on_a_small_panel():
    rng = np.random.default_rng(13)
    dates = pd.date_range("2021-01-01", periods=40, freq="D")
    cols = ["x", "y", "z"]
    ret = pd.DataFrame(rng.standard_normal((40, 3)) * 0.01, index=dates, columns=cols)
    sig = pd.DataFrame(rng.standard_normal((40, 3)) * 0.001, index=dates, columns=cols)
    grid = (0.0, 0.5, 1.0)
    res = select_epo_shrinkage(sig, ret, grid=grid, cov_window=6, min_periods=5)
    assert isinstance(res, EPOSelection)

    expected = pd.DataFrame(np.nan, index=dates, columns=list(grid))
    for i in range(5, 39):                                                 # first covariance at the sixth row
        cov = np.cov(ret.iloc[i - 5 : i + 1].to_numpy(), rowvar=False)
        for w in grid:
            expected.loc[dates[i + 1], w] = float(np.linalg.solve(epo_covariance(cov, w), sig.iloc[i].to_numpy()) @ ret.iloc[i + 1].to_numpy())
    assert np.allclose(res.grid_returns.to_numpy(), expected.to_numpy(), equal_nan=True)
    assert list(res.grid_returns.columns) == list(grid)

    sharpe = (expected.expanding(min_periods=5).mean() / expected.expanding(min_periods=5).std()).to_numpy()
    known = np.isfinite(sharpe).any(axis=1)
    choice = np.full(40, np.nan)
    choice[known] = np.array(grid)[np.nanargmax(sharpe[known], axis=1)]
    assert np.allclose(res.shrinkage.to_numpy(), choice, equal_nan=True)
    assert res.shrinkage.iloc[:10].isna().all() and res.shrinkage.iloc[10:].notna().all()
    # the selected return of bar t + 1 is the return of the grid value chosen at t; the weights are that position
    for i in range(10, 39):
        w = res.shrinkage.iloc[i]
        assert res.returns.iloc[i + 1] == pytest.approx(expected.loc[dates[i + 1], w], rel=1e-9, abs=1e-14)
        cov = np.cov(ret.iloc[i - 5 : i + 1].to_numpy(), rowvar=False)
        assert np.allclose(res.weights.iloc[i], np.linalg.solve(epo_covariance(cov, w), sig.iloc[i].to_numpy()))
    assert res.returns.iloc[:11].isna().all() and res.weights.iloc[:10].isna().all().all()


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(cov_window=18, min_periods=24),
        dict(min_periods=24, selection_window=60, vol_target=0.02, initial_shrinkage=0.5),
        dict(cov_window=18, min_periods=24, anchor="inverse_volatility", risk_aversion="anchor"),
        dict(cov_fn=lambda x: np.diag(np.var(x.to_numpy(), axis=0, ddof=1)), cov_window=12, min_periods=24),
    ],
)
def test_selection_never_looks_ahead(kwargs):
    sig, ret = _signal_panel(seed=21, n_dates=160, n_assets=6)
    cut = 110
    rng = np.random.default_rng(22)
    sig_b, ret_b = sig.copy(), ret.copy()
    sig_b.iloc[cut + 1 :] = rng.standard_normal(sig_b.iloc[cut + 1 :].shape)
    ret_b.iloc[cut + 1 :] = rng.standard_normal(ret_b.iloc[cut + 1 :].shape) * 0.3
    a = select_epo_shrinkage(sig, ret, **kwargs)
    b = select_epo_shrinkage(sig_b, ret_b, **kwargs)
    for name in EPOSelection._fields:
        left, right = getattr(a, name).iloc[: cut + 1], getattr(b, name).iloc[: cut + 1]
        assert left.equals(right), name
    assert a.shrinkage.iloc[: cut + 1].notna().sum() > 50
    assert not a.grid_returns.iloc[cut + 1 :].equals(b.grid_returns.iloc[cut + 1 :])    # the future did change
    # and cutting the sample gives the same history as running on all of it
    short = select_epo_shrinkage(sig.iloc[: cut + 1], ret.iloc[: cut + 1], **kwargs)
    assert short.shrinkage.equals(a.shrinkage.iloc[: cut + 1]) and short.returns.equals(a.returns.iloc[: cut + 1])


def test_selection_with_given_covariances_matches_the_covariance_function():
    sig, ret = _signal_panel(seed=23, n_dates=90, n_assets=5)
    by_fn = select_epo_shrinkage(sig, ret, cov_window=15, min_periods=12)
    mapping = {d: ret.iloc[i - 14 : i + 1].cov() for i, d in enumerate(ret.index) if i >= 14}
    by_map = select_epo_shrinkage(sig, ret, covariances=mapping, min_periods=12)
    assert np.allclose(by_map.grid_returns.to_numpy(), by_fn.grid_returns.to_numpy(), equal_nan=True)
    assert by_map.shrinkage.equals(by_fn.shrinkage)
    cube = np.full((90, 5, 5), np.nan)
    for i in range(14, 90):
        cube[i] = np.cov(ret.iloc[i - 14 : i + 1].to_numpy(), rowvar=False)
    by_cube = select_epo_shrinkage(sig, ret, covariances=cube, min_periods=12)
    assert np.allclose(by_cube.grid_returns.to_numpy(), by_fn.grid_returns.to_numpy(), equal_nan=True)


def test_selection_finds_a_useful_shrinkage_on_a_planted_signal_and_nothing_on_noise():
    selected, plain, best, last = [], [], [], []
    for seed in range(6):
        sig, ret = _signal_panel(seed)
        res = select_epo_shrinkage(sig, ret, cov_window=18, min_periods=36, vol_target=0.03)
        sharpe = res.grid_returns.mean() / res.grid_returns.std()
        selected.append(res.returns.mean() / res.returns.std())
        plain.append(sharpe.loc[0.0])
        best.append(sharpe.max())
        last.append(res.shrinkage.iloc[-1])
    # 18 observations for 12 assets: plain mean-variance (w = 0) is the wrong choice and the rule moves away from it
    assert np.mean(selected) > np.mean(plain) + 0.05
    assert np.mean(selected) > 0.85 * np.mean(best)
    assert 0.1 <= np.mean(last) <= 0.9 and min(last) > 0.0
    # signals without information: the selected strategy earns nothing that a t-test would call a mean
    t_stats = []
    for seed in range(6):
        sig, ret = _signal_panel(seed, predictive=False)
        x = select_epo_shrinkage(sig, ret, cov_window=18, min_periods=36).returns.dropna()
        t_stats.append(float(x.mean() / x.std() * np.sqrt(len(x))))
    assert np.max(np.abs(t_stats)) < 3.5 and abs(np.mean(t_stats)) < 1.5


def test_selection_handles_missing_signals_returns_and_initial_value():
    sig, ret = _signal_panel(seed=24, n_dates=80, n_assets=5)
    sig.iloc[:, 0] = np.nan                                               # an asset that never has a signal
    sig.iloc[40, :] = np.nan                                              # a date without any signal
    ret.iloc[61, 2] = np.nan                                              # a held asset without a return
    res = select_epo_shrinkage(sig, ret, cov_window=10, min_periods=12, initial_shrinkage=0.99)
    assert (res.weights["a0"].dropna() == 0.0).all()
    assert res.grid_returns.iloc[41].isna().all() and res.grid_returns.iloc[61].isna().all()
    assert np.isnan(res.returns.iloc[61])
    # while the covariance window holds the missing return the asset is left out, the others are still traded
    assert (res.weights["a2"].iloc[61:71] == 0.0).all() and (res.weights["a2"].iloc[71:] != 0.0).all()
    assert res.grid_returns.iloc[62:].notna().all().all()
    assert (res.shrinkage.iloc[:21] == 0.99).all()                        # the initial value until 12 returns exist
    assert res.returns.iloc[10:21].notna().all()
    assert set(res.shrinkage.unique()) <= set(DEFAULT_SHRINKAGE_GRID)


# ---------------------------------------------------------------------------------------------------
# The optimizer class
# ---------------------------------------------------------------------------------------------------
def test_optimizer_without_shrinkage_is_the_mean_variance_optimizer(window):
    returns, signal = window
    held = pd.Series(1.0 / returns.shape[1], index=returns.columns)
    cases = [
        {},
        {"fully_invested": True, "max_weight": 0.3},
        {"dollar_neutral": True, "min_weight": -0.3, "max_weight": 0.3},
        {"turnover_penalty": 1e-4},
        {"ic": 0.05, "fully_invested": True, "max_weight": 0.25, "risk_estimator": "covariance"},
    ]
    for kw in cases:
        plain = MeanVarianceOptimizer(risk_aversion=5.0, **kw).fit(returns).transform(signal, held)
        ours = EnhancedPortfolioOptimizer(shrinkage=0.0, risk_aversion=5.0, **kw).fit(returns).transform(signal, held)
        assert ours.index.equals(plain.index)
        assert np.allclose(ours, plain, atol=1e-7), kw


def test_unconstrained_optimizer_returns_the_closed_form(window):
    returns, signal = window
    opt = EnhancedPortfolioOptimizer(shrinkage=0.4, min_weight=None, max_weight=None, risk_aversion=2.0,
                                     risk_estimator="covariance")
    weights = opt.fit(returns).transform(signal, None)
    cov = opt.estimators["cov_matrix"]
    # the library's objective mu'w - lambda w'S w has no factor 1/2: lambda = 2 is the paper's gamma = 4
    assert np.allclose(weights, epo_weights(signal, cov, 0.4, risk_aversion=4.0))
    assert opt.effective_risk_aversion_ == 4.0 and opt.unconstrained and opt.anchor_weights_ is None
    assert np.allclose(opt.epo_covariance_, epo_covariance(cov, 0.4))
    assert np.allclose(opt.estimators["cov_matrix"], returns.cov(), atol=1e-10)   # the risk model itself is not shrunk
    # no shrinkage: the unconstrained mean-variance portfolio; full shrinkage: signal over variance
    plain = EnhancedPortfolioOptimizer(shrinkage=0.0, min_weight=None, max_weight=None, risk_aversion=2.0,
                                       risk_estimator="covariance").fit(returns).transform(signal, None)
    assert np.allclose(plain, np.linalg.solve(cov.to_numpy(), signal.to_numpy()) / 4.0)
    full = EnhancedPortfolioOptimizer(shrinkage=1.0, min_weight=None, max_weight=None, risk_aversion=2.0,
                                      risk_estimator="covariance").fit(returns).transform(signal, None)
    assert np.allclose(full, signal / np.diag(cov) / 4.0)
    # the solver with bounds that do not bind lands on the same portfolio
    slack = EnhancedPortfolioOptimizer(shrinkage=0.4, min_weight=-50.0, max_weight=50.0, budget=1e3, risk_aversion=2.0,
                                       risk_estimator="covariance").fit(returns).transform(signal, None)
    assert np.allclose(slack, weights, atol=1e-6)
    # ic turns a score into ic * volatility * score before the optimization, as in the parent
    score = signal / signal.abs().max()
    with_ic = EnhancedPortfolioOptimizer(shrinkage=0.4, min_weight=None, max_weight=None, ic=0.05,
                                         risk_estimator="covariance").fit(returns).transform(score, None)
    assert np.allclose(with_ic, epo_weights(0.05 * np.sqrt(np.diag(cov)) * score, cov, 0.4, risk_aversion=2.0))


def test_anchored_optimizer_matches_the_closed_form_and_full_shrinkage_gives_the_anchor(window):
    returns, signal = window
    n = returns.shape[1]
    base = dict(min_weight=None, max_weight=None, risk_aversion=2.0, risk_estimator="covariance")
    opt = EnhancedPortfolioOptimizer(shrinkage=0.6, anchor="equal_weight", **base)
    weights = opt.fit(returns).transform(signal, None)
    cov = opt.estimators["cov_matrix"]
    assert np.allclose(weights, epo_weights(signal, cov, 0.6, risk_aversion=4.0, anchor="equal_weight"))
    assert np.allclose(opt.anchor_weights_, 1.0 / n)
    full = EnhancedPortfolioOptimizer(shrinkage=1.0, anchor="inverse_variance", **base).fit(returns).transform(signal, None)
    inv = 1.0 / np.diag(cov)
    assert np.allclose(full, inv / inv.sum())
    # a Series anchor; assets it does not list have an anchor weight of zero
    partial = pd.Series({"a0": 0.5, "a3": 0.5})
    by_series = EnhancedPortfolioOptimizer(shrinkage=1.0, anchor=partial, **base).fit(returns).transform(signal, None)
    assert np.allclose(by_series, partial.reindex(returns.columns).fillna(0.0))
    # equation 21: the signal part gets the variance of the anchor, whatever the scale of the signal
    matched = EnhancedPortfolioOptimizer(shrinkage=0.6, anchor="equal_weight", match_anchor_risk=True, **base)
    w1 = matched.fit(returns).transform(signal, None)
    w2 = matched.fit(returns).transform(1e4 * signal, None)
    assert np.allclose(w1, w2)
    assert np.allclose(w1, epo_weights(signal, cov, 0.6, risk_aversion="anchor", anchor="equal_weight"))
    assert matched.effective_risk_aversion_ == pytest.approx(1e4 * float(np.sqrt(
        (np.linalg.solve(epo_covariance(cov, 0.6).to_numpy(), signal.to_numpy()) @ cov.to_numpy()
         @ np.linalg.solve(epo_covariance(cov, 0.6).to_numpy(), signal.to_numpy())) / (np.full(n, 1.0 / n) @ cov.to_numpy() @ np.full(n, 1.0 / n)))))
    # with bounds the solver receives the same problem: slack bounds reproduce the closed form
    # (a Series anchor, because named anchors are scaled to the budget, which is made slack here)
    equal = pd.Series(1.0 / n, index=returns.columns)
    for extra in ({}, {"match_anchor_risk": True}):
        closed = EnhancedPortfolioOptimizer(shrinkage=0.6, anchor=equal, **extra, **base).fit(returns).transform(signal, None)
        solved = EnhancedPortfolioOptimizer(shrinkage=0.6, anchor=equal, min_weight=-50.0, max_weight=50.0, budget=1e3,
                                            risk_aversion=2.0, risk_estimator="covariance", **extra).fit(returns).transform(signal, None)
        assert np.allclose(solved, closed, atol=1e-6), extra
    doubled = EnhancedPortfolioOptimizer(shrinkage=1.0, anchor="equal_weight", budget=2.0, **base).fit(returns).transform(signal, None)
    assert np.allclose(doubled, 2.0 / n)


def test_bounded_optimizer_respects_bounds_and_shrinkage_spreads_the_portfolio(window):
    returns, signal = window
    kw = dict(risk_aversion=20.0, ic=0.1, fully_invested=True, max_weight=0.4)
    score = signal / signal.abs().max()
    herfindahl = {}
    for w in (0.0, 0.75, 1.0):
        weights = EnhancedPortfolioOptimizer(shrinkage=w, **kw).fit(returns).transform(score, None)
        assert weights.sum() == pytest.approx(1.0, abs=1e-6) and weights.min() >= -1e-8 and weights.max() <= 0.4 + 1e-8
        herfindahl[w] = float((weights**2).sum())
    assert herfindahl[0.75] != pytest.approx(herfindahl[0.0], rel=1e-3)   # the shrinkage does change the solution
    # a default instance works and missing signals count as zero, as in the parent
    default = EnhancedPortfolioOptimizer()
    assert default.shrinkage == 0.75 and default.anchor == "none" and not default.unconstrained
    assert "Pedersen" in default.description and default.name == "EnhancedPortfolioOptimizer"
    gaps = score.copy()
    gaps.iloc[:3] = np.nan
    out = default.fit(returns).transform(gaps, None)
    assert out.notna().all() and out.sum() <= 1.0 + 1e-6 and out.min() >= -1e-8
    none = default.fit(returns).transform(None, None)                     # no signal: nothing to hold (to solver tolerance)
    assert none.abs().sum() < 1e-2
    # the volatility target of the base class is measured with the unshrunk covariance
    targeted = EnhancedPortfolioOptimizer(shrinkage=0.75, min_weight=None, max_weight=None, vol_target=0.10, ann_factor=252,
                                          risk_estimator="covariance").fit(returns).transform(score, None)
    assert float(np.sqrt(targeted @ returns.cov() @ targeted * 252)) == pytest.approx(0.10, rel=1e-9)
    clone = copy.deepcopy(default)
    assert np.allclose(clone.fit(returns).transform(gaps, None), out, atol=1e-8)


def test_optimizer_runs_in_the_backtest_engine():
    panel, _ = simulate_factor_panel(n_dates=200, n_assets=20, n_industries=3, n_styles=2, seed=3, ic=0.05)
    wide = panel["ret"].unstack()
    configs = [
        dict(shrinkage=0.75, ic=0.05, risk_aversion=5.0, max_weight=0.2, fully_invested=True),
        dict(shrinkage=0.5, anchor="equal_weight", match_anchor_risk=True, ic=0.05, max_weight=0.2, fully_invested=True),
        dict(shrinkage=0.75, ic=0.05, min_weight=None, max_weight=None, vol_target=0.10),
    ]
    for kw in configs:
        opt = EnhancedPortfolioOptimizer(window_size=60, ann_factor=252, **kw)
        engine = BacktestEngine(Strategy(name="epo", data_pipeline=PassThrough(), optimizer=opt, rebal_freq=21), panel,
                                verbose=False, ann_factor=252)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = engine.run_backtest()
        assert len(res["rebalance_failures"]) == 0 and len(res["optimizer_warnings"]) == 0
        assert len(res["returns"]) == 140 and res["returns"].notna().all()
        rebalances = res["turnover"].index[res["turnover"] > 0.0]
        assert len(rebalances) == 7
        targets = res["target_weights"].loc[rebalances]
        if opt.unconstrained:
            assert (targets.min(axis=1) < 0.0).all()                        # long-short, scaled to the volatility target
            day = rebalances[-1]
            past = wide.loc[: wide.index[wide.index.get_loc(day) - 1]].iloc[-60:]
            cov = EnhancedPortfolioOptimizer(window_size=60, ann_factor=252, **kw).fit(past).estimators["cov_matrix"]
            assert float(np.sqrt(targets.loc[day] @ cov @ targets.loc[day] * 252)) == pytest.approx(0.10, rel=1e-6)
        else:
            assert np.allclose(targets.sum(axis=1), 1.0, atol=1e-5)
            assert targets.min().min() >= -1e-8 and targets.max().max() <= 0.2 + 1e-7
        described = describe_backtest(engine)["optimizer"]
        assert described["class"] == "EnhancedPortfolioOptimizer" and described["shrinkage"] == kw["shrinkage"]
        assert "epo_covariance_" not in described


# ---------------------------------------------------------------------------------------------------
# Bad input
# ---------------------------------------------------------------------------------------------------
def test_functions_reject_bad_input():
    cov = _random_cov(4, seed=30)
    signal = np.ones(4)
    with pytest.raises(ValueError, match=r"shrinkage must lie in \[0, 1\], got 1.5"):
        epo_covariance(cov, 1.5)
    with pytest.raises(ValueError, match=r"shrinkage must lie in \[0, 1\], got -0.1"):
        epo_weights(signal, cov, -0.1)
    with pytest.raises(TypeError, match="shrinkage must be a number"):
        epo_covariance(cov, "0.5")
    with pytest.raises(ValueError, match="not symmetric"):
        epo_covariance(cov + np.triu(np.ones((4, 4)), 1), 0.5)
    with pytest.raises(ValueError, match="square"):
        epo_covariance(cov[:3], 0.5)
    with pytest.raises(ValueError, match="NaN or infinite"):
        epo_covariance(np.where(np.eye(4) > 0, np.nan, cov), 0.5)
    zero_var = cov.copy()
    zero_var[2, :] = zero_var[:, 2] = 0.0
    with pytest.raises(ValueError, match="positive variances; asset 2"):
        epo_weights(signal, zero_var, 0.5)
    with pytest.raises(ValueError, match="signal has 3 entries but cov has 4 assets"):
        epo_weights(np.ones(3), cov, 0.5)
    with pytest.raises(ValueError, match="signal contains NaN"):
        epo_weights(np.array([1.0, np.nan, 1.0, 1.0]), cov, 0.5)
    with pytest.raises(ValueError, match="risk_aversion must be finite and > 0, got 0"):
        epo_weights(signal, cov, 0.5, risk_aversion=0)
    with pytest.raises(ValueError, match="risk_aversion must be a positive number or 'anchor', got 'auto'"):
        epo_weights(signal, cov, 0.5, risk_aversion="auto")
    with pytest.raises(ValueError, match="risk_aversion='anchor' needs an anchor"):
        epo_weights(signal, cov, 0.5, risk_aversion="anchor")
    with pytest.raises(ValueError, match="got 'market'"):
        epo_weights(signal, cov, 0.5, anchor="market")
    with pytest.raises(ValueError, match="anchor has 2 entries"):
        epo_weights(signal, cov, 0.5, anchor=[0.5, 0.5])
    labelled = pd.DataFrame(cov, index=list("abcd"), columns=list("abcd"))
    with pytest.raises(ValueError, match="signal has no value for 1 asset"):
        epo_weights(pd.Series(1.0, index=list("abc")), labelled, 0.5)
    with pytest.raises(ValueError, match="same labels"):
        epo_covariance(pd.DataFrame(cov, index=list("abcd"), columns=list("abdc")), 0.5)


def test_selection_runs_when_exactly_one_asset_is_live():
    """One stock with a longer history than the others: its covariance is a 1 x 1 matrix, not a number."""
    idx = pd.bdate_range("2020-01-01", periods=120)
    rng = np.random.default_rng(0)
    r = pd.DataFrame(0.01 * rng.normal(size=(120, 3)), index=idx, columns=["old", "ipo1", "ipo2"])
    s = pd.DataFrame(0.001 * rng.normal(size=(120, 3)), index=idx, columns=r.columns)
    r.iloc[:30, 1:] = np.nan                                   # two of three stocks list on row 30
    for kwargs in (dict(), dict(cov_window=20)):
        res = select_epo_shrinkage(s, r, min_periods=20, **kwargs)
        assert res.returns.notna().sum() >= 75
    # while it is alone, the one stock is held in the direction of its signal: signal / (gamma * variance)
    alone = select_epo_shrinkage(s, r, min_periods=5, initial_shrinkage=0.0, grid=(0.0, 0.5))
    row = 10
    expected = s["old"].iloc[row] / r["old"].iloc[: row + 1].var(ddof=1)
    assert alone.weights["old"].iloc[row] == pytest.approx(expected, rel=1e-9)
    assert (alone.weights[["ipo1", "ipo2"]].iloc[:30].fillna(0.0) == 0.0).all().all()
    only = select_epo_shrinkage(s[["old"]], r[["old"]], min_periods=20)
    assert only.returns.notna().sum() >= 75 and only.grid_returns.shape == (120, len(only.grid_returns.columns))


def test_selection_skips_dates_on_which_the_anchor_has_no_live_asset():
    idx = pd.bdate_range("2020-01-01", periods=120)
    rng = np.random.default_rng(0)
    cols = list("abcde")
    r = pd.DataFrame(0.01 * rng.normal(size=(120, 5)), index=idx, columns=cols)
    s = pd.DataFrame(0.001 * rng.normal(size=(120, 5)), index=idx, columns=cols)
    bench = pd.Series({"a": 0.6, "b": 0.4})
    full = select_epo_shrinkage(s, r, min_periods=20, anchor=bench, risk_aversion="anchor")
    gap = s.copy()
    gap.iloc[[50, 51], :2] = np.nan                            # two dates on which the benchmark stocks have no signal
    with pytest.warns(RuntimeWarning, match="on 2 date") as caught:
        res = select_epo_shrinkage(gap, r, min_periods=20, anchor=bench, risk_aversion="anchor")
    assert len([w for w in caught if "anchor had no risk" in str(w.message)]) == 1
    # no position on those dates, so no return on the next bars; the dates before are as without the gap
    assert res.weights.iloc[[50, 51]].isna().all().all() and res.weights.iloc[[49, 52]].notna().all().all()
    assert res.grid_returns.iloc[[51, 52]].isna().all().all()
    pd.testing.assert_frame_equal(res.weights.iloc[:50], full.weights.iloc[:50])
    assert res.weights.iloc[52:].notna().all().all() and res.returns.iloc[53:].notna().all()
    # a numeric risk aversion needs no anchor risk and is not affected
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        select_epo_shrinkage(gap, r, min_periods=20, anchor=bench, risk_aversion=2.0)


def test_selection_ties_go_to_the_smaller_shrinkage_whatever_the_order_of_the_grid():
    idx = pd.bdate_range("2020-01-01", periods=90)
    rng = np.random.default_rng(3)
    r = pd.DataFrame(0.01 * rng.normal(size=(90, 4)), index=idx, columns=list("abcd"))
    s = pd.DataFrame(0.001 * rng.normal(size=(90, 4)), index=idx, columns=list("abcd"))

    def diagonal(window):                                      # no correlations to shrink: every value gives the same portfolio
        return np.diag(window.var().to_numpy())

    for grid in ((0.0, 0.5, 0.9), (0.9, 0.5, 0.0), (0.5, 0.9, 0.0)):
        res = select_epo_shrinkage(s, r, cov_fn=diagonal, grid=grid, min_periods=20)
        assert np.allclose(res.grid_returns.dropna().to_numpy().std(axis=1), 0.0, atol=1e-12)
        assert set(res.shrinkage.dropna().unique()) == {0.0}


def test_selection_rejects_bad_input():
    sig, ret = _signal_panel(seed=31, n_dates=30, n_assets=4)
    with pytest.raises(TypeError, match="DataFrames"):
        select_epo_shrinkage(sig.to_numpy(), ret)
    with pytest.raises(ValueError, match="same columns"):
        select_epo_shrinkage(sig, ret.rename(columns={"a0": "b0"}))
    with pytest.raises(ValueError, match="not both"):
        select_epo_shrinkage(sig, ret, cov_fn=lambda x: x.cov(), covariances={})
    with pytest.raises(ValueError, match=r"every value of grid must lie in \[0, 1\], got 1.2"):
        select_epo_shrinkage(sig, ret, grid=(0.0, 1.2))
    with pytest.raises(ValueError, match="no duplicates"):
        select_epo_shrinkage(sig, ret, grid=(0.5, 0.5))
    with pytest.raises(ValueError, match="min_periods must be at least 2, got 1"):
        select_epo_shrinkage(sig, ret, min_periods=1)
    with pytest.raises(ValueError, match=r"selection_window \(5\) must be at least min_periods \(10\)"):
        select_epo_shrinkage(sig, ret, min_periods=10, selection_window=5)
    with pytest.raises(ValueError, match="vol_target must be finite and > 0, got -1"):
        select_epo_shrinkage(sig, ret, vol_target=-1)
    with pytest.raises(ValueError, match="must be one of the grid values"):
        select_epo_shrinkage(sig, ret, initial_shrinkage=0.75)
    with pytest.raises(ValueError, match="unique, increasing index"):
        select_epo_shrinkage(sig.iloc[::-1], ret)
    with pytest.raises(ValueError, match="shape"):
        select_epo_shrinkage(sig, ret, covariances=np.zeros((3, 4, 4)))
    with pytest.raises(ValueError, match="cov_fn returned shape"):
        select_epo_shrinkage(sig, ret, cov_fn=lambda x: np.eye(2), cov_window=6, min_periods=5)
    with pytest.raises(ValueError, match="risk_aversion='anchor' needs an anchor"):
        select_epo_shrinkage(sig, ret, risk_aversion="anchor")
    with pytest.raises(ValueError, match="fewer than two dates"):
        select_epo_shrinkage(sig.iloc[:1], ret.iloc[:1])


def test_optimizer_rejects_bad_arguments():
    EPO = EnhancedPortfolioOptimizer
    with pytest.raises(ValueError, match=r"shrinkage must lie in \[0, 1\], got 2"):
        EPO(shrinkage=2)
    with pytest.raises(ValueError, match="anchor must be one of"):
        EPO(anchor="market_cap")
    with pytest.raises(TypeError, match="anchor must be a string or a pd.Series"):
        EPO(anchor=[0.5, 0.5])
    with pytest.raises(ValueError, match="match_anchor_risk=True needs an anchor"):
        EPO(match_anchor_risk=True)
    with pytest.raises(ValueError, match="Give both min_weight and max_weight"):
        EPO(min_weight=None)
    with pytest.raises(ValueError, match=r"cannot honour \['fully_invested'\]"):
        EPO(min_weight=None, max_weight=None, fully_invested=True)
    with pytest.raises(ValueError, match=r"cannot honour \['turnover_penalty'\]"):
        EPO(min_weight=None, max_weight=None, turnover_penalty=0.01)
    with pytest.raises(ValueError, match="risk_aversion must be strictly positive"):
        EPO(risk_aversion=0.0)
    with pytest.raises(ValueError, match="no method named 'no_such_estimator'"):
        EPO(risk_estimator="no_such_estimator").fit(pd.DataFrame(np.random.default_rng(0).standard_normal((30, 3))))
    with pytest.raises(RuntimeError, match="must be fitted"):
        EPO().transform(pd.Series([1.0, 2.0]), None)
