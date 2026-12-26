"""
Tests of portfolios with a limit on names, a smallest position or a smallest effective number of holdings, and of the
bound that comes with them. The reference is a search over every set of names.
"""

import itertools
import warnings
from types import SimpleNamespace

import cvxpy as cp
import numpy as np
import pandas as pd
import pytest

from factorlab.portfolio.optimization import ConstrainedMeanVarianceOptimizer, GarleanuPedersenOptimizer
from factorlab.portfolio.optimization.few_names import split_diagonal

DATES = pd.bdate_range("2024-01-01", periods=3)


class Risk:
    """A fixed factor structure with the interface of FactorRiskModel."""

    ann_factor = 252

    def __init__(self, n, k, seed):
        rng = np.random.default_rng(seed)
        self.names = [f"S{i:03d}" for i in range(n)]
        factors = [f"f{j}" for j in range(k)]
        vol = np.r_[0.010, np.full(k - 1, 0.004)]
        self.B = pd.DataFrame(np.column_stack([np.ones(n), rng.standard_normal((n, k - 1))]), self.names, factors)
        self.F = pd.DataFrame((0.2 + 0.8 * np.eye(k)) * np.outer(vol, vol), factors, factors)
        self.d = pd.Series(rng.uniform(0.01, 0.03, n) ** 2, self.names)

    def factor_structure(self, date, assets=None, on_missing="raise"):
        assets = self.names if assets is None else list(assets)
        return self.B.loc[assets], self.F, self.d[assets]

    @property
    def cov(self):
        b = self.B.to_numpy()
        return b @ self.F.to_numpy() @ b.T + np.diag(self.d)


def _market(n=12, k=3, seed=0, held=4):
    rng = np.random.default_rng(seed + 100)
    risk = Risk(n, k, seed)
    names = risk.names
    prev = pd.Series(0.0, names)
    prev.iloc[rng.choice(n, held, replace=False)] = 1.0 / held
    return SimpleNamespace(
        risk=risk, names=names, score=pd.Series(rng.standard_normal(n), names), cap=pd.Series(np.exp(rng.standard_normal(n)), names),
        prev=prev, window=pd.DataFrame(0.0, DATES, names),
    )


def _fit(m, prev=None, score=None, **kwargs):
    kwargs.setdefault("risk_model", m.risk)
    opt = ConstrainedMeanVarianceOptimizer(benchmark=m.cap, fully_invested=True, ic=0.02, **kwargs)
    w = opt.fit(m.window).transform(m.score if score is None else score, prev)
    return opt, w


def _every_set(m, k, risk_aversion, max_weight, min_position=0.0, te=None, cost=0.0, prev=None, score=None):
    """Best utility per year over every set of at most k names."""
    n, cov = len(m.names), m.risk.cov * 252
    b, root = (m.cap / m.cap.sum()).to_numpy(), np.linalg.cholesky(cov).T
    mu = 0.02 * np.sqrt(np.diag(m.risk.cov)) * (m.score if score is None else score).to_numpy() * 252
    x, lo, hi = cp.Variable(n), cp.Parameter(n), cp.Parameter(n)
    cons = [x >= lo, x <= hi, cp.sum(x) == 1.0] + ([] if te is None else [cp.norm(root @ (x - b)) <= te])
    objective = mu @ x - risk_aversion * cp.sum_squares(root @ (x - b))
    if cost:
        objective = objective - 252 * cost * cp.norm1(x - prev.to_numpy())
    problem, best = cp.Problem(cp.Maximize(objective), cons), -np.inf
    for size in range(1, k + 1) if min_position else [k]:
        for names in itertools.combinations(range(n), size):
            inside = np.isin(np.arange(n), names)
            if size * max_weight < 1.0 or size * min_position > 1.0:
                continue
            lo.value, hi.value = np.where(inside, min_position, 0.0), np.where(inside, max_weight, 0.0)
            problem.solve(solver="CLARABEL")
            if problem.status in ("optimal", "optimal_inaccurate"):
                best = max(best, float(problem.value))
    return best


def _utility(m, w, risk_aversion, cost=0.0, prev=None, score=None):
    b = (m.cap / m.cap.sum()).to_numpy()
    mu = 0.02 * np.sqrt(np.diag(m.risk.cov)) * (m.score if score is None else score).to_numpy()
    x = w.to_numpy()
    trade = 0.0 if prev is None else cost * float(np.abs(x - prev.to_numpy()).sum())
    return 252.0 * float(mu @ x - risk_aversion * (x - b) @ m.risk.cov @ (x - b) - trade)


# ---------------------------------------------------------------------------------------------------
# The best set of names, and the bound
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [1, 5])
@pytest.mark.parametrize("case", ["plain", "tracking_error", "costs", "min_position", "index"])
def test_it_finds_the_best_set_and_the_bound_holds(case, seed):
    m = _market(n=10, seed=seed, held=3)
    opt_kw, ref_kw, score, prev = dict(risk_aversion=3.0, max_weight=0.6), {}, None, None
    if case == "tracking_error":
        opt_kw = dict(risk_aversion=0.1, max_weight=0.6, tracking_error=0.13)
        ref_kw = dict(te=0.13)
    elif case == "costs":
        opt_kw.update(buy_cost=1e-3, sell_cost=1e-3, holding_period=5)
        ref_kw, prev = dict(cost=2e-4, prev=m.prev), m.prev
    elif case == "min_position":
        opt_kw.update(min_position=0.2)
        ref_kw = dict(min_position=0.2)
    elif case == "index":
        score = 0.0 * m.score
    opt, w = _fit(m, prev=prev, score=score, max_names=3, **opt_kw)
    best = _every_set(m, 3, opt_kw["risk_aversion"], opt_kw["max_weight"], score=score, **ref_kw)
    got = _utility(m, w, opt_kw["risk_aversion"], cost=ref_kw.get("cost", 0.0), prev=prev, score=score)
    d = opt.diagnostics_
    assert d["status"] == "optimal" and d["n_names"] <= 3 and w.sum() == pytest.approx(1.0, abs=1e-6)
    assert got == pytest.approx(best, abs=2e-5)                                # utility per year: 0.2 basis points
    assert got + d["names_gap"] >= best - 2e-5 and d["names_gap"] >= -2e-6     # nothing is above the bound
    assert d["names_cost"] >= -2e-6
    if case == "min_position":
        assert w[w > 0].min() >= 0.2 - 1e-7


def test_the_search_improves_on_the_first_choice_and_reports_a_smaller_gap():
    better = 0
    for seed in range(8):
        m = _market(n=40, k=4, seed=seed)
        kw = dict(risk_aversion=3.0, max_weight=0.3, max_names=6)
        first, w0 = _fit(m, names_search=0, **kw)
        full, w1 = _fit(m, **kw)
        gain = _utility(m, w1, 3.0) - _utility(m, w0, 3.0)
        assert gain >= -1e-6
        assert first.diagnostics_["names_gap"] - full.diagnostics_["names_gap"] == pytest.approx(gain, abs=2e-6)
        better += gain > 1e-5
    assert better >= 1


def test_no_search_when_the_plain_portfolio_already_fits():
    m = _market(n=12)
    plain, w = _fit(m, risk_aversion=3.0, max_weight=0.5)
    held = plain.diagnostics_["n_names"]
    opt, same = _fit(m, risk_aversion=3.0, max_weight=0.5, max_names=held)
    pd.testing.assert_series_equal(w, same, atol=1e-7)
    assert opt.diagnostics_["names_solves"] == 0 and opt.diagnostics_["names_gap"] == 0.0


def test_a_covariance_matrix_without_factors():
    m = _market(n=10, seed=3)
    rng = np.random.default_rng(0)
    window = pd.DataFrame(rng.multivariate_normal(np.zeros(10), m.risk.cov, 400), pd.bdate_range("2022-01-03", periods=400), m.names)
    opt = ConstrainedMeanVarianceOptimizer(benchmark=m.cap, fully_invested=True, risk_aversion=3.0, max_weight=0.6, max_names=3, ann_factor=252)
    w = opt.fit(window).transform(0.0 * m.score)
    m.risk = SimpleNamespace(cov=opt.estimators["cov_matrix_np"])
    best = _every_set(m, 3, 3.0, 0.6, score=0.0 * m.score)
    assert _utility(m, w, 3.0, score=0.0 * m.score) == pytest.approx(best, abs=2e-5)
    load, sd = split_diagonal(m.risk.cov)
    np.testing.assert_allclose(load @ load.T + np.diag(sd ** 2), m.risk.cov, atol=1e-12)
    assert (sd ** 2 / np.diag(m.risk.cov)).std() < 1e-12 and np.linalg.matrix_rank(load, tol=1e-9) == 9


def test_long_short_portfolios_can_have_few_names():
    m = _market(n=14, seed=2)
    opt = ConstrainedMeanVarianceOptimizer(
        risk_model=m.risk, ic=0.02, risk_aversion=3.0, min_weight=-0.3, max_weight=0.3, dollar_neutral=True, max_names=4
    )
    w = opt.fit(m.window).transform(m.score)
    assert opt.diagnostics_["n_names"] <= 4 and w.min() < 0 < w.max()
    assert w.sum() == pytest.approx(0.0, abs=1e-7) and w.abs().sum() <= 1.0 + 1e-6
    assert opt.diagnostics_["names_gap"] >= -1e-6
    best = -np.inf
    x, inside = cp.Variable(14), cp.Parameter(14)
    root = np.linalg.cholesky(m.risk.cov * 252).T
    mu = 252 * 0.02 * np.sqrt(np.diag(m.risk.cov)) * m.score.to_numpy()
    problem = cp.Problem(
        cp.Maximize(mu @ x - 3.0 * cp.sum_squares(root @ x)), [cp.abs(x) <= 0.3 * inside, cp.sum(x) == 0.0, cp.norm1(x) <= 1.0]
    )
    for names in itertools.combinations(range(14), 4):
        inside.value = np.isin(np.arange(14), names).astype(float)
        problem.solve(solver="CLARABEL")
        best = max(best, float(problem.value))
    x = w.to_numpy()
    assert float(mu @ x - 252 * 3.0 * x @ m.risk.cov @ x) == pytest.approx(best, abs=5e-5)


def test_names_frontier_weighs_fees_against_names():
    m = _market(n=30, k=4, seed=2)
    opt = ConstrainedMeanVarianceOptimizer(risk_model=m.risk, benchmark=m.cap, fully_invested=True, ic=0.005, risk_aversion=3.0, max_weight=0.3)
    opt.fit(m.window)
    t = opt.names_frontier(m.score, names=(2, 4, 8, 16, 30), order_fee=10.0, account=20_000.0)
    assert t.loc[2].isna().all()                                            # two names of at most 30% cannot hold the budget
    t = t.drop(index=2)
    assert (t["names_cost"].diff().dropna() < 1e-6).all() and t["names_cost"].iloc[-1] == pytest.approx(0.0, abs=1e-9)
    assert (t["tracking_error"].diff().dropna() < 1e-6).all()
    np.testing.assert_allclose(t["fees"], t["n_names"] * 12 * 10.0 / 20_000.0)
    np.testing.assert_allclose(t["net_utility"], -t["names_cost"] - t["fees"])
    assert opt.max_names is None and not opt.diagnostics_                    # the optimizer itself is untouched
    rich = opt.names_frontier(m.score, names=(4, 8, 16, 30), order_fee=10.0, account=2_000_000.0)
    assert rich["net_utility"].idxmax() > t["net_utility"].idxmax()
    with pytest.raises(ValueError, match="value of the account"):
        opt.names_frontier(m.score, order_fee=10.0)


# ---------------------------------------------------------------------------------------------------
# Limits that do not fit
# ---------------------------------------------------------------------------------------------------
def test_a_tracking_error_no_few_names_can_meet():
    m = _market(n=10, seed=4)
    kw = dict(risk_aversion=0.1, max_weight=1.0, max_names=2, tracking_error=0.02)
    with pytest.raises(ValueError, match="at most 2 names"):
        _fit(m, on_infeasible="raise", **kw)
    with pytest.warns(RuntimeWarning, match="tracking_error by"):
        opt, w = _fit(m, **kw)
    d = opt.diagnostics_
    assert d["status"] == "relaxed" and d["n_names"] <= 2 and np.isnan(d["names_gap"]) and np.isnan(d["names_cost"])
    # the violation is the smallest one: no pair of names tracks more closely
    b, cov, best = (m.cap / m.cap.sum()).to_numpy(), m.risk.cov * 252, np.inf
    for i, j in itertools.combinations(range(10), 2):
        for share in np.linspace(0, 1, 201):
            x = -b.copy()
            x[i] += share
            x[j] += 1 - share
            best = min(best, float(np.sqrt(x @ cov @ x)))
    assert d["tracking_error"] == pytest.approx(best, abs=2e-4)
    assert d["relaxed"]["tracking_error"] == pytest.approx(best - 0.02, abs=2e-4)


def test_smallest_positions_that_do_not_fit_together_leave_fewer_names():
    m = _market(n=10, seed=6)
    opt, w = _fit(m, risk_aversion=5.0, max_weight=0.6, max_names=5, min_position=0.3)
    assert 1 < opt.diagnostics_["n_names"] <= 3
    assert w[w > 0].min() >= 0.3 - 1e-7 and w.sum() == pytest.approx(1.0, abs=1e-6)
    only, v = _fit(m, risk_aversion=5.0, max_weight=0.6, min_position=0.12)     # without a limit on names
    assert v[v > 0].min() >= 0.12 - 1e-7 and only.diagnostics_["n_names"] <= 8


def test_assets_with_a_lower_bound_are_always_held():
    m = _market(n=12, seed=8)
    worst = m.score.idxmin()
    opt, w = _fit(m, risk_aversion=3.0, max_weight=0.5, max_names=4, asset_bounds={worst: (0.05, 0.5)})
    assert w[worst] >= 0.05 - 1e-7 and opt.diagnostics_["n_names"] <= 4


# ---------------------------------------------------------------------------------------------------
# Effective number of holdings
# ---------------------------------------------------------------------------------------------------
def test_min_effective_holdings():
    m = _market(n=30, k=4, seed=1)
    free, w0 = _fit(m, risk_aversion=1.0, max_weight=1.0)
    assert free.diagnostics_["effective_holdings"] < 10
    opt, w = _fit(m, risk_aversion=1.0, max_weight=1.0, min_effective_holdings=12)
    assert opt.diagnostics_["effective_holdings"] == pytest.approx(12.0, rel=1e-3)
    assert w.sum() ** 2 / (w ** 2).sum() == pytest.approx(12.0, rel=1e-3)
    both, v = _fit(m, risk_aversion=1.0, max_weight=1.0, min_effective_holdings=9, max_names=12)
    assert both.diagnostics_["effective_holdings"] >= 9 - 1e-2 and both.diagnostics_["n_names"] <= 12
    with pytest.warns(RuntimeWarning, match="min_effective_holdings by"):
        short, _ = _fit(m, risk_aversion=1.0, max_weight=1.0, min_effective_holdings=29, asset_bounds={m.names[0]: (0.3, 1.0)})
    d = short.diagnostics_
    assert d["relaxed"]["min_effective_holdings"] == pytest.approx(29 - d["effective_holdings"], abs=1e-3)


# ---------------------------------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(max_names=0), "max_names must be"),
        (dict(max_names=2.5), "max_names must be"),
        (dict(max_names=True), "max_names must be"),
        (dict(max_names=5, max_weight=0.1, fully_invested=True), "cannot hold the budget"),
        (dict(min_position=0.2, max_weight=0.1), "min_position must be"),
        (dict(min_position=0.1, min_weight=-0.2), "long-only"),
        (dict(names_search=-1), "names_search"),
        (dict(min_effective_holdings=0.5), "min_effective_holdings must be"),
        (dict(max_names=5, min_effective_holdings=6), "above max_names"),
    ],
)
def test_wrong_arguments_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ConstrainedMeanVarianceOptimizer(**kwargs)


def test_partial_trades_and_few_names_do_not_go_together():
    with pytest.raises(ValueError, match="max_names"):
        GarleanuPedersenOptimizer(max_names=10)


def test_the_answer_does_not_depend_on_what_was_solved_before():
    m = _market(n=25, k=4, seed=9)
    opt, w = _fit(m, risk_aversion=3.0, max_weight=0.3, max_names=6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again = opt.fit(m.window).transform(m.score)
    pd.testing.assert_series_equal(w, again)
