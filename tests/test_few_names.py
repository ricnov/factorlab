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


def test_the_frontier_leaves_out_what_breaks_a_limit_and_passes_other_errors_on():
    m = _market(n=30, k=4, seed=2)
    kw = dict(risk_model=m.risk, benchmark=m.cap, fully_invested=True, ic=0.005, risk_aversion=3.0, max_weight=0.5)
    opt = ConstrainedMeanVarianceOptimizer(tracking_error=0.05, **kw).fit(m.window)
    with pytest.warns(RuntimeWarning, match=r"max_names=3\)"):                      # the warning names the row it is about
        t = opt.names_frontier(m.score, names=(3, 25))
    assert t.loc[3].isna().all() and t.loc[25].notna().all()
    spread = ConstrainedMeanVarianceOptimizer(min_effective_holdings=8, **kw).fit(m.window).names_frontier(m.score, names=(5, 12))
    assert spread.loc[5].isna().all() and spread.loc[12].notna().all()       # five names are never eight effective ones
    wrong = ConstrainedMeanVarianceOptimizer(factor_bounds={"no such factor": (0.0, 1.0)}, **kw).fit(m.window)
    with pytest.raises(ValueError, match="unknown factor"):
        wrong.names_frontier(m.score, names=(3, 25))


def test_a_larger_limit_on_names_is_never_worse_with_a_smallest_position():
    for seed in (0, 2):
        m = _market(n=60, k=5, seed=seed)
        opt = ConstrainedMeanVarianceOptimizer(
            risk_model=m.risk, benchmark=m.cap, fully_invested=True, ic=0.02, risk_aversion=3.0, max_weight=0.1, min_position=0.02
        )
        cost = opt.fit(m.window).names_frontier(m.score, names=(12, 20, 30, 45))["names_cost"]
        assert (cost.diff().dropna() < 5e-5).all()


# ---------------------------------------------------------------------------------------------------
# Bounds of single assets
# ---------------------------------------------------------------------------------------------------
def _every_set_within(m, k, lower, upper, risk_aversion=3.0, total=1.0, benchmark=True):
    """Best utility per year over every set of ``k`` names whose weights lie between ``lower`` and ``upper``."""
    n, cov = len(m.names), m.risk.cov * 252
    b = (m.cap / m.cap.sum()).to_numpy() if benchmark else np.zeros(n)
    mu = 252 * 0.02 * np.sqrt(np.diag(m.risk.cov)) * m.score.to_numpy()
    x, lo, hi = cp.Variable(n), cp.Parameter(n), cp.Parameter(n)
    objective = cp.Maximize(mu @ x - risk_aversion * cp.sum_squares(np.linalg.cholesky(cov).T @ (x - b)))
    problem, best = cp.Problem(objective, [x >= lo, x <= hi, cp.sum(x) == total]), -np.inf
    for names in itertools.combinations(range(n), k):
        inside = np.isin(np.arange(n), names)
        if (lower[~inside] > 0).any() or (upper[~inside] < 0).any() or upper[inside].sum() < total:
            continue
        lo.value, hi.value = np.where(inside, lower, 0.0), np.where(inside, upper, 0.0)
        problem.solve(solver="CLARABEL")
        if problem.status in ("optimal", "optimal_inaccurate"):
            best = max(best, float(problem.value))
    return best


@pytest.mark.parametrize("limit", [None, 5.0])
def test_caps_of_single_assets_do_not_hide_a_set_that_holds_the_budget(limit):
    solved = 0
    for seed in range(8):
        m = _market(n=10, seed=seed)
        caps = np.random.default_rng(seed).choice([0.1, 0.2, 0.3, 0.45], 10)
        if np.sort(caps)[-3:].sum() < 1.0:
            continue
        opt, w = _fit(
            m, risk_aversion=3.0, max_weight=0.6, max_names=3, tracking_error=limit, asset_bounds={a: (0.0, c) for a, c in zip(m.names, caps)}
        )
        assert (w.to_numpy() <= caps + 1e-9).all() and w.sum() == pytest.approx(1.0, abs=1e-6) and opt.diagnostics_["status"] == "optimal"
        assert _utility(m, w, 3.0) == pytest.approx(_every_set_within(m, 3, np.zeros(10), caps), abs=2e-5)
        solved += 1
    assert solved >= 4


def test_a_wider_cap_counts_when_the_arguments_are_checked():
    m = _market(n=10, seed=1)
    wide = {a: (0.0, 0.5) for a in m.names[:5]}
    opt, w = _fit(m, risk_aversion=3.0, max_weight=0.1, max_names=3, asset_bounds=wide)
    assert opt.diagnostics_["n_names"] <= 3 and w.sum() == pytest.approx(1.0, abs=1e-6)


def test_an_asset_that_must_be_short_is_one_of_the_names():
    for seed in range(4):
        m = _market(n=9, seed=seed)
        best = int(np.argmax(m.score.to_numpy()))
        opt = ConstrainedMeanVarianceOptimizer(
            risk_model=m.risk, ic=0.02, risk_aversion=3.0, min_weight=-0.4, max_weight=0.4, dollar_neutral=True, max_names=3,
            asset_bounds={m.names[best]: (-0.4, -0.05)},
        )
        w = opt.fit(m.window).transform(m.score)
        assert (w != 0.0).sum() <= 3 and w.sum() == pytest.approx(0.0, abs=1e-6) and w.iloc[best] <= -0.05 + 1e-9
        lower, upper = np.full(9, -0.4), np.full(9, 0.4)
        upper[best] = -0.05
        assert _utility(m, w + m.cap / m.cap.sum(), 3.0) - _utility(m, m.cap / m.cap.sum(), 3.0) == pytest.approx(
            _every_set_within(m, 3, lower, upper, total=0.0, benchmark=False), abs=2e-5
        )


def test_a_name_that_must_be_short_takes_room_from_the_budget():
    """The others have to hold 125%, so the names with the largest caps are needed."""
    m = _market(n=10, seed=0)
    bounds = {m.names[0]: (-0.3, -0.25), m.names[1]: (-0.3, 0.2), m.names[2]: (-0.3, 0.8)}
    lower, upper = np.full(10, -0.3), np.full(10, 0.6)
    upper[:3] = -0.25, 0.2, 0.8
    for seed in range(4):
        m = _market(n=10, seed=seed)
        opt = ConstrainedMeanVarianceOptimizer(
            risk_model=m.risk, ic=0.02, risk_aversion=3.0, fully_invested=True, min_weight=-0.3, max_weight=0.6, max_names=3, asset_bounds=bounds
        )
        w = opt.fit(m.window).transform(m.score)
        assert w.sum() == pytest.approx(1.0, abs=1e-6) and (w != 0.0).sum() == 3 and w.iloc[0] <= -0.25 + 1e-9
        best = _every_set_within(m, 3, lower, upper, benchmark=False)
        x = w.to_numpy()
        got = 252 * float(0.02 * np.sqrt(np.diag(m.risk.cov)) * m.score.to_numpy() @ x - 3.0 * x @ m.risk.cov @ x)
        assert got <= best + 1e-5 and got + opt.diagnostics_["names_gap"] >= best - 1e-5
    # both sides of the budget: a name that must be long needs names that may be short enough
    bounds = {a: (-0.05, 0.4) for a in m.names[1:8]}
    bounds[m.names[0]] = (0.3, 0.4)
    opt = ConstrainedMeanVarianceOptimizer(
        risk_model=m.risk, ic=0.02, risk_aversion=3.0, dollar_neutral=True, min_weight=-0.2, max_weight=0.4, max_names=3, asset_bounds=bounds
    )
    w = opt.fit(m.window).transform(m.score)
    assert w.sum() == pytest.approx(0.0, abs=1e-6) and (w != 0.0).sum() == 3 and (w.iloc[8:] < -0.09).all()


def test_an_asset_with_a_cap_below_the_smallest_position_is_not_held():
    m = _market(n=10, seed=3)
    m.score.iloc[:3] += 3.0                                                 # the most wanted ones may only be 5%
    caps = {a: (0.0, 0.05) for a in m.names[:3]}
    opt, w = _fit(m, risk_aversion=3.0, max_weight=0.6, max_names=4, min_position=0.15, asset_bounds=caps)
    assert (w.iloc[:3] == 0.0).all() and w[w > 0].min() >= 0.15 - 1e-9
    held, v = _fit(m, risk_aversion=3.0, max_weight=0.6, max_names=4, min_position=0.15, asset_bounds={**caps, m.names[0]: (0.02, 0.05)})
    assert 0.02 - 1e-9 <= v.iloc[0] <= 0.05 + 1e-9                          # it has to be held, so it keeps its own bounds


def test_cash_beats_a_smallest_position_nobody_wants():
    m = _market(n=8, seed=1)
    m.score = pd.Series([1.0] + [-1.0] * 7, m.names)
    kw = dict(risk_model=m.risk, ic=0.005, risk_aversion=10.0, max_weight=0.5)
    plain = ConstrainedMeanVarianceOptimizer(**kw).fit(m.window).transform(m.score)
    assert 0.0 < plain.iloc[0] < 0.1
    opt = ConstrainedMeanVarianceOptimizer(min_position=0.25, **kw)
    w = opt.fit(m.window).transform(m.score)
    assert (w == 0.0).all() and opt.diagnostics_["n_names"] == 0 and opt.diagnostics_["status"] == "optimal"


def test_cash_meets_a_limit_that_every_smallest_position_breaks():
    m = _market(n=10, seed=3)
    kw = dict(risk_model=m.risk, ic=0.02, risk_aversion=3.0, max_weight=0.5, min_position=0.25)
    for limits in (
        dict(max_volatility=0.02), dict(max_volatility=0.02, on_infeasible="raise"), dict(max_volatility=0.02, min_effective_holdings=2.0),
        dict(factor_bounds={"f0": (0.0, 0.1)}), dict(budget=0.2),
    ):
        opt = ConstrainedMeanVarianceOptimizer(**kw, **limits)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            w = opt.fit(m.window).transform(m.score)
        d = opt.diagnostics_
        assert (w == 0.0).all() and d["status"] == "optimal" and d["relaxed"] == {} and d["n_names"] == 0 and d["names_gap"] >= 0.0
        a = opt.attribution()
        assert a.residual < 1e-6 and np.isnan(a.transfer_coefficient)
    # a single name can be better than cash when the names of the first search are worse
    opt = ConstrainedMeanVarianceOptimizer(**{**kw, "max_weight": 0.6}, max_names=3, max_volatility=0.1)
    for seed in range(6):
        m = _market(n=8, seed=seed)
        opt.risk_model = m.risk
        w = opt.fit(m.window).transform(m.score)
        mu, cov = 252 * 0.02 * np.sqrt(np.diag(m.risk.cov)) * m.score.to_numpy(), 252 * m.risk.cov
        alone = [mu[i] * x - 3.0 * cov[i, i] * x ** 2 for i in range(8) for x in np.linspace(0.25, 0.6, 36) if x * np.sqrt(cov[i, i]) <= 0.1]
        assert mu @ w - 3.0 * w @ cov @ w >= max(alone + [0.0]) - 2e-5


def test_no_traces_of_positions_when_the_plain_portfolio_fits():
    """A leftover of the solver is an order with a minimum fee."""
    for seed in range(12):
        m = _market(n=60, k=4, seed=seed)
        opt, w = _fit(m, risk_aversion=3.0, max_weight=0.3, max_names=40, min_position=0.001)
        assert (w != 0.0).sum() == opt.diagnostics_["n_names"] <= 40 and w[w != 0.0].min() >= 0.001 - 1e-9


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


def test_a_relaxed_portfolio_has_no_certificate():
    m = _market(n=12, seed=0)
    with pytest.warns(RuntimeWarning, match="cannot all hold"):
        opt, _ = _fit(m, risk_aversion=3.0, max_weight=0.6, max_names=12, max_volatility=0.05)
    d = opt.diagnostics_
    assert d["status"] == "relaxed" and np.isnan(d["names_gap"]) and np.isnan(d["names_cost"])


def test_a_limit_that_can_hold_is_not_given_up_at_any_scale_of_the_objective():
    """The same problem with alphas and risk aversion a thousand times smaller has the same answer."""
    for seed in range(5):
        m = _market(n=11, k=4, seed=seed)
        b, cov = (m.cap / m.cap.sum()).to_numpy(), m.risk.cov * 252
        x, inside = cp.Variable(11), cp.Parameter(11)
        problem, best = cp.Problem(cp.Minimize(cp.norm(np.linalg.cholesky(cov).T @ (x - b))), [x >= 0, x <= inside, cp.sum(x) == 1]), np.inf
        for names in itertools.combinations(range(11), 3):
            inside.value = np.isin(np.arange(11), names).astype(float)
            problem.solve(solver="CLARABEL")
            best = min(best, float(problem.value))
        for q in (1.0, 1e-3):
            opt = ConstrainedMeanVarianceOptimizer(
                risk_model=m.risk, benchmark=m.cap, fully_invested=True, max_weight=1.0, max_names=3, ic=0.02 * q, risk_aversion=3.0 * q,
                tracking_error=1.01 * best,
            )
            opt.fit(m.window).transform(m.score)
            assert opt.diagnostics_["status"] == "optimal" and opt.diagnostics_["tracking_error"] <= 1.01 * best * (1 + 1e-4)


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


def test_more_effective_holdings_than_assets():
    m = _market(n=20, seed=1)
    kw = dict(risk_aversion=3.0, max_weight=1.0, min_effective_holdings=30)
    with pytest.warns(RuntimeWarning, match="min_effective_holdings by 10"):
        opt, w = _fit(m, **kw)
    np.testing.assert_allclose(w, 0.05, atol=1e-4)
    assert opt.diagnostics_["status"] == "relaxed" and opt.diagnostics_["relaxed"]["min_effective_holdings"] == pytest.approx(10.0)
    with pytest.raises(ValueError, match="more than the 20 assets"):
        _fit(m, on_infeasible="raise", **kw)


def test_effective_holdings_hold_after_a_partial_trade_too():
    m = _market(n=30, k=4, seed=1)
    prev = pd.Series(0.0, m.names)
    prev.iloc[:2] = 0.5
    opt = GarleanuPedersenOptimizer(
        risk_model=m.risk, benchmark=m.cap, fully_invested=True, ic=0.02, max_weight=1.0, min_effective_holdings=15, tcost_aversion=20.0
    )
    w = opt.fit(m.window).transform(m.score, prev)
    d = opt.diagnostics_
    assert w.sum() ** 2 / (w ** 2).sum() >= 15.0 - 1e-2 and d["effective_holdings"] == pytest.approx(w.sum() ** 2 / (w ** 2).sum())
    assert d["n_names"] == int((w.abs() > 1e-7).sum()) and d["status"] == "optimal"


def test_effective_holdings_of_a_small_long_short_book_do_not_force_trades():
    """With short positions the limit is on the 2-norm against the budget, which a small book meets however few names it has."""
    m = _market(n=30, k=4, seed=1)
    prev = pd.Series(0.0, m.names)
    prev.iloc[:4] = [0.02, -0.02, 0.02, -0.02]
    kw = dict(
        risk_model=m.risk, ic=0.02, risk_aversion=60.0, dollar_neutral=True, min_weight=-0.2, max_weight=0.2, tcost_aversion=600.0,
        on_infeasible="raise",
    )
    free, limited = GarleanuPedersenOptimizer(**kw), GarleanuPedersenOptimizer(min_effective_holdings=20, **kw)
    v, w = (o.fit(m.window).transform(m.score, prev) for o in (free, limited))
    assert v.abs().sum() < 0.9 and v @ v < 1.0 / 20                          # the limit does not bind
    pd.testing.assert_series_equal(v, w, atol=1e-6)
    assert limited.diagnostics_["effective_trade_rate"] == pytest.approx(limited.diagnostics_["trade_rate"]) and limited.diagnostics_["status"] == "optimal"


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
        (dict(min_position=0.1, asset_bounds={"A": (-0.1, 0.05)}), "long-only"),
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
    m = _market(n=12)
    opt = GarleanuPedersenOptimizer(risk_model=m.risk, benchmark=m.cap, ic=0.02, fully_invested=True).fit(m.window)
    with pytest.raises(ValueError, match="names_frontier"):
        opt.names_frontier(m.score)


def test_the_answer_does_not_depend_on_what_was_solved_before():
    m = _market(n=25, k=4, seed=9)
    opt, w = _fit(m, risk_aversion=3.0, max_weight=0.3, max_names=6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again = opt.fit(m.window).transform(m.score)
    pd.testing.assert_series_equal(w, again)
