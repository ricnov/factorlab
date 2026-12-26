"""
Tests of ConstrainedMeanVarianceOptimizer.attribution: the parts add up to the portfolio, the shadow prices are the
derivatives of the optimal utility, and the transfer coefficient is the correlation it claims to be.
"""

import copy
import pickle

import numpy as np
import pandas as pd
import pytest

from factorlab.portfolio.optimization import ConstrainedMeanVarianceOptimizer, GarleanuPedersenOptimizer

N = 40
DATES = pd.bdate_range("2024-01-01", periods=3)
NAMES = [f"S{i:03d}" for i in range(N)]


class Risk:
    ann_factor = 252

    def __init__(self, seed=0, k=4):
        rng = np.random.default_rng(seed)
        factors = [f"f{j}" for j in range(k)]
        vol = np.r_[0.010, np.full(k - 1, 0.004)]
        self.B = pd.DataFrame(np.column_stack([np.ones(N), rng.standard_normal((N, k - 1))]), NAMES, factors)
        self.F = pd.DataFrame((0.2 + 0.8 * np.eye(k)) * np.outer(vol, vol), factors, factors)
        self.d = pd.Series(rng.uniform(0.01, 0.03, N) ** 2, NAMES)

    def factor_structure(self, date, assets=None, on_missing="raise"):
        assets = NAMES if assets is None else list(assets)
        return self.B.loc[assets], self.F, self.d[assets]

    @property
    def cov(self):
        b = self.B.to_numpy()
        return b @ self.F.to_numpy() @ b.T + np.diag(self.d)


RISK = Risk()
_RNG = np.random.default_rng(1)
SCORE = pd.Series(_RNG.standard_normal(N), NAMES)
CAP = pd.Series(np.exp(_RNG.standard_normal(N)), NAMES)
PREV = 0.7 * CAP / CAP.sum() + 0.3 * pd.Series(_RNG.dirichlet(np.ones(N)), NAMES)
GROUPS = pd.Series([f"g{i % 5}" for i in range(N)], NAMES)
WINDOW = pd.DataFrame(0.0, DATES, NAMES)
SAMPLE = pd.DataFrame(np.random.default_rng(3).multivariate_normal(np.zeros(N), RISK.cov, 300), pd.bdate_range("2022-01-03", periods=300), NAMES)

CASES = {
    "limits and costs": dict(
        benchmark=CAP, tracking_error=0.03, max_weight=0.06, fully_invested=True, risk_aversion=1.0, factor_bounds={"f1": (-0.05, 0.05)},
        groups=GROUPS, group_bounds={"*": (-0.03, 0.03)}, buy_cost=5e-4, sell_cost=1e-3, holding_period=21,
    ),
    "turnover limit": dict(benchmark=CAP, tracking_error=0.03, fully_invested=True, max_turnover=0.2, risk_aversion=1.0),
    "costs and turnover limit": dict(benchmark=CAP, fully_invested=True, max_turnover=0.2, turnover_penalty=2e-4, risk_aversion=5.0),
    "no benchmark": dict(max_weight=0.1, fully_invested=True, risk_aversion=3.0),
    "cash allowed": dict(max_weight=0.1, max_volatility=0.08, risk_aversion=1.0),
    "budget is a ceiling": dict(max_weight=0.1, risk_aversion=0.3),
    "dollar neutral": dict(min_weight=-0.05, max_weight=0.05, dollar_neutral=True, risk_aversion=3.0, turnover_penalty=1e-4),
    "robust": dict(benchmark=CAP, max_weight=0.06, fully_invested=True, alpha_uncertainty=0.5, risk_aversion=3.0, max_active_weight=0.02),
    "effective holdings": dict(fully_invested=True, risk_aversion=1.0, min_effective_holdings=20),
    "total risk against a benchmark": dict(benchmark=CAP, active_risk=False, tracking_error=0.04, fully_invested=True, risk_aversion=3.0),
    "few names": dict(benchmark=CAP, fully_invested=True, max_weight=0.15, max_names=12, min_position=0.03, risk_aversion=3.0),
    "few names and costs": dict(benchmark=CAP, fully_invested=True, max_weight=0.15, max_names=12, risk_aversion=3.0, buy_cost=1e-4, sell_cost=1e-4),
}


def _solve(prev=PREV, cls=ConstrainedMeanVarianceOptimizer, sample=False, score=SCORE, **kwargs):
    opt = cls(risk_model=None if sample else RISK, ic=0.02, ann_factor=252, **kwargs)
    w = opt.fit(SAMPLE if sample else WINDOW).transform(score, prev)
    return opt, w


@pytest.mark.parametrize("sample", [False, True])
@pytest.mark.parametrize("case", list(CASES))
def test_the_parts_add_up_to_the_portfolio(case, sample):
    kwargs = CASES[case]
    if sample and "factor_bounds" in kwargs:
        kwargs = {k: v for k, v in kwargs.items() if k != "factor_bounds"}
    opt, w = _solve(sample=sample, **kwargs)
    a = opt.attribution()
    assert a.residual < 2e-4
    np.testing.assert_allclose(a.weights, w.to_numpy(), atol=1e-6)
    np.testing.assert_allclose(a.parts.sum(axis=1), a.weights - a.reference, atol=2e-4)
    total, parts = a.summary.loc["total"], a.summary.drop(index="total")
    assert parts["expected_return"].sum() == pytest.approx(total["expected_return"], abs=1e-4)
    assert parts["risk_share"].sum() == pytest.approx(1.0, abs=1e-2)
    if kwargs.get("fully_invested") or kwargs.get("dollar_neutral"):
        np.testing.assert_allclose(a.parts.sum(axis=0), 0.0, atol=1e-8)          # every part finances itself
        assert "budget" not in a.parts
    assert 0.0 < a.transfer_coefficient < 1.0
    assert (a.shadow_prices > 0.0).all()


def test_the_parts_are_named_after_what_binds():
    a = _solve(**CASES["limits and costs"])[0].attribution()
    assert {"alpha", "min_weight", "max_weight", "costs"} < set(a.parts.columns)
    assert "tracking_error" in a.shadow_prices and "tracking_error" not in a.parts      # it scales, it does not pull
    assert a.risk_aversion > 5.0
    assert _solve(**CASES["no benchmark"])[0].attribution().risk_aversion == pytest.approx(3.0)
    few = _solve(**CASES["few names"])[0].attribution()
    assert "max_names" in few.parts and few.summary.loc["max_names", "expected_return"] < 0.0
    assert {"max_turnover", "costs"} < set(_solve(**CASES["costs and turnover limit"])[0].attribution().parts.columns)
    assert "gross" in _solve(**CASES["dollar neutral"])[0].attribution().shadow_prices


def test_without_limits_the_portfolio_is_what_the_forecasts_want():
    opt, w = _solve(prev=None, benchmark=CAP, fully_invested=True, min_weight=-10.0, max_weight=10.0, risk_aversion=3.0)
    a = opt.attribution()
    assert list(a.parts.columns) == ["alpha"] and a.transfer_coefficient == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(a.reference, CAP / CAP.sum(), atol=1e-12)
    absolute, v = _solve(prev=None, fully_invested=True, min_weight=-10.0, max_weight=10.0, risk_aversion=3.0)
    ones = np.linalg.solve(RISK.cov, np.ones(N))
    np.testing.assert_allclose(absolute.attribution().reference, ones / ones.sum(), atol=1e-9)      # minimum variance
    assert absolute.attribution().transfer_coefficient == pytest.approx(1.0, abs=1e-9)


def test_the_transfer_coefficient_is_the_correlation_with_the_unlimited_portfolio():
    opt, w = _solve(**CASES["limits and costs"])
    free = _solve(prev=None, benchmark=CAP, fully_invested=True, min_weight=-10.0, max_weight=10.0, risk_aversion=3.0)[1]
    b = (CAP / CAP.sum()).to_numpy()
    x, y = w.to_numpy() - b, free.to_numpy() - b
    c = RISK.cov
    assert opt.attribution().transfer_coefficient == pytest.approx((x @ c @ y) / np.sqrt((x @ c @ x) * (y @ c @ y)), abs=1e-6)
    # expected information ratio = transfer coefficient x unconstrained information ratio
    mu = 0.02 * np.sqrt(np.diag(c)) * SCORE.to_numpy()
    ratio = lambda z: float(mu @ z) / np.sqrt(z @ c @ z)
    assert ratio(x) == pytest.approx(opt.attribution().transfer_coefficient * ratio(y), rel=1e-6)


def _best_utility(prev=PREV, **kwargs):
    opt, w = _solve(prev=prev, **kwargs)
    s, x = opt._solution, w.to_numpy()
    b = np.zeros(N) if s["benchmark"] is None else s["benchmark"]
    held = x - b if s["active_risk"] else x
    out = s["alpha"] @ x - s["risk_aversion"] * held @ s["cov"] @ held
    if s["costs"] is not None and prev is not None:
        move = x - prev.to_numpy()
        out -= s["costs"][0] @ np.clip(move, 0, None) + s["costs"][1] @ np.clip(-move, 0, None)
    return 252.0 * float(out)


@pytest.mark.parametrize(
    "case, limit, step",
    [
        ("limits and costs", "tracking_error", 1e-4),
        ("turnover limit", "max_turnover", 1e-3),
        ("cash allowed", "max_volatility", 1e-4),
        ("budget is a ceiling", "budget", 1e-3),
        ("total risk against a benchmark", "tracking_error", 1e-4),
    ],
)
def test_shadow_prices_are_derivatives_of_the_best_utility(case, limit, step):
    kwargs = CASES[case]
    price = _solve(**kwargs)[0].attribution().shadow_prices[limit]
    base = kwargs.get(limit, 1.0)
    up, down = (_best_utility(**{**kwargs, limit: base + sign * step}) for sign in (1, -1))
    assert price == pytest.approx((up - down) / (2 * step), rel=0.03)


def test_the_shadow_price_of_a_target_is_the_gain_from_moving_it():
    """A bound with equal sides has two multipliers of which only the difference is known."""
    kwargs = dict(benchmark=CAP, fully_invested=True, max_weight=0.1, risk_aversion=3.0)
    for name, limit in (("factor:f1", lambda v: dict(factor_bounds={"f1": v})), ("group:g0", lambda v: dict(groups=GROUPS, group_bounds={"g0": v}))):
        price = _solve(**kwargs, **limit(0.0))[0].attribution().shadow_prices[name]
        up, down = (_best_utility(**kwargs, **limit(sign * 1e-3)) for sign in (1, -1))
        assert price == pytest.approx(abs(up - down) / 2e-3, rel=0.03)


def test_the_shadow_price_of_effective_holdings_is_per_name():
    kwargs = CASES["effective holdings"]
    price = _solve(**kwargs)[0].attribution().shadow_prices["min_effective_holdings"]
    fewer, more = (_best_utility(**{**kwargs, "min_effective_holdings": n}) for n in (19.5, 20.5))
    assert price == pytest.approx(fewer - more, rel=0.03)
    kwargs = dict(min_weight=-0.05, max_weight=0.3, dollar_neutral=True, risk_aversion=1.0, min_effective_holdings=25)     # with shorts
    price = _solve(**kwargs)[0].attribution().shadow_prices["min_effective_holdings"]
    fewer, more = (_best_utility(**{**kwargs, "min_effective_holdings": n}) for n in (24.5, 25.5))
    assert price == pytest.approx(fewer - more, rel=0.03)


@pytest.mark.parametrize("net_zero", [False, True])
def test_doubt_about_the_forecasts_that_leaves_the_benchmark(net_zero):
    """The robust term has a kink at the benchmark, where its pull is what the forecasts leave over."""
    opt, w = _solve(
        score=0.3 * SCORE, benchmark=CAP, fully_invested=True, max_weight=0.3, risk_aversion=3.0, alpha_uncertainty=10.0, net_zero_uncertainty=net_zero
    )
    np.testing.assert_allclose(w, CAP / CAP.sum(), atol=1e-6)
    a = opt.attribution()
    assert a.residual < 1e-5 and a.parts["alpha"].abs().sum() > 0.1
    np.testing.assert_allclose(a.parts["alpha_uncertainty"], -a.parts["alpha"], atol=1e-4)
    assert np.isnan(a.transfer_coefficient) and a.summary["risk_share"].isna().all()       # there is no active risk to share out


@pytest.mark.parametrize("net_zero", [False, True])
@pytest.mark.parametrize("cost", [2e-5, 1e-4])
def test_doubt_at_the_benchmark_and_trading_costs_are_not_counted_twice(cost, net_zero):
    kwargs = dict(alpha_uncertainty=5.0, net_zero_uncertainty=net_zero, buy_cost=cost, sell_cost=cost, risk_aversion=3.0)
    opt, w = _solve(score=0.3 * SCORE, benchmark=CAP, fully_invested=True, max_weight=0.3, **kwargs)
    np.testing.assert_allclose(w, CAP / CAP.sum(), atol=1e-5)                               # trades were needed to get there
    a = opt.attribution()
    assert a.residual < 1e-6 and a.parts["costs"].abs().sum() > 1e-3
    np.testing.assert_allclose(a.parts.sum(axis=1), a.weights - a.reference, atol=1e-6)
    # nothing is held and nothing is traded: both kinks at the same point
    for doubt in (0.1, 0.3):
        kwargs.update(alpha_uncertainty=doubt, buy_cost=2e-4, sell_cost=4e-4, risk_aversion=1.0)
        opt, w = _solve(score=0.3 * SCORE, prev=0.0 * PREV, dollar_neutral=True, min_weight=-0.05, max_weight=0.05, **kwargs)
        assert w.abs().max() < 1e-6 and opt.attribution().residual < 1e-6


def test_equal_bounds_do_not_show_two_offsetting_parts():
    """Where the smallest and the largest weight are one, the solver gives both a multiplier and only the difference counts."""
    opt, w = _solve(benchmark=CAP, fully_invested=True, max_weight=0.1, max_names=10, min_position=0.1, risk_aversion=3.0)
    np.testing.assert_allclose(w[w > 0], 0.1, atol=1e-9)
    summary = opt.attribution().summary["expected_return"]
    assert opt.attribution().residual < 2e-4
    assert abs(summary.get("min_position", 0.0)) < 0.2 and abs(summary["max_weight"]) < 0.6     # 1.6 and 1.8 when each is booked alone
    kwargs = dict(benchmark=CAP, fully_invested=True, max_weight=0.1, risk_aversion=3.0)
    locked, free = _solve(asset_bounds={NAMES[1]: (0.05, 0.05)}, **kwargs)[0], _solve(**kwargs)[0]
    assert min(float(np.asarray(y)[1]) for y in locked._solution["bound_duals"]) > 0.01
    a, b = locked.attribution().summary["size"], free.attribution().summary["size"]
    assert abs(a["min_weight"] - b["min_weight"]) + abs(a["max_weight"] - b["max_weight"]) < 0.2


def test_a_used_optimizer_can_be_saved():
    kwargs = {**CASES["limits and costs"], "max_active_weight": 0.03, "min_effective_holdings": 15}
    opt, w = _solve(**kwargs)
    again = pickle.loads(pickle.dumps(opt))
    pd.testing.assert_series_equal(again.transform(SCORE, PREV), w)
    pd.testing.assert_frame_equal(pickle.loads(pickle.dumps(opt)).attribution().parts, opt.attribution().parts)


def test_implied_alpha_makes_the_portfolio_optimal_without_limits():
    opt, w = _solve(**CASES["limits and costs"])
    a = opt.attribution()
    free = ConstrainedMeanVarianceOptimizer(
        risk_model=RISK, benchmark=CAP, fully_invested=True, min_weight=-10.0, max_weight=10.0, risk_aversion=a.risk_aversion
    )
    np.testing.assert_allclose(free.fit(WINDOW).transform(a.implied_alpha), w, atol=1e-5)


def test_realized_returns_split_the_same_way():
    opt, w = _solve(**CASES["limits and costs"])
    a = opt.attribution()
    r = pd.DataFrame(np.random.default_rng(5).normal(0, 0.02, (6, N)), pd.bdate_range("2024-02-01", periods=6), NAMES)
    r.iloc[2, 3] = np.nan
    got = a.realized(r)
    np.testing.assert_allclose(got["total"], r.fillna(0.0) @ (w - CAP / CAP.sum()), atol=1e-7)
    np.testing.assert_allclose(got.drop(columns="total").sum(axis=1), got["total"], atol=1e-6)


def test_relaxed_limits_come_with_a_warning():
    with pytest.warns(RuntimeWarning, match="cannot all hold"):
        opt, _ = _solve(prev=PREV[::-1].set_axis(NAMES), benchmark=CAP, fully_invested=True, tracking_error=0.005, max_turnover=0.05)
    with pytest.warns(RuntimeWarning, match="were relaxed"):
        opt.attribution()


def test_copies_and_calls_out_of_order():
    opt = ConstrainedMeanVarianceOptimizer(risk_model=RISK, benchmark=CAP, fully_invested=True, ic=0.02)
    with pytest.raises(RuntimeError, match="transform before"):
        opt.attribution()
    opt.fit(WINDOW).transform(SCORE)
    assert opt.attribution().residual < 1e-6
    with pytest.raises(RuntimeError, match="transform before"):
        copy.deepcopy(opt).attribution()


def test_the_aim_of_garleanu_pedersen_can_be_split_too():
    opt, w = _solve(cls=GarleanuPedersenOptimizer, benchmark=CAP, max_weight=0.1)
    a = opt.attribution()
    assert a.residual < 1e-5
    np.testing.assert_allclose(a.weights, opt.aim_weights_, atol=1e-7)
