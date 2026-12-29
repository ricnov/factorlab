"""
Tests of ConstrainedMeanVarianceOptimizer: factor-form risk from a FactorRiskModel, benchmark,
tracking-error, factor, group and turnover limits, the relaxation of conflicting limits, and the
run inside BacktestEngine.
"""

import copy
import json
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factorlab.backtesting.engine import BacktestEngine
from factorlab.core.base_transform import BaseTransform
from factorlab.portfolio.optimization import ConstrainedMeanVarianceOptimizer, MeanVarianceOptimizer, PortfolioOptimizer
from factorlab.research import describe_backtest
from factorlab.risk import FactorRiskModel, simulate_factor_panel
from factorlab.strategy.strategy import Strategy

SEED = 23
STYLES = ["style0", "style1", "style2"]
MODEL = dict(style_factors=STYLES, industry_col="industry", weight_col="mkt_cap")
TOL = 1e-6


class PassThrough(BaseTransform):
    is_stateful = False

    def __init__(self):
        super().__init__(name="PassThrough")

    def fit(self, X, y=None):
        self._is_fitted = True
        return self

    def transform(self, X):
        return X


@pytest.fixture(scope="module")
def s():
    panel, truth = simulate_factor_panel(n_dates=300, n_assets=80, n_industries=4, n_styles=3, seed=SEED, ic=0.05)
    model = FactorRiskModel(**MODEL).fit(panel)
    wide = panel["ret"].unstack()
    # benchmark weights by date, proportional to the square root of capitalization (no name above a few percent)
    bench = np.sqrt(panel["mkt_cap"].unstack())
    bench = bench.div(bench.sum(axis=1), axis=0)
    date = wide.index[250]
    return SimpleNamespace(
        panel=panel,
        model=model,
        wide=wide,
        bench_by_date=bench,
        date=date,
        window=wide.loc[:date].iloc[-5:],
        bench=bench.loc[date],
        score=panel["signal"].unstack().loc[date],
        alpha=0.001 * panel["signal"].unstack().loc[date],
        cov=model.covariance(date),
        expo=model.exposures(date),
        groups=truth["industry"],
    )


def _solve(s, signals="alpha", prev=None, window=None, **kwargs):
    opt = ConstrainedMeanVarianceOptimizer(**kwargs)
    signals = s.alpha if isinstance(signals, str) else signals
    weights = opt.fit(s.window if window is None else window).transform(signals, prev)
    return opt, weights


def _vol(x, cov):
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(x @ np.asarray(cov, dtype=float) @ x * 252))


def _turnover(a, b):
    return float(0.5 * (a - b).abs().sum())


ACTIVE = dict(tracking_error=0.03, fully_invested=True, max_weight=0.10, risk_aversion=0.1)


# ---------------------------------------------------------------------------------------------------
# The optimization itself
# ---------------------------------------------------------------------------------------------------
def test_without_extra_constraints_it_is_the_plain_mean_variance_optimizer(s):
    window = s.wide.loc[: s.date].iloc[-200:]
    held = pd.Series(1.0 / 80, index=window.columns)
    base = dict(risk_aversion=2.0, max_weight=0.1, fully_invested=True, risk_estimator="ledoit_wolf")
    cases = [
        ({}, None),
        ({"turnover_penalty": 0.0005}, held),
        ({"fully_invested": False, "risk_aversion": 20.0}, None),
        ({"dollar_neutral": True, "min_weight": -0.1, "fully_invested": False}, None),
    ]
    for extra, current in cases:
        kw = {**base, **extra}
        plain = MeanVarianceOptimizer(**kw).fit(window).transform(s.alpha, current)
        ours = ConstrainedMeanVarianceOptimizer(**kw).fit(window).transform(s.alpha, current)
        assert ours.index.equals(plain.index)
        assert np.allclose(ours, plain, atol=2e-5), extra


def test_factor_form_risk_gives_the_closed_form_minimum_variance_portfolio(s):
    opt, w = _solve(s, signals=None, risk_model=s.model, min_weight=-1.0, max_weight=1.0, fully_invested=True)
    x = s.model.precision(s.date).to_numpy() @ np.ones(80)
    assert np.allclose(w, x / x.sum(), atol=1e-6)
    assert opt.diagnostics_["predicted_vol"] == pytest.approx(_vol(w, s.cov))
    assert opt.diagnostics_["tracking_error"] is None and opt.diagnostics_["benchmark_coverage"] is None


def test_defaults_come_from_the_risk_model(s):
    opt = ConstrainedMeanVarianceOptimizer(risk_model=s.model)
    assert opt.ann_factor == 252
    assert opt.window_size == s.model.dates_.get_loc(s.model.first_date()) + 1 == 61
    assert opt.relative is False and opt.active_risk is False
    explicit = ConstrainedMeanVarianceOptimizer(risk_model=s.model, window_size=5, ann_factor=365)
    assert explicit.window_size == 5 and explicit.ann_factor == 365
    assert ConstrainedMeanVarianceOptimizer().window_size == 360
    with_bench = ConstrainedMeanVarianceOptimizer(risk_model=s.model, benchmark=s.bench)
    assert with_bench.relative and with_bench.active_risk
    unfitted = ConstrainedMeanVarianceOptimizer(risk_model=FactorRiskModel(ann_factor=52))
    assert unfitted.window_size == 360 and unfitted.ann_factor == 52
    made = PortfolioOptimizer.create_optimizer("constrained_mean_variance", risk_model=s.model, benchmark="equal", tracking_error=0.02)
    assert isinstance(made, ConstrainedMeanVarianceOptimizer)


def test_tracking_error_and_weight_limits_hold(s):
    opt, w = _solve(s, risk_model=s.model, benchmark=s.bench, **ACTIVE)
    active = w - s.bench
    te = _vol(active, s.cov)
    assert 0.0299 < te <= 0.03 + TOL                       # with a low risk aversion the limit binds
    assert w.sum() == pytest.approx(1.0, abs=TOL) and w.min() >= 0.0 and w.max() <= 0.10 + 1e-9
    d = opt.diagnostics_
    assert d["status"] == "optimal" and d["relaxed"] == {} and d["dropped_assets"] == []
    assert d["as_of"] == s.date and d["n_assets"] == 80 and d["turnover"] is None
    assert d["tracking_error"] == pytest.approx(te) and d["predicted_vol"] == pytest.approx(_vol(w, s.cov))
    assert d["benchmark_coverage"] == pytest.approx(1.0)
    # a tighter limit gives a portfolio closer to the benchmark
    _, tight = _solve(s, risk_model=s.model, benchmark=s.bench, **{**ACTIVE, "tracking_error": 0.01})
    assert _vol(tight - s.bench, s.cov) <= 0.01 + TOL
    assert (tight - s.bench).abs().sum() < active.abs().sum()


def test_weights_lean_towards_the_signal(s):
    _, w = _solve(s, risk_model=s.model, benchmark=s.bench, **ACTIVE)
    assert np.corrcoef(w - s.bench, s.alpha)[0, 1] > 0.3
    # `ic` turns scores into expected returns (ic x volatility x score), as in MeanVarianceOptimizer
    _, scored = _solve(s, signals=s.score, ic=0.05, risk_model=s.model, benchmark=s.bench, **ACTIVE)
    assert np.corrcoef(scored - s.bench, s.score)[0, 1] > 0.3
    # without a view only active risk is left in the objective, so the portfolio is the benchmark
    _, passive = _solve(s, signals=None, risk_model=s.model, benchmark=s.bench, fully_invested=True)
    assert np.allclose(passive, s.bench, atol=1e-5)
    # missing and infinite signals count as no view
    holes = s.alpha.copy()
    holes.iloc[:3] = [np.nan, np.inf, -np.inf]
    _, w_holes = _solve(s, signals=holes, risk_model=s.model, benchmark=s.bench, **ACTIVE)
    assert np.isfinite(w_holes).all() and w_holes.sum() == pytest.approx(1.0, abs=TOL)


def test_factor_and_group_bounds_hold_relative_to_the_benchmark(s):
    opt, w = _solve(
        s, risk_model=s.model, benchmark=s.bench, **{**ACTIVE, "tracking_error": 0.04},
        factor_bounds={"style0": 0.0, "style1": (-0.05, 0.05), "style2": (0.1, None)},
        groups=s.groups, group_bounds={"*": (-0.01, 0.01), "IND00": (0.02, 0.03)},
    )
    active = w - s.bench
    exposure = s.expo.T @ active
    assert abs(exposure["style0"]) <= TOL
    assert -0.05 - TOL <= exposure["style1"] <= 0.05 + TOL
    assert exposure["style2"] >= 0.1 - TOL
    by_group = active.groupby(s.groups).sum()
    assert 0.02 - TOL <= by_group["IND00"] <= 0.03 + TOL
    assert by_group.drop("IND00").abs().max() <= 0.01 + TOL
    d = opt.diagnostics_
    assert d["status"] == "optimal"
    assert np.allclose(d["factor_exposures"], exposure[["style0", "style1", "style2"]], atol=1e-9)
    assert np.allclose(d["group_weights"], by_group[d["group_weights"].index], atol=1e-9)
    # the portfolio without these limits breaks some of them, so they were doing something
    _, free = _solve(s, risk_model=s.model, benchmark=s.bench, **{**ACTIVE, "tracking_error": 0.04})
    free_exposure = s.expo.T @ (free - s.bench)
    free_groups = (free - s.bench).groupby(s.groups).sum()
    assert any([
        abs(free_exposure["style0"]) > 1e-4,
        abs(free_exposure["style1"]) > 0.05,
        free_exposure["style2"] < 0.1,
        not 0.02 <= free_groups["IND00"] <= 0.03,
        free_groups.drop("IND00").abs().max() > 0.01,
    ])
    assert (w - free).abs().sum() > 0.01


def test_bounds_on_absolute_exposures_and_group_weights(s):
    opt, w = _solve(
        s, risk_model=s.model, benchmark=s.bench, relative=False, fully_invested=True, max_weight=0.10, risk_aversion=0.1,
        factor_bounds={"style1": (0.2, 0.4)}, groups=s.groups, group_bounds={"IND01": (None, 0.10), "IND02": 0.30},
    )
    by_group = w.groupby(s.groups).sum()
    assert by_group["IND01"] <= 0.10 + TOL and by_group["IND02"] == pytest.approx(0.30, abs=TOL)
    assert 0.2 - TOL <= float(s.expo["style1"] @ w) <= 0.4 + TOL
    assert opt.diagnostics_["status"] == "optimal"
    assert opt.diagnostics_["group_weights"]["IND02"] == pytest.approx(0.30, abs=TOL)
    assert opt.diagnostics_["factor_exposures"]["style1"] == pytest.approx(float(s.expo["style1"] @ w), abs=1e-9)


def test_long_short_portfolio_neutral_to_market_styles_and_industries(s):
    opt, w = _solve(
        s, risk_model=s.model, dollar_neutral=True, min_weight=-0.05, max_weight=0.05, risk_aversion=0.1, max_volatility=0.04,
        factor_bounds={"market": 0.0, "style0": 0.0, "style1": 0.0, "style2": 0.0}, groups=s.groups, group_bounds={"*": 0.0},
    )
    assert abs(w.sum()) <= TOL and w.abs().sum() <= 1.0 + TOL
    assert w.min() >= -0.05 - 1e-9 and w.max() <= 0.05 + 1e-9
    assert (s.expo[["market"] + STYLES].T @ w).abs().max() <= TOL
    assert w.groupby(s.groups).sum().abs().max() <= TOL
    assert 0.03 < _vol(w, s.cov) <= 0.04 + TOL
    # everything that is left is specific risk
    parts = s.model.decompose(w, s.date)
    assert parts["specific_share"] > 0.999
    assert opt.diagnostics_["status"] == "optimal"


def test_max_active_weight_and_equal_weight_benchmark(s):
    opt, w = _solve(s, risk_model=s.model, benchmark="equal", max_active_weight=0.005, fully_invested=True, risk_aversion=0.1)
    assert (w - 1.0 / 80).abs().max() <= 0.005 + TOL
    assert opt.diagnostics_["benchmark_coverage"] == pytest.approx(1.0)
    # a benchmark with names that are not optimized is rescaled to the names that are
    wider = pd.concat([0.8 * s.bench, pd.Series({"NOT_OPTIMIZED": 0.2})])
    opt, w_wider = _solve(s, risk_model=s.model, benchmark=wider, **ACTIVE)
    _, w_plain = _solve(s, risk_model=s.model, benchmark=s.bench, **ACTIVE)
    assert opt.diagnostics_["benchmark_coverage"] == pytest.approx(0.8)
    assert np.allclose(w_wider, w_plain, atol=1e-5)
    with pytest.raises(ValueError, match="benchmark has no weight on the optimized assets"):
        _solve(s, risk_model=s.model, benchmark=pd.Series({"NOT_OPTIMIZED": 1.0}), **ACTIVE)


def test_turnover_cap_and_penalty(s):
    kw = dict(risk_model=s.model, benchmark=s.bench, **ACTIVE)
    _, held = _solve(s, **kw)
    flipped = -s.alpha
    free_opt, free = _solve(s, signals=flipped, prev=held, **kw)
    assert _turnover(free, held) > 0.2
    assert free_opt.diagnostics_["turnover"] == pytest.approx(_turnover(free, held))
    capped_opt, capped = _solve(s, signals=flipped, prev=held, max_turnover=0.05, **kw)
    assert _turnover(capped, held) <= 0.05 + TOL
    assert capped_opt.diagnostics_["status"] == "optimal" and _vol(capped - s.bench, s.cov) <= 0.03 + TOL
    _, penalized = _solve(s, signals=flipped, prev=held, turnover_penalty=0.002, **kw)
    assert _turnover(penalized, held) < 0.5 * _turnover(free, held)
    # the cap does not hold back a portfolio that is still empty
    first_opt, first = _solve(s, prev=pd.Series(0.0, index=held.index), max_turnover=0.05, **kw)
    assert np.allclose(first, held, atol=1e-5) and first_opt.diagnostics_["turnover"] is None


def test_sample_covariance_path_supports_the_same_limits(s):
    window = s.wide.loc[: s.date].iloc[-200:]
    opt, w = _solve(
        s, window=window, benchmark=s.bench, ann_factor=252, risk_estimator="ledoit_wolf", **ACTIVE,
        factor_exposures=s.expo[["style0"]], factor_bounds={"style0": (0.1, None)},
        groups=s.groups, group_bounds={"*": (-0.02, 0.02)},
    )
    cov = opt.estimators["cov_matrix"]
    active = w - s.bench
    assert _vol(active, cov) <= 0.03 + TOL
    assert float(s.expo["style0"] @ active) >= 0.1 - TOL
    assert active.groupby(s.groups).sum().abs().max() <= 0.02 + TOL
    assert opt.diagnostics_["as_of"] == s.date and opt.diagnostics_["status"] == "optimal"
    with pytest.raises(ValueError, match="needs factor_exposures or a risk_model"):
        ConstrainedMeanVarianceOptimizer(factor_bounds={"style0": 0.0})


# ---------------------------------------------------------------------------------------------------
# Conflicting limits, missing coverage
# ---------------------------------------------------------------------------------------------------
def test_conflicting_limits_are_relaxed_as_little_as_possible_or_raise(s):
    # weights capped at half the weight of the largest benchmark name cannot follow the benchmark: the
    # tracking error has a floor above the limit
    cap = 0.5 * float(s.bench.max())
    kw = dict(risk_model=s.model, benchmark=s.bench, tracking_error=0.0005, fully_invested=True, max_weight=cap, risk_aversion=0.1)
    with pytest.warns(RuntimeWarning, match="exceeded tracking_error by"):
        opt, w = _solve(s, **kw)
    d = opt.diagnostics_
    assert d["status"] == "relaxed" and list(d["relaxed"]) == ["tracking_error"]
    assert d["tracking_error"] == pytest.approx(0.0005 + d["relaxed"]["tracking_error"], rel=1e-3)
    assert w.max() <= cap + 1e-9 and w.sum() == pytest.approx(1.0, abs=TOL)      # weight bounds and budget are never relaxed
    _, closest = _solve(s, signals=None, **{**kw, "tracking_error": None})
    assert d["tracking_error"] == pytest.approx(_vol(closest - s.bench, s.cov), rel=5e-3)
    with pytest.raises(ValueError, match="cannot all be satisfied"):
        _solve(s, on_infeasible="raise", **kw)

    # two limits in conflict: the one that needs the smaller relative breach gives way, the other holds
    far = pd.Series(1.0 / 80, index=s.bench.index)
    with pytest.warns(RuntimeWarning, match="exceeded tracking_error by"):
        opt, w = _solve(s, prev=far, risk_model=s.model, benchmark=s.bench, tracking_error=0.005, max_turnover=0.01,
                        fully_invested=True, risk_aversion=0.1)
    assert list(opt.diagnostics_["relaxed"]) == ["tracking_error"]
    assert _turnover(w, far) <= 0.01 + TOL


def test_assets_without_a_forecast_are_left_out_with_a_warning(s):
    window = s.window.copy()
    window["NEW_LISTING"] = 0.0
    with pytest.warns(RuntimeWarning, match="no covariance forecast"):
        opt, w = _solve(s, window=window, risk_model=s.model, benchmark=s.bench, **ACTIVE)
    assert "NEW_LISTING" not in w.index and len(w) == 80
    assert opt.diagnostics_["dropped_assets"] == ["NEW_LISTING"]
    _, reference = _solve(s, risk_model=s.model, benchmark=s.bench, **ACTIVE)
    assert np.allclose(w, reference, atol=1e-6)
    unknown = pd.DataFrame({"X": [0.0, 0.0], "Y": [0.0, 0.0]}, index=s.window.index[-2:])
    with pytest.raises(ValueError, match="covers none of the assets"):
        ConstrainedMeanVarianceOptimizer(risk_model=s.model).fit(unknown)
    with pytest.raises(ValueError, match="has no forecast as of .* Start the backtest later"):
        ConstrainedMeanVarianceOptimizer(risk_model=s.model).fit(s.wide.iloc[10:15])


# ---------------------------------------------------------------------------------------------------
# Point-in-time behaviour
# ---------------------------------------------------------------------------------------------------
def test_time_varying_inputs_are_read_as_of_the_rebalance_date(s):
    dates = s.wide.index
    equal = pd.Series(1.0 / 80, index=s.bench.index)
    kw = dict(risk_model=s.model, **{**ACTIVE, "tracking_error": 0.02})
    _, static = _solve(s, benchmark=s.bench, **kw)
    # the benchmark changes on the bar after the rebalance date: the optimizer must still use the old one
    by_date = pd.DataFrame([s.bench, equal], index=[dates[240], dates[251]])
    for moving in (by_date, by_date.stack()):
        _, w = _solve(s, benchmark=moving, **kw)
        assert np.allclose(w, static, atol=1e-6)
    _, later = _solve(s, window=s.wide.loc[: dates[251]].iloc[-5:], benchmark=by_date, **kw)
    assert _vol(later - equal, s.model.covariance(dates[251])) <= 0.02 + TOL
    with pytest.raises(ValueError, match="no benchmark weights on or before"):
        _solve(s, window=s.wide.loc[: dates[200]].iloc[-5:], benchmark=by_date, **kw)

    # groups and exposures given per (date, asset)
    raw = s.panel[["style0"]]
    opt, w = _solve(s, benchmark=s.bench, groups=s.panel["industry"], group_bounds={"*": (-0.01, 0.01)},
                    factor_exposures=raw, factor_bounds={"style0": (-0.2, 0.2)}, **kw)
    active = w - s.bench
    assert active.groupby(s.groups).sum().abs().max() <= 0.01 + TOL
    today = raw.xs(s.date, level=0)["style0"].reindex(active.index)
    assert abs(float(active @ today)) <= 0.2 + TOL
    assert opt.diagnostics_["factor_exposures"]["style0"] == pytest.approx(float(active @ today), abs=1e-9)


def test_weights_do_not_depend_on_data_after_the_rebalance_date(s):
    past = s.panel[s.panel.index.get_level_values(0) <= s.date]
    kw = dict(benchmark=s.bench, factor_bounds={"style0": 0.0}, **ACTIVE)
    _, with_future = _solve(s, risk_model=s.model, **kw)
    _, without = _solve(s, risk_model=FactorRiskModel(**MODEL).fit(past), **kw)
    assert np.allclose(with_future, without, atol=1e-6)


# ---------------------------------------------------------------------------------------------------
# Inside the backtest engine
# ---------------------------------------------------------------------------------------------------
def test_backtest_respects_the_limits_at_every_rebalance(s):
    bench = s.bench_by_date
    opt = ConstrainedMeanVarianceOptimizer(
        risk_model=s.model, benchmark=bench, ic=0.05, max_turnover=0.3, groups=s.panel["industry"],
        group_bounds={"*": (-0.02, 0.02)}, factor_bounds={"style0": (-0.1, 0.1)}, **ACTIVE,
    )
    strategy = Strategy(name="active", data_pipeline=PassThrough(), optimizer=opt, rebal_freq=10)
    engine = BacktestEngine(strategy, s.panel, verbose=False, ann_factor=252)
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # no optimizer warning, no relaxed limit
        res = engine.run_backtest()
    assert len(res["rebalance_failures"]) == 0 and len(res["optimizer_warnings"]) == 0
    dates = s.wide.index
    assert res["returns"].index[0] == dates[61]                 # the first bar after the model's first covariance
    rebalances = res["turnover"].index[res["turnover"] > 0.0]
    assert len(rebalances) == 24
    for k, day in enumerate(rebalances):
        decided = dates[dates.get_loc(day) - 1]                 # the trade at `day` is decided on the bar before
        target = res["target_weights"].loc[day]
        active = target - bench.loc[decided]
        assert target.sum() == pytest.approx(1.0, abs=1e-5) and target.min() >= 0.0 and target.max() <= 0.10 + 1e-8
        assert _vol(active, s.model.covariance(decided)) <= 0.03 + 1e-5
        assert active.groupby(s.groups).sum().abs().max() <= 0.02 + 1e-5
        assert abs(float(s.model.exposures(decided)["style0"] @ active)) <= 0.1 + 1e-5
        if k > 0:
            assert res["turnover"].loc[day] <= 2 * 0.3 + 1e-5   # the engine reports two-way turnover
    # realised tracking error is near the limit (weights drift between rebalances)
    held = (bench.shift(1) * s.wide).sum(axis=1).reindex(res["returns"].index)
    realised = float((res["returns"] - held).std() * np.sqrt(252))
    assert 0.015 < realised < 0.05


def test_clones_share_the_risk_model_and_trial_fingerprints_stay_small(s):
    opt, w = _solve(s, risk_model=s.model, benchmark=s.bench, groups=s.groups, group_bounds={"*": (-0.05, 0.05)}, **ACTIVE)
    clone = copy.deepcopy(opt)                                   # what run_cpcv does for every path
    assert clone.risk_model is s.model and clone.benchmark is opt.benchmark and clone.groups is opt.groups
    assert clone.estimators is not opt.estimators and clone.diagnostics_ is not opt.diagnostics_
    assert clone.group_bounds == opt.group_bounds and clone.group_bounds is not opt.group_bounds
    assert np.allclose(clone.fit(s.window).transform(s.alpha, None), w, atol=1e-8)

    engine = BacktestEngine(Strategy(name="x", data_pipeline=PassThrough(), optimizer=opt, rebal_freq=21), s.panel,
                            verbose=False, ann_factor=252)
    described = describe_backtest(engine)["optimizer"]
    assert described["class"] == "ConstrainedMeanVarianceOptimizer"
    assert described["risk_model"]["class"] == "FactorRiskModel" and described["risk_model"]["style_factors"] == STYLES
    assert described["benchmark"] == "<Series>" and described["tracking_error"] == 0.03
    assert "diagnostics_" not in described and len(json.dumps(described)) < 4000
    other = ConstrainedMeanVarianceOptimizer(risk_model=FactorRiskModel(vol_half_life=42.0, **MODEL), benchmark=s.bench, **ACTIVE)
    engine.config.optimizer = other
    assert describe_backtest(engine)["optimizer"]["risk_model"]["vol_half_life"] == 42.0


def test_argument_validation(s):
    CMV = ConstrainedMeanVarianceOptimizer
    with pytest.raises(ValueError, match="need a benchmark"):
        CMV(tracking_error=0.03)
    with pytest.raises(ValueError, match="need a benchmark"):
        CMV(max_active_weight=0.01)
    with pytest.raises(ValueError, match="need a benchmark"):
        CMV(relative=True)
    with pytest.raises(ValueError, match="must be > 0"):
        CMV(benchmark="equal", tracking_error=0.0)
    with pytest.raises(ValueError, match="'equal'"):
        CMV(benchmark="cap")
    with pytest.raises(ValueError, match="needs groups"):
        CMV(group_bounds={"*": 0.1})
    with pytest.raises(TypeError, match="factor_structure"):
        CMV(risk_model=object())
    with pytest.raises(ValueError, match="on_infeasible"):
        CMV(on_infeasible="ignore")
    with pytest.raises(ValueError, match="low .* is above high"):
        CMV(risk_model=s.model, factor_bounds={"style0": (0.2, 0.1)})
    with pytest.raises(ValueError, match="pair"):
        CMV(risk_model=s.model, factor_bounds={"style0": "a"})
    with pytest.raises(ValueError, match="unknown factor"):
        CMV(risk_model=s.model, factor_bounds={"nope": 0.0}).fit(s.window).transform(s.alpha, None)
    with pytest.raises(TypeError, match="must be a pandas Series or DataFrame"):
        CMV(risk_model=s.model, groups={"A0000": "x"}, group_bounds={"x": 0.1}).fit(s.window).transform(s.alpha, None)
    with pytest.raises(RuntimeError, match="fitted"):
        CMV(risk_model=s.model).transform(s.alpha, None)
    with pytest.raises(ValueError, match="alpha_uncertainty"):
        CMV(risk_model=s.model, alpha_uncertainty=-0.1)


def test_ceria_stubbs_net_zero_alpha_uncertainty_socp_and_empirical_sleeve_decays():
    from factorlab.portfolio.optimization import GarleanuPedersenOptimizer

    dates = pd.bdate_range("2024-01-02", periods=160)
    assets = ["CERTAIN_WIN", "NOISY_WIN", "LOSE_1", "LOSE_2"]
    rng = np.random.default_rng(7)
    # Identical diagonal covariance across all 4 assets so any weight difference between CERTAIN_WIN and NOISY_WIN
    # comes purely from epistemic alpha_se inside the Ceria-Stubbs net-zero ellipsoidal SOCP cone.
    rets = pd.DataFrame(rng.normal(0.0, 0.012, size=(len(dates), 4)), index=dates, columns=assets)
    # Override sample covariance symmetry by constructing orthogonal zero-corr equal-vol columns on window
    q_orth, _ = np.linalg.qr(rng.normal(size=(len(dates), 4)))
    rets = pd.DataFrame(q_orth * (0.012 * np.sqrt(len(dates))), index=dates, columns=assets)

    mu = pd.Series({"CERTAIN_WIN": 0.0010, "NOISY_WIN": 0.0010, "LOSE_1": -0.0005, "LOSE_2": -0.0005})
    alpha_se = pd.Series({"CERTAIN_WIN": 0.0001, "NOISY_WIN": 0.0009, "LOSE_1": 0.0003, "LOSE_2": 0.0003})
    bench = pd.Series(0.25, index=assets)

    opt_nom = ConstrainedMeanVarianceOptimizer(
        risk_aversion=2.0,
        benchmark=bench,
        min_weight=0.0,
        max_weight=0.60,
        fully_invested=True,
        ic=None,
        alpha_uncertainty=0.0,
    ).fit(rets)
    w_nom = opt_nom.transform(mu, None)
    assert w_nom["CERTAIN_WIN"] == pytest.approx(w_nom["NOISY_WIN"], abs=1e-5)

    kappa = 1.25
    opt_rob = ConstrainedMeanVarianceOptimizer(
        risk_aversion=2.0,
        benchmark=bench,
        min_weight=0.0,
        max_weight=0.60,
        fully_invested=True,
        ic=None,
        alpha_uncertainty=kappa,
        alpha_se=alpha_se,
        net_zero_uncertainty=True,
    ).fit(rets)
    w_rob = opt_rob.transform(mu, None)
    assert w_rob["CERTAIN_WIN"] > w_rob["NOISY_WIN"] + 0.05

    # Exact KKT Ceria-Stubbs penalty verification: kappa * ||se * (x - (se^2' x / sum(se^2)))||_2
    x_act = (w_rob - bench).to_numpy(dtype=float)
    se_v = alpha_se.reindex(assets).to_numpy(dtype=float)
    se2 = se_v * se_v
    expected_pen = kappa * float(np.linalg.norm(se_v * (x_act - float((se2 @ x_act) / se2.sum())), ord=2))
    assert opt_rob.diagnostics_["alpha_uncertainty_penalty"] == pytest.approx(expected_pen, rel=1e-6, abs=1e-9)

    # Zero-alpha solve sits at benchmark -> net-zero active penalty is identically 0.0
    w_bench = opt_rob.transform(pd.Series(0.0, index=assets), None)
    assert np.allclose(w_bench.to_numpy(), bench.to_numpy(), atol=1e-5)
    assert opt_rob.diagnostics_["alpha_uncertainty_penalty"] == pytest.approx(0.0, abs=1e-8)

    # GarleanuPedersenOptimizer inherits Ceria-Stubbs SOCP on its aim portfolio AND estimates causal AR(1) sleeve decays
    idx_mi = pd.MultiIndex.from_product([dates, [f"A{i}" for i in range(12)]], names=["date", "ticker"])
    ar_fast = np.zeros((len(dates), 12))
    ar_slow = np.zeros((len(dates), 12))
    for t in range(1, len(dates)):
        ar_fast[t] = 0.55 * ar_fast[t - 1] + rng.normal(0.0, 1.0, 12)
        ar_slow[t] = 0.97 * ar_slow[t - 1] + rng.normal(0.0, 0.25, 12)
    sleeve_df = pd.DataFrame({"fast": ar_fast.ravel(), "slow": ar_slow.ravel()}, index=idx_mi)
    cut = dates[120]
    decays_cut = GarleanuPedersenOptimizer.estimate_sleeve_decays(
        sleeve_df, as_of=cut, prior_decays={"fast": 0.30, "slow": 0.05}, prior_weight=5.0
    )
    sleeve_mut = sleeve_df.copy()
    sleeve_mut.loc[idx_mi.get_level_values(0) > cut, "slow"] = rng.normal(0.0, 10.0, int((idx_mi.get_level_values(0) > cut).sum()))
    decays_mut = GarleanuPedersenOptimizer.estimate_sleeve_decays(
        sleeve_mut, as_of=cut, prior_decays={"fast": 0.30, "slow": 0.05}, prior_weight=5.0
    )
    assert decays_cut == decays_mut
    assert decays_cut["fast"] > decays_cut["slow"] + 0.15

    gp_rob = GarleanuPedersenOptimizer(
        risk_aversion=2.0,
        tcost_aversion=4.0,
        benchmark=bench,
        min_weight=0.0,
        max_weight=0.60,
        ic=None,
        alpha_uncertainty=kappa,
        alpha_se=alpha_se,
    ).fit(rets)
    w_gp = gp_rob.transform(mu, current_weights=bench)
    assert w_gp["CERTAIN_WIN"] > w_gp["NOISY_WIN"] + 0.02
    assert gp_rob.diagnostics_["alpha_uncertainty_penalty"] > 0.0



def _orthogonal_returns(assets, n_dates=160, seed=3):
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    q_orth, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(n_dates, len(assets))))
    return pd.DataFrame(q_orth * (0.012 * np.sqrt(n_dates)), index=dates, columns=assets)


@pytest.mark.parametrize("how", ["absent", "nan", "inf"])
def test_missing_alpha_se_is_the_largest_uncertainty_and_never_zero(how):
    # Three assets with the same alpha, risk and standard error must get the same weight. When the standard
    # error of one is missing it is the least known of the three: it may not get more weight than the others.
    assets = ["A", "B", "C", "D", "E", "F"]
    rets = _orthogonal_returns(assets)
    mu = pd.Series([0.0008, 0.0008, 0.0008, -0.0004, -0.0004, -0.0004], index=assets)
    se = pd.Series([0.0006, 0.0006, 0.0006, 0.0003, 0.0003, 0.0003], index=assets)
    kw = dict(risk_aversion=2.0, benchmark=pd.Series(1 / 6, index=assets), min_weight=0.0, max_weight=0.6,
              fully_invested=True, alpha_uncertainty=1.0)
    w_full = ConstrainedMeanVarianceOptimizer(alpha_se=se, **kw).fit(rets).transform(mu, None)
    assert w_full["C"] == pytest.approx(w_full["A"], abs=1e-4)

    broken = se.drop("C") if how == "absent" else se.where(se.index != "C", np.nan if how == "nan" else np.inf)
    opt = ConstrainedMeanVarianceOptimizer(alpha_se=broken, **kw).fit(rets)
    with pytest.warns(RuntimeWarning, match="alpha_se is missing for 1 of 6"):
        w = opt.transform(mu, None)
    assert w["C"] <= w["A"] + 1e-4                       # before the fix: 0.59 against 0.20
    pd.testing.assert_series_equal(w, w_full, atol=1e-4)  # here the largest known value is C's own

    # a missing value takes the LARGEST known standard error: C then loses weight to the better known A and B
    wider = se.where(se.index != "A", 0.0012).drop("C")
    with pytest.warns(RuntimeWarning, match="alpha_se is missing"):
        w_wide = ConstrainedMeanVarianceOptimizer(alpha_se=wider, **kw).fit(rets).transform(mu, None)
    assert w_wide["C"] == pytest.approx(w_wide["A"], abs=1e-4) and w_wide["B"] > w_wide["C"] + 0.02


def test_alpha_se_that_matches_no_asset_is_an_error_not_a_silent_switch_off():
    assets = ["A", "B", "C", "D"]
    rets = _orthogonal_returns(assets)
    mu = pd.Series([0.0008, 0.0008, -0.0004, -0.0004], index=assets)
    kw = dict(risk_aversion=2.0, min_weight=0.0, max_weight=0.6, fully_invested=True, alpha_uncertainty=1.0)
    other_labels = pd.Series(0.0005, index=[a.lower() for a in assets])
    for bad in (other_labels, pd.Series(dtype=float), {}):
        with pytest.raises(ValueError, match="alpha_se has no finite value"):
            ConstrainedMeanVarianceOptimizer(alpha_se=bad, **kw).fit(rets).transform(mu, None)
    with pytest.raises(ValueError, match="alpha_se must be >= 0"):
        ConstrainedMeanVarianceOptimizer(alpha_se=-pd.Series(0.0005, index=assets), **kw).fit(rets).transform(mu, None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                    # complete inputs: no warning, scalar or by asset
        ConstrainedMeanVarianceOptimizer(alpha_se=0.0005, **kw).fit(rets).transform(mu, None)
        ConstrainedMeanVarianceOptimizer(alpha_se=pd.Series(0.0005, index=assets), **kw).fit(rets).transform(mu, None)


@pytest.mark.parametrize("gp", [False, True])
def test_asset_bounds_keep_the_budget_when_the_weights_are_rescaled(gp):
    from factorlab.portfolio.optimization import GarleanuPedersenOptimizer

    rng = np.random.default_rng(4)
    dates = pd.bdate_range("2023-01-02", periods=300)
    assets = [f"A{i}" for i in range(10)]
    load = rng.normal(size=(10, 2)) * 0.008
    rets = pd.DataFrame(rng.normal(size=(300, 2)) @ load.T + rng.normal(size=(300, 10)) * 0.01, index=dates, columns=assets)
    mu = pd.Series(rng.normal(size=10) * 5e-4, index=assets)
    cls = GarleanuPedersenOptimizer if gp else ConstrainedMeanVarianceOptimizer
    # a high risk aversion without the budget constraint leaves most in cash; normalize_weights scales it up
    kw = dict(fully_invested=False, max_weight=0.4, normalize_weights=True, risk_aversion=200.0)
    w = cls(asset_bounds={"A0": (None, 0.05)}, **kw).fit(rets).transform(mu, None)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)        # before the fix: 0.96 (0.93 for Garleanu-Pedersen)
    assert w["A0"] <= 0.05 + 1e-9 and w.max() <= 0.4 + 1e-9 and w.min() >= -1e-12
    if not gp:
        w_plain = ConstrainedMeanVarianceOptimizer(**kw).fit(rets).transform(mu, None)
        assert w_plain["A0"] < 0.05                       # the cap does not bind here: same portfolio as without it
        pd.testing.assert_series_equal(w, w_plain, atol=1e-6)
    # caps that cannot hold the budget are respected, the rest stays in cash
    tight = cls(asset_bounds={a: (None, 0.05) for a in assets}, **kw).fit(rets).transform(mu, None)
    assert tight.max() <= 0.05 + 1e-9 and tight.sum() <= 0.5 + 1e-9


def test_project_box_simplex_matches_its_definition():
    rng = np.random.default_rng(11)
    project = ConstrainedMeanVarianceOptimizer._project_box_simplex
    for _ in range(20):
        w = rng.normal(0.1, 0.2, size=8)
        lb, ub = np.zeros(8), rng.uniform(0.05, 0.6, size=8)
        if ub.sum() <= 1.0:
            continue
        x = project(w, 1.0, lb, ub)
        assert x.sum() == pytest.approx(1.0, abs=1e-9) and (x >= lb - 1e-12).all() and (x <= ub + 1e-12).all()
        # optimality: every coordinate strictly inside its bounds is shifted by the same amount
        inside = (x > lb + 1e-9) & (x < ub - 1e-9)
        if inside.sum() >= 2:
            assert np.ptp((x - w)[inside]) < 1e-8


def test_robust_alpha_with_raw_alphas_needs_a_standard_error():
    # With ic=None the signals are the alphas. The specific volatility that stood in for their standard error is
    # tens of times a daily alpha, so the robust option returned the benchmark without a word.
    from factorlab.portfolio.optimization import GarleanuPedersenOptimizer

    assets = [f"A{i}" for i in range(6)]
    rets = _orthogonal_returns(assets)
    kw = dict(risk_aversion=2.0, min_weight=0.0, max_weight=0.6, fully_invested=True, benchmark="equal")
    with pytest.raises(ValueError, match="needs alpha_se"):
        ConstrainedMeanVarianceOptimizer(ic=None, alpha_uncertainty=0.5, **kw)
    with pytest.raises(ValueError, match="needs alpha_se"):
        GarleanuPedersenOptimizer(ic=None, alpha_uncertainty=0.5, **kw)
    opt = ConstrainedMeanVarianceOptimizer(ic=None, alpha_uncertainty=0.5, alpha_se=0.0004, **kw).fit(rets)
    opt.alpha_se = None                                      # switched off after construction: caught at the solve
    with pytest.raises(ValueError, match="needs alpha_se"):
        opt.transform(pd.Series(np.linspace(-0.001, 0.001, 6), index=assets), None)
    # with ic the default standard error is ic times the volatility, the scale of the alphas: it stays
    scores = pd.Series(np.linspace(-1.5, 1.5, 6), index=assets)
    with_ic = ConstrainedMeanVarianceOptimizer(ic=0.05, alpha_uncertainty=0.5, **kw).fit(rets)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        weights = with_ic.transform(scores, None)
    assert float(np.abs(weights - 1.0 / 6.0).sum()) > 0.05     # it still takes positions


def test_standard_errors_in_another_unit_are_reported():
    assets = [f"A{i}" for i in range(6)]
    rets = _orthogonal_returns(assets)
    mu = pd.Series(np.linspace(-0.001, 0.001, 6), index=assets)                 # alphas in decimals
    kw = dict(risk_aversion=2.0, min_weight=0.0, max_weight=0.6, fully_invested=True, benchmark="equal", ic=None,
              alpha_uncertainty=0.5)
    in_bps = pd.Series(4.0, index=assets)                                        # 4 basis points typed as 4.0
    with pytest.warns(RuntimeWarning, match="times the median absolute alpha"):
        collapsed = ConstrainedMeanVarianceOptimizer(alpha_se=in_bps, **kw).fit(rets).transform(mu, None)
    assert float(np.abs(collapsed - 1.0 / 6.0).sum()) < 1e-4                     # the benchmark, as the warning says
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fine = ConstrainedMeanVarianceOptimizer(alpha_se=in_bps / 1e4, **kw).fit(rets).transform(mu, None)
    assert float(np.abs(fine - 1.0 / 6.0).sum()) > 0.05


def test_markowitz_plus_cov_uncertainty_market_impact_and_short_borrow():
    rng = np.random.default_rng(314)
    dates = pd.bdate_range("2024-01-02", periods=160)
    assets = ["ILLIQ", "LIQ", "SHORT_CAND", "NEUT"]
    # Factor 1 loads on ILLIQ + LIQ (multi-factor risk exposure), orthogonal to SHORT_CAND & NEUT
    f1 = rng.normal(0.0, 0.015, size=(160, 1))
    f2 = rng.normal(0.0, 0.012, size=(160, 1))
    idio = rng.normal(0.0, 0.008, size=(160, 4))
    b_true = np.array([[1.1, 0.9], [1.0, -0.8], [-0.4, -0.6], [0.0, 0.2]])
    r = np.hstack([f1, f2]) @ b_true.T + idio
    rets = pd.DataFrame(r, index=dates, columns=assets)

    # 1. Exact Markowitz++ cov_uncertainty dual: penalty equals gamma * rho * ||V_tilde' x||_1^2
    opt_no_cov = ConstrainedMeanVarianceOptimizer(
        risk_aversion=4.0, min_weight=0.0, max_weight=0.70, budget=1.0, ic=None, cov_uncertainty=0.0
    ).fit(rets)
    opt_cov = ConstrainedMeanVarianceOptimizer(
        risk_aversion=4.0, min_weight=0.0, max_weight=0.70, budget=1.0, ic=None, cov_uncertainty=0.25
    ).fit(rets)
    mu = pd.Series({"ILLIQ": 0.0007, "LIQ": 0.0006, "SHORT_CAND": 0.0001, "NEUT": 0.0002})
    w_no = opt_no_cov.transform(mu)
    w_cu = opt_cov.transform(mu)
    assert opt_cov.diagnostics_["cov_uncertainty_penalty"] > 0.0
    # Concentrating in high-beta ILLIQ+LIQ is penalized under worst-case factor-correlation breakdown
    assert float(w_cu["NEUT"]) > float(w_no["NEUT"]) + 0.01
    # And the principal-factor uncertainty penalty is strictly invariant to asset column permutation
    perm = ["NEUT", "SHORT_CAND", "LIQ", "ILLIQ"]
    w_cu_perm = (
        ConstrainedMeanVarianceOptimizer(
            risk_aversion=4.0, min_weight=0.0, max_weight=0.70, budget=1.0, ic=None, cov_uncertainty=0.25
        )
        .fit(rets[perm])
        .transform(mu.reindex(perm))
    )
    np.testing.assert_allclose(w_cu_perm.reindex(assets).to_numpy(), w_cu.to_numpy(), atol=1e-6)

    # 2. 3/2-power Almgren square-root market impact throttles large trade in ILLIQ vs LIQ, works with attribution & max_names
    prev = pd.Series(0.25, index=assets)
    mu_eq = pd.Series({"ILLIQ": 0.0008, "LIQ": 0.0008, "SHORT_CAND": 0.0001, "NEUT": 0.0001})
    imp = pd.Series({"ILLIQ": 0.040, "LIQ": 0.0005, "SHORT_CAND": 0.001, "NEUT": 0.001})
    opt_imp = ConstrainedMeanVarianceOptimizer(
        risk_aversion=2.0,
        min_weight=0.0,
        max_weight=0.80,
        budget=1.0,
        ic=None,
        holding_period=10,
        market_impact=imp,
    ).fit(rets)
    w_imp = opt_imp.transform(mu_eq, current_weights=prev)
    assert float(w_imp["LIQ"] - prev["LIQ"]) > float(w_imp["ILLIQ"] - prev["ILLIQ"]) + 0.05
    expected_imp = float((imp * (np.abs(w_imp - prev) ** 1.5)).sum())
    assert opt_imp.diagnostics_["expected_impact_cost"] == pytest.approx(expected_imp, rel=1e-5, abs=1e-9)
    attr_imp = opt_imp.attribution()
    assert attr_imp.residual < 1e-3
    assert "market_impact" in attr_imp.parts.columns

    # Works cleanly with max_names (FewNamesProblem) as well
    opt_imp_few = ConstrainedMeanVarianceOptimizer(
        risk_aversion=2.0,
        min_weight=0.0,
        max_weight=0.80,
        budget=1.0,
        ic=None,
        holding_period=10,
        market_impact=imp,
        max_names=3,
    ).fit(rets)
    w_imp_few = opt_imp_few.transform(mu_eq, current_weights=prev)
    assert int((w_imp_few > 1e-7).sum()) <= 3

    # 3. Per-bar short-borrow holding cost shrinks expensive-to-borrow short leg in dollar-neutral book
    mu_ls = pd.Series({"ILLIQ": 0.0020, "LIQ": 0.0020, "SHORT_CAND": -0.0030, "NEUT": -0.0025})
    opt_free = ConstrainedMeanVarianceOptimizer(
        risk_aversion=2.0, min_weight=-0.40, max_weight=0.40, budget=1.0, dollar_neutral=True, fully_invested=False, ic=None
    ).fit(rets)
    opt_borrow = ConstrainedMeanVarianceOptimizer(
        risk_aversion=2.0,
        min_weight=-0.40,
        max_weight=0.40,
        budget=1.0,
        dollar_neutral=True,
        fully_invested=False,
        ic=None,
        short_borrow_cost=pd.Series({"ILLIQ": 0.0, "LIQ": 0.0, "SHORT_CAND": 0.0025, "NEUT": 0.00001}),
    ).fit(rets)
    w_free = opt_free.transform(mu_ls)
    w_bor = opt_borrow.transform(mu_ls)
    assert float(-w_free["SHORT_CAND"]) > 0.10
    assert float(-w_bor["SHORT_CAND"]) < float(-w_free["SHORT_CAND"]) - 0.05
    assert opt_borrow.diagnostics_["expected_holding_cost"] >= 0.0

    # 4. Validation errors on negative/non-finite parameters
    with pytest.raises(ValueError, match="cov_uncertainty"):
        ConstrainedMeanVarianceOptimizer(cov_uncertainty=-0.01)
    with pytest.raises(ValueError, match="cov_uncertainty"):
        ConstrainedMeanVarianceOptimizer(cov_uncertainty=float("nan"))
    with pytest.raises(ValueError, match="market_impact"):
        ConstrainedMeanVarianceOptimizer(market_impact=-0.01).fit(rets).transform(mu, current_weights=prev)
    with pytest.raises(ValueError, match="short_borrow_cost"):
        ConstrainedMeanVarianceOptimizer(short_borrow_cost=-0.001).fit(rets).transform(mu)

