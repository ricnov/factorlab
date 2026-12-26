"""StatisticalRiskModel, AveragedRiskModel and spiked_eigenvalues on data with a known covariance."""

import numpy as np
import pandas as pd
import pytest

from factorlab.portfolio.optimization import ConstrainedMeanVarianceOptimizer
from factorlab.risk import (
    AveragedRiskModel,
    FactorRiskModel,
    StatisticalRiskModel,
    minimum_variance_test,
    simulate_factor_panel,
    spiked_eigenvalues,
)

N, T = 120, 700


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(0)
    b = np.column_stack([1.0 + 0.3 * rng.normal(size=N), rng.normal(size=(N, 2))])
    f_vol = np.array([0.010, 0.006, 0.005])
    s_vol = np.exp(rng.normal(np.log(0.015), 0.4, N))
    x = (rng.normal(size=(T, 3)) * f_vol) @ b.T + rng.normal(size=(T, N)) * s_vol
    names = [f"A{i:03d}" for i in range(N)]
    returns = pd.DataFrame(x, index=pd.bdate_range("2020-01-01", periods=T), columns=names)
    returns.iloc[: T - 150, :10] = np.nan  # ten late listings
    true = pd.DataFrame((b * f_vol ** 2) @ b.T + np.diag(s_vol ** 2), index=names, columns=names)
    return returns, true


@pytest.fixture(scope="module")
def model(market):
    return StatisticalRiskModel(n_factors=6, n_first=3, fast_half_life=252).fit(market[0])


def _off(m):
    a = m.to_numpy()
    return a[~np.eye(len(a), dtype=bool)]


def test_spiked_eigenvalues_invert_the_bias_of_simulated_eigenvalues():
    rng = np.random.default_rng(1)
    n, t, true = 300, 400, np.array([40.0, 10.0, 5.0, 3.0])
    est, said, real = [], [], []
    for _ in range(12):
        q, _ = np.linalg.qr(rng.normal(size=(n, 4)))
        x = 0.1 * (rng.normal(size=(t, n)) + (rng.normal(size=(t, 4)) * np.sqrt(true)) @ q.T)
        values, vectors = np.linalg.eigh(x.T @ x / t)
        v, a = spiked_eigenvalues(values[::-1][:4], n / t, 0.01)
        est.append(v)
        said.append(a)
        real.append((vectors[:, ::-1][:, :4] * q).sum(axis=0) ** 2)
    np.testing.assert_allclose(np.mean(est, axis=0), 0.01 * true, rtol=0.08)
    np.testing.assert_allclose(np.mean(said, axis=0), np.mean(real, axis=0), atol=0.05)


def test_spiked_eigenvalues_give_nothing_for_what_noise_produces():
    edge = 2.0 * (1.0 + np.sqrt(0.5)) ** 2
    variance, alignment = spiked_eigenvalues([0.999 * edge, 1.0001 * edge], 0.5, 2.0)
    assert variance[0] == 0.0 and alignment[0] == 0.0
    assert variance[1] == pytest.approx(2.0 * np.sqrt(0.5), rel=0.05)  # the smallest factor that can be seen
    with pytest.raises(ValueError):
        spiked_eigenvalues([1.0], 0.0)


def test_covariance_is_close_to_the_true_one(market, model):
    returns, true = market
    cov = model.covariance(returns.index[-1])
    assert list(cov.index) == list(returns.columns)  # in the order of the returns, late listings included
    core, late = returns.columns[10:], returns.columns[:10]
    for names, low, corr in ((core, 0.85, 0.93), (late, 0.75, 0.8)):
        c, k = true.loc[names, names], cov.loc[names, names]
        assert np.mean(np.diag(k) / np.diag(c)) == pytest.approx(1.0, abs=0.12)
        assert low < np.polyfit(_off(c), _off(k), 1)[0] < 1.15
        assert np.corrcoef(_off(c), _off(k))[0, 1] > corr
    assert np.linalg.eigvalsh(cov.to_numpy())[0] > 0.0


def test_structure_rebuilds_the_covariance_and_noise_factors_vanish(market, model):
    date, names = market[0].index[-1], list(market[0].columns[5:40])
    b, f, d = model.factor_structure(date, names)
    np.testing.assert_allclose(b.to_numpy() @ f.to_numpy() @ b.to_numpy().T + np.diag(d), model.covariance(date, names))
    np.testing.assert_allclose(model.exposures(date, names), b)
    np.testing.assert_allclose(model.specific_variance(date, names), d)
    np.testing.assert_allclose(model.factor_covariance(date), f)
    table = model.factor_table(date)
    assert table["share"].iloc[:3].min() > 5.0 * table["share"].iloc[3:].max()
    assert table["alignment"].iloc[0] > 0.95


def test_a_forecast_uses_no_later_return(market):
    returns, _ = market
    date = returns.index[600]
    later = returns.copy()
    later.iloc[601:] = 0.5
    kwargs = dict(n_factors=6, n_first=3)
    full = StatisticalRiskModel(**kwargs).fit(later).covariance(date)
    cut = StatisticalRiskModel(**kwargs).fit(returns.iloc[:601]).covariance(date)
    pd.testing.assert_frame_equal(full, cut)
    assert StatisticalRiskModel(**kwargs).fit(returns).first_date() == returns.index[251]  # half a window


def test_assets_outside_the_universe_do_not_make_factors(market):
    returns, true = market
    date = returns.index[-1]
    funds = returns[returns.columns[20:40]].copy()
    funds.columns = [f"F{i}" for i in range(20)]
    inside = pd.DataFrame(True, index=returns.index, columns=returns.columns)
    kwargs = dict(n_factors=6, n_first=3, fast_half_life=252)
    alone = StatisticalRiskModel(**kwargs).fit(returns, inside)
    both = StatisticalRiskModel(**kwargs).fit(pd.concat([returns, funds], axis=1), inside)
    pd.testing.assert_frame_equal(both.covariance(date, returns.columns), alone.covariance(date))
    # a copy of a stock gets the loadings of the stock, a little closer to the average
    b = both.exposures(date)
    assert np.corrcoef(b.loc[funds.columns, "pc_1"], b.loc[returns.columns[20:40], "pc_1"])[0, 1] > 0.99
    ratio = both.specific_variance(date, funds.columns).to_numpy() / both.specific_variance(date, returns.columns[20:40]).to_numpy()
    assert np.median(ratio) == pytest.approx(1.0, abs=0.05) and np.all(np.abs(ratio - 1.0) < 0.2)


@pytest.mark.parametrize("clip", [10.0, None])
def test_a_fund_outside_the_universe_gets_the_risk_of_what_it_holds(market, clip):
    returns, true = market
    full = returns.iloc[:, 10:]
    rng = np.random.default_rng(3)
    cap = np.exp(rng.normal(0.0, 1.0, full.shape[1]))
    holdings = pd.DataFrame({"all": np.ones(full.shape[1]), "cap": cap, "part": np.arange(full.shape[1]) < 30}, index=full.columns).astype(float)
    holdings /= holdings.sum()
    both = pd.concat([full, full @ holdings], axis=1)
    universe = pd.DataFrame(True, full.index, full.columns)
    model = StatisticalRiskModel(n_factors=6, n_first=3, clip=clip).fit(both, universe)
    cov = model.covariance(full.index[-1])
    for name, w in holdings.items():
        inside = cov.loc[full.columns, full.columns] @ w
        assert np.sqrt(cov.loc[name, name] / (w @ true.loc[full.columns, full.columns] @ w)) == pytest.approx(1.0, abs=0.12)
        assert cov.loc[name, full.columns] @ w / (w @ inside) == pytest.approx(1.0, abs=0.15)          # moves with its shares


def test_a_missing_date_and_too_few_moving_assets_are_refused(market, model):
    returns, _ = market
    for missing in (None, pd.NaT, np.nan):
        with pytest.raises(ValueError, match="missing"):
            model.covariance(missing)
    still = returns.iloc[:, 10:50].copy()
    still.iloc[:, :25] = 0.0                                                   # listed later, filled with zeros
    dead = StatisticalRiskModel().fit(still)
    with pytest.raises(ValueError, match="No date has 30 assets"):
        dead.first_date()
    with pytest.raises(ValueError, match="No forecast on"):
        dead.covariance(still.index[-1])
    with pytest.raises(ValueError, match="in common"):
        StatisticalRiskModel().fit(returns, pd.DataFrame(True, returns.index.tz_localize("UTC"), returns.columns))


def test_the_first_date_of_an_average_is_one_of_its_dates(market, model):
    returns, _ = market
    first = model.first_date()
    gap = StatisticalRiskModel(n_factors=6, n_first=3, fast_half_life=252, lookback=200, min_obs=100).fit(returns.drop(index=first))
    both = AveragedRiskModel([model, gap])
    assert gap.first_date() < first and first not in both.dates_
    assert both.first_date() == returns.index[returns.index.get_loc(first) + 1]
    assert both.covariance(both.first_date(), on_missing="drop").notna().all().all()


def test_the_first_half_life_moves_only_the_split_of_specific_risk(market):
    returns, _ = market
    wild = returns.iloc[:, 10:].copy()
    wild.iloc[-30:] *= 3.0
    fast, slow = (StatisticalRiskModel(n_factors=6, n_first=3, fast_half_life=h, clip=None).fit(wild) for h in (15, 252))
    w = pd.Series(1.0 / wild.shape[1], index=wild.columns)
    v = [float(w @ m.covariance(wild.index[-1]) @ w) for m in (fast, slow)]
    assert v[0] == pytest.approx(v[1], rel=0.1)


def test_missing_and_suspended_assets(market):
    returns, _ = market
    data = returns.copy()
    data["dead"] = data["A050"].where(np.arange(T) < 600)
    data["still"] = 0.0
    model = StatisticalRiskModel(n_factors=6, n_first=3).fit(data)
    date = data.index[-1]
    cov = model.covariance(date, ["A050", "dead", "still", "A060"], on_missing="drop")
    assert list(cov.index) == ["A050", "A060"]
    with pytest.raises(ValueError, match="no forecast"):
        model.covariance(date, ["A050", "dead"])
    with pytest.raises(ValueError, match="too few"):
        model.covariance(data.index[100])
    with pytest.raises(ValueError, match="before the first"):
        model.covariance("2010-01-01")


@pytest.mark.parametrize(
    "bad", [dict(n_factors=0), dict(fast_half_life=0), dict(min_obs=5), dict(clip=0), dict(lookback=130, n_factors=80)]
)
def test_wrong_settings_are_refused(bad):
    with pytest.raises(ValueError):
        StatisticalRiskModel(**bad)
    with pytest.raises(ValueError, match="fit"):
        StatisticalRiskModel().covariance("2020-01-01")


def test_average_is_the_weighted_mean_and_keeps_the_exposures(market, model):
    returns, _ = market
    date = returns.index[-1]
    other = StatisticalRiskModel(n_factors=3, n_first=0, slow_half_life=80).fit(returns.iloc[:, 5:])
    average = AveragedRiskModel({"a": model, "b": other}, weights={"b": 1.0, "a": 3.0})
    names = list(returns.columns[20:50])
    np.testing.assert_allclose(
        average.covariance(date, names), 0.75 * model.covariance(date, names) + 0.25 * other.covariance(date, names)
    )
    b, f, _ = average.factor_structure(date, names)
    assert list(b.columns) == average.factors_ == list(f.index)
    assert "pc_1 (a)" in b and "pc_1 (b)" in b and "pc_4" in b
    np.testing.assert_allclose(b["pc_1 (a)"], model.exposures(date, names)["pc_1"])
    # an asset that one of the models does not know
    assert len(average.covariance(date, on_missing="drop")) == N - 5
    with pytest.raises(ValueError):
        average.covariance(date, list(returns.columns))
    assert average.first_date() == max(model.first_date(), other.first_date())
    pd.testing.assert_frame_equal(average.factor_covariance(date), f)


def test_factor_returns_are_those_of_todays_loadings(market, model):
    returns, _ = market
    day = returns.index[-1]
    b, f, own = model.factor_structure(day)
    got = model.factor_returns(day, lookback=400)
    assert list(got.columns) == model.factors_ and got.index.equals(returns.index[-400:]) and got.notna().all().all()
    # the regression that makes them, done from the public parts of the model
    core = [a for a in b.index if returns[a].iloc[-504:].notna().all()]
    scale = np.sqrt(own[core])
    x, y = b.loc[core].div(scale, axis=0), returns.loc[got.index, core].div(scale, axis=1)
    want = np.linalg.lstsq(x.to_numpy(), y.to_numpy().T, rcond=None)[0].T
    gap = np.abs(got.to_numpy() - want).max(axis=1)
    assert np.quantile(gap, 0.95) < 1e-8 and gap.max() < 0.05                # equal but for the few days with a clipped return
    assert got["pc_1"].var() == pytest.approx(f.loc["pc_1", "pc_1"], rel=0.25)
    early = StatisticalRiskModel(n_factors=6, n_first=3, fast_half_life=252).fit(returns.loc[: returns.index[600]])
    pd.testing.assert_frame_equal(model.factor_returns(returns.index[600]), early.factor_returns(returns.index[600]))


def test_an_asset_that_only_the_first_model_knows_can_stay_in_the_average(market, model):
    returns, _ = market
    day = returns.index[-1]
    young = returns.copy()
    young.iloc[:-60, 5] = np.nan
    second = StatisticalRiskModel(n_factors=6, n_first=3, fast_half_life=252).fit(young)
    name = young.columns[5]
    assert name not in second.factor_structure(day)[0].index
    without, filled = AveragedRiskModel({"a": model, "b": second}), AveragedRiskModel({"a": model, "b": second}, fill=True)
    assert name not in without.covariance(day, on_missing="drop").index
    cov = filled.covariance(day)
    first = model.covariance(day)
    assert list(cov.index) == list(first.index) and np.linalg.eigvalsh(cov).min() > 0.0
    assert cov.loc[name, name] == pytest.approx(first.loc[name, name])       # the variance of the only model that has one
    rest = cov.index.drop(name)
    pd.testing.assert_frame_equal(cov.loc[rest, rest], without.covariance(day, on_missing="drop").loc[rest, rest])
    b, f, d = filled.parts(day)["b"]
    np.testing.assert_allclose(b.loc[name], second.factor_structure(day)[0].mean())
    assert float(b.loc[name] @ f @ b.loc[name] + d[name]) == pytest.approx(first.loc[name, name])
    some = [name, *rest[:3]]
    pd.testing.assert_frame_equal(filled.covariance(day, some), cov.loc[some, some])


def test_average_refuses_wrong_input(model):
    with pytest.raises(ValueError, match="two"):
        AveragedRiskModel([model])
    with pytest.raises(TypeError, match="lacks"):
        AveragedRiskModel([model, object()])
    with pytest.raises(ValueError, match="positive"):
        AveragedRiskModel([model, model], weights=[1.0, 0.0])


def test_average_works_in_the_scorecard(market, model):
    returns, _ = market
    other = StatisticalRiskModel(n_factors=3, n_first=0).fit(returns)
    result = minimum_variance_test(
        {"average": AveragedRiskModel([model, other]), "one": other}, returns, start=returns.index[560], step=42,
        portfolios=["unc", "lo"], n_boot=99,
    )
    assert np.isfinite(np.asarray(result["summary"].select_dtypes("number"), dtype=float)).any()


def test_limits_on_the_fundamental_exposures_still_hold_in_the_optimizer():
    panel, _ = simulate_factor_panel(n_dates=300, n_assets=80, n_industries=4, n_styles=2, seed=3, ic=0.05)
    returns = panel["ret"].unstack()
    fundamental = FactorRiskModel(style_factors=["style0", "style1"], industry_col="industry", weight_col="mkt_cap",
                                  eigen_simulations=5, market_vol=None).fit(panel)
    second = StatisticalRiskModel(n_factors=8, lookback=252).fit(returns)
    average = AveragedRiskModel({"fundamental": fundamental, "returns": second})
    date = returns.index[280]
    alpha = 0.002 * panel["signal"].unstack().loc[date] + 0.002 * panel["style0"].unstack().loc[date]
    kwargs = dict(risk_model=average, max_weight=0.1, fully_invested=True, risk_aversion=1.0)
    window = returns.loc[:date].iloc[-5:]
    free = ConstrainedMeanVarianceOptimizer(**kwargs).fit(window).transform(alpha)
    bound = ConstrainedMeanVarianceOptimizer(factor_bounds={"style0": (-0.05, 0.05)}, **kwargs).fit(window).transform(alpha)
    exposure = fundamental.exposures(date)["style0"]
    assert abs(float(free @ exposure.reindex(free.index))) > 0.2
    assert abs(float(bound @ exposure.reindex(bound.index))) < 0.05 + 1e-5
    # the risk that the optimizer limits is that of the average
    held = ConstrainedMeanVarianceOptimizer(max_volatility=0.16, **kwargs).fit(window).transform(alpha)
    assert float(np.sqrt(252 * held @ average.covariance(date, held.index) @ held)) < 0.16 + 1e-4
