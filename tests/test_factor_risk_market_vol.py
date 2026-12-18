"""
Tests of the market factor's own volatility forecast (`FactorRiskModel(market_vol=..., horizon=...)`).

The GARCH forecast is the model's default; `PLAIN` switches it off, which leaves the market factor with the
exponentially weighted variance of every other factor, the model these tests compare with.

They run on simulated markets (`factorlab.risk.simulate_factor_panel(market_garch=...)`) in which the variance of
the market factor follows a GARCH process apart from the other factors, and its path is known: the forecasts
can be compared with the variance each return was drawn with. Thresholds were chosen to hold for any random
seed, not only for `SEED`.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from factorlab.risk import (
    FactorRiskModel,
    GarchVolatility,
    evaluate_factor_forecasts,
    evaluate_risk_model,
    simulate_factor_panel,
)

SEED = 11
STYLES = ["style0", "style1", "style2"]
MODEL = dict(style_factors=STYLES, industry_col="industry", weight_col="mkt_cap")
PLAIN = dict(market_vol=None)      # the market factor keeps the model's own variance
GARCH = (0.12, 0.84)               # the market factor's variance: persistence 0.96, a half-life of 17 bars
N_DATES, FIRST = 1300, 500         # forecasts are compared with the truth from bar FIRST


def _fit(panel, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return FactorRiskModel(**{**MODEL, **settings}).fit(panel)


@pytest.fixture(scope="module")
def market():
    return simulate_factor_panel(n_dates=N_DATES, n_assets=100, n_industries=5, n_styles=3, seed=SEED, market_garch=GARCH)


@pytest.fixture(scope="module")
def plain(market):
    return _fit(market[0], **PLAIN)


@pytest.fixture(scope="module")
def garch(market):
    """The model as it comes: the GARCH forecast is the default."""
    return _fit(market[0])


@pytest.fixture(scope="module")
def month(market):
    return _fit(market[0], market_vol="garch", horizon=21)


@pytest.fixture(scope="module")
def uncorrected(market):
    """The model without the correction for the sampling error of the estimated factor returns."""
    return _fit(market[0], bias_correction=False, **PLAIN)


def _stack(model, dates):
    return np.stack([model.factor_covariance(d).to_numpy() for d in dates])


def _split(F):
    """Sensitivities of every factor to the market factor, and the covariance they do not explain."""
    sens = F[:, :, 0] / F[:, [0], 0]
    resid = F - F[:, [0], [0]][:, None] * sens[:, :, None] * sens[:, None, :]
    return sens, resid


class _Constant:
    """A forecaster that always answers the same variance, and records what it was asked."""

    def __init__(self, variance, first=0):
        self.variance, self.first = variance, first
        self.seen, self.horizons = None, []

    def fit(self, returns):
        self.seen = returns
        return self

    def forecast(self, horizon=1):
        self.horizons.append(horizon)
        out = pd.Series(self.variance, index=self.seen.index)
        out.iloc[: self.first] = np.nan
        return out


# ------------------------------------------------------------------------------------------- the simulated market
def test_simulated_market_variance_follows_the_garch_recursion(market):
    panel, truth = market
    f = truth["factor_returns"]["market"].to_numpy()
    var = truth["market_variance"].to_numpy()
    alpha, beta = GARCH
    level = 0.010 ** 2
    assert var[0] == level
    expected = level * (1.0 - alpha - beta) + alpha * f[1:-1] ** 2 + beta * var[1:-1]
    assert np.allclose(var[2:], expected, rtol=1e-10)
    z = f[1:] / np.sqrt(var[1:])
    assert z.std() == pytest.approx(1.0, abs=0.07)
    assert float(np.sqrt(var.mean())) == pytest.approx(0.010, rel=0.25)
    assert var.max() > 2.0 * np.median(var)                                         # volatility clusters
    assert np.corrcoef(f[2:] ** 2, f[1:-1] ** 2)[0, 1] > 0.05
    # the other factors are drawn as before: their volatility does not follow the market's
    wild = var[1:] > np.median(var[1:])
    ind = truth["factor_returns"]["IND00"].to_numpy()[1:]
    assert ind[wild].std() == pytest.approx(ind[~wild].std(), rel=0.2)
    # the first style keeps its sensitivity to the market factor (0.3 * 0.003 / 0.010), so its correlation rises with the market's volatility
    style = truth["factor_returns"]["style0"].to_numpy()[1:]
    slope = lambda m: float(np.dot(style[m], f[1:][m]) / np.dot(f[1:][m], f[1:][m]))
    assert slope(wild) == pytest.approx(0.09, abs=0.03) and slope(~wild) == pytest.approx(0.09, abs=0.05)
    assert np.corrcoef(style[wild], f[1:][wild])[0, 1] > np.corrcoef(style[~wild], f[1:][~wild])[0, 1] - 0.02


def test_simulator_without_the_option_is_unchanged_and_arguments_are_checked():
    base, truth = simulate_factor_panel(n_dates=120, n_assets=40, seed=SEED)
    same, _ = simulate_factor_panel(n_dates=120, n_assets=40, seed=SEED, market_garch=None)
    assert base.equals(same)
    assert np.allclose(truth["market_variance"].to_numpy(), 0.010 ** 2)
    # no dynamics: the same market as without the option
    still, truth_still = simulate_factor_panel(n_dates=120, n_assets=40, seed=SEED, market_garch=(0.0, 0.0))
    assert np.allclose(still["ret"].to_numpy(), base["ret"].to_numpy(), rtol=1e-9, atol=1e-12, equal_nan=True)
    # with a crisis the regime multiple applies on top
    _, shocked = simulate_factor_panel(n_dates=120, n_assets=40, seed=SEED, market_garch=(0.0, 0.0), regime=(60, 20, 2.0))
    assert np.allclose(shocked["market_variance"].to_numpy()[60:80], 4.0 * 0.010 ** 2)
    # the asymmetric process: the variance rises more after a fall
    _, skew = simulate_factor_panel(n_dates=1500, n_assets=30, seed=SEED, market_garch=(0.02, 0.85, 0.18))
    f, var = skew["factor_returns"]["market"].to_numpy(), skew["market_variance"].to_numpy()
    change = var[2:] / var[1:-1]
    big = np.abs(f[1:-1]) > np.sqrt(var[1:-1])
    assert change[big & (f[1:-1] < 0)].mean() > change[big & (f[1:-1] > 0)].mean() + 0.1
    for bad in ((0.1,), (0.1, 0.8, 0.1, 0.1), (-0.1, 0.8), (0.3, 0.8), (0.1, 0.8, 0.3)):
        with pytest.raises(ValueError, match="market_garch"):
            simulate_factor_panel(n_dates=50, n_assets=30, market_garch=bad)


# ------------------------------------------------------------------------------------------- the scaling
def test_scaling_keeps_sensitivities_and_what_they_do_not_explain(market, plain, garch, uncorrected):
    dates = plain.dates_[plain.dates_ >= plain.first_date()]
    A, B = _stack(plain, dates), _stack(garch, dates)
    forecast = garch.market_vol_.variance_.reindex(dates).to_numpy()
    has = np.isfinite(forecast)
    assert isinstance(garch.market_vol_, GarchVolatility) and plain.market_vol_ is None
    assert 0 < (~has).sum() < 250 and has.sum() > 1000
    # before the first forecast (252 returns of the market factor) nothing changes
    assert np.array_equal(A[~has], B[~has])
    # after it only the market factor's variance is new: sensitivities and the unexplained covariance are the old ones
    sens_a, resid_a = _split(A[has])
    sens_b, resid_b = _split(B[has])
    assert np.allclose(sens_a, sens_b, rtol=0.0, atol=1e-12)
    assert np.allclose(resid_a, resid_b, rtol=0.0, atol=1e-15)
    assert np.abs(B[has][:, 0, 0] / A[has][:, 0, 0] - 1.0).mean() > 0.1
    assert min(np.linalg.eigvalsh(F)[0] for F in B[has][::20]) > 0.0
    # the market variance is the forecast less the sampling error of the market factor's estimated returns: the
    # variance the model takes out of its own estimate, whatever the level of the forecast
    mult = garch.regime_multiplier_.reindex(dates)
    noise = (_stack(uncorrected, dates)[:, 0, 0] - A[:, 0, 0]) / mult["factor"].to_numpy()
    assert noise[has].min() > 0.0
    assert np.allclose(forecast[has] - B[has][:, 0, 0], noise[has], rtol=1e-6, atol=1e-12)
    assert (B[has][:, 0, 0] / forecast[has]).min() > 0.4
    assert list(garch.regime_multiplier_.columns) == ["factor", "specific", "market"]
    assert list(plain.regime_multiplier_.columns) == ["factor", "specific"]
    assert np.allclose((mult["market"] / mult["factor"]).to_numpy(), B[:, 0, 0] / A[:, 0, 0], rtol=1e-10)
    assert np.array_equal(mult["factor"].to_numpy(), plain.regime_multiplier_.reindex(dates)["factor"].to_numpy())
    # specific risk and exposures are not touched
    d = dates[-1]
    assert garch.specific_variance(d).equals(plain.specific_variance(d))
    assert garch.exposures(d).equals(plain.exposures(d))


def test_portfolio_risk_changes_by_its_sensitivity_to_the_market(market, plain, garch):
    rng = np.random.default_rng(SEED)
    panel = market[0]
    for d in plain.dates_[[700, 950, 1250]]:
        Fa, Fb = plain.factor_covariance(d).to_numpy(), garch.factor_covariance(d).to_numpy()
        X = plain.exposures(d)
        Va, Vb = plain.covariance(d).to_numpy(), garch.covariance(d).to_numpy()
        sens = Fa[:, 0] / Fa[0, 0]
        caps = panel["mkt_cap"].xs(d, level="date").reindex(X.index)
        index = (caps / caps.sum()).to_numpy()
        tilt = rng.normal(size=len(X))
        tilt -= tilt.mean()
        change = Fb[0, 0] - Fa[0, 0]
        assert abs(change) > 0.02 * Fa[0, 0]
        for w in (index, tilt, index + 0.3 * tilt):
            s = float(w @ X.to_numpy() @ sens)                    # the portfolio's sensitivity to the market factor
            assert w @ Vb @ w - w @ Va @ w == pytest.approx(s ** 2 * change, rel=1e-8, abs=1e-18)
        # the same for every pair of stocks: the covariance moves by the product of their sensitivities
        stock = X.to_numpy() @ sens
        assert np.allclose(Vb - Va, change * np.outer(stock, stock), rtol=0.0, atol=1e-12 * Va.max())
        # a portfolio without sensitivity to the market factor has the risk it had
        neutral = tilt - float(tilt @ stock) / float(index @ stock) * index
        assert neutral @ Vb @ neutral == pytest.approx(neutral @ Va @ neutral, rel=1e-10)
        # betas to the index follow: covariance and variance both move with the market variance
        bench = pd.Series(index, index=X.index)
        expected = (Va @ index + change * stock * float(index @ stock)) / (index @ Va @ index + change * float(index @ stock) ** 2)
        assert np.allclose(garch.predicted_beta(d, bench).to_numpy(), expected, rtol=1e-8)


def test_forecaster_object_and_missing_forecasts(market, plain, uncorrected):
    panel = market[0]
    late = _Constant(2e-4, first=10_000)                          # never has a forecast
    silent = _fit(panel, market_vol=late)
    dates = plain.dates_[plain.dates_ >= plain.first_date()]
    assert np.array_equal(_stack(silent, dates[::50]), _stack(plain, dates[::50]))
    assert np.array_equal(silent.regime_multiplier_["market"].to_numpy(), silent.regime_multiplier_["factor"].to_numpy())

    given = _Constant(2e-4, first=600)
    fitted = _fit(panel, market_vol=given, horizon=5, bias_correction=False)
    # the model works on a copy: the caller's object is not fitted, the model's is
    assert given.seen is None and given.horizons == []
    used = fitted.market_vol_
    assert used is not given and used.horizons == [5]
    assert used.seen.name == "market" and used.seen.index.equals(fitted.dates_)
    assert np.allclose(used.seen.to_numpy(), fitted.factor_returns_["market"].to_numpy(), equal_nan=True)
    # without the sampling-error correction the market variance is the forecast itself
    after = fitted.dates_[[600, 800, 1299]]
    assert np.allclose(_stack(fitted, after)[:, 0, 0], 2e-4, rtol=1e-12)
    assert np.array_equal(_stack(fitted, fitted.dates_[[300, 599]]), _stack(uncorrected, uncorrected.dates_[[300, 599]]))
    # a forecaster may answer with a plain array, one variance per date
    class _Array(_Constant):
        def forecast(self, horizon=1):
            return super().forecast(horizon).to_numpy()

    class _Short(_Constant):
        def forecast(self, horizon=1):
            return super().forecast(horizon).to_numpy()[:-5]

    as_array = _fit(panel, market_vol=_Array(2e-4, first=600), horizon=5, bias_correction=False)
    assert np.array_equal(_stack(as_array, after), _stack(fitted, after))
    with pytest.raises(ValueError, match="one variance per date"):
        _fit(panel, market_vol=_Short(2e-4))
    # a configured GarchVolatility is used as configured
    slow = _fit(panel, market_vol=GarchVolatility(min_obs=700, refit_every=100))
    assert slow.market_vol_.min_obs == 700 and slow.market_vol_.parameters_.index[0] == slow.dates_[700]
    assert list(np.diff(slow.market_vol_.parameters_["n_obs"])[:3]) == [100, 100, 100]


# ------------------------------------------------------------------------------------------- the forecasts
def _against_truth(model, truth, first=FIRST):
    """Forecast of the market factor's variance against the variance its next return was drawn with."""
    var = truth["market_variance"].to_numpy()
    t = np.arange(first, len(var) - 22)
    forecast = np.array([model.factor_covariance(d).iloc[0, 0] for d in model.dates_[t]])
    z = model.factor_returns_["market"].to_numpy()[t + 1] / np.sqrt(forecast)
    low, high = np.quantile(var[t + 1], [1 / 3, 2 / 3])
    c = np.concatenate([[0.0], np.cumsum(var)])
    return {
        "rmse": float(np.sqrt(np.mean(np.log(forecast / var[t + 1]) ** 2))),
        "calm": float(np.sqrt(np.mean(z[var[t + 1] <= low] ** 2))),
        "wild": float(np.sqrt(np.mean(z[var[t + 1] >= high] ** 2))),
        "forecast": forecast,
        "month": (c[t + 22] - c[t + 1]) / 21.0,                   # mean variance of the next 21 bars along the realised path
    }


def test_market_forecast_follows_the_true_variance(market, plain, garch):
    panel, truth = market
    old, new = _against_truth(plain, truth), _against_truth(garch, truth)
    # the error of the forecast, in logs, is less than 60% of the error of the model's own
    assert new["rmse"] < 0.6 * old["rmse"]
    # the model's own forecast is too high when the market is calm and too low when it is wild
    assert old["wild"] - old["calm"] > 0.05
    assert (old["wild"] - old["calm"]) - (new["wild"] - new["calm"]) > 0.08
    assert 0.9 < new["calm"] < 1.2 and 0.9 < new["wild"] < 1.25
    # the scorecard sees it: the market factor and the index, with nothing lost elsewhere
    wide, caps = panel["ret"].unstack(), panel["mkt_cap"].unstack()
    start = wide.index[FIRST]
    f_old, f_new = evaluate_factor_forecasts(plain, wide, start=start, rolling=126), evaluate_factor_forecasts(garch, wide, start=start, rolling=126)
    assert f_new.loc["market", "qlike"] < f_old.loc["market", "qlike"]
    assert f_new.loc["market", "mrad"] < f_old.loc["market", "mrad"]
    c_old = evaluate_risk_model(plain, wide, start=start, caps=caps, n_random=20, rolling=126, n_optimized=0)
    c_new = evaluate_risk_model(garch, wide, start=start, caps=caps, n_random=20, rolling=126, n_optimized=0)
    assert c_new.loc["cap_weight", "qlike"] < c_old.loc["cap_weight", "qlike"]
    assert c_new.loc["random_long_short", "qlike"] == pytest.approx(c_old.loc["random_long_short", "qlike"], abs=0.002)
    assert c_new.loc["min_variance", "realized_vol"] < c_old.loc["min_variance", "realized_vol"] * 1.02


def test_horizon_forecast_returns_towards_the_long_run_level(market, garch, month):
    panel, truth = market
    dates = garch.dates_[garch.dates_ >= garch.first_date()]
    one, far = _stack(garch, dates), _stack(month, dates)
    f1, f21 = garch.market_vol_.forecast(1).reindex(dates).to_numpy(), month.market_vol_.forecast(21).reindex(dates).to_numpy()
    has = np.isfinite(f1)
    assert np.array_equal(garch.market_vol_.forecast(21).to_numpy(), month.market_vol_.forecast(21).to_numpy(), equal_nan=True)
    assert np.array_equal(one[~has], far[~has])
    # the two models differ by the forecasts of the market variance only
    assert np.allclose(far[has][:, 0, 0] - one[has][:, 0, 0], f21[has] - f1[has], rtol=1e-8, atol=1e-14)
    sens_1, resid_1 = _split(one[has])
    sens_21, resid_21 = _split(far[has])
    assert np.allclose(sens_1, sens_21, atol=1e-12) and np.allclose(resid_1, resid_21, rtol=0.0, atol=1e-15)
    # per bar, the month's forecast lies between tomorrow's and the long-run variance
    long_run = month.market_vol_.parameters_["long_run_variance"].reindex(dates, method="ffill").to_numpy()[has]
    assert np.all((f21[has] - long_run) * (f1[has] - long_run) >= 0.0)
    assert np.all(np.abs(f21[has] - long_run) <= np.abs(f1[has] - long_run) * (1.0 + 1e-12))
    # scored against the mean variance of the next 21 bars: after a calm day tomorrow's forecast is too low for the month
    near, ahead = _against_truth(garch, truth), _against_truth(month, truth)
    calm = near["forecast"] < np.median(near["forecast"])
    low_near = float(np.mean(near["month"][calm] / near["forecast"][calm]))
    low_ahead = float(np.mean(ahead["month"][calm] / ahead["forecast"][calm]))
    assert low_near > 1.0 and low_near - low_ahead > 0.03
    assert low_ahead == pytest.approx(1.0, abs=0.25)
    # the scorecard takes the model at its horizon
    wide, caps = panel["ret"].unstack(), panel["mkt_cap"].unstack()
    card = evaluate_risk_model(month, wide, start=wide.index[FIRST], caps=caps, n_random=10, n_optimized=0, step=21, horizon=21)
    assert 0.6 < card.loc["cap_weight", "bias"] < 1.6


# ------------------------------------------------------------------------------------------- other settings
def test_other_settings_and_longer_panels(market, garch):
    panel = market[0]
    cut = garch.dates_[899]
    short = _fit(panel[panel.index.get_level_values("date") <= cut], market_vol="garch")
    # a forecast never changes when later dates are added
    for d in garch.dates_[[300, 600, 899]]:
        assert np.allclose(short.factor_covariance(d).to_numpy(), garch.factor_covariance(d).to_numpy(), rtol=1e-9, atol=0.0)
    assert short.market_vol_.parameters_.equals(garch.market_vol_.parameters_.loc[:cut])

    # Newey-West lags, no regime adjustment, no eigenfactor adjustment: the scaling is the same
    options = dict(nw_lags=2, regime_half_life=None, eigen_adjust=False)
    a, b = _fit(panel, **PLAIN, **options), _fit(panel, market_vol="gjr", **options)
    dates = a.dates_[[700, 1000, 1299]]
    A, B = _stack(a, dates), _stack(b, dates)
    sens_a, resid_a = _split(A)
    sens_b, resid_b = _split(B)
    assert np.allclose(sens_a, sens_b, atol=1e-12) and np.allclose(resid_a, resid_b, rtol=0.0, atol=1e-15)
    assert b.market_vol_.asymmetric and (b.market_vol_.parameters_["gamma"] >= 0.0).all()
    assert not np.allclose(A[:, 0, 0], B[:, 0, 0], rtol=0.01)
    # the serial-correlation adjustment the model makes for the market factor's variance carries over to the forecast
    # (without the sampling-error correction, which is a difference and not a ratio)
    raw = dict(regime_half_life=None, eigen_adjust=False, bias_correction=False)
    serial = _stack(_fit(panel, nw_lags=2, **PLAIN, **raw), dates)[:, 0, 0] / _stack(_fit(panel, **PLAIN, **raw), dates)[:, 0, 0]
    own = _stack(_fit(panel, market_vol="gjr", nw_lags=2, **raw), dates)[:, 0, 0] / _stack(_fit(panel, market_vol="gjr", **raw), dates)[:, 0, 0]
    assert np.allclose(own, serial, rtol=1e-8) and np.abs(serial - 1.0).max() > 0.01


def test_invalid_settings():
    with pytest.raises(ValueError, match="market_vol"):
        FactorRiskModel(**MODEL, market_vol="ewma")
    with pytest.raises(ValueError, match="market_vol"):
        FactorRiskModel(**MODEL, market_vol=object())
    with pytest.raises(ValueError, match="market_factor"):
        FactorRiskModel(**MODEL, market_vol="garch", market_factor=False)
    with pytest.raises(ValueError, match="horizon"):
        FactorRiskModel(**MODEL, market_vol="garch", horizon=0)
    with pytest.raises(ValueError, match="horizon"):
        FactorRiskModel(**MODEL, **PLAIN, horizon=21)
    with pytest.raises(ValueError, match="horizon"):
        FactorRiskModel(**MODEL, market_factor=False, horizon=21)
    model = FactorRiskModel(**MODEL, market_vol="gjr", horizon=21)
    assert model.market_vol == "gjr" and model.horizon == 21


def test_the_garch_forecast_is_the_default(market, plain, garch):
    """
    `market_vol="auto"`: a GARCH forecast for a model with a market factor, nothing for a model without one,
    and the model's own variance for as long as the history is too short for a first estimate.
    """
    panel = market[0]
    assert FactorRiskModel(**MODEL).market_vol == "garch" and FactorRiskModel(**MODEL).horizon == 1
    assert FactorRiskModel(**MODEL, market_vol="auto").market_vol == "garch"
    assert FactorRiskModel(**MODEL, horizon=21).market_vol == "garch"
    assert FactorRiskModel(**MODEL, market_vol=None).market_vol is None
    explicit = _fit(panel, market_vol="garch")
    dates = garch.dates_[[300, 700, 1299]]
    assert np.array_equal(_stack(garch, dates), _stack(explicit, dates))
    assert garch.market_vol_.parameters_.equals(explicit.market_vol_.parameters_)

    # no market factor: nothing to forecast, and no column for it among the multipliers
    bare = FactorRiskModel(**MODEL, market_factor=False)
    assert bare.market_vol is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        bare.fit(panel)
    assert bare.market_vol_ is None and list(bare.regime_multiplier_.columns) == ["factor", "specific"]
    assert "market" not in bare.factors_

    # 200 days hold no GARCH estimate (the first needs 252 returns): the forecasts are those of the model's own variance
    first = panel[panel.index.get_level_values("date") <= garch.dates_[199]]
    young, own = _fit(first), _fit(first, **PLAIN)
    assert young.market_vol == "garch" and len(young.market_vol_.parameters_) == 0
    scored = young.dates_[young.dates_ >= young.first_date()]
    assert len(scored) > 50 and np.array_equal(_stack(young, scored[::10]), _stack(own, scored[::10]))
    assert np.array_equal(young.regime_multiplier_["market"].to_numpy(), young.regime_multiplier_["factor"].to_numpy())
