"""
Tests of serial correlation in the factor risk model: the Newey-West lags of the factor volatilities
(`nw_lags`), of the factor correlations (`corr_nw_lags`) and of the specific variances (`specific_nw_lags`,
`specific_nw_half_life`).

They run on simulated markets whose factor returns trend or whose specific returns bounce
(`simulate_factor_panel(factor_autocorr=..., specific_autocorr=...)`), so the variance of a return over several
bars is known: `variance of one bar * (1 + 2 * sum((1 - l / h) * a ** l))`. Thresholds were chosen to hold for
any random seed, not only for `SEED`.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from factorlab.risk import FactorRiskModel, evaluate_risk_model, simulate_factor_panel

SEED = 11
STYLES = ["style0", "style1", "style2"]
MODEL = dict(style_factors=STYLES, industry_col="industry", weight_col="mkt_cap")
SIZE = dict(n_dates=1000, n_assets=100, n_industries=5, n_styles=3)
FIRST = 400                        # forecasts are compared from bar FIRST
TREND, BOUNCE = 0.3, -0.2          # autocorrelation of the factor returns, and of the specific returns
LAGS = 5


def _fit(panel, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return FactorRiskModel(**{**MODEL, **settings}).fit(panel)


def _multiple(a, h):
    """Variance of a return over `h` bars, per bar, as a multiple of the variance of one bar (autocorrelation `a`)."""
    return 1.0 + 2.0 * sum((1.0 - l / h) * a ** l for l in range(1, h))


def _factor_variances(model, dates):
    return np.stack([np.diag(model.factor_covariance(d).to_numpy()) for d in dates])


def _correlations(model, date):
    F = model.factor_covariance(date).to_numpy()
    sd = np.sqrt(np.diag(F))
    return F / np.outer(sd, sd)


@pytest.fixture(scope="module")
def trending():
    """Factor returns with autocorrelation TREND; specific returns independent."""
    return simulate_factor_panel(seed=SEED, factor_autocorr=TREND, **SIZE)


@pytest.fixture(scope="module")
def bouncing():
    """Specific returns with autocorrelation BOUNCE; factor returns independent."""
    return simulate_factor_panel(seed=SEED, specific_autocorr=BOUNCE, **SIZE)


@pytest.fixture(scope="module")
def trend_models(trending):
    return _fit(trending[0]), _fit(trending[0], nw_lags=LAGS, specific_nw_lags=0)


@pytest.fixture(scope="module")
def bounce_models(bouncing):
    return _fit(bouncing[0]), _fit(bouncing[0], specific_nw_lags=LAGS)


# ---------------------------------------------------------------------------------------------------
# The simulated markets
# ---------------------------------------------------------------------------------------------------
def test_simulated_returns_have_the_serial_correlation_asked_for(trending, bouncing):
    plain_panel, plain = simulate_factor_panel(seed=SEED, **SIZE)
    factors, specific = trending[1]["factor_returns"].iloc[1:], bouncing[1]["specific_returns"].iloc[1:]
    assert np.mean([factors[c].autocorr(1) for c in factors.columns]) == pytest.approx(TREND, abs=0.08)
    assert np.mean([specific[c].autocorr(1) for c in specific.columns]) == pytest.approx(BOUNCE, abs=0.04)
    # the variance of one bar is the one of the market without serial correlation
    assert factors["market"].std() == pytest.approx(plain["factor_returns"]["market"].iloc[1:].std(), rel=0.08)
    assert specific.std().median() == pytest.approx(plain["specific_returns"].iloc[1:].std().median(), rel=0.03)
    # and what is not asked for stays independent
    other = trending[1]["specific_returns"].iloc[1:]
    assert abs(np.mean([other[c].autocorr(1) for c in other.columns])) < 0.02
    # no autocorrelation: the market that every other test uses, bit for bit
    same_panel, same = simulate_factor_panel(seed=SEED, factor_autocorr=0.0, specific_autocorr=0.0, **SIZE)
    pd.testing.assert_frame_equal(same_panel, plain_panel)
    pd.testing.assert_frame_equal(same["factor_returns"], plain["factor_returns"])


@pytest.mark.parametrize("bad", [dict(factor_autocorr=1.0), dict(factor_autocorr=-1.2), dict(specific_autocorr=1.0)])
def test_simulated_serial_correlation_is_validated(bad):
    with pytest.raises(ValueError, match="between -1 and 1"):
        simulate_factor_panel(n_dates=50, n_assets=30, **bad)


# ---------------------------------------------------------------------------------------------------
# The lags and the regime adjustment
# ---------------------------------------------------------------------------------------------------
def test_regime_adjustment_measures_one_bar(trend_models, bounce_models):
    """
    The regime adjustment compares the return of one bar with the variance of one bar. Measured against the
    variance with the Newey-West terms it would find every forecast too high (or too low) by the serial
    correlation of the average factor or stock, and scale the correction away.
    """
    for plain, lagged in (trend_models, bounce_models):
        # "factor" and "specific" are the regime adjustment; "market" is the market factor's own forecast over its
        # variance of one bar, which lags on the factors do move
        regime = ["factor", "specific"]
        pd.testing.assert_frame_equal(lagged.regime_multiplier_[regime], plain.regime_multiplier_[regime], check_exact=False, rtol=1e-9)
        after = plain.regime_multiplier_.iloc[FIRST:]
        assert after["factor"].mean() == pytest.approx(1.0, abs=0.08)
        assert after["specific"].mean() == pytest.approx(1.0, abs=0.05)


def test_factor_lags_add_the_risk_of_trending_factor_returns(trending, trend_models):
    plain, lagged = trend_models
    dates = plain.dates_[FIRST:]
    ratio = _factor_variances(lagged, dates).mean(axis=0) / _factor_variances(plain, dates).mean(axis=0)
    reachable = _multiple(TREND, LAGS + 1)                   # 1.65: what five lags can see of the trend
    # the variances of the factors rise by about that multiple, the market factor's included. Five autocovariances
    # of one factor are noisy (single factors range from 0.9 to 2.1 over seeds), so the test is on all nine.
    assert reachable - 0.35 < ratio.mean() < reachable + 0.35
    assert np.median(ratio) > 1.25
    assert ratio[0] > 1.05
    # specific risk has no lags here and does not move
    spec = lagged.specific_variances().loc[dates] / plain.specific_variances().loc[dates]
    assert np.allclose(spec.to_numpy()[np.isfinite(spec.to_numpy())], 1.0, atol=1e-9)


def test_specific_lags_take_off_the_risk_of_bouncing_specific_returns(bouncing, bounce_models):
    plain, lagged = bounce_models
    dates = plain.dates_[FIRST:]
    truth = bouncing[1]["specific_vol"] ** 2
    reachable = _multiple(BOUNCE, LAGS + 1)                  # 0.71
    predicted = lagged.specific_variances().loc[dates].mean()
    ratio = predicted / plain.specific_variances().loc[dates].mean()
    assert ratio.median() == pytest.approx(reachable, abs=0.08)
    # against the truth: the variance of a return over six bars, per bar
    assert (predicted / (truth * reachable)).median() == pytest.approx(1.0, abs=0.12)
    # without lags the forecast is the variance of one bar
    assert (plain.specific_variances().loc[dates].mean() / truth).median() == pytest.approx(1.0, abs=0.10)


def test_lags_make_the_forecast_of_a_longer_horizon_right(bouncing, bounce_models):
    """Dollar-neutral random portfolios are nearly all specific risk: over six bars it is 29% lower than six times one bar's."""
    plain, lagged = bounce_models
    returns = bouncing[0]["ret"].unstack()
    scores = {}
    for name, model in (("plain", plain), ("lagged", lagged)):
        card = evaluate_risk_model(model, returns, start=returns.index[FIRST], step=6, horizon=6, n_random=60, eigenfactors=False)
        scores[name] = float(card.loc["random_long_short", "bias"])
    assert scores["plain"] < 0.91                             # risk over-predicted: about sqrt(0.71) = 0.84
    assert 0.94 < scores["lagged"] < 1.07


# ---------------------------------------------------------------------------------------------------
# Separate lags for volatilities and correlations
# ---------------------------------------------------------------------------------------------------
def test_correlation_lags_are_set_apart_from_volatility_lags(trending):
    # The identities are those of the covariance before it is scaled to the market factor's own forecast: the
    # scaling keeps every factor's sensitivity to the market factor, and so moves volatilities with correlations.
    own = dict(market_vol=None, specific_nw_lags=0)
    panel = trending[0]
    plain = _fit(panel, **own)
    date = plain.dates_[-1]
    both = _fit(panel, nw_lags=3, **own)
    vol_only = _fit(panel, nw_lags=3, corr_nw_lags=0, **own)
    corr_only = _fit(panel, nw_lags=0, corr_nw_lags=3, **own)
    variances = lambda model: np.diag(model.factor_covariance(date).to_numpy())
    # lags on the volatilities alone: the correlations of the model without lags, and the volatilities of the model with both
    assert np.allclose(_correlations(vol_only, date), _correlations(plain, date), atol=1e-12)
    assert np.allclose(variances(vol_only), variances(both), rtol=1e-12)
    assert (variances(vol_only) / variances(plain)).mean() > 1.15
    # lags on the correlations alone: the other way round
    assert np.allclose(variances(corr_only), variances(plain), rtol=1e-12)
    assert np.allclose(_correlations(corr_only, date), _correlations(both, date), atol=1e-12)
    assert np.abs(_correlations(corr_only, date) - _correlations(plain, date)).max() > 0.03


def test_correlation_lags_default_to_the_volatility_lags(trending):
    assert FactorRiskModel(**MODEL).corr_nw_lags == 0
    assert FactorRiskModel(nw_lags=2, **MODEL).corr_nw_lags == 2
    assert FactorRiskModel(nw_lags=5, corr_nw_lags=2, **MODEL).corr_nw_lags == 2
    panel = trending[0].loc[trending[0].index.get_level_values("date")[0]: trending[0].index.get_level_values("date").unique()[399]]
    implied, explicit = _fit(panel, nw_lags=2), _fit(panel, nw_lags=2, corr_nw_lags=2)
    date = implied.dates_[-1]
    assert np.array_equal(implied.factor_covariance(date).to_numpy(), explicit.factor_covariance(date).to_numpy())
    with pytest.raises(ValueError, match="lags must be >= 0"):
        FactorRiskModel(corr_nw_lags=-1, **MODEL)


# ---------------------------------------------------------------------------------------------------
# Specific risk: the history behind the serial correlation
# ---------------------------------------------------------------------------------------------------
def test_specific_serial_correlation_can_use_a_longer_history(bouncing, bounce_models):
    panel = bouncing[0]
    plain, short = bounce_models                              # `short`: the half-life of the variance, 84 bars
    dates = plain.dates_[FIRST:]
    same = _fit(panel, specific_nw_lags=LAGS, specific_nw_half_life=84.0)
    long = _fit(panel, specific_nw_lags=LAGS, specific_nw_half_life=252.0)
    base = plain.specific_variances().loc[dates].to_numpy()
    assert np.allclose(same.specific_variances().loc[dates], short.specific_variances().loc[dates], rtol=1e-10, equal_nan=True)
    spread = lambda model: float(np.nanstd(np.log(model.specific_variances().loc[dates].to_numpy() / base)))
    # the same correction on average, with less noise from stock to stock and day to day
    assert np.nanmedian(long.specific_variances().loc[dates].to_numpy() / base) == pytest.approx(_multiple(BOUNCE, LAGS + 1), abs=0.08)
    assert spread(long) < 0.85 * spread(short)
    # without lags the half-life has nothing to act on
    idle = _fit(panel, specific_nw_half_life=252.0)
    assert np.array_equal(idle.specific_variances().to_numpy(), plain.specific_variances().to_numpy(), equal_nan=True)
    with pytest.raises(ValueError, match="specific_nw_half_life"):
        FactorRiskModel(specific_nw_half_life=0.0, **MODEL)


def test_regressions_keep_the_weights_of_one_bar(bouncing):
    """With weights from the specific variances, the pure factor portfolios still reproduce the factor returns."""
    panel = bouncing[0]
    panel = panel.loc[panel.index.get_level_values("date") <= panel.index.get_level_values("date").unique()[449]]
    model = _fit(panel, regression_weights="inv_specific_var", specific_nw_lags=3, return_clip=None)
    date, following = model.dates_[-2], model.dates_[-1]
    P = model.pure_factor_portfolios(date)
    returns = panel["ret"].unstack().loc[following, P.columns]
    assert np.allclose(P.to_numpy() @ returns.to_numpy(), model.factor_returns_.loc[following].to_numpy(), atol=1e-10)
    # the forecast carries the serial correlation, the weights do not
    one_bar = _fit(panel, regression_weights="inv_specific_var", return_clip=None)
    pd.testing.assert_frame_equal(model.factor_returns_, one_bar.factor_returns_, check_exact=False, rtol=1e-9)
    ratio = (model.specific_variance(date) / one_bar.specific_variance(date)).median()
    assert ratio < 0.9
