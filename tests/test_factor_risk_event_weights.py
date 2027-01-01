"""
Tests of the regression weights that know the event calendar: `FactorRiskModel(event_col=..., event_weights=True)`.

On the bar a stock reports, the variance of its specific return is many times an ordinary bar's. A regression
that gives it its ordinary weight lets that one return move the factor returns of the day, and spreads it over
the specific returns of the other stocks. With `event_weights` (the default) the weight is divided by the multiple
the model forecasts for the bar.

They run on simulated markets (`factorlab.risk.simulate_factor_panel`) where every stock reports each 63 bars, the
variance of its specific return on that bar is a known multiple of an ordinary bar's, and the true factor returns and
specific returns are known. Thresholds were chosen to hold for any random seed, not only for `SEED`: the file passes
with twelve other seeds.
"""

import numpy as np
import pytest

from factorlab.risk import FactorRiskModel, simulate_factor_panel

SEED = 11
STYLES = ["style0", "style1", "style2"]
MODEL = dict(style_factors=STYLES, industry_col="industry", weight_col="mkt_cap")
EVENTS = dict(event_every=63, event_multiple=16.0, event_after=2.0, event_spread=0.5)
CALENDAR = dict(event_col="bars_to_event", **MODEL)
WARM = 250          # bars before anything is scored


def _bars(truth):
    """The event bars, the bars after them and the ordinary bars of a simulated market, from bar `WARM` on."""
    event = truth["event_bars"].to_numpy()
    after = np.zeros_like(event)
    after[1:] = event[:-1]
    after &= ~event
    scored = np.ones_like(event)
    scored[:WARM] = False
    return {"event": event & scored, "after": after & scored, "ordinary": ~event & ~after & scored}


def _fitted(n_assets, n_industries):
    panel, truth = simulate_factor_panel(n_dates=1000, n_assets=n_assets, n_industries=n_industries, seed=SEED, **EVENTS)
    off = FactorRiskModel(event_weights=False, **CALENDAR).fit(panel)
    on = FactorRiskModel(**CALENDAR).fit(panel)
    return panel, truth, off, on, _bars(truth)


@pytest.fixture(scope="module")
def market():
    """200 stocks in 6 industries: the calendar with ordinary regression weights (`off`) and with event weights (`on`)."""
    return _fitted(200, 6)


@pytest.fixture(scope="module")
def small():
    """40 stocks in 4 industries, where one reporting stock is a large part of its regression."""
    return _fitted(40, 4)


@pytest.fixture(scope="module")
def short():
    """A shorter market for the settings that need a fit of their own."""
    panel, _ = simulate_factor_panel(n_dates=420, n_assets=80, n_industries=4, seed=SEED, **EVENTS)
    return panel


def _bias(fitted, mask):
    z = fitted.standardized_specific_returns().to_numpy()
    picked = z[mask & np.isfinite(z)]
    return float(np.sqrt(np.mean(picked ** 2)))


def _factor_error(fitted, truth, kind):
    """Root mean squared distance of the estimated returns of a group of factors from the true ones."""
    names = fitted.factor_groups_[kind]
    estimated = fitted.factor_returns_[names].to_numpy()[WARM:]
    true = truth["factor_returns"][names].to_numpy()[WARM:]
    return float(np.sqrt(np.nanmean((estimated - true) ** 2)))


def _specific_error(fitted, truth, mask):
    """Squared distance of the estimated specific returns from the true ones, as a share of their variance."""
    estimated, true = fitted.specific_returns_.to_numpy(), truth["specific_returns"].to_numpy()
    picked = mask & np.isfinite(estimated)
    return float(np.mean((estimated - true)[picked] ** 2) / np.mean(true[picked] ** 2))


def _reporting_with_a_peer(fitted, truth, bars):
    """Mean product of the standardized specific returns of a reporting stock and a stock of its industry on an ordinary bar."""
    z = np.clip(fitted.standardized_specific_returns().to_numpy(), -6.0, 6.0)
    industry = truth["industry"].reindex(fitted.assets_).to_numpy()
    total, pairs = 0.0, 0
    for t in np.flatnonzero(bars["event"].any(axis=1)):
        reporting = bars["event"][t] & np.isfinite(z[t])
        others = bars["ordinary"][t] & np.isfinite(z[t])
        for label in np.unique(industry[reporting]):
            a, b = z[t, reporting & (industry == label)], z[t, others & (industry == label)]
            total += a.sum() * b.sum()
            pairs += len(a) * len(b)
    return total / pairs


def _ordinary_variance(fitted, truth):
    """Mean of the ordinary specific variances the model publishes over the true ones."""
    published = (fitted.specific_variances() / fitted.event_multipliers()).to_numpy()[WARM:]
    return float(np.nanmean(published / truth["specific_vol"].reindex(fitted.assets_).to_numpy()[None, :] ** 2))


def _a_close_before_events(panel, bars_ahead=1, start=300, at_least=2):
    """
    Index of a date on which several assets have their event bar `bars_ahead` bars on and no return of that bar is
    cut by `return_clip`, so that the factor returns of the bar are the returns of the pure factor portfolios.
    """
    to_go = panel["bars_to_event"].unstack().to_numpy()
    ret = panel["ret"].unstack().to_numpy()
    for k in range(start, len(to_go) - bars_ahead):
        reporting = to_go[k] == bars_ahead if bars_ahead else to_go[k - 1] == 1
        if reporting.sum() < at_least:
            continue
        r = ret[k + bars_ahead]
        spread = np.abs(r - np.median(r))
        if spread.max() < 10.0 * 1.4826 * np.median(spread):
            return k, reporting
    raise AssertionError("no such date in the panel")


def _share_of_the_weights(fitted, date, reporting):
    """Share of the reporting assets in the absolute weights of the pure factor portfolios."""
    P = fitted.pure_factor_portfolios(date)
    picked = reporting[fitted.assets_.get_indexer(P.columns)]
    return float(np.abs(P.to_numpy()[:, picked]).sum() / np.abs(P.to_numpy()).sum())


# ------------------------------------------------------------------------------------------- what the option is
def test_the_weights_are_on_by_default_and_off_leaves_the_regressions_alone(market):
    panel, _, off, on, _ = market
    assert FactorRiskModel(style_factors=STYLES).event_weights is True
    plain = FactorRiskModel(**MODEL).fit(panel)
    # without the weights the calendar moves specific risk and nothing else: the model of before, element by element
    assert np.array_equal(plain.factor_returns_.to_numpy(), off.factor_returns_.to_numpy(), equal_nan=True)
    assert np.array_equal(plain.specific_returns_.to_numpy(), off.specific_returns_.to_numpy(), equal_nan=True)
    assert np.array_equal(plain.t_stats_.to_numpy(), off.t_stats_.to_numpy(), equal_nan=True)
    assert np.array_equal(plain.regime_multiplier_["factor"].to_numpy(), off.regime_multiplier_["factor"].to_numpy())
    for date in (panel.index.levels[0][300], panel.index.levels[0][-1]):
        assert np.array_equal(plain.factor_covariance(date).to_numpy(), off.factor_covariance(date).to_numpy())
        assert np.array_equal(plain.exposures(date).to_numpy(), off.exposures(date).to_numpy())
        assert plain.pure_factor_portfolios(date).equals(off.pure_factor_portfolios(date))
    assert not np.allclose(plain.specific_variances().to_numpy(), off.specific_variances().to_numpy(), equal_nan=True)
    # with them the factor returns are other estimates of the same factors, and the exposures are the same
    moved = on.factor_returns_.to_numpy()[WARM:] - off.factor_returns_.to_numpy()[WARM:]
    assert np.abs(moved).max() > 1e-4
    for name in on.factors_:
        assert np.corrcoef(on.factor_returns_[name].to_numpy()[WARM:], off.factor_returns_[name].to_numpy()[WARM:])[0, 1] > 0.9, name
    assert np.array_equal(on.exposures(panel.index.levels[0][-1]).to_numpy(), off.exposures(panel.index.levels[0][-1]).to_numpy())
    for value in ("yes", 1, None):
        with pytest.raises(ValueError, match="event_weights"):
            FactorRiskModel(style_factors=STYLES, event_weights=value)


def test_without_events_the_weights_change_nothing(short):
    plain = FactorRiskModel(**MODEL).fit(short)
    dates = short.index.levels[0]

    def same(fitted):
        assert np.array_equal(plain.factor_returns_.to_numpy(), fitted.factor_returns_.to_numpy(), equal_nan=True)
        assert np.array_equal(plain.specific_returns_.to_numpy(), fitted.specific_returns_.to_numpy(), equal_nan=True)
        assert np.array_equal(plain.specific_variances().to_numpy(), fitted.specific_variances().to_numpy(), equal_nan=True)
        for date in (dates[200], dates[-1]):
            assert np.array_equal(plain.factor_covariance(date).to_numpy(), fitted.factor_covariance(date).to_numpy())
            assert plain.pure_factor_portfolios(date).equals(fitted.pure_factor_portfolios(date))

    # no calendar: the setting is not looked at
    same(FactorRiskModel(event_weights=False, **MODEL).fit(short))
    # a calendar that marks no event: every multiple is 1 and every weight is the ordinary one
    silent = short.assign(bars_to_event=np.nan)
    same(FactorRiskModel(**CALENDAR).fit(silent))
    # also where the model has no other reason to run its regressions twice
    quiet = FactorRiskModel(bias_correction=False, **CALENDAR).fit(silent)
    bare = FactorRiskModel(bias_correction=False, **MODEL).fit(short)
    assert np.array_equal(bare.factor_returns_.to_numpy(), quiet.factor_returns_.to_numpy(), equal_nan=True)
    assert np.array_equal(bare.factor_covariance(dates[-1]).to_numpy(), quiet.factor_covariance(dates[-1]).to_numpy())


# --------------------------------------------------------------------------------------------- the regressions
def test_a_reporting_asset_all_but_leaves_the_regression_of_its_event_bar(market):
    panel, _, off, on, _ = market
    dates = panel.index.levels[0]
    k, reporting = _a_close_before_events(panel, start=700)
    # its weight is divided by a multiple near 16, so it holds a small part of what it held
    assert _share_of_the_weights(on, dates[k], reporting) < 0.2 * _share_of_the_weights(off, dates[k], reporting)
    # the portfolios are still the pure factor portfolios: unit exposure to their own style, none to the others ...
    P = on.pure_factor_portfolios(dates[k])
    B = on.exposures(dates[k]).loc[P.columns]
    assert np.allclose(P.loc[STYLES].to_numpy() @ B[STYLES].to_numpy(), np.eye(len(STYLES)), atol=1e-8)
    assert np.allclose(P.loc[STYLES].to_numpy() @ B[on.factor_groups_["industry"]].to_numpy(), 0.0, atol=1e-8)
    assert np.allclose(P.loc[STYLES].sum(axis=1), 0.0, atol=1e-8) and abs(P.loc["market"].sum() - 1.0) < 1e-8
    # ... and their returns over the next bar are its factor returns
    r = panel["ret"].unstack().loc[dates[k + 1], P.columns].to_numpy()
    assert np.allclose(P.to_numpy() @ r, on.factor_returns_.loc[dates[k + 1]].to_numpy(), atol=1e-10)
    # an asset that reported today is in the window too: on the bar after, its weight is halved (the multiple is 2)
    today = (panel["bars_to_event"].unstack().to_numpy()[k] == 63)
    if today.any():
        ratio = _share_of_the_weights(on, dates[k], today) / _share_of_the_weights(off, dates[k], today)
        assert 0.3 < ratio < 0.8


def test_the_factor_returns_are_closer_to_the_truth(market, small):
    for name, (_, truth, off, on, _), bound in (("200 stocks", market, 0.95), ("40 stocks", small, 0.97)):
        for kind in ("market", "industry", "style"):
            # 9% less error on average in either market (12 seeds: 0.88 to 0.95 of the error without the weights)
            assert _factor_error(on, truth, kind) < bound * _factor_error(off, truth, kind), (name, kind)


def test_a_reporting_assets_return_is_no_longer_spread_over_the_others(market, small):
    cases = (("200 stocks", market, dict(ordinary=0.90, event=0.75, pair_off=-0.07, pair_on=-0.02, variance=0.993)),
             ("40 stocks", small, dict(ordinary=0.93, event=0.60, pair_off=-0.20, pair_on=-0.08, variance=0.975)))
    for name, (_, truth, off, on, bars), bound in cases:
        # the specific returns of the other assets hold less of it, and the reporting asset's own is closer to the truth
        assert _specific_error(on, truth, bars["ordinary"]) < bound["ordinary"] * _specific_error(off, truth, bars["ordinary"]), name
        assert _specific_error(on, truth, bars["event"]) < bound["event"] * _specific_error(off, truth, bars["event"]), name
        # with ordinary weights the regression takes part of a reporting asset's return for its industry's, and the
        # specific returns of its peers move against it; with event weights they are all but unrelated, as they are
        assert _reporting_with_a_peer(off, truth, bars) < bound["pair_off"], name
        assert bound["pair_on"] < _reporting_with_a_peer(on, truth, bars) < 0.02, name
        # and the variance of an ordinary bar no longer holds a share of the other assets' event bars
        assert _ordinary_variance(on, truth) < bound["variance"] * _ordinary_variance(off, truth), name


def test_the_forecasts_stay_calibrated_with_and_without_the_weights(market, small):
    _, truth, off, on, bars = market
    for name, fitted in (("off", off), ("on", on)):
        for kind in ("event", "after"):
            assert 0.94 < _bias(fitted, bars[kind]) < 1.06, (name, kind)
        assert 0.97 < _bias(fitted, bars["ordinary"]) < 1.03, name
        last = fitted.event_multiplier_.iloc[-1]
        assert 0.8 < last[0] / truth["event_multiples"].mean() < 1.2, name
        assert 1.7 < fitted.event_multiplier_.iloc[WARM:][1].mean() < 2.3, name
    # in a universe of 40 a reporting asset has a sixth of the say in what the regression takes for its own factors:
    # the multipliers have to be read through the weights the regression used, and the forecasts hold
    _, truth, off, on, bars = small
    assert 0.88 < _bias(on, bars["event"]) < 1.08 and 0.93 < _bias(on, bars["after"]) < 1.09
    assert 0.97 < _bias(on, bars["ordinary"]) < 1.04
    assert 0.8 < on.event_multiplier_.iloc[-1][0] / truth["event_multiples"].mean() < 1.15
    assert 1.5 < on.event_multiplier_.iloc[WARM:][1].mean() < 2.4


def test_the_sampling_error_uses_variances_measured_with_the_weights(small):
    """
    The correction of the factor covariance for sampling error needs the variance of every asset on the bar. With
    ordinary weights a regression spreads a reporting asset's return over the residuals of the others, so variances
    read off those residuals are too high: by a twentieth in this market, and the correction with them. The model
    therefore measures them a second time, on the residuals of regressions that know the calendar, and those are
    the ordinary variances it publishes.
    """
    _, _, off, on, _ = small
    published = (on.specific_variances() / on.event_multipliers()).to_numpy()[WARM:]
    assert abs(float(np.nanmean(on._weight_var[WARM:] / published)) - 1.0) < 0.01
    # the factor variances stay those of the same factors (12 seeds: 0.92 to 1.08 of the ones without the weights)
    dates = on.dates_[WARM::25]
    ratio = np.mean([np.diag(on.factor_covariance(d).to_numpy()) / np.diag(off.factor_covariance(d).to_numpy()) for d in dates])
    assert 0.85 < ratio < 1.15


# ------------------------------------------------------------------------------------------------ the settings
@pytest.mark.parametrize("lag", [0, 2])
def test_the_lag_of_the_exposures_sets_the_bar_the_weights_are_for(short, lag):
    dates = short.index.levels[0]
    off = FactorRiskModel(exposure_lag=lag, event_weights=False, **CALENDAR).fit(short)
    on = FactorRiskModel(exposure_lag=lag, **CALENDAR).fit(short)
    # the weights of a date are for the bar `lag` bars on: the assets that report on that bar give theirs up
    k, reporting = _a_close_before_events(short, bars_ahead=lag)
    assert _share_of_the_weights(on, dates[k], reporting) < 0.25 * _share_of_the_weights(off, dates[k], reporting)
    P = on.pure_factor_portfolios(dates[k])
    r = short["ret"].unstack().loc[dates[k + lag], P.columns].to_numpy()
    assert np.allclose(P.to_numpy() @ r, on.factor_returns_.loc[dates[k + lag]].to_numpy(), atol=1e-10)
    # only the assets for which that bar is in an event window: what the weights are divided by is 1 for all the others
    divided_by = on._d.event_scale[k]
    inside = np.isfinite(on.event_offsets().to_numpy()[k + lag])
    assert inside[reporting].all() and (~inside).sum() > inside.sum()
    assert np.array_equal(divided_by[~inside], np.ones(int((~inside).sum())))
    assert np.median(divided_by[reporting]) > 5.0
    event = on.event_offsets().to_numpy() == 0
    event[:200] = False
    assert 0.85 < _bias(on, event) < 1.15


@pytest.mark.parametrize("setting", [
    dict(regression_weights="equal"),
    dict(regression_weights="inv_specific_var"),
    dict(bias_correction=False),
    dict(dof_adjust=False),
    dict(horizon=5),
])
def test_every_setting_of_the_regressions_takes_the_multiple(short, setting):
    dates = short.index.levels[0]
    off = FactorRiskModel(event_weights=False, **CALENDAR, **setting).fit(short)
    on = FactorRiskModel(**CALENDAR, **setting).fit(short)
    k, reporting = _a_close_before_events(short)
    assert _share_of_the_weights(on, dates[k], reporting) < 0.25 * _share_of_the_weights(off, dates[k], reporting)
    if "horizon" in setting:
        # the weights are for one bar whatever the horizon of the forecasts: the regressions are those of horizon 1
        one = FactorRiskModel(**CALENDAR).fit(short)
        assert np.array_equal(one.factor_returns_.to_numpy(), on.factor_returns_.to_numpy(), equal_nan=True)
    else:
        event = on.event_offsets().to_numpy() == 0
        event[:200] = False
        assert 0.85 < _bias(on, event) < 1.15


def test_a_forecast_with_the_weights_uses_nothing_later(short):
    dates = short.index.levels[0]
    full = FactorRiskModel(**CALENDAR).fit(short)
    cut = dates[330]
    part = FactorRiskModel(**CALENDAR).fit(short[short.index.get_level_values(0) <= cut])
    # the weights of a date come from the multipliers and the calendar of that date: no regression changes afterwards
    assert np.array_equal(full.factor_returns_.loc[:cut].to_numpy(), part.factor_returns_.to_numpy(), equal_nan=True)
    assert np.array_equal(full.specific_returns_.loc[:cut].to_numpy(), part.specific_returns_.to_numpy(), equal_nan=True)
    assert np.array_equal(full.specific_variances().loc[:cut].to_numpy(), part.specific_variances().to_numpy(), equal_nan=True)
    assert np.array_equal(full.event_multiplier_.loc[:cut].to_numpy(), part.event_multiplier_.to_numpy())
    assert np.array_equal(full.factor_covariance(cut).to_numpy(), part.factor_covariance(cut).to_numpy())
    assert full.pure_factor_portfolios(cut).equals(part.pure_factor_portfolios(cut))
