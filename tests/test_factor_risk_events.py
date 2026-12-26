"""
Tests of the specific risk of scheduled events: `FactorRiskModel(event_col=...)`, the calendar helpers of
`factorlab.risk.events` and the events of the simulated market.

They run on simulated markets (`factorlab.risk.simulate_factor_panel`) where every stock reports each 63
bars and the variance of its specific return on that bar is a known multiple of an ordinary bar's.
Thresholds were chosen to hold for any random seed, not only for `SEED` (12 seeds were run).
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from factorlab.risk import FactorRiskModel, bars_to_next_event, reaction_dates, simulate_factor_panel

SEED = 11
STYLES = ["style0", "style1", "style2"]
MODEL = dict(style_factors=STYLES, industry_col="industry", weight_col="mkt_cap")
EVENTS = dict(event_every=63, event_multiple=16.0, event_after=2.0, event_spread=0.5)
WARM = 250          # bars before the forecasts are scored


def _bias(fitted, mask):
    z = fitted.standardized_specific_returns().to_numpy()
    picked = z[mask & np.isfinite(z)]
    return float(np.sqrt(np.mean(picked ** 2)))


@pytest.fixture(scope="module")
def market():
    """A market with events, a model that does not know the calendar and one that does."""
    panel, truth = simulate_factor_panel(n_dates=1000, n_assets=200, seed=SEED, **EVENTS)
    plain = FactorRiskModel(**MODEL).fit(panel)
    aware = FactorRiskModel(event_col="bars_to_event", **MODEL).fit(panel)
    event = truth["event_bars"].to_numpy()
    after = np.zeros_like(event)
    after[1:] = event[:-1]
    after &= ~event
    scored = np.ones_like(event)
    scored[:WARM] = False
    return panel, truth, plain, aware, {"event": event & scored, "after": after & scored, "ordinary": ~event & ~after & scored}


# ----------------------------------------------------------------------------------------- the simulated market
def test_the_simulated_events_are_what_they_say():
    kw = dict(n_dates=300, n_assets=40, seed=SEED)
    base, base_truth = simulate_factor_panel(**kw)
    panel, truth = simulate_factor_panel(**kw, **EVENTS)
    assert "bars_to_event" not in base.columns and not base_truth["event_bars"].to_numpy().any()
    event = truth["event_bars"].to_numpy()
    assert set(event.sum(axis=0)) <= {4, 5}                                   # one event every 63 bars
    ratio = (truth["specific_returns"] / base_truth["specific_returns"]).to_numpy() ** 2
    multiples = np.broadcast_to(truth["event_multiples"].to_numpy(), event.shape)
    assert np.allclose(ratio[event], multiples[event])                        # the same shocks, scaled on the event bar
    after = np.zeros_like(event)
    after[1:] = event[:-1]
    assert np.allclose(ratio[after & ~event], 2.0)
    assert np.allclose(ratio[1:][~(event | after)[1:]], 1.0)
    assert truth["event_multiples"].std() > 0.0 and abs(truth["event_multiples"].mean() / 16.0 - 1.0) < 0.35
    # the column counts the bars to the next event bar: 1 on the bar before it, the period on the bar itself
    to_go = panel["bars_to_event"].unstack().to_numpy()
    t, i = np.nonzero(event)
    assert np.all(to_go[t[t > 0] - 1, i[t > 0]] == 1) and np.all(to_go[t, i] == 63)
    assert to_go.min() == 1 and to_go.max() == 63
    with pytest.raises(ValueError, match="event_every"):
        simulate_factor_panel(n_dates=50, n_assets=40, event_every=2)
    with pytest.raises(ValueError, match="event_multiple"):
        simulate_factor_panel(n_dates=50, n_assets=40, event_every=20, event_multiple=0.0)


# ------------------------------------------------------------------------------------------------- the model
def test_the_calendar_moves_specific_risk_and_nothing_else(market):
    panel, _, plain, aware, _ = market
    assert np.array_equal(plain.factor_returns_.to_numpy(), aware.factor_returns_.to_numpy(), equal_nan=True)
    assert np.array_equal(plain.specific_returns_.to_numpy(), aware.specific_returns_.to_numpy(), equal_nan=True)
    assert np.array_equal(plain.regime_multiplier_["factor"].to_numpy(), aware.regime_multiplier_["factor"].to_numpy())
    for date in (panel.index.levels[0][300], panel.index.levels[0][-1]):
        assert np.array_equal(plain.factor_covariance(date).to_numpy(), aware.factor_covariance(date).to_numpy())
        assert np.array_equal(plain.exposures(date).to_numpy(), aware.exposures(date).to_numpy())
    assert not np.allclose(plain.specific_variances().to_numpy(), aware.specific_variances().to_numpy(), equal_nan=True)
    assert plain.event_multiplier_ is None
    with pytest.raises(ValueError, match="event_col"):
        plain.event_offsets()
    with pytest.raises(ValueError, match="event_col"):
        plain.event_multipliers()


def test_a_calendar_without_events_changes_nothing(market):
    panel, _, plain, _, _ = market
    silent = panel.assign(bars_to_event=np.nan)
    fitted = FactorRiskModel(event_col="bars_to_event", **MODEL).fit(silent)
    assert np.array_equal(plain.specific_variances().to_numpy(), fitted.specific_variances().to_numpy(), equal_nan=True)
    assert np.array_equal(plain.standardized_specific_returns().to_numpy(), fitted.standardized_specific_returns().to_numpy(),
                          equal_nan=True)
    assert np.all(np.nan_to_num(fitted.event_multipliers().to_numpy(), nan=1.0) == 1.0)
    assert fitted.event_offsets().isna().all().all()
    assert np.all(fitted.event_multiplier_.to_numpy() == 1.0)


def test_event_bars_get_a_forecast_of_their_own(market):
    _, _, plain, aware, bars = market
    # without the calendar the event bars are far under-predicted and the ordinary bars pay for them
    assert _bias(plain, bars["event"]) > 2.8 and _bias(plain, bars["after"]) > 1.15 and _bias(plain, bars["ordinary"]) < 0.96
    for kind in ("event", "after"):
        assert 0.94 < _bias(aware, bars[kind]) < 1.06, kind
    assert 0.97 < _bias(aware, bars["ordinary"]) < 1.03
    # the model's own split of the bars is the true one
    place = aware.event_offsets().to_numpy()
    assert np.array_equal(place[WARM:] == 0, bars["event"][WARM:]) and np.array_equal(place[WARM:] == 1, bars["after"][WARM:])


def test_the_common_multipliers_find_the_true_multiples(market):
    _, truth, _, aware, _ = market
    common = aware.event_multiplier_
    assert list(common.columns) == [-1, 0, 1, 2, 3, 4, 5] and common.columns.name == "bar"     # the default window
    assert np.all(common.iloc[0].to_numpy() == 1.0)                           # nothing seen yet
    last = common.iloc[-1]
    assert 0.8 < last[0] / truth["event_multiples"].mean() < 1.2
    assert 1.7 < last[1] < 2.3
    assert last[[-1, 2, 3, 4, 5]].between(0.85, 1.15).all()                   # nothing happens on those bars of this market


def test_an_assets_own_multiplier_follows_its_own_events(market):
    panel, truth, _, aware, _ = market
    inside = aware.event_multipliers().to_numpy()
    place = aware.event_offsets().to_numpy()
    true = truth["event_multiples"].to_numpy()
    own = np.full(len(true), np.nan)
    for a in range(len(true)):
        rows = np.flatnonzero(place[1:, a] == 0)            # the forecast of row t carries the multiplier of bar t + 1
        own[a] = inside[rows[-1], a]
    assert np.corrcoef(np.log(own), np.log(true))[0, 1] > 0.55
    # without shrinkage towards its own history every asset gets the common multiplier
    pooled = FactorRiskModel(event_col="bars_to_event", event_shrinkage=None, **MODEL).fit(panel)
    inside = pooled.event_multipliers().to_numpy()
    place = pooled.event_offsets().to_numpy()
    common = pooled.event_multiplier_.to_numpy()
    for bar, column in ((-1, 0), (0, 1), (1, 2), (2, 3), (5, 6)):
        t, a = np.nonzero(place[1:] == bar)
        assert len(t) and np.allclose(inside[t, a], common[t, column])


def test_an_event_bar_leaves_no_trace_in_the_ordinary_variance(market):
    _, _, plain, aware, bars = market
    t, a = np.nonzero(bars["event"][:-3])
    jump = {}
    for name, fitted in (("plain", plain), ("aware", aware)):
        ordinary = fitted.specific_variances().to_numpy()
        if name == "aware":
            ordinary = ordinary / fitted.event_multipliers().to_numpy()
        jump[name] = float(np.nanmean(ordinary[t + 1, a] / ordinary[t - 2, a]))   # after the window against before it
    assert jump["plain"] > 1.05                      # one squared return of 16 variances lifts the average by 8%
    assert abs(jump["aware"] - 1.0) < 0.01
    # and the regime adjustment no longer reads the events of the day as a rise in volatility
    assert aware.regime_multiplier_["specific"].iloc[WARM:].std() < plain.regime_multiplier_["specific"].iloc[WARM:].std()


def test_the_bars_around_an_event_bar_still_count_for_the_ordinary_variance(market):
    """A large return the bar after an event raises the variance of the asset's ordinary bars; on the event bar it does not."""
    panel, truth, _, aware, _ = market
    dates = panel.index.levels[0]
    event = truth["event_bars"]
    asset = event.columns[7]
    t0 = int(np.flatnonzero(event[asset].to_numpy()[WARM:])[0]) + WARM         # its first event bar after the warm-up
    size = 8.0 * float(truth["specific_vol"][asset])

    def ordinary(fitted):
        return (fitted.specific_variances()[asset] / fitted.event_multipliers()[asset]).to_numpy()[t0 + 3:t0 + 20]

    change = {}
    for bar in (0, 1):
        moved = panel.copy()
        moved.loc[(dates[t0 + bar], asset), "ret"] += size
        refit = FactorRiskModel(event_col="bars_to_event", **MODEL).fit(moved)
        change[bar] = float(np.mean(ordinary(refit) / ordinary(aware))) - 1.0
    assert abs(change[0]) < 0.01          # the event bar is no sample of an ordinary bar
    assert change[1] > 0.04               # the bar after it is one, once its multiple (2) is taken out
    # so a long window costs an asset none of its history: every bar after the event bar is a sample
    long = FactorRiskModel(event_col="bars_to_event", event_window=(0, 20), **MODEL).fit(panel)
    multipliers = long.event_multiplier_.iloc[WARM:].mean()
    assert 1.7 < multipliers[1] < 2.3 and multipliers[range(2, 21)].between(0.85, 1.15).all()
    ratio = (long.specific_variances() / long.event_multipliers()).to_numpy()[WARM:] / (
        aware.specific_variances() / aware.event_multipliers()).to_numpy()[WARM:]
    assert abs(float(np.nanmean(ratio)) - 1.0) < 0.03 and float(np.nanstd(ratio)) < 0.03


def test_the_forecast_of_a_date_knows_what_the_calendar_knew(market):
    panel, _, _, aware, _ = market
    dates = panel.index.levels[0]
    # a date late in the sample on which some assets report on the next bar
    reporting_next = (panel["bars_to_event"].unstack() == 1).sum(axis=1).to_numpy()
    k = 700 + int(np.argmax(reporting_next[700:] >= 2))
    cut, day_before = dates[k], dates[k - 1]
    part = FactorRiskModel(event_col="bars_to_event", **MODEL).fit(panel[panel.index.get_level_values(0) <= cut])
    # no later return and no later row of the calendar enters a forecast
    assert np.array_equal(aware.specific_variances().loc[:cut].to_numpy(), part.specific_variances().to_numpy(), equal_nan=True)
    assert np.array_equal(aware.event_multiplier_.loc[:cut].to_numpy(), part.event_multiplier_.to_numpy())
    # on its last date the model marks the assets that report on the next bar, which is not in the panel
    to_go = panel["bars_to_event"].xs(cut, level=0)
    inside = part.event_multipliers().loc[cut]
    assert (to_go == 1).sum() >= 2
    assert (inside[to_go == 1] > 3.0).all() and (inside[(to_go > 2) & (to_go < 58)] == 1.0).all()
    assert (inside[to_go == 63] > 1.2).all() and (inside[to_go == 63] < 3.0).all()      # the bar after today's event
    assert ((inside[to_go == 2] > 0.8) & (inside[to_go == 2] < 1.25)).all()             # the bar before one: nothing there
    # and their specific variance is the ordinary one times that multiple: with each day's multiple taken out,
    # the variance of the day and of the day before are the same but for one more return
    reporting = to_go.index[(to_go == 1).to_numpy()]
    earlier = part.event_multipliers().loc[day_before]
    ordinary = (part.specific_variance(cut, reporting) / inside[reporting]) / (
        part.specific_variance(day_before, reporting) / earlier[reporting])
    assert np.allclose(ordinary, 1.0, atol=0.15)
    assert (part.specific_variance(cut, reporting) / part.specific_variance(day_before, reporting) > 2.5).all()
    cov = part.covariance(cut)
    assert np.allclose(np.diag(cov.loc[reporting, reporting]) - np.diag(part.covariance(day_before).loc[reporting, reporting]),
                       part.specific_variance(cut, reporting) - part.specific_variance(day_before, reporting), rtol=0.05, atol=1e-6)


def test_a_horizon_spreads_an_event_over_its_bars(market):
    panel, _, _, _, _ = market
    narrow = dict(event_col="bars_to_event", event_shrinkage=None, event_window=(0, 1), **MODEL)
    one = FactorRiskModel(**narrow).fit(panel)
    week = FactorRiskModel(horizon=5, **narrow).fit(panel)
    assert np.array_equal(one.event_multiplier_.to_numpy(), week.event_multiplier_.to_numpy())   # the same multipliers
    date = panel.index.levels[0][-1]
    to_go = panel["bars_to_event"].xs(date, level=0)
    m0, m1 = one.event_multiplier_.loc[date, 0], one.event_multiplier_.loc[date, 1]
    inside = week.event_multipliers().loc[date]
    expected = pd.Series(1.0, index=to_go.index)
    expected[to_go <= 4] = 1.0 + ((m0 - 1.0) + (m1 - 1.0)) / 5.0          # the event bar and the bar after it
    expected[to_go == 5] = 1.0 + (m0 - 1.0) / 5.0                         # the event bar is the last of the five
    expected[to_go == 63] = 1.0 + (m1 - 1.0) / 5.0                        # today was the event bar
    assert np.allclose(inside, expected)
    # a model without a market factor may have a horizon once it has a calendar
    FactorRiskModel(style_factors=STYLES, market_factor=False, event_col="bars_to_event", horizon=5)
    with pytest.raises(ValueError, match="horizon"):
        FactorRiskModel(style_factors=STYLES, market_factor=False, horizon=5)


def test_a_horizon_longer_than_the_gap_between_two_events_warns(market):
    panel, _, _, _, _ = market
    short = panel[panel.index.get_level_values(0) <= panel.index.levels[0][200]]
    with pytest.warns(UserWarning, match="events of an asset are 63 bars apart"):
        FactorRiskModel(event_col="bars_to_event", horizon=64, **MODEL).fit(short)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        FactorRiskModel(event_col="bars_to_event", horizon=63, **MODEL).fit(short)


def test_the_window_sets_which_bars_have_a_multiplier(market):
    panel, _, _, aware, bars = market
    place = aware.event_offsets().to_numpy()                             # the default: one bar before, five after
    t, a = np.nonzero(bars["event"][:-6])
    assert np.all(place[t - 1, a] == -1) and np.all(place[t, a] == 0) and np.all(place[t + 5, a] == 5)
    assert np.isnan(place[t + 6, a]).all() and np.isnan(place[t - 2, a]).all()
    narrow = FactorRiskModel(event_col="bars_to_event", event_window=(0, 1), **MODEL).fit(panel)
    assert list(narrow.event_multiplier_.columns) == [0, 1]
    assert np.isnan(narrow.event_offsets().to_numpy()[t - 1, a]).all()
    for kind in ("event", "after"):
        assert 0.94 < _bias(narrow, bars[kind]) < 1.06, kind
    alone = FactorRiskModel(event_col="bars_to_event", event_window=(0, 0), **MODEL).fit(panel)
    assert list(alone.event_multiplier_.columns) == [0]
    assert _bias(alone, bars["after"]) > 1.15                             # the bar after is an ordinary bar to this model


def test_gaps_and_a_changed_date(market):
    panel, truth, _, _, _ = market
    dates = panel.index.levels[0]
    event = truth["event_bars"]
    asset = event.columns[0]
    when = np.flatnonzero(event[asset].to_numpy())
    first, second, third = when[5], when[6], when[7]
    changed = panel.copy()
    # 1. no row on the bar before an event: the bar scheduled two bars before still counts
    changed = changed.drop(index=(dates[first - 1], asset))
    # 2. the day before, the event is put off by three bars
    changed.loc[(dates[second - 1], asset), "bars_to_event"] = 4.0
    changed.loc[(dates[second], asset), "bars_to_event"] = 3.0
    changed.loc[(dates[second + 1], asset), "bars_to_event"] = 2.0
    changed.loc[(dates[second + 2], asset), "bars_to_event"] = 1.0
    # 3. the calendar goes silent before an event: no event bar
    changed.loc[(dates[third - 1], asset), "bars_to_event"] = np.nan
    fitted = FactorRiskModel(event_col="bars_to_event", **MODEL).fit(changed)
    place = fitted.event_offsets()[asset]
    assert place.iloc[first] == 0 and place.iloc[first + 1] == 1
    assert place.iloc[second + 3] == 0 and place.iloc[second + 4] == 1
    assert place.iloc[second] != 0 and place.iloc[second + 2] == -1          # the bar it was first set for is no event bar
    assert place.iloc[third] != 0


def test_the_multipliers_learn_from_every_event_of_the_first_year():
    """
    An event bar stays out of an asset's variance and is still part of its history. Counted as missing, it made an asset
    that had reported younger than the model: it got a structural stand-in, and none of its later events was learned from
    until bar 252 (the multiplier stood still from bar 70 on when two assets had no calendar).
    """
    panel, _ = simulate_factor_panel(n_dates=260, n_assets=120, seed=SEED, **EVENTS)
    names = panel.index.levels[1]
    panel.loc[(slice(None), list(names[:2])), "bars_to_event"] = np.nan             # two assets without a calendar
    fitted = FactorRiskModel(event_col="bars_to_event", **MODEL).fit(panel)
    own = FactorRiskModel(event_col="bars_to_event", specific_structural=False, **MODEL).fit(panel)
    # every asset is as old as the model, so nobody needs a stand-in and the two models are the same one
    assert np.allclose(fitted.event_multiplier_.to_numpy(), own.event_multiplier_.to_numpy())
    assert np.allclose(fitted.specific_variances().to_numpy()[WARM:], own.specific_variances().to_numpy()[WARM:], equal_nan=True)
    # the events of the second quarter and later move the multiplier by more than its decay between two bars (never, before)
    common = fitted.event_multiplier_[0].to_numpy()
    assert (np.abs(np.diff(np.log(common[70:250]))) > 0.004).mean() > 0.25


def test_an_event_on_a_bar_without_a_return_moves_to_the_return_that_spans_it():
    panel, truth = simulate_factor_panel(n_dates=700, n_assets=120, seed=SEED, event_every=63, event_multiple=16.0, event_after=1.0)
    event = truth["event_bars"]
    hole = event & (np.random.default_rng(1).random(event.shape) < 0.05)            # one event bar in twenty has no row
    marked = hole.stack()
    gappy = panel.drop(columns="ret").drop(index=marked.index[marked.to_numpy()])
    kw = dict(event_col="bars_to_event", price_col="close", **MODEL)
    after_hole = np.zeros(hole.shape, dtype=bool)
    after_hole[1:] = hole.to_numpy()[:-1]
    fitted = FactorRiskModel(max_stale_bars=3, **kw).fit(gappy)
    place = fitted.event_offsets().to_numpy()
    assert after_hole.sum() > 20 and np.all(place[after_hole] == 0)                 # the return over the gap has the event in it
    two_later = np.zeros_like(after_hole)
    two_later[1:] = after_hole[:-1]
    assert np.all(place[two_later] == 1)
    assert 0.85 < fitted.event_multiplier_.iloc[-1][1] < 1.2                        # 1.4 to 1.6 with the events left in the gap
    # a gap longer than the model bridges: the event is over
    asset = event.columns[0]
    bar = int(np.flatnonzero(event[asset].to_numpy())[3])
    dates = panel.index.levels[0]
    long_gap = panel.drop(columns="ret").drop(index=[(dates[bar + j], asset) for j in range(5)])
    place = FactorRiskModel(max_stale_bars=3, **kw).fit(long_gap).event_offsets()[asset].to_numpy()
    assert list(place[bar:bar + 4]) == [0.0] * 4 and np.all(place[bar + 4:bar + 8] != 0)
    # without max_stale_bars the return after a gap is not used, and the event stays where the calendar has it
    place = FactorRiskModel(**kw).fit(gappy).event_offsets().to_numpy()
    assert np.all(place[after_hole] == 1)


def test_a_calendar_that_marks_nothing_real_does_no_harm():
    """Events in the calendar and none in the returns: the multipliers stay at 1 and the forecasts where they were."""
    panel, truth = simulate_factor_panel(n_dates=1000, n_assets=200, seed=SEED)
    _, with_events = simulate_factor_panel(n_dates=50, n_assets=200, seed=SEED, event_every=63)
    marked, _ = simulate_factor_panel(n_dates=1000, n_assets=200, seed=SEED, event_every=63, event_multiple=1.0, event_after=1.0)
    assert np.array_equal(marked["ret"].to_numpy(), panel["ret"].to_numpy(), equal_nan=True)
    plain = FactorRiskModel(**MODEL).fit(panel)
    aware = FactorRiskModel(event_col="bars_to_event", **MODEL).fit(marked)
    last = aware.event_multiplier_.iloc[-1]
    assert 0.85 < last[0] < 1.15 and 0.85 < last[1] < 1.15
    z_plain, z_aware = (m.standardized_specific_returns().to_numpy()[WARM:] for m in (plain, aware))
    ok = np.isfinite(z_plain) & np.isfinite(z_aware)
    assert abs(np.sqrt(np.mean(z_aware[ok] ** 2)) - np.sqrt(np.mean(z_plain[ok] ** 2))) < 0.01
    assert with_events is not None


def test_what_the_model_refuses(market):
    panel, _, _, _, _ = market
    with pytest.raises(ValueError, match="event_window"):
        FactorRiskModel(style_factors=STYLES, event_col="bars_to_event", event_window=(0, -1))
    with pytest.raises(ValueError, match="event_window"):
        FactorRiskModel(style_factors=STYLES, event_col="bars_to_event", event_window=3)
    with pytest.raises(ValueError, match="event_half_life"):
        FactorRiskModel(style_factors=STYLES, event_col="bars_to_event", event_half_life=0.0)
    with pytest.raises(ValueError, match="event_shrinkage"):
        FactorRiskModel(style_factors=STYLES, event_col="bars_to_event", event_shrinkage=0.0)
    with pytest.raises(ValueError, match="missing column"):
        FactorRiskModel(event_col="no_such_column", **MODEL).fit(panel)
    with pytest.raises(ValueError, match="whole numbers"):
        FactorRiskModel(event_col="bars_to_event", **MODEL).fit(panel.assign(bars_to_event=panel["bars_to_event"] + 0.5))
    # a flag in place of a count of bars: every bar would be an event bar
    with pytest.raises(ValueError, match="more than half"):
        FactorRiskModel(event_col="bars_to_event", **MODEL).fit(panel.assign(bars_to_event=1.0))


# -------------------------------------------------------------------------------------------- the calendar helpers
def test_reaction_dates_follow_the_close_and_the_sessions():
    sessions = pd.bdate_range("2024-01-01", "2024-01-31").drop(pd.Timestamp("2024-01-15"))      # Monday 15 is a holiday
    times = pd.Series(
        pd.to_datetime(["2024-01-09 07:30", "2024-01-09 16:00", "2024-01-09 15:59", "2024-01-12 17:00", "2024-01-13 10:00",
                        "2024-01-15 08:00", "2024-01-31 15:59", "2024-01-31 16:30", "2024-02-03 09:00", None]),
        index=list("AABBCCDDEE"))
    got = reaction_dates(times, sessions)
    want = ["2024-01-09", "2024-01-10", "2024-01-09", "2024-01-16", "2024-01-16", "2024-01-16", "2024-01-31", "2024-02-01",
            "2024-02-05", None]
    assert list(got.index) == list(times.index) and got.name == "reaction_date"
    assert got.iloc[:-1].dt.strftime("%Y-%m-%d").tolist() == want[:-1] and pd.isna(got.iloc[-1])
    # without sessions: business days, so the holiday is not known
    plain = reaction_dates(times)
    assert plain.iloc[3:6].dt.strftime("%Y-%m-%d").tolist() == ["2024-01-15"] * 3
    # another close: a release at 17:00 is before the close of a market that closes at 17:30
    assert reaction_dates(pd.Series(pd.to_datetime(["2024-01-12 17:00"])), sessions, close="17:30").iloc[0] == pd.Timestamp("2024-01-12")
    with pytest.raises(ValueError, match="time zone"):
        reaction_dates(pd.Series(pd.to_datetime(["2024-01-09 07:30"]).tz_localize("UTC")))
    with pytest.raises(ValueError, match="HH:MM"):
        reaction_dates(times, sessions, close="4pm")
    with pytest.raises(ValueError, match="empty"):
        reaction_dates(times, sessions[:0])


def test_bars_to_next_event_counts_the_bars_of_the_panel():
    sessions = pd.bdate_range("2024-01-01", "2024-01-31").drop(pd.Timestamp("2024-01-15"))
    index = pd.MultiIndex.from_product([sessions, ["A", "B", "Z"]], names=["date", "ticker"])
    events = pd.Series(pd.to_datetime(["2024-01-09", "2024-01-10", "2024-01-15", "2024-02-01", "2024-02-05", "2023-12-01"]),
                       index=["A", "A", "B", "B", "A", "A"])
    got = bars_to_next_event(index, events)
    assert got.index.equals(index) and got.name == "bars_to_event"
    wide = got.unstack()
    assert wide.loc["2024-01-08", "A"] == 1 and wide.loc["2024-01-09", "A"] == 1          # two events on consecutive bars
    # after its last event inside the panel, A counts to the one after the panel: Thursday 1, Friday 2, Monday 5 February
    assert wide.loc["2024-01-10", "A"] == (len(sessions) - 1 - sessions.get_loc(pd.Timestamp("2024-01-10"))) + 3
    assert wide.loc["2024-01-31", "A"] == 3
    # an event dated on a day without a row (the holiday) counts at the next date of the panel
    assert wide.loc["2024-01-12", "B"] == 1 and wide.loc["2024-01-16", "B"] == 12   # eleven sessions to the last date, one more
    assert wide.loc["2024-01-31", "B"] == 1
    assert wide["Z"].isna().all()                                                           # no event for this asset
    capped = bars_to_next_event(index, events, max_bars=2).unstack()
    assert np.isnan(capped.loc["2024-01-04", "A"]) and capped.loc["2024-01-05", "A"] == 2
    with pytest.raises(TypeError, match="MultiIndex"):
        bars_to_next_event(sessions, events)
    with pytest.raises(TypeError, match="Series"):
        bars_to_next_event(index, events.to_frame())
    with pytest.raises(ValueError, match="max_bars"):
        bars_to_next_event(index, events, max_bars=0)


@pytest.mark.parametrize("zone", ["Europe/Rome", "Asia/Tokyo", "America/New_York", "UTC"])
def test_a_time_zone_does_not_move_a_date(zone):
    # midnight in Rome is the evening before in UTC: read that way, every event was marked a bar late
    sessions = pd.bdate_range("2024-01-01", "2024-01-31")
    releases = pd.Series(pd.to_datetime(["2024-01-12 07:30", "2024-01-12 18:00"]), index=["A", "B"])
    want = reaction_dates(releases, sessions)
    pd.testing.assert_series_equal(reaction_dates(releases, sessions.tz_localize(zone)), want)
    plain = bars_to_next_event(pd.MultiIndex.from_product([sessions, ["A", "B"]]), want)
    index = pd.MultiIndex.from_product([sessions.tz_localize(zone), ["A", "B"]])
    for events in (want, want.dt.tz_localize(zone)):
        assert np.array_equal(bars_to_next_event(index, events).to_numpy(), plain.to_numpy(), equal_nan=True)


def test_the_helpers_feed_the_model():
    """Release times in, a calendar column out, and the model reads the same event bars as from the simulator's column."""
    panel, truth = simulate_factor_panel(n_dates=400, n_assets=60, seed=SEED, **EVENTS)
    dates = panel.index.levels[0]
    event = truth["event_bars"]
    t, a = np.nonzero(event.to_numpy())
    # half of the releases come before the open of the event bar, half after the close of the bar before it
    early = (t + a) % 2 == 0
    stamp = np.where(early, dates[t] + pd.Timedelta(hours=7), dates[np.maximum(t - 1, 0)] + pd.Timedelta(hours=16, minutes=5))
    times = pd.Series(pd.DatetimeIndex(stamp), index=event.columns[a])
    days = reaction_dates(times, sessions=dates)
    assert np.array_equal(days.to_numpy(), dates[t].to_numpy())
    column = bars_to_next_event(panel.index, days)
    # the simulator knows the events after the panel's end, the releases do not: compare where both have a number
    both = column.notna()
    assert both.mean() > 0.8 and np.array_equal(column[both].to_numpy(), panel["bars_to_event"][both].to_numpy())
    fitted = FactorRiskModel(event_col="calendar", **MODEL).fit(panel.assign(calendar=column))
    place = fitted.event_offsets().to_numpy()
    assert np.array_equal(place[1:] == 0, event.to_numpy()[1:])
