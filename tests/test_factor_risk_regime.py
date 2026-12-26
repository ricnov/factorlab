"""The volatility regime multiplier of the factor risk model that returns to normal (``regime_persistence``)."""
import numpy as np
import pandas as pd
import pytest

from factorlab.risk import FactorRiskModel, simulate_factor_panel
from factorlab.risk.factor_model import _Regime


@pytest.fixture(scope="module")
def panel():
    out, _ = simulate_factor_panel(n_assets=60, n_dates=420, n_industries=4, seed=3)
    return out


def _fit(panel, **options):
    styles = [c for c in panel.columns if str(c).startswith("style")]
    base = dict(style_factors=styles, industry_col="industry", weight_col="mkt_cap", eigen_simulations=5, market_vol=None)
    return FactorRiskModel(**{**base, **options}).fit(panel)


def test_the_multiplier_follows_the_news_and_fades():
    r = _Regime(21, persistence=0.9, gain=0.2)
    first = r.update(6.0)                                    # five above normal: moves by a fifth, and fades by a tenth for tomorrow
    assert first == pytest.approx(1 + 0.9 * 0.2 * 5.0)
    second = r.update(None)
    assert second - 1 == pytest.approx(0.9 * (first - 1))
    month = _Regime(21, persistence=0.9, gain=0.2, horizon=21)
    days = [0.2 * 5.0 * 0.9**k for k in range(1, 22)]
    assert month.update(6.0) == pytest.approx(1 + np.mean(days))
    held = _Regime(21, persistence=1.0, gain=0.2, horizon=21)
    assert held.update(6.0) == pytest.approx(2.0) and held.update(None) == pytest.approx(2.0)


def test_the_default_is_the_exponential_average_as_before(panel):
    model = _fit(panel)
    assert model.regime_persistence is None
    lam, den, before = 0.5 ** (1 / 21), 20.0, 1.0
    news = []
    for now in model.regime_multiplier_["specific"].to_numpy()[1:]:
        if now == before:                                    # nothing was measured on that day
            continue
        news.append(now * (lam * den + 1) - lam * den * before)
        den, before = lam * den + 1, now
    # the average of squared standardized returns of each day, recovered from the multiplier
    assert len(news) > 300 and min(news) > 0.0 and np.mean(news) == pytest.approx(1.0, abs=0.15)


def test_only_the_level_of_the_variances_changes(panel):
    # without the correction for the noise of estimated factor returns, which follows the specific risk
    old = _fit(panel, bias_correction=False)
    new = _fit(panel, bias_correction=False, regime_persistence=0.95, regime_gain=0.1)
    day = old.dates_[-1]
    ratio = new.factor_covariance(day) / old.factor_covariance(day)
    k = new.regime_multiplier_.loc[day] / old.regime_multiplier_.loc[day]
    assert np.allclose(ratio, k["factor"])
    spec = new.specific_variances().loc[day] / old.specific_variances().loc[day]
    assert np.allclose(spec, k["specific"])


def test_a_longer_horizon_brings_the_multiplier_closer_to_one(panel):
    shocked = panel.copy()
    days = shocked.index.get_level_values(0).unique()
    late = shocked.index.get_level_values(0) >= days[-3]
    shocked.loc[late, "ret"] *= 4.0
    tomorrow = _fit(shocked, regime_persistence=0.9, regime_gain=0.15).regime_multiplier_.iloc[-1]
    month = _fit(shocked, regime_persistence=0.9, regime_gain=0.15, horizon=21).regime_multiplier_.iloc[-1]
    fade = (1 - 0.9**21) / (21 * 0.1)
    assert (tomorrow > 1.5).all()
    assert np.allclose(month - 1, fade * (tomorrow - 1), rtol=0.02)


def test_past_bars_are_measured_with_the_multiplier_of_one_bar_whatever_the_horizon():
    events, _ = simulate_factor_panel(n_assets=60, n_dates=420, n_industries=4, seed=3, event_every=63, event_multiple=16.0, event_spread=0.5)
    days = events.index.get_level_values(0).unique()
    events.loc[events.index.get_level_values(0) >= days[380], "ret"] *= 4.0          # a shock, so the multiplier is far from one
    options = dict(event_col="bars_to_event", regime_persistence=0.9, regime_gain=0.15)
    tomorrow, month = _fit(events, **options), _fit(events, horizon=21, **options)
    last = days[-1]
    assert tomorrow.regime_multiplier_.loc[last, "specific"] > 1.5 * month.regime_multiplier_.loc[last, "specific"]
    pd.testing.assert_frame_equal(tomorrow.event_multiplier_, month.event_multiplier_)
    pd.testing.assert_frame_equal(tomorrow.factor_returns_, month.factor_returns_)
    # the factor variances before the multiplier, from which the noise of single bars' factor returns was taken out
    before = [m.factor_covariance(last) / m.regime_multiplier_.loc[last, "factor"] for m in (tomorrow, month)]
    pd.testing.assert_frame_equal(before[0], before[1])


def test_an_event_tomorrow_counts_for_more_than_a_later_one_while_the_multiplier_fades():
    events, _ = simulate_factor_panel(n_assets=60, n_dates=420, n_industries=4, seed=3, event_every=63, event_multiple=16.0, event_spread=0.5)
    days = events.index.get_level_values(0).unique()
    events.loc[events.index.get_level_values(0) >= days[380], "ret"] *= 4.0
    phi, h, last = 0.9, 21, days[-1]
    model = _fit(events, event_col="bars_to_event", event_shrinkage=None, regime_persistence=phi, regime_gain=0.15, horizon=h)
    inside = model.event_multipliers().loc[last]
    away = events.xs(last, level=0)["bars_to_event"].reindex(inside.index)
    month = model.regime_multiplier_.loc[last, "specific"]
    first = 1 + (month - 1) * h * (1 - phi) / (1 - phi**h)                          # the multiplier of the next bar
    path = 1 + (first - 1) * phi ** np.arange(h)
    assert path.mean() == pytest.approx(month) and first > 1.5
    window = model.event_multiplier_.loc[last]                                     # by bar: 0 is the event
    ratio = {}
    for asset, bars in away.items():
        if not 1 - window.index[0] <= bars <= h - window.index[-1]:                # the whole window lies in the horizon
            continue
        bar = np.ones(h)
        bar[int(bars) - 1 + window.index.to_numpy()] = window.to_numpy()
        assert inside[asset] == pytest.approx((path * bar).mean() / path.mean())
        ratio[bars] = inside[asset] - 1
    assert len(ratio) >= 5 and ratio[min(ratio)] > 1.2 * ratio[max(ratio)]


def test_a_forecast_does_not_use_later_returns(panel):
    days = panel.index.get_level_values(0).unique()
    options = dict(regime_persistence=0.95, regime_gain=0.1)
    whole = _fit(panel, **options)
    part = _fit(panel[panel.index.get_level_values(0) <= days[330]], **options)
    pd.testing.assert_frame_equal(whole.factor_covariance(days[330]), part.factor_covariance(days[330]))


def test_bad_settings_are_refused():
    for options, words in (({"regime_persistence": 1.2}, "between 0 and 1"), ({"regime_persistence": 0.9, "regime_gain": 0.0}, "regime_gain"),
                           ({"regime_persistence": 0.9, "regime_half_life": None}, "switches off")):
        with pytest.raises(ValueError, match=words):
            FactorRiskModel(style_factors=["value"], **options)
    with pytest.raises(ValueError, match="regime_persistence"):
        FactorRiskModel(style_factors=["value"], market_vol=None, horizon=21)
    assert FactorRiskModel(style_factors=["value"], market_vol=None, horizon=21, regime_persistence=0.95).horizon == 21
