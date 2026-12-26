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
