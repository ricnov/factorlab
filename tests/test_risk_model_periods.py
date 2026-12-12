"""Scoring a risk model by period: `periods` of evaluate_risk_model and compare_risk_models."""
import numpy as np
import pandas as pd
import pytest

from factorlab.risk import RollingCovariance, compare_risk_models, evaluate_risk_model


@pytest.fixture(scope="module")
def market():
    """Returns whose volatility doubles in the last third: a rolling window under-predicts there."""
    rng = np.random.default_rng(7)
    n_dates, n_assets = 420, 12
    dates = pd.bdate_range("2021-01-04", periods=n_dates)
    common = rng.normal(0.0, 0.008, n_dates)
    ret = common[:, None] + rng.normal(0.0, 0.012, (n_dates, n_assets))
    ret[280:] *= 2.0
    returns = pd.DataFrame(ret, index=dates, columns=[f"A{i:02d}" for i in range(n_assets)])
    model = RollingCovariance(returns, "ledoit_wolf", window=120)
    return returns, model


def test_all_equals_the_call_without_periods(market):
    returns, model = market
    dates = returns.index
    plain = evaluate_risk_model(model, returns, start=dates[130], n_random=20)
    by_period = evaluate_risk_model(model, returns, start=dates[130], n_random=20,
                                    periods={"calm": (None, dates[278]), "shock": (dates[279], None)})
    assert by_period.index.names == ["period", "test"]
    assert list(by_period.index.get_level_values("period").unique()) == ["all", "calm", "shock"]
    pd.testing.assert_frame_equal(by_period.xs("all", level="period"), plain)
    for key in ("n_dates", "mean_assets", "mahalanobis_mean", "mahalanobis_var", "mahalanobis_var_ideal"):
        assert by_period.attrs[key] == plain.attrs[key]
        assert by_period.attrs["periods"]["all"][key] == plain.attrs[key]


def test_a_period_equals_a_separate_run(market):
    returns, model = market
    dates = returns.index
    first, last = dates[200], dates[330]
    by_period = evaluate_risk_model(model, returns, start=dates[130], n_random=20, periods={"window": (first, last)})
    alone = evaluate_risk_model(model, returns, start=first, end=last, n_random=20)
    pd.testing.assert_frame_equal(by_period.xs("window", level="period"), alone)
    assert by_period.attrs["periods"]["window"]["n_dates"] == alone.attrs["n_dates"] == 131
    assert by_period.attrs["periods"]["window"]["mahalanobis_mean"] == pytest.approx(alone.attrs["mahalanobis_mean"])


def test_periods_split_the_sample_and_show_what_the_pooled_figure_hides(market):
    returns, model = market
    dates = returns.index
    tab = evaluate_risk_model(model, returns, start=dates[130], n_random=20,
                              periods={"calm": (None, dates[278]), "shock": (dates[279], dates[330]),
                                       "after": (dates[331], None)})
    n = tab["n_obs"].xs("equal_weight", level="test")
    assert n["calm"] + n["shock"] + n["after"] == n["all"]
    bias = tab["bias"].xs("equal_weight", level="test")
    assert bias["shock"] > 1.4          # the window has not seen the higher volatility yet
    assert bias["calm"] < 1.2
    assert bias["calm"] < bias["all"] < bias["shock"]
    band = tab.attrs["periods"]["shock"]["bias_band"]
    assert band[0] < 1.0 < band[1] and band[1] - band[0] > tab.attrs["bias_band"][1] - tab.attrs["bias_band"][0]


def test_union_of_spans_and_overlapping_periods(market):
    returns, model = market
    dates = returns.index
    tab = evaluate_risk_model(model, returns, start=dates[130], n_random=10, periods={
        "two parts": [(dates[150], dates[199]), (dates[300], dates[349])],
        "first part": (dates[150], dates[199]),
        "overlap": (dates[180], dates[320]),
    })
    n = tab["n_obs"].xs("min_variance", level="test")
    assert n["two parts"] == 100 and n["first part"] == 50 and n["overlap"] == 141


def test_a_period_without_scored_dates_is_left_out(market):
    returns, model = market
    dates = returns.index
    tab = evaluate_risk_model(model, returns, start=dates[130], n_random=10,
                              periods={"before the window": (dates[0], dates[50]), "one date": (dates[200], dates[200]),
                                       "real": (dates[200], dates[260])})
    assert list(tab.index.get_level_values("period").unique()) == ["all", "real"]
    assert set(tab.attrs["periods"]) == {"all", "real"}


def test_invalid_periods(market):
    returns, model = market
    dates = returns.index
    with pytest.raises(ValueError, match="'all'"):
        evaluate_risk_model(model, returns, periods={"all": (dates[150], dates[200])})
    with pytest.raises(ValueError, match="is after"):
        evaluate_risk_model(model, returns, periods={"bad": (dates[200], dates[150])})
    with pytest.raises(ValueError, match="pair"):
        evaluate_risk_model(model, returns, periods={"bad": (dates[200],)})
    with pytest.raises(ValueError, match="pair"):
        evaluate_risk_model(model, returns, periods={"bad": "2021"})
    with pytest.raises(ValueError, match="non-empty mapping"):
        evaluate_risk_model(model, returns, periods={})


def test_compare_risk_models_by_period(market):
    returns, model = market
    dates = returns.index
    models = {"lw": model, "sample": RollingCovariance(returns, "covariance", window=120)}
    periods = {"calm": (None, dates[278]), "shock": (dates[279], None)}
    table = compare_risk_models(models, returns, start=dates[130], n_random=10, periods=periods)
    assert table.index.names == ["model", "period", "test"]
    precision = table.attrs["precision"]
    assert precision.index.names == ["model", "period"]
    assert set(precision.index) == {(m, p) for m in models for p in ("all", "calm", "shock")}
    assert precision.loc[("lw", "shock"), "min_variance_bias"] == pytest.approx(table.loc[("lw", "shock", "min_variance"), "bias"])
    assert precision.loc[("lw", "calm"), "n_dates"] + precision.loc[("lw", "shock"), "n_dates"] == precision.loc[("lw", "all"), "n_dates"]
    # without periods the result is unchanged
    plain = compare_risk_models(models, returns, start=dates[130], n_random=10)
    assert plain.index.names == ["model", "test"]
    assert list(plain.attrs["precision"].index) == ["lw", "sample"]
    pd.testing.assert_frame_equal(table.xs("all", level="period"), plain)
