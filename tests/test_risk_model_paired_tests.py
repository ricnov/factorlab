"""
Tests of the paired comparison of risk models: `compare_risk_models(baseline=...)`, the figures by forecast
date behind it (`evaluate_risk_model(by_date=True)`) and scorecards that are compared after they were made.

The models are the covariance a simulated market draws its returns from, and copies of it that are wrong in a
known way, so the difference in QLIKE has a known value: a variance forecast that is `s` times the truth
loses `1 / s - 1 + log(s)` to the truth on average. Thresholds were chosen to hold for any random seed, not
only for `SEED`.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from factorlab.risk import RollingCovariance, compare_risk_models, evaluate_risk_model, simulate_factor_panel

SEED = 11
FIRST = 130                        # first forecast date (bar)
TWICE = 1.0 / 2.0 - 1.0 + np.log(2.0)   # 0.193: what a variance forecast of twice the truth loses in QLIKE


@pytest.fixture(scope="module")
def market():
    panel, truth = simulate_factor_panel(n_dates=630, n_assets=80, n_industries=4, n_styles=3, seed=SEED)
    return panel["ret"].unstack(), panel["mkt_cap"].unstack(), truth


def _true_model(market, scale=1.0, noise=None):
    """The covariance the returns are drawn from, times `scale` and times `noise[t]` on date `t`."""
    wide, caps, truth = market
    B, F = truth["exposures"], truth["factor_cov"].to_numpy()
    members = [i for i, name in enumerate(truth["factors"]) if name.startswith("IND")]
    spec = truth["specific_vol"].to_numpy() ** 2

    def covariance(date, assets):
        t = wide.index.get_loc(date)
        idx = wide.columns.get_indexer(assets)
        M = np.eye(len(F))                                       # the cap-weighted mean of the industry returns is removed
        share = B[t][:, members].T @ np.nan_to_num(caps.iloc[t].to_numpy())
        M[np.ix_(members, members)] -= np.outer(np.ones(len(members)), share / share.sum())
        cov = B[t][idx] @ M @ F @ M.T @ B[t][idx].T + np.diag(spec[idx])
        return pd.DataFrame(scale * (1.0 if noise is None else noise[t]) * cov, index=assets, columns=assets)

    return covariance


@pytest.fixture(scope="module")
def settings(market):
    return dict(start=market[0].index[FIRST], n_random=40, caps=market[1])


def _hac_t(difference, lags):
    """Mean over its Newey-West standard error, written out."""
    d = np.asarray(difference, dtype=float)
    n, e = len(d), d - d.mean()
    variance = e @ e / n + 2.0 * sum((1.0 - k / (lags + 1.0)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    return d.mean() / np.sqrt(variance / n)


# ---------------------------------------------------------------------------------------------------
# The figures by date
# ---------------------------------------------------------------------------------------------------
def test_figures_by_date_add_up_to_the_scorecard(market, settings):
    wide = market[0]
    card = evaluate_risk_model(_true_model(market), wide, by_date=True, **settings)
    daily = card.attrs["by_date"]
    assert daily.columns.names == ["test", "statistic"]
    assert list(daily.columns.get_level_values("statistic").unique()) == ["qlike", "squared_return", "predicted_variance"]
    assert set(daily.columns.get_level_values("test")) == set(card.index)
    assert daily.index.equals(wide.index[FIRST:-1]) and len(daily) == card.attrs["n_dates"]
    for test in card.index:
        assert daily[(test, "qlike")].mean() == pytest.approx(card.loc[test, "qlike"], rel=1e-12)
        assert np.sqrt(252.0 * daily[(test, "squared_return")].mean()) == pytest.approx(card.loc[test, "realized_vol"], rel=1e-12)
        assert np.sqrt(252.0 * daily[(test, "predicted_variance")].mean()) == pytest.approx(card.loc[test, "predicted_vol"], rel=1e-12)
    # one portfolio: the loss of a date is the one of its return
    date = daily.index[17]
    following = wide.index[wide.index.get_loc(date) + 1]
    weights = pd.Series(1.0 / wide.shape[1], index=wide.columns)
    ret = float(wide.loc[following] @ weights)
    var = float(weights @ _true_model(market)(date, wide.columns) @ weights)
    assert daily.loc[date, ("equal_weight", "squared_return")] == pytest.approx(ret ** 2)
    assert daily.loc[date, ("equal_weight", "predicted_variance")] == pytest.approx(var)
    assert daily.loc[date, ("equal_weight", "qlike")] == pytest.approx(ret ** 2 / var - np.log(ret ** 2 / var) - 1.0)
    # the scorecard says how it was scored, and the figures by date are an option
    assert card.attrs["step"] == 1 and card.attrs["horizon"] == 1
    plain = evaluate_risk_model(_true_model(market), wide, **settings)
    assert "by_date" not in plain.attrs
    pd.testing.assert_frame_equal(plain, card)
    # a longer horizon: the return and the variance of the whole horizon
    longer = evaluate_risk_model(_true_model(market), wide, by_date=True, step=5, horizon=5, **settings)
    assert longer.attrs["step"] == 5 and longer.attrs["horizon"] == 5
    five = longer.attrs["by_date"]
    position = wide.index.get_loc(five.index[3])
    ret = float(wide.iloc[position + 1: position + 6].sum() @ weights)
    assert five.iloc[3][("equal_weight", "squared_return")] == pytest.approx(ret ** 2)
    assert five.iloc[3][("equal_weight", "predicted_variance")] == pytest.approx(5.0 * float(weights @ _true_model(market)(five.index[3], wide.columns) @ weights))


def test_figures_by_date_with_periods(market, settings):
    wide = market[0]
    periods = {"first": (None, wide.index[350]), "second": (wide.index[351], None)}
    card = evaluate_risk_model(_true_model(market), wide, by_date=True, periods=periods, **settings)
    daily = card.attrs["by_date"]
    assert len(daily) == card.attrs["n_dates"]
    assert "by_date" not in card.attrs["periods"]["all"]
    inside = daily.index <= wide.index[350]
    assert daily.loc[inside, ("cap_weight", "qlike")].mean() == pytest.approx(card.loc[("first", "cap_weight"), "qlike"], rel=1e-12)
    assert daily.loc[~inside, ("cap_weight", "qlike")].mean() == pytest.approx(card.loc[("second", "cap_weight"), "qlike"], rel=1e-12)


# ---------------------------------------------------------------------------------------------------
# The test against a baseline
# ---------------------------------------------------------------------------------------------------
def test_a_worse_forecast_is_told_from_the_better_one(market, settings):
    wide = market[0]
    models = {"truth": _true_model(market), "twice": _true_model(market, scale=2.0)}
    table = compare_risk_models(models, wide, baseline="truth", **settings)
    assert table.attrs["baseline"] == "truth"
    assert table.loc["truth", ["qlike_diff", "qlike_t"]].isna().all().all()
    worse = table.loc["twice"]
    # every test portfolio is forecast worse, by what twice the variance costs
    assert (worse["qlike_diff"] > 0.0).all()
    assert worse.loc["random_long_short", "qlike_diff"] == pytest.approx(TWICE, abs=0.05)
    assert worse.loc["random_long_only", "qlike_diff"] == pytest.approx(TWICE, abs=0.10)
    assert worse.loc["random_long_short", "qlike_t"] > 4.0
    assert (worse["qlike_t"] > 2.0).all()
    # the difference is the difference of the two scorecards
    assert np.allclose(worse["qlike_diff"], worse["qlike"] - table.loc["truth", "qlike"], rtol=1e-9)
    # seen from the other side: the same differences with the other sign
    other = compare_risk_models(models, wide, baseline="twice", **settings)
    assert np.allclose(other.loc["truth", "qlike_diff"], -worse["qlike_diff"], rtol=1e-9)
    assert np.allclose(other.loc["truth", "qlike_t"], -worse["qlike_t"], rtol=1e-9)
    # without a baseline the table is the one it always was
    plain = compare_risk_models(models, wide, **settings)
    assert "qlike_diff" not in plain.columns and "baseline" not in plain.attrs
    pd.testing.assert_frame_equal(plain, table.drop(columns=["qlike_diff", "qlike_t"]))
    assert "min_variance_var_ratio" not in plain.attrs["precision"].columns


def test_two_equally_noisy_forecasts_are_not_told_apart(market, settings):
    wide = market[0]
    rng = np.random.default_rng(SEED)
    noisy = {name: _true_model(market, noise=np.exp(0.3 * rng.standard_normal(len(wide)))) for name in ("one", "other")}
    table = compare_risk_models({"truth": _true_model(market), **noisy}, wide, baseline="one", **settings)
    t = table.loc["other", "qlike_t"].drop("min_variance")
    assert t.notna().all() and (t.abs() < 3.5).all()
    # both lose to the truth: noise in a variance forecast costs QLIKE
    against_truth = compare_risk_models({"truth": _true_model(market), **noisy}, wide, baseline="truth", **settings)
    for name in noisy:
        assert against_truth.loc[(name, "random_long_short"), "qlike_diff"] > 0.02
        assert against_truth.loc[(name, "random_long_short"), "qlike_t"] > 3.0


def test_the_t_statistic_is_a_paired_one_with_a_newey_west_variance(market, settings):
    wide = market[0]
    models = {"truth": _true_model(market), "twice": _true_model(market, scale=2.0)}
    table = compare_risk_models(models, wide, baseline="truth", by_date=True, **settings)
    daily = table.attrs["by_date"]
    assert daily.columns.names == ["model", "test", "statistic"]
    difference = (daily[("twice", "cap_weight", "qlike")] - daily[("truth", "cap_weight", "qlike")]).to_numpy()
    n = len(difference)
    # default: floor(4 (n / 100) ** (2 / 9)) lags
    lags = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    assert lags == 5
    assert table.loc[("twice", "cap_weight"), "qlike_t"] == pytest.approx(_hac_t(difference, lags), rel=1e-9)
    # no lags: the paired t-test (with the variance divided by n, not n - 1)
    no_lags = compare_risk_models(models, wide, baseline="truth", test_lags=0, **settings)
    paired = stats.ttest_1samp(difference, 0.0).statistic * np.sqrt(n / (n - 1.0))
    assert no_lags.loc[("twice", "cap_weight"), "qlike_t"] == pytest.approx(paired, rel=1e-9)
    assert no_lags.loc[("twice", "cap_weight"), "qlike_diff"] == pytest.approx(difference.mean(), rel=1e-9)
    more = compare_risk_models(models, wide, baseline="truth", test_lags=12, **settings)
    assert more.loc[("twice", "cap_weight"), "qlike_t"] == pytest.approx(_hac_t(difference, 12), rel=1e-9)


def test_overlapping_forecasts_get_a_wider_variance(market, settings):
    wide = market[0]
    models = {"truth": _true_model(market), "twice": _true_model(market, scale=2.0)}
    overlapping = dict(settings, step=1, horizon=5)
    table = compare_risk_models(models, wide, baseline="truth", by_date=True, **overlapping)
    daily = table.attrs["by_date"]
    difference = (daily[("twice", "random_long_short", "qlike")] - daily[("truth", "random_long_short", "qlike")]).to_numpy()
    n = len(difference)
    # each forecast shares returns with the four that follow: twice four more lags
    lags = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))) + 8
    assert table.loc[("twice", "random_long_short"), "qlike_t"] == pytest.approx(_hac_t(difference, lags), rel=1e-9)
    # five times the forecasts, not five times the information: without lags the t-statistic is overstated
    naive = compare_risk_models(models, wide, baseline="truth", test_lags=0, **overlapping)
    row = ("twice", "random_long_short")
    assert naive.loc[row, "qlike_diff"] == pytest.approx(table.loc[row, "qlike_diff"], rel=1e-12)
    assert naive.loc[row, "qlike_t"] > 1.3 * table.loc[row, "qlike_t"] > 0.0
    # non-overlapping forecasts of the same horizon: about the t-statistic the overlapping ones get with their lags
    apart = compare_risk_models(models, wide, baseline="truth", **dict(settings, step=5, horizon=5))
    assert apart.loc[row, "qlike_t"] < 1.6 * table.loc[row, "qlike_t"]
    assert apart.loc[row, "qlike_diff"] == pytest.approx(TWICE, abs=0.08)


def test_minimum_variance_portfolios_are_compared_on_realised_variance(market, settings):
    wide = market[0]
    models = {"truth": _true_model(market), "twice": _true_model(market, scale=2.0),
              "sample": RollingCovariance(wide, "covariance", window=120)}
    table = compare_risk_models(models, wide, baseline="truth", **settings)
    precision = table.attrs["precision"]
    assert np.isnan(precision.loc["truth", "min_variance_var_ratio"]) and np.isnan(precision.loc["truth", "min_variance_var_t"])
    # a covariance that is wrong by a factor builds the same portfolio
    assert precision.loc["twice", "min_variance_var_ratio"] == pytest.approx(1.0, abs=1e-9)
    # 80 stocks and 120 returns: the portfolio of the sample covariance has far more risk than the best one
    assert precision.loc["sample", "min_variance_var_ratio"] > 1.5
    assert precision.loc["sample", "min_variance_var_t"] > 3.0
    ratio = (precision.loc["sample", "min_variance_realized_vol"] / precision.loc["truth", "min_variance_realized_vol"]) ** 2
    assert precision.loc["sample", "min_variance_var_ratio"] == pytest.approx(ratio, rel=1e-9)


def test_paired_tests_by_period(market, settings):
    wide = market[0]
    periods = {"first": (None, wide.index[350]), "second": (wide.index[351], None), "empty": (wide.index[5], wide.index[9])}
    models = {"truth": _true_model(market), "twice": _true_model(market, scale=2.0)}
    table = compare_risk_models(models, wide, baseline="truth", by_date=True, periods=periods, **settings)
    assert table.index.names == ["model", "period", "test"]
    assert set(table.index.get_level_values("period")) == {"all", "first", "second"}
    daily = table.attrs["by_date"]
    difference = daily[("twice", "cap_weight", "qlike")] - daily[("truth", "cap_weight", "qlike")]
    parts = {"all": difference, "first": difference[difference.index <= wide.index[350]],
             "second": difference[difference.index > wide.index[350]]}
    for period, part in parts.items():
        lags = int(np.floor(4.0 * (len(part) / 100.0) ** (2.0 / 9.0)))
        assert table.loc[("twice", period, "cap_weight"), "qlike_diff"] == pytest.approx(part.mean(), rel=1e-9)
        assert table.loc[("twice", period, "cap_weight"), "qlike_t"] == pytest.approx(_hac_t(part.to_numpy(), lags), rel=1e-9)
    assert table.loc["truth", ["qlike_diff", "qlike_t"]].isna().all().all()
    precision = table.attrs["precision"]
    assert precision.index.names == ["model", "period"]
    assert precision.loc[("twice", "first"), "min_variance_var_ratio"] == pytest.approx(1.0, abs=1e-9)
    alone = compare_risk_models(models, wide, baseline="truth", **settings)
    assert np.allclose(table.xs("all", level="period")[["qlike_diff", "qlike_t"]].dropna(), alone[["qlike_diff", "qlike_t"]].dropna())


# ---------------------------------------------------------------------------------------------------
# Scorecards compared after they were made
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("extra", [dict(), dict(step=1, horizon=5), dict(step=5, horizon=5, rolling=12), dict(periods="halves")])
def test_scorecards_can_be_compared_later(market, settings, extra):
    wide = market[0]
    if extra.get("periods") == "halves":
        extra = dict(periods={"first": (None, wide.index[350]), "second": (wide.index[351], None)})
    kwargs = dict(settings, **extra)
    models = {"truth": _true_model(market), "twice": _true_model(market, scale=2.0)}
    direct = compare_risk_models(models, wide, baseline="truth", **kwargs)
    cards = {name: evaluate_risk_model(model, wide, by_date=True, **kwargs) for name, model in models.items()}
    kept = {name: set(card.attrs) for name, card in cards.items()}
    periods = {key: value for key, value in kwargs.items() if key == "periods"}
    later = compare_risk_models(cards, baseline="truth", **periods)
    pd.testing.assert_frame_equal(later, direct)
    pd.testing.assert_frame_equal(later.attrs["precision"], direct.attrs["precision"])
    assert ("rolling" in later.attrs) == ("rolling" in direct.attrs) == ("rolling" in extra)
    assert kept == {name: set(card.attrs) for name, card in cards.items()}                # the scorecards are left as they were
    # a scorecard next to a model that is scored now
    mixed = compare_risk_models({"truth": cards["truth"], "twice": models["twice"]}, wide, baseline="truth", **kwargs)
    pd.testing.assert_frame_equal(mixed, direct)


def test_scorecards_that_do_not_fit_are_refused(market, settings):
    wide = market[0]
    truth, twice = _true_model(market), _true_model(market, scale=2.0)
    periods = {"first": (None, wide.index[350])}
    card = evaluate_risk_model(truth, wide, by_date=True, **settings)
    with pytest.raises(ValueError, match="without by_date"):
        compare_risk_models({"truth": evaluate_risk_model(truth, wide, **settings), "twice": twice}, wide, baseline="truth", **settings)
    with pytest.raises(ValueError, match="not a scorecard that fits"):                       # scored without the periods asked for
        compare_risk_models({"truth": card, "twice": twice}, wide, baseline="truth", periods=periods, **settings)
    with pytest.raises(ValueError, match="not a scorecard that fits"):                       # scored with periods not asked for
        compare_risk_models({"truth": evaluate_risk_model(truth, wide, by_date=True, periods=periods, **settings), "twice": twice},
                            wide, baseline="truth", **settings)
    with pytest.raises(ValueError, match="not a scorecard that fits"):                       # any other table
        compare_risk_models({"truth": wide, "twice": twice}, wide, **settings)
    with pytest.raises(ValueError, match="different step and horizon"):
        compare_risk_models({"truth": card, "twice": twice}, wide, baseline="truth", step=5, horizon=5, **settings)
    with pytest.raises(ValueError, match="returns is needed"):
        compare_risk_models({"truth": card, "twice": twice}, baseline="truth", **settings)


def test_comparison_arguments_are_validated(market, settings):
    wide = market[0]
    models = {"truth": _true_model(market), "twice": _true_model(market, scale=2.0)}
    with pytest.raises(ValueError, match="is not one of the models"):
        compare_risk_models(models, wide, baseline="thrice", **settings)
    with pytest.raises(ValueError, match="test_lags"):
        compare_risk_models(models, wide, baseline="truth", test_lags=-1, **settings)
