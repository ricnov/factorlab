"""
Tests of the bias tests of the USE4 Methodology Notes (appendix A and sections 3 to 5): rolling bias
statistics and their mean absolute deviation, optimized portfolios, the forecast of every factor, specific
risk by group of stocks, and predicted against realised betas.

They run on simulated markets (`factorlab.risk.simulate_factor_panel`) whose true covariance is known, so
each test can be checked against a forecast that is right by construction and against one that is wrong in
a known way. Thresholds were chosen to hold for any random seed, not only for `SEED`.
"""

import numpy as np
import pandas as pd
import pytest

from factorlab.risk import (
    FactorRiskModel,
    RollingCovariance,
    calibrated_bias,
    compare_risk_models,
    evaluate_factor_forecasts,
    evaluate_predicted_beta,
    evaluate_risk_model,
    evaluate_specific_risk,
    rolling_bias_statistics,
    simulate_factor_panel,
)

SEED = 11
STYLES = ["style0", "style1", "style2"]
MODEL = dict(style_factors=STYLES, industry_col="industry", weight_col="mkt_cap")
SHOCK = (420, 60, 2.5)             # volatility is 2.5 times higher for 60 bars from bar 420


@pytest.fixture(scope="module")
def market():
    return simulate_factor_panel(n_dates=700, n_assets=120, n_industries=5, n_styles=3, seed=SEED, regime=SHOCK)


@pytest.fixture(scope="module")
def model(market):
    return FactorRiskModel(**MODEL).fit(market[0])


@pytest.fixture(scope="module")
def wide(market):
    return market[0]["ret"].unstack()


@pytest.fixture(scope="module")
def caps(market):
    return market[0]["mkt_cap"].unstack()


@pytest.fixture(scope="module")
def calm():
    """A market without a shock, with countries, late listings and its fitted model."""
    panel, truth = simulate_factor_panel(n_dates=800, n_assets=150, n_industries=5, n_styles=3, seed=SEED, n_countries=3,
                                         late_assets=20)
    fitted = FactorRiskModel(country_col="country", **MODEL).fit(panel)
    return panel, truth, fitted


def _true_model(truth, wide, caps, scale=1.0):
    """The covariance the simulation draws the next bar's returns from, as a model the scorecard can take."""
    B, F = truth["exposures"], truth["factor_cov"].to_numpy()
    names = truth["factors"]
    spec = truth["specific_vol"].to_numpy() ** 2
    vol_scale = truth["vol_scale"].to_numpy()

    def covariance(date, assets):
        t = wide.index.get_loc(date)
        idx = wide.columns.get_indexer(assets)
        M = np.eye(len(F))
        for prefix in ("IND", "CTY"):                            # the cap-weighted mean of each group's factor returns is removed
            members = [i for i, name in enumerate(names) if name.startswith(prefix)]
            if members:
                share = B[t][:, members].T @ np.nan_to_num(caps.iloc[t].to_numpy())
                M[np.ix_(members, members)] -= np.outer(np.ones(len(members)), share / share.sum())
        nxt = vol_scale[min(t + 1, len(vol_scale) - 1)] ** 2
        cov = scale * nxt * (B[t][idx] @ M @ F @ M.T @ B[t][idx].T + np.diag(spec[idx]))
        return pd.DataFrame(cov, index=assets, columns=assets)

    return covariance


# ---------------------------------------------------------------------------------------------------
# What a perfect forecast gives, and rolling bias statistics
# ---------------------------------------------------------------------------------------------------
def test_calibrated_bias_reproduces_the_figures_of_the_use4_notes():
    year = calibrated_bias(12)
    # appendix A2: "an expected value of 0.17 for the 12-month MRAD"; percentiles "about 0.66 and 1.34"
    assert year["mrad"] == pytest.approx(0.17, abs=0.002)
    assert year["p05"] == pytest.approx(0.645, abs=0.005) and year["p95"] == pytest.approx(1.337, abs=0.005)
    assert year["band"] == pytest.approx((1.0 - np.sqrt(2.0 / 12.0), 1.0 + np.sqrt(2.0 / 12.0)))
    assert year["inside_band"] == pytest.approx(0.95, abs=0.01)
    # "at moderate kurtosis levels in the range of 3.5 to 4.0, the 12-month MRAD ... rises to approximately 0.19"
    assert calibrated_bias(12, kurtosis=3.5)["mrad"] == pytest.approx(0.185, abs=0.01)
    assert calibrated_bias(12, kurtosis=4.0)["mrad"] == pytest.approx(0.193, abs=0.01)
    # appendix A1: "at a kurtosis level of 5, only 86 percent ... for an observation window of 120 periods"
    assert calibrated_bias(120, kurtosis=5.0)["inside_band"] == pytest.approx(0.86, abs=0.015)

    # the exact answer for normal returns agrees with a simulation of them
    rng = np.random.default_rng(SEED)
    b = rng.normal(size=(40000, 60)).std(axis=1, ddof=1)
    exact = calibrated_bias(60)
    assert exact["mean"] == pytest.approx(b.mean(), abs=0.002) and exact["mrad"] == pytest.approx(np.abs(b - 1.0).mean(), abs=0.002)
    assert exact["p05"] == pytest.approx(np.quantile(b, 0.05), abs=0.004) and exact["p95"] == pytest.approx(np.quantile(b, 0.95), abs=0.004)
    # a longer window scatters less, fat tails scatter more
    assert calibrated_bias(252)["mrad"] < exact["mrad"] < year["mrad"]
    assert calibrated_bias(60, kurtosis=6.0)["mrad"] > exact["mrad"]
    assert calibrated_bias(60, kurtosis=6.0, random_state=1)["mrad"] == calibrated_bias(60, kurtosis=6.0, random_state=1)["mrad"]
    with pytest.raises(ValueError, match="window"):
        calibrated_bias(1)
    with pytest.raises(ValueError, match="kurtosis"):
        calibrated_bias(12, kurtosis=2.5)


def test_rolling_bias_statistics_of_known_series():
    rng = np.random.default_rng(SEED)
    dates = pd.bdate_range("2015-01-02", periods=1200)
    z = pd.DataFrame(rng.normal(size=(1200, 150)), index=dates)
    right = rolling_bias_statistics(z, window=60)
    expected = right.attrs["calibrated"]
    assert list(right.columns) == ["mean", "p05", "p95", "mrad", "n"] and right.index.name == "window_end"
    assert right.index[0] == dates[59] and right.index[-1] == dates[-1] and len(right) == 1200 - 59
    assert (right["n"] == 150).all()
    assert right["mean"].mean() == pytest.approx(expected["mean"], abs=0.01)
    assert right["p05"].mean() == pytest.approx(expected["p05"], abs=0.015)
    assert right["p95"].mean() == pytest.approx(expected["p95"], abs=0.015)
    assert right.attrs["mrad"] == pytest.approx(expected["mrad"], rel=0.08)
    assert right.attrs["mrad"] == pytest.approx(right["mrad"].mean())
    # each window is the plain bias statistic of its 60 observations
    direct = z.iloc[100:160].std(axis=0, ddof=1)
    assert right.loc[dates[159], "mean"] == pytest.approx(direct.mean(), abs=1e-12)
    assert right.loc[dates[159], "mrad"] == pytest.approx((direct - 1.0).abs().mean(), abs=1e-12)
    assert right.loc[dates[159], "p95"] == pytest.approx(np.percentile(direct, 95.0), abs=1e-12)

    # risk predicted at half its level in the second half: the pooled statistic hides what the rolling one shows
    wrong = z.copy()
    wrong.iloc[600:] *= 2.0
    pooled = float(wrong.std(axis=0, ddof=1).mean())
    rolled = rolling_bias_statistics(wrong, window=60)
    assert pooled == pytest.approx(np.sqrt(2.5), abs=0.03)
    assert rolled["mean"].iloc[:500].mean() == pytest.approx(1.0, abs=0.02)
    assert rolled["mean"].iloc[-500:].mean() == pytest.approx(2.0, abs=0.04)
    assert rolled.attrs["mrad"] > 5.0 * right.attrs["mrad"]

    # a portfolio without a value in a window is left out of that window only
    holes = z.copy()
    holes.iloc[300, 0] = np.nan
    part = rolling_bias_statistics(holes, window=60)
    assert (part["n"].loc[dates[300]:dates[359]] == 149).all() and part["n"].loc[dates[360]] == 150 and part["n"].loc[dates[299]] == 150
    # one portfolio, and fewer observations than the window
    alone = rolling_bias_statistics(z[0], window=250)
    assert (alone["p05"] == alone["mean"]).all() and (alone["n"] == 1).all()
    assert len(rolling_bias_statistics(z.iloc[:30], window=60)) == 0
    with pytest.raises(ValueError, match="window"):
        rolling_bias_statistics(z, window=1)
    with pytest.raises(TypeError, match="DataFrame"):
        rolling_bias_statistics(z.to_numpy(), window=60)


def test_scorecard_reports_rolling_bias_statistics(market, model, wide, caps):
    start = model.first_date()
    plain = evaluate_risk_model(model, wide, start=start, caps=caps, n_random=20)
    card = evaluate_risk_model(model, wide, start=start, caps=caps, n_random=20, rolling=60, n_optimized=15)
    # nothing else moves: the new columns and the new row are added to the same table
    assert list(card.columns) == list(plain.columns) + ["mrad", "rolling_bias_min", "rolling_bias_max"]
    assert list(card.index) == ["equal_weight", "cap_weight", "random_long_only", "random_long_short", "eigenfactors_low",
                                "eigenfactors_high", "optimized", "min_variance"]
    assert card.loc[plain.index, plain.columns].equals(plain)
    assert "rolling" not in plain.attrs and "mrad" not in plain.columns
    assert card["mrad"].notna().all() and (card["rolling_bias_min"] <= card["rolling_bias_max"]).all()

    history = card.attrs["rolling"]
    assert history.columns.names == ["test", "statistic"] and history.index.name == "window_end"
    assert list(history.columns.get_level_values(0).unique()) == list(card.index)
    n = card.attrs["n_dates"]
    assert len(history) == n - 59 and history.index[-1] == wide.index[-2]
    one = history["equal_weight"]
    assert np.allclose(one["p05"], one["mean"]) and np.allclose(one["p95"], one["mean"])            # a single portfolio
    assert card.loc["equal_weight", "mrad"] == pytest.approx((one["mean"] - 1.0).abs().mean())
    many = history["random_long_short"]
    assert (many["p05"] < many["mean"]).all() and (many["mean"] < many["p95"]).all()
    for name in card.index:
        assert card.loc[name, "rolling_bias_min"] == pytest.approx(history[name]["mean"].min())
        assert card.loc[name, "rolling_bias_max"] == pytest.approx(history[name]["mean"].max())
    assert card.attrs["rolling_calibrated"]["window"] == 60

    # the shock: a rolling sample covariance is too low while it lasts and too high once it has passed,
    # and its bias statistic over the whole sample averages the two errors away
    sample = evaluate_risk_model(RollingCovariance(wide, "covariance", window=250), wide, start=wide.index[250], n_random=20, rolling=60)
    row = sample.loc["random_long_short"]
    assert row["rolling_bias_max"] > 1.5 and row["rolling_bias_min"] < 0.75
    assert abs(row["bias"] - 1.0) < 0.5 * (row["rolling_bias_max"] - row["rolling_bias_min"])
    assert row["mrad"] > 2.0 * card.loc["random_long_short", "mrad"]
    assert (card.loc["random_long_short", "rolling_bias_max"] - card.loc["random_long_short", "rolling_bias_min"]
            < row["rolling_bias_max"] - row["rolling_bias_min"])

    # by period: a window counts when all its forecast dates are in the period
    first, last = wide.index[SHOCK[0]], wide.index[SHOCK[0] + SHOCK[1] - 1]
    before = (None, wide.index[SHOCK[0] - 1])
    by_period = evaluate_risk_model(model, wide, start=start, n_random=20, rolling=60, eigenfactors=False,
                                    periods={"before": before, "shock": (first, last), "short": (first, wide.index[SHOCK[0] + 30])})
    alone = evaluate_risk_model(model, wide, start=start, end=before[1], n_random=20, rolling=60, eigenfactors=False)
    assert np.allclose(by_period.xs("before", level="period")[["mrad", "rolling_bias_min", "rolling_bias_max"]],
                       alone[["mrad", "rolling_bias_min", "rolling_bias_max"]])
    assert by_period.xs("all", level="period")["mrad"].notna().all()
    assert by_period.xs("shock", level="period")["mrad"].notna().all()                              # 60 dates: exactly one window
    assert np.allclose(by_period.xs("shock", level="period")["rolling_bias_min"], by_period.xs("shock", level="period")["rolling_bias_max"])
    assert by_period.xs("short", level="period")["mrad"].isna().all()                               # 31 dates: no window fits
    assert by_period.attrs["rolling"].columns.names == ["test", "statistic"]
    assert "rolling" not in by_period.attrs["periods"]["all"]

    both = compare_risk_models({"factor": model, "sample": RollingCovariance(wide, "covariance", window=250)}, wide,
                               start=wide.index[250], n_random=10, rolling=60, step=2)
    assert both.attrs["rolling"].columns.names == ["model", "test", "statistic"]
    assert set(both.attrs["rolling"].columns.get_level_values(0)) == {"factor", "sample"}
    assert both.attrs["rolling_calibrated"]["window"] == 60 and "mrad" in both.columns
    with pytest.raises(ValueError, match="rolling"):
        evaluate_risk_model(model, wide, rolling=1)
    with pytest.raises(ValueError, match="n_optimized"):
        evaluate_risk_model(model, wide, n_optimized=-1)


def test_optimized_portfolios_expose_a_noisy_covariance(calm):
    panel, truth, fitted = calm
    wide, caps = panel["ret"].unstack(), panel["mkt_cap"].unstack()
    start = wide.index[300]
    kwargs = dict(start=start, n_random=10, n_optimized=40, step=2, universe=wide.notna() & wide.shift(250).notna())
    right = evaluate_risk_model(_true_model(truth, wide, caps), wide, **kwargs)
    assert right.loc["optimized", "bias"] == pytest.approx(1.0, abs=0.05)
    assert right.loc["optimized", "bias_abs_dev"] < 0.08
    assert right.loc["optimized", "n_obs"] == right.attrs["n_dates"]
    # 130 stocks and 250 returns: an optimizer finds the directions in which the sample covariance is far too low
    sample = evaluate_risk_model(RollingCovariance(wide, "covariance", window=250), wide, **kwargs)
    assert sample.loc["optimized", "bias"] > 1.4
    assert sample.loc["random_long_short", "bias"] < 1.15                                           # which random portfolios do not show
    factor = evaluate_risk_model(fitted, wide, **kwargs)
    assert factor.loc["optimized", "bias"] == pytest.approx(1.0, abs=0.12)
    assert factor.loc["optimized", "qlike"] < sample.loc["optimized", "qlike"]
    assert "optimized" not in evaluate_risk_model(fitted, wide, start=start, n_random=10, step=10).index


# ---------------------------------------------------------------------------------------------------
# The forecast of every factor
# ---------------------------------------------------------------------------------------------------
def test_factor_forecasts_are_scored_one_by_one(calm):
    panel, truth, fitted = calm
    wide = panel["ret"].unstack()
    start = fitted.first_date()
    tab = evaluate_factor_forecasts(fitted, wide, start=start, rolling=120)
    assert list(tab.index) == list(fitted.factors_) and tab.index.name == "factor"
    assert list(tab.columns) == ["group", "bias", "qlike", "predicted_vol", "realized_vol", "specific_share", "n_obs", "mrad",
                                 "rolling_bias_min", "rolling_bias_max"]
    assert tab["group"].value_counts().to_dict() == {"industry": 5, "country": 3, "style": 3, "market": 1}
    assert tab["bias"].between(0.88, 1.12).all()
    assert tab["specific_share"].between(0.0, 1.0).all() and tab["specific_share"].idxmin() == "market"
    assert (tab["n_obs"] == tab.attrs["n_dates"]).all()

    # the return of a pure factor portfolio over the next bar is the regression's estimate of the factor return
    # (exactly so when the regression winsorizes no return; the portfolio earns the returns as they were)
    unclipped = FactorRiskModel(country_col="country", return_clip=None, **MODEL).fit(panel)
    exact = evaluate_factor_forecasts(unclipped, wide, start=start, pairs=False)
    scored = unclipped.factor_returns_.loc[wide.index[wide.index.get_loc(start) + 1]:]
    assert np.allclose(exact["realized_vol"], np.sqrt((scored ** 2).mean() * 252.0), rtol=1e-9)
    assert np.allclose(tab["realized_vol"], exact["realized_vol"], rtol=1e-3)
    # and its predicted variance is larger than the factor's alone: it holds the specific risk of its stocks
    factor_vol = np.sqrt(np.diag(fitted.factor_covariance(wide.index[-2])) * 252.0)
    assert (tab["predicted_vol"].to_numpy() > 0.9 * factor_vol).all() and tab.loc["IND00", "specific_share"] > 0.2

    groups = tab.attrs["groups"]
    assert list(groups.index) == ["market", "industry", "country", "style", "all factors", "industry pairs", "country pairs"]
    assert groups["n_portfolios"].to_dict() == {"market": 1, "industry": 5, "country": 3, "style": 3, "all factors": 12,
                                                "industry pairs": 10, "country pairs": 3}
    assert groups["bias"].between(0.93, 1.07).all() and groups["mrad"].notna().all()
    assert groups.loc["industry", "bias"] == pytest.approx(tab.loc[tab["group"] == "industry", "bias"].mean())
    history = tab.attrs["rolling"]
    assert history.columns.names == ["group", "statistic"] and len(history) == tab.attrs["n_dates"] - 119
    assert tab.attrs["rolling_calibrated"]["window"] == 120

    # without the correction for the noise of estimated factor returns, the variance of that noise is counted twice
    naive = FactorRiskModel(country_col="country", bias_correction=False, **MODEL).fit(panel)
    off = evaluate_factor_forecasts(naive, wide, start=start, pairs=False)
    assert (off.loc[off["group"] == "industry", "bias"] < 0.93).all()
    assert off.attrs["groups"].loc["all factors", "bias_abs_dev"] > 2.0 * groups.loc["all factors", "bias_abs_dev"]
    assert "industry pairs" not in off.attrs["groups"].index and "mrad" not in off.columns

    # options
    few = evaluate_factor_forecasts(fitted, wide, start=start, max_pairs=4, step=5, horizon=5)
    assert few.attrs["groups"].loc["industry pairs", "n_portfolios"] == 4
    assert few.attrs["n_dates"] == pytest.approx(tab.attrs["n_dates"] / 5.0, abs=1.0)
    assert few["bias"].between(0.75, 1.3).all()
    assert few.loc["market", "predicted_vol"] == pytest.approx(tab.loc["market", "predicted_vol"], rel=0.05)
    with pytest.raises(TypeError, match="factor model"):
        evaluate_factor_forecasts(RollingCovariance(wide, "covariance", window=100), wide)
    with pytest.raises(ValueError, match="Fewer than two"):
        evaluate_factor_forecasts(fitted, wide, end=wide.index[5])
    with pytest.raises(ValueError, match="rolling"):
        evaluate_factor_forecasts(fitted, wide, rolling=1)


# ---------------------------------------------------------------------------------------------------
# Specific risk by group of stocks
# ---------------------------------------------------------------------------------------------------
def test_standardized_specific_returns_use_the_forecast_of_the_day_before(calm):
    panel, truth, fitted = calm
    z = fitted.standardized_specific_returns()
    resid, var = fitted.specific_returns_, fitted.specific_variances()
    assert z.shape == resid.shape and z.index.equals(fitted.dates_) and z.columns.equals(fitted.assets_)
    t = 500
    lev = np.minimum(fitted._leverage[t].astype(float), 0.9)
    expected = resid.iloc[t].to_numpy() / np.sqrt((1.0 - lev) * var.iloc[t - 1].to_numpy())
    ok = np.isfinite(expected)
    assert ok.sum() > 100 and np.allclose(z.iloc[t].to_numpy()[ok], expected[ok])
    assert np.isnan(z.iloc[t].to_numpy()[~ok]).all()
    # the variances are those the model reports date by date
    day = fitted.dates_[t]
    assert np.allclose(var.loc[day].dropna().reindex(fitted.specific_variance(day).index), fitted.specific_variance(day))
    # a calibrated model: unit variance overall
    assert float(np.nanstd(z.iloc[200:].to_numpy())) == pytest.approx(1.0, abs=0.03)


def test_specific_risk_is_scored_by_group(calm):
    panel, truth, fitted = calm
    caps = panel["mkt_cap"].unstack()
    start = fitted.first_date()
    tab = evaluate_specific_risk(fitted, start=start, rolling=120)
    assert list(tab.index) == ["all"] + [str(k) for k in range(1, 11)] and tab.index.name == "group"
    assert list(tab.columns) == ["bias", "bias_robust", "kurtosis", "predicted_vol", "realized_vol", "names", "n_obs", "mrad",
                                 "rolling_bias_min", "rolling_bias_max"]
    assert tab.loc["all", "bias"] == pytest.approx(1.0, abs=0.02) and tab["bias"].between(0.92, 1.08).all()
    assert tab["bias_robust"].between(0.9, 1.1).all() and tab["kurtosis"].between(2.7, 3.5).all()     # normal specific returns
    assert tab["predicted_vol"].iloc[1:].is_monotonic_increasing                                    # sorted on predicted specific risk
    assert tab.loc["all", "n_obs"] == tab["n_obs"].iloc[1:].sum() and tab.loc["all", "names"] == pytest.approx(tab["names"].iloc[1:].sum())
    assert tab.attrs["weights"] == "equal"
    assert list(tab.attrs["rolling"].columns) == list(tab.index) and tab.attrs["rolling"].index.name == "window_end"
    assert tab.loc["all", "mrad"] < 0.02

    # no shrinkage: the calmest stocks are predicted too calm, the most volatile too volatile; too much: the reverse
    none = evaluate_specific_risk(FactorRiskModel(country_col="country", specific_shrinkage=0.0, **MODEL).fit(panel), start=start)
    strong = evaluate_specific_risk(FactorRiskModel(country_col="country", specific_shrinkage=0.6, **MODEL).fit(panel), start=start)
    assert none.loc["1", "bias"] > none.loc["10", "bias"]
    assert strong.loc["10", "bias"] > 1.04 and strong.loc["10", "bias"] - strong.loc["1", "bias"] > 0.05
    assert strong.loc["10", "bias"] - strong.loc["1", "bias"] > none.loc["10", "bias"] - none.loc["1", "bias"] + 0.08
    assert strong.loc["all", "bias"] == pytest.approx(1.0, abs=0.03)                                  # which the overall figure cannot show

    # other groupings: by size in fifths, capitalization-weighted; by the number of returns a stock has had
    by_size = evaluate_specific_risk(fitted, start=start, by=caps, groups=5, caps=caps)
    assert list(by_size.index) == ["all", "1", "2", "3", "4", "5"] and by_size.attrs["weights"] == "capitalization"
    assert by_size["bias"].between(0.92, 1.08).all()
    assert by_size.loc["1", "predicted_vol"] > by_size.loc["5", "predicted_vol"]                    # small stocks carry more specific risk
    age = fitted.specific_returns_.notna().cumsum()
    by_age = evaluate_specific_risk(fitted, start=start, by=age, bins=[0, 60, 250, np.inf])
    assert list(by_age.index) == ["all", "[0, 60)", "[60, 250)", "[250, inf)"]
    assert by_age.loc["[0, 60)", "names"] < by_age.loc["[250, inf)", "names"]
    assert by_age.loc["[0, 60)", "n_obs"] > 0 and by_age["bias"].between(0.8, 1.2).all()
    listed = panel["ret"].unstack().notna() & panel["ret"].unstack().shift(300).notna()
    old = evaluate_specific_risk(fitted, start=start, universe=listed, groups=4)
    assert old.loc["all", "n_obs"] < tab.loc["all", "n_obs"] and list(old.index) == ["all", "1", "2", "3", "4"]

    with pytest.raises(TypeError, match="factor model"):
        evaluate_specific_risk(RollingCovariance(caps, "covariance", window=100))
    with pytest.raises(ValueError, match="bins"):
        evaluate_specific_risk(fitted, by=age, bins=[10, 5])
    with pytest.raises(ValueError, match="No specific return"):
        evaluate_specific_risk(fitted, start="2100-01-01")
    with pytest.raises(ValueError, match="groups"):
        evaluate_specific_risk(fitted, groups=0)


def test_specific_risk_test_is_fair_in_a_small_universe_and_shows_fat_tails():
    # 40 stocks and 8 factors: a fifth of every specific return is fitted away by the day's regression
    panel, _ = simulate_factor_panel(n_dates=700, n_assets=40, n_industries=4, n_styles=3, seed=SEED)
    settings = dict(min_assets=20, **MODEL)
    adjusted = FactorRiskModel(**settings).fit(panel)
    plain = FactorRiskModel(dof_adjust=False, **settings).fit(panel)
    good = evaluate_specific_risk(adjusted, start=adjusted.first_date(), groups=4)
    low = evaluate_specific_risk(plain, start=plain.first_date(), groups=4)
    assert good.loc["all", "bias"] == pytest.approx(1.0, abs=0.04)
    assert low.loc["all", "bias"] > 1.06 and (low["bias"] > good["bias"]).all()

    fat, _ = simulate_factor_panel(n_dates=700, n_assets=120, n_industries=4, n_styles=3, seed=SEED, t_dof=4.0)
    model = FactorRiskModel(**MODEL).fit(fat)
    tails = evaluate_specific_risk(model, start=model.first_date(), groups=4)
    assert (tails["kurtosis"] > 4.0).all()
    assert (tails["bias_robust"] < tails["bias"]).all()


# ---------------------------------------------------------------------------------------------------
# Predicted against realised betas
# ---------------------------------------------------------------------------------------------------
def test_predicted_betas_are_compared_with_realised_ones(calm):
    panel, truth, fitted = calm
    wide, caps = panel["ret"].unstack(), panel["mkt_cap"].unstack()
    start = wide.index[300]
    rivals = {"truth": _true_model(truth, wide, caps), "factor": fitted, "historical": RollingCovariance(wide, "covariance", window=63)}
    universe = wide.notna() & wide.shift(250).notna()
    tab = evaluate_predicted_beta(rivals, wide, caps=caps, universe=universe, start=start, horizon=63)
    assert list(tab.index) == ["truth", "factor", "historical"]
    assert list(tab.columns) == ["slope", "slope_weighted", "intercept", "correlation", "rank_correlation", "rmse", "rmse_floor",
                                 "error", "error_weighted", "predicted_spread", "realised_spread", "mean_assets", "n_dates"]
    assert (tab["n_dates"] == 7).all() and tab["mean_assets"].nunique() == 1                        # same stocks and dates for all
    # the true covariance predicts betas up to the sampling error of a beta measured on 63 returns. Seven test
    # dates leave the slope itself uncertain (the errors of realised betas are shared by the stocks of an
    # industry), so the bounds are wide; what separates the forecasts is far larger
    assert 0.35 < tab.loc["truth", "slope"] < 1.4
    assert tab.loc["truth", "error"] < 0.2
    assert tab["rmse_floor"].nunique() == 1 and (tab["rmse"] >= tab["error"]).all()
    # betas measured on 63 returns are mostly noise: far too spread out, so the slope is close to 0
    assert tab.loc["historical", "slope"] < 0.25
    assert tab.loc["historical", "predicted_spread"] > 2.5 * tab.loc["truth", "predicted_spread"]
    assert tab.loc["historical", "error"] > 1.8 * tab.loc["factor", "error"]
    assert 0.3 < tab.loc["factor", "slope"] < 1.5 and tab.loc["factor", "error"] < 0.2
    assert tab.loc["factor", "rank_correlation"] > tab.loc["historical", "rank_correlation"]

    by_date = tab.attrs["by_date"]
    assert by_date.index.names == ["model", "date"] and len(by_date) == 21
    days = by_date.xs("factor").index
    assert days[0] == start and (np.diff(wide.index.get_indexer(days)) == 63).all()                   # windows do not overlap
    assert tab.loc["factor", "slope"] == pytest.approx(by_date.xs("factor")["slope"].mean())
    assert tab.loc["factor", "rmse"] == pytest.approx(np.sqrt((by_date.xs("factor")["rmse"] ** 2).mean()))
    # the weighted columns weight each window by the variance of the benchmark over it
    one = by_date.xs("factor")
    variance = one["benchmark_vol"] ** 2
    assert (by_date.xs("truth")["benchmark_vol"] == one["benchmark_vol"]).all() and (one["benchmark_vol"] > 0).all()
    assert tab.loc["factor", "slope_weighted"] == pytest.approx((one["slope"] * variance).sum() / variance.sum())
    excess = ((one["rmse"] ** 2 - one["rmse_floor"] ** 2) * variance).sum() / variance.sum()
    assert tab.loc["factor", "error_weighted"] == pytest.approx(np.sqrt(max(excess, 0.0)))
    twice = evaluate_predicted_beta(fitted, wide, caps=caps, universe=universe, start=start, horizon=63, ann_factor=504)
    assert (twice.attrs["by_date"]["benchmark_vol"].to_numpy() == pytest.approx(np.sqrt(2.0) * one["benchmark_vol"].to_numpy()))
    assert twice.loc["model", "slope_weighted"] == pytest.approx(tab.loc["factor", "slope_weighted"])

    # one model, equal weights by default, a benchmark given as fixed weights or by date
    alone = evaluate_predicted_beta(fitted, wide, universe=universe, start=start, horizon=63)
    assert list(alone.index) == ["model"] and 0.2 < alone.loc["model", "slope"] < 1.6
    cap_now = caps.iloc[-1] / caps.iloc[-1].sum()
    fixed = evaluate_predicted_beta(fitted, wide, benchmark=cap_now, universe=universe, start=start, horizon=63)
    moving = evaluate_predicted_beta(fitted, wide, benchmark=caps.div(caps.sum(axis=1), axis=0), universe=universe, start=start, horizon=63)
    assert moving.loc["model", "slope"] == pytest.approx(tab.loc["factor", "slope"], abs=1e-9)
    assert fixed.loc["model", "slope"] != moving.loc["model", "slope"]
    often = evaluate_predicted_beta(fitted, wide, caps=caps, universe=universe, start=start, horizon=21, step=42)
    assert often.loc["model", "n_dates"] == 12 and often.loc["model", "rmse_floor"] > tab.loc["factor", "rmse_floor"]

    with pytest.raises(ValueError, match="horizon"):
        evaluate_predicted_beta(fitted, wide, horizon=2)
    with pytest.raises(ValueError, match="models is empty"):
        evaluate_predicted_beta({}, wide)
    with pytest.raises(ValueError, match="No test date"):
        evaluate_predicted_beta(fitted, wide, start="2100-01-01")
    with pytest.raises(TypeError, match="wide DataFrame"):
        evaluate_predicted_beta(fitted, wide.stack())


def test_weighted_beta_slope_is_the_one_a_covariance_is_fitted_to():
    # Betas that move closer together when the market moves most: in two windows of eight the market is four times
    # as volatile and every beta lies half as far from 1. A covariance weights days by their squared returns, so the
    # betas of the whole-sample covariance are right where the variance is and too close together in a calm window.
    rng = np.random.default_rng(SEED)
    n, horizon, windows, stressed = 60, 40, 8, (2, 5)
    spread = rng.normal(0.0, 0.4, n)
    spread -= spread.mean()                                             # equal-weighted benchmark: mean beta 1
    rows = [np.zeros(n)]
    for k in range(windows):
        market = rng.normal(0.0, 0.04 if k in stressed else 0.01, horizon)
        beta = 1.0 + (0.5 if k in stressed else 1.0) * spread
        rows.append(np.outer(market, beta) + rng.normal(0.0, 0.002, (horizon, n)))
    returns = pd.DataFrame(np.vstack(rows), index=pd.bdate_range("2020-01-01", periods=1 + horizon * windows),
                           columns=[f"S{i:02d}" for i in range(n)])
    whole = returns.iloc[1:].cov()
    calm_betas = pd.DataFrame(np.outer(1.0 + spread, 1.0 + spread) * 1e-4 + np.eye(n) * 4e-6, index=returns.columns, columns=returns.columns)
    rivals = {"whole sample": lambda date, assets: whole.loc[assets, assets], "calm betas": lambda date, assets: calm_betas.loc[assets, assets]}
    tab = evaluate_predicted_beta(rivals, returns, horizon=horizon)
    by_date = tab.attrs["by_date"]
    assert (tab["n_dates"] == windows).all()
    order = by_date.xs("whole sample")["benchmark_vol"].to_numpy().argsort()
    assert sorted(order[-2:]) == list(stressed)                                    # the two volatile windows
    # the betas of the calm windows: slope 1 in six windows and 0.5 in two, so 0.875 unweighted; by variance the two
    # volatile windows weigh 32 against 6, so (6 + 16) / 38 = 0.58
    calm = by_date.xs("calm betas")["slope"].to_numpy()
    assert calm[list(stressed)] == pytest.approx(0.5, abs=0.02) and np.delete(calm, stressed) == pytest.approx(1.0, abs=0.06)
    assert tab.loc["calm betas", "slope"] == pytest.approx(0.875, abs=0.025)
    assert 0.5 < tab.loc["calm betas", "slope_weighted"] < 0.66
    # the whole-sample covariance: its betas are the variance-weighted ones, so slope_weighted is 1 while the
    # unweighted slope says they are too close together (1.7 in a calm window, 0.86 in a volatile one)
    assert tab.loc["whole sample", "slope_weighted"] == pytest.approx(1.0, abs=0.02)
    assert tab.loc["whole sample", "slope"] > 1.3
    assert tab.loc["whole sample", "error_weighted"] < 0.6 * tab.loc["calm betas", "error_weighted"]
    assert tab.loc["whole sample", "error"] > tab.loc["whole sample", "error_weighted"]
