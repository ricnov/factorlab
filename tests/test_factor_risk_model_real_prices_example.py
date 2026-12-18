"""
Tests of ``examples/factor_risk_model_real_prices.py`` without network.

The example downloads a large panel, so its real run cannot be a test. What is tested here: the whole
scorecard and backtest chain on a simulated market (``--offline``), and each repair the example applies to
real data on a small case where the right answer is known.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

EXAMPLE_FILE = Path(__file__).resolve().parents[1] / "examples" / "factor_risk_model_real_prices.py"
OFFLINE = ["--offline", "--n-dates", "300", "--n-assets", "30", "--window", "120", "--seed", "2", "--processes", "1"]
TEST_DATES = 300 - 120 - 1                 # forecasts start at the end of the window; the last bar has no next return


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("factor_risk_model_real_prices", EXAMPLE_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["factor_risk_model_real_prices"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def run(example):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        out = example.main(OFFLINE)
    out["printed"] = printed.getvalue()
    return out


# ------------------------------------------------------------------------------------------------ the offline run
def test_scorecard_has_every_model_period_and_test(example, run):
    card = run["scorecard"]
    models = [f"factor model, regime {h:g}d" for h in example.HALF_LIVES] + [example.OWN_MARKET] + list(example.ROLLING)
    assert list(card.index.get_level_values("model").unique()) == models
    periods = set(card.index.get_level_values("period"))
    assert {"all", "calm", "shock", "after"} <= periods
    assert any(str(p).startswith("Q:") for p in periods)
    for test in example.TESTS:
        grid = example.by_period(card, test, "bias", ["calm", "shock", "after"])
        assert list(grid.columns) == ["all", "calm", "shock", "after"]
        assert np.isfinite(grid.to_numpy(dtype=float)).all()
    n = card.attrs["n_dates"]
    assert n["all"] == TEST_DATES == n["calm"] + n["shock"] + n["after"]
    assert set(card.attrs["precision"].index.get_level_values(0)) == set(models)


def test_periods_show_what_the_pooled_figure_hides(example, run):
    # 20 seeds of this configuration, 42-day half-life: 1.23 to 1.38 in the shock, 0.59 to 0.69 after it.
    # With 10 days: 0.77 to 0.93 after the shock, closer to 1 on every seed.
    bias = example.by_period(run["scorecard"], "random_long_short", "bias", ["calm", "shock", "after"])
    slow, fast = bias.loc["factor model, regime 42d"], bias.loc["factor model, regime 10d"]
    assert slow["shock"] > 1.0 > slow["after"]
    assert abs(fast["after"] - 1.0) < abs(slow["after"] - 1.0)
    share = example.quarters_in_band(run["scorecard"], "random_long_short")
    assert ((share >= 0.0) & (share <= 1.0)).all()


def test_backtest_reports_predicted_and_realised_tracking_error(example, run):
    runs = run["backtests"]
    assert list(runs) == [f"regime {h:g}d" for h in example.HALF_LIVES]
    for result in runs.values():
        daily = result["daily"]
        assert result["failed"] == 0
        assert len(daily) == TEST_DATES - 1                         # the first trade only builds the portfolio
        assert np.isfinite(daily[["predicted_te", "active_return", "benchmark_return"]].to_numpy()).all()
        assert (daily["forecast_date"] < daily.index).all()
        # 20 seeds: the forecast for the weights held peaks at the limit (3.0%), no rebalance fails, and the bias
        # statistic of the active returns over the whole test is 0.82 to 1.08
        assert daily["predicted_te"].max() < 1.2 * example.TE_LIMIT + 0.005
        table = example.tracking_error_table(daily, {"first half": (None, daily["forecast_date"].iloc[len(daily) // 2 - 1]),
                                                     "second half": (daily["forecast_date"].iloc[len(daily) // 2], None)})
        assert table.loc["all", "days"] == len(daily) == table.loc["first half", "days"] + table.loc["second half", "days"]
        assert 0.4 < table.loc["all", "bias"] < 2.5
    assert "3. Backtest" in run["printed"] and "2. Scorecard" in run["printed"]


def test_backtest_can_be_skipped(example):
    with contextlib.redirect_stdout(io.StringIO()):
        out = example.main(["--offline", "--n-dates", "220", "--n-assets", "30", "--window", "100", "--skip-backtest",
                            "--processes", "1"])
    assert "backtests" not in out and len(out["scorecard"])


def test_use4_tests_are_run_and_printed(example, run):
    # 16 seeds of this configuration: bias of the portfolios optimized on random alphas 0.95 to 1.02 for the factor
    # model, 1.57 to 1.66 for the sample covariance and 1.12 to 1.22 for Ledoit-Wolf; MRAD of the same portfolios
    # 0.15 to 0.20 against 0.67 to 0.79; specific risk 0.96 to 1.01 overall, 0.79 to 0.86 on the robust statistic
    card, tests = run["scorecard"], run["use4_tests"]
    assert card.attrs["bias_window"] == example.bias_window(TEST_DATES) == TEST_DATES // 3    # shorter than three years
    assert example.bias_window(2752) == 252 and example.bias_window(131, horizon=21) == 12
    whole = card.xs("all", level="period")
    mrad = whole["mrad"].unstack("test")
    factor, sample = "factor model, regime 21d", "sample covariance"
    assert np.isfinite(mrad.loc[factor, list(example.ROLLING_TESTS)].to_numpy(dtype=float)).all()
    assert np.isnan(mrad.loc[sample, "eigenfactors_low"])                              # only a factor model has eigenfactors
    assert (whole["rolling_bias_min"] <= whole["rolling_bias_max"]).loc[whole["mrad"].notna()].all()
    optimized = example.by_period(card, "optimized", "bias", ["calm", "shock", "after"])
    assert np.isfinite(optimized.to_numpy(dtype=float)).all()
    assert abs(optimized.loc[factor, "all"] - 1.0) < 0.1 < 0.4 < optimized.loc[sample, "all"] - 1.0
    assert 1.05 < optimized.loc["Ledoit-Wolf", "all"] < optimized.loc[sample, "all"]
    assert mrad.loc[sample, "optimized"] > 2.0 * mrad.loc[factor, "optimized"]

    factors = tests["factors"]
    groups = factors.attrs["groups"]
    assert list(groups.index) == ["market", "industry", "style", "all factors", "industry pairs"]
    assert list(groups["n_portfolios"]) == [1, 6, 3, 10, 15] and len(factors) == 10
    assert abs(groups.loc["all factors", "bias"] - 1.0) < 0.08
    specific = tests["specific"]
    assert list(specific.index) == ["all"] + [str(k) for k in range(1, 11)]
    assert abs(specific.loc["all", "bias"] - 1.0) < 0.08
    assert specific.loc["all", "bias_robust"] < specific.loc["all", "bias"] - 0.08       # Student-t specific returns
    short = tests["short_history"]
    assert short.loc["all", "n_obs"] == specific.loc["all", "n_obs"] == short.drop(index="all")["n_obs"].sum()
    betas = tests["betas"]
    assert list(betas.index) == ["factor model", example.OWN_MARKET, "historical, 120 days"] and (betas["n_dates"] == 2).all()
    assert betas.loc["historical, 120 days", "predicted_spread"] > 1.3 * betas.loc["factor model", "predicted_spread"]
    for text in ("4. Tests of the USE4 notes", "MRAD by test portfolio", "optimized on random alphas", "pure factor portfolio",
                 "Specific risk by decile", "Predicted against realised betas", "market, own var.", "GARCH of the market factor"):
        assert text in run["printed"]


def test_default_model_is_scored_beside_the_one_without_the_market_forecast(example, run):
    # The default model gives the market factor a GARCH forecast from its 252nd return, so on the last 47 of the
    # 179 forecast dates. `OWN_MARKET` is the same model with the market factor's own variance throughout.
    card, tests = run["scorecard"], run["use4_tests"]
    whole = card.xs("all", level="period")
    default, own = whole.xs("factor model, regime 21d", level="model"), whole.xs(example.OWN_MARKET, level="model")
    assert np.isfinite(own["bias"].to_numpy(dtype=float)).all()
    # the same model but for the market factor's variance: a market-neutral test does not see the difference
    assert own.loc["random_long_short", "bias"] == pytest.approx(default.loc["random_long_short", "bias"], abs=0.01)
    assert own.loc["cap_weight", "bias"] != default.loc["cap_weight", "bias"]
    assert own.loc["cap_weight", "bias"] == pytest.approx(default.loc["cap_weight", "bias"], abs=0.15)
    factors, without = tests["factors"], tests["factors_own"]
    assert list(without.index) == list(factors.index)
    others = [name for name in factors.index if name != "market"]
    assert without.loc["market", "bias"] != factors.loc["market", "bias"]
    assert np.allclose(without.loc[others, "bias"], factors.loc[others, "bias"], atol=0.02)
    estimates = tests["garch_parameters"]
    assert len(estimates) == 3 and list(estimates["n_obs"]) == [252, 273, 294]
    assert (estimates["persistence"] < 1.0).all() and (estimates["long_run_variance"] > 0.0).all()
    # at a horizon the model is fitted for that horizon
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        out = example.main(OFFLINE + ["--horizon", "5", "--skip-backtest", "--skip-use4"])
    monthly = out["scorecard"].xs("all", level="period")
    for name in ("factor model, regime 21d", example.OWN_MARKET):
        assert np.isfinite(monthly.xs(name, level="model")["bias"].to_numpy(dtype=float)).all()
    # and the scorecard can leave the comparison out
    panel, styles, periods = example.simulated_panel(300, 30, 2, 120)
    plain = example.scorecard(panel, styles, periods, window=120, half_lives=(21.0,), rolling={}, own_market=False)
    assert list(plain.index.get_level_values("model").unique()) == ["factor model, regime 21d"]


def test_use4_tests_can_be_skipped(example):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        out = example.main(["--offline", "--n-dates", "220", "--n-assets", "30", "--window", "100", "--skip-backtest",
                            "--skip-use4", "--processes", "1"])
    assert "use4_tests" not in out and "4. Tests" not in printed.getvalue()
    assert "optimized" in out["scorecard"].index.get_level_values("test")               # the scorecard still has them


# -------------------------------------------------------------------------------------------- the parameter sets
def models_of(panel, styles, example):
    """Factor names of the default model on `panel`."""
    from factorlab.risk import FactorRiskModel

    return list(FactorRiskModel(**example.factor_settings(panel, styles)).fit(panel).factors_)


def test_calm_and_stress_dates(example):
    days = pd.bdate_range("2021-01-04", periods=30)
    periods = {"before": (days[0], days[9]), "crash": (days[10], days[14]), "after": (days[15], None),
               "second": [(days[22], days[23])]}
    one = example.calm_and_stress(periods, ["crash"], days)
    assert one == {"calm": [(days[0], days[9]), (days[15], days[29])], "stress": [(days[10], days[14])]}
    # three bars ahead: the forecasts of the two days before the crash run into it and are neither calm nor stress
    three = example.calm_and_stress(periods, ["crash"], days, horizon=3)
    assert three == {"calm": [(days[0], days[7]), (days[15], days[29])], "stress": [(days[10], days[14])]}
    two = example.calm_and_stress(periods, ["crash", "second"], days, horizon=2)
    assert two["calm"] == [(days[0], days[8]), (days[15], days[20]), (days[24], days[29])]
    assert two["stress"] == [(days[10], days[14]), (days[22], days[23])]
    assert example.calm_and_stress(periods, [], days, horizon=5) == {"calm": [(days[0], days[29])], "stress": []}


def test_serial_multiples_measure_what_newey_west_lags_would_add(example):
    rng = np.random.default_rng(5)
    n, a = 4000, 0.3
    shocks = rng.standard_normal((n, 3))
    trending = shocks.copy()
    for t in range(1, n):
        trending[t, 0] = a * trending[t - 1, 0] + np.sqrt(1.0 - a * a) * shocks[t, 0]
    trending[:, 2] *= np.where(np.arange(n) > 2000, 5.0, 1.0)                 # a change of volatility is not serial correlation
    table = example.serial_multiples(pd.DataFrame(trending, columns=["trend", "none", "shift"]))
    expected = 1.0 + 2.0 * sum((1.0 - l / 6.0) * a ** l for l in range(1, 6))    # 1.65
    assert table.loc["trend", "multiple"] == pytest.approx(expected, abs=0.15)
    assert table.loc["trend", "rho_1"] == pytest.approx(a, abs=0.05)
    assert table["standard_error"].to_numpy() == pytest.approx(2.0 * np.sqrt(55.0 / 36.0 / table["n_obs"].to_numpy()))
    for name in ("none", "shift"):
        assert abs(table.loc[name, "multiple"] - 1.0) < 3.0 * table.loc[name, "standard_error"]
    # all columns together: the specific returns of many stocks
    pooled = example.serial_multiples(pd.DataFrame(rng.standard_normal((500, 40))), pooled=True)
    assert list(pooled.index) == ["all"] and pooled.loc["all", "n_obs"] > 19000
    assert pooled.loc["all", "multiple"] == pytest.approx(1.0, abs=0.06)
    one_lag = example.serial_multiples(pd.DataFrame(trending[:, :1], columns=["trend"]), lags=1)
    assert one_lag.loc["trend", "multiple"] == pytest.approx(1.0 + a, abs=0.06)


def test_parameter_sets_are_tested_against_the_defaults(example):
    from factorlab.risk import FactorRiskModel, compare_risk_models

    panel, styles, periods = example.simulated_panel(300, 30, 2, 120)
    sets = {"own market variance": {"market_vol": None}, "lags": {"nw_lags": 2, "corr_nw_lags": 1, "specific_nw_lags": 0}}
    result = example.parameter_sets(panel, styles, periods, ["shock"], sets=sets, horizons=(1, 5), window=120,
                                    n_random=20, n_optimized=10)
    assert result.index.names == ["horizon", "model", "period", "test"]
    assert list(result.index.get_level_values("horizon").unique()) == [1, 5]
    assert list(result.index.get_level_values("model").unique()) == [example.DEFAULTS, *sets]
    assert set(result.index.get_level_values("period")) == {"all", "calm", "stress"}
    assert {"cap_weight", "random_long_short", "optimized", "min_variance"} <= set(result.index.get_level_values("test"))
    assert result.attrs["baseline"] == example.DEFAULTS
    assert result.xs(example.DEFAULTS, level="model")[["qlike_diff", "qlike_t"]].isna().all().all()
    others = result.drop(index=example.DEFAULTS, level="model")
    assert others["qlike_diff"].notna().all()
    # every date is calm or stress at one bar; at five the four dates before the shock are neither
    counts = result.attrs["n_dates"]
    assert counts[1]["all"] == TEST_DATES == counts[1]["calm"] + counts[1]["stress"]
    assert counts[5]["all"] == TEST_DATES - 4 and counts[5]["calm"] + counts[5]["stress"] == counts[5]["all"] - 4
    assert counts[5]["stress"] == counts[1]["stress"]
    precision = result.attrs["precision"]
    assert precision.index.names == ["horizon", "model", "period"]
    assert precision.xs(example.DEFAULTS, level="model")["min_variance_var_ratio"].isna().all()
    assert precision.drop(index=example.DEFAULTS, level="model")["min_variance_var_ratio"].notna().all()
    # the serial correlation the lags would pick up, for every factor of the default model and for specific returns
    serial = result.attrs["serial"]
    assert list(serial.index[:-1]) == models_of(panel, styles, example) and serial.index[-1] == "specific returns"
    assert set(serial["group"]) == {"market", "industry", "style", "specific"}
    assert serial["multiple"].between(0.3, 1.7).all()

    # the same as fitting the models and comparing them in one call; the GARCH forecast of the market factor, which
    # every set has that does not switch it off, is made for the horizon
    wide = example.wide_inputs(panel, 120)
    dates = wide["returns"].index
    settings = example.factor_settings(panel, styles)
    models = {example.DEFAULTS: FactorRiskModel(**settings, horizon=5).fit(panel),
              "own market variance": FactorRiskModel(**settings, market_vol=None).fit(panel),
              "lags": FactorRiskModel(**settings, horizon=5, **sets["lags"]).fit(panel)}
    direct = compare_risk_models(models, wide["returns"], baseline=example.DEFAULTS, start=dates[120], end=dates[-6], step=1,
                                 horizon=5, universe=wide["eligible"], caps=wide["caps"], n_random=20, n_optimized=10,
                                 eigenfactors=False, periods=example.calm_and_stress(periods, ["shock"], dates, 5))
    pd.testing.assert_frame_equal(result.xs(5, level="horizon"), direct, check_exact=False, rtol=1e-9)
    pd.testing.assert_frame_equal(precision.xs(5, level="horizon"), direct.attrs["precision"], check_exact=False, rtol=1e-9)
    # lags change the forecasts of the model, the market factor's forecast the index and not the long-short portfolios
    lagged = result.loc[(1, "lags", "all")]
    assert lagged.loc["cap_weight", "qlike_diff"] != 0.0
    own = result.loc[(1, "own market variance", "all")]
    assert own.loc["cap_weight", "qlike_diff"] != 0.0
    assert abs(own.loc["random_long_short", "qlike_diff"]) < 0.2 * abs(own.loc["cap_weight", "qlike_diff"])

    with pytest.raises(ValueError, match="name of the baseline"):
        example.parameter_sets(panel, styles, periods, ["shock"], sets={example.DEFAULTS: {}}, window=120)


def test_parameter_sets_are_an_option_of_the_run(example, run):
    assert "parameter_sets" not in run and "5. Parameter sets" not in run["printed"]
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        out = example.main(OFFLINE + ["--parameters", "--skip-backtest", "--skip-use4"])
    text = printed.getvalue()
    result = out["parameter_sets"]
    assert list(result.index.get_level_values("model").unique()) == [example.DEFAULTS, *example.PARAMETER_SETS]
    assert list(result.index.get_level_values("horizon").unique()) == list(example.PARAMETER_HORIZONS)
    assert "5. Parameter sets against the library defaults" in text
    assert "Serial correlation of the returns that are scored" in text and "specific returns of all stocks together" in text
    assert "Forecasts for 1 day, made every day" in text and "Forecasts for 21 days, made every day" in text
    for name in example.PARAMETER_SETS:
        assert text.count(f"\n   {name} ") == 6                # three tables per horizon
    assert all(len(line) == len(line.rstrip()) for line in text.splitlines())
    # the sets of the USE4 notes are spelled as its tables give them
    short, long = example.PARAMETER_SETS["USE4S"], example.PARAMETER_SETS["USE4L"]
    assert (short["vol_half_life"], short["regime_half_life"], short["specific_half_life"]) == (84.0, 42.0, 84.0)
    assert (long["vol_half_life"], long["regime_half_life"], long["specific_half_life"]) == (252.0, 168.0, 252.0)
    for use4 in (short, long):
        assert (use4["nw_lags"], use4["corr_nw_lags"], use4["specific_nw_lags"]) == (5, 2, 5)
        assert (use4["corr_half_life"], use4["specific_nw_half_life"]) == (504.0, 252.0)


# ------------------------------------------------------------------------------------------------ short histories
def test_late_listings_take_the_start_of_a_history_away(example):
    from factorlab.risk.characteristics import style_characteristics

    panel, styles, _ = example.simulated_panel(300, 30, 2, 120)
    dates = panel.index.get_level_values(0).unique()
    listings = example.late_listings(panel, groups=3, edge=60, seed=5)
    assert list(listings.index) == sorted(panel.index.get_level_values(1).unique())
    assert listings["group"].value_counts().sort_index().tolist() == [10, 10, 10]
    assert listings["cut"].between(60, 240).all() and listings["cut"].nunique() > 20
    pd.testing.assert_frame_equal(listings, example.late_listings(panel, groups=3, edge=60, seed=5))
    assert not listings.equals(example.late_listings(panel, groups=3, edge=60, seed=6))
    assert len(example.late_listings(panel, groups=3, edge=101)) == 0          # a stock needs three times `edge` rows

    # one characteristic the library can compute again from the shorter history, and the simulated ones it cannot
    panel = panel.join(style_characteristics(panel, styles=["reversal"]))
    cut = listings.loc[listings["group"] == 0, "cut"]
    short = example.listed_late(panel, cut, ["reversal", *styles], hide=40)
    assert len(short) == len(panel) - int(cut.sum())
    untouched = ["ret", "close", "mkt_cap", "industry", "signal"]
    for ticker in cut.index:
        before, after = panel.xs(ticker, level=1), short.xs(ticker, level=1)
        assert after.index[0] == dates[cut[ticker]] and len(after) == 300 - cut[ticker]
        pd.testing.assert_frame_equal(after[untouched], before[untouched].iloc[cut[ticker]:])
        assert after[styles].iloc[:40].isna().all().all()
        pd.testing.assert_frame_equal(after[styles].iloc[40:], before[styles].iloc[cut[ticker] + 40:])
        # the return of 21 bars has no value until half a window of the shorter history is there, and its old one after a full window
        assert after["reversal"].iloc[:10].isna().all() and after["reversal"].iloc[21:].notna().all()
        np.testing.assert_allclose(after["reversal"].iloc[21:], before["reversal"].iloc[cut[ticker] + 21:], rtol=1e-9)
    others = ~short.index.get_level_values(1).isin(cut.index)
    pd.testing.assert_frame_equal(short[others], panel[~panel.index.get_level_values(1).isin(cut.index)])


def test_paired_difference_is_a_ratio_of_sums_with_a_newey_west_error(example):
    rng = np.random.default_rng(3)
    count = rng.integers(1, 6, size=400).astype(float)
    difference = count * 0.1 + np.sqrt(count) * rng.standard_normal(400)
    mean, t = example.paired_difference(difference, count, lags=0)
    assert mean == pytest.approx(difference.sum() / count.sum())
    u = difference - mean * count
    assert t == pytest.approx(mean * count.sum() / np.sqrt(u @ u))
    assert 0.05 < mean < 0.15 and t > 2.0
    # differences that persist from date to date are less evidence than as many independent ones
    slow = np.repeat(rng.standard_normal(40), 10) + 0.2
    ones = np.ones(400)
    assert abs(example.paired_difference(slow, ones, lags=10)[1]) < 0.5 * abs(example.paired_difference(slow, ones, lags=0)[1])
    assert np.isnan(example.paired_difference(np.zeros(5), np.zeros(5))).all()


def test_short_histories_score_stocks_listed_late(example):
    from factorlab.risk import FactorRiskModel

    panel, styles, _ = example.simulated_panel(300, 60, 2, 120)
    dates = panel.index.get_level_values(0).unique()
    settings = dict(first=dates[120], bins=(0, 20, 60, 120), groups=3, edge=60, hide=40)
    result = example.short_histories(panel, styles, repeats=1, **settings)
    a = result.attrs
    names = list(example.SHORT_HISTORY_SETS)
    old, new, fit = names
    assert (old, new) == (example.SIZE_DECILE, example.DEFAULTS) and a["baseline"] == old
    assert result.index.names == ["sample", "risk", "model", "returns"]
    assert set(result.index.get_level_values("sample")) == {"listed late"}        # nothing enters a simulated market late
    assert set(result.index.get_level_values("risk")) == {"specific", "total"}
    assert list(result.index.get_level_values("returns").unique()) == ["0-19", "20-59", "60-119"]
    assert a["n_stocks"] == {"eligible": 60, "listed late": a["n_stocks"]["listed late"], "new listings": 0}
    assert 40 <= a["n_stocks"]["listed late"] <= 60
    # every model is scored on the same stock-days, and the baseline is not compared with itself
    assert (result["n_obs"].unstack("model").nunique(axis=1) == 1).all()
    assert result.xs(old, level="model")[["qlike_diff", "qlike_t"]].isna().all().all()
    assert result.xs(new, level="model")[["qlike_diff", "qlike_t"]].notna().all().all()
    # fitted exposures change the specific returns: their loss is compared on the total risk only
    assert a["own_target"] == [fit]
    assert result.xs((fit, "specific"), level=("model", "risk"))["qlike_diff"].isna().all()
    assert result.xs((fit, "total"), level=("model", "risk"))["qlike_diff"].notna().all()
    assert result["bias"].between(0.5, 2.0).all()

    # the hidden characteristics leave risk of the factors in the specific returns, the same with both specific risks
    explained, distance = a["explained"], a["distance"]
    pd.testing.assert_series_equal(explained.loc[old], explained.loc[new], check_names=False)
    assert explained.loc[old, "0-19"] > 1.02 and explained.loc[fit].notna().all()
    assert list(distance.columns) == styles and np.allclose(distance.loc[[old, new]], 1.0)
    assert distance.loc[fit].between(0.5, 2.0).all() and not np.allclose(distance.loc[fit], 1.0)
    mature = a["mature"]
    assert list(mature.index) == names and mature["n_obs"].nunique() == 1 and np.isnan(mature.loc[old, "qlike_t"])

    # the first cell again, from the models fitted here
    listings = example.late_listings(panel, groups=3, edge=60)
    z2 = n = 0.0
    for group in range(3):
        cut = listings.loc[listings["group"] == group, "cut"]
        short = example.listed_late(panel, cut, styles, hide=40)
        model = FactorRiskModel(**example.factor_settings(short, styles), specific_structural=False).fit(short)
        residual = model.specific_returns_[list(cut.index)]
        age = residual.notna().cumsum().to_numpy()
        ratio = (residual.shift(-1) ** 2 / model.specific_variances()[list(cut.index)]).to_numpy(dtype=float)
        use = np.isfinite(ratio) & (age < 20) & (np.arange(len(residual)) >= 120)[:, None]
        z2, n = z2 + ratio[use].sum(), n + use.sum()
    cell = result.loc[("listed late", "specific", old, "0-19")]
    assert cell["n_obs"] == n and cell["bias"] == pytest.approx(np.sqrt(z2 / n), rel=1e-9)

    # a second draw lists every stock late again, at another date: twice the listings, pooled with the first
    twice = example.short_histories(panel, styles, repeats=2, **settings)
    assert twice.attrs["repeats"] == 2 and twice.attrs["n_stocks"]["eligible"] == 60
    assert 80 <= twice.attrs["n_stocks"]["listed late"] <= 120
    assert (twice["n_obs"] > 1.5 * result["n_obs"].reindex(twice.index)).all()
    assert twice.loc[("listed late", "specific", old, "0-19"), "bias"] != cell["bias"]
    pd.testing.assert_frame_equal(twice.attrs["mature"], a["mature"])          # the complete panel is the same run

    with pytest.raises(ValueError, match="at least one group"):
        example.short_histories(panel, styles, groups=0)


def test_short_histories_are_an_option_of_the_run(example, run):
    assert "short_histories" not in run and "6. Short histories" not in run["printed"]
    printed = io.StringIO()
    # sixty stocks: with thirty, the stocks left when a group is listed late are too few for a regression
    args = ["--offline", "--n-dates", "300", "--n-assets", "60", "--window", "120", "--seed", "2", "--processes", "1"]
    with contextlib.redirect_stdout(printed):
        out = example.main(args + ["--short-histories", "--skip-backtest", "--skip-use4"])
    text = printed.getvalue()
    result = out["short_histories"]
    assert list(result.index.get_level_values("model").unique()) == list(example.SHORT_HISTORY_SETS)
    assert result.attrs["bins"] == list(example.HISTORY_BINS) and result.attrs["groups"] == example.LATE_GROUPS
    assert result.attrs["repeats"] == 1 and example.LATE_REPEATS == 4          # one draw offline, four on real prices
    assert "6. Short histories. Each of the 60 stocks with 180 rows and more is listed late once, in 5 runs" in text
    assert "Specific risk of the stocks listed late" in text and "Total risk of the same stocks" in text
    assert "Squared specific returns of the stocks listed late" in text and "as a share of the distance of zero" in text
    assert "Stocks with 252 returns and more" in text
    assert "entered the panel after the first forecast" not in text
    # a line in each of the two tables for every model; one more, of squared specific returns, for the baseline
    # and for the set with other exposures; and the baseline leads the line of the stocks with a full history
    lines = {example.SIZE_DECILE: 4, example.DEFAULTS: 2, "fitted exposures": 3}
    assert list(lines) == list(example.SHORT_HISTORY_SETS)
    for name, n_lines in lines.items():
        assert text.count(f"\n   {name} ") == n_lines
    assert all(len(line) == len(line.rstrip()) for line in text.splitlines())


# ------------------------------------------------------------------------ finer industries and the wider style set
def test_finer_industries_run_offline_and_are_folded(example):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        out = example.main(["--offline", "--industries", "ff49", "--min-names", "8", "--n-dates", "240", "--n-assets", "150",
                            "--window", "100", "--skip-backtest", "--processes", "1"])
    panel = out["panel"]
    assert example.RISK_INDUSTRY in panel.columns
    assert example.factor_settings(panel, ["style0"])["industry_col"] == example.RISK_INDUSTRY
    # 18 finer industries in 6 sectors: the thin ones are pooled inside their sector, the large ones keep a factor
    labels = panel[example.RISK_INDUSTRY]
    per_day = labels.groupby(level=0).nunique()
    assert 6 <= per_day.min() and per_day.max() < panel["subindustry"].nunique()
    counts = labels.groupby([labels.index.get_level_values(0), labels]).size()
    assert counts.min() >= 4                                     # nothing thinner than the level a label may fall to
    assert labels.str.endswith(": other").any() and labels.isin(panel["subindustry"].unique()).any()
    assert "Risk model industries: ff49, folded below 8 stocks" in printed.getvalue()
    bias = example.by_period(out["scorecard"], "random_long_short", "bias", ["calm", "shock", "after"])
    assert np.isfinite(bias.to_numpy(dtype=float)).all()
    # the default run has no such column and reads the panel's own industries
    plain = example.simulated_panel(120, 30, 1, 60)[0]
    assert example.factor_settings(plain, ["style0"])["industry_col"] == "industry"


def test_risk_industries_and_style_columns(example):
    days = pd.bdate_range("2021-01-01", periods=3)
    names = [f"S{i:02d}" for i in range(33)]
    index = pd.MultiIndex.from_product([days, names], names=["date", "ticker"])
    sector = np.tile(["Tech"] * 23 + ["Money"] * 10, len(days))
    fine = pd.Series(np.tile(["Softw"] * 12 + ["Chips"] * 6 + ["Hardw"] * 5 + ["Banks"] * 10, len(days)), index=index)
    panel = pd.DataFrame({"industry": sector, "in_universe": True}, index=index)
    folded = example.risk_industries(panel, fine, min_names=10)
    assert folded.name == example.RISK_INDUSTRY and folded.index.equals(panel.index)
    day = folded.xs(days[0], level=0)
    # two thin industries of one sector make a pool that is large enough to keep
    assert (day.iloc[:12] == "Softw").all() and (day.iloc[12:23] == "Tech: other").all() and (day.iloc[23:] == "Banks").all()
    assert example.risk_industries(panel, fine, min_names=0).equals(fine.rename(example.RISK_INDUSTRY))
    # without finer labels the sectors themselves are folded, into "Other"
    assert set(example.risk_industries(panel, None, min_names=15)) == {"Tech", "Other"}
    # a row without a sector has no risk industry either: the tests need both
    panel.loc[(days[0], "S00"), "industry"] = None
    assert pd.isna(example.risk_industries(panel, fine, min_names=0).loc[(days[0], "S00")])

    from factorlab.risk.characteristics import CORE_STYLES, STYLE_CHARACTERISTICS
    frame = pd.DataFrame(columns=[*CORE_STYLES, "growth", "leverage", "industry"])
    assert example.style_columns(frame, "core") == (list(CORE_STYLES), [])
    have, absent = example.style_columns(frame, "wide")
    assert have == [*CORE_STYLES, "leverage", "growth"]
    assert absent == ["nonlinear_size", "nonlinear_beta", "dividend_yield", "long_term_reversal", "profitability"]
    assert len(STYLE_CHARACTERISTICS) == len(have) + len(absent)
    assert "revenue" in example.FUNDAMENTALS and "total_assets" in example.FUNDAMENTALS


def test_fine_industries_asks_ken_french_for_the_scheme(example, monkeypatch):
    from factorlab.data.sources import FF12_DEFINITIONS, KenFrenchLibrary

    asked = []

    def definitions(self, n_industries=49):
        asked.append(n_industries)
        return FF12_DEFINITIONS.assign(code="F" + FF12_DEFINITIONS["code"].astype(str))

    monkeypatch.setattr(KenFrenchLibrary, "industry_definitions", definitions)
    sic = pd.Series([7372.0, 6021.0, np.nan], index=["software", "bank", "unknown"])
    labels = example.fine_industries(sic, "ff30")
    assert asked == [30]
    assert labels.index.equals(sic.index) and labels["software"] == "FBusEq" and labels["bank"] == "FMoney"
    assert pd.isna(labels["unknown"])
    assert set(example.INDUSTRY_SCHEMES) == {"ff12", "ff17", "ff30", "ff38", "ff48", "ff49"}


# ------------------------------------------------------------------------------------- repairs applied to real data
def _prices(close, adj, dividends=None, splits=None, ticker="AAA"):
    days = pd.bdate_range("2020-01-01", periods=len(close))
    index = pd.MultiIndex.from_product([days, [ticker]], names=["date", "ticker"])
    return pd.DataFrame({"close": close, "adj_close": adj,
                         "dividends": dividends if dividends is not None else [0.0] * len(close),
                         "splits": splits if splits is not None else [0.0] * len(close)}, index=index)


def test_double_adjustment_is_undone_and_ordinary_events_are_left_alone(example):
    # Day 3: a spin-off worth 30 a share, recorded as a 1.3-for-1 split and as a dividend. `close` is already
    # divided by the split ratio and gains 2%. `adj_close` takes the dividend off the earlier prices as well,
    # against a price that the split has already reduced, and shows +45%.
    close = [100.0, 101.0, 103.02, 104.0]
    cut = 1.0 - 30.0 / 101.0
    adj = [100.0 * cut, 101.0 * cut, 103.02, 104.0]
    spun = _prices(close, adj, dividends=[0, 0, 30.0, 0], splits=[0, 0, 1.3, 0])
    fixed, fixes = example.undo_double_adjustment(spun)
    assert len(fixes) == 1 and fixes[0][1] == "AAA"
    assert fixes[0][2] == pytest.approx(103.02 / (101.0 * cut) - 1.0) and fixes[0][3] == pytest.approx(0.02)
    returns = fixed["adj_close"].pct_change()
    assert returns.iloc[1:].tolist() == pytest.approx([0.01, 0.02, 104.0 / 103.02 - 1.0])
    assert spun["adj_close"].iloc[0] == pytest.approx(100.0 * cut)             # the input is not changed

    # an ordinary 2-for-1 split and an ordinary dividend: nothing to repair
    plain = _prices([50.0, 50.5, 51.0, 51.5], [49.0, 49.5, 50.5, 51.0], dividends=[0, 0, 0.5, 0], splits=[0, 2.0, 0, 0])
    same, none = example.undo_double_adjustment(plain)
    assert none == [] and same is plain
    assert example.undo_double_adjustment(plain[["close", "adj_close"]])[1] == []


def test_share_counts_filed_in_thousands_are_rescaled_and_wild_values_dropped(example):
    days = pd.bdate_range("2020-01-01", periods=10)
    shares = pd.DataFrame({"A": [1.00e9, 1.01e9, 1.01e6, 1.02e9, 1.02e9, 1.02e3, 1.03e9, 2.1e10, 1.03e9, 1.04e9],
                           "B": [5.0e7] * 9 + [np.nan], "C": [2.0e8, 0.0, 2.0e8, -1.0, 2.0e8, 2.0e8, 2.1e8, 2.1e8, 2.1e8, 2.1e8]},
                          index=days)
    clean, rescaled, dropped = example.clean_share_counts(shares)
    assert rescaled == 2 and dropped == 1
    assert clean["A"].iloc[2] == pytest.approx(1.01e9) and clean["A"].iloc[5] == pytest.approx(1.02e9)
    assert np.isnan(clean["A"].iloc[7])                              # twenty times the usual level: dropped
    assert clean["B"].iloc[:9].tolist() == pytest.approx([5.0e7] * 9) and np.isnan(clean["B"].iloc[9])
    assert np.isnan(clean["C"].iloc[1]) and np.isnan(clean["C"].iloc[3])     # zero and negative counts


def test_reported_share_counts_move_to_todays_split_basis(example):
    days = pd.bdate_range("2020-01-01", periods=6)
    reported = pd.DataFrame({"A": [100.0, 400.0], "B": [10.0, 10.0]}, index=[days[0], days[3]])
    splits = pd.DataFrame({"date": [days[3], days[5]], "ticker": ["A", "ZZZ"], "ratio": [4.0, 2.0]})
    out = example.on_split_basis(reported, splits, days)
    assert out["A"].tolist() == [400.0] * 6                        # 100 shares before a 4-for-1 split are 400 today
    assert out["B"].tolist() == [10.0] * 6


def test_capitalization_is_shared_between_classes_that_are_members(example):
    days = pd.bdate_range("2020-01-01", periods=2)
    index = pd.MultiIndex.from_product([days, ["GOOG", "GOOGL", "KDP", "DPS", "XYZ"]], names=["date", "ticker"])
    cap = pd.Series([1000.0, 1000.0, 40.0, 40.0, 7.0] * 2, index=index)
    company = pd.Series(["1", "1", "2", "2", None] * 2, index=index, dtype=object)
    member = pd.Series([True, True, True, False, True, True, False, True, False, True], index=index)
    out = example.split_share_classes(cap, company, member)
    assert out.loc[(days[0], "GOOG")] == 500.0 and out.loc[(days[0], "GOOGL")] == 500.0
    assert out.loc[(days[0], "KDP")] == 40.0 and out.loc[(days[0], "DPS")] == 40.0     # one member: not halved
    assert out.loc[(days[1], "GOOGL")] == 1000.0                    # the other class is not a member that day
    assert out.loc[(days[0], "XYZ")] == 7.0                         # no company id: left alone


def test_cik_matching_uses_dates_to_tell_holders_of_a_ticker_apart(example):
    end = pd.Timestamp("2026-12-11")
    wikipedia = pd.Series({"AAPL": 320193.0})
    last_price = pd.Series({"AAPL": end, "OLD": pd.Timestamp("2018-06-29"), "MOVED": end - pd.Timedelta(days=1),
                            "TWICE": pd.Timestamp("2015-03-31"), "HAND": pd.Timestamp("2019-01-31"),
                            "LOST": pd.Timestamp("2017-05-31")})
    member_end = pd.Series({"OLD": pd.Timestamp("2018-06-20"), "TWICE": pd.Timestamp("2015-03-20")})
    active = pd.DataFrame({"ticker": ["MOVED", "TWICE"], "cik": ["0000000077", "0000000099"], "name": ["Moved", "Later"]})
    delisted = pd.DataFrame({
        "ticker": ["OLD", "TWICE", "TWICE", "LOST", "NOCIK"],
        "cik": ["0000000011", "0000000022", "0000000033", "0000000044", None],
        "name": ["Old Co", "First holder", "Second holder", "Other", "x"],
        "delisted": pd.to_datetime(["2018-07-02", "2015-04-01", "2022-09-30", "2021-01-15", "2019-01-01"]),
    })
    out = example.match_ciks(["AAPL", "OLD", "MOVED", "TWICE", "HAND", "LOST", "NEVER"], wikipedia, last_price, member_end,
                             end, active=active, delisted=delisted, manual={"HAND": "0000000055"})
    assert out.loc["AAPL"].tolist() == ["0000320193", "wikipedia"]
    assert out.loc["OLD"].tolist() == ["0000000011", "massive delisted"]
    assert out.loc["MOVED"].tolist() == ["0000000077", "massive active"]       # left the index, still trades
    assert out.loc["TWICE", "cik"] == "0000000022"                  # the 2015 holder, not today's and not the 2022 one
    assert out.loc["HAND"].tolist() == ["0000000055", "manual"]
    assert pd.isna(out.loc["LOST", "cik"]) and out.loc["LOST", "how"] == "not found"    # delisted four years apart
    assert out.loc["NEVER", "how"] == "no price"
    without = example.match_ciks(["AAPL", "OLD"], wikipedia, last_price, member_end, end)
    assert without.loc["AAPL", "cik"] == "0000320193" and pd.isna(without.loc["OLD", "cik"])


def test_survivorship_counts_member_days_without_price(example):
    days = pd.bdate_range("2020-01-01", periods=10)
    intervals = pd.DataFrame({"id": ["A", "B", "C", "D"], "start": [days[0]] * 4,
                              "end": [pd.NaT, days[5], days[5], pd.NaT]})
    rows = [(d, "A") for d in days] + [(d, "B") for d in days[:3]] + [(d, "D") for d in days]
    panel = pd.DataFrame({"close": 1.0, "mkt_cap": 1.0, "industry": "x"}, index=pd.MultiIndex.from_tuples(rows, names=["date", "ticker"]))
    panel.loc[(days[0], "D"), "mkt_cap"] = np.nan
    report = example.survivorship(panel, intervals, days[0])
    assert report["ever_members"] == 4 and report["departed"] == 2
    assert report["departed_without_price"] == 1 and report["departed_partly_priced"] == 1      # C and B
    assert report["member_days"] == 30 and report["member_days_missing"] == 7                    # B 2, C 5
    assert report["priced"] == pytest.approx(23 / 30) and report["usable"] == pytest.approx(22 / 30)
    assert report["priced_worst_day"] == pytest.approx(0.5)
    assert report["missing"].to_dict() == {"C": 5, "B": 2}
    member = example.membership(intervals, days)
    assert member["B"].sum() == 5 and member["A"].all()
