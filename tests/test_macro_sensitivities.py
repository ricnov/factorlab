"""Macro sensitivities as style characteristics: the shocks, the rolling regression, the simulated series that
move the stocks, and what the risk model gains from the sensitivity (with the placebo that keeps it honest)."""
import numpy as np
import pandas as pd
import pytest

from factorlab.risk import FactorRiskModel, evaluate_risk_model, tilt_portfolios
from factorlab.risk.characteristics import MACRO_LOG_SERIES, macro_sensitivities, macro_shocks
from factorlab.risk.simulation import simulate_factor_panel


# ------------------------------------------------------------------------------------------------ shocks
def test_a_rate_changes_and_a_price_returns():
    days = pd.bdate_range("2024-01-01", periods=6)
    levels = pd.DataFrame({"rate": [4.0, 4.1, 3.9, 3.9, 4.2, 4.0], "oil": [70.0, 77.0, 70.0, 70.0, 63.0, 70.0],
                           "spread": [1.0, 1.5, 1.5, 1.2, 1.2, 1.0]}, index=days)
    shocks = macro_shocks(levels)
    assert list(shocks.columns) == ["rate", "oil", "spread"] and shocks.index.equals(days) and shocks.index.name == "date"
    assert shocks.iloc[0].isna().all()
    assert np.allclose(shocks["rate"].iloc[1:], [0.1, -0.2, 0.0, 0.3, -0.2])
    assert np.allclose(shocks["oil"].iloc[1:], np.log([1.1, 1 / 1.1, 1.0, 0.9, 1 / 0.9]))        # "oil" is read as a price
    assert np.allclose(shocks["spread"].iloc[1:], [0.5, 0.0, -0.3, 0.0, -0.2])
    assert {"oil", "dollar", "euro"} <= set(MACRO_LOG_SERIES) and "rate" not in MACRO_LOG_SERIES
    # the prices can be named: here the spread is treated as one and oil is not
    named = macro_shocks(levels, log=["spread"])
    assert np.allclose(named["oil"].iloc[1:], [7.0, -7.0, 0.0, -7.0, 7.0])
    assert np.allclose(named["spread"].iloc[1:], np.log([1.5, 1.0, 0.8, 1.0, 1 / 1.2]))
    assert np.allclose(macro_shocks(levels, log=[])["oil"].iloc[1:], [7.0, -7.0, 0.0, -7.0, 7.0])
    # rows out of order and text values are read as they should be
    mixed = levels.astype(object).iloc[::-1]
    mixed.iloc[0, 0] = "4.0"
    pd.testing.assert_frame_equal(macro_shocks(mixed), shocks)


def test_a_holiday_of_the_series_puts_the_change_on_the_next_bar():
    calendar = pd.bdate_range("2024-01-01", periods=8)
    # no quote on the third and fourth bars, and one on a Saturday no bar has
    quotes = pd.Series([4.0, 4.1, 4.4, 4.5, 4.6, 4.7, 4.9],
                       index=[calendar[0], calendar[1], calendar[4], pd.Timestamp("2024-01-06"), calendar[5], calendar[6], calendar[7]])
    shocks = macro_shocks(quotes.to_frame("rate"), calendar)["rate"]
    assert shocks.index.equals(calendar)
    assert np.allclose(shocks.iloc[1:], [0.1, 0.0, 0.0, 0.3, 0.2, 0.1, 0.2])
    # the calendar may be the dates of a panel, repeated and in any order
    again = macro_shocks(quotes.to_frame("rate"), list(calendar[::-1]) * 2)["rate"]
    pd.testing.assert_series_equal(again, shocks, check_freq=False)
    # a level is carried for max_stale bars: past that it is missing, and so is the change across the gap
    short = macro_shocks(quotes.to_frame("rate"), calendar, max_stale=1)["rate"]
    assert np.allclose(short.iloc[1:3], [0.1, 0.0]) and short.iloc[3:5].isna().all()
    assert np.allclose(short.iloc[5:], [0.2, 0.1, 0.2])
    none = macro_shocks(quotes.to_frame("rate"), calendar, max_stale=0)["rate"]
    assert np.isfinite(none.iloc[1]) and none.iloc[2:5].isna().all() and np.isfinite(none.iloc[5])


def test_bars_after_the_last_quote_have_no_shock():
    calendar = pd.bdate_range("2024-01-01", periods=10)
    levels = pd.DataFrame({"rate": np.linspace(4.0, 4.9, 10), "oil": np.linspace(70.0, 79.0, 10)}, index=calendar)
    levels.loc[calendar[6]:, "oil"] = np.nan                      # the oil price comes a week late
    shocks = macro_shocks(levels, calendar)
    assert shocks["rate"].iloc[1:].notna().all()
    assert shocks["oil"].iloc[1:6].notna().all() and shocks["oil"].iloc[6:].isna().all()
    # a series that starts late has no shock on its first bar either
    late = levels.copy()
    late.loc[:calendar[3], "rate"] = np.nan
    assert macro_shocks(late, calendar)["rate"].iloc[:5].isna().all()
    assert macro_shocks(late, calendar)["rate"].iloc[5:].notna().all()
    # a calendar that goes on after the levels end: nothing is known there
    longer = pd.bdate_range("2024-01-01", periods=13)
    assert macro_shocks(levels, longer)["rate"].iloc[10:].isna().all()
    empty = macro_shocks(pd.DataFrame({"rate": [np.nan, np.nan]}, index=calendar[:2]), calendar)
    assert empty["rate"].isna().all() and len(empty) == 10


def test_a_price_that_is_not_positive_is_skipped():
    calendar = pd.bdate_range("2020-04-15", periods=6)
    oil = pd.Series([20.0, 18.0, 18.0, -37.0, 10.0, 14.0], index=calendar)      # 20 April 2020
    shocks = macro_shocks(oil.to_frame("oil"))["oil"]
    assert np.isfinite(shocks.iloc[1:]).all() and shocks.iloc[3] == 0.0
    assert shocks.iloc[4] == pytest.approx(np.log(10.0 / 18.0)) and shocks.iloc[5] == pytest.approx(np.log(1.4))
    # read as a rate the same numbers are changes
    assert macro_shocks(oil.to_frame("x"))["x"].iloc[3] == pytest.approx(-55.0)


def test_shocks_refuse_what_they_cannot_read():
    days = pd.bdate_range("2024-01-01", periods=3)
    levels = pd.DataFrame({"rate": [4.0, 4.1, 4.2]}, index=days)
    with pytest.raises(TypeError, match="indexed by date"):
        macro_shocks(levels["rate"])
    with pytest.raises(ValueError, match="no column"):
        macro_shocks(levels[[]])
    with pytest.raises(ValueError, match="max_stale"):
        macro_shocks(levels, max_stale=-1)
    with pytest.raises(ValueError, match="does not have"):
        macro_shocks(levels, log=["oil"])


# ---------------------------------------------------------------------------------------- sensitivities
def make_panel(n_dates: int = 170, n_assets: int = 12, seed: int = 0, gaps: bool = True):
    """Prices that move with a market, a rate and an oil price, and the shocks of the two series."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-01", periods=n_dates)
    assets = [f"A{i:02d}" for i in range(n_assets)]
    shocks = pd.DataFrame({"rate": rng.normal(0.0, 0.06, n_dates), "oil": rng.normal(0.0, 0.02, n_dates)}, index=dates)
    market = rng.normal(0.0003, 0.01, n_dates) - 0.05 * shocks["rate"].to_numpy()
    beta = rng.uniform(0.5, 1.5, n_assets)
    to_rate, to_oil = rng.normal(0.0, 0.08, n_assets), rng.normal(0.0, 0.25, n_assets)
    ret = (market[:, None] * beta[None, :] + shocks["rate"].to_numpy()[:, None] * to_rate[None, :]
           + shocks["oil"].to_numpy()[:, None] * to_oil[None, :] + rng.normal(0.0, 0.01, (n_dates, n_assets)))
    price = 30.0 * np.cumprod(1.0 + ret, axis=0)
    cap = price * np.exp(rng.normal(17.0, 1.0, n_assets))[None, :]
    index = pd.MultiIndex.from_product([dates, assets], names=["date", "ticker"])
    panel = pd.DataFrame({"close": price.ravel(), "mkt_cap": cap.ravel(),
                          "in_universe": np.tile(np.arange(n_assets) % 5 != 4, n_dates)}, index=index)
    if gaps:
        d, a = index.get_level_values(0), index.get_level_values(1)
        keep = ~((a == "A03") & (d < dates[60]))                          # listed late
        keep &= ~((a == "A05") & (d >= dates[100]) & (d < dates[103]))    # three days without a row
        keep &= ~((a == "A07") & (d > dates[130]))                        # delisted
        panel = panel[keep]
        shocks.iloc[40:43, 0] = np.nan                                    # three days without a yield
        shocks.iloc[-4:, 1] = np.nan                                      # the oil price is late
    return panel, shocks, pd.Series(market, index=dates)


def reference_sensitivity(prices: pd.Series, shock: pd.Series, market, dates: pd.Index, window: int, bars: int,
                          coverage: float = 0.5) -> pd.Series:
    """The regression written out: one least-squares fit per date on the sums over ``bars`` bars that are whole."""
    p = prices.reindex(dates).to_numpy(dtype=float)
    r = np.full(len(dates), np.nan)
    r[1:] = np.log(p[1:] / p[:-1])
    x = shock.reindex(dates).to_numpy(dtype=float)
    m = np.log1p(market.reindex(dates).to_numpy(dtype=float)) if market is not None else None
    rows = []
    for s in range(len(dates)):
        lo = s - bars + 1
        parts = [r[lo:s + 1], x[lo:s + 1]] + ([m[lo:s + 1]] if m is not None else [])
        whole = lo >= 0 and all(np.isfinite(part).all() for part in parts)
        rows.append([part.sum() for part in parts] if whole else [np.nan] * len(parts))
    rows = np.array(rows)
    out = np.full(len(dates), np.nan)
    for t in range(len(dates)):
        block = rows[max(0, t - window + 1):t + 1]
        block = block[np.isfinite(block).all(axis=1)]
        if len(block) >= max(3.0, coverage * window):
            design = np.column_stack([np.ones(len(block)), block[:, 1:]])
            out[t] = np.linalg.lstsq(design, block[:, 0], rcond=None)[0][1]
    return pd.Series(out, index=dates)


@pytest.mark.parametrize("bars, control", [(3, True), (1, True), (3, False)])
def test_sensitivities_match_a_regression_written_out(bars, control):
    panel, shocks, market = make_panel()
    out = macro_sensitivities(panel, shocks, market_return=market, window=40, return_bars=bars, control_market=control)
    assert list(out.columns) == ["rate_sensitivity", "oil_sensitivity"] and out.index.equals(panel.index)
    dates = panel.index.get_level_values(0).unique().sort_values()
    for asset in ("A00", "A03", "A05", "A07", "A09"):
        for name in ("rate", "oil"):
            got = out[f"{name}_sensitivity"].xs(asset, level=1)
            want = reference_sensitivity(panel["close"].xs(asset, level=1), shocks[name], market if control else None,
                                         dates, 40, bars).reindex(got.index)
            assert np.array_equal(got.isna().to_numpy(), want.isna().to_numpy()), (asset, name)
            assert got.notna().sum() > 30 and np.allclose(got.dropna(), want.dropna(), rtol=1e-7, atol=1e-10), (asset, name)
    # a stock needs half a window of whole observations, and the days without a shock do not count
    first = out["oil_sensitivity"].unstack().notna().idxmax()
    assert first["A00"] == dates[20 + bars - 1] and first["A03"] == dates[60 + 20 + bars - 1]
    # the last four days have no oil price yet: the sensitivity goes on, from the bars that have one
    assert out["oil_sensitivity"].unstack().iloc[-4:].drop(columns="A07").notna().all().all()


def test_the_default_market_is_the_universe_weighted_by_the_capitalization_of_the_day_before():
    panel, shocks, _ = make_panel(gaps=False)
    wide = panel["close"].unstack()
    weight = panel["mkt_cap"].unstack().shift(1).where(panel["in_universe"].unstack(), 0.0)
    market = (wide.pct_change() * weight).sum(axis=1) / weight.sum(axis=1)
    got = macro_sensitivities(panel, shocks, universe_col="in_universe", window=40, return_bars=2)
    want = macro_sensitivities(panel, shocks, market_return=market, window=40, return_bars=2)
    pd.testing.assert_frame_equal(got, want, check_exact=False, rtol=1e-9, atol=1e-12)
    # without a capitalization the universe is equally weighted
    equal = wide.pct_change().where(panel["in_universe"].unstack()).mean(axis=1)
    got = macro_sensitivities(panel.drop(columns=["mkt_cap"]), shocks, universe_col="in_universe", window=40, return_bars=2)
    want = macro_sensitivities(panel, shocks, market_return=equal, window=40, return_bars=2)
    pd.testing.assert_frame_equal(got, want, check_exact=False, rtol=1e-9, atol=1e-12)
    # returns given as a column are used as they are
    with_returns = panel.assign(ret=wide.pct_change().stack(future_stack=True).reindex(panel.index))
    got = macro_sensitivities(with_returns.drop(columns=["close"]), shocks, return_col="ret", market_return=market, window=40)
    want = macro_sensitivities(panel, shocks, market_return=market, window=40)
    pd.testing.assert_frame_equal(got, want, check_exact=False, rtol=1e-9, atol=1e-12)


def test_sensitivities_do_not_depend_on_later_dates_or_on_the_row_order():
    panel, shocks, _ = make_panel()
    full = macro_sensitivities(panel, shocks, universe_col="in_universe", window=40, return_bars=3)
    dates = panel.index.get_level_values(0).unique().sort_values()
    early = panel[panel.index.get_level_values(0) <= dates[120]]
    cut = macro_sensitivities(early, shocks.loc[:dates[120]], universe_col="in_universe", window=40, return_bars=3)
    pd.testing.assert_frame_equal(full.loc[early.index], cut, check_exact=False, rtol=1e-8, atol=1e-11)
    # shocks on dates the panel does not have are ignored, and their order does not matter
    more = pd.concat([shocks, pd.DataFrame({"rate": [9.0], "oil": [9.0]}, index=[pd.Timestamp("2030-01-01")])]).iloc[::-1]
    pd.testing.assert_frame_equal(macro_sensitivities(panel, more, universe_col="in_universe", window=40, return_bars=3), full,
                                  check_exact=False, rtol=1e-8, atol=1e-11)
    shuffled = panel.sample(frac=1.0, random_state=3)
    again = macro_sensitivities(shuffled, shocks, universe_col="in_universe", window=40, return_bars=3)
    assert again.index.equals(shuffled.index)
    pd.testing.assert_frame_equal(again.loc[full.index], full, check_exact=False, rtol=1e-8, atol=1e-11)


def test_a_series_that_says_nothing_gives_no_value():
    panel, shocks, market = make_panel(gaps=False)
    dates = shocks.index
    odd = pd.DataFrame({"flat": 0.0, "missing": np.nan, "market": np.log1p(market), "text": "n/a"}, index=dates)
    out = macro_sensitivities(panel, odd, market_return=market, window=40, return_bars=1)
    assert list(out.columns) == ["flat_sensitivity", "missing_sensitivity", "market_sensitivity", "text_sensitivity"]
    # a constant, a column of gaps, and a series that is the market itself: nothing to tell apart from the market
    assert out.isna().all().all()
    # without the market in the regression the last one is the beta of the stock
    beta = macro_sensitivities(panel, odd[["market"]], market_return=market, window=40, return_bars=1, control_market=False)
    assert beta["market_sensitivity"].notna().sum() > 1000 and 0.3 < beta["market_sensitivity"].median() < 1.7


def test_sensitivities_refuse_what_they_cannot_read():
    panel, shocks, _ = make_panel(n_dates=60, gaps=False)
    with pytest.raises(TypeError, match=r"indexed by \(date, asset\)"):
        macro_sensitivities(panel.reset_index(), shocks)
    with pytest.raises(ValueError, match="duplicate"):
        macro_sensitivities(pd.concat([panel, panel.iloc[:3]]), shocks)
    with pytest.raises(TypeError, match="indexed by date"):
        macro_sensitivities(panel, shocks["rate"])
    with pytest.raises(ValueError, match="no column"):
        macro_sensitivities(panel, shocks[[]])
    with pytest.raises(ValueError, match="duplicate dates"):
        macro_sensitivities(panel, pd.concat([shocks, shocks.iloc[:2]]))
    with pytest.raises(ValueError, match="window"):
        macro_sensitivities(panel, shocks, window=2)
    with pytest.raises(ValueError, match="return_bars"):
        macro_sensitivities(panel, shocks, window=20, return_bars=20)
    with pytest.raises(ValueError, match="return_bars"):
        macro_sensitivities(panel, shocks, return_bars=0)
    with pytest.raises(ValueError, match="min_coverage"):
        macro_sensitivities(panel, shocks, min_coverage=0.0)
    with pytest.raises(ValueError, match="no 'price' column"):
        macro_sensitivities(panel, shocks, price_col="price")
    with pytest.raises(ValueError, match="no 'member' column"):
        macro_sensitivities(panel, shocks, universe_col="member")


# -------------------------------------------------------------------------------- the simulated series
def test_macro_series_add_one_term_to_the_simulated_returns():
    plain, truth0 = simulate_factor_panel(n_dates=300, n_assets=60, seed=3)
    assert truth0["macro_shocks"] is None and truth0["macro_loadings"] is None
    panel, truth = simulate_factor_panel(n_dates=300, n_assets=60, seed=3, n_macro=2, macro_vol=0.005)
    shocks, loadings = truth["macro_shocks"], truth["macro_loadings"]
    dates = plain.index.get_level_values(0).unique()
    assert list(shocks.columns) == ["macro0", "macro1"] and shocks.index.equals(dates)
    assert list(loadings.columns) == ["macro0", "macro1"] and len(loadings) == 60
    # loadings: mean zero across the stocks, the standard deviation asked for; the panel has no column for them
    assert np.allclose(loadings.mean(), 0.0, atol=1e-15) and np.allclose(loadings.std(ddof=0), 0.005)
    assert list(panel.columns) == list(plain.columns)
    # everything the stocks are given is as it was; on the first day the returns differ by loading times shock
    for column in ("industry", "style0", "style1", "style2", "signal"):
        pd.testing.assert_series_equal(panel[column], plain[column])
    pd.testing.assert_frame_equal(truth["specific_returns"], truth0["specific_returns"])
    pd.testing.assert_frame_equal(truth["factor_cov"], truth0["factor_cov"])
    first = panel["ret"].xs(dates[1], level=0) - plain["ret"].xs(dates[1], level=0)
    assert np.allclose(first, loadings.to_numpy() @ shocks.loc[dates[1]].to_numpy(), rtol=1e-9, atol=1e-14)
    # the same seed gives the same series whatever else is asked for
    _, other = simulate_factor_panel(n_dates=300, n_assets=60, seed=3, n_macro=2, macro_vol=0.005, market_vol=0.02)
    pd.testing.assert_frame_equal(other["macro_shocks"], shocks)
    pd.testing.assert_frame_equal(other["macro_loadings"], loadings)
    with pytest.raises(ValueError, match="n_macro"):
        simulate_factor_panel(n_dates=50, n_assets=20, n_macro=-1)
    with pytest.raises(ValueError, match="macro_vol"):
        simulate_factor_panel(n_dates=50, n_assets=20, n_macro=1, macro_vol=-0.1)
    with pytest.raises(ValueError, match="macro_market_corr"):
        simulate_factor_panel(n_dates=50, n_assets=20, n_macro=1, macro_market_corr=1.0)


def recovery(seed: int, bars: int = 1, control: bool = True):
    """Estimated against true sensitivities on the last date: correlation, slope, and mean across the stocks."""
    rho = 0.5
    panel, truth = simulate_factor_panel(n_dates=420, n_assets=150, seed=seed, n_macro=2, macro_vol=0.004, macro_market_corr=rho)
    estimate = macro_sensitivities(panel, truth["macro_shocks"], window=252, return_bars=bars, control_market=control)
    last = estimate.xs(panel.index.get_level_values(0).max(), level=0)
    out = []
    for name in truth["macro_shocks"].columns:
        want = truth["macro_loadings"][name] / np.sqrt(1.0 - rho ** 2)
        got = last[f"{name}_sensitivity"].reindex(want.index)
        out.append((np.corrcoef(got, want)[0, 1], np.polyfit(want, got, 1)[0], got.mean()))
    correlation = float(truth["macro_shocks"]["macro0"].corr(truth["factor_returns"]["market"]))
    return np.array(out), correlation


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_regression_recovers_the_true_sensitivities(seed):
    # 20 seeds, one-bar returns: correlation 0.90 to 0.93, slope 0.89 to 1.07; five-bar returns: 0.73 to 0.82 and
    # 0.81 to 1.16
    daily, correlation = recovery(seed)
    assert 0.35 < correlation < 0.65                                    # the series move with the market, as asked
    assert (daily[:, 0] > 0.8).all() and (np.abs(daily[:, 1] - 1.0) < 0.2).all()
    assert (np.abs(daily[:, 2]) < 0.002).all()                          # loadings have a mean of zero
    weekly, _ = recovery(seed, bars=5)
    assert (weekly[:, 0] > 0.55).all() and (np.abs(weekly[:, 1] - 1.0) < 0.35).all()
    # without the market in the regression every stock is given the market's own sensitivity (0.5 x 1% a day;
    # 20 seeds: 0.0036 to 0.0053) and the differences between stocks shrink by a quarter (slope 0.72 to 0.84)
    alone, _ = recovery(seed, control=False)
    assert (alone[:, 2] > 0.0025).all() and (alone[:, 1] < 0.92).all()


# ------------------------------------------------------------------------------------- tilt portfolios
def test_tilt_portfolios_hold_the_top_and_the_bottom_of_the_ranking():
    dates = pd.bdate_range("2024-01-01", periods=50)
    assets = [f"A{i:02d}" for i in range(30)]
    rng = np.random.default_rng(0)
    wide = pd.DataFrame(rng.normal(size=(50, 30)), index=dates, columns=assets)
    weights = tilt_portfolios(wide)
    assert weights.index.equals(dates[::21]) and list(weights.columns) == assets
    for date, row in weights.iterrows():
        order = wide.loc[date].sort_values()
        assert set(row.index[row > 0]) == set(order.index[-6:]) and set(row.index[row < 0]) == set(order.index[:6])
        assert np.allclose(row[row > 0], 1 / 6) and np.allclose(row[row < 0], -1 / 6)
        assert abs(row.sum()) < 1e-15 and row.abs().sum() == pytest.approx(2.0)
    # the long form gives the same portfolios, and only the order of the values counts
    pd.testing.assert_frame_equal(tilt_portfolios(wide.stack()), weights, check_names=False, check_freq=False)
    pd.testing.assert_frame_equal(tilt_portfolios(np.exp(3.0 * wide)), weights)
    pd.testing.assert_frame_equal(tilt_portfolios(wide.iloc[::-1]), weights, check_freq=False)
    # each row uses the values of its own date only
    changed = wide.copy()
    changed.iloc[22:] = rng.normal(size=(28, 30))
    assert np.array_equal(tilt_portfolios(changed).iloc[:2].to_numpy(), weights.iloc[:2].to_numpy())
    # share, step and the window of formation dates
    tenth = tilt_portfolios(wide, share=0.1, step=5, start=dates[7], end=dates[30])
    assert tenth.index.equals(dates[7:31:5]) and ((tenth > 0).sum(axis=1) == 3).all() and ((tenth < 0).sum(axis=1) == 3).all()
    halves = tilt_portfolios(wide, share=0.5)
    assert ((halves > 0).sum(axis=1) == 15).all() and ((halves < 0).sum(axis=1) == 15).all()


def test_tilt_portfolios_keep_to_the_stocks_with_a_value_in_the_universe():
    dates = pd.bdate_range("2024-01-01", periods=45)
    assets = [f"A{i:02d}" for i in range(40)]
    rng = np.random.default_rng(1)
    wide = pd.DataFrame(rng.normal(size=(45, 40)), index=dates, columns=assets)
    wide.iloc[:, :5] = np.nan                                   # five stocks without a value
    wide.iloc[21, 5:] = np.nan
    wide.iloc[21, 5:20] = 1.0                                   # the second formation date: 15 stocks, all equal
    universe = pd.DataFrame(True, index=dates, columns=assets)
    universe.iloc[:, -10:] = False
    weights = tilt_portfolios(wide, universe=universe)
    assert weights.index.equals(dates[[0, 42]])                 # 15 stocks are fewer than min_assets
    assert (weights.iloc[:, :5] == 0.0).all().all() and (weights.iloc[:, -10:] == 0.0).all().all()
    assert ((weights > 0).sum(axis=1) == 5).all() and ((weights < 0).sum(axis=1) == 5).all()       # a fifth of 25
    few = tilt_portfolios(wide, universe=universe, min_assets=10)
    assert few.index.equals(dates[[0, 21, 42]]) and (few.loc[dates[21]] != 0.0).sum() == 6
    # a mask on other dates or with other columns is lined up; what it does not cover is out
    partial = tilt_portfolios(wide, universe=universe.iloc[10:, 3:])
    assert partial.index.equals(dates[[42]])
    assert tilt_portfolios(wide.iloc[:, :8]).empty and list(tilt_portfolios(wide.iloc[:, :8]).columns) == assets[:8]
    with pytest.raises(TypeError, match=r"\(date, asset\)"):
        tilt_portfolios(wide.iloc[0])
    with pytest.raises(TypeError, match="wide DataFrame"):
        tilt_portfolios(wide.to_numpy())
    with pytest.raises(ValueError, match="step"):
        tilt_portfolios(wide, step=0)
    with pytest.raises(ValueError, match="share"):
        tilt_portfolios(wide, share=0.6)


# ------------------------------------------------------------------------------------ in the risk model
def tilt_biases(seed: int, n_macro: int):
    """
    Bias statistic of the portfolio sorted on each sensitivity, under the model without and with the macro style.

    The panel has one macro series that moves the stocks (or none), and a series of random numbers next to it.
    """
    panel, truth = simulate_factor_panel(n_dates=640, n_assets=150, seed=seed, n_macro=n_macro, macro_vol=0.006,
                                         macro_market_corr=0.3)
    dates = panel.index.get_level_values(0).unique()
    shocks = truth["macro_shocks"].copy() if n_macro else pd.DataFrame(index=dates)
    shocks["placebo"] = np.random.default_rng([seed, 99]).normal(size=len(dates))
    data = panel.join(macro_sensitivities(panel, shocks, window=126, return_bars=1))
    names = [f"{name}_sensitivity" for name in shocks.columns]
    first = dates[126 + 252]
    tilts = {name: tilt_portfolios(data[name], start=first) for name in names}
    returns = panel["close"].unstack().pct_change()
    styles = ["style0", "style1", "style2"]
    out = {}
    for label, extra in (("without", []), ("with", names[:1])):
        model = FactorRiskModel(style_factors=styles + extra, industry_col="industry", weight_col="mkt_cap").fit(data)
        card = evaluate_risk_model(model, returns, start=first, portfolios=tilts, n_random=20, eigenfactors=False)
        out[label] = card.loc[names, "bias"]
        if not n_macro:
            break
    return pd.DataFrame(out)


def test_the_tilt_on_a_true_sensitivity_is_under_predicted_until_the_style_is_in_the_model():
    # 20 seeds: 2.3 to 2.6 without the style, 0.92 to 1.00 with it
    bias = tilt_biases(seed=0, n_macro=1)
    assert bias.loc["macro0_sensitivity", "without"] > 1.8
    assert 0.85 < bias.loc["macro0_sensitivity", "with"] < 1.10
    # random numbers sort the stocks on the series the model lacks too, as far as chance lines the two up
    # (20 seeds: 1.05 to 1.36); with the true style in the model nothing is left for them to find (0.93 to 1.05)
    assert 0.88 < bias.loc["placebo_sensitivity", "with"] < 1.12
    assert bias.loc["placebo_sensitivity", "without"] < 0.75 * bias.loc["macro0_sensitivity", "without"]


def test_the_placebo_finds_nothing_in_a_panel_the_model_describes_fully():
    # 20 seeds: 0.94 to 1.12
    bias = tilt_biases(seed=0, n_macro=0)
    assert 0.85 < bias.loc["placebo_sensitivity", "without"] < 1.20
