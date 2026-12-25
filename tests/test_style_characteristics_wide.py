"""The wider style set: non-linear size and beta, leverage, growth, dividend yield, long-term reversal, profitability,
and the two cross-sectional helpers."""
import numpy as np
import pandas as pd
import pytest

from factorlab.risk import FactorRiskModel
from factorlab.risk.characteristics import (
    CORE_STYLES,
    STYLE_CHARACTERISTICS,
    STYLE_DESCRIPTORS,
    orthogonalize_exposures,
    standardize_exposures,
    style_characteristics,
)

YEAR = 64          # bars of a "year" in these panels: four quarters of 16 bars keep the histories short
NEW_STYLES = ["nonlinear_size", "nonlinear_beta", "leverage", "growth", "dividend_yield", "long_term_reversal", "profitability"]
LATER_STYLES = ["earnings_quality", "earnings_variability", "investment_quality"]    # tests/test_later_styles.py
LONG_WINDOW, LONG_SKIP = 4 * YEAR, YEAR      # the long-term return: four "years" back, skipping the last one


def make_panel(n_dates: int = 420, n_assets: int = 40, seed: int = 0, gaps: bool = True, split: bool = True) -> pd.DataFrame:
    """A panel with the columns of the data layer: prices on three bases, dividends, a split, quarterly fundamentals."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", periods=n_dates)
    assets = [f"A{i:02d}" for i in range(n_assets)]
    quarter = YEAR // 4
    market = rng.normal(0.0003, 0.01, n_dates)
    beta = rng.uniform(0.4, 1.8, n_assets)
    ret = market[:, None] * beta[None, :] + rng.normal(0.0, 0.015, (n_dates, n_assets))
    price = 40.0 * np.cumprod(1.0 + ret, axis=0)                     # restated for splits, without dividends
    shares = np.exp(rng.normal(17.0, 1.2, n_assets))                 # on the same basis
    cap = price * shares[None, :]

    # a cash dividend every quarter for three stocks in four, at a date of the stock's own
    rate = np.where(np.arange(n_assets) % 4 == 0, 0.0, rng.uniform(0.01, 0.06, n_assets))
    offset = rng.integers(0, quarter, n_assets)
    pay = ((np.arange(n_dates)[:, None] - offset[None, :]) % quarter == 0) & (np.arange(n_dates)[:, None] >= quarter)
    dividends = np.where(pay, price * rate[None, :] / 4.0, 0.0)
    total_return = price * np.cumprod(1.0 + dividends / price, axis=0)

    factor = np.ones((n_dates, n_assets))                            # product of the split ratios still to come
    if split:
        factor[: n_dates // 2, 2] = 4.0                              # A02 splits four for one half way

    # fundamentals change once a quarter: sales grow at a rate of the stock's own, margins differ and some are negative
    q = np.arange(n_dates) // quarter
    growth = rng.uniform(-0.10, 0.30, n_assets)
    sales0 = cap[0] * rng.uniform(0.3, 2.0, n_assets)
    noise = rng.normal(0.0, 0.03, (q.max() + 1, n_assets))
    sales = sales0[None, :] * (1.0 + growth[None, :]) ** (q[:, None] / 4.0) * np.exp(noise[q])
    margin = rng.normal(0.08, 0.08, n_assets)
    earnings = sales * (margin[None, :] + rng.normal(0.0, 0.01, (q.max() + 1, n_assets))[q])
    assets_total = cap[0][None, :] * rng.uniform(0.5, 6.0, n_assets)[None, :] * (1.0 + 0.02 * q[:, None])
    equity_share = rng.uniform(-0.1, 0.8, n_assets)                  # a few negative book equities
    book = assets_total * equity_share[None, :]

    index = pd.MultiIndex.from_product([dates, assets], names=["date", "ticker"])
    panel = pd.DataFrame(
        {
            "close": total_return.ravel(),
            "close_unadj": (price * factor).ravel(),
            "split_factor": factor.ravel(),
            "dividends": dividends.ravel(),
            "mkt_cap": cap.ravel(),
            "dollar_volume": (cap * rng.uniform(0.002, 0.02, (n_dates, n_assets))).ravel(),
            "book_equity": book.ravel(),
            "total_assets": assets_total.ravel(),
            "revenue": sales.ravel(),
            "net_income": earnings.ravel(),
            "industry": np.tile([f"I{i % 4}" for i in range(n_assets)], n_dates),
            "in_universe": np.tile(np.arange(n_assets) % 7 != 6, n_dates),
        },
        index=index,
    )
    panel.attrs.update(growth=dict(zip(assets, growth)), rate=dict(zip(assets, rate)))
    if gaps:
        d, a = index.get_level_values(0), index.get_level_values(1)
        keep = ~((a == "A03") & (d < dates[150]))                         # listed late
        keep &= ~((a == "A05") & (d >= dates[300]) & (d < dates[303]))    # three days without a row
        keep &= ~((a == "A07") & (d > dates[350]))                        # delisted
        panel = panel[keep]
    return panel


def wide_styles(panel: pd.DataFrame, **kwargs) -> pd.DataFrame:
    return style_characteristics(panel, universe_col="in_universe", ann_factor=YEAR, beta_window=YEAR, momentum_window=YEAR,
                                 momentum_skip=5, long_term_window=LONG_WINDOW, long_term_skip=LONG_SKIP, **kwargs)


def reference_standardize(x: np.ndarray, univ: np.ndarray, cap, clip: float = 3.0) -> np.ndarray:
    """The standardization of the risk model for one date, written out step by step."""
    x = np.array(x, dtype=float)
    inside = x[univ]
    med = np.nanmedian(inside)
    mad = 1.4826 * np.nanmedian(np.abs(inside - med))
    if mad > 0.0:
        x = np.clip(x, med - 5.0 * mad, med + 5.0 * mad)

    def zscore(v: np.ndarray) -> np.ndarray:
        ok = univ & np.isfinite(v)
        mean = v[ok].mean() if cap is None else float(np.sum(v[ok] * cap[ok]) / np.sum(cap[ok]))
        return (v - mean) / v[ok].std()

    return zscore(np.clip(zscore(x), -clip, clip))


def reference_residual(y: np.ndarray, x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Residual of the weighted regression of y on a constant and x; rows with w > 0 estimate it."""
    fit = (w > 0.0) & np.isfinite(y) & np.isfinite(x)
    design = np.column_stack([np.ones(fit.sum()), x[fit]])
    root = np.sqrt(w[fit])
    coef = np.linalg.lstsq(design * root[:, None], y[fit] * root, rcond=None)[0]
    return y - coef[0] - coef[1] * x


# ----------------------------------------------------------------------------------------- the style set
def test_the_wide_set_is_the_default_and_the_core_set_can_be_asked_for():
    panel = make_panel()
    styles = wide_styles(panel)
    # the panel has no cash-flow statement, which the earnings quality is read from
    assert list(styles.columns) == [name for name in STYLE_CHARACTERISTICS if name != "earnings_quality"]
    assert list(STYLE_CHARACTERISTICS) == list(CORE_STYLES) + NEW_STYLES + LATER_STYLES
    assert styles.index.equals(panel.index)
    assert not np.isinf(styles.to_numpy(dtype=float)).any()
    assert all(styles[name].notna().sum() > 0.4 * len(styles) for name in NEW_STYLES)
    # each characteristic is the same whether it is asked for alone, with the core set or with all the others
    core = wide_styles(panel, styles=CORE_STYLES)
    assert list(core.columns) == list(CORE_STYLES)
    pd.testing.assert_frame_equal(core, styles[list(CORE_STYLES)])
    for name in NEW_STYLES:
        pd.testing.assert_series_equal(wide_styles(panel, styles=[name])[name], styles[name])


def test_values_do_not_depend_on_later_dates_or_on_the_row_order():
    panel = make_panel()
    full = wide_styles(panel, descriptors=True)
    dates = panel.index.get_level_values(0).unique().sort_values()
    early = panel[panel.index.get_level_values(0) <= dates[330]]
    pd.testing.assert_frame_equal(full.loc[early.index], wide_styles(early, descriptors=True), check_exact=False, rtol=1e-9, atol=1e-11)
    shuffled = panel.sample(frac=1.0, random_state=1)
    again = wide_styles(shuffled, descriptors=True)
    assert again.index.equals(shuffled.index)
    pd.testing.assert_frame_equal(full, again.loc[full.index], check_exact=False, rtol=1e-9, atol=1e-11)


def test_missing_columns_and_bad_arguments():
    panel = make_panel(n_dates=200, gaps=False)
    prices_only = style_characteristics(panel[["close"]])
    assert list(prices_only.columns) == ["beta", "residual_volatility", "momentum", "reversal", "nonlinear_beta", "long_term_reversal"]
    assert prices_only["long_term_reversal"].isna().all()         # 200 days are too few for the default window of five years
    no_accounts = wide_styles(panel.drop(columns=["total_assets", "revenue", "net_income", "book_equity"]))
    assert "leverage" not in no_accounts and "growth" not in no_accounts and "dividend_yield" in no_accounts
    assert "profitability" not in no_accounts and "long_term_reversal" in no_accounts
    with pytest.raises(ValueError, match="'profitability' needs column"):
        wide_styles(panel.drop(columns=["total_assets"]), styles=["profitability"])
    with pytest.raises(ValueError, match="'profitability' needs at least one"):
        wide_styles(panel.drop(columns=["revenue", "net_income"]), styles=["profitability"])
    with pytest.raises(ValueError, match="'long_term_reversal' needs column"):
        wide_styles(panel.drop(columns=["close"]), styles=["long_term_reversal"])
    with pytest.raises(ValueError, match="long_term_skip"):
        style_characteristics(panel, long_term_window=100, long_term_skip=100)
    with pytest.raises(ValueError, match="'leverage' needs column"):
        wide_styles(panel.drop(columns=["total_assets"]), styles=["leverage"])
    with pytest.raises(ValueError, match="'growth' needs at least one"):
        wide_styles(panel.drop(columns=["revenue", "net_income"]), styles=["growth"])
    with pytest.raises(ValueError, match="'dividend_yield' needs column"):
        wide_styles(panel.drop(columns=["close_unadj"]), styles=["dividend_yield"])
    with pytest.raises(ValueError, match="'nonlinear_beta' needs column"):
        wide_styles(panel.drop(columns=["close"]), styles=["nonlinear_beta"])
    with pytest.raises(ValueError, match="growth_years"):
        wide_styles(panel, growth_years=2)
    with pytest.raises(ValueError, match="dividend_smooth"):
        wide_styles(panel, dividend_smooth=0)
    with pytest.raises(ValueError, match="no 'member' column"):
        style_characteristics(panel, universe_col="member")
    with pytest.raises(ValueError, match="not a composite style"):
        wide_styles(panel, descriptor_weights={"size": {"log_cap": 1.0}})
    with pytest.raises(ValueError, match="Unknown descriptor"):
        wide_styles(panel, descriptor_weights={"growth": {"asset_growth": 1.0}})
    with pytest.raises(ValueError, match="non-negative"):
        wide_styles(panel, descriptor_weights={"growth": {"sales_growth": -1.0}})
    with pytest.raises(ValueError, match="non-negative"):
        wide_styles(panel, descriptor_weights={"leverage": {"market_leverage": 0.0, "book_leverage": 0.0}})


# ------------------------------------------------------------------------------- non-linear size and beta
@pytest.mark.parametrize("name, base", [("nonlinear_size", "size"), ("nonlinear_beta", "beta")])
def test_nonlinear_styles_match_a_date_by_date_reference(name, base):
    panel = make_panel()
    styles = wide_styles(panel, styles=[base, name])
    dates = panel.index.get_level_values(0).unique().sort_values()
    for date in (dates[100], dates[250], dates[419]):
        day, got = panel.xs(date, level=0), styles.xs(date, level=0)
        univ = day["in_universe"].to_numpy()
        cap = day["mkt_cap"].to_numpy()
        z = reference_standardize(got[base].to_numpy(), univ, cap)
        want = reference_residual(z ** 3, z, np.where(univ, np.sqrt(cap), 0.0))
        assert np.allclose(got[name].to_numpy(), want, rtol=1e-8, atol=1e-10, equal_nan=True)
        # nothing of the linear term is left: no weighted mean, no weighted covariance with the standardized value
        w = np.where(univ & np.isfinite(want), np.sqrt(cap), 0.0)
        assert abs(np.nansum(w * want)) < 1e-8 * np.nansum(w * np.abs(want))
        assert abs(np.nansum(w * want * z)) < 1e-8 * np.nansum(w * np.abs(want * z))


def test_nonlinear_size_separates_mid_caps_from_both_ends():
    panel = make_panel(n_assets=200, n_dates=80, gaps=False, seed=4)
    styles = wide_styles(panel, styles=["size", "nonlinear_size"])
    last = styles.xs(panel.index.get_level_values(0).max(), level=0)
    rank = last["size"].rank(pct=True)
    middle = last["nonlinear_size"][(rank > 0.35) & (rank < 0.75)].mean()
    assert middle > last["nonlinear_size"][rank > 0.95].mean()
    assert middle > last["nonlinear_size"][rank < 0.05].mean()
    # without a universe column every row is in the universe, and without a capitalization the weights are equal
    plain = style_characteristics(panel[["close"]], styles=["beta", "nonlinear_beta"], beta_window=YEAR).xs(
        panel.index.get_level_values(0).max(), level=0)
    z = reference_standardize(plain["beta"].to_numpy(), np.ones(len(plain), dtype=bool), None)
    assert np.allclose(plain["nonlinear_beta"], reference_residual(z ** 3, z, np.ones(len(plain))), rtol=1e-8, atol=1e-10)


# ---------------------------------------------------------------------------------------------- leverage
def test_leverage_descriptors_and_composite():
    panel = make_panel()
    out = wide_styles(panel, styles=["leverage"], descriptors=True)
    assert list(out.columns) == ["leverage", "market_leverage", "book_leverage"]
    liabilities = panel["total_assets"] - panel["book_equity"]
    assert np.allclose(out["book_leverage"], liabilities / panel["total_assets"])
    assert np.allclose(out["market_leverage"], liabilities / (liabilities + panel["mkt_cap"]))
    # a negative book equity is a book leverage above one, and market leverage stays below one
    negative = panel["book_equity"] < 0.0
    assert negative.any() and (out.loc[negative, "book_leverage"] > 1.0).all() and (out["market_leverage"] < 1.0).all()
    z = standardize_exposures(out[["market_leverage", "book_leverage"]], universe=panel["in_universe"], cap=panel["mkt_cap"])
    weights = STYLE_DESCRIPTORS["leverage"]
    want = weights["market_leverage"] * z["market_leverage"] + weights["book_leverage"] * z["book_leverage"]
    assert np.allclose(out["leverage"], want / sum(weights.values()), rtol=1e-9, atol=1e-11)


def test_a_missing_descriptor_leaves_the_others_and_weights_can_be_changed():
    panel = make_panel(gaps=False)
    hole = (panel.index.get_level_values(1) == "A09")
    broken = panel.copy()
    broken.loc[hole, "mkt_cap"] = np.nan                      # no market leverage for A09
    broken.loc[panel.index.get_level_values(1) == "A10", "total_assets"] = np.nan   # nothing at all for A10
    out = wide_styles(broken, styles=["leverage"], descriptors=True)
    z = standardize_exposures(out[["market_leverage", "book_leverage"]], universe=broken["in_universe"], cap=broken["mkt_cap"])
    assert out.loc[hole, "market_leverage"].isna().all()
    assert np.allclose(out.loc[hole, "leverage"], z.loc[hole, "book_leverage"], rtol=1e-9, atol=1e-11)
    assert out.xs("A10", level=1).isna().all().all()
    # all the weight on one descriptor gives that descriptor, standardized
    only_book = wide_styles(panel, styles=["leverage"], descriptor_weights={"leverage": {"market_leverage": 0.0}}, descriptors=True)
    want = standardize_exposures(only_book["book_leverage"], universe=panel["in_universe"], cap=panel["mkt_cap"])
    assert np.allclose(only_book["leverage"], want, rtol=1e-9, atol=1e-11)
    # and without a capitalization column the book leverage carries the style alone
    no_cap = wide_styles(panel.drop(columns=["mkt_cap"]), styles=["leverage"], descriptors=True)
    assert list(no_cap.columns) == ["leverage", "book_leverage"]
    want = standardize_exposures(no_cap["book_leverage"], universe=panel["in_universe"])
    assert np.allclose(no_cap["leverage"], want, rtol=1e-9, atol=1e-11)


# ------------------------------------------------------------------------------------------------ growth
def reference_trend(series: pd.Series, grid: pd.Index, points: int, step: int, min_points: int) -> pd.Series:
    values = series.reindex(grid).to_numpy(dtype=float)
    out = np.full(len(grid), np.nan)
    for t in range(len(grid)):
        when = [-k for k in range(points) if t - k * step >= 0 and np.isfinite(values[t - k * step])]
        level = [values[t + k * step] for k in when]
        if 0 in when and len(when) >= min_points and np.mean(np.abs(level)) > 0.0:
            out[t] = np.polyfit(when, level, 1)[0] / np.mean(np.abs(level))
    return pd.Series(out, index=grid)


def test_growth_descriptors_match_a_per_asset_reference():
    panel = make_panel()
    out = wide_styles(panel, styles=["growth"], descriptors=True)
    assert list(out.columns) == ["growth", "sales_growth", "earnings_growth"]
    dates = panel.index.get_level_values(0).unique().sort_values()
    for asset in ("A00", "A03", "A05", "A07", "A21"):
        for descriptor, column in (("sales_growth", "revenue"), ("earnings_growth", "net_income")):
            got = out[descriptor].xs(asset, level=1)
            want = reference_trend(panel[column].xs(asset, level=1), dates, 5, YEAR, 3).reindex(got.index)
            assert np.array_equal(got.isna().to_numpy(), want.isna().to_numpy()), (asset, descriptor)
            assert np.allclose(got.dropna(), want.dropna(), rtol=1e-8, atol=1e-10), (asset, descriptor)
    # no value before there are three annual points, and none while a late listing has fewer
    assert out["sales_growth"].xs(dates[2 * YEAR - 1], level=0).isna().all()
    assert out["sales_growth"].xs(dates[2 * YEAR], level=0).notna().sum() >= 38
    assert np.isnan(out["sales_growth"].loc[(dates[150 + 2 * YEAR - 1], "A03")])
    assert np.isfinite(out["sales_growth"].loc[(dates[150 + 2 * YEAR], "A03")])
    z = standardize_exposures(out[["sales_growth", "earnings_growth"]], universe=panel["in_universe"], cap=panel["mkt_cap"])
    want = (0.5 * z["sales_growth"] + 0.5 * z["earnings_growth"])
    both = z.notna().all(axis=1)
    assert np.allclose(out.loc[both, "growth"], want[both], rtol=1e-9, atol=1e-11)


def test_growth_recovers_the_growth_rate_and_keeps_its_sign_through_losses():
    panel = make_panel(gaps=False, seed=2)
    out = wide_styles(panel, styles=["growth"], descriptors=True)
    last = out.xs(panel.index.get_level_values(0).max(), level=0)
    truth = pd.Series(panel.attrs["growth"]).reindex(last.index)
    assert np.corrcoef(last["sales_growth"], truth)[0, 1] > 0.95
    assert np.corrcoef(last["growth"], truth)[0, 1] > 0.6
    # losses that shrink are growth: 5 annual points -4, -3, -2, -1, 0.5 have a positive trend although their mean is negative
    dates = panel.index.get_level_values(0).unique().sort_values()
    year_of = (np.arange(len(dates)) // YEAR).clip(max=4)
    losses = pd.Series(np.array([-4.0, -3.0, -2.0, -1.0, 0.5])[year_of], index=dates)
    lossy = panel.copy()
    mask = lossy.index.get_level_values(1) == "A01"
    lossy.loc[mask, "net_income"] = losses.reindex(lossy.index.get_level_values(0)[mask]).to_numpy()
    value = wide_styles(lossy, styles=["growth"], descriptors=True)["earnings_growth"].loc[(dates[4 * YEAR], "A01")]
    assert value == pytest.approx(1.1 / np.mean([4.0, 3.0, 2.0, 1.0, 0.5]))
    # fewer annual points, or a stricter coverage, change when the first value appears
    three = wide_styles(panel, styles=["growth"], growth_years=3, descriptors=True)["sales_growth"]
    assert three.notna().sum() == out["sales_growth"].notna().sum()
    strict = wide_styles(panel, styles=["growth"], min_coverage=1.0, descriptors=True)["sales_growth"]
    assert strict.xs(dates[4 * YEAR - 1], level=0).isna().all() and strict.xs(dates[4 * YEAR], level=0).notna().all()


# ----------------------------------------------------------------------------------- long-term reversal
def reference_past_return(panel: pd.DataFrame, asset: str, grid: pd.Index, window: int, skip: int, coverage: float = 0.5) -> pd.Series:
    """Log return over bars ``t - window + 1 .. t - skip``, from the returns between consecutive dates of the panel."""
    price = panel["close"].xs(asset, level=1).reindex(grid).to_numpy(dtype=float)
    log_ret = np.full(len(grid), np.nan)
    log_ret[1:] = np.log(price[1:] / price[:-1])                   # no row on either date: no return
    out = np.full(len(grid), np.nan)
    for t in range(len(grid)):
        piece = log_ret[max(0, t - window + 1): max(0, t - skip + 1)]
        if np.isfinite(piece).sum() >= coverage * (window - skip):
            out[t] = np.nansum(piece)
    return pd.Series(out, index=grid)


def test_long_term_reversal_matches_a_per_asset_reference():
    panel = make_panel()
    got_all = wide_styles(panel, styles=["long_term_reversal"])["long_term_reversal"]
    dates = panel.index.get_level_values(0).unique().sort_values()
    for asset in ("A00", "A03", "A05", "A07"):
        got = got_all.xs(asset, level=1)
        want = reference_past_return(panel, asset, dates, LONG_WINDOW, LONG_SKIP).reindex(got.index)
        assert np.array_equal(got.isna().to_numpy(), want.isna().to_numpy()), asset
        assert np.allclose(got.dropna(), want.dropna(), rtol=1e-9, atol=1e-12), asset
    # the first value comes when half of the window has returns: the skipped year plus half of the three before it
    first = LONG_SKIP + (LONG_WINDOW - LONG_SKIP) // 2
    assert got_all.xs(dates[first - 1], level=0).isna().all() and got_all.xs(dates[first], level=0).notna().sum() >= 38
    assert got_all.xs("A03", level=1).first_valid_index() == dates[150 + first]       # a late listing waits as long
    # the last year is skipped: returns inside it leave the value unchanged
    bumped = panel.copy()
    late = bumped.index.get_level_values(0) > dates[419 - LONG_SKIP]
    bumped.loc[late, "close"] = bumped.loc[late, "close"] * 3.0
    again = wide_styles(bumped, styles=["long_term_reversal"])["long_term_reversal"]
    assert np.allclose(again.xs(dates[419], level=0), got_all.xs(dates[419], level=0), equal_nan=True)
    # it is the plain past return: the long-term winner has the high value (A05 has days without a row inside the
    # window, which carry no return)
    last = got_all.xs(dates[419], level=0).dropna().drop("A05")
    then, before = panel["close"].xs(dates[419 - LONG_SKIP], level=0), panel["close"].xs(dates[419 - LONG_WINDOW], level=0)
    assert np.allclose(last, np.log(then / before).reindex(last.index), rtol=1e-9, atol=1e-12)


# ------------------------------------------------------------------------------------------ profitability
def test_profitability_descriptors_and_composite():
    panel = make_panel()
    out = wide_styles(panel, styles=["profitability"], descriptors=True)
    assert list(out.columns) == ["profitability", "return_on_assets", "asset_turnover"]
    assert np.allclose(out["return_on_assets"], panel["net_income"] / panel["total_assets"])
    assert np.allclose(out["asset_turnover"], panel["revenue"] / panel["total_assets"])
    assert (out["return_on_assets"] < 0.0).any()                              # losses stay losses
    z = standardize_exposures(out[["return_on_assets", "asset_turnover"]], universe=panel["in_universe"], cap=panel["mkt_cap"])
    weights = STYLE_DESCRIPTORS["profitability"]
    want = (weights["return_on_assets"] * z["return_on_assets"] + weights["asset_turnover"] * z["asset_turnover"]) / sum(weights.values())
    assert np.allclose(out["profitability"], want, rtol=1e-9, atol=1e-11)
    # one of the two accounts is enough, and the weights can be changed
    no_sales = wide_styles(panel.drop(columns=["revenue"]), styles=["profitability"], descriptors=True)
    assert list(no_sales.columns) == ["profitability", "return_on_assets"]
    assert np.allclose(no_sales["profitability"], z["return_on_assets"], rtol=1e-9, atol=1e-11)
    turnover = wide_styles(panel, styles=["profitability"], descriptor_weights={"profitability": {"return_on_assets": 0.0}})
    assert np.allclose(turnover["profitability"], z["asset_turnover"], rtol=1e-9, atol=1e-11)
    # total assets of zero or below give no value
    broken = panel.copy()
    hole = broken.index.get_level_values(1) == "A11"
    broken.loc[hole, "total_assets"] = 0.0
    assert wide_styles(broken, styles=["profitability"], descriptors=True).loc[hole].isna().all().all()


# ---------------------------------------------------------------------------------------- dividend yield
def reference_dividend_yield(panel: pd.DataFrame, asset: str, grid: pd.Index, year: int, smooth: int) -> pd.Series:
    rows = panel.xs(asset, level=1)
    cash = rows["dividends"].reindex(grid).fillna(0.0)
    paid = cash.rolling(year, min_periods=1).sum().rolling(smooth, min_periods=1).mean()
    seen = rows["close"].reindex(grid).notna().astype(float).rolling(year, min_periods=1).sum()
    price = (rows["close_unadj"] / rows["split_factor"]).reindex(grid)
    return (paid / price).where(seen >= 0.95 * year)


@pytest.mark.parametrize("smooth", [1, 21])
def test_dividend_yield_matches_a_per_asset_reference(smooth):
    panel = make_panel()
    got_all = wide_styles(panel, styles=["dividend_yield"], dividend_smooth=smooth)["dividend_yield"]
    dates = panel.index.get_level_values(0).unique().sort_values()
    for asset in ("A00", "A01", "A02", "A03", "A05", "A07"):
        got = got_all.xs(asset, level=1)
        want = reference_dividend_yield(panel, asset, dates, YEAR, smooth).reindex(got.index)
        assert np.array_equal(got.isna().to_numpy(), want.isna().to_numpy()), asset
        assert np.allclose(got.dropna(), want.dropna(), rtol=1e-9, atol=1e-12), asset
    assert (got_all.xs("A00", level=1).dropna() == 0.0).all()                  # A00 pays nothing: a yield of zero, not a missing one
    first = got_all.xs("A03", level=1).first_valid_index()                      # a late listing waits for (almost) a year of rows
    assert first == dates[150 + int(np.ceil(0.95 * YEAR)) - 1]
    assert got_all.xs("A05", level=1).loc[dates[310]] > 0.0                     # three days without a row do not break it


def test_dividend_yield_is_close_to_the_true_rate_and_ignores_the_split():
    panel = make_panel(gaps=False)
    got = wide_styles(panel, styles=["dividend_yield"], dividend_smooth=1)["dividend_yield"]
    last = got.xs(panel.index.get_level_values(0).max(), level=0)
    rate = pd.Series(panel.attrs["rate"]).reindex(last.index)
    assert np.corrcoef(last, rate)[0, 1] > 0.9
    assert float((last / rate)[rate > 0].median()) == pytest.approx(1.0, abs=0.15)
    # the same history without the split gives the same yield, on both sides of it
    unsplit = wide_styles(make_panel(gaps=False, split=False), styles=["dividend_yield"], dividend_smooth=1)["dividend_yield"]
    pd.testing.assert_series_equal(got, unsplit)
    # a panel without the split factor column is read as being on one basis
    no_factor = make_panel(gaps=False, split=False).drop(columns=["split_factor"])
    pd.testing.assert_series_equal(wide_styles(no_factor, styles=["dividend_yield"], dividend_smooth=1)["dividend_yield"], unsplit)


def test_smoothing_damps_a_payment_that_comes_early():
    dates = pd.bdate_range("2020-01-01", periods=3 * 252)
    index = pd.MultiIndex.from_product([dates, ["ANNUAL", "OTHER"]], names=["date", "ticker"])
    cash = pd.Series(0.0, index=index)
    cash.loc[(dates[100], "ANNUAL")] = 2.0
    cash.loc[(dates[352], "ANNUAL")] = 2.0            # a year later to the day
    cash.loc[(dates[596], "ANNUAL")] = 2.0            # eight bars early: two payments inside one year of bars
    panel = pd.DataFrame({"dividends": cash, "close_unadj": 100.0}, index=index)
    plain = style_characteristics(panel, styles=["dividend_yield"], dividend_smooth=1)["dividend_yield"].xs("ANNUAL", level=1)
    smooth = style_characteristics(panel, styles=["dividend_yield"])["dividend_yield"].xs("ANNUAL", level=1)
    assert plain.loc[dates[595]] == pytest.approx(0.02) and plain.loc[dates[596]] == pytest.approx(0.04)
    assert plain.loc[dates[604]] == pytest.approx(0.02)
    assert smooth.loc[dates[590]:dates[640]].max() < 0.029
    assert smooth.loc[dates[640]] == pytest.approx(0.02)
    assert smooth.loc[dates[400]] == pytest.approx(0.02)


# ------------------------------------------------------------------------------------------- the helpers
def test_standardize_exposures_matches_the_reference_and_the_risk_model():
    panel = make_panel()
    styles = wide_styles(panel, styles=["size", "momentum", "leverage"])
    z = standardize_exposures(styles, universe=panel["in_universe"], cap=panel["mkt_cap"])
    assert isinstance(z, pd.DataFrame) and z.index.equals(styles.index) and list(z.columns) == list(styles.columns)
    assert np.array_equal(z.isna().to_numpy(), styles.isna().to_numpy())
    dates = panel.index.get_level_values(0).unique().sort_values()
    for date in (dates[90], dates[419]):
        day = panel.xs(date, level=0)
        for column in styles.columns:
            want = reference_standardize(styles[column].xs(date, level=0).to_numpy(), day["in_universe"].to_numpy(), day["mkt_cap"].to_numpy())
            assert np.allclose(z[column].xs(date, level=0), want, rtol=1e-9, atol=1e-11, equal_nan=True)
    # a capitalization-weighted portfolio of the universe has no exposure, and the spread is one
    day, zd = panel.xs(dates[419], level=0), z.xs(dates[419], level=0)
    member = day["in_universe"].to_numpy()
    assert abs(float((zd["size"] * day["mkt_cap"])[member].sum() / day["mkt_cap"][member].sum())) < 1e-10
    assert float(zd["size"][member].std(ddof=0)) == pytest.approx(1.0)
    assert float(zd["size"].abs().max()) < 3.6
    # the model's own exposures are these numbers
    data = panel.join(styles)
    model = FactorRiskModel(style_factors=list(styles.columns), industry_col="industry", weight_col="mkt_cap",
                            universe_col="in_universe").fit(data)
    exposures = model.exposures(dates[419])[list(styles.columns)]
    assert np.allclose(exposures, z.xs(dates[419], level=0).reindex(exposures.index).fillna(0.0), atol=1e-6)
    # a series, no universe, no capitalization, no winsorization
    one = standardize_exposures(styles["momentum"], clip=None)
    assert isinstance(one, pd.Series) and one.name == "momentum"
    day = styles["momentum"].xs(dates[419], level=0)
    assert np.allclose(one.xs(dates[419], level=0), (day - day.mean()) / day.std(ddof=0), equal_nan=True)
    with pytest.raises(TypeError):
        standardize_exposures(styles.reset_index())
    with pytest.raises(TypeError):
        standardize_exposures(styles, universe=panel["in_universe"].to_numpy())
    with pytest.raises(ValueError, match="duplicate"):
        standardize_exposures(pd.concat([styles["size"], styles["size"]]))


def test_orthogonalize_exposures():
    panel = make_panel()
    styles = wide_styles(panel, styles=["size", "beta", "residual_volatility"])
    weights = np.sqrt(panel["mkt_cap"])
    resid = orthogonalize_exposures(styles["residual_volatility"], styles[["beta", "size"]], universe=panel["in_universe"], weights=weights)
    assert isinstance(resid, pd.Series) and resid.name == "residual_volatility" and resid.index.equals(styles.index)
    dates = panel.index.get_level_values(0).unique().sort_values()
    for date in (dates[200], dates[419]):
        day, sd, rd = panel.xs(date, level=0), styles.xs(date, level=0), resid.xs(date, level=0)
        fit = (day["in_universe"] & sd.notna().all(axis=1)).to_numpy()
        w = np.sqrt(day["mkt_cap"].to_numpy())
        design = np.column_stack([np.ones(len(sd)), sd["beta"], sd["size"]])
        coef = np.linalg.lstsq(design[fit] * np.sqrt(w[fit])[:, None], sd["residual_volatility"].to_numpy()[fit] * np.sqrt(w[fit]), rcond=None)[0]
        assert np.allclose(rd, sd["residual_volatility"] - design @ coef, rtol=1e-7, atol=1e-10, equal_nan=True)
        for column in ("beta", "size"):                       # nothing left of the regressors inside the universe
            assert abs(float(np.sum((w * rd * sd[column])[fit]))) < 1e-8 * float(np.sum((w * rd.abs() * sd[column].abs())[fit]))
        assert rd[~day["in_universe"].to_numpy() & sd.notna().all(axis=1).to_numpy()].notna().all()   # rows outside it get a residual too
    assert resid[styles.isna().any(axis=1)].isna().all()
    # one regressor given as a series, equal weights, every row in the universe
    simple = orthogonalize_exposures(styles["residual_volatility"], styles["beta"])
    day = styles.xs(dates[419], level=0).dropna()
    slope, intercept = np.polyfit(day["beta"], day["residual_volatility"], 1)
    assert np.allclose(simple.xs(dates[419], level=0).reindex(day.index), day["residual_volatility"] - intercept - slope * day["beta"])
    # too few rows to estimate the regression: no value
    tiny = styles[styles.index.get_level_values(1).isin(["A00", "A01"])]
    assert orthogonalize_exposures(tiny["residual_volatility"], tiny[["beta", "size"]]).isna().all()
    with pytest.raises(TypeError):
        orthogonalize_exposures(styles, styles["beta"])
    with pytest.raises(TypeError):
        orthogonalize_exposures(styles["size"], styles["beta"].to_numpy())
    with pytest.raises(ValueError, match="no column"):
        orthogonalize_exposures(styles["size"], styles[[]])


# ------------------------------------------------------------------------------------- in the risk model
def test_the_wide_set_feeds_the_factor_risk_model():
    panel = make_panel(n_dates=520, n_assets=90, seed=5)
    styles = wide_styles(panel)
    data = panel.join(styles)
    model = FactorRiskModel(style_factors=list(styles.columns), industry_col="industry", weight_col="mkt_cap",
                            universe_col="in_universe").fit(data)
    assert model.factors_[-len(styles.columns):] == [name for name in STYLE_CHARACTERISTICS if name != "earnings_quality"]
    last = data.index.get_level_values(0).max()
    cov = model.covariance(last)
    assert np.isfinite(cov.to_numpy()).all() and np.all(np.linalg.eigvalsh(cov.to_numpy()) > 0.0)
    assert (model.factor_returns_[NEW_STYLES].notna().sum() > 150).all()
    diag = model.exposure_diagnostics(start=model.first_date())
    # the model winsorizes the residuals again, so in its own exposures the non-linear terms are close to
    # orthogonal to their base, not exactly (40 seeds: correlation between -0.30 and 0, inflation factor below 2)
    exposures = model.exposures(last)
    member = data.xs(last, level=0)["in_universe"].reindex(exposures.index).to_numpy()
    w = np.sqrt(data.xs(last, level=0)["mkt_cap"].reindex(exposures.index).to_numpy())[member]
    for name, base in (("nonlinear_size", "size"), ("nonlinear_beta", "beta")):
        a, b = exposures[name].to_numpy()[member], exposures[base].to_numpy()[member]
        a, b = a - np.sum(w * a) / w.sum(), b - np.sum(w * b) / w.sum()
        assert abs(float(np.sum(w * a * b) / np.sqrt(np.sum(w * a * a) * np.sum(w * b * b)))) < 0.45
        assert diag.loc[name, "vif"] < 3.0
    # slow characteristics barely move in a month (growth and the long-term return less so here, where a "year" is 64 bars)
    assert (diag.loc[["leverage", "dividend_yield", "nonlinear_size", "profitability"], "stability"] > 0.9).all()
    assert diag.loc["growth", "stability"] > 0.5 and diag.loc["long_term_reversal", "stability"] > 0.7
