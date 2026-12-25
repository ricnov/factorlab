"""Earnings quality, earnings variability and investment quality: the three styles read from the cash-flow
statement, from five years of accounts and from the growth of the balance sheet and of the share count."""
import numpy as np
import pandas as pd
import pytest

from factorlab.risk import FactorRiskModel
from factorlab.risk.characteristics import (
    STYLE_CHARACTERISTICS,
    STYLE_DESCRIPTORS,
    standardize_exposures,
    style_characteristics,
)

YEAR = 64          # bars of a "year" in these panels: four quarters of 16 bars keep the histories short
LATER_STYLES = ["earnings_quality", "earnings_variability", "investment_quality"]
VARIABILITY = {"variability_of_sales": "revenue", "variability_of_earnings": "net_income",
               "variability_of_cash_flow": "operating_cash_flow"}
ISSUE_BAR, BUYBACK_BAR = 200, 250


def make_panel(n_dates: int = 6 * YEAR + 40, n_assets: int = 40, seed: int = 0, gaps: bool = True) -> pd.DataFrame:
    """
    A panel with the columns of the data layer the three styles read.

    Some stocks are built by hand: ``A00`` has the same sales every year, the earnings of ``A01`` change sign every
    year, ``A02`` splits four for one half way, ``A04`` issues a quarter more shares at bar 200 and ``A06`` buys a
    tenth of its shares back at bar 250.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", periods=n_dates)
    assets = [f"A{i:02d}" for i in range(n_assets)]
    quarter = YEAR // 4
    bar = np.arange(n_dates)
    market = rng.normal(0.0003, 0.01, n_dates)
    ret = market[:, None] * rng.uniform(0.4, 1.8, n_assets)[None, :] + rng.normal(0.0, 0.015, (n_dates, n_assets))
    price = 40.0 * np.cumprod(1.0 + ret, axis=0)                     # restated for splits
    shares = np.tile(np.exp(rng.normal(17.0, 1.2, n_assets)), (n_dates, 1))      # on the split basis of today
    shares[ISSUE_BAR:, 4] *= 1.25
    shares[BUYBACK_BAR:, 6] *= 0.90
    cap = price * shares
    factor = np.ones((n_dates, n_assets))                            # product of the split ratios still to come
    factor[: n_dates // 2, 2] = 4.0

    # accounts change once a quarter; every stock has a growth rate and a noise level of its own
    q = bar // quarter
    n_q = int(q.max()) + 1
    growth = rng.uniform(-0.05, 0.25, n_assets)
    noise = rng.uniform(0.02, 0.30, n_assets)
    base = cap[0] * rng.uniform(0.3, 2.0, n_assets)
    sales = base[None, :] * (1.0 + 0.05) ** (q[:, None] / 4.0) * np.exp(noise[None, :] * rng.normal(size=(n_q, n_assets))[q])
    margin = rng.normal(0.08, 0.05, n_assets)
    earnings = base[None, :] * (margin[None, :] + noise[None, :] * 0.2 * rng.normal(size=(n_q, n_assets))[q])
    accrual = rng.normal(0.0, 0.04, n_assets)                        # the part of earnings that is not cash, over assets
    total_assets = cap[0][None, :] * rng.uniform(0.5, 6.0, n_assets)[None, :] * (1.0 + growth[None, :]) ** (q[:, None] / 4.0)
    cash_flow = earnings - accrual[None, :] * total_assets + base[None, :] * 0.02 * rng.normal(size=(n_q, n_assets))[q]
    sales[:, 0] = base[0]
    earnings[:, 1] = base[1] * 0.1 * np.where((bar // YEAR) % 2 == 0, 1.0, -1.0)

    index = pd.MultiIndex.from_product([dates, assets], names=["date", "ticker"])
    panel = pd.DataFrame(
        {
            "close": price.ravel(),
            "close_unadj": (price * factor).ravel(),
            "split_factor": factor.ravel(),
            "mkt_cap": cap.ravel(),
            "total_assets": total_assets.ravel(),
            "revenue": sales.ravel(),
            "net_income": earnings.ravel(),
            "operating_cash_flow": cash_flow.ravel(),
            "industry": np.tile([f"I{i % 4}" for i in range(n_assets)], n_dates),
            "in_universe": np.tile(np.arange(n_assets) % 7 != 6, n_dates),
        },
        index=index,
    )
    panel.attrs.update(growth=dict(zip(assets, growth)), noise=dict(zip(assets, noise)), accrual=dict(zip(assets, accrual)))
    if gaps:
        d, a = index.get_level_values(0), index.get_level_values(1)
        keep = ~((a == "A03") & (d < dates[150]))                         # listed late
        keep &= ~((a == "A05") & (d >= dates[300]) & (d < dates[303]))    # three days without a row
        keep &= ~((a == "A07") & (d > dates[350]))                        # delisted
        panel = panel[keep]
    return panel


def later(panel: pd.DataFrame, **kwargs) -> pd.DataFrame:
    kwargs.setdefault("styles", LATER_STYLES)
    return style_characteristics(panel, universe_col="in_universe", ann_factor=YEAR, **kwargs)


def reference_variability(series: pd.Series, grid: pd.Index, points: int, step: int, min_points: int) -> pd.Series:
    values = series.reindex(grid).to_numpy(dtype=float)
    out = np.full(len(grid), np.nan)
    for t in range(len(grid)):
        level = [values[t - k * step] for k in range(points) if t - k * step >= 0 and np.isfinite(values[t - k * step])]
        if np.isfinite(values[t]) and len(level) >= min_points and np.mean(np.abs(level)) > 0.0:
            out[t] = np.std(level, ddof=1) / np.mean(np.abs(level))
    return pd.Series(out, index=grid)


def reference_log_growth(series: pd.Series, grid: pd.Index, step: int) -> pd.Series:
    values = series.reindex(grid)
    return np.log(values / values.shift(step))


# ----------------------------------------------------------------------------------------- the style set
def test_the_three_styles_come_with_the_default_set_and_alone():
    panel = make_panel()
    assert list(STYLE_CHARACTERISTICS[-3:]) == LATER_STYLES
    everything = style_characteristics(panel, universe_col="in_universe", ann_factor=YEAR, beta_window=YEAR,
                                       momentum_window=YEAR, long_term_window=4 * YEAR, long_term_skip=YEAR)
    assert list(everything.columns[-3:]) == LATER_STYLES
    out = later(panel)
    assert list(out.columns) == LATER_STYLES and out.index.equals(panel.index)
    assert not np.isinf(out.to_numpy(dtype=float)).any()
    pd.testing.assert_frame_equal(out, everything[LATER_STYLES])
    for name in LATER_STYLES:
        pd.testing.assert_series_equal(later(panel, styles=[name])[name], out[name])
    described = later(panel, descriptors=True)
    assert list(described.columns) == LATER_STYLES + list(VARIABILITY) + ["asset_growth", "net_issuance"]
    assert STYLE_DESCRIPTORS["earnings_variability"] == dict.fromkeys(VARIABILITY, 1.0)
    assert STYLE_DESCRIPTORS["investment_quality"] == {"asset_growth": 0.5, "net_issuance": 0.5}


def test_values_do_not_depend_on_later_dates_or_on_the_row_order():
    panel = make_panel()
    full = later(panel, descriptors=True)
    dates = panel.index.get_level_values(0).unique().sort_values()
    early = panel[panel.index.get_level_values(0) <= dates[340]]
    pd.testing.assert_frame_equal(full.loc[early.index], later(early, descriptors=True), check_exact=False, rtol=1e-9, atol=1e-11)
    shuffled = panel.sample(frac=1.0, random_state=1)
    again = later(shuffled, descriptors=True)
    assert again.index.equals(shuffled.index)
    pd.testing.assert_frame_equal(full, again.loc[full.index], check_exact=False, rtol=1e-9, atol=1e-11)


def test_missing_columns_and_other_column_names():
    panel = make_panel(n_dates=5 * YEAR, gaps=False)
    # without a cash-flow statement the default set leaves the earnings quality out and reads the variability
    # from sales and earnings
    no_cash = panel.drop(columns=["operating_cash_flow"])
    out = style_characteristics(no_cash, universe_col="in_universe", ann_factor=YEAR, descriptors=True)
    assert "earnings_quality" not in out and "variability_of_cash_flow" not in out
    assert {"earnings_variability", "variability_of_sales", "variability_of_earnings", "investment_quality"} <= set(out.columns)
    with pytest.raises(ValueError, match="'earnings_quality' needs column"):
        later(no_cash, styles=["earnings_quality"])
    with pytest.raises(ValueError, match="'earnings_quality' needs column"):
        later(panel.drop(columns=["total_assets"]), styles=["earnings_quality"])
    with pytest.raises(ValueError, match="'earnings_variability' needs at least one"):
        later(panel.drop(columns=["revenue", "net_income", "operating_cash_flow"]), styles=["earnings_variability"])
    with pytest.raises(ValueError, match="'investment_quality' needs column"):
        later(panel.drop(columns=["total_assets"]), styles=["investment_quality"])
    with pytest.raises(ValueError, match="Unknown descriptor"):
        later(panel, descriptor_weights={"investment_quality": {"sales_growth": 1.0}})
    # the cash flow under another name
    renamed = panel.rename(columns={"operating_cash_flow": "cfo"})
    pd.testing.assert_frame_equal(later(renamed, cash_flow_col="cfo", descriptors=True), later(panel, descriptors=True))
    # prices only: none of the three
    assert not set(LATER_STYLES) & set(style_characteristics(panel[["close", "mkt_cap"]]).columns)


# ----------------------------------------------------------------------------------- earnings quality
def test_earnings_quality_is_the_cash_part_of_earnings_over_assets():
    panel = make_panel()
    out = later(panel, styles=["earnings_quality"])
    want = (panel["operating_cash_flow"] - panel["net_income"]) / panel["total_assets"]
    assert np.allclose(out["earnings_quality"], want, rtol=1e-12, atol=0.0)
    # earnings that came in as cash score high: the characteristic is the accrual with the sign turned
    last = out["earnings_quality"].xs(panel.index.get_level_values(0).max(), level=0)
    accrual = pd.Series(panel.attrs["accrual"]).reindex(last.index)
    assert np.corrcoef(last, -accrual)[0, 1] > 0.6          # 20 seeds: 0.76 to 0.99
    # total assets that are missing or not positive give no value
    broken = panel.copy()
    a = panel.index.get_level_values(1)
    broken.loc[a == "A09", "total_assets"] = 0.0
    broken.loc[a == "A10", "total_assets"] = np.nan
    broken.loc[a == "A11", "operating_cash_flow"] = np.nan
    got = later(broken, styles=["earnings_quality"])["earnings_quality"]
    assert got[a.isin(["A09", "A10", "A11"])].isna().all() and got[~a.isin(["A09", "A10", "A11"])].notna().all()


# ------------------------------------------------------------------------------- earnings variability
def test_variability_descriptors_match_a_per_asset_reference():
    panel = make_panel()
    out = later(panel, styles=["earnings_variability"], descriptors=True)
    assert list(out.columns) == ["earnings_variability"] + list(VARIABILITY)
    dates = panel.index.get_level_values(0).unique().sort_values()
    for asset in ("A00", "A01", "A03", "A05", "A07", "A21"):
        for descriptor, column in VARIABILITY.items():
            got = out[descriptor].xs(asset, level=1)
            want = reference_variability(panel[column].xs(asset, level=1), dates, 5, YEAR, 3).reindex(got.index)
            assert np.array_equal(got.isna().to_numpy(), want.isna().to_numpy()), (asset, descriptor)
            assert np.allclose(got.dropna(), want.dropna(), rtol=1e-8, atol=1e-10), (asset, descriptor)
    # no value before there are three annual points, and none while a late listing has fewer
    assert out["variability_of_sales"].xs(dates[2 * YEAR - 1], level=0).isna().all()
    assert out["variability_of_sales"].xs(dates[2 * YEAR], level=0).notna().sum() >= 38
    assert np.isnan(out["variability_of_sales"].loc[(dates[150 + 2 * YEAR - 1], "A03")])
    assert np.isfinite(out["variability_of_sales"].loc[(dates[150 + 2 * YEAR], "A03")])
    # the style is the mean of the standardized descriptors
    z = standardize_exposures(out[list(VARIABILITY)], universe=panel["in_universe"], cap=panel["mkt_cap"])
    whole = z.notna().all(axis=1)
    assert whole.sum() > 5000
    assert np.allclose(out.loc[whole, "earnings_variability"], z[whole].mean(axis=1), rtol=1e-9, atol=1e-11)


def test_variability_is_zero_for_level_sales_and_survives_losses():
    panel = make_panel(gaps=False)
    out = later(panel, styles=["earnings_variability"], descriptors=True)
    last = out.xs(panel.index.get_level_values(0).max(), level=0)
    assert last.loc["A00", "variability_of_sales"] == pytest.approx(0.0, abs=1e-12)
    # earnings of +e, -e, +e, -e, +e: mean e / 5, sum of squares 4.8 e^2 over four, mean absolute value e
    assert last.loc["A01", "variability_of_earnings"] == pytest.approx(np.sqrt(1.2), rel=1e-9)
    # a company whose sales and earnings are noisier scores higher (20 seeds: rank correlation 0.37 to 0.81)
    noise = pd.Series(panel.attrs["noise"]).reindex(last.index).drop(["A00", "A01"])
    for name in ("earnings_variability", "variability_of_sales", "variability_of_earnings"):
        assert noise.corr(last[name].reindex(noise.index), method="spearman") > 0.2, name


def test_one_descriptor_can_carry_the_variability():
    panel = make_panel(gaps=False)
    weights = {"earnings_variability": {"variability_of_sales": 0.0, "variability_of_cash_flow": 0.0}}
    out = later(panel, styles=["earnings_variability"], descriptor_weights=weights, descriptors=True)
    want = standardize_exposures(out["variability_of_earnings"], universe=panel["in_universe"], cap=panel["mkt_cap"])
    assert np.allclose(out["earnings_variability"], want, rtol=1e-9, atol=1e-11, equal_nan=True)
    # sales alone, when the panel has nothing else
    sales_only = later(panel.drop(columns=["net_income", "operating_cash_flow"]), styles=["earnings_variability"], descriptors=True)
    assert list(sales_only.columns) == ["earnings_variability", "variability_of_sales"]
    want = standardize_exposures(sales_only["variability_of_sales"], universe=panel["in_universe"], cap=panel["mkt_cap"])
    assert np.allclose(sales_only["earnings_variability"], want, rtol=1e-9, atol=1e-11, equal_nan=True)
    with pytest.raises(ValueError, match="growth_years"):
        later(panel, growth_years=2)


# -------------------------------------------------------------------------------- investment quality
def test_investment_descriptors_are_minus_the_growth_of_assets_and_of_the_share_count():
    panel = make_panel()
    out = later(panel, styles=["investment_quality"], descriptors=True)
    assert list(out.columns) == ["investment_quality", "asset_growth", "net_issuance"]
    dates = panel.index.get_level_values(0).unique().sort_values()
    for asset in ("A02", "A03", "A05", "A07", "A21"):
        got = out["asset_growth"].xs(asset, level=1)
        want = -reference_log_growth(panel["total_assets"].xs(asset, level=1), dates, YEAR).reindex(got.index)
        assert np.array_equal(got.isna().to_numpy(), want.isna().to_numpy()), asset
        assert np.allclose(got.dropna(), want.dropna(), rtol=1e-10, atol=1e-12), asset
    assert out["asset_growth"].xs(dates[YEAR - 1], level=0).isna().all()
    assert out["asset_growth"].xs(dates[YEAR], level=0).notna().sum() >= 38
    # the company whose balance sheet grows fastest scores lowest
    last = out.xs(dates[-1], level=0)
    growth = pd.Series(panel.attrs["growth"]).reindex(last.index)
    assert np.allclose(last["asset_growth"], -np.log1p(growth), rtol=1e-9)
    z = standardize_exposures(out[["asset_growth", "net_issuance"]], universe=panel["in_universe"], cap=panel["mkt_cap"])
    both = z.notna().all(axis=1)
    assert np.allclose(out.loc[both, "investment_quality"], 0.5 * z.loc[both, "asset_growth"] + 0.5 * z.loc[both, "net_issuance"],
                       rtol=1e-9, atol=1e-11)


def test_a_split_is_not_an_issue_and_an_issue_counts_for_one_year():
    panel = make_panel(gaps=False)
    out = later(panel, styles=["investment_quality"], descriptors=True)["net_issuance"].unstack()
    dates = out.index
    assert out.iloc[:YEAR].isna().all().all()
    quiet = out.drop(columns=["A04", "A06"]).iloc[YEAR:]
    assert np.abs(quiet.to_numpy()).max() < 1e-9               # A02 split four for one, and its share count did not move
    issue, buyback = out["A04"], out["A06"]
    assert np.allclose(issue.iloc[ISSUE_BAR:ISSUE_BAR + YEAR], -np.log(1.25), atol=1e-9)
    assert np.allclose(issue.iloc[YEAR:ISSUE_BAR], 0.0, atol=1e-9) and np.allclose(issue.iloc[ISSUE_BAR + YEAR:], 0.0, atol=1e-9)
    assert np.allclose(buyback.iloc[BUYBACK_BAR:BUYBACK_BAR + YEAR], -np.log(0.90), atol=1e-9)
    assert dates[ISSUE_BAR] in issue.index
    # the issuer scores below every other stock on the day after the issue, the buyer above
    day = later(panel, styles=["investment_quality"], descriptors=True)["net_issuance"].xs(dates[BUYBACK_BAR + 1], level=0)
    assert day.idxmin() == "A04" and day.idxmax() == "A06"
    # a price that is on one basis already needs no split factor
    one_basis = panel.assign(close_unadj=panel["close"]).drop(columns=["split_factor"])
    again = later(one_basis, styles=["investment_quality"], descriptors=True)["net_issuance"].unstack()
    assert np.allclose(again.to_numpy(), out.to_numpy(), rtol=1e-9, atol=1e-11, equal_nan=True)


def test_without_prices_or_capitalization_the_style_is_the_asset_growth():
    panel = make_panel(gaps=False)
    for missing in ("close_unadj", "mkt_cap"):
        out = later(panel.drop(columns=[missing]), styles=["investment_quality"], descriptors=True)
        assert list(out.columns) == ["investment_quality", "asset_growth"]
        cap = panel["mkt_cap"] if missing != "mkt_cap" else None
        want = standardize_exposures(out["asset_growth"], universe=panel["in_universe"], cap=cap)
        assert np.allclose(out["investment_quality"], want, rtol=1e-9, atol=1e-11, equal_nan=True)


# ------------------------------------------------------------------------------------- in the risk model
def test_the_three_styles_feed_the_factor_risk_model():
    panel = make_panel(n_dates=8 * YEAR, n_assets=90, seed=5)
    styles = later(panel)
    data = panel.join(styles)
    model = FactorRiskModel(style_factors=LATER_STYLES, industry_col="industry", weight_col="mkt_cap",
                            universe_col="in_universe").fit(data)
    assert model.factors_[-3:] == LATER_STYLES
    last = data.index.get_level_values(0).max()
    cov = model.covariance(last)
    assert np.isfinite(cov.to_numpy()).all() and np.all(np.linalg.eigvalsh(cov.to_numpy()) > 0.0)
    assert (model.factor_returns_[LATER_STYLES].notna().sum() > 150).all()
    diag = model.exposure_diagnostics(start=model.first_date())
    # the variability needs three annual points, so it starts two "years" into the eight of the panel
    assert (diag.loc[["earnings_quality", "investment_quality"], "coverage"] > 0.9).all()
    assert 0.7 < diag.loc["earnings_variability", "coverage"] < 0.9
    # accounts move once a quarter, so the exposures of one month and of the next are close; less so for the
    # variability here, where a "year" is 64 bars (20 seeds: 0.81 to 0.96, 0.67 to 0.79, 0.98 to 1.00)
    assert diag.loc["earnings_quality", "stability"] > 0.7 and diag.loc["earnings_variability", "stability"] > 0.5
    assert diag.loc["investment_quality", "stability"] > 0.9
    assert (diag.loc[LATER_STYLES, "vif"] < 2.0).all()
