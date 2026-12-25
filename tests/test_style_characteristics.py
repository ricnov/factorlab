"""Style characteristics for the factor risk model: definitions, causality, missing data, integration."""
import numpy as np
import pandas as pd
import pytest

from factorlab.risk import FactorRiskModel
from factorlab.risk.characteristics import CORE_STYLES, STYLE_CHARACTERISTICS, style_characteristics


def make_panel(n_dates: int = 420, n_assets: int = 30, seed: int = 0, gaps: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", periods=n_dates)
    assets = [f"A{i:02d}" for i in range(n_assets)]
    market = rng.normal(0.0003, 0.01, n_dates)
    beta = rng.uniform(0.5, 1.5, n_assets)
    ret = market[:, None] * beta[None, :] + rng.normal(0.0, 0.015, (n_dates, n_assets))
    price = 50.0 * np.cumprod(1.0 + ret, axis=0)
    cap = price * rng.uniform(1e7, 1e9, n_assets)[None, :]
    index = pd.MultiIndex.from_product([dates, assets], names=["date", "ticker"])
    panel = pd.DataFrame(
        {
            "close": price.ravel(),
            "mkt_cap": cap.ravel(),
            "dollar_volume": (cap * rng.uniform(0.002, 0.02, (n_dates, n_assets))).ravel(),
            "book_equity": (cap * rng.uniform(0.1, 0.9, (n_dates, n_assets))).ravel(),
            "net_income": (cap * rng.normal(0.04, 0.03, (n_dates, n_assets))).ravel(),
            "industry": np.tile([f"I{i % 4}" for i in range(n_assets)], n_dates),
        },
        index=index,
    )
    panel.attrs["beta"] = dict(zip(assets, beta))
    if gaps:
        d, a = index.get_level_values(0), index.get_level_values(1)
        keep = ~((a == "A03") & (d < dates[150]))                         # listed late
        keep &= ~((a == "A05") & (d >= dates[300]) & (d < dates[310]))    # ten days without a row
        keep &= ~((a == "A07") & (d > dates[350]))                        # delisted
        panel = panel[keep]
    return panel


def reference(panel: pd.DataFrame):
    """The same definitions written with pandas, one asset at a time."""
    price = panel["close"].unstack()
    ret = price / price.shift(1) - 1.0
    cap = panel["mkt_cap"].unstack()
    weight = cap.shift(1).where(ret.notna())
    market = (ret * weight).sum(axis=1) / weight.sum(axis=1)
    log_ret = np.log1p(ret)
    out = {}
    for asset in price.columns:
        r = ret[asset]
        both = r.notna() & market.notna()
        m = market.where(both)
        beta = r.rolling(252, min_periods=126).cov(market) / m.rolling(252, min_periods=126).var()
        resid_var = r.where(both).rolling(252, min_periods=126).var(ddof=0) - beta ** 2 * m.rolling(252, min_periods=126).var(ddof=0)
        out[asset] = pd.DataFrame(
            {
                "beta": beta,
                "residual_volatility": np.sqrt(resid_var.clip(lower=0.0)),
                "momentum": log_ret[asset].shift(21).rolling(231, min_periods=116).sum(),
                "reversal": log_ret[asset].rolling(21, min_periods=11).sum(),
            }
        )
    return out, market


def test_default_styles_are_all_when_the_columns_exist():
    panel = make_panel()
    styles = style_characteristics(panel)
    # the panel has no total assets, sales, cash flow or dividends: the eight core styles, the two non-linear
    # ones, and a growth and an earnings variability that rest on earnings alone
    assert list(styles.columns) == list(CORE_STYLES) + ["nonlinear_size", "nonlinear_beta", "growth", "long_term_reversal",
                                                         "earnings_variability"]
    assert set(styles.columns) < set(STYLE_CHARACTERISTICS)
    assert styles.index.equals(panel.index)
    assert not np.isinf(styles.to_numpy(dtype=float)).any()


def test_matches_a_per_asset_pandas_reference():
    panel = make_panel()
    styles = style_characteristics(panel)
    ref, _ = reference(panel)
    for asset in ("A00", "A03", "A05", "A07", "A11"):
        got = styles.xs(asset, level=1)
        want = ref[asset].reindex(got.index)
        for column in want.columns:
            a, b = got[column].to_numpy(), want[column].to_numpy()
            assert np.array_equal(np.isnan(a), np.isnan(b)), (asset, column)
            assert np.allclose(a[~np.isnan(a)], b[~np.isnan(b)], rtol=1e-8, atol=1e-10), (asset, column)


def test_level_characteristics():
    panel = make_panel(gaps=False)
    styles = style_characteristics(panel)
    assert np.allclose(styles["size"], np.log(panel["mkt_cap"]))
    assert np.allclose(styles["book_to_price"], panel["book_equity"] / panel["mkt_cap"])
    assert np.allclose(styles["earnings_yield"], panel["net_income"] / panel["mkt_cap"])
    volume = panel["dollar_volume"].unstack()
    turnover = 252.0 * volume.rolling(63, min_periods=32).mean() / panel["mkt_cap"].unstack()
    want = np.log(turnover).stack(future_stack=True).reindex(panel.index)
    got = styles["liquidity"]
    assert np.array_equal(got.isna().to_numpy(), want.isna().to_numpy())
    assert np.allclose(got.dropna(), want.dropna())


def test_beta_recovers_the_true_beta():
    panel = make_panel(n_dates=700, gaps=False, seed=3)
    styles = style_characteristics(panel, styles=["beta"])
    last = styles.xs(panel.index.get_level_values(0).max(), level=0)["beta"]
    truth = pd.Series(panel.attrs["beta"]).reindex(last.index)
    assert np.corrcoef(last, truth)[0, 1] > 0.9
    # the cap-weighted mean beta to the cap-weighted market is one by construction
    cap = panel["mkt_cap"].xs(panel.index.get_level_values(0).max(), level=0)
    assert abs(float((last * cap).sum() / cap.sum()) - 1.0) < 0.1


def test_values_do_not_depend_on_later_dates():
    panel = make_panel()
    dates = panel.index.get_level_values(0).unique().sort_values()
    cut = dates[330]
    early = panel[panel.index.get_level_values(0) <= cut]
    full = style_characteristics(panel)
    part = style_characteristics(early)
    pd.testing.assert_frame_equal(full.loc[early.index], part, check_exact=False, rtol=1e-10, atol=1e-12)


def test_row_order_does_not_matter():
    panel = make_panel()
    shuffled = panel.sample(frac=1.0, random_state=1)
    a = style_characteristics(panel)
    b = style_characteristics(shuffled)
    assert b.index.equals(shuffled.index)
    pd.testing.assert_frame_equal(a, b.loc[a.index], check_exact=False, rtol=1e-10, atol=1e-12)


def test_missing_inputs():
    panel = make_panel()
    prices_only = panel[["close"]]
    styles = style_characteristics(prices_only)
    assert list(styles.columns) == ["beta", "residual_volatility", "momentum", "reversal", "nonlinear_beta", "long_term_reversal"]
    with pytest.raises(ValueError, match="needs column"):
        style_characteristics(prices_only, styles=["size"])
    with pytest.raises(ValueError, match="Unknown style"):
        style_characteristics(panel, styles=["quality"])
    with pytest.raises(ValueError, match="duplicates"):
        style_characteristics(panel, styles=["size", "size"])
    with pytest.raises(ValueError, match="none of the columns"):
        style_characteristics(panel[["industry"]])
    with pytest.raises(TypeError):
        style_characteristics(panel.reset_index())


def test_bad_values_become_nan_not_infinity():
    panel = make_panel(gaps=False)
    bad = panel.copy()
    first = bad.index[5000]
    bad.loc[first, "mkt_cap"] = 0.0
    bad.loc[bad.index[5001], "mkt_cap"] = np.nan
    bad.loc[bad.index[5002], "close"] = -1.0
    styles = style_characteristics(bad)
    assert np.isfinite(styles.to_numpy(dtype=float)[~styles.isna().to_numpy()]).all()
    assert styles.loc[first, ["size", "liquidity", "book_to_price", "earnings_yield"]].isna().all()


def test_min_coverage_and_windows():
    panel = make_panel()
    strict = style_characteristics(panel, styles=["momentum", "beta"], min_coverage=1.0)
    loose = style_characteristics(panel, styles=["momentum", "beta"], min_coverage=0.25)
    assert strict["momentum"].notna().sum() < loose["momentum"].notna().sum()
    assert strict["beta"].notna().sum() < loose["beta"].notna().sum()
    first_date = panel.index.get_level_values(0).min()
    assert strict.xs(first_date, level=0).isna().all().all()
    with pytest.raises(ValueError):
        style_characteristics(panel, momentum_skip=300)
    with pytest.raises(ValueError):
        style_characteristics(panel, beta_window=1)
    with pytest.raises(ValueError):
        style_characteristics(panel, min_coverage=0.0)


def test_universe_and_market_return_arguments():
    panel = make_panel(gaps=False)
    dates = panel.index.get_level_values(0)
    assets = panel.index.get_level_values(1)
    panel = panel.assign(in_universe=~assets.isin(["A00", "A01", "A02"]))
    with_universe = style_characteristics(panel, styles=["beta"], universe_col="in_universe")
    without = style_characteristics(panel, styles=["beta"])
    assert not np.allclose(with_universe["beta"].dropna(), without["beta"].dropna())
    # an explicit market return reproduces the default
    price = panel["close"].unstack()
    ret = price / price.shift(1) - 1.0
    weight = panel["mkt_cap"].unstack().shift(1).where(ret.notna())
    market = (ret * weight).sum(axis=1) / weight.sum(axis=1)
    explicit = style_characteristics(panel, styles=["beta", "residual_volatility"], market_return=market)
    default = style_characteristics(panel, styles=["beta", "residual_volatility"])
    pd.testing.assert_frame_equal(explicit, default, check_exact=False, rtol=1e-9, atol=1e-12)
    # a return column is used when named
    by_return = style_characteristics(panel.assign(ret=ret.stack(future_stack=True).reindex(panel.index)),
                                      styles=["momentum"], return_col="ret")
    pd.testing.assert_frame_equal(by_return, style_characteristics(panel, styles=["momentum"]), check_exact=False,
                                  rtol=1e-9, atol=1e-12)
    assert len(dates.unique()) == by_return.index.get_level_values(0).nunique()


def test_feeds_the_factor_risk_model():
    panel = make_panel(n_dates=500, n_assets=60, seed=5)
    styles = style_characteristics(panel)
    data = panel.join(styles)
    model = FactorRiskModel(style_factors=list(styles.columns), industry_col="industry", weight_col="mkt_cap").fit(data)
    assert model.factors_[-len(styles.columns):] == list(styles.columns)
    cov = model.covariance(data.index.get_level_values(0).max())
    assert np.isfinite(cov.to_numpy()).all()
    assert np.all(np.linalg.eigvalsh(cov.to_numpy()) > 0.0)
    # beta is estimated against the cap-weighted market, so the "beta" factor return is close to the market's sign
    assert model.factor_returns_["beta"].notna().sum() > 200
