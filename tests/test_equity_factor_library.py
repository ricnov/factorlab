"""
Tests of `factorlab.factors.library.equity`: every catalogue factor runs, uses no future data, and the ones
with a closed form return the value the definition gives.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from factorlab.factors.library.equity import (
    EQUITY_FACTORS, HOLDING_BARS, EquityCharacteristic, PanelView, as_of_filing, available_equity_factors,
    compute_equity_factors, earnings_announcement_flags, equity_factor_table, filing_structure, red_flag_filings,
)
from factorlab.factors.library.equity import events, fundamental, price
from factorlab.factors.library.equity._wide import cs_rank, cs_zscore, lagged, ratio, rolling_mean, rolling_std, window_sum


# ------------------------------------------------------------------------------------------------ synthetic panel
def make_panel(n_dates: int = 700, n_assets: int = 40, seed: int = 0) -> pd.DataFrame:
    """A panel with every column the catalogue can use. Fundamentals change every 63 bars."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", periods=n_dates)
    market = rng.normal(0.0003, 0.01, n_dates)
    quarter = np.arange(n_dates) // 63
    frames = []
    for i in range(n_assets):
        r = rng.uniform(0.5, 1.5) * market + rng.normal(0, 0.015, n_dates)
        close = 50 * np.exp(np.cumsum(r))
        opening = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.006, n_dates))
        shares = rng.uniform(1e8, 1e9)
        volume = rng.lognormal(14, 0.5, n_dates)

        def step(level: float, noise: float) -> np.ndarray:
            return (level * np.exp(np.cumsum(rng.normal(0.01, noise, quarter.max() + 1))))[quarter]

        assets, revenue = step(shares * 30, 0.03), step(shares * 20, 0.04)
        period = pd.Series(dates).where(np.arange(n_dates) % 63 == 0).ffill().to_numpy() - np.timedelta64(30, "D")
        frames.append(pd.DataFrame({
            "date": dates, "ticker": f"S{i:03d}", "open": opening, "high": np.maximum(opening, close) * 1.003,
            "low": np.minimum(opening, close) * 0.997, "close": close, "close_unadj": close, "volume": volume,
            "dollar_volume": volume * close,
            "mkt_cap": close * shares, "industry": f"I{i % 5}", "in_universe": True,
            "dividends": np.where(np.arange(n_dates) % 63 == (i % 63), 0.3, 0.0),
            "total_assets": assets, "revenue": revenue, "cost_of_revenue": revenue * rng.uniform(0.4, 0.8),
            "sga_expense": revenue * 0.1, "rd_expense": revenue * 0.05 if i % 2 else np.nan,
            "net_income": step(shares * 2, 0.1), "book_equity": assets * 0.4, "operating_cash_flow": step(shares * 2.5, 0.1),
            "operating_income": revenue * 0.15, "capex": revenue * 0.05, "depreciation": revenue * 0.04,
            "cash": assets * 0.1, "long_term_debt": step(shares * 6, 0.05), "short_term_debt": assets * 0.02,
            "goodwill": assets * 0.05, "receivables": step(shares * 2, 0.05), "inventory": step(shares * 1.5, 0.05),
            "payables": step(shares, 0.05), "deferred_revenue": step(shares * 0.5, 0.05),
            "current_assets": step(shares * 9, 0.05), "current_liabilities": step(shares * 5, 0.05),
            "dividends_paid": revenue * 0.02, "buybacks": revenue * 0.03, "stock_issued": revenue * 0.005,
            "debt_issued": revenue * 0.02, "debt_repaid": revenue * 0.015,
            "earnings_announcement": (np.arange(n_dates) % 63 == ((i * 7) % 63)).astype(float),
            "net_income_fiscal_period": period, "revenue_fiscal_period": period,
            "filing_tag_change": step(0.1, 0.2), "filing_restatement_share": step(0.05, 0.2),
            "filing_delay_change": rng.normal(0, 2, n_dates).round(), "filing_benford_deviation": step(0.01, 0.1),
            "sec_red_flags": (rng.random(n_dates) > 0.97).astype(float),
        }))
    panel = pd.concat(frames).set_index(["date", "ticker"]).sort_index()
    # short selling columns (FINRA): their own random stream, so the columns above are what they were before
    short_rng = np.random.default_rng(seed + 20011)
    shape = (n_dates, n_assets)
    off_exchange = panel["volume"].to_numpy().reshape(shape) * short_rng.uniform(0.25, 0.45, shape)
    known = (np.arange(n_dates) - 8) // 10                         # a report every 10 bars, public 8 bars later
    reports = short_rng.uniform(2e6, 3e7, n_assets) * np.exp(np.cumsum(short_rng.normal(0, 0.08, (n_dates // 10 + 1, n_assets)), axis=0))
    panel["short_total_volume"] = off_exchange.reshape(-1)
    panel["short_volume"] = (off_exchange * short_rng.uniform(0.2, 0.7, shape)).reshape(-1)
    panel["short_interest"] = np.where((known >= 0)[:, None], reports[np.clip(known, 0, None)], np.nan).reshape(-1)
    panel["short_interest_settlement"] = np.repeat(np.where(known >= 0, dates.to_numpy()[np.clip(known, 0, None) * 10], np.datetime64("NaT", "ns")), n_assets)
    # insiders and fund managers (SEC Forms 4 and 13F): one more stream
    own_rng = np.random.default_rng(seed + 30011)
    for name, chance, size in (("insider_buys", 0.01, 1e-5), ("insider_sales", 0.05, 3e-5), ("insider_silent_sellers", 0.01, 1.0),
                               ("insider_silent_buyers", 0.003, 1.0)):
        panel[name] = np.where(own_rng.random(shape) < chance, size, 0.0).reshape(-1)
    for name, centre, spread in (("fund_ownership", 0.05, 0.01), ("fund_ownership_usual", 0.05, 0.01), ("fund_conviction", 0.0, 0.5),
                                 ("ownership_breadth_change", 0.0, 0.01)):
        panel[name] = own_rng.normal(centre, spread, (quarter.max() + 1, n_assets))[quarter].reshape(-1)
    w6_rng = np.random.default_rng(seed + 40011)
    panel["sec_catalyst_8k"] = (w6_rng.random(shape) > 0.96).astype(float).reshape(-1)
    panel["sec_voluntary_8k_delta"] = w6_rng.integers(-3, 4, size=(quarter.max() + 1, n_assets))[quarter].astype(float).reshape(-1)
    ftd_known = (np.arange(n_dates) - 11) // 10
    ftd_rep = w6_rng.uniform(2e5, 4e6, n_assets)[None, :] * np.exp(w6_rng.normal(0.0, 0.4, shape))
    panel["ftd_shares"] = np.where((ftd_known >= 0)[:, None], ftd_rep, np.nan).reshape(-1)
    panel["ftd_settlement"] = np.repeat(
        np.where(ftd_known >= 0, dates.to_numpy()[np.clip(ftd_known, 0, None) * 10], np.datetime64("NaT", "ns")),
        n_assets,
    )
    n_q_emb = int(quarter.max()) + 1
    emb_q = np.zeros((n_q_emb, n_assets, 4), dtype=float)
    emb_q[0] = w6_rng.normal(0.0, 1.0, (n_assets, 4))
    for q_i in range(1, n_q_emb):
        emb_q[q_i] = 0.85 * emb_q[q_i - 1] + 0.52 * w6_rng.normal(0.0, 1.0, (n_assets, 4))
    for k_e in range(4):
        panel[f"asset_emb_{k_e + 1}"] = emb_q[quarter, :, k_e].reshape(-1)
    return panel


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return make_panel()


@pytest.fixture(scope="module")
def factors(panel) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return compute_equity_factors(panel, universe_col="in_universe")


def tiny(columns: dict, n_dates: int, tickers=("A",)) -> pd.DataFrame:
    """A panel from `{column: array of shape (n_dates,) or (n_dates, n_tickers)}`."""
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    index = pd.MultiIndex.from_product([dates, list(tickers)], names=["date", "ticker"])
    data = {}
    for name, values in columns.items():
        values = np.asarray(values)
        if values.ndim == 1:
            values = np.repeat(values[:, None], len(tickers), axis=1)
        data[name] = values.reshape(-1)
    return pd.DataFrame(data, index=index)


def wide(panel: pd.DataFrame, values: np.ndarray) -> pd.DataFrame:
    view = PanelView(panel)
    return view.frame(values)


# ------------------------------------------------------------------------------------------------ the catalogue
def test_catalogue_is_complete_and_consistent():
    table = equity_factor_table()
    assert len(table) == len(EQUITY_FACTORS) >= 55
    assert set(table["origin"]) == {"style", "published", "new"}
    assert set(table["sign"]) == {-1, 1}
    assert set(table["speed"]) <= set(HOLDING_BARS)
    assert (table["description"].str.len() > 20).all()
    assert (table["reference"].str.len() > 3).all()
    assert (table.loc[table["origin"] == "new", "reference"].str.startswith("factorlab")).all()
    assert (table["holding_bars"] == table["speed"].map(HOLDING_BARS)).all()
    # the published sign of a few well-known factors
    for name, sign in {"asset_growth": -1, "accruals": -1, "gross_profitability": 1, "momentum": 1, "size": -1,
                       "net_stock_issuance": -1, "industry_relative_reversal": -1, "left_tail": 1}.items():
        assert EQUITY_FACTORS[name].sign == sign


def test_every_factor_runs_without_warnings_and_has_values(panel, factors):
    assert list(factors.columns) == list(EQUITY_FACTORS)
    assert factors.index.equals(panel.index)
    coverage = factors.notna().mean()
    assert (coverage > 0.2).all(), coverage[coverage <= 0.2]
    assert np.isfinite(factors.to_numpy()[factors.notna().to_numpy()]).all()
    spread = factors.groupby(level=0).std().mean()
    assert (spread > 0).all(), spread[~(spread > 0)]


@pytest.mark.parametrize("name", list(EQUITY_FACTORS))
def test_no_factor_uses_future_data(name):
    base = make_panel(n_dates=640, n_assets=24, seed=3)
    dates = base.index.get_level_values(0).unique()
    cutoff = dates[540]
    changed = base.copy()
    after = changed.index.get_level_values(0) > cutoff
    rng = np.random.default_rng(11)
    numeric = [c for c in changed.columns if c not in ("industry", "in_universe", "net_income_fiscal_period", "revenue_fiscal_period", "short_interest_settlement", "fund_holdings_period", "ftd_settlement")]
    changed.loc[after, numeric] = changed.loc[after, numeric].to_numpy() * rng.uniform(0.5, 1.5, size=(int(after.sum()), len(numeric)))
    changed.loc[after, "earnings_announcement"] = (rng.random(int(after.sum())) > 0.9).astype(float)
    changed.loc[after, "sec_catalyst_8k"] = (rng.random(int(after.sum())) > 0.9).astype(float)
    changed.loc[after, "industry"] = "I0"
    changed.loc[after, "in_universe"] = rng.random(int(after.sum())) > 0.3
    a = compute_equity_factors(base, [name], universe_col="in_universe")[name]
    b = compute_equity_factors(changed, [name], universe_col="in_universe")[name]
    past = a.index.get_level_values(0) <= cutoff
    assert a[past].notna().any()
    assert np.allclose(a[past].to_numpy(), b[past].to_numpy(), equal_nan=True, rtol=1e-9, atol=1e-12)


def test_available_factors_follow_the_columns(panel):
    prices_only = panel[["open", "high", "low", "close", "volume"]]
    names = available_equity_factors(prices_only)
    assert "momentum" in names and "intraday_momentum" in names and "abnormal_volume" in names
    assert "gross_profitability" not in names and "industry_momentum" not in names and "size" not in names
    out = compute_equity_factors(prices_only)
    assert list(out.columns) == names
    with pytest.raises(ValueError, match="needs column"):
        compute_equity_factors(prices_only, ["gross_profitability"])
    with pytest.raises(ValueError, match="Unknown equity factor"):
        compute_equity_factors(prices_only, ["no_such_factor"])


def test_orientation_and_universe_mask(panel):
    names = ["asset_growth", "gross_profitability"]
    raw = compute_equity_factors(panel, names)
    oriented = compute_equity_factors(panel, names, oriented=True)
    assert np.allclose(oriented["asset_growth"], -raw["asset_growth"], equal_nan=True)
    assert np.allclose(oriented["gross_profitability"], raw["gross_profitability"], equal_nan=True)
    masked = panel.copy()
    out_rows = masked.index.get_level_values(1) == "S000"
    masked.loc[out_rows, "in_universe"] = False
    values = compute_equity_factors(masked, ["gross_profitability"], universe_col="in_universe")["gross_profitability"]
    assert values[out_rows].isna().all() and values[~out_rows].notna().all()
    kept = compute_equity_factors(masked, ["gross_profitability"], universe_col="in_universe", in_universe_only=False)
    assert kept["gross_profitability"][out_rows].notna().all()


def test_factor_class_follows_the_library_contract(panel):
    step = EquityCharacteristic("cash_operating_profitability", universe_col="in_universe")
    assert step.category == "profitability" and step.is_stateful is False
    with pytest.raises(RuntimeError):
        step.transform(panel)
    out = step.fit_transform(panel)
    assert "cash_operating_profitability" in out.columns and out.shape[1] == panel.shape[1] + 1
    assert "cash_operating_profitability" not in panel.columns
    flipped = EquityCharacteristic("asset_growth", output_col="low_growth", oriented=True).fit_transform(panel)
    plain = EquityCharacteristic("asset_growth").fit_transform(panel)
    assert np.allclose(flipped["low_growth"], -plain["asset_growth"], equal_nan=True)
    custom = EquityCharacteristic("momentum", window=126, skip=5).fit_transform(panel)["momentum"]
    assert not np.allclose(custom.to_numpy(), EquityCharacteristic("momentum").fit_transform(panel)["momentum"].to_numpy(), equal_nan=True)
    with pytest.raises(ValueError, match="Unknown equity factor"):
        EquityCharacteristic("nope")
    with pytest.raises(ValueError, match="Missing required columns"):
        EquityCharacteristic("gross_profitability").fit(panel[["close"]])
    meta = EquityCharacteristic.get_factor_metadata()
    assert meta.loc["gross_profitability", "reference"] == "Novy-Marx (2013)"


# ------------------------------------------------------------------------------------------------ array helpers
def test_window_helpers_match_pandas():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(60, 3))
    a[rng.random(a.shape) < 0.1] = np.nan
    frame = pd.DataFrame(a)
    total, count = window_sum(a, 10, 3)
    expected = frame.shift(3).rolling(7, min_periods=1).sum()
    assert np.allclose(np.where(count > 0, total, np.nan)[9:], expected.to_numpy()[9:], equal_nan=True)
    assert np.allclose(rolling_mean(a, 8, min_periods=4), frame.rolling(8, min_periods=4).mean().to_numpy(), equal_nan=True)
    assert np.allclose(rolling_std(a, 8, min_periods=4), frame.rolling(8, min_periods=4).std().to_numpy(), equal_nan=True)
    assert np.allclose(rolling_mean(a, 8, min_periods=4, skip=2), frame.shift(2).rolling(8, min_periods=4).mean().to_numpy(), equal_nan=True)
    assert np.allclose(lagged(a, 5)[5:], a[:-5], equal_nan=True) and np.isnan(lagged(a, 5)[:5]).all()
    ranks = cs_rank(np.array([[1.0, 5.0, 3.0, np.nan], [2.0, 2.0, 2.0, 2.0]]))
    assert np.allclose(ranks[0], [-1 / 3, 1 / 3, 0.0, np.nan], equal_nan=True) and np.allclose(ranks[1], 0.0)


def test_panel_view_handles_missing_rows_and_weights():
    panel = tiny({"close": np.array([[10.0, 20.0], [11.0, 20.0], [12.1, 22.0], [12.1, 22.0]]),
                  "mkt_cap": np.array([[1.0, 3.0], [1.0, 3.0], [1.0, 3.0], [1.0, 3.0]])}, 4, ("A", "B"))
    panel = panel.drop(index=(panel.index.get_level_values(0).unique()[2], "A"))  # A has no bar on day 2
    view = PanelView(panel.sample(frac=1.0, random_state=0))                      # row order must not matter
    assert view.shape == (4, 2)
    assert np.allclose(view.ret[:, 0], [np.nan, 0.1, np.nan, np.nan], equal_nan=True)
    assert np.allclose(view.ret[:, 1], [np.nan, 0.0, 0.1, 0.0], equal_nan=True)
    assert np.isclose(view.market[1], (0.1 * 1 + 0.0 * 3) / 4) and np.isclose(view.market[2], 0.1)
    back = view.long(view.ret)
    assert back.index.equals(view.panel.index)
    with pytest.raises(ValueError, match="duplicate"):
        PanelView(pd.concat([panel, panel.iloc[:1]]))


# ------------------------------------------------------------------------------------------------ closed forms
def test_price_factors_match_their_definitions():
    rng = np.random.default_rng(2)
    n = 400
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, 3)), axis=0))
    opening = np.vstack([close[:1], close[:-1]]) * np.exp(rng.normal(0, 0.004, (n, 3)))
    volume = rng.lognormal(10, 0.3, (n, 3))
    panel = tiny({"close": close, "open": opening, "dollar_volume": volume * close, "mkt_cap": close * 1e6}, n, ("A", "B", "C"))
    view = PanelView(panel)
    t = 390
    assert np.allclose(price.momentum(view)[t], np.log(close[t - 21] / close[t - 252]))
    assert np.allclose(price.intermediate_momentum(view)[t], np.log(close[t - 126] / close[t - 252]))
    assert np.allclose(price.short_term_reversal(view)[t], np.log(close[t] / close[t - 21]))
    day = np.log(close / opening)
    night = np.log(opening[1:] / close[:-1])
    assert np.allclose(price.intraday_momentum(view)[t], day[t - 251:t - 20].sum(axis=0))
    assert np.allclose(price.overnight_momentum(view)[t], night[t - 252:t - 21].sum(axis=0))
    assert np.allclose(price.intraday_momentum(view)[t] + price.overnight_momentum(view)[t], price.momentum(view)[t])
    dv = volume * close
    assert np.allclose(price.abnormal_volume(view)[t], np.log(dv[t - 4:t + 1].mean(axis=0) / dv[t - 67:t - 4].mean(axis=0)))
    assert np.allclose(price.volume_variability(view)[t], dv[t - 251:t + 1].std(axis=0, ddof=1) / dv[t - 251:t + 1].mean(axis=0))
    assert np.allclose(price.size(view)[t], np.log(close[t] * 1e6))
    r = close[1:] / close[:-1] - 1
    assert np.allclose(price.left_tail(view)[t], np.quantile(r[t - 252:t], 0.05, axis=0))
    flags = ((night > 0) & (day[1:] < 0)).astype(float)
    assert np.allclose(price.tug_of_war(view)[t], flags[t - 21:t].mean(axis=0) - flags[t - 273:t - 21].mean(axis=0))
    # volume-weighted momentum: zero when every day trades the same value
    flat = tiny({"close": close, "dollar_volume": np.full((n, 3), 5.0)}, n, ("A", "B", "C"))
    assert np.allclose(price.volume_weighted_momentum(PanelView(flat))[t], 0.0, atol=1e-12)
    lr = np.log(close[1:] / close[:-1])[t - 252:t - 21]
    w = dv[t - 251:t - 20]
    assert np.allclose(price.volume_weighted_momentum(view)[t], (lr * w).sum(axis=0) / w.mean(axis=0) - lr.sum(axis=0))


def test_market_model_and_residual_momentum():
    rng = np.random.default_rng(4)
    n, k = 700, 30
    market = rng.normal(0, 0.01, n)
    beta = np.linspace(0.5, 1.5, k)
    drift = np.zeros(k)
    drift[0], drift[1] = 0.001, -0.001
    r = beta * market[:, None] + rng.normal(0, 0.004, (n, k)) + drift
    close = 100 * np.cumprod(1 + r, axis=0)
    panel = tiny({"close": close, "mkt_cap": np.ones((n, k))}, n, [f"A{i:02d}" for i in range(k)])
    view = PanelView(panel)
    estimated = price.market_beta(view)[-1]
    assert np.corrcoef(estimated, beta)[0, 1] > 0.98
    assert np.allclose(price.idiosyncratic_volatility(view)[-1], 0.004, rtol=0.25)
    resid = price.residual_momentum(view)[-1]
    assert resid[0] == np.nanmax(resid) and resid[1] == np.nanmin(resid)
    corr = price.market_correlation(view)[-1]
    assert np.all((corr > 0) & (corr < 1)) and corr[-1] > corr[0]


def test_industry_factors():
    n = 60
    rng = np.random.default_rng(5)
    r = rng.normal(0, 0.01, (n, 4))
    close = 100 * np.cumprod(1 + r, axis=0)
    panel = tiny({"close": close, "mkt_cap": np.tile([1.0, 3.0, 2.0, 2.0], (n, 1))}, n, ("A", "B", "C", "D"))
    panel["industry"] = np.tile(["x", "x", "y", "y"], n)
    view = PanelView(panel)
    t = 50
    industry_x = (r[:, 0] * 1 + r[:, 1] * 3) / 4
    assert np.allclose(price.industry_momentum(view, window=21)[t, :2], np.log1p(industry_x[t - 20:t + 1]).sum())
    own = np.log(close[t] / close[t - 21])
    relative = price.industry_relative_return(view)[t]
    assert np.allclose(relative[:2], own[:2] - own[:2].mean()) and np.allclose(relative[2:], own[2:] - own[2:].mean())
    assert np.isclose(relative[:2].sum(), 0.0, atol=1e-12)


def test_seasonality_and_capital_gains_overhang():
    n = 252 * 3 + 30
    close = np.full(n, 100.0)
    for year in (2, 1):                                   # the stock rises 5% over the same 21 bars each year
        lo = n - 1 - 252 * year
        close[lo + 1:lo + 22] = close[lo] * np.linspace(1.0, 1.05, 22)[1:]
        close[lo + 22:] = close[lo + 21]
    view = PanelView(tiny({"close": close}, n))
    assert np.isclose(price.seasonality(view, years=2)[-1, 0], np.log(1.05), atol=1e-9)
    assert np.isclose(price.seasonality(view, years=3)[-1, 0], 2 * np.log(1.05) / 3, atol=1e-9)      # flat in the third year
    assert np.isnan(price.seasonality(view, years=2)[400, 0])                                        # one year of history
    # reference price: with 10% of the shares trading daily the cost basis follows the price with a lag
    m = 300
    path = np.r_[np.full(200, 50.0), np.full(100, 60.0)]
    cgo = tiny({"close": path, "dollar_volume": path * 10.0, "mkt_cap": path * 100.0}, m)
    out = price.capital_gains_overhang(PanelView(cgo), min_updates=50)[:, 0]
    assert np.isclose(out[199], 0.0)
    expected = (60.0 - (60.0 - 10.0 * 0.9 ** np.arange(1, 101))) / 60.0
    assert np.allclose(out[200:], expected)


def test_peer_factors_find_the_right_peers():
    rng = np.random.default_rng(6)
    n, per = 320, 12
    common = rng.normal(0, 0.012, (n, 2))
    r = np.hstack([common[:, [0]] + rng.normal(0, 0.004, (n, per)), common[:, [1]] + rng.normal(0, 0.004, (n, per))])
    r[-5:, 0] = -0.02                                      # one stock of the first group falls behind its peers
    close = 100 * np.cumprod(1 + r, axis=0)
    names = [f"A{i:02d}" for i in range(2 * per)]
    panel = tiny({"close": close, "mkt_cap": np.ones((n, 2 * per))}, n, names)
    panel["industry"] = "one"
    view = PanelView(panel)
    gap = price.pairs_return_divergence(view, n_peers=5, window=252, step=21, horizon=5)[-1]
    assert gap[0] == np.nanmax(gap) and gap[0] > 0.05
    lead = price.residual_peer_lead(view, n_peers=5, window=252, step=21, horizon=5)[-1]
    assert lead[0] == np.nanmax(lead)
    similar = np.r_[np.zeros(per), np.ones(per)]
    chars = [np.tile(similar, (n, 1))]
    out = price.similar_stock_momentum(view, n_peers=5, horizon=21, characteristics=chars)[-1]
    recent = close[-1] / close[-22] - 1
    assert np.corrcoef(out[:per], recent[:per])[0, 1] < 0.9          # the stock's own return is not in its basket
    assert abs(out[:per].mean() - recent[:per].mean()) < abs(out[:per].mean() - recent[per:].mean())


def test_fundamental_factors_match_their_definitions():
    n = 600
    step_up = np.r_[np.full(300, 100.0), np.full(300, 120.0)]
    cols = {
        "close": np.full(n, 10.0), "mkt_cap": np.r_[np.full(300, 1000.0), np.full(300, 1100.0)],
        "total_assets": step_up, "revenue": np.full(n, 80.0), "cost_of_revenue": np.full(n, 50.0),
        "sga_expense": np.full(n, 10.0), "rd_expense": np.full(n, 5.0), "net_income": np.full(n, 8.0),
        "operating_cash_flow": np.full(n, 12.0), "book_equity": np.full(n, 40.0), "capex": np.full(n, 4.0),
        "operating_income": np.full(n, 15.0), "depreciation": np.full(n, 5.0), "cash": np.full(n, 10.0),
        "long_term_debt": np.full(n, 30.0), "short_term_debt": np.full(n, 5.0), "goodwill": np.full(n, 6.0),
        "receivables": np.r_[np.full(300, 10.0), np.full(300, 14.0)], "inventory": np.full(n, 7.0),
        "payables": np.r_[np.full(300, 5.0), np.full(300, 6.0)], "dividends_paid": np.full(n, 3.0),
        "buybacks": np.full(n, 5.0), "stock_issued": np.full(n, 1.0), "debt_issued": np.full(n, 4.0),
        "debt_repaid": np.full(n, 2.0),
    }
    view = PanelView(tiny(cols, n))
    t = 400                                               # 100 bars after the step: a year ago is before it
    f = fundamental
    assert np.isclose(f.gross_profitability(view)[t, 0], 30.0 / 120.0)
    # operating income 15 + depreciation 5 + research 5
    assert np.isclose(f.operating_profitability(view)[t, 0], 25.0 / 120.0)
    assert np.isclose(f.cash_operating_profitability(view)[t, 0], (25.0 - 4.0 + 1.0) / 120.0)
    assert np.isclose(f.cash_operating_profitability(view)[590, 0], 25.0 / 120.0)        # no change over the last year
    assert np.isclose(f.return_on_equity(view)[t, 0], 0.2)
    assert np.isclose(f.asset_growth(view)[t, 0], 0.2) and np.isclose(f.asset_growth(view)[590, 0], 0.0)
    assert np.isnan(f.asset_growth(view)[100, 0])
    assert np.isclose(f.net_stock_issuance(view)[t, 0], np.log(1.1))
    assert np.isclose(f.net_payout_yield(view)[t, 0], (3.0 + 5.0 - 1.0) / 1100.0)
    assert np.isclose(f.net_external_financing(view)[t, 0], (1.0 - 5.0 - 3.0 + 4.0 - 2.0) / 120.0)
    assert np.isclose(f.accruals(view)[t, 0], (8.0 - 12.0) / 120.0)
    assert np.isclose(f.net_operating_assets(view)[t, 0], (35.0 + 40.0 - 10.0) / 100.0)
    assert np.isclose(f.cash_flow_yield(view)[t, 0], 12.0 / 1100.0)
    assert np.isclose(f.free_cash_flow_yield(view)[t, 0], 8.0 / 1100.0)
    assert np.isclose(f.sales_to_price(view)[t, 0], 80.0 / 1100.0)
    assert np.isclose(f.ebitda_to_ev(view)[t, 0], 20.0 / (1100.0 + 35.0 - 10.0))
    assert np.isclose(f.rd_to_market(view)[t, 0], 5.0 / 1100.0)
    assert np.isclose(f.operating_leverage(view)[t, 0], 60.0 / 120.0)
    assert np.isclose(f.profit_growth(view)[t, 0], 0.0)
    assert np.isclose(f.book_to_price(view)[t, 0], 40.0 / 1100.0) and np.isclose(f.earnings_yield(view)[t, 0], 8.0 / 1100.0)
    # intangible capital starts at spending / (growth + depreciation) = 15 / 0.3 = 50, its steady state
    assert np.isclose(f.intangible_value(view)[0, 0], (40.0 - 6.0 + 50.0) / 1000.0)
    # after one year the stock is 0.8 x 50 + 15 = 55, as in the yearly recursion of the paper
    assert np.isclose(f.intangible_value(view)[252, 0], (40.0 - 6.0 + 55.0) / 1000.0)
    assert np.isclose(f.intangible_value(view)[504, 0], (40.0 - 6.0 + 0.8 * 55.0 + 15.0) / 1100.0)
    # Piotroski: roa>0, cfo>0, cfo>ni, no issuance fails (shares grew 10%), leverage fell (30/120 < 30/100) ...
    score = f.piotroski_f(view)[t, 0]
    assert score == 1 + 1 + 0 + 1 + 1 + 0 + 0 + 0 + 0
    assert np.isnan(f.piotroski_f(view)[100, 0])


def test_profitability_handles_uneven_cost_lines_and_financial_companies():
    n = 5
    base = {"close": np.full(n, 10.0), "mkt_cap": np.full(n, 1000.0), "total_assets": np.full(n, 200.0),
            "revenue": np.full(n, 100.0)}
    one = lambda **extra: PanelView(tiny({**base, **{k: np.full(n, v) for k, v in extra.items()}}, n))
    f = fundamental
    # no operating income reported: line by line, revenue - cost - selling
    by_line = one(cost_of_revenue=60.0, sga_expense=15.0)
    assert np.isclose(f.operating_profitability(by_line)[-1, 0], 25.0 / 200.0)
    assert np.isclose(f.operating_leverage(by_line)[-1, 0], 75.0 / 200.0)
    # a health insurer tags the cost of its products (10) but not its medical claims: the gross profit of 90
    # cannot be squared with an operating income of 6, so it is dropped; the operating profit uses what is reported
    insurer = one(cost_of_revenue=10.0, sga_expense=12.0, operating_income=6.0, depreciation=1.0)
    assert np.isnan(f.gross_profitability(insurer)[-1, 0])
    assert np.isclose(f.operating_profitability(insurer)[-1, 0], 7.0 / 200.0)
    assert np.isclose(f.operating_leverage(insurer)[-1, 0], (100.0 - 7.0) / 200.0)
    # a retailer with large untagged fulfilment costs keeps its gross profit: 30 of 100 unexplained is not half
    retailer = one(cost_of_revenue=50.0, operating_income=11.0, depreciation=9.0)
    assert np.isclose(f.gross_profitability(retailer)[-1, 0], 50.0 / 200.0)
    # banks and insurers by SIC code, or by a Fama-French style label when there is no code
    for extra in ({"sic": 6021.0}, {"sic": 6324.0}):
        bank = one(cost_of_revenue=60.0, sga_expense=15.0, operating_income=20.0, **extra)
        assert bank.financial.all()
        for function in (f.gross_profitability, f.operating_profitability, f.cash_operating_profitability, f.operating_leverage):
            assert np.isnan(function(bank)).all()
    maker = one(cost_of_revenue=60.0, sga_expense=15.0, sic=3571.0)
    assert not maker.financial.any() and np.isfinite(f.gross_profitability(maker)[-1, 0])
    labelled = tiny({**base, "cost_of_revenue": np.full(n, 60.0)}, n, tickers=("BANK", "SHOP"))
    labelled["industry"] = np.tile(["Money", "Shops"], n)
    view = PanelView(labelled)
    assert view.financial[:, 0].all() and not view.financial[:, 1].any()
    assert np.isnan(f.gross_profitability(view)[:, 0]).all() and np.isfinite(f.gross_profitability(view)[:, 1]).all()
    assert not PanelView(tiny(base, n)).financial.any()                    # no code, no label: nobody is left out


def test_negative_denominators_give_missing_values():
    n = 300
    view = PanelView(tiny({"close": np.full(n, 10.0), "mkt_cap": np.full(n, 100.0), "net_income": np.full(n, 5.0),
                           "book_equity": np.full(n, -20.0), "total_assets": np.full(n, 0.0), "revenue": np.full(n, 50.0)}, n))
    assert np.isnan(fundamental.return_on_equity(view)).all()
    assert np.isnan(fundamental.gross_profitability(view)).all()
    assert np.isclose(fundamental.book_to_price(view)[-1, 0], -0.2)


def test_earnings_surprise_is_the_standardized_seasonal_change():
    quarters, bars = 12, 63
    n = quarters * bars
    changes = np.array([1.0, -2.0, 3.0, 0.5, 1.5, -1.0, 2.0, 4.0, -3.0, 0.0, 6.0])
    level = np.r_[100.0, 100.0 + np.cumsum(changes)]
    value = np.repeat(level, bars)
    ends = pd.date_range("2019-12-31", periods=quarters, freq="QE")
    period = np.repeat(ends.to_numpy(), bars)
    panel = tiny({"close": np.full(n, 10.0), "net_income": value, "revenue": value}, n)
    panel["net_income_fiscal_period"] = period
    panel["revenue_fiscal_period"] = period
    view = PanelView(panel)
    out = fundamental.earnings_surprise(view)[:, 0]
    assert np.isnan(out[: 5 * bars]).all()                     # needs four earlier surprises
    k = 10                                                     # the change that arrives with the 11th quarter
    row = (k + 1) * bars
    assert np.isclose(out[row], changes[k] / changes[k - 8:k].std(ddof=1))
    assert np.isnan(out[row - 1]) or not np.isclose(out[row - 1], out[row])
    assert np.isclose(out[row + 62], out[row])                 # carried until the next quarter arrives
    short = fundamental.earnings_surprise(view, max_age=20)[:, 0]
    assert np.isclose(short[row + 19], out[row]) and np.isnan(short[row + 20])
    assert np.allclose(fundamental.revenue_surprise(view)[:, 0], out, equal_nan=True)
    # a gap of two quarters between consecutive periods is not a seasonal change
    broken = panel.copy()
    late = np.arange(n) >= 6 * bars
    broken.loc[late, "net_income_fiscal_period"] = broken.loc[late, "net_income_fiscal_period"] + pd.Timedelta(days=95)
    gap = fundamental.earnings_surprise(PanelView(broken))[:, 0]
    assert np.isnan(gap[6 * bars:7 * bars]).all()


# ------------------------------------------------------------------------------------------------ events
def test_announcement_flags_respect_the_clock():
    sessions = pd.bdate_range("2024-01-01", "2024-03-29")
    filings = pd.DataFrame({
        "form": ["8-K", "8-K", "8-K", "8-K", "10-Q", "8-K"],
        "items": ["2.02,9.01", "2.02", "2.02", "5.02", "", "7.01,2.02"],
        "filed": pd.to_datetime(["2024-01-25", "2024-02-01", "2024-02-10", "2024-02-20", "2024-02-21", "2024-03-05"]),
        "accepted": pd.to_datetime(["2024-01-25 16:30:00", "2024-02-01 07:00:00", "2024-02-10 10:00:00", "2024-02-20 08:00:00",
                                    "2024-02-21 08:00:00", None]),
    })
    flags = earnings_announcement_flags(filings, sessions)
    hits = list(flags.index[flags > 0])
    assert hits == [pd.Timestamp("2024-01-26"),            # accepted after the close: next session
                    pd.Timestamp("2024-02-01"),            # before the open: same day
                    pd.Timestamp("2024-02-12"),            # a Saturday: the following Monday
                    pd.Timestamp("2024-03-06")]            # no time known: treated as after the close
    assert earnings_announcement_flags(filings.iloc[:0], sessions).sum() == 0


def test_event_factors_place_values_on_the_right_days():
    n = 600
    rng = np.random.default_rng(7)
    r = rng.normal(0, 0.01, (n, 3))
    r[300, 0], r[301, 0], r[299, 0] = 0.05, 0.02, 0.01
    close = 100 * np.cumprod(1 + r, axis=0)
    opening = np.vstack([close[:1], close[:-1]])
    opening[300, 0] = close[299, 0] * 1.03                  # 3% gap, the rest during the day
    flag = np.zeros((n, 3))
    flag[300, 0] = flag[40, 0] = 1.0
    dividends = np.zeros((n, 3))
    dividends[100, 1] = dividends[400, 1] = 0.5
    panel = tiny({"close": close, "open": opening, "mkt_cap": np.ones((n, 3)), "earnings_announcement": flag,
                  "dividends": dividends}, n, ("A", "B", "C"))
    view = PanelView(panel)
    market = r.mean(axis=1)
    car = events.earnings_announcement_return(view)[:, 0]
    assert np.isnan(car[300]) or not np.isclose(car[300], (r[299:302, 0] - market[299:302]).sum())
    assert np.isclose(car[301], (r[299:302, 0] - market[299:302]).sum()) and np.isclose(car[301 + 62], car[301])
    assert np.isnan(car[301 + 63])
    gap = events.earnings_reaction_gap(view)[:, 0]
    day = events.earnings_reaction_intraday(view)[:, 0]
    market_gap = (opening[300] / close[299] - 1).mean()
    market_day = (close[300] / opening[300] - 1).mean()
    assert np.isclose(gap[300], 0.03 - market_gap) and np.isclose(day[300], 1.05 / 1.03 - 1 - market_day)
    assert np.isnan(events.earnings_reaction_intraday(view)[:, 1]).all()
    premium = events.earnings_announcement_premium(view)[:, 0]
    on = np.flatnonzero(premium == 1.0)
    assert on.min() == 40 + 252 - 5 and on.max() == 300 + 252 + 4 and set(on) == set(range(287, 297)) | set(range(547, 557))
    assert np.isnan(premium[:292 - 40]).all()
    month = events.dividend_month(view)[:, 1]
    on = np.flatnonzero(month == 1.0)
    # due a year after the first payment and a quarter after the second; the stock's first year is missing
    assert set(on) == set(range(100 + 252 - 21, 100 + 252)) | set(range(400 + 63 - 21, 400 + 63))
    assert np.isnan(month[:252]).all() and (events.dividend_month(view)[252:, 2] == 0).all()


# ------------------------------------------------------------------------------------------------ filings
def _report(accession, form, filed, end, tags, values=None, start=None):
    rows = []
    for i, tag in enumerate(tags):
        value = float(values[i]) if values is not None else float(100 + i)
        rows.append({"key": f"us-gaap:{tag}", "unit": "USD", "start": start, "end": end, "val": value, "accn": accession,
                     "form": form, "filed": filed})
    return rows


def test_filing_structure_measures_the_change_between_reports():
    base_tags = [f"T{i}" for i in range(40)]
    rows = _report("a1", "10-K", "2021-02-20", "2020-12-31", base_tags)
    rows += _report("a2", "10-K", "2022-02-25", "2021-12-31", base_tags[:30] + [f"N{i}" for i in range(10)])
    rows += _report("a3", "10-K", "2023-02-20", "2022-12-31", base_tags[:30] + [f"N{i}" for i in range(10)])
    rows += _report("q1", "10-Q", "2022-05-01", "2022-03-31", base_tags)
    rows += _report("x1", "8-K", "2022-06-01", "2022-03-31", base_tags)
    out = filing_structure(pd.DataFrame(rows), min_amounts=10).set_index("accession")
    assert list(out.index) == ["a1", "a2", "q1", "a3"]
    assert np.isnan(out.loc["a1", "tag_change"]) and np.isnan(out.loc["q1", "tag_change"])
    assert np.isclose(out.loc["a2", "tag_change"], 1 - 30 / 50) and np.isclose(out.loc["a3", "tag_change"], 0.0)
    assert out.loc["a2", "filing_delay_change"] == (56 - 51) and out.loc["a3", "filing_delay_change"] == (51 - 56)
    assert out.loc["a2", "n_tags"] == 40

    # restatements: the second report repeats ten earlier figures and changes three of them
    first = _report("r1", "10-K", "2021-02-20", "2020-12-31", base_tags[:10], values=np.arange(10) + 50.0)
    again = np.arange(10) + 50.0
    again[:3] *= 1.2
    second = _report("r2", "10-K", "2022-02-20", "2020-12-31", base_tags[:10], values=again)
    restated = filing_structure(pd.DataFrame(first + second), min_tags=5, min_amounts=10).set_index("accession")
    assert np.isnan(restated.loc["r1", "restatement_share"]) and np.isclose(restated.loc["r2", "restatement_share"], 0.3)

    # Benford: amounts spread evenly in logs follow the law, amounts that all start with 9 do not
    rng = np.random.default_rng(8)
    natural = 10 ** rng.uniform(3, 9, 400)
    nines = 9 * 10 ** rng.integers(3, 9, 400).astype(float)
    tags = [f"B{i}" for i in range(400)]
    table = pd.DataFrame(_report("b1", "10-K", "2021-02-20", "2020-12-31", tags, natural)
                         + _report("b2", "10-K", "2022-02-20", "2021-12-31", tags, nines))
    benford = filing_structure(table).set_index("accession")["benford_deviation"]
    assert benford["b1"] < 0.02 < 0.15 < benford["b2"]
    assert filing_structure(pd.DataFrame(rows).iloc[:0]).empty


def test_red_flags_and_point_in_time_placement():
    filings = pd.DataFrame({
        "form": ["8-K", "8-K", "NT 10-K", "8-K", "10-K"],
        "items": ["2.02,9.01", "2.05", "", "5.02,4.01", ""],
        "filed": pd.to_datetime(["2024-01-10", "2024-01-16", "2024-02-01", "2024-03-01", "2024-03-05"]),
        "accepted": pd.to_datetime(["2024-01-10 08:00", "2024-01-16 17:10", "2024-02-01 09:00", "2024-03-01 12:00", "2024-03-05 09:00"]),
    })
    flags = red_flag_filings(filings)
    assert list(flags["form"]) == ["8-K", "NT 10-K", "8-K"]
    assert list(flags["available"]) == [pd.Timestamp("2024-01-17"), pd.Timestamp("2024-02-01"), pd.Timestamp("2024-03-01")]
    sessions = pd.bdate_range("2024-01-01", "2024-04-30")
    count = as_of_filing(flags, sessions, date_col="available", lag=0, count_window=20)["count"]
    assert count[pd.Timestamp("2024-01-16")] == 0 and count[pd.Timestamp("2024-01-17")] == 1
    assert count[pd.Timestamp("2024-02-01")] == 2                       # both within 20 sessions
    assert count[pd.Timestamp("2024-02-14")] == 1 and count[pd.Timestamp("2024-04-30")] == 0

    reports = pd.DataFrame({"filed": pd.to_datetime(["2024-01-15", "2024-03-15"]), "tag_change": [0.1, 0.3],
                            "restatement_share": [np.nan, 0.2]})
    daily = as_of_filing(reports, sessions, columns=["tag_change", "restatement_share"], max_age_days=30)
    assert np.isnan(daily.loc["2024-01-15", "tag_change"]) and daily.loc["2024-01-16", "tag_change"] == 0.1
    assert daily.loc["2024-02-14", "tag_change"] == 0.1 and np.isnan(daily.loc["2024-02-15", "tag_change"])
    assert daily.loc["2024-03-18", "tag_change"] == 0.3 and daily.loc["2024-03-18", "restatement_share"] == 0.2
    assert np.isnan(daily.loc["2024-03-15", "restatement_share"])
    assert as_of_filing(reports.iloc[:0], sessions, columns=["tag_change"]).isna().all().all()


def test_fiscal_period_end_ignores_the_cover_page_dates():
    # the cover page of a report carries dates after the fiscal period (the day the shares were counted):
    # the delay to the filing is measured from where the flows end
    tags = [f"T{i}" for i in range(40)]
    rows = _report("a1", "10-K", "2021-02-20", "2020-12-31", tags) + _report("a2", "10-K", "2022-02-25", "2021-12-31", tags)
    for row in rows:
        row["start"] = pd.Timestamp(row["end"]) - pd.Timedelta(days=364)
    rows.append({"key": "dei:EntityCommonStockSharesOutstanding", "unit": "shares", "start": pd.NaT, "end": "2022-02-18",
                 "val": 1e9, "accn": "a2", "form": "10-K", "filed": "2022-02-25"})
    out = filing_structure(pd.DataFrame(rows), min_amounts=10).set_index("accession")
    assert out.loc["a2", "period_end"] == pd.Timestamp("2021-12-31")
    assert out.loc["a2", "filing_delay_change"] == (56 - 51)


class _FakeEdgar:
    """Stands in for `EdgarClient`: two companies with filings, one the SEC does not know."""

    def __init__(self) -> None:
        self.asked = []

    def filings(self, cik, start=None):
        from factorlab.data.sources._http import DataNotFoundError

        self.asked.append(("filings", cik, start))
        if cik == "missing":
            raise DataNotFoundError("nothing")
        if cik == "old":                    # the predecessor of "new": one earnings release of its own
            return pd.DataFrame({"accession": ["o1"], "form": ["8-K"], "items": ["2.02"],
                                 "filed": pd.to_datetime(["2024-01-09"]), "accepted": pd.to_datetime(["2024-01-09 07:00"])})
        return pd.DataFrame({
            "accession": ["n1", "n2", "n3", "n4"], "form": ["8-K", "8-K", "NT 10-Q", "10-K"],
            "items": ["2.02,9.01", "4.02", "", ""],
            "filed": pd.to_datetime(["2024-01-17", "2024-01-22", "2024-01-25", "2024-01-30"]),
            "accepted": pd.to_datetime(["2024-01-17 16:30", "2024-01-22 10:00", "2024-01-25 18:00", "2024-01-30 08:00"]),
        })

    def company_facts(self, cik):
        from factorlab.data.sources._http import DataNotFoundError

        self.asked.append(("facts", cik, None))
        if cik != "new":
            raise DataNotFoundError("no XBRL")
        tags = [f"T{i}" for i in range(40)]
        return pd.DataFrame(_report("k1", "10-K", "2023-01-28", "2022-12-31", tags)
                            + _report("k2", "10-K", "2024-01-30", "2023-12-31", tags[:30] + [f"N{i}" for i in range(10)]))


def test_sec_filing_panel_builds_the_columns_point_in_time():
    from factorlab.factors.library.equity import SEC_PANEL_COLUMNS, sec_filing_panel

    sessions = pd.bdate_range("2024-01-02", "2024-02-09")
    client, seen = _FakeEdgar(), []
    out = sec_filing_panel(client, {"NEW": ["new", "old"], "GONE": "missing"}, sessions, red_flag_window=5,
                           progress=lambda done, total: seen.append((done, total)))
    assert list(out.columns) == list(SEC_PANEL_COLUMNS) and out.index.names == ["date", "asset"]
    assert len(out) == 2 * len(sessions) and seen == [(1, 2), (2, 2)]
    assert client.asked[0][2] == sessions[0] - pd.Timedelta(days=800)       # history before the first session
    new, gone = out.xs("NEW", level=1), out.xs("GONE", level=1)
    assert gone.isna().all().all()                                          # unknown to the SEC: missing, not zero
    # earnings: the predecessor's release before the open counts for its day, the one after the close for the next
    flagged = list(new.index[new["earnings_announcement"] == 1.0])
    assert flagged == [pd.Timestamp("2024-01-09"), pd.Timestamp("2024-01-18")]
    # trouble: an 8-K item 4.02 on the 22nd, a late-report notice accepted after the close of the 25th
    flags = new["sec_red_flags"]
    assert flags.loc["2024-01-19"] == 0 and flags.loc["2024-01-22"] == 1 and flags.loc["2024-01-25"] == 1
    assert flags.loc["2024-01-26"] == 2 and flags.loc["2024-01-29"] == 1 and flags.loc["2024-02-02"] == 0
    # the report of the 30th is visible from the next session
    assert np.isnan(new.loc["2024-01-30", "filing_tag_change"])
    assert np.isclose(new.loc["2024-01-31", "filing_tag_change"], 1 - 30 / 50)
    assert new.loc["2024-01-31", "filing_delay_change"] == 30 - 28
    assert sec_filing_panel(client, {}, sessions).empty


def test_simulated_market_has_every_column_and_one_planted_effect():
    from factorlab.factors.library.equity import simulate_equity_panel
    from factorlab.research.signal_monitor import cross_sectional_ic

    panel = simulate_equity_panel(n_dates=500, n_assets=40, seed=3, premium=0.001)
    assert panel.index.names == ["date", "ticker"] and len(panel) == 500 * 40 and not panel.index.has_duplicates
    assert (panel["high"] >= panel[["open", "close"]].max(axis=1)).all() and (panel["low"] <= panel[["open", "close"]].min(axis=1)).all()
    again = simulate_equity_panel(n_dates=500, n_assets=40, seed=3, premium=0.001)
    pd.testing.assert_frame_equal(panel, again)
    one = panel.xs("S005", level=1)
    assert np.allclose(one["close"].pct_change().iloc[1:], one["ret"].iloc[1:])
    announced = one.index[one["earnings_announcement"] == 1.0]
    changed = one.index[one["revenue"].diff().fillna(0.0) != 0.0]
    assert len(announced) >= 7 and list(changed) == [d for d in announced if d != one.index[0]]   # reports move the numbers
    assert (one.loc[announced, "revenue_fiscal_period"] < announced).all()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        factors = compute_equity_factors(panel, universe_col="in_universe", return_col="ret")
    assert set(factors.columns) == set(EQUITY_FACTORS) and factors.notna().any().all()
    ahead = panel["ret"].groupby(level=1).shift(-1)
    ic = cross_sectional_ic(factors[["gross_profitability", "share_turnover", "filing_tag_change"]], ahead).mean()
    assert ic["gross_profitability"] > 0.03 and abs(ic["share_turnover"]) < 0.02 and abs(ic["filing_tag_change"]) < 0.02
    flat = simulate_equity_panel(n_dates=500, n_assets=40, seed=3)
    flat_factors = compute_equity_factors(flat, names=["gross_profitability"], universe_col="in_universe", return_col="ret")
    assert abs(cross_sectional_ic(flat_factors, flat["ret"].groupby(level=1).shift(-1)).mean().iloc[0]) < 0.02
    with pytest.raises(ValueError, match="at least"):
        simulate_equity_panel(n_dates=1)


def test_wave2_price_sota_and_novel_factors_match_definitions():
    rng = np.random.default_rng(19)
    n = 340
    r = rng.normal(0.0004, 0.014, (n, 4))
    r[:, 0] += 0.001                                            # steady uptrend
    r[310:315, 1] = 0.06                                        # lottery right-tail spikes on asset B
    close = 100.0 * np.cumprod(1.0 + r, axis=0)
    opening = np.vstack([close[:1], close[:-1]]) * np.exp(rng.normal(0.0, 0.003, (n, 4)))
    high = np.maximum(opening, close) * 1.008
    low = np.minimum(opening, close) * 0.992
    dv = rng.uniform(5.0e7, 2.0e8, (n, 4))
    # Give asset C strong downside liquidity resilience (huge volume on down days, light volume on up days)
    dv[:, 2] = np.where(r[:, 2] < 0.0, 4.0e8, 4.0e7)
    # Test dividend/split adjustment consistency when price_col='adj_close' != 'close'
    adj_mult = np.linspace(0.85, 1.0, n)[:, None]
    panel = tiny(
        {
            "close": close,
            "adj_close": close * adj_mult,
            "open": opening,
            "high": high,
            "low": low,
            "dollar_volume": dv,
            "mkt_cap": close * 1.0e7,
        },
        n,
        ("A", "B", "C", "D"),
    )
    view = PanelView(panel, price_col="adj_close")
    t = 320

    # 1. max_daily_return: exact top-5 simple return average over [t-20..t]
    ret_mat = view.ret
    win_r = ret_mat[t - 20 : t + 1]
    expected_max5 = np.sort(win_r, axis=0)[-5:].mean(axis=0)
    assert np.allclose(price.max_daily_return(view)[t], expected_max5)
    assert price.max_daily_return(view)[316, 1] > price.max_daily_return(view)[316, 0]

    # 2. echo_momentum: log(P_{t-126} / P_{t-252}) - log(P_{t-21} / P_{t-126})
    adj_px = close * adj_mult
    exp_echo = np.log(adj_px[t - 126] / adj_px[t - 252]) - np.log(adj_px[t - 21] / adj_px[t - 126])
    assert np.allclose(price.echo_momentum(view)[t], exp_echo)

    # 3. amihud_illiquidity: log(mean(|r| / dollar_volume)) over 252 bars
    exp_amihud = np.log((np.abs(ret_mat[t - 251 : t + 1]) / dv[t - 251 : t + 1]).mean(axis=0))
    assert np.allclose(price.amihud_illiquidity(view)[t], exp_amihud)

    # 4. coskewness & relative_downside_beta: finite after warmup and match direct OLS residual formula
    cosk = price.coskewness(view)[t]
    rdb = price.relative_downside_beta(view)[t]
    assert np.isfinite(cosk).all() and np.isfinite(rdb).all()
    rw = ret_mat[t - 251 : t + 1, 0]
    mw = view.market[t - 251 : t + 1]
    rc, mc = rw - rw.mean(), mw - mw.mean()
    beta0 = float((rc @ mc) / (mc @ mc))
    eps0 = rc - beta0 * mc
    exp_cosk0 = float(np.mean(eps0 * (mc ** 2)) / (np.sqrt(np.mean(eps0 ** 2)) * np.mean(mc ** 2)))
    assert np.isclose(cosk[0], exp_cosk0, atol=1e-10)

    # 5. intraday_range_efficiency: invariant to adj_close != close scaling because _day_night & _adjusted_hl rescale O/H/L
    ire = price.intraday_range_efficiency(view)[t]
    day_log = np.log(close / opening)
    hl_log = np.log(high / low)
    exp_ire = np.clip(day_log[t - 20 : t + 1].sum(axis=0) / hl_log[t - 20 : t + 1].sum(axis=0), -1.5, 1.5)
    assert np.allclose(ire, exp_ire)

    # 6. downside_liquidity_resilience: asset C has ~10x higher upside impact than downside impact -> positive log ratio
    dlr = price.downside_liquidity_resilience(view)[t]
    assert np.isfinite(dlr).all() and dlr[2] > 1.5

    # 7. volatility_compressed_breakout: bounded in [-3.0, 3.0] and positive near channel highs
    vcb = price.volatility_compressed_breakout(view)[t]
    assert np.isfinite(vcb).all() and (np.abs(vcb) <= 3.0 + 1e-12).all()


def test_wave2_fundamental_sota_and_novel_factors_match_definitions():
    n = 400
    step_rev = np.column_stack(
        [
            np.r_[np.full(200, 100.0), np.full(200, 125.0)],
            np.r_[np.full(200, 100.0), np.full(200, 90.0)],
            np.r_[np.full(200, 100.0), np.full(200, 110.0)],
        ]
    )
    ta = np.full((n, 3), 200.0)
    be = np.column_stack([np.full(n, 100.0), np.full(n, 40.0), np.full(n, 80.0)])
    capex = np.column_stack(
        [
            np.r_[np.full(200, 8.0), np.full(200, 14.0)],
            np.r_[np.full(200, 12.0), np.full(200, 6.0)],
            np.full(n, 10.0),
        ]
    )
    ni = np.column_stack([np.full(n, 24.0), np.full(n, -15.0), np.full(n, 12.0)])
    ocf = np.column_stack([np.full(n, 32.0), np.full(n, -8.0), np.full(n, 18.0)])
    rd = np.column_stack([np.full(n, 12.0), np.full(n, 15.0), np.full(n, 4.0)])
    cash = np.column_stack(
        [
            np.r_[np.full(200, 20.0), np.full(200, 45.0)],
            np.r_[np.full(200, 20.0), np.full(200, 10.0)],
            np.full(n, 25.0),
        ]
    )
    debt = np.column_stack([np.full(n, 20.0), np.full(n, 110.0), np.full(n, 40.0)])
    ca = np.column_stack([np.full(n, 80.0), np.full(n, 30.0), np.full(n, 60.0)])
    cl = np.column_stack([np.full(n, 30.0), np.full(n, 50.0), np.full(n, 35.0)])
    panel = tiny(
        {
            "close": np.full((n, 3), 50.0),
            "mkt_cap": np.full((n, 3), 1000.0),
            "total_assets": ta,
            "book_equity": be,
            "revenue": step_rev,
            "capex": capex,
            "depreciation": np.full((n, 3), 6.0),
            "net_income": ni,
            "operating_cash_flow": ocf,
            "rd_expense": rd,
            "cash": cash,
            "long_term_debt": debt,
            "short_term_debt": np.zeros((n, 3)),
            "current_assets": ca,
            "current_liabilities": cl,
            "in_universe": np.ones((n, 3), dtype=bool),
        },
        n,
        ("A_GOOD", "B_DIST", "C_MID"),
    )
    view = PanelView(panel, universe_col="in_universe")
    t = 350
    f = fundamental

    # sales_growth & capex_growth
    assert np.allclose(f.sales_growth(view)[t], [0.25, -0.10, 0.10])
    assert np.allclose(f.capex_growth(view)[t], [(14.0 - 8.0) / 200.0, (6.0 - 12.0) / 200.0, 0.0])

    # ohlson_o_score: distressed loss-making high-leverage firm scores strictly higher distress than healthy firm
    oscore = f.ohlson_o_score(view)[t]
    assert np.isfinite(oscore).all() and oscore[1] > oscore[2] > oscore[0]
    # Explicit total_liabilities gives identical result when equal to total_assets - book_equity
    panel_tl = panel.copy()
    panel_tl["total_liabilities"] = panel_tl["total_assets"] - panel_tl["book_equity"]
    assert np.allclose(f.ohlson_o_score(PanelView(panel_tl, universe_col="in_universe"))[t], oscore)

    # rd_cash_self_funding: GOOD funds all 12 R&D + 0.5*(32 - 14 - 12)=3 -> 15/200; DISTRESSED has OCF<0 -> 0.0
    assert np.allclose(f.rd_cash_self_funding(view)[t], [(12.0 + 0.5 * (32.0 - 14.0 - 12.0)) / 200.0, 0.0, (4.0 + 0.5 * (18.0 - 10.0 - 4.0)) / 200.0])

    # operating_cash_roic_momentum & balance_sheet_runway_delta: GOOD > DISTRESSED
    croic_m = f.operating_cash_roic_momentum(view)[t]
    runway = f.balance_sheet_runway_delta(view)[t]
    assert np.isfinite(croic_m).all() and croic_m[0] > croic_m[1]
    assert np.isfinite(runway).all() and runway[0] > runway[1]



# ------------------------------------------------------------------------------------------------ wave 3
def _wave3_price_panel(n: int = 820, k: int = 5, seed: int = 23, with_hl: bool = True):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0003, 0.015, (n, k))
    r[:, 0] += 0.0008
    close = 100.0 * np.cumprod(1.0 + r, axis=0)
    opening = np.vstack([close[:1], close[:-1]]) * np.exp(rng.normal(0.0, 0.004, (n, k)))
    high = np.maximum(opening, close) * np.exp(np.abs(rng.normal(0.0, 0.004, (n, k))))
    low = np.minimum(opening, close) * np.exp(-np.abs(rng.normal(0.0, 0.004, (n, k))))
    dv = rng.lognormal(18.0, 0.4, (n, k))
    cols = {"close": close, "open": opening, "dollar_volume": dv, "mkt_cap": close * 1.0e7}
    if with_hl:
        cols.update(high=high, low=low)
    tickers = tuple("ABCDEFGH"[:k])
    return tiny(cols, n, tickers), close, high, low, dv


def test_wave3_price_factors_match_definitions():
    panel, close, high, low, dv = _wave3_price_panel()
    view = PanelView(panel)
    ret, mkt = view.ret, view.market
    t, k = 800, close.shape[1]

    # idiosyncratic skewness: skewness (population moments) of the 252-bar market-model residuals
    rw, mw = ret[t - 251:t + 1], mkt[t - 251:t + 1]
    X = np.column_stack([np.ones(252), mw])
    skew = []
    for j in range(k):
        e = rw[:, j] - X @ np.linalg.lstsq(X, rw[:, j], rcond=None)[0]
        skew.append(np.mean(e ** 3) / np.mean(e ** 2) ** 1.5)
    assert np.allclose(price.idiosyncratic_skewness(view)[t], skew, atol=1e-8)

    # price delay D1 = 1 - R2(market) / R2(market + 4 lags); t = 800 is an estimation row (first = 255, step 5)
    lags = np.column_stack([lagged(mkt[:, None], L)[:, 0] for L in range(5)])[t - 251:t + 1]

    def r2(y, x):
        x1 = np.column_stack([np.ones(len(y)), x])
        res = y - x1 @ np.linalg.lstsq(x1, y, rcond=None)[0]
        return 1.0 - res @ res / ((y - y.mean()) @ (y - y.mean()))

    expected_delay = [1.0 - r2(rw[:, j], lags[:, :1]) / r2(rw[:, j], lags) for j in range(k)]
    delay = price.price_delay(view)
    assert np.allclose(delay[t], np.clip(expected_delay, 0.0, 1.0), atol=1e-8)
    assert np.allclose(delay[t + 3], delay[t]) and np.isnan(delay[250]).all()        # held between estimates

    # Corwin-Schultz: two-day estimates (day 2 shifted by its overnight gap), floored at zero, averaged over 21 days
    kappa = 3.0 - 2.0 * np.sqrt(2.0)
    expected_cs = []
    for j in range(k):
        values = []
        for s in range(t - 20, t + 1):
            h1, l1, h2, l2, prev = high[s - 1, j], low[s - 1, j], high[s, j], low[s, j], close[s - 1, j]
            if l2 > prev:
                h2, l2 = h2 - (l2 - prev), prev
            elif h2 < prev:
                h2, l2 = prev, l2 + (prev - h2)
            beta = np.log(h1 / l1) ** 2 + np.log(h2 / l2) ** 2
            gamma = np.log(max(h1, h2) / min(l1, l2)) ** 2
            alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / kappa - np.sqrt(gamma / kappa)
            values.append(max(2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha)), 0.0))
        expected_cs.append(np.mean(values))
    assert np.allclose(price.high_low_spread(view)[t], expected_cs)

    # volatility of volatility: coefficient of variation over 252 bars of the 21-bar Parkinson volatility
    pk = np.log(high / low) ** 2 / (4.0 * np.log(2.0))
    sigma = np.sqrt(pd.DataFrame(pk).rolling(21).mean().to_numpy())[t - 251:t + 1]
    assert np.allclose(price.volatility_of_volatility(view)[t], sigma.std(axis=0, ddof=1) / sigma.mean(axis=0))
    no_hl = PanelView(_wave3_price_panel(with_hl=False)[0])                          # falls back to close-to-close
    close_sigma = pd.DataFrame(np.log(close)).diff().rolling(21).std().to_numpy()[t - 251:t + 1]
    assert np.allclose(price.volatility_of_volatility(no_hl)[t], close_sigma.std(axis=0, ddof=1) / close_sigma.mean(axis=0))

    # long-term reversal: log return from 756 to 252 bars ago; young listings need 200 returns in the window
    ltr = price.long_term_reversal(view)
    assert np.allclose(ltr[t], np.log(close[t - 252] / close[t - 756]))
    assert np.allclose(ltr[460], np.log(close[208] / close[0])) and np.isnan(ltr[450]).all()      # >= 200 returns

    # low-volume reversal: 5-bar move over prior volatility, divided by sqrt of the clipped relative traded value
    logret = np.log(close[1:] / close[:-1])                                          # logret[s - 1] is bar s
    move = np.log(close[t] / close[t - 5])
    vol = logret[t - 257:t - 5].std(axis=0, ddof=1)                                  # bars t-256 .. t-5
    rel = np.clip(dv[t - 4:t + 1].mean(axis=0) / dv[t - 67:t - 4].mean(axis=0), 0.25, 4.0)
    assert np.allclose(price.low_volume_reversal(view)[t], move / (vol * np.sqrt(5.0)) / np.sqrt(rel))

    # crowding-conditional momentum: z(momentum) * (1 - 2u), u the rank of turnover growth; u = 0.5 without history
    from factorlab.factors.library.equity._wide import cs_zscore
    z = cs_zscore(price.momentum(view), view.member)[t]
    turnover = dv / (close * 1.0e7)
    crowd = np.log(turnover[t - 125:t + 1].mean(axis=0) / turnover[t - 377:t - 125].mean(axis=0))
    u = (pd.Series(crowd).rank().to_numpy() - (k + 1) / 2.0) / k + 0.5
    cam = price.crowding_adjusted_momentum(view)
    assert np.allclose(cam[t], z * (1.0 - 2.0 * u))
    assert np.allclose(cam[230], 0.0) and np.isfinite(price.momentum(view)[230]).all()


def test_wave3_trend_factor_uses_past_slopes_and_current_signals():
    panel = _wave3_price_panel(n=400, k=8, seed=5)[0]
    view = PanelView(panel)
    from factorlab.factors.library.equity._wide import cs_zscore, ratio
    lags, h, window, ridge = (3, 5, 10), 5, 15, 0.05
    out = price.trend_factor(view, lags=lags, horizon=h, window=window, min_regressions=10, ridge=ridge)
    signals = np.stack([cs_zscore(ratio(rolling_mean(view.price, L, min_periods=L), view.price), view.member) for L in lags])
    logp = np.log(view.price)
    first = max(lags) - 1 + h

    def slope(f):
        x = signals[:, f - h, :].T
        y = logp[f] - logp[f - h]                                       # the return realized after the signals
        xo, yo = x - x.mean(axis=0), y - y.mean()
        return np.linalg.solve(xo.T @ xo + ridge * len(y) * np.eye(len(lags)), xo.T @ yo)

    for t in (first + window - 1, 200, 201, 399):
        beta = np.mean([slope(j) for j in range(t - window + 1, t + 1)], axis=0)   # one regression per bar
        assert np.allclose(out[t], beta @ signals[:, t, :])
    # no value until the whole window lies on bars where a regression is possible
    assert np.isnan(out[:first + window - 1]).all() and np.isfinite(out[first + window - 1:]).all()
    assert np.isnan(price.trend_factor(view, lags=lags, horizon=h, window=400)).all()


def test_trend_factor_does_not_depend_on_the_first_date_of_the_panel():
    # The slopes used to be estimated on a grid of bars counted from the first row, so dropping three early
    # rows changed every later value (rank correlation 0.59 with the values of the full history).
    rng = np.random.default_rng(11)
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.015, (700, 30)), axis=0)
    panel = tiny({"close": close, "mkt_cap": close * 1.0e7}, 700, tuple(f"S{i:02d}" for i in range(30)))
    dates = panel.index.get_level_values(0).unique()
    full = pd.Series(price.trend_factor(PanelView(panel)).reshape(-1), index=panel.index)
    assert full.notna().sum() > 30 * 150
    for drop in (1, 3, 10):
        shorter = panel[panel.index.get_level_values(0) >= dates[drop]]
        late = pd.Series(price.trend_factor(PanelView(shorter)).reshape(-1), index=shorter.index)
        both = late.notna()
        assert both.sum() == full.notna().sum() - 30 * drop           # only the first days of the shorter history go
        np.testing.assert_allclose(late[both].to_numpy(), full.reindex(late.index)[both].to_numpy(), rtol=1e-7, atol=1e-10)


def test_wave3_confirmed_momentum_and_drawdown_recovery():
    panel, close, _, _, _ = _wave3_price_panel()
    n, t = close.shape[0], 800
    ni = np.full((n, 5), 5.0)
    ni[700:] = [9.0, 7.0, 5.0, 3.0, 1.0]
    panel = panel.assign(net_income=ni.reshape(-1), total_assets=100.0)
    view = PanelView(panel)
    rf = np.array([0.4, 0.2, 0.0, -0.2, -0.4])                                       # ranks of the ROA change
    mom = np.log(close[t - 21] / close[t - 252])
    rp = (pd.Series(mom).rank().to_numpy() - 3.0) / 5.0
    expected = (
        np.minimum(np.maximum(rp, 0.0), np.maximum(rf, 0.0))
        - np.minimum(np.maximum(-rp, 0.0), np.maximum(-rf, 0.0))
    )
    assert np.allclose(price.confirmed_momentum(view)[t], expected)
    # Global monotonicity check: crashing fundamentals (-0.4) with tiny positive price (+0.1) must never score > 0
    rp_grid = np.linspace(-0.4, 0.4, 9)[:, None]
    rf_grid = np.linspace(-0.4, 0.4, 9)[None, :]
    cm_grid = np.minimum(np.maximum(rp_grid, 0.0), np.maximum(rf_grid, 0.0)) - np.minimum(
        np.maximum(-rp_grid, 0.0), np.maximum(-rf_grid, 0.0)
    )
    assert (np.diff(cm_grid, axis=0) >= -1e-12).all() and (np.diff(cm_grid, axis=1) >= -1e-12).all()
    assert np.isnan(price.confirmed_momentum(view)[200]).all()                       # no ROA a year earlier yet
    with pytest.raises(ValueError, match="needs column"):
        compute_equity_factors(_wave3_price_panel()[0], ["confirmed_momentum"])

    # drawdown recovery: up to 100, down to 60 (worst -40%), back to 90 (dd -10%) -> 0.75 of the loss recovered
    n = 400
    deep = np.interp(np.arange(n), [0, 199, 259, 319, 399], [50.0, 100.0, 60.0, 90.0, 90.0])
    shallow = np.interp(np.arange(n), [0, 199, 259, 319, 399], [50.0, 100.0, 95.0, 98.0, 98.0])
    view = PanelView(tiny({"close": np.column_stack([deep, shallow])}, n, ("DEEP", "SHALLOW")))
    rec = price.drawdown_recovery(view)
    assert np.allclose(rec[319], [0.75, 0.03 / 0.10])                               # the 10% floor tames shallow dips
    assert (rec[np.isfinite(rec)] >= 0.0).all() and (rec[np.isfinite(rec)] <= 1.0).all()


def _wave3_fundamental_panel(n: int = 1100, drop=()):
    step = 800                                                       # the reported figures change on bar 800
    def two(before, after):
        return np.r_[np.full(step, before), np.full(n - step, after)]

    q = np.arange(n) // 63
    cols = {
        "close": np.full((n, 4), 50.0), "close_unadj": np.full((n, 4), 50.0), "mkt_cap": np.full((n, 4), 1000.0),
        "industry": np.array([["Tech", "Retail", "Energy", "Banks"]] * n),
        "total_assets": np.column_stack([two(200.0, 220.0), np.full(n, 200.0), np.full(n, 200.0), np.full(n, 200.0)]),
        "revenue": np.column_stack([two(100.0, 120.0), two(100.0, 150.0), np.full(n, 100.0), np.full(n, 100.0)]),
        "cost_of_revenue": np.column_stack([two(60.0, 80.0), np.full(n, 50.0), np.full(n, 50.0), np.full(n, 50.0)]),
        "receivables": np.column_stack([two(10.0, 20.0), np.full(n, 10.0), np.full(n, 10.0), np.full(n, 10.0)]),
        "current_assets": np.column_stack([two(50.0, 60.0), np.full(n, 50.0), np.full(n, 50.0), np.full(n, 50.0)]),
        "ppe_net": np.full((n, 4), 30.0), "depreciation": np.full((n, 4), 5.0), "sga_expense": np.full((n, 4), 10.0),
        "current_liabilities": np.column_stack([two(20.0, 30.0), np.full(n, 20.0), np.full(n, 20.0), np.full(n, 20.0)]),
        "long_term_debt": np.full((n, 4), 40.0), "short_term_debt": np.zeros((n, 4)),
        "book_equity": np.column_stack([np.full(n, 80.0), np.full(n, 80.0), np.full(n, 10.0), np.full(n, 80.0)]),
        "cash": np.column_stack([np.full(n, 20.0), np.full(n, 20.0), np.full(n, 90.0), np.full(n, 20.0)]),
        "inventory": np.full((n, 4), 15.0),
        "net_income": np.column_stack([np.full(n, 10.0), 10.0 + 2.0 * (q % 2), np.full(n, 10.0), np.full(n, 10.0)]),
        "operating_cash_flow": np.column_stack([np.full(n, 5.0), 10.0 + (q % 3), np.full(n, 10.0), np.full(n, 10.0)]),
        "dividends": np.column_stack([(np.arange(n) % 63 == 10) * 0.5] * 4).astype(float),
        "in_universe": np.ones((n, 4), dtype=bool),
    }
    cols = {c: v for c, v in cols.items() if c not in drop}
    return tiny(cols, n, ("A", "B", "C", "FIN"))


def test_wave3_fundamental_factors_match_definitions():
    view = PanelView(_wave3_fundamental_panel(), universe_col="in_universe")
    f, t = fundamental, 900                                          # bar 900 compares the new figures with bar 648's

    # Beneish M-score for A from its year-over-year indices
    dsri, gmi = (20 / 120) / (10 / 100), (40 / 100) / (40 / 120)
    aqi = (1 - (60 + 30) / 220) / (1 - (50 + 30) / 200)
    sgi, depi, sgai = 1.2, 1.0, (10 / 120) / (10 / 100)
    lvgi, tata = ((30 + 40) / 220) / ((20 + 40) / 200), (10 - 5) / 220
    m_a = (-4.84 + 0.920 * dsri + 0.528 * gmi + 0.404 * aqi + 0.892 * sgi + 0.115 * depi - 0.172 * sgai
           + 4.679 * tata - 0.327 * lvgi)
    m = f.beneish_m_score(view)[t]
    assert np.isclose(m[0], m_a) and np.isnan(m[3])                  # financial companies are left out
    # without the optional lines every index but SGI and TATA is 1 (no change)
    bare = PanelView(_wave3_fundamental_panel(drop=("receivables", "current_assets", "ppe_net", "depreciation", "sga_expense",
                                                    "current_liabilities", "long_term_debt", "cost_of_revenue")),
                     universe_col="in_universe")
    expected_bare = -4.84 + 0.920 + 0.528 + 0.404 + 0.892 * sgi + 0.115 - 0.172 + 4.679 * tata - 0.327
    assert np.isclose(f.beneish_m_score(bare)[t][0], expected_bare)

    # cash-flow volatility: std of OCF / sales over 16 quarterly snapshots (8 at least, and today's must exist)
    bars = np.arange(1100)
    cf_to_sales = (10.0 + (bars // 63) % 3) / np.where(bars < 800, 100.0, 150.0)
    snaps = [cf_to_sales[1000 - 63 * j] for j in range(16)]
    assert np.isclose(f.cash_flow_volatility(view)[1000][1], np.std(snaps, ddof=1))
    cfv = f.cash_flow_volatility(view)
    assert np.isfinite(cfv[500][1]) and np.isnan(cfv[430][1])        # 8 snapshots on bar 500, 7 on bar 430
    assert np.isclose(cfv[1000][2], 0.0)                             # constant OCF over sales

    # asset turnover change: Sales / NOA, NOA = debt + equity - cash; missing where NOA <= 0
    atc = f.asset_turnover_change(view)[t]
    assert np.isclose(atc[1], 150.0 / 100.0 - 100.0 / 100.0) and np.isnan(atc[2]) and np.isnan(atc[3])

    # tangibility: (cash + .715 rec + .547 inv + .535 PPE) / TA; PPE falls back to TA - CA - goodwill - intangibles
    tang = f.tangibility(view)[t]
    assert np.isclose(tang[1], (20 + 0.715 * 10 + 0.547 * 15 + 0.535 * 30) / 200)
    no_ppe = PanelView(_wave3_fundamental_panel(drop=("ppe_net", "receivables", "inventory")), universe_col="in_universe")
    assert np.isclose(f.tangibility(no_ppe)[t][1], (20 + 0.535 * (200 - 50)) / 200)

    # organization capital: perpetual inventory at 15% from SGA / (g + delta), over total assets
    def capital(depth):
        return 10.0 * sum(0.85 ** j for j in range(depth)) + 0.85 ** depth * 10.0 / 0.25

    oc = f.organizational_capital(view)
    assert np.isclose(oc[1050][1], capital(5) / 200) and np.isclose(oc[300][1], capital(2) / 200) and np.isnan(oc[1050][3])

    # dividend yield: four 0.50 dividends a year on a 50 price; cash over total assets (not for financials)
    assert np.allclose(f.dividend_yield(view)[t], 0.04)
    assert np.allclose(f.cash_to_assets(view)[t], [20 / 220, 20 / 200, 90 / 200, np.nan], equal_nan=True)

    # cash-backed value: z(min(NI, OCF) / ME) - 0.5 z(|NI - OCF| / TA); A's earnings are half cash-backed
    from factorlab.factors.library.equity._wide import cs_zscore
    ni, ocf = view.wide("net_income"), view.wide("operating_cash_flow")
    expected = (cs_zscore(np.minimum(ni, ocf) / 1000.0, view.member)
                - 0.5 * cs_zscore(np.abs(ni - ocf) / view.wide("total_assets"), view.member))[t]
    cbv = f.cash_backed_value(view)[t]
    assert np.allclose(cbv, expected) and cbv[0] < cbv[2]

    # earnings stability: mean / std of NI / TA over the snapshots
    ni_b = (10.0 + 2.0 * ((np.arange(1100) // 63) % 2)) / 200.0
    snaps = [ni_b[1000 - 63 * j] for j in range(12)]
    assert np.isclose(f.earnings_stability_ratio(view)[1000][1], np.mean(snaps) / np.std(snaps, ddof=1))
    assert np.isclose(f.earnings_stability_ratio(view)[1000][3], 0.05 / 0.005)  # zero volatility: std floored at 0.5%

    # missing required inputs raise through the catalogue; optional ones fall back
    with pytest.raises(ValueError, match="needs column"):
        compute_equity_factors(_wave3_fundamental_panel(drop=("cash",)), ["tangibility"])
    with pytest.raises(ValueError, match="needs column"):
        compute_equity_factors(_wave3_fundamental_panel(drop=("dividends",)), ["dividend_yield"])


# ------------------------------------------------------------------------------------------------ wave 4
def test_wave4_price_factors_match_definitions():
    rng = np.random.default_rng(31)
    n, k = 360, 6
    r = rng.normal(0.0003, 0.015, (n, k))
    r[:, 0] += 0.0012                                           # A: steady fresh 52-week highs
    r[:200, 1] += 0.0015                                        # B: peaked ~160 bars ago, flat/down after
    r[200:, 1] -= 0.0010
    close = 100.0 * np.cumprod(1.0 + r, axis=0)
    opening = np.vstack([close[:1], close[:-1]]) * np.exp(rng.normal(0.0, 0.004, (n, k)))
    high = np.maximum(opening, close) * np.exp(np.abs(rng.normal(0.0, 0.006, (n, k))))
    low = np.minimum(opening, close) * np.exp(-np.abs(rng.normal(0.0, 0.006, (n, k))))
    dv = rng.lognormal(18.0, 0.35, (n, k))
    # Two industries of 3 stocks each: Tech (A, B, C) with caps 900, 500, 100; Ind (D, E, F) with caps 800, 400, 80
    cap_scales = np.array([900.0, 500.0, 100.0, 800.0, 400.0, 80.0]) * 1.0e8
    caps = (close / close[0]) * cap_scales[None, :]
    ind = np.array([["Tech", "Tech", "Tech", "Ind", "Ind", "Ind"]] * n)
    panel = tiny(
        {
            "close": close,
            "open": opening,
            "high": high,
            "low": low,
            "dollar_volume": dv,
            "mkt_cap": caps,
            "industry": ind,
            "in_universe": np.ones((n, k), dtype=bool),
        },
        n,
        ("A", "B", "C", "D", "E", "F"),
    )
    view = PanelView(panel, universe_col="in_universe")
    t = 340

    # 1. recency_of_52_week_high: (251 - bars_since_high) / 251
    win_px = close[t - 251 : t + 1]
    bars_since = np.argmax(win_px[::-1], axis=0)
    assert np.allclose(price.recency_of_52_week_high(view)[t], (251.0 - bars_since) / 251.0)
    assert price.recency_of_52_week_high(view)[t, 0] > price.recency_of_52_week_high(view)[t, 1]

    # 2. peer_intraday_momentum: leave-one-out industry average of 21-bar log(close / open)
    day_21 = np.log(close / opening)[t - 20 : t + 1].sum(axis=0)
    pim = price.peer_intraday_momentum(view)[t]
    assert np.isclose(pim[0], 0.5 * (day_21[1] + day_21[2]))
    assert np.isclose(pim[2], 0.5 * (day_21[0] + day_21[1]))

    # 3. big_firm_industry_lead: in Tech (3 members -> top 2 leaders A & B sorted on pre-window cap[t-21]),
    #    small firm C hears cap-weighted average of A & B; leader A hears B; leader B hears A.
    ret_21 = np.log(close[t] / close[t - 21])
    w_a, w_b = caps[t - 21, 0], caps[t - 21, 1]
    bfl = price.big_firm_industry_lead(view)[t]
    assert np.isclose(bfl[2], (w_a * ret_21[0] + w_b * ret_21[1]) / (w_a + w_b))
    assert np.isclose(bfl[0], ret_21[1]) and np.isclose(bfl[1], ret_21[0])

    # 4. abdi_ranaldo_spread: exact 21-bar average of 2 * sqrt(max((c_{s-1} - eta_{s-1}) * (c_{s-1} - eta_s), 0))
    c_log = np.log(close)
    eta = 0.5 * (np.log(high) + np.log(low))
    ar_exp = []
    for j in range(k):
        vals = [
            2.0 * np.sqrt(max((c_log[s - 1, j] - eta[s - 1, j]) * (c_log[s - 1, j] - eta[s, j]), 0.0))
            for s in range(t - 20, t + 1)
        ]
        ar_exp.append(np.mean(vals))
    assert np.allclose(price.abdi_ranaldo_spread(view)[t], ar_exp)

    # 5. day_night_beta_spread, tail_risk_beta, and Wave 4 novel price factors produce finite bounded scores
    dn_beta = price.day_night_beta_spread(view)[t]
    tr_beta = price.tail_risk_beta(view)[t]
    sf_mom = price.salience_filtered_momentum(view)[t]
    ph_mom = price.panic_hedged_momentum(view)[t]
    poid = price.peer_overnight_intraday_divergence(view)[t]
    did = price.delayed_information_drift(view)[t]
    for arr in (dn_beta, tr_beta, sf_mom, ph_mom, poid, did):
        assert np.isfinite(arr).all()


def test_wave4_fundamental_and_event_factors_match_definitions():
    n, step = 900, 700
    rng = np.random.default_rng(44)
    r = rng.normal(0.0002, 0.014, (n, 5))
    r[:, 1] -= 0.0012                                           # B_DIST: losing equity value + volatile
    close = 100.0 * np.cumprod(1.0 + r, axis=0)
    opening = np.vstack([close[:1], close[:-1]])
    # Set up an earnings release on bar 500 for stock A with strong positive post-release daytime drift on 501..503
    opening[501:504, 0] = close[500:503, 0] * 0.99
    close[501:504, 0] = opening[501:504, 0] * 1.04
    dv = np.full((n, 5), 1.0e8)
    dv[501:504, 0] = 3.0e8
    earn_flag = np.zeros((n, 5))
    earn_flag[500, 0] = 1.0

    def two(b, a):
        return np.r_[np.full(step, b), np.full(n - step, a)]

    q = np.arange(n) // 63
    cols = {
        "close": close,
        "open": opening,
        "dollar_volume": dv,
        "earnings_announcement": earn_flag,
        "mkt_cap": np.column_stack([np.full(n, 1500.0), np.full(n, 180.0), np.full(n, 900.0), np.full(n, 700.0), np.full(n, 1000.0)]),
        "industry": np.array([["Tech", "Tech", "Tech", "Tech", "Banks"]] * n),
        "total_assets": np.column_stack([two(400.0, 440.0), two(400.0, 430.0), two(400.0, 420.0), two(400.0, 410.0), np.full(n, 500.0)]),
        "book_equity": np.column_stack([np.full(n, 220.0), np.full(n, 40.0), np.full(n, 180.0), np.full(n, 200.0), np.full(n, 200.0)]),
        "revenue": np.column_stack([two(200.0, 260.0), two(160.0, 140.0) + 15.0 * (q % 2), two(180.0, 210.0), two(190.0, 205.0), np.full(n, 200.0)]),
        "cost_of_revenue": np.column_stack([two(90.0, 110.0), two(120.0, 115.0), two(100.0, 115.0), two(110.0, 120.0), np.full(n, 100.0)]),
        "net_income": np.column_stack([two(40.0, 52.0), -25.0 + 8.0 * (q % 3), np.full(n, 22.0), two(26.0, 24.0), np.full(n, 30.0)]),
        "operating_cash_flow": np.column_stack([np.full(n, 64.0), np.full(n, -15.0), np.full(n, 26.0), np.full(n, 24.0), np.full(n, 35.0)]),
        "rd_expense": np.column_stack([np.full(n, 28.0), np.full(n, 2.0), np.full(n, 12.0), np.full(n, 8.0), np.zeros(n)]),
        "capex": np.column_stack([np.full(n, 22.0), np.full(n, 4.0), np.full(n, 14.0), np.full(n, 10.0), np.zeros(n)]),
        "sga_expense": np.column_stack([np.full(n, 35.0), np.full(n, 8.0), np.full(n, 20.0), np.full(n, 18.0), np.zeros(n)]),
        "cash": np.column_stack([np.full(n, 90.0), np.full(n, 8.0), np.full(n, 50.0), np.full(n, 55.0), np.full(n, 80.0)]),
        "long_term_debt": np.column_stack([two(40.0, 35.0), two(150.0, 260.0), two(60.0, 60.0), two(50.0, 55.0), np.full(n, 100.0)]),
        "short_term_debt": np.column_stack([np.full(n, 10.0), np.full(n, 60.0), np.full(n, 10.0), np.full(n, 10.0), np.full(n, 20.0)]),
        "receivables": np.column_stack([two(20.0, 22.0), two(25.0, 55.0), np.full(n, 20.0), np.full(n, 20.0), np.zeros(n)]),
        "inventory": np.column_stack([two(15.0, 16.0), two(20.0, 48.0), np.full(n, 15.0), np.full(n, 15.0), np.zeros(n)]),
        "payables": np.column_stack([two(18.0, 22.0), two(18.0, 12.0), np.full(n, 18.0), np.full(n, 18.0), np.zeros(n)]),
        "depreciation": np.full((n, 5), 8.0),
        "in_universe": np.ones((n, 5), dtype=bool),
    }
    panel = tiny(cols, n, ("A_STAR", "B_DIST", "C_MID", "D_VAL", "E_BANK"))
    view = PanelView(panel, universe_col="in_universe")
    f, t = fundamental, 800

    # 1. mohanram_g_score: integer 0..8 on non-financials, NaN on Banks, A_STAR beats B_DIST decisively
    g_sc = f.mohanram_g_score(view)[t]
    assert np.isnan(g_sc[4])
    assert set(np.unique(g_sc[:4])).issubset(set(range(9)))
    assert g_sc[0] >= 6.0 and g_sc[1] <= 2.0

    # 2. chs_distress_risk: distressed loss-making levered B_DIST scores strictly higher failure risk than A_STAR
    chs = f.chs_distress_risk(view)[t]
    assert np.isfinite(chs).all() and chs[1] > chs[2] > chs[0]

    # 3. composite_debt_issuance: exact log((LTD + STD)_t / (LTD + STD)_{t-252}) on non-financials
    cdi = f.composite_debt_issuance(view)[t]
    assert np.isclose(cdi[0], np.log(45.0 / 50.0))
    assert np.isclose(cdi[1], np.log(320.0 / 210.0))
    assert np.isnan(cdi[4])

    # 4. working_capital_accruals: exact (Delta(AR + Inv - AP) - Dep) / avg(TA)
    wca = f.working_capital_accruals(view)[t]
    d_nwc_a = (22.0 + 16.0 - 22.0) - (20.0 + 15.0 - 18.0)
    d_nwc_b = (55.0 + 48.0 - 12.0) - (25.0 + 20.0 - 18.0)
    assert np.isclose(wca[0], (d_nwc_a - 8.0) / 420.0)
    assert np.isclose(wca[1], (d_nwc_b - 8.0) / 415.0)
    assert np.isnan(wca[4])

    # 5. equity_duration: expensive growth A_STAR (ME/BE ~ 6.8, high sales growth) has longer duration than cheap D_VAL
    dur = f.equity_duration(view)[t]
    assert np.isfinite(dur[:4]).all() and dur[0] > dur[3] >= 1.0

    # 6. expected_investment_growth & Wave 4 novel fundamentals produce finite non-financial scores
    for fn in (f.expected_investment_growth, f.clientele_confirmed_value, f.margin_stability_moat, f.self_funded_growth_efficiency):
        vals = fn(view)[t]
        assert np.isfinite(vals[:4]).all()
    assert f.self_funded_growth_efficiency(view)[t, 0] > f.self_funded_growth_efficiency(view)[t, 1]

    # 7. post_earnings_conviction_drift: strictly NaN on reaction day 500, 501, 502 (known_after=3), positive from 503..562
    pecd = events.post_earnings_conviction_drift(view, max_age=60)[:, 0]
    assert np.isnan(pecd[500:503]).all()
    assert pecd[503] > 0.05 and np.isclose(pecd[562], pecd[503]) and np.isnan(pecd[563])


def test_wave5_price_and_fundamental_factors_match_definitions_and_causality():
    rng = np.random.default_rng(77)
    n = 360
    step = 150
    mkt_shock = rng.normal(0.0, 0.015, n)
    # Asset 0: steady daytime breakout with narrowing H-L spread & rising dollar volume; earned book compounder
    # Asset 1: heavy overnight gap volatility + crashes harder when market < q25; serial share issuer with margin collapse
    # Asset 2, 3: neutral non-financial controls
    # Asset 4: Bank (financials excluded on inventory/gross-margin signals)
    idio = rng.normal(0.0, 0.006, (n, 5))
    r = mkt_shock[:, None] + idio
    # Make asset 1 strongly correlated with market in left tail and uncorrelated in rallies
    down = mkt_shock < np.quantile(mkt_shock, 0.25)
    r[:, 1] = np.where(down, 1.8 * mkt_shock + rng.normal(0.0, 0.002, n), rng.normal(0.0, 0.014, n))
    r[:, 0] += 0.0012
    close = 100.0 * np.cumprod(1.0 + r, axis=0)
    prev_close = np.vstack([close[:1], close[:-1]])
    # Asset 0 accumulates intraday (open ~ prev_close, close > open); Asset 1 jumps overnight then fades intraday
    opening = prev_close.copy()
    opening[:, 1] = prev_close[:, 1] * np.exp(rng.normal(0.0, 0.022, n))
    opening[:, 0] = prev_close[:, 0] * np.exp(rng.normal(0.0, 0.0015, n))
    # Narrowing intraday range on Asset 0 in last 30 bars + surging dollar volume
    spread_mult = np.full((n, 5), 0.012)
    spread_mult[-30:, 0] = 0.0025
    spread_mult[:, 1] = 0.004
    high = np.maximum(opening, close) * (1.0 + spread_mult)
    low = np.minimum(opening, close) * (1.0 - spread_mult)
    dv = np.full((n, 5), 8.0e7)
    dv[-30:, 0] = 3.2e8
    dv[-30:, 1] = 3.0e7

    def two(b, a):
        return np.r_[np.full(step, b), np.full(n - step, a)]

    cols = {
        "open": opening,
        "high": high,
        "low": low,
        "close": close,
        "dollar_volume": dv,
        "mkt_cap": np.column_stack([np.full(n, 800.0), np.full(n, 800.0), np.full(n, 800.0), np.full(n, 800.0), np.full(n, 800.0)]),
        "industry": np.array([["Tech", "Tech", "Retail", "Retail", "Banks"]] * n),
        "total_assets": np.full((n, 5), 500.0),
        "book_equity": np.column_stack([two(200.0, 250.0), two(150.0, 250.0), np.full(n, 200.0), np.full(n, 200.0), np.full(n, 220.0)]),
        "revenue": np.column_stack([two(200.0, 280.0), two(200.0, 170.0), two(200.0, 210.0), two(200.0, 200.0), np.full(n, 200.0)]),
        "cost_of_revenue": np.column_stack([two(120.0, 140.0), two(110.0, 125.0), two(120.0, 124.0), two(120.0, 120.0), np.full(n, 100.0)]),
        "inventory": np.column_stack([two(30.0, 25.0), two(25.0, 45.0), two(30.0, 30.0), two(30.0, 31.0), np.zeros(n)]),
        "net_income": np.column_stack([np.full(n, 55.0), np.full(n, -5.0), np.full(n, 25.0), np.full(n, 20.0), np.full(n, 30.0)]),
        "dividends_paid": np.full((n, 5), 5.0),
        "stock_issued": np.column_stack([np.zeros(n), np.full(n, 105.0), np.zeros(n), np.zeros(n), np.zeros(n)]),
        "buybacks": np.column_stack([np.full(n, 10.0), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)]),
        "in_universe": np.ones((n, 5), dtype=bool),
    }
    panel = tiny(cols, n, ("A_WIN", "B_ISS", "C_CTRL", "D_CTRL", "E_BANK"))
    view = PanelView(panel, universe_col="in_universe")
    t = 345

    # 1. overnight_intraday_vol_ratio: Asset 1 has huge overnight gap variance vs intraday range -> higher log ratio than Asset 0
    oivr = price.overnight_intraday_vol_ratio(view)[t]
    assert np.isfinite(oivr).all() and oivr[1] > oivr[0]

    # 2. abnormal_intraday_persistence: exact sum over [t-62..t-5] of (day - night)
    aip = price.abnormal_intraday_persistence(view, window=63, skip=5)[t]
    day_m, night_m = price._day_night(view)
    expected_aip = (day_m - night_m)[t - 62 : t - 4].sum(axis=0)
    assert np.allclose(aip, expected_aip)

    # 3. downside_tail_corr: Asset 1 crashes tightly with left-tail market days while decoupling on up days -> highest tail corr excess
    dtc = price.downside_tail_corr(view)[t]
    assert np.isfinite(dtc).all() and dtc[1] > dtc[2]

    # 4. liquidity_confirmed_breakout: Asset 0 at 52w high with spread compression & dollar-volume surge ranks #1
    lcb = price.liquidity_confirmed_breakout(view)[t]
    assert np.isfinite(lcb).all() and int(np.argmax(lcb)) == 0

    # 5. inventory_productivity: exact log((COGS_t / Inv_t) / (COGS_{t-252} / Inv_{t-252})), NaN on Bank
    inv_p = fundamental.inventory_productivity(view)[t]
    assert np.isnan(inv_p[4])
    assert np.isclose(inv_p[0], np.log((140.0 / 25.0) / (120.0 / 30.0)))
    assert np.isclose(inv_p[1], np.log((125.0 / 45.0) / (110.0 / 25.0)))

    # 6. gross_margin_growth: exact (GP_t / Rev_t) - (GP_{t-252} / Rev_{t-252}), NaN on Bank
    gmg = fundamental.gross_margin_growth(view)[t]
    assert np.isnan(gmg[4])
    assert np.isclose(gmg[0], (140.0 / 280.0) - (80.0 / 200.0))
    assert np.isclose(gmg[1], (45.0 / 170.0) - (90.0 / 200.0))

    # 7. retained_earnings_to_market: A_WIN beats share-issuer B_ISS on flow proxy, and matches exact RE_t / ME_t when reported
    rem = fundamental.retained_earnings_to_market(view)[t]
    assert np.isfinite(rem).all() and rem[0] > rem[1] + 0.15
    panel_re = panel.copy()
    panel_re["retained_earnings"] = 160.0
    assert np.allclose(fundamental.retained_earnings_to_market(PanelView(panel_re, universe_col="in_universe"))[t], 160.0 / 800.0)

    # 8. elastic_inventory_momentum: demand-pulled A_WIN > clearance/bloated B_ISS, NaN on Bank
    eim = fundamental.elastic_inventory_momentum(view)[t]
    assert np.isnan(eim[4]) and np.isfinite(eim[:4]).all() and eim[0] > eim[2] > eim[1]

    # 9. Strict prefix-truncation causality across all 8 Wave 5 factors
    wave5_names = [
        "overnight_intraday_vol_ratio",
        "abnormal_intraday_persistence",
        "downside_tail_corr",
        "liquidity_confirmed_breakout",
        "inventory_productivity",
        "gross_margin_growth",
        "retained_earnings_to_market",
        "elastic_inventory_momentum",
    ]
    full_f = compute_equity_factors(panel, names=wave5_names, universe_col="in_universe")
    cut_date = panel.index.get_level_values(0).unique()[320]
    trunc_f = compute_equity_factors(
        panel.loc[panel.index.get_level_values(0) <= cut_date],
        names=wave5_names,
        universe_col="in_universe",
    )
    pd.testing.assert_frame_equal(full_f.loc[trunc_f.index], trunc_f)




def test_windowed_price_factors_do_not_depend_on_the_block_size(panel, monkeypatch):
    # recency_of_52_week_high, salience_theory and max_daily_return look at a window of bars per stock and
    # date. They work through the dates in blocks (in one piece the S&P 500 panel needs 11 GB for one factor):
    # the size of the block must not change a single value.
    from factorlab.factors.library.equity import price

    names = ["recency_of_52_week_high", "liquidity_confirmed_breakout", "salience_theory",
             "salience_filtered_momentum", "max_daily_return"]
    reference = compute_equity_factors(panel, names, universe_col="in_universe")
    assert reference.notna().any().all()
    n_dates = panel.index.get_level_values(0).nunique()
    assert len(price._date_blocks(n_dates, 40, 252)) == 1                       # one block at this size
    assert [(b.start, b.stop) for b in price._date_blocks(7, 3, 2)] == [(0, 7)]
    for cells in (1, 40 * 252 * 7, 40 * 252 * 100):                             # one date, seven, a hundred per block
        monkeypatch.setattr(price, "_WINDOW_BLOCK_CELLS", cells)
        blocks = price._date_blocks(n_dates, 40, 252)
        assert blocks[0].start == 0 and blocks[-1].stop == n_dates
        assert all(a.stop == b.start for a, b in zip(blocks[:-1], blocks[1:]))
        pd.testing.assert_frame_equal(compute_equity_factors(panel, names, universe_col="in_universe"), reference,
                                      check_exact=True)


def test_mohanram_score_without_an_industry_column_compares_with_the_universe(panel):
    # Before the fix the score raised KeyError on a panel without the column, although the catalogue does not
    # list it as an input: compute_equity_factors(panel) with its default names then failed on such a panel.
    no_industry = panel.drop(columns=["industry"])
    assert "mohanram_g_score" in available_equity_factors(no_industry)
    out = compute_equity_factors(no_industry, universe_col="in_universe")
    assert "mohanram_g_score" in out.columns and "industry_momentum" not in out.columns
    score = out["mohanram_g_score"]
    assert score.notna().mean() > 0.3 and score.dropna().between(0.0, 8.0).all()
    # the same as a panel whose industry is unknown for every stock
    unknown = panel.assign(industry="Unknown")
    pd.testing.assert_series_equal(score, compute_equity_factors(unknown, ["mohanram_g_score"], universe_col="in_universe")["mohanram_g_score"])


def test_dividend_yield_is_paid_on_the_traded_price_never_on_the_total_return_price():
    # A total-return price is scaled down by every dividend paid AFTER the date. A yield over it is higher for
    # the stocks that go on to pay more: it knows the dividends of the following years. The factor therefore
    # needs the unadjusted close, and is not offered on a panel without it.
    n = 600
    paid = (np.arange(n) % 63 == 10)[:, None] * np.array([[0.5, 0.5]])        # the same dividends for both stocks
    unadj = np.full((n, 2), 50.0)
    later = np.column_stack([np.ones(n), np.linspace(0.6, 1.0, n)])           # B's price is scaled by what it pays later
    full = tiny({"close": unadj * later, "close_unadj": unadj, "dividends": paid}, n, ("A", "B"))
    value = wide(full, fundamental.dividend_yield(PanelView(full)))
    assert np.allclose(value.iloc[400], [0.04, 0.04])                         # 4 x 0.50 on a price of 50, for both
    assert "dividend_yield" in available_equity_factors(full)

    adjusted_only = full.drop(columns=["close_unadj"])
    assert "dividend_yield" not in available_equity_factors(adjusted_only)
    assert "dividend_yield" not in compute_equity_factors(adjusted_only).columns
    with pytest.raises(ValueError, match="close_unadj"):
        compute_equity_factors(adjusted_only, ["dividend_yield"])

    # with splits in the panel the price is put on today's share basis: a 2-for-1 split halves price and dividend
    split = np.where(np.arange(n) >= 300, 1.0, 0.5)[:, None] * np.ones((1, 2))  # shares of the day per share of today
    raw_close = unadj / split                                                  # 100 before the split, 50 after
    with_split = tiny({"close": unadj, "close_unadj": raw_close, "split_factor": 1.0 / split, "splits": np.zeros((n, 2)),
                       "dividends": paid}, n, ("A", "B"))
    assert np.allclose(wide(with_split, fundamental.dividend_yield(PanelView(with_split))).iloc[[280, 400]], 0.04)


# ------------------------------------------------------------------- holes in a statement line and changes over a year
_FLAT = ("long_term_debt", "short_term_debt", "cash", "ppe_net", "cost_of_revenue", "depreciation", "capex",
         "current_liabilities")


def _drifting_companies(n: int = 900, k: int = 6, seed: int = 5, flat=_FLAT) -> dict:
    """Statement columns of `k` companies that grow at different rates; the lines `flat` of company 0 do not move."""
    rng = np.random.default_rng(seed)
    rates = rng.uniform(-0.10, 0.25, k)                                                    # each company its own rate
    rates[0] = -0.05                                                                       # company 0 shrinks: its leverage rises
    growth = np.exp(np.outer(np.arange(n) / 252.0, rates))
    level = rng.uniform(0.6, 1.6, k)[None, :]
    cols = {"total_assets": 1000.0, "revenue": 800.0, "cost_of_revenue": 480.0, "book_equity": 400.0, "cash": 100.0,
            "long_term_debt": 250.0, "short_term_debt": 20.0, "inventory": 80.0, "net_income": 50.0,
            "operating_cash_flow": 60.0, "current_assets": 300.0, "ppe_net": 350.0, "depreciation": 30.0, "receivables": 90.0,
            "current_liabilities": 150.0, "sga_expense": 100.0, "capex": 20.0}       # capital spending below depreciation
    tilt = {name: rng.uniform(0.7, 1.3, k)[None, :] for name in cols}                     # no two columns move alike
    out = {name: value * level * growth ** tilt[name] for name, value in cols.items()}
    for name in flat:
        out[name][:, 0] = out[name][0, 0]                                                 # flat for company 0
    out["close"] = 50.0 * growth
    out["mkt_cap"] = 1000.0 * level * growth
    return out


def test_a_line_keeps_its_last_report_up_to_the_limit_and_is_then_left_out_of_both_ends():
    line = np.array([[np.nan, 5.0], [np.nan, np.nan], [3.0, np.nan], [np.nan, 7.0], [4.0, np.nan]])
    kept = fundamental._carried(line)
    assert np.isnan(kept[:2, 0]).all() and np.array_equal(kept[2:, 0], [3.0, 3.0, 4.0])
    assert np.array_equal(kept[:, 1], [5.0, 5.0, 5.0, 7.0, 7.0])
    assert np.array_equal(fundamental._carried(line, limit=1)[:, 1], [5.0, 5.0, np.nan, 7.0, 7.0], equal_nan=True)
    assert np.array_equal(fundamental._carried(line, limit=0), line, equal_nan=True)
    assert np.array_equal(fundamental._carried(np.arange(6.0).reshape(3, 2)), np.arange(6.0).reshape(3, 2))

    year, limit = fundamental.YEAR, 100
    n = year + 400
    # 0: always reported; 1: first reported at bar 300; 2: reported up to bar 299, then gone; 3: never reported
    panel = np.full((n, 4), 8.0)
    panel[:300, 1] = np.nan
    panel[300:, 2] = np.nan
    panel[:, 3] = np.nan
    now, before = fundamental._over_the_year(panel, limit=limit)
    assert np.isnan(before[:year]).all()                                      # no year ago in the first year
    assert (now[:, 0] == 8.0).all() and (before[year:, 0] == 8.0).all()
    assert (now[:300, 1] == 0.0).all() and (now[300:, 1] == 8.0).all()        # zero before its first report
    assert (before[year:300 + year, 1] == 0.0).all() and (before[300 + year:, 1] == 8.0).all()
    assert (now[:300 + limit, 2] == 8.0).all() and (now[300 + limit:, 2] == 0.0).all()
    assert (before[year:300 + limit, 2] == 8.0).all() and (before[300 + limit:, 2] == 0.0).all()   # out of both ends at once
    assert (now[:, 3] == 0.0).all() and (before[year:, 3] == 0.0).all()
    # a quantity that has no zero reading (depreciation): missing instead
    now, before = fundamental._over_the_year(panel, absent=np.nan, limit=limit)
    assert np.isnan(now[300 + limit:, 2]).all() and np.isnan(before[300 + limit:, 2]).all() and np.isnan(now[:, 3]).all()


_LINES = [
    ("composite_debt_issuance", "long_term_debt"), ("composite_debt_issuance", "short_term_debt"),
    ("asset_turnover_change", "long_term_debt"), ("asset_turnover_change", "short_term_debt"),
    ("asset_turnover_change", "cash"),
    ("stakeholder_payout_yield", "long_term_debt"), ("stakeholder_payout_yield", "short_term_debt"),
    ("stakeholder_payout_yield", "cash"),
    ("beneish_m_score", "ppe_net"), ("beneish_m_score", "long_term_debt"), ("beneish_m_score", "current_liabilities"),
    ("balance_sheet_runway_delta", "long_term_debt"), ("balance_sheet_runway_delta", "short_term_debt"),
    ("balance_sheet_runway_delta", "cash"),
    ("operating_cash_roic_momentum", "long_term_debt"), ("operating_cash_roic_momentum", "short_term_debt"),
    ("operating_cash_roic_momentum", "cash"), ("operating_cash_roic_momentum", "depreciation"),
    ("operating_cash_roic_momentum", "capex"),
]


@pytest.mark.parametrize("length", [120, 440])
@pytest.mark.parametrize("factor, missing", _LINES + [("inventory_productivity", "cost_of_revenue"),
                                                      ("piotroski_f", "long_term_debt")])
def test_a_hole_in_a_statement_line_is_not_a_change_over_the_year(factor, missing, length):
    # Company 0 reports an unchanged amount on the line, except that the line is absent from the data for 120
    # bars (a tag past the staleness limit of the data layer) or 440 (a tag left out of two annual reports in a
    # row). Its true figures are those of the complete panel, so every factor of change over the year must read
    # what it reads there. A missing value counted as zero made the debt of an unchanged company fall by nine
    # tenths and come back.
    n, tickers = 1100, tuple("ABCDEF")
    columns = _drifting_companies(n, len(tickers))
    complete = tiny(columns, n, tickers)
    holed_columns = dict(columns)
    holed_columns[missing] = columns[missing].copy()
    holed_columns[missing][300:300 + length, 0] = np.nan
    holed = tiny(holed_columns, n, tickers)
    function = getattr(fundamental, factor)
    want, got = function(PanelView(complete)), function(PanelView(holed))
    assert np.isfinite(want[560:, 0]).all()                                   # the comparison is not empty
    if factor == "inventory_productivity":
        # another kind of hole: the factor falls back on revenue, at both dates. Company 0's revenue is not flat,
        # so the reading differs from the one on cost of revenue, but it is a growth rate of one measure: small.
        assert np.isfinite(got[:, 0]).sum() == np.isfinite(want[:, 0]).sum()
        assert np.nanmax(np.abs(got[:, 0])) < 0.30                            # cost / revenue against itself gave 0.51
        return
    assert np.array_equal(np.isfinite(got), np.isfinite(want))
    if factor == "piotroski_f":
        # the sign of lower leverage is not given where the line is missing at one of the two dates: at most one
        # point less than with complete data, never one more, and the same score once both dates are reported
        touched = np.zeros(n, dtype=bool)
        touched[300:300 + length + 252] = True
        assert np.array_equal(got[~touched], want[~touched], equal_nan=True) and np.array_equal(got[:, 1:], want[:, 1:], equal_nan=True)
        gap = (want - got)[touched, 0]
        assert set(np.unique(gap[np.isfinite(gap)])) <= {0.0, 1.0}
        return
    assert np.allclose(got, want, equal_nan=True, atol=1e-12)


@pytest.mark.parametrize("factor, missing", _LINES)
def test_a_line_that_leaves_for_good_is_carried_two_years_and_then_left_out_of_both_ends(factor, missing):
    # Company 0 reports an unchanged amount on one line, and the line leaves the data at bar 400 for good; every
    # other line of the company moves. For two years the factor reads what it reads on complete data. After
    # that it reads what it reads for a company that never reported the line: the amount is out of both ends
    # of the year at once, so nothing looks repaid, and an amount last seen years ago is not in the level.
    n, tickers, left = 1500, tuple("ABCDEF"), 400
    out = left + fundamental.CARRY                                            # first bar on which the line is left out
    # (the depreciation index of the M-score is 1, no change, where PPE is missing: its inputs are held flat here)
    flat = (missing, "depreciation") if (factor, missing) == ("beneish_m_score", "ppe_net") else (missing,)
    columns = _drifting_companies(n, len(tickers), flat=flat)
    gone, never = dict(columns), dict(columns)
    gone[missing], never[missing] = columns[missing].copy(), columns[missing].copy()
    gone[missing][left:, 0] = np.nan
    never[missing][:, 0] = np.nan
    function = getattr(fundamental, factor)
    complete, got, absent = (function(PanelView(tiny(c, n, tickers))) for c in (columns, gone, never))
    assert np.isfinite(complete[fundamental.YEAR:, 0]).all() and np.isfinite(absent[out:, 0]).all()
    assert np.allclose(got[:out], complete[:out], equal_nan=True, atol=1e-12)
    assert np.allclose(got[out:], absent[out:], equal_nan=True, atol=1e-12)
    if factor != "stakeholder_payout_yield":                                  # a sum of changes: an unchanged line adds nothing
        assert np.abs(complete[out:, 0] - absent[out:, 0]).max() > 1e-3       # the two readings do differ


@pytest.mark.parametrize("factor, missing", _LINES)
def test_a_line_counts_as_zero_before_its_first_report(factor, missing):
    # Company 0 first reports the line at bar 300. Until then the amount is zero (against net borrowing a first
    # report of debt is debt raised), so the factor reads what it reads with zeros there.
    n, tickers = 900, tuple("ABCDEF")
    columns = _drifting_companies(n, len(tickers), flat=())
    late, zero = dict(columns), dict(columns)
    late[missing], zero[missing] = columns[missing].copy(), columns[missing].copy()
    late[missing][:300, 0] = np.nan
    zero[missing][:300, 0] = 0.0
    function = getattr(fundamental, factor)
    got, want = function(PanelView(tiny(late, n, tickers))), function(PanelView(tiny(zero, n, tickers)))
    assert np.isfinite(got[fundamental.YEAR:, 0]).all()
    if missing in ("depreciation", "capex"):
        # no zero reading for these two: where one is not reported the maintenance outlay is taken from the other
        assert np.abs(got - want)[fundamental.YEAR:300, 0].max() > 1e-3
        assert np.allclose(got[300 + fundamental.YEAR:], want[300 + fundamental.YEAR:], atol=1e-12)
        return
    if (factor, missing) == ("beneish_m_score", "ppe_net"):
        # the depreciation index is 1 (no change) where PPE is missing and not where it is zero: leave it out
        columns = {**columns, "depreciation": np.zeros_like(columns["depreciation"])}
        late, zero = {**late, "depreciation": columns["depreciation"]}, {**zero, "depreciation": columns["depreciation"]}
        got, want = function(PanelView(tiny(late, n, tickers))), function(PanelView(tiny(zero, n, tickers)))
    assert np.allclose(got, want, equal_nan=True, atol=1e-12)


@pytest.mark.parametrize("factor", sorted({name for name, _ in _LINES} | {"inventory_productivity", "piotroski_f"}))
def test_the_value_on_a_date_does_not_depend_on_where_the_panel_starts(factor):
    # The daily run loads a few years of history and the research panel many: the two must agree on a date.
    # A value reads the last YEAR + CARRY bars, so a panel that starts 300 bars later agrees from there on,
    # whatever happened to the lines before its first bar.
    n, tickers, start = 1500, tuple("ABCDEF"), 300
    columns = _drifting_companies(n, len(tickers), flat=())
    columns["long_term_debt"][100:, 0] = np.nan                               # left before the short panel starts
    columns["ppe_net"][280:, 0] = np.nan
    columns["short_term_debt"][250:700, 1] = np.nan                           # a hole that the short panel starts in
    columns["current_liabilities"][200:400, 1] = np.nan
    columns["cash"][:500, 2] = np.nan                                         # first reported after the start
    columns["depreciation"][150:, 3] = np.nan
    columns["capex"][290:900, 4] = np.nan
    columns["cost_of_revenue"][260:340, 5] = np.nan
    function = getattr(fundamental, factor)
    long = function(PanelView(tiny(columns, n, tickers)))
    short = function(PanelView(tiny({name: values[start:] for name, values in columns.items()}, n - start, tickers)))
    settled = start + fundamental.YEAR + fundamental.CARRY
    assert np.isfinite(long[settled:]).mean() > 0.9
    assert np.allclose(long[settled:], short[settled - start:], equal_nan=True, atol=1e-12)


def test_a_first_report_of_debt_is_an_issue_and_a_vanished_line_is_not_a_repayment():
    # Against net borrowing from the cash-flow statement (S&P 500, 2013 to 2026) a debt line that appears for the
    # first time is debt raised, and one that drops out of the data is not debt repaid.
    n = 1200                                                                  # past the limit of the carry (bar 904)
    base = {"close": 50.0, "mkt_cap": 1000.0, "total_assets": 1000.0, "book_equity": 400.0, "revenue": 800.0,
            "short_term_debt": 20.0}
    columns = {name: np.full((n, 2), value) for name, value in base.items()}
    debt = np.full((n, 2), 250.0)
    debt[:400, 0] = np.nan                                                    # A borrows for the first time at bar 400
    debt[400:, 1] = np.nan                                                    # B's line drops out of the data at bar 400
    columns["long_term_debt"] = debt
    panel = tiny(columns, n, ("A", "B"))
    issuance = fundamental.composite_debt_issuance(PanelView(panel))
    assert np.allclose(issuance[400:652, 0], np.log(270.0 / 20.0))            # 20 of debt a year ago, 270 now
    assert np.allclose(issuance[652:, 0], 0.0)
    assert np.allclose(issuance[252:, 1], 0.0)                                # it read log(20 / 270) = -2.6 for a year
    turnover = fundamental.asset_turnover_change(PanelView(panel))
    assert np.allclose(turnover[252:, 1], 0.0)
    # the F-score's sign of lower leverage is not met by a line that vanishes, nor by a first borrowing
    score = fundamental.piotroski_f(PanelView(tiny({**columns, "net_income": np.full((n, 2), 50.0),
                                                    "operating_cash_flow": np.full((n, 2), 60.0)}, n, ("A", "B"))))
    assert np.ptp(score[252:, 1]) == 0.0 and np.ptp(score[252:, 0]) == 0.0


def _plain_reading(panel: pd.DataFrame) -> dict:
    """
    Six comparisons over the year written out for a panel in which no line drops out once it is reported (and
    without dividends): every level as it is reported on the day, a line not reported yet counting as zero, and
    a year ago the same level 252 rows earlier.
    """
    v = PanelView(panel)
    zero, known = np.nan_to_num, np.isfinite

    def back(x):
        return lagged(x, fundamental.YEAR)

    lt, st, cash = (v.optional(name) for name in ("long_term_debt", "short_term_debt", "cash"))
    assets, equity, sales, firm = v.wide("total_assets"), v.wide("book_equity"), v.wide("revenue"), ~v.financial
    debt, money, out = zero(lt) + zero(st), zero(cash), {}

    # log growth of the debt, padded with 1% of the assets where one end is zero
    owed = np.where(firm & (known(lt) | known(st)), debt, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        padded = np.log((owed + 0.01 * assets) / (back(owed) + 0.01 * back(assets)))
        growth = np.where((owed > 0.0) & (back(owed) > 0.0), np.log(owed / back(owed)), padded)
    out["composite_debt_issuance"] = np.clip(np.where((owed == 0.0) & (back(owed) == 0.0), 0.0, growth), -3.0, 3.0)

    # sales over net operating assets
    turnover = np.where(firm, np.clip(ratio(sales, debt + equity - money), 0.0, 20.0), np.nan)
    out["asset_turnover_change"] = turnover - back(turnover)

    # no dividends: minus the share issuance, minus the rise in net debt over the capitalization
    net_debt = debt - money
    out["stakeholder_payout_yield"] = np.where(
        known(back(assets)), -fundamental.net_stock_issuance(v) - zero(ratio(net_debt - back(net_debt), v.cap)), np.nan)

    # cash return on invested capital: its level and its change, standardized and averaged
    upkeep = np.minimum(np.maximum(v.optional("depreciation"), 0.0), np.abs(v.optional("capex")))
    capital = np.maximum(equity + debt - money, 0.25 * assets)
    croic = np.where(firm, np.clip(ratio(v.wide("operating_cash_flow") - upkeep, capital), -1.5, 2.0), np.nan)
    z_level, z_change = cs_zscore(croic, v.member), cs_zscore(croic - back(croic), v.member)
    blend = np.where(known(z_level) & known(z_change), 0.5 * (z_level + z_change), z_level)
    z = cs_zscore(blend, v.member)
    out["operating_cash_roic_momentum"] = np.where(known(z), z, blend)

    # net cash over assets and the current ratio (book equity over assets where there is none): their changes
    covered = firm & (known(lt) | known(st) | known(cash))
    net_cash = np.where(covered, np.clip(ratio(money - debt, assets), -2.0, 2.0), np.nan)
    ca, cl = v.optional("current_assets"), v.optional("current_liabilities")
    current = np.where(firm & known(ca) & known(cl) & (cl > 0.0), np.clip(ratio(ca, cl), 0.0, 6.0), np.nan)
    equity_ratio = np.where(firm, np.clip(ratio(equity, assets), -1.0, 1.0), np.nan)
    z_cash, z_current, z_equity = (cs_zscore(x - back(x), v.member) for x in (net_cash, current, equity_ratio))
    z_liquid = np.where(known(current - back(current)), z_current, z_equity)
    blend = np.where(known(z_cash) & known(z_liquid), 0.5 * (z_cash + z_liquid), np.where(known(z_cash), z_cash, z_liquid))
    z = cs_zscore(blend, v.member)
    out["balance_sheet_runway_delta"] = np.where(known(z), z, blend)

    # the M-score: the two indices that read these lines, added to the score of a panel without them (index 1)
    def index(level):
        change = ratio(level, back(level))
        return np.where(known(change), np.clip(change, 0.25, 4.0), 1.0)

    soft = np.where(known(ca), 1.0 - ratio(ca + zero(v.optional("ppe_net")), assets), np.nan)
    leverage = ratio(np.where(known(cl) | known(lt), zero(cl) + zero(lt), np.nan), assets)
    without = panel.drop(columns=["current_assets", "current_liabilities", "long_term_debt"])
    out["beneish_m_score"] = (fundamental.beneish_m_score(PanelView(without))
                              + 0.404 * (index(np.where(soft > 0.0, soft, np.nan)) - 1.0) - 0.327 * (index(leverage) - 1.0))
    return out


def test_where_no_line_drops_out_a_year_ago_is_the_same_level_252_rows_earlier():
    # The comparisons over the year rebuild the level of a year ago from the lines as they stood then (see
    # `_over_the_year`). Where no line drops out that level is the level of the day, 252 rows earlier: every
    # input of it, the financial label and the coverage included. Each factor is checked against its
    # definition written out, on companies whose lines all move.
    n, tickers = 900, tuple("ABCDEFGH")
    columns = _drifting_companies(n, len(tickers), flat=())
    label = np.full((n, len(tickers)), "Industrials", dtype=object)
    label[500:, 0] = "Financials"                                             # A becomes a financial company at bar 500
    label[:500, 1] = "Financials"                                             # B stops being one
    columns["industry"] = label
    for name, first, company in (("long_term_debt", 400, 2), ("short_term_debt", 400, 2),          # C: no debt line before
                                 ("long_term_debt", 450, 3), ("short_term_debt", 450, 3), ("cash", 450, 3),   # D: nor cash
                                 ("long_term_debt", 350, 4), ("current_liabilities", 350, 4)):     # E: no leverage line
        columns[name][:first, company] = np.nan
    # F holds more cash than its capital: the floor of a quarter of the assets under the cash return binds
    columns["cash"][:, 5] = (columns["book_equity"] + columns["long_term_debt"] + columns["short_term_debt"]
                             - 0.1 * columns["total_assets"])[:, 5]
    # G spends more on capital than it writes off: its upkeep is the depreciation, today's and the one of a year ago
    columns["capex"][:, 6] = 1.6 * columns["depreciation"][:, 6]
    panel = tiny(columns, n, tickers)
    year = fundamental.YEAR
    for name, want in _plain_reading(panel).items():
        got = getattr(fundamental, name)(PanelView(panel))
        assert np.isfinite(want[year:]).mean() > 0.6 and np.nanstd(want[year:]) > 1e-3, name       # a comparison with content
        np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-9, equal_nan=True, err_msg=name)


def test_the_leverage_index_is_one_where_neither_of_its_lines_is_reported_on_the_day_or_a_year_earlier():
    # The M-score sets an index to 1 (no change) where its inputs are not reported. For the leverage that is
    # decided by what is reported on the day, at each end of the year: a filing with neither current
    # liabilities nor long-term debt has no leverage, on that day and as the base a year later. Coverage is
    # what it was before the lines were read at both ends together.
    n, tickers, year = 1000, tuple("ABCDEF"), fundamental.YEAR
    columns = _drifting_companies(n, len(tickers), flat=())
    columns["long_term_debt"][:, 0] *= np.linspace(1.0, 3.0, n)               # the leverage of company 0 rises
    holed = {**columns, "current_liabilities": columns["current_liabilities"].copy(),
             "long_term_debt": columns["long_term_debt"].copy()}
    holed["current_liabilities"][500:530, 0] = np.nan
    holed["long_term_debt"][500:530, 0] = np.nan
    without = {name: values for name, values in columns.items() if name not in ("current_liabilities", "long_term_debt")}
    complete, got, flat = (fundamental.beneish_m_score(PanelView(tiny(c, n, tickers))) for c in (columns, holed, without))
    no_base = np.zeros(n, dtype=bool)
    no_base[500:530] = no_base[500 + year:530 + year] = True
    assert np.allclose(got[no_base, 0], flat[no_base, 0], atol=1e-12)         # the index is 1 there
    assert np.abs(complete - flat)[no_base, 0].min() > 1e-3                   # and is not 1 on complete data
    rest = ~no_base
    rest[:year] = False
    assert np.allclose(got[rest], complete[rest], atol=1e-12) and np.allclose(got[:, 1:], complete[:, 1:], equal_nan=True, atol=1e-12)


def test_a_hole_of_two_years_is_bridged_and_a_longer_one_is_read_as_a_first_report_for_a_while():
    # The limit of the carry is two years (504 bars): a line that returns within it reads as it does on complete
    # data, on every bar. A hole of 600 bars is longer. From bar `hole + 504` to the return the line is left out
    # of both ends, as for a company that never reported it. After the return the year ago of the bars from
    # `hole + 756` to `return + 252` falls where the line was left out: there it reads as reported for the first
    # time (the whole amount raised), which is what any return read for a whole year before the lines were read
    # at both ends together. On the S&P 500 one closing hole in six of long-term debt and one in four of the
    # current portion of debt is that long.
    assert fundamental.CARRY == 2 * fundamental.YEAR == 504
    n, tickers, start, year = 1500, tuple("ABCDEF"), 300, fundamental.YEAR
    columns = _drifting_companies(n, len(tickers))

    def without(rows) -> pd.DataFrame:
        line = columns["long_term_debt"].copy()
        line[rows, 0] = np.nan
        return tiny({**columns, "long_term_debt": line}, n, tickers)

    for name in ("composite_debt_issuance", "asset_turnover_change", "stakeholder_payout_yield"):
        function = getattr(fundamental, name)
        complete, never = function(PanelView(tiny(columns, n, tickers))), function(PanelView(without(slice(None))))
        for length in (504, 600):
            back = start + length                                             # the bar on which the line returns
            got, first = function(PanelView(without(slice(start, back)))), function(PanelView(without(slice(0, back))))
            left_out, as_new = slice(start + fundamental.CARRY, back), slice(start + fundamental.CARRY + year, back + year)
            want = complete.copy()
            want[left_out], want[as_new] = never[left_out], first[as_new]
            assert np.allclose(got, want, equal_nan=True, atol=1e-12), (name, length)
            if length > fundamental.CARRY:
                assert np.abs(got - complete)[as_new, 0].min() > 0.05, (name, length)
            else:
                assert np.array_equal(want, complete, equal_nan=True)         # nothing to leave out: bridged on every bar
        if name == "composite_debt_issuance":                                 # 20 on the current portion, 250 on the line
            assert np.allclose(got[as_new, 0], np.log(270.0 / 20.0), atol=1e-3) and as_new.stop - as_new.start == 96
