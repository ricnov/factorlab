"""Small worlds for the tests of the private account: assets with a risk model, and markets with a price history."""
import numpy as np
import pandas as pd

from factorlab.analytics import factor_day
from factorlab.data.markets import EUROZONE_LARGE_CAP, US_SECTOR_LEADERS_50
from factorlab.portfolio.account import (
    UCITS_FUNDS,
    AccountData,
    IndexFund,
    MarketData,
    PurchaseTaxes,
    Sleeve,
    build_account_risk,
    index_weights,
    look_through,
)
from factorlab.risk import FactorRiskModel, simulate_factor_panel


def small_world(n_us, n_eu, seed=0, skill=0.01, price_range=(20.0, 400.0)):
    """Asset table and account risk of ``n_us`` dollar shares, ``n_eu`` euro shares and two funds on each market."""
    rng = np.random.default_rng(seed)
    sleeves, rows = [], []
    for key, ccy, n in (("us", "USD", n_us), ("eurozone", "EUR", n_eu)):
        names = [f"U{i}" if key == "us" else f"E{i}.DE" for i in range(n)]
        load = np.c_[1 + 0.25 * rng.standard_normal(n), 0.3 * rng.standard_normal((n, 4))]
        cov = load @ np.diag([0.16**2] + [0.05**2] * 4) @ load.T + np.diag(rng.uniform(0.15, 0.35, n) ** 2)
        cap = pd.Series(np.exp(1.2 * rng.standard_normal(n)), names)
        market_fund, part_fund = ("SPX.MI", "SEC.MI") if key == "us" else ("ESX.DE", "SEC.DE")
        part = cap.copy()
        part.iloc[max(n // 3, 1):] = 0.0
        funds = {market_fund: cap, part_fund: part}
        sleeves.append(Sleeve(key, ccy, 0.7 if key == "us" else 0.3, pd.DataFrame(cov, names, names), cap, funds))
        alpha = rng.standard_normal(n) * skill
        alpha -= float((cap / cap.sum()).to_numpy() @ alpha)
        lo, hi = price_range
        for i, t in enumerate(names):
            rows.append((t, rng.uniform(lo, hi), False, ccy, alpha[i], 0.01 * rng.uniform(), 0.0003, 0.0))
        rows.append((market_fund, rng.uniform(lo, hi), True, "EUR", 0.0, 0.0, 0.0003, 0.0))
        rows.append((part_fund, rng.uniform(lo, hi), True, "EUR", float((part / part.sum()).to_numpy() @ alpha), 0.0, 0.0006, 0.0))
    cols = ["ticker", "price", "is_fund", "currency", "alpha", "drag", "half_spread", "purchase_tax"]
    root = np.linalg.cholesky(np.array([[1.0, 0.7, 0.1], [0.7, 1.0, 0.0], [0.1, 0.0, 1.0]]))
    macro = pd.DataFrame(rng.standard_normal((800, 3)) @ root.T * [0.01, 0.011, 0.005], columns=["us", "eurozone", "FX:USD"])
    return pd.DataFrame(rows, columns=cols).set_index("ticker"), build_account_risk(sleeves, macro)


def market_world(seed=0, days=520, ic=0.0, vol=0.014, start="2024-01-02"):
    """An :class:`AccountData` of the 50 US and 50 euro shares with simulated prices and every fund of the menu."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=days)
    common = rng.standard_normal((days, 2)) @ np.linalg.cholesky([[1, 0.6], [0.6, 1]]).T * 0.009 + 0.0003
    markets = []
    for j, (mk, ccy) in enumerate(((US_SECTOR_LEADERS_50, "USD"), (EUROZONE_LARGE_CAP, "EUR"))):
        cols, n = list(mk.tickers), len(mk.tickers)
        beta = 1 + 0.2 * rng.standard_normal(n)
        eps = rng.standard_normal((days, n)) * vol
        z = np.zeros((days, n))
        z[0], rho = rng.standard_normal(n), np.exp(-0.02)
        for t in range(1, days):
            z[t] = rho * z[t - 1] + np.sqrt(1 - rho**2) * rng.standard_normal(n)
        r = common[:, [j]] * beta + eps
        r[1:] += ic * vol * z[:-1]
        ret = pd.DataFrame(r, dates, cols)
        close = 100 * (1 + ret).cumprod() * np.exp(0.5 * rng.standard_normal(n))
        cov = pd.DataFrame((np.outer(beta, beta) * 0.009**2 + np.eye(n) * vol**2) * 252, cols, cols)
        score = pd.DataFrame(z, dates, cols)
        over = (1 - np.exp(-0.02 * 126)) / (1 - np.exp(-0.02))
        markets.append(
            MarketData(
                key="us" if j == 0 else "eurozone",
                currency=ccy,
                close=close,
                ret=ret,
                size=close * np.exp(rng.standard_normal(n)),
                member=pd.DataFrame(True, dates, cols),
                alpha=lambda day, s=score: ic * vol * s.loc[:day].iloc[-1] * over,
                covariance=lambda day, c=cov: c,
                half_spread=pd.DataFrame(0.0004, dates, cols),
                names=dict(mk.names),
                sectors=dict(mk.sectors),
                countries={t: mk.country_of(t) for t in cols},
                nasdaq100=(lambda day: ["AAPL", "MSFT", "NVDA", "AVGO", "META", "GOOGL", "AMZN"]) if j == 0 else None,
            )
        )
    fx = pd.Series(1.08 * np.exp(np.cumsum(rng.standard_normal(days) * 0.004)), dates)
    fund_ret = {}
    for t, f in UCITS_FUNDS.items():
        m = markets[0 if f.market == "us" else 1]
        inside = look_through(
            f, m.size.iloc[0] / m.size.iloc[0].sum(), m.sectors, m.countries, m.nasdaq100(dates[0]) if m.nasdaq100 else None
        )
        r = m.ret[inside.index] @ inside
        if f.market == "us":
            r = (1 + r) * (fx.shift(1) / fx).fillna(1.0) - 1
        fund_ret[t] = r + rng.standard_normal(days) * 0.0005
    fund_ret = pd.DataFrame(fund_ret)
    return AccountData(
        markets, 100 * (1 + fund_ret).cumprod(), fund_ret, pd.DataFrame({"USD": fx}), {"us": 0.7, "eurozone": 0.3},
        taxes=PurchaseTaxes.of_market(EUROZONE_LARGE_CAP),
    )


def factor_world(seed=0, days=420, names=40, ic=0.0, expense=0.0):
    """
    Two markets whose returns come from known factors, each with a fitted risk model, two core funds and a sector fund.

    Returns the :class:`AccountData` and the truth: the specific returns of every share, by day. The core funds follow the
    index of their market exactly, less ``expense`` a year; ``SECT.MI`` holds the first industry of the US.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=days)
    fx = pd.Series(1.08 * np.exp(np.cumsum(rng.standard_normal(days) * 0.004)), dates)
    markets, truth = [], []
    for key, ccy in (("us", "USD"), ("eurozone", "EUR")):
        panel, facts = simulate_factor_panel(
            n_dates=days, n_assets=names, n_industries=3, n_countries=0 if key == "us" else 2, seed=10 * seed + len(markets), ic=ic, start=str(dates[0].date()),
        )
        label = {t: f"U{t[1:]}" if key == "us" else f"E{t[1:]}.DE" for t in panel.index.get_level_values(1).unique()}
        panel = panel.rename(index=label, level=1)
        model = FactorRiskModel(
            style_factors=["style0", "style1", "style2"], industry_col="industry", country_col=None if key == "us" else "country", weight_col="mkt_cap", return_col="ret",
        ).fit(panel)
        ret, cols = panel["ret"].unstack(), list(label.values())
        ret = ret[cols]
        paid = pd.DataFrame(0.0, dates, cols)
        paid.iloc[63::63, ::2] = 0.006                     # every other share pays a dividend four times a year
        score, risk = panel["signal"].unstack()[cols], pd.Series(np.asarray(facts["specific_vol"]), cols)
        markets.append(
            MarketData(
                key=key, currency=ccy, close=50.0 * (1.0 + (ret.fillna(0.0) - paid)).cumprod(), ret=ret, size=panel["mkt_cap"].unstack()[cols],
                member=pd.DataFrame(True, dates, cols),
                alpha=lambda day, s=score, v=risk: ic * v * s.loc[:day].iloc[-1] * 10.0,
                covariance=lambda day, m=model: m.covariance(max(pd.Timestamp(day), m.first_date()), on_missing="drop") * 252.0,
                half_spread=pd.DataFrame(0.0004, dates, cols), names={t: t for t in cols}, sectors=panel["industry"].groupby(level=1).last().to_dict(),
                countries={t: "United States" if key == "us" else "Germany" for t in cols}, factor_day=lambda day, m=model: factor_day(m, day),
            )
        )
        truth.append(pd.DataFrame(np.asarray(facts["specific_returns"]), dates, cols))
    funds = {
        "VUAA.MI": IndexFund("VUAA.MI", "US", "us", "all", expense, 0.15, True), "CSSX5E.MI": IndexFund("CSSX5E.MI", "Euro area", "eurozone", "all", expense, 0.1, True),
        "SECT.MI": IndexFund("SECT.MI", "US sector", "us", "sector:IND00", expense, 0.15),
    }
    fund_ret = {}
    for t, f in funds.items():
        m = markets[0 if f.market == "us" else 1]
        inside = pd.DataFrame({d: look_through(f, index_weights(m, d), m.sectors, m.countries) for d in dates}).T.reindex(columns=m.ret.columns).fillna(0.0)
        r = (inside.shift(1) * m.ret).sum(axis=1)
        fund_ret[t] = (r if f.market != "us" else (1.0 + r) * (fx.shift(1) / fx).fillna(1.0) - 1.0) - expense / 252.0
    fund_ret = pd.DataFrame(fund_ret)
    data = AccountData(markets, 100.0 * (1.0 + fund_ret).cumprod(), fund_ret, pd.DataFrame({"USD": fx}), {"us": 0.6, "eurozone": 0.4}, funds=funds)
    return data, pd.concat(truth, axis=1)
