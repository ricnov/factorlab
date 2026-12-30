"""
A simulated stock market with every column the equity factor catalogue reads.

For tests, documentation and the offline mode of the examples: no network, a few tenths of a second. One
effect can be planted, so that a research pipeline can be checked against a known answer: stocks with a high
gross profit over assets earn ``premium`` more per day and per cross-sectional standard deviation. Everything
else (momentum, value, the filing measures) is noise by construction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["simulate_equity_panel"]


def simulate_equity_panel(
    n_dates: int = 900,
    n_assets: int = 80,
    n_industries: int = 6,
    seed: int = 0,
    premium: float = 0.0,
    start: str = "2019-01-01",
    quarter: int = 63,
) -> pd.DataFrame:
    """
    Daily prices, volumes, quarterly fundamentals and filing columns of ``n_assets`` stocks.

    Parameters
    ----------
    n_dates, n_assets, n_industries : int
        Business days, stocks, and industries the stocks are spread over.
    seed : int
        Seed of the random generator.
    premium : float
        Daily return per standard deviation of gross profit over assets (as known the day before). Zero
        (default) makes every factor noise; 0.001 is a strong effect, about 25% a year between the best and
        the worst fifth.
    start : str
        First date.
    quarter : int
        Bars between two reports of a company. Companies report on different days.

    Returns
    -------
    pd.DataFrame
        Indexed by ``(date, ticker)``: ``open``, ``high``, ``low``, ``close`` (total return), ``ret``,
        ``volume``, ``dollar_volume``, ``mkt_cap``, ``industry``, ``in_universe``, ``dividends``, the
        fundamentals of the SEC concepts (trailing-year flows and latest balance-sheet values, changing on the
        day of a report), ``net_income_fiscal_period`` and ``revenue_fiscal_period``, ``earnings_announcement``
        and the filing columns (``filing_tag_change``, ``filing_restatement_share``, ``filing_delay_change``,
        ``filing_benford_deviation``, ``sec_red_flags``) and the short selling columns of
        :func:`factorlab.data.sources.finra.finra_short_panel` (``short_volume``, ``short_total_volume``,
        ``short_interest``, ``short_interest_settlement``: a report every 10 bars, shown 8 bars after its
        settlement date), those of :func:`factorlab.data.sources.sec_insiders.insider_panel` (``insider_buys``,
        ``insider_sales``, ``insider_silent_sellers``, ``insider_silent_buyers``) and those of
        :func:`factorlab.data.sources.sec_13f.fund_ownership_panel` (``fund_ownership``, ``fund_ownership_usual``,
        ``fund_conviction``, ``ownership_breadth_change``, ``fund_holdings_period``: a new quarter every 63 bars). The short
        selling and the ownership columns are noise and come from random streams of their own, so the other columns are the
        same as before they were added.
    """
    if n_dates < 2 or n_assets < 2 or n_industries < 1 or quarter < 2:
        raise ValueError("n_dates, n_assets and quarter must be at least 2, n_industries at least 1.")
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_dates)
    tickers = [f"S{i:03d}" for i in range(n_assets)]
    days = np.arange(n_dates)[:, None]
    offset = (np.arange(n_assets) * 7) % quarter                    # the day of the quarter each company reports
    report = (days + quarter - offset[None, :]) // quarter          # report number in force on each day
    n_reports = int(report.max()) + 1
    columns = np.arange(n_assets)[None, :]

    def steps(level: np.ndarray, noise: float, drift: float = 0.01) -> np.ndarray:
        path = level[None, :] * np.exp(np.cumsum(rng.normal(drift, noise, (n_reports, n_assets)), axis=0))
        return path[report, columns]

    shares = rng.uniform(1e8, 1e9, n_assets)
    assets = steps(shares * 30, 0.03)
    revenue = steps(shares * 20, 0.04)
    margin = np.clip(rng.uniform(0.2, 0.6, n_assets)[None, :] + steps(np.ones(n_assets), 0.02, 0.0) * 0.05 - 0.05, 0.05, 0.9)
    cost = revenue * (1.0 - margin)
    research = np.where(np.arange(n_assets)[None, :] % 2 == 1, revenue * 0.05, np.nan)      # half the companies do research
    selling, depreciation = revenue * 0.1, revenue * 0.04
    operating_income = revenue - cost - selling - np.nan_to_num(research) - depreciation     # the lines add up

    profitability = (revenue - cost) / assets
    z = (profitability - profitability.mean(axis=1, keepdims=True)) / profitability.std(axis=1, keepdims=True)
    market = rng.normal(0.0003, 0.01, (n_dates, 1))
    industry = np.arange(n_assets) % n_industries
    shocks = rng.normal(0.0, 0.004, (n_dates, n_industries))[:, industry]
    ret = rng.uniform(0.5, 1.5, n_assets)[None, :] * market + shocks + rng.normal(0.0, 0.015, (n_dates, n_assets))
    ret[1:] += float(premium) * z[:-1]
    ret[0] = 0.0
    close = 50.0 * np.exp(np.cumsum(np.log1p(np.clip(ret, -0.9, None)), axis=0))
    opening = np.vstack([close[:1], close[:-1]]) * np.exp(rng.normal(0.0, 0.006, (n_dates, n_assets)))
    high = np.maximum(opening, close) * (1.0 + np.abs(rng.normal(0.0, 0.003, (n_dates, n_assets))))
    low = np.minimum(opening, close) * (1.0 - np.abs(rng.normal(0.0, 0.003, (n_dates, n_assets))))
    volume = rng.lognormal(14.0, 0.5, (n_dates, n_assets))
    announced = (days % quarter == offset[None, :]).astype(float)
    # the fiscal period a report covers ended 30 days before the report came out
    calendar = pd.bdate_range(end=dates[0], periods=quarter + 1)[:-1].append(dates).to_numpy()
    period = calendar[days - ((days - offset[None, :]) % quarter) + quarter] - np.timedelta64(30, "D")

    data = {
        "open": opening, "high": high, "low": low, "close": close, "close_unadj": close, "ret": ret, "volume": volume,
        "dollar_volume": volume * close, "mkt_cap": close * shares[None, :],
        "dividends": np.where(days % quarter == (offset[None, :] + 5) % quarter, 0.3, 0.0),
        "total_assets": assets, "revenue": revenue, "cost_of_revenue": cost, "gross_profit": revenue - cost,
        "sga_expense": selling, "rd_expense": research,
        "net_income": steps(shares * 2, 0.1), "book_equity": assets * 0.4,
        "operating_cash_flow": steps(shares * 2.5, 0.1), "operating_income": operating_income, "capex": revenue * 0.05,
        "depreciation": depreciation, "cash": assets * 0.1, "long_term_debt": steps(shares * 6, 0.05),
        "short_term_debt": assets * 0.02, "goodwill": assets * 0.05, "receivables": steps(shares * 2, 0.05),
        "inventory": steps(shares * 1.5, 0.05), "payables": steps(shares * 1.0, 0.05),
        "deferred_revenue": steps(shares * 0.5, 0.05), "current_assets": steps(shares * 9, 0.05),
        "current_liabilities": steps(shares * 5, 0.05), "dividends_paid": revenue * 0.02, "buybacks": revenue * 0.03,
        "stock_issued": revenue * 0.005, "debt_issued": revenue * 0.02, "debt_repaid": revenue * 0.015,
        "earnings_announcement": announced,
        "filing_tag_change": steps(np.full(n_assets, 0.1), 0.2, 0.0),
        "filing_restatement_share": steps(np.full(n_assets, 0.05), 0.2, 0.0),
        "filing_delay_change": np.round(steps(np.ones(n_assets), 0.5, 0.0) - 1.0),
        "filing_benford_deviation": steps(np.full(n_assets, 0.01), 0.1, 0.0),
        "sec_red_flags": (rng.random((n_dates, n_assets)) > 0.97).astype(float),
    }
    re_rng = np.random.default_rng(int(seed) + 10007)
    earned_share = re_rng.uniform(-0.35, 0.95, n_assets)[None, :]
    re_drift = re_rng.normal(0.0, 0.04, (n_reports, n_assets)).cumsum(axis=0)[report, columns]
    data["retained_earnings"] = data["book_equity"] * np.clip(earned_share + re_drift, -0.80, 1.05)
    index = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    panel = pd.DataFrame({name: values.reshape(-1) for name, values in data.items()}, index=index)
    panel["industry"] = np.tile(np.array([f"I{g}" for g in industry], dtype=object), n_dates)
    panel["in_universe"] = True
    panel["net_income_fiscal_period"] = period.reshape(-1)
    panel["revenue_fiscal_period"] = period.reshape(-1)
    # short selling, as FINRA publishes it: the off-exchange share of the day's volume and how much of it was
    # sold short, and a short interest report every `cycle` bars that becomes public `lag` bars later
    short_rng = np.random.default_rng(int(seed) + 20011)
    off_exchange = volume * short_rng.uniform(0.25, 0.45, (n_dates, n_assets))
    short_share = np.clip(short_rng.uniform(0.3, 0.6, n_assets)[None, :] + short_rng.normal(0.0, 0.08, (n_dates, n_assets)), 0.02, 0.98)
    cycle, lag = 10, 8
    reports = shares[None, :] * 0.03 * np.exp(np.cumsum(short_rng.normal(0.0, 0.08, (n_dates // cycle + 1, n_assets)), axis=0))
    known = (days[:, 0] - lag) // cycle                             # number of the latest report that is public
    public = known >= 0
    settled = np.where(public, dates.to_numpy()[np.clip(known, 0, None) * cycle], np.datetime64("NaT", "ns"))
    panel["short_total_volume"] = off_exchange.reshape(-1)
    panel["short_volume"] = (off_exchange * short_share).reshape(-1)
    panel["short_interest"] = np.where(public[:, None], reports[np.clip(known, 0, None)], np.nan).reshape(-1)
    panel["short_interest_settlement"] = np.repeat(settled, n_assets)
    # what insiders reported on the day (a share of the market value; mostly nothing), and the holdings of fund managers, which
    # change once a quarter, 45 days after its end
    own_rng = np.random.default_rng(int(seed) + 30011)
    shape = (n_dates, n_assets)
    for name, chance, typical in (("insider_buys", 0.004, 1e-5), ("insider_sales", 0.03, 3e-5)):
        panel[name] = np.where(own_rng.random(shape) < chance, typical * own_rng.lognormal(0.0, 1.0, shape), 0.0).reshape(-1)
    month_starts = (days[:, 0] % 21 == 5)[:, None]
    panel["insider_silent_sellers"] = (month_starts & (own_rng.random(shape) < 0.10)).astype(float).reshape(-1)
    panel["insider_silent_buyers"] = (month_starts & (own_rng.random(shape) < 0.01)).astype(float).reshape(-1)
    period, wait = 63, 32
    ended = (days[:, 0] + 6 * period - wait) // period                                 # number of the latest quarter that is public
    held = 0.03 * np.exp(np.cumsum(own_rng.normal(0.0, 0.1, (int(ended.max()) + 1, n_assets)), axis=0))
    usual = np.stack([held[ended - k] for k in range(1, 5)]).mean(axis=0)
    panel["fund_ownership"], panel["fund_ownership_usual"] = held[ended].reshape(-1), usual.reshape(-1)
    panel["fund_conviction"] = own_rng.normal(0.0, 0.5, (int(ended.max()) + 1, n_assets))[ended].reshape(-1)
    panel["ownership_breadth_change"] = own_rng.normal(0.0, 0.01, (int(ended.max()) + 1, n_assets))[ended].reshape(-1)
    before = pd.bdate_range(end=dates[0], periods=6 * period + 1)[:-1].append(dates)          # days back to the oldest quarter shown
    first_shown = np.arange(int(ended.max()) + 1) * period + wait                              # its row in `before`
    quarter_end = before.to_numpy()[np.minimum(first_shown, len(before) - 1)] - np.timedelta64(46, "D")
    panel["fund_holdings_period"] = np.repeat(quarter_end.astype("datetime64[ns]")[ended], n_assets)
    # SEC 8-K catalyst/voluntary columns, SEC Fails-to-Deliver, and Form 13F asset embeddings on an isolated stream
    w6_rng = np.random.default_rng(int(seed) + 40011)
    panel["sec_catalyst_8k"] = (w6_rng.random(shape) > 0.96).astype(float).reshape(-1)
    panel["sec_voluntary_8k_delta"] = w6_rng.integers(-3, 4, size=(n_reports, n_assets))[report, columns].astype(float).reshape(-1)
    ftd_cycle, ftd_lag = 10, 11
    ftd_known = (days[:, 0] - ftd_lag) // ftd_cycle
    ftd_pub = ftd_known >= 0
    ftd_rep = shares[None, :] * 0.0012 * np.exp(w6_rng.normal(0.0, 0.45, (n_dates, n_assets)))
    ftd_settle = np.where(ftd_pub, dates.to_numpy()[np.clip(ftd_known, 0, None) * ftd_cycle], np.datetime64("NaT", "ns"))
    panel["ftd_shares"] = np.where(ftd_pub[:, None], ftd_rep, np.nan).reshape(-1)
    panel["ftd_settlement"] = np.repeat(ftd_settle, n_assets)
    n_q_emb = int(ended.max()) + 1
    emb_q = np.zeros((n_q_emb, n_assets, 4), dtype=float)
    emb_q[0] = w6_rng.normal(0.0, 1.0, (n_assets, 4))
    for q_i in range(1, n_q_emb):
        emb_q[q_i] = 0.85 * emb_q[q_i - 1] + 0.52 * w6_rng.normal(0.0, 1.0, (n_assets, 4))
    for k_e in range(4):
        panel[f"asset_emb_{k_e + 1}"] = emb_q[ended, :, k_e].reshape(-1)
    return panel
