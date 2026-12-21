"""
Equity factors from financial statements.

The inputs are the point-in-time columns of the equity data layer
(:meth:`factorlab.data.sources.EdgarClient.fundamentals`): on each date the latest figure that had been
filed, flows as trailing-twelve-month sums. "A year ago" is the value 252 bars earlier, which is again the
figure known on that day, so every ratio uses only what the market could read.

Each function takes a :class:`~factorlab.factors.library.equity._wide.PanelView` and returns the raw
characteristic as a ``dates x assets`` array; the direction of the premium is in the catalogue.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from factorlab.factors.library.equity._wide import PanelView, cs_zscore, lagged, ratio, window_sum

__all__ = [
    "book_to_price", "earnings_yield", "gross_profitability", "operating_profitability", "cash_operating_profitability", "return_on_equity",
    "asset_growth", "net_stock_issuance", "net_payout_yield", "net_external_financing", "accruals",
    "net_operating_assets", "piotroski_f", "cash_flow_yield", "free_cash_flow_yield", "sales_to_price",
    "ebitda_to_ev", "intangible_value", "rd_to_market", "operating_leverage", "profit_growth", "quality",
    "earnings_surprise", "revenue_surprise",
    "cash_conversion_momentum", "margin_turnover_acceleration", "stakeholder_payout_yield",
    "sales_growth", "capex_growth", "ohlson_o_score",
    "rd_cash_self_funding", "operating_cash_roic_momentum", "balance_sheet_runway_delta",
    # wave 3
    "beneish_m_score", "cash_flow_volatility", "asset_turnover_change", "tangibility",
    "organizational_capital", "dividend_yield", "cash_to_assets",
    "cash_backed_value", "earnings_stability_ratio",
]

YEAR = 252


def _zero(a: np.ndarray) -> np.ndarray:
    return np.nan_to_num(a, nan=0.0)


def _outflow(a: np.ndarray) -> np.ndarray:
    """Magnitude of a cash outflow column (handles both SEC positive and Yahoo negative cash-outflow conventions)."""
    return np.abs(a)


def _gross_profit(v: PanelView) -> np.ndarray:
    """
    Revenue minus the cost of revenue; missing for financial companies and where the cost line is incomplete.

    Companies tag their own income statement, and some tag as cost of revenue only a part of it: the cost of
    products but not the medical claims at a health insurer, not the purchased transportation at a freight
    broker. The "gross profit" is then most of the revenue. When the operating income is known, the costs that
    appear nowhere (gross profit minus selling, research, depreciation and the operating income) cannot be
    more than half of the revenue; where they are, the cost line is treated as incomplete.
    """
    revenue, cost = v.wide("revenue"), v.optional("cost_of_revenue")
    profit = np.where(np.isfinite(cost), revenue - cost, v.optional("gross_profit"))
    explained = (_zero(v.optional("sga_expense")) + _zero(v.optional("rd_expense")) + _zero(v.optional("depreciation"))
                 + v.optional("operating_income"))
    with np.errstate(invalid="ignore"):
        incomplete = np.isfinite(explained) & (profit - explained > 0.5 * revenue)
    return np.where(incomplete | v.financial, np.nan, profit)


def _operating_profit(v: PanelView) -> np.ndarray:
    """
    Operating profit before depreciation and before research and development.

    The papers compute it as revenue minus cost of goods sold minus selling, general and administrative expense
    (research added back) from a vendor's standardized statements, which is the vendor's operating income before
    depreciation plus research. With the companies' own tags the same quantity is the reported operating income
    plus depreciation plus research; the line-by-line form is used only where no operating income is reported,
    because cost and selling lines are tagged too unevenly (see :func:`_gross_profit`). Missing for financial
    companies.
    """
    reported = v.optional("operating_income") + _zero(v.optional("depreciation")) + _zero(v.optional("rd_expense"))
    by_line = _gross_profit(v) - v.optional("sga_expense")
    return np.where(v.financial, np.nan, np.where(np.isfinite(reported), reported, by_line))


def book_to_price(v: PanelView) -> np.ndarray:
    """Book equity over the capitalization (Fama and French 1992)."""
    return ratio(v.wide("book_equity"), v.cap)


def earnings_yield(v: PanelView) -> np.ndarray:
    """Trailing net income over the capitalization (Basu 1977)."""
    return ratio(v.wide("net_income"), v.cap)


def gross_profitability(v: PanelView) -> np.ndarray:
    """Gross profit over total assets (Novy-Marx 2013). Financial companies are left out, as in the paper."""
    return ratio(_gross_profit(v), v.wide("total_assets"))


def operating_profitability(v: PanelView) -> np.ndarray:
    """
    Operating profit before depreciation and research over total assets (Ball, Gerakos, Linnainmaa and
    Nikolaev 2015): reported operating income plus depreciation plus research expense, or revenue minus cost
    of revenue minus selling, general and administrative expense where no operating income is reported.
    Financial companies are left out, as in the paper.
    """
    return ratio(_operating_profit(v), v.wide("total_assets"))


def cash_operating_profitability(v: PanelView) -> np.ndarray:
    """
    Operating profitability with the accruals taken out: minus the year's increase in receivables and
    inventory, plus the increase in deferred revenue and payables, over total assets (Ball, Gerakos,
    Linnainmaa and Nikolaev 2016). A missing working-capital line counts as unchanged.
    """
    def change(column: str) -> np.ndarray:
        level = v.optional(column)
        return _zero(level - lagged(level, YEAR))

    cash_profit = (_operating_profit(v) - change("receivables") - change("inventory")
                   + change("deferred_revenue") + change("payables"))
    known_a_year_ago = np.isfinite(lagged(v.wide("total_assets"), YEAR))
    return np.where(known_a_year_ago, ratio(cash_profit, v.wide("total_assets")), np.nan)


def return_on_equity(v: PanelView) -> np.ndarray:
    """Trailing net income over book equity (Haugen and Baker 1996; the profitability leg of Hou, Xue and Zhang 2015)."""
    return ratio(v.wide("net_income"), v.wide("book_equity"))


def asset_growth(v: PanelView) -> np.ndarray:
    """Growth of total assets over the year (Cooper, Gulen and Schill 2008): firms that grow their balance sheet earn less."""
    assets = v.wide("total_assets")
    return ratio(assets, lagged(assets, YEAR)) - 1.0


def _shares(v: PanelView) -> np.ndarray:
    """Shares outstanding on today's split basis: capitalization over the split-adjusted price."""
    if v.has("close_unadj", "split_factor"):
        price = ratio(v.wide("close_unadj"), v.wide("split_factor"))
    elif v.has("close_unadj") and not v.has("splits"):
        price = v.wide("close_unadj")
    else:
        price = v.price
    return ratio(v.cap, price)


def net_stock_issuance(v: PanelView) -> np.ndarray:
    """Log growth of split-adjusted shares outstanding over the year (Pontiff and Woodgate 2008): issuers earn less, repurchasers more."""
    shares = _shares(v)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(ratio(shares, lagged(shares, YEAR)))


def _any_known(*arrays: np.ndarray) -> np.ndarray:
    known = np.zeros(arrays[0].shape, dtype=bool)
    for a in arrays:
        known |= np.isfinite(a)
    return known


def net_payout_yield(v: PanelView) -> np.ndarray:
    """Dividends plus repurchases minus share issuance over the year, over the capitalization (Boudoukh, Michaely, Richardson and Roberts 2007)."""
    paid = _outflow(v.optional("dividends_paid"))
    bought = _outflow(v.optional("buybacks"))
    sold = _outflow(v.optional("stock_issued"))
    total = _zero(paid) + _zero(bought) - _zero(sold)
    return np.where(_any_known(paid, bought), ratio(total, v.cap), np.nan)


def net_external_financing(v: PanelView) -> np.ndarray:
    """
    Cash raised from shareholders and lenders over the year, net of what was paid back, over total assets
    (Bradshaw, Richardson and Sloan 2006): firms that raise capital earn less.
    """
    sold = _outflow(v.optional("stock_issued"))
    bought = _outflow(v.optional("buybacks"))
    paid = _outflow(v.optional("dividends_paid"))
    borrowed = _outflow(v.optional("debt_issued"))
    repaid = _outflow(v.optional("debt_repaid"))
    total = _zero(sold) - _zero(bought) - _zero(paid) + _zero(borrowed) - _zero(repaid)
    return np.where(_any_known(sold, bought, paid, borrowed, repaid), ratio(total, v.wide("total_assets")), np.nan)


def accruals(v: PanelView) -> np.ndarray:
    """Net income minus operating cash flow, over total assets (Sloan 1996, cash-flow form of Hribar and Collins 2002)."""
    return ratio(v.wide("net_income") - v.wide("operating_cash_flow"), v.wide("total_assets"))


def net_operating_assets(v: PanelView) -> np.ndarray:
    """
    Operating assets minus operating liabilities, over last year's total assets (Hirshleifer, Hou, Teoh and
    Zhang 2004). With the balance-sheet identity this is debt plus equity minus cash.
    """
    debt = _zero(v.optional("long_term_debt")) + _zero(v.optional("short_term_debt"))
    net = debt + v.wide("book_equity") - _zero(v.optional("cash"))
    return ratio(net, lagged(v.wide("total_assets"), YEAR))


def piotroski_f(v: PanelView) -> np.ndarray:
    """
    Piotroski (2000) F-score: the number of nine signs of improving fundamentals (0 to 9). A sign whose
    inputs are missing counts as not met; the score needs net income, cash flow and assets now and a year ago.
    """
    assets = v.wide("total_assets")
    assets_before = lagged(assets, YEAR)
    income, cash_flow = v.wide("net_income"), v.wide("operating_cash_flow")
    roa, roa_before = ratio(income, assets), lagged(ratio(income, assets), YEAR)
    leverage = ratio(_zero(v.optional("long_term_debt")), assets)
    liquidity = ratio(v.optional("current_assets"), v.optional("current_liabilities"))
    margin = ratio(_gross_profit(v), v.optional("revenue"))
    turnover = ratio(v.optional("revenue"), assets)
    shares = _shares(v)
    with np.errstate(invalid="ignore"):
        signs = [
            roa > 0.0,
            cash_flow > 0.0,
            roa > roa_before,
            cash_flow > income,
            leverage < lagged(leverage, YEAR),
            liquidity > lagged(liquidity, YEAR),
            shares <= lagged(shares, YEAR) * 1.005,
            margin > lagged(margin, YEAR),
            turnover > lagged(turnover, YEAR),
        ]
    score = np.sum([s.astype(float) for s in signs], axis=0)
    usable = np.isfinite(roa) & np.isfinite(roa_before) & np.isfinite(cash_flow) & np.isfinite(assets_before)
    return np.where(usable, score, np.nan)


def cash_flow_yield(v: PanelView) -> np.ndarray:
    """Operating cash flow over the capitalization (Lakonishok, Shleifer and Vishny 1994)."""
    return ratio(v.wide("operating_cash_flow"), v.cap)


def free_cash_flow_yield(v: PanelView) -> np.ndarray:
    """Operating cash flow minus capital expenditure, over the capitalization."""
    return ratio(v.wide("operating_cash_flow") - _zero(_outflow(v.optional("capex"))), v.cap)


def sales_to_price(v: PanelView) -> np.ndarray:
    """Revenue over the capitalization (Barbee, Mukherji and Raines 1996)."""
    return ratio(v.wide("revenue"), v.cap)


def ebitda_to_ev(v: PanelView) -> np.ndarray:
    """
    Operating income plus depreciation, over enterprise value (capitalization plus debt minus cash): the value
    measure Loughran and Wellman (2011) find most reliable. Financial companies are left out.
    """
    ebitda = v.wide("operating_income") + _zero(v.optional("depreciation"))
    debt = _zero(v.optional("long_term_debt")) + _zero(v.optional("short_term_debt"))
    return np.where(v.financial, np.nan, ratio(ebitda, v.cap + debt - _zero(v.optional("cash"))))


def intangible_value(v: PanelView, depreciation: float = 0.20, growth: float = 0.10) -> np.ndarray:
    """
    Book-to-market with intangible capital added to book equity and goodwill removed (Eisfeldt, Kim and
    Papanikolaou 2022). Intangible capital is the stock of past selling, general, administrative and research
    spending, written off at ``depreciation`` a year and started at ``spending / (growth + depreciation)``.
    """
    sga, rd = v.optional("sga_expense"), v.optional("rd_expense")
    spending = np.where(_any_known(sga, rd), _zero(sga) + _zero(rd), np.nan)
    keep = (1.0 - depreciation) ** (1.0 / YEAR)
    top_up = (1.0 - keep) / depreciation          # daily steps that reproduce stock[y] = (1 - d) stock[y-1] + spending
    stock = np.full(v.shape[1], np.nan)
    last = np.full(v.shape[1], np.nan)
    capital = np.full(v.shape, np.nan)
    for t in range(v.shape[0]):
        flow = spending[t]
        last = np.where(np.isfinite(flow), flow, last)
        start = np.isfinite(last) & ~np.isfinite(stock)
        stock = np.where(start, last / (growth + depreciation), stock * keep + _zero(last) * top_up)
        capital[t] = stock
    book = v.wide("book_equity") - _zero(v.optional("goodwill")) + capital
    return np.where(v.financial, np.nan, ratio(book, v.cap))


def rd_to_market(v: PanelView) -> np.ndarray:
    """Research and development expense over the capitalization (Chan, Lakonishok and Sougiannis 2001). Missing for firms that report none."""
    spend = v.wide("rd_expense")
    return ratio(np.where(spend > 0.0, spend, np.nan), v.cap)


def operating_leverage(v: PanelView) -> np.ndarray:
    """
    Operating costs over total assets (Novy-Marx 2011): cost of goods sold plus selling, general and
    administrative expense, which is revenue minus the operating income before depreciation. Computed that way
    where an operating income is reported, from the two cost lines otherwise. Financial companies are left out.
    """
    reported = v.wide("revenue") - (v.optional("operating_income") + _zero(v.optional("depreciation")))
    by_line = v.optional("cost_of_revenue") + _zero(v.optional("sga_expense"))
    costs = np.where(np.isfinite(reported), reported, by_line)
    return np.where(v.financial, np.nan, ratio(costs, v.wide("total_assets")))


def profit_growth(v: PanelView) -> np.ndarray:
    """Change in gross profit over the year, over last year's total assets (the profit-growth theme of Jensen, Kelly and Pedersen 2023)."""
    profit = _gross_profit(v)
    return ratio(profit - lagged(profit, YEAR), lagged(v.wide("total_assets"), YEAR))


def quality(v: PanelView) -> np.ndarray:
    """
    A plain quality score in the spirit of Asness, Frazzini and Pedersen (2019): the average z-score, across
    the universe, of profitability (gross profit and cash flow over assets, return on equity), growth of
    profit, and safety (low leverage, low accruals). At least three of the six parts must be known.
    """
    assets = v.wide("total_assets")
    debt = _zero(v.optional("long_term_debt")) + _zero(v.optional("short_term_debt"))
    parts = [
        gross_profitability(v),
        return_on_equity(v),
        ratio(v.optional("operating_cash_flow"), assets),
        profit_growth(v),
        -ratio(debt, assets),
        -ratio(v.optional("net_income") - v.optional("operating_cash_flow"), assets),
    ]
    scores = np.stack([cs_zscore(p, v.member) for p in parts])
    known = np.isfinite(scores).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(known >= 3, np.nansum(scores, axis=0) / known, np.nan)


def _surprise(value: np.ndarray, period: np.ndarray, history: int = 8, min_history: int = 4,
              max_age: int = 100) -> np.ndarray:
    """
    Standardized change of a trailing-twelve-month figure when a new period becomes known.

    Supports quarterly (80..100d), consistent semi-annual (170..195d, Eurozone IFRS), and consistent annual
    (350..380d) reporting cadences, while rejecting skipped quarters inside a quarterly series.
    """
    n_rows, n_assets = value.shape
    out = np.full(value.shape, np.nan)
    for j in range(n_assets):
        p, x = period[:, j], value[:, j]
        ok = np.isfinite(p) & np.isfinite(x)
        new = np.flatnonzero(ok[1:] & ok[:-1] & (p[1:] > p[:-1])) + 1
        if len(new) == 0:
            continue
        gap = p[new] - p[new - 1]
        prev_gap = np.r_[gap[0], gap[:-1]]
        q_ok = (gap >= 80) & (gap <= 100)
        sa_ok = (gap >= 170) & (gap <= 195) & (prev_gap >= 170) & (prev_gap <= 195)
        ann_ok = (gap >= 350) & (gap <= 380) & (prev_gap >= 350) & (prev_gap <= 380)
        change = np.where(q_ok | sa_ok | ann_ok, x[new] - x[new - 1], np.nan)
        for k, row in enumerate(new):
            past = change[max(0, k - history):k]
            past = past[np.isfinite(past)]
            eff_min = 2 if (sa_ok[k] or ann_ok[k]) else min_history
            if not np.isfinite(change[k]) or len(past) < eff_min:
                continue
            spread = past.std(ddof=1)
            if spread <= 0.0:
                continue
            stop = min(row + max_age, new[k + 1] if k + 1 < len(new) else n_rows, n_rows)
            out[row:stop, j] = change[k] / spread
    return out


def earnings_surprise(v: PanelView, value_col: str = "net_income", period_col: Optional[str] = None,
                      max_age: int = 100) -> np.ndarray:
    """
    Standardized unexpected earnings (Foster, Olsen and Shevlin 1984; Bernard and Thomas 1989): the latest
    quarter's net income minus the same quarter a year before, over the standard deviation of the last eight
    such surprises. It needs ``<value_col>_fiscal_period``, the fiscal period end of each value.
    """
    period_col = period_col or f"{value_col}_fiscal_period"
    return _surprise(v.wide(value_col), v.wide(period_col), max_age=max_age)


def revenue_surprise(v: PanelView, max_age: int = 100) -> np.ndarray:
    """Standardized unexpected revenue (Jegadeesh and Livnat 2006), built like :func:`earnings_surprise`."""
    return _surprise(v.wide("revenue"), v.wide("revenue_fiscal_period"), max_age=max_age)


# --------------------------------------------------------------------------------------------- novel fundamental factors
def cash_conversion_momentum(v: PanelView) -> np.ndarray:
    """
    NEW (factorlab). Year-over-year acceleration in earnings cash conversion: the 1-year increase in
    ``(operating_cash_flow - net_income) / total_assets``. While static accruals penalise the level of
    non-cash earnings, improving cash conversion captures working-capital inflection points where accounting
    profits begin converting into realized operating cash ahead of earnings revisions.
    """
    conv = ratio(v.wide("operating_cash_flow") - v.wide("net_income"), v.wide("total_assets"))
    return conv - lagged(conv, YEAR)


def margin_turnover_acceleration(v: PanelView) -> np.ndarray:
    """
    NEW (factorlab). DuPont operating acceleration: the equal-weighted cross-sectional z-score composite of
    1-year operating margin expansion ``Delta(OperatingProfit / Revenue)`` and 1-year asset turnover
    expansion ``Delta(Revenue / Assets)`` (financial companies excluded). Simultaneous margin and asset
    efficiency expansion identifies genuine pricing power and operating leverage rather than cost deferral.
    """
    rev = v.wide("revenue")
    assets = v.wide("total_assets")
    op_margin = ratio(_operating_profit(v), rev)
    turnover = np.where(v.financial, np.nan, ratio(rev, assets))
    d_margin = op_margin - lagged(op_margin, YEAR)
    d_turn = turnover - lagged(turnover, YEAR)
    z_m = cs_zscore(d_margin, v.member)
    z_t = cs_zscore(d_turn, v.member)
    both = np.isfinite(z_m) & np.isfinite(z_t)
    return np.where(both, 0.5 * (z_m + z_t), np.nan)


def stakeholder_payout_yield(v: PanelView) -> np.ndarray:
    """
    NEW (factorlab). Total claim-holder cash return yield designed for both US quarterly and European
    semi-annual IFRS reporters: trailing 252-bar dividend yield (from daily corporate actions when available,
    avoiding statement publication lag, else ``dividends_paid / mkt_cap``) minus 1-year split-adjusted log
    share issuance minus 1-year net debt expansion ``Delta(Debt - Cash) / mkt_cap``.
    """
    if v.has("dividends"):
        raw_div = np.where(v.present, np.nan_to_num(v.wide("dividends"), nan=0.0), np.nan)
        if v.has("close_unadj", "split_factor"):
            split_px = ratio(v.wide("close_unadj"), v.wide("split_factor"))
        else:
            split_px = v.price
        div_sum, div_cnt = window_sum(raw_div, YEAR)
        div_yield = np.where(div_cnt >= int(0.7 * YEAR), ratio(div_sum, split_px), np.nan)
    else:
        div_yield = ratio(_outflow(v.optional("dividends_paid")), v.cap)
    div_fallback = ratio(_outflow(v.optional("dividends_paid")), v.cap)
    div_yield = np.where(np.isfinite(div_yield), div_yield, _zero(div_fallback))

    issuance = net_stock_issuance(v)
    assets = v.wide("total_assets")
    has_lag_assets = np.isfinite(lagged(assets, YEAR))
    debt = _zero(v.optional("long_term_debt")) + _zero(v.optional("short_term_debt"))
    net_debt = debt - _zero(v.optional("cash"))
    d_net_debt_yield = np.where(has_lag_assets, ratio(net_debt - lagged(net_debt, YEAR), v.cap), 0.0)
    return np.where(np.isfinite(issuance) & has_lag_assets, _zero(div_yield) - issuance - _zero(d_net_debt_yield), np.nan)


def sales_growth(v: PanelView) -> np.ndarray:
    """
    One-year trailing revenue growth ``revenue / lagged(revenue, 252) - 1`` (Lakonishok, Shleifer and Vishny
    1994, *JF*). Investors extrapolate past top-line glamour growth too far, leading high-sales-growth firms
    to underperform value peers when growth mean-reverts.
    """
    rev = np.where(v.wide("revenue") > 0.0, v.wide("revenue"), np.nan)
    rev_lag = np.where(lagged(rev, YEAR) > 0.0, lagged(rev, YEAR), np.nan)
    return ratio(rev, rev_lag) - 1.0


def capex_growth(v: PanelView) -> np.ndarray:
    """
    One-year capital investment expansion ``(capex / total_assets) - lagged(capex / total_assets, 252)``
    (Titman, Wei and Xie 2004, *JFQA*; Anderson and Garcia-Feijoo 2006, *JF*). Empire-building capital
    expenditure surges predict lower subsequent stock returns (financial companies excluded).
    """
    cx = _outflow(v.wide("capex"))
    assets = v.wide("total_assets")
    intensity = np.where(v.financial, np.nan, ratio(cx, assets))
    return intensity - lagged(intensity, YEAR)


def ohlson_o_score(v: PanelView) -> np.ndarray:
    """
    Size-neutral accounting bankruptcy distress index adapted from Ohlson (1980, *JAR*) and Dichev (1998,
    *JF*): combines total leverage ``TL/TA``, working-capital deficit ``-(CA - CL)/TA``, short-term liquidity
    ratio ``CL/CA``, negative return on assets ``-NI/TA``, negative funds-to-debt ``-OCF/TL``, two-year loss
    indicator, and Chinloy net-income deterioration ``-(NI - NI_{t-252}) / (|NI| + |NI_{t-252}|)`` (financial
    companies excluded; log-size omitted so distress is not confounded with the size control). Uses explicit
    ``total_liabilities`` when present on the panel and ``total_assets - book_equity`` otherwise. Higher
    distress predicts lower subsequent equity returns.
    """
    ta = np.where(v.wide("total_assets") > 0.0, v.wide("total_assets"), np.nan)
    be = v.wide("book_equity")
    tl_opt = v.optional("total_liabilities")
    raw_tl = np.where(np.isfinite(tl_opt), tl_opt, ta - be)
    tl_pos = np.where(np.isfinite(raw_tl) & np.isfinite(ta), np.maximum(raw_tl, 0.01 * ta), np.nan)
    ni = v.wide("net_income")
    ocf = v.wide("operating_cash_flow")
    ca = v.optional("current_assets")
    cl = v.optional("current_liabilities")

    tl_ta = np.clip(ratio(np.maximum(raw_tl, 0.0), ta), 0.0, 2.5)
    wc_ta = np.where(np.isfinite(ca) & np.isfinite(cl), np.clip(ratio(ca - cl, ta), -1.5, 1.5), 0.0)
    cl_ca = np.where(np.isfinite(ca) & np.isfinite(cl) & (ca > 0.0), np.clip(ratio(cl, ca), 0.0, 4.0), 1.0)
    ni_ta = np.clip(ratio(ni, ta), -1.5, 1.5)
    futl = np.clip(ratio(ocf, tl_pos), -2.0, 2.0)
    oeneg = np.where(np.isfinite(raw_tl) & np.isfinite(ta), ((raw_tl > ta) | (be < 0.0)).astype(float), 0.0)

    ni_lag = lagged(ni, YEAR)
    has_lag = np.isfinite(ni_lag)
    intwo = np.where(has_lag, ((ni < 0.0) & (ni_lag < 0.0)).astype(float), (ni < 0.0).astype(float) * 0.5)
    denom_ch = np.abs(ni) + np.abs(ni_lag)
    with np.errstate(invalid="ignore", divide="ignore"):
        chin = np.where(has_lag & (denom_ch > 0.0), (ni - ni_lag) / np.where(denom_ch > 0.0, denom_ch, 1.0), 0.0)

    score = (
        -1.32
        + 6.03 * tl_ta
        - 1.43 * wc_ta
        + 0.076 * cl_ca
        - 1.72 * oeneg
        - 2.37 * ni_ta
        - 1.83 * futl
        + 0.285 * intwo
        - 0.521 * chin
    )
    ok = np.isfinite(ta) & np.isfinite(raw_tl) & np.isfinite(ni) & np.isfinite(ocf) & (~v.financial)
    return np.where(ok, score, np.nan)


def rd_cash_self_funding(v: PanelView) -> np.ndarray:
    """
    NEW (factorlab). Internally cash-funded innovation and organic reinvestment capacity over total assets
    (financial companies excluded): ``(min(RD, max(OCF, 0)) + 0.5 * max(OCF - CapEx - RD, 0)) / TotalAssets``.
    Distinguishes self-funding R&D compounders from cash-burning speculative issuers whose innovation relies
    on dilutive external capital.
    """
    ta = np.where(v.wide("total_assets") > 0.0, v.wide("total_assets"), np.nan)
    ocf = v.wide("operating_cash_flow")
    rd = np.maximum(_zero(v.optional("rd_expense")), 0.0)
    cx = np.maximum(_zero(_outflow(v.optional("capex"))), 0.0)
    pos_ocf = np.maximum(ocf, 0.0)
    funded_rd = np.minimum(rd, pos_ocf)
    surplus_fcf = np.maximum(ocf - cx - funded_rd, 0.0)
    cap = ratio(funded_rd + 0.5 * surplus_fcf, ta)
    return np.where(np.isfinite(ocf) & np.isfinite(ta) & (~v.financial), cap, np.nan)


def operating_cash_roic_momentum(v: PanelView) -> np.ndarray:
    """
    NEW (factorlab). Cash Return on Invested Capital level-and-trajectory composite (financial companies
    excluded). Defines ``CashROIC = (OCF - maint_reinv) / max(BookEquity + TotalDebt - Cash, 0.25 * Assets)``
    where ``maint_reinv = min(Depreciation, CapEx)`` (falling back to ``0.5 * CapEx`` or ``Depreciation``),
    and blends cross-sectional z-scores of current ``CashROIC`` and its 1-year expansion ``Delta(CashROIC)``.
    """
    ta = np.where(v.wide("total_assets") > 0.0, v.wide("total_assets"), np.nan)
    be = v.wide("book_equity")
    ocf = v.wide("operating_cash_flow")
    debt = _zero(v.optional("long_term_debt")) + _zero(v.optional("short_term_debt"))
    cash = _zero(v.optional("cash"))
    dep = v.optional("depreciation")
    cx = _outflow(v.optional("capex"))
    maint = np.where(
        np.isfinite(dep) & np.isfinite(cx),
        np.minimum(np.maximum(dep, 0.0), cx),
        np.where(np.isfinite(dep), np.maximum(dep, 0.0), 0.5 * _zero(cx)),
    )
    inv_cap = np.maximum(be + debt - cash, 0.25 * ta)
    croic = np.where(v.financial, np.nan, np.clip(ratio(ocf - maint, inv_cap), -1.5, 2.0))
    d_croic = croic - lagged(croic, YEAR)
    z_lvl = cs_zscore(croic, v.member)
    z_chg = cs_zscore(d_croic, v.member)
    raw_comp = np.where(np.isfinite(z_lvl) & np.isfinite(z_chg), 0.5 * (z_lvl + z_chg), z_lvl)
    z_comp = cs_zscore(raw_comp, v.member)
    return np.where(np.isfinite(z_comp), z_comp, raw_comp)


def balance_sheet_runway_delta(v: PanelView) -> np.ndarray:
    """
    NEW (factorlab). One-year balance-sheet de-leveraging and liquidity runway improvement (financial
    companies excluded): equal-weighted cross-sectional z-score composite of 1-year net-cash-to-assets
    expansion ``Delta((Cash - TotalDebt) / TotalAssets)`` and 1-year current-ratio expansion
    ``Delta(CurrentAssets / CurrentLiabilities)`` (falling back in standardized z-score space to 1-year
    equity-ratio expansion ``Delta(BookEquity / TotalAssets)`` where current lines are omitted).
    """
    ta = np.where(v.wide("total_assets") > 0.0, v.wide("total_assets"), np.nan)
    be = v.wide("book_equity")
    raw_lt = v.optional("long_term_debt")
    raw_st = v.optional("short_term_debt")
    raw_cash = v.optional("cash")
    has_cd = np.isfinite(raw_lt) | np.isfinite(raw_st) | np.isfinite(raw_cash)
    debt = _zero(raw_lt) + _zero(raw_st)
    cash = _zero(raw_cash)
    net_cash_ta = np.where((~v.financial) & has_cd, np.clip(ratio(cash - debt, ta), -2.0, 2.0), np.nan)
    d_net_cash = net_cash_ta - lagged(net_cash_ta, YEAR)

    ca = v.optional("current_assets")
    cl = v.optional("current_liabilities")
    curr_ratio = np.where(
        (~v.financial) & np.isfinite(ca) & np.isfinite(cl) & (cl > 0.0),
        np.clip(ratio(ca, cl), 0.0, 6.0),
        np.nan,
    )
    eq_ratio = np.where(v.financial, np.nan, np.clip(ratio(be, ta), -1.0, 1.0))
    d_curr = curr_ratio - lagged(curr_ratio, YEAR)
    d_eq = eq_ratio - lagged(eq_ratio, YEAR)

    z_nc = cs_zscore(d_net_cash, v.member)
    z_curr = cs_zscore(d_curr, v.member)
    z_eq = cs_zscore(d_eq, v.member)
    z_lq = np.where(np.isfinite(d_curr), z_curr, z_eq)
    raw_runway = np.where(
        np.isfinite(z_nc) & np.isfinite(z_lq),
        0.5 * (z_nc + z_lq),
        np.where(np.isfinite(z_nc), z_nc, z_lq),
    )
    z_runway = cs_zscore(raw_runway, v.member)
    return np.where(np.isfinite(z_runway), z_runway, raw_runway)


# --------------------------------------------------------------------------------------------- wave 3: published
def _index(now: np.ndarray, before: np.ndarray, lo: float = 0.25, hi: float = 4.0) -> np.ndarray:
    """``now / before`` clipped to ``[lo, hi]``; 1 (no change) where either is missing or the denominator is not positive."""
    x = ratio(now, before)
    return np.where(np.isfinite(x), np.clip(x, lo, hi), 1.0)


def _snapshot_moments(x: np.ndarray, n: int, step: int, min_n: int):
    """
    Mean, sample standard deviation and count of ``x`` at lags ``0, step, ..., (n - 1) * step`` (NaN below
    ``min_n`` known snapshots or where today's value is missing).
    """
    snaps = np.stack([lagged(x, k * step) for k in range(n)])
    finite = np.isfinite(snaps)
    count = finite.sum(axis=0).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(finite, snaps, 0.0).sum(axis=0) / count
        var = np.where(finite, (snaps - mean) ** 2, 0.0).sum(axis=0) / (count - 1.0)
    ok = (count >= max(min_n, 2)) & finite[0]
    return np.where(ok, mean, np.nan), np.where(ok, np.sqrt(np.clip(var, 0.0, None)), np.nan), count


def beneish_m_score(v: PanelView) -> np.ndarray:
    """
    Beneish (1999, *FAJ*) eight-variable earnings-manipulation M-score ``-4.84 + 0.920 DSRI + 0.528 GMI +
    0.404 AQI + 0.892 SGI + 0.115 DEPI - 0.172 SGAI + 4.679 TATA - 0.327 LVGI``, from the year-over-year
    indices of receivables to sales, gross margin, asset quality ``1 - (CA + PPE) / TA``, sales, depreciation
    rate, SG&A to sales and leverage, and total accruals ``(NI - OCF) / TA``. Beneish, Lee and Nichols (2013,
    *FAJ*) show that a high score predicts low returns. An index whose inputs are not reported is set to 1
    (no change); indices are clipped to ``[0.25, 4]``. Financial companies are left out.
    """
    ta = np.where(v.wide("total_assets") > 0.0, v.wide("total_assets"), np.nan)
    sales = np.where(v.wide("revenue") > 0.0, v.wide("revenue"), np.nan)

    def yoy(x: np.ndarray) -> np.ndarray:
        return _index(x, lagged(x, YEAR))

    def yoy_inverse(x: np.ndarray) -> np.ndarray:
        return _index(lagged(x, YEAR), x)

    ppe = v.optional("ppe_net")
    ca = v.optional("current_assets")
    dsri = yoy(ratio(v.optional("receivables"), sales))
    gmi = yoy_inverse(ratio(_gross_profit(v), sales))
    soft = np.where(np.isfinite(ca), 1.0 - ratio(ca + _zero(ppe), ta), np.nan)
    aqi = yoy(np.where(soft > 0.0, soft, np.nan))
    sgi = np.clip(ratio(sales, lagged(sales, YEAR)), 0.25, 4.0)
    dep = v.optional("depreciation")
    depi = yoy_inverse(np.where(np.isfinite(ppe), ratio(dep, dep + ppe), np.nan))
    sgai = yoy(ratio(v.optional("sga_expense"), sales))
    cl, ltd = v.optional("current_liabilities"), v.optional("long_term_debt")
    debt_like = np.where(_any_known(cl, ltd), _zero(cl) + _zero(ltd), np.nan)
    lvgi = yoy(ratio(debt_like, ta))
    tata = np.clip(ratio(v.wide("net_income") - v.wide("operating_cash_flow"), ta), -1.0, 1.0)
    score = (-4.84 + 0.920 * dsri + 0.528 * gmi + 0.404 * aqi + 0.892 * sgi + 0.115 * depi - 0.172 * sgai
             + 4.679 * tata - 0.327 * lvgi)
    return np.where(v.financial, np.nan, score)


def cash_flow_volatility(v: PanelView, quarters: int = 16, min_quarters: int = 8, step: int = 63) -> np.ndarray:
    """
    Cash-flow volatility (Huang 2009, *Journal of Empirical Finance*, ``CFSALES``): the standard deviation of
    operating cash flow over sales across the last ``quarters`` quarterly snapshots (63 bars apart) of the
    point-in-time trailing-year figures, with at least ``min_quarters`` of them. Firms with volatile cash
    flows earn lower returns. Because each snapshot is a trailing-twelve-month ratio, consecutive snapshots
    overlap and the level is smoother than the paper's single-quarter ratios; the ranking is what matters.
    Missing where sales are not positive.
    """
    sales = v.wide("revenue")
    cf_to_sales = ratio(v.wide("operating_cash_flow"), np.where(sales > 0.0, sales, np.nan))
    _, std, _ = _snapshot_moments(np.clip(cf_to_sales, -5.0, 5.0), quarters, step, min_quarters)
    return std


def asset_turnover_change(v: PanelView, cap: float = 20.0) -> np.ndarray:
    """
    One-year change in asset turnover ``Sales / NOA`` (Soliman 2008, *TAR*, the DuPont decomposition):
    investors underreact to improvements in the efficiency with which net operating assets (debt plus book
    equity minus cash) generate sales. Turnover is missing where NOA is not positive and capped at ``cap``.
    Financial companies are left out.
    """
    debt = _zero(v.optional("long_term_debt")) + _zero(v.optional("short_term_debt"))
    noa = debt + v.wide("book_equity") - _zero(v.optional("cash"))
    turnover = np.where(v.financial, np.nan, np.clip(ratio(v.wide("revenue"), noa), 0.0, cap))
    return turnover - lagged(turnover, YEAR)


def tangibility(v: PanelView) -> np.ndarray:
    """
    Asset tangibility ``(cash + 0.715 receivables + 0.547 inventory + 0.535 PPE) / total assets``, the expected
    liquidation value of Berger, Ofek and Swary (1996) used by Hahn and Lee (2009, *JF*): firms with more
    tangible, collateralizable assets earn higher returns in the data (Chen and Zimmermann's ``tang``).
    Net PPE falls back to total assets minus current assets, goodwill and intangibles; missing receivables or
    inventory count as zero. Financial companies are left out.
    """
    ta = np.where(v.wide("total_assets") > 0.0, v.wide("total_assets"), np.nan)
    ppe = v.optional("ppe_net")
    ca = v.optional("current_assets")
    proxy = np.where(np.isfinite(ca), np.maximum(ta - ca - _zero(v.optional("goodwill")) - _zero(v.optional("intangibles")), 0.0), 0.0)
    ppe = np.where(np.isfinite(ppe), ppe, proxy)
    value = (v.wide("cash") + 0.715 * _zero(v.optional("receivables")) + 0.547 * _zero(v.optional("inventory"))
             + 0.535 * ppe)
    return np.where(v.financial, np.nan, np.clip(ratio(value, ta), 0.0, 1.5))


def _capitalized(flow: np.ndarray, delta: float, growth: float, years: int) -> np.ndarray:
    """
    Perpetual-inventory stock ``K_t = sum_k (1 - delta)^k F_{t - k years}`` over the consecutive annual lags
    that are known (at most ``years``), plus the initial stock ``F_oldest / (growth + delta)`` of
    Eisfeldt and Papanikolaou (2013) depreciated to today. Missing where today's flow is missing.
    """
    alive = np.isfinite(flow)
    stock = np.where(alive, flow, np.nan)
    oldest = stock.copy()
    depth = np.where(alive, 1.0, np.nan)
    for k in range(1, years):
        past = lagged(flow, k * YEAR)
        alive = alive & np.isfinite(past)
        stock = np.where(alive, stock + (1.0 - delta) ** k * past, stock)
        oldest = np.where(alive, past, oldest)
        depth = np.where(alive, k + 1.0, depth)
    return stock + (1.0 - delta) ** depth * oldest / (growth + delta)


def organizational_capital(v: PanelView, delta: float = 0.15, growth: float = 0.10, years: int = 5) -> np.ndarray:
    """
    Organization capital over total assets (Eisfeldt and Papanikolaou 2013, *JF*): the stock of past selling,
    general and administrative spending, depreciated at ``delta`` a year and started at
    ``SGA / (growth + delta)``. Firms rich in organization capital (key talent embodied in the firm) earn
    higher returns. Built from at most ``years`` annual lags of the point-in-time trailing-year SG&A; no
    deflation by prices. Financial companies are left out.
    """
    sga = v.wide("sga_expense")
    stock = _capitalized(np.where(sga >= 0.0, sga, np.nan), delta, growth, years)
    return np.where(v.financial, np.nan, ratio(stock, v.wide("total_assets")))


def dividend_yield(v: PanelView, min_coverage: float = 0.90) -> np.ndarray:
    """
    Trailing one-year cash dividends per share over the split-basis share price (Litzenberger and Ramaswamy
    1979, *JFE*; Naranjo, Nimalendran and Ryngaert 1998, *JF*): high-yield stocks earn more. Read from the
    daily ``dividends`` corporate-action column (no statement publication lag); non-payers are zero.
    """
    raw = np.where(v.present, np.maximum(_zero(v.wide("dividends")), 0.0), np.nan)
    if v.has("close_unadj", "split_factor"):
        price = ratio(v.wide("close_unadj"), v.wide("split_factor"))
    elif v.has("close_unadj") and not v.has("splits"):
        price = v.wide("close_unadj")
    else:
        price = v.price
    total, count = window_sum(raw, YEAR)
    return np.where(count >= min_coverage * YEAR, ratio(total, price), np.nan)


def cash_to_assets(v: PanelView) -> np.ndarray:
    """
    Cash holdings over total assets (Palazzo 2012, *JFE* "Cash holdings, risk, and expected returns"): firms
    hoard cash as a hedge when their cash flows covary with aggregate risk, so cash-rich firms earn higher
    returns. Financial companies are left out (cash is their inventory).
    """
    return np.where(v.financial, np.nan, np.clip(ratio(v.wide("cash"), v.wide("total_assets")), 0.0, 1.0))


# --------------------------------------------------------------------------------------------- wave 3: new in factorlab
def cash_backed_value(v: PanelView, penalty: float = 0.5) -> np.ndarray:
    """
    NEW (factorlab). Earnings-quality-weighted value: the cross-sectional z-score of the *cash-backed*
    earnings yield ``min(NI, OCF) / ME`` minus ``penalty`` times the z-score of absolute accruals
    ``|NI - OCF| / TA``. Hypothesis: a cheap price on earnings that are not backed by cash (or a large gap
    between the two in either direction) is a value trap; ranking value on the smaller of the two profit
    measures, and charging for the gap, keeps the part of the value premium that survives earnings-quality
    screens (Sloan 1996; Piotroski 2000).
    """
    ni, ocf = v.wide("net_income"), v.wide("operating_cash_flow")
    cheap = cs_zscore(ratio(np.minimum(ni, ocf), v.cap), v.member)
    gap = cs_zscore(ratio(np.abs(ni - ocf), v.wide("total_assets")), v.member)
    return np.where(np.isfinite(ni) & np.isfinite(ocf), cheap - penalty * _zero(gap), np.nan)


def earnings_stability_ratio(v: PanelView, quarters: int = 12, min_quarters: int = 6, step: int = 63,
                             floor: float = 0.005) -> np.ndarray:
    """
    NEW (factorlab). The "Sharpe ratio" of profitability: mean over standard deviation of return on assets
    ``NI / TA`` across the last ``quarters`` quarterly snapshots (standard deviation floored at ``floor``,
    result clipped to ``[-20, 20]``). Hypothesis: investors price the level of profitability but underweight
    its persistence; durable, steadily high profitability (a moat) is mispriced relative to the same average
    with large swings, which mean-revert (Huang 2009; Fama and French 2006).
    """
    mean, std, _ = _snapshot_moments(ratio(v.wide("net_income"), v.wide("total_assets")), quarters, step, min_quarters)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.clip(mean / np.maximum(std, floor), -20.0, 20.0)
