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

from factorlab.factors.library.equity._wide import PanelView, cs_zscore, lagged, ratio

__all__ = [
    "book_to_price", "earnings_yield", "gross_profitability", "operating_profitability", "cash_operating_profitability", "return_on_equity",
    "asset_growth", "net_stock_issuance", "net_payout_yield", "net_external_financing", "accruals",
    "net_operating_assets", "piotroski_f", "cash_flow_yield", "free_cash_flow_yield", "sales_to_price",
    "ebitda_to_ev", "intangible_value", "rd_to_market", "operating_leverage", "profit_growth", "quality",
    "earnings_surprise", "revenue_surprise",
]

YEAR = 252


def _zero(a: np.ndarray) -> np.ndarray:
    return np.nan_to_num(a, nan=0.0)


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
    elif v.has("adj_close"):
        price = v.price                      # total-return price: dividends bias the growth by the yield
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
    paid, bought, sold = v.optional("dividends_paid"), v.optional("buybacks"), v.optional("stock_issued")
    total = _zero(paid) + _zero(bought) - _zero(sold)
    return np.where(_any_known(paid, bought), ratio(total, v.cap), np.nan)


def net_external_financing(v: PanelView) -> np.ndarray:
    """
    Cash raised from shareholders and lenders over the year, net of what was paid back, over total assets
    (Bradshaw, Richardson and Sloan 2006): firms that raise capital earn less.
    """
    sold, bought, paid = v.optional("stock_issued"), v.optional("buybacks"), v.optional("dividends_paid")
    borrowed, repaid = v.optional("debt_issued"), v.optional("debt_repaid")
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
    return ratio(v.wide("operating_cash_flow") - _zero(v.optional("capex")), v.cap)


def sales_to_price(v: PanelView) -> np.ndarray:
    """Revenue over the capitalization (Barbee, Mukherji and Raines 1996)."""
    return ratio(v.wide("revenue"), v.cap)


def ebitda_to_ev(v: PanelView) -> np.ndarray:
    """
    Operating income plus depreciation, over enterprise value (capitalization plus debt minus cash): the value
    measure Loughran and Wellman (2011) find most reliable.
    """
    ebitda = v.wide("operating_income") + _zero(v.optional("depreciation"))
    debt = _zero(v.optional("long_term_debt")) + _zero(v.optional("short_term_debt"))
    return ratio(ebitda, v.cap + debt - _zero(v.optional("cash")))


def intangible_value(v: PanelView, depreciation: float = 0.20, growth: float = 0.10) -> np.ndarray:
    """
    Book-to-market with intangible capital added to book equity and goodwill removed (Eisfeldt, Kim and
    Papanikolaou 2022). Intangible capital is the stock of past selling, general, administrative and research
    spending, written off at ``depreciation`` a year and started at ``spending / (growth + depreciation)``.
    """
    spending = v.optional("sga_expense") + _zero(v.optional("rd_expense"))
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
    return ratio(book, v.cap)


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
    Standardized change of a trailing-twelve-month figure when a new quarter becomes known.

    The change of a trailing-twelve-month sum from one quarter to the next is the quarter's figure minus the
    same quarter a year before: the surprise against a seasonal random walk. It is divided by the standard
    deviation of the stock's last ``history`` such changes and carried for ``max_age`` bars.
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
        change = np.where((gap >= 80) & (gap <= 100), x[new] - x[new - 1], np.nan)
        for k, row in enumerate(new):
            past = change[max(0, k - history):k]
            past = past[np.isfinite(past)]
            if not np.isfinite(change[k]) or len(past) < min_history:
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

    The value appears when the quarterly report is filed, days or weeks after the earnings release, so this
    is the drift that is left once the 10-Q is public.
    """
    period_col = period_col or f"{value_col}_fiscal_period"
    return _surprise(v.wide(value_col), v.wide(period_col), max_age=max_age)


def revenue_surprise(v: PanelView, max_age: int = 100) -> np.ndarray:
    """Standardized unexpected revenue (Jegadeesh and Livnat 2006), built like :func:`earnings_surprise`."""
    return _surprise(v.wide("revenue"), v.wide("revenue_fiscal_period"), max_age=max_age)
