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

from typing import Optional, Tuple

import numpy as np

from factorlab.factors.library.equity._wide import (
    PanelView, _masked, cs_rank, cs_zscore, lagged, ratio, rolling_std, window_sum,
)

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
    # wave 4
    "mohanram_g_score", "expected_investment_growth", "chs_distress_risk", "equity_duration",
    "composite_debt_issuance", "working_capital_accruals",
    "clientele_confirmed_value", "margin_stability_moat", "self_funded_growth_efficiency",
    # wave 5
    "inventory_productivity", "gross_margin_growth", "retained_earnings_to_market", "elastic_inventory_momentum",
    # wave 6 (Peters-Taylor intangibles & credit impulse diffusion)
    "knowledge_capital_yield", "intangible_roe", "total_q_investment", "credit_impulse_lead",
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


def _traded_price(v: PanelView) -> Optional[np.ndarray]:
    """
    The price paid on the day, on today's split basis: ``close_unadj / split_factor``. None when the panel has
    no unadjusted close. The total-return price is no substitute where a LEVEL is needed: it is scaled down by
    every dividend paid after the date, so a yield over it knows the dividends of the following years. None as
    well for a panel that has ``splits`` or a ``share_factor`` and no ``split_factor``: it says that there were
    splits, and not which basis its prices and dividends are on.
    """
    if v.has("close_unadj", "split_factor"):
        return ratio(v.wide("close_unadj"), v.wide("split_factor"))
    if v.has("close_unadj") and not v.has("splits") and not v.has("share_factor"):
        return v.wide("close_unadj")
    return None


def _shares(v: PanelView) -> np.ndarray:
    """
    Shares outstanding on one split basis: capitalization over the traded price, restated for share splits. The
    ratio of a spin-off, which price sources list among the splits, is left out: no share count changed, and
    counting it would show the parent as having bought back a fifth of its shares.
    """
    if v.has("close_unadj") and (v.has("split_factor") or v.has("share_factor")):
        return ratio(v.cap, ratio(v.wide("close_unadj"), v.share_basis))
    traded = _traded_price(v)
    # without the traded price: the adjusted one, in which a spin-off counts as a split
    return ratio(v.cap, v.price if traded is None else traded) * v.spin_offs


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


#: Bars for which a statement line that has dropped out of the data keeps its last report in a comparison over
#: the year: two years, which bridges a line left out of two annual reports in a row.
CARRY = 2 * YEAR


def _carried(line: np.ndarray, limit: int = CARRY) -> np.ndarray:
    """The last reported value of a statement line where it has been missing for at most ``limit`` bars; NaN before its first report and past the limit."""
    rows = np.arange(line.shape[0]).reshape((-1,) + (1,) * (line.ndim - 1))
    last = np.maximum.accumulate(np.where(np.isfinite(line), rows, -1), axis=0)
    held = (last >= 0) & (rows - last <= limit)
    return np.where(held, np.take_along_axis(line, np.maximum(last, 0), axis=0), np.nan)


def _over_the_year(line: np.ndarray, absent: float = 0.0, limit: int = CARRY) -> Tuple[np.ndarray, np.ndarray]:
    """
    An optional statement line at the two ends of a comparison over the year: ``(now, a year ago)``.

    In a level a missing optional line counts as zero. In a change over the year that convention reads every
    hole in the data as an event: a line that drops out of the panel (a tag the company stopped using, a
    value past the staleness limit of the data layer) looks like the whole amount repaid, and its return like
    the whole amount raised. The two ends are therefore read together:

    * A line that is reported, or has been missing for at most ``limit`` bars, stands at its last report.
    * A line that has been missing for longer is left out of **both** ends (``absent`` now and a year ago): it
      does not read as repaid, and an amount last reported years ago does not stay in the level.
    * A line that stands now and did not a year ago is ``absent`` a year ago: a first report is an issue.

    On the S&P 500, 2013 to 2026, net borrowing from the cash-flow statement referees the 65,000 stock-days
    on which one of the two debt lines is missing at one end of the year. Where long-term debt vanishes, the
    zero reading is off by 7.1% of assets at the median and correlates -0.33 with net borrowing; this rule is
    off by 2.1%. Where long-term debt first appears, the zero reading correlates 0.77 with net borrowing and
    leaving the line out of both ends 0.52. Over all those stock-days the median error is 1.8% of assets with
    this rule and 2.2% with a zero for every missing value (1.25% where nothing is missing). The limit does
    not move these figures (1.8% from 0 to 756 bars); it is there so that a value depends on the last
    ``YEAR + limit`` bars only, and not on where the panel starts. The first ``YEAR`` rows have no year ago.

    What the rule does not do. (1) A line that was repaid in full and then no longer tagged is not read as
    repaid, at any time; a line reported at zero is. The referee decides for the rule on average and not in
    every case (the current portion of debt that vanishes: off by 1.7% of assets at the median with a zero,
    1.1% with the rule). (2) On the first bar past the limit the factor steps from the reading with the line
    to the reading without it, with no filing behind the step: one step where the zero convention had two,
    when the line vanished and a year later. (3) A line that returns after more than ``limit`` bars reads as
    a first report on the bars whose year ago falls where it was left out, from ``YEAR + limit`` bars after
    it vanished to ``YEAR`` bars after its return; under the zero convention every return read so for a
    whole year. On the S&P 500 one closing hole in six of long-term debt and one in four of the current
    portion is that long (about 1,600 and 8,900 stock-days of members). Carrying the year-ago end a year
    longer removes the reading for holes of up to three years and is closer to net borrowing on the 1,700
    stock-days it changes (median error 4.5% of assets against 7.9%), at the price of a fourth year of
    history before a value stops depending on where the panel starts; 46% of those readings are still
    off by more than 5% of assets (59% with this rule), and several of the long holes do end in new
    borrowing.
    """
    held = _carried(line, limit)
    held_before = lagged(held, YEAR)
    here = np.isfinite(held)
    now = np.where(here, held, absent)
    before = np.where(here & np.isfinite(held_before), held_before, absent)
    before[:YEAR] = np.nan
    return now, before


def _a_year_ago(flag: np.ndarray) -> np.ndarray:
    """A boolean panel as it was a year ago (False for the first ``YEAR`` rows)."""
    return lagged(flag.astype(float), YEAR) > 0.5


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
    debt = v.optional("long_term_debt")
    leverage = ratio(_zero(debt), assets)
    # Lower leverage counts where the debt line is reported at both dates, or at neither (no debt): a line that
    # drops out of the data is not a repayment (see ``_over_the_year``).
    comparable = np.isfinite(debt) == np.isfinite(lagged(debt, YEAR))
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
            comparable & (leverage < lagged(leverage, YEAR)),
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
    split_px = _traded_price(v)
    if v.has("dividends") and split_px is not None:
        raw_div = np.where(v.present, np.nan_to_num(v.wide("dividends"), nan=0.0), np.nan)
        div_sum, div_cnt = window_sum(raw_div, YEAR)
        div_yield = np.where(div_cnt >= int(0.7 * YEAR), ratio(div_sum, split_px), np.nan)
    else:
        div_yield = ratio(_outflow(v.optional("dividends_paid")), v.cap)
    div_fallback = ratio(_outflow(v.optional("dividends_paid")), v.cap)
    div_yield = np.where(np.isfinite(div_yield), div_yield, _zero(div_fallback))

    issuance = net_stock_issuance(v)
    assets = v.wide("total_assets")
    has_lag_assets = np.isfinite(lagged(assets, YEAR))
    # A line that has dropped out of the data is not a repayment (see ``_over_the_year``).
    lt, lt_before = _over_the_year(v.optional("long_term_debt"))
    st, st_before = _over_the_year(v.optional("short_term_debt"))
    cash, cash_before = _over_the_year(v.optional("cash"))
    d_net_debt = (lt + st - cash) - (lt_before + st_before - cash_before)
    d_net_debt_yield = np.where(has_lag_assets, ratio(d_net_debt, v.cap), 0.0)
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
    # The optional lines are read at the two ends of the year together (see ``_over_the_year``), in the level as
    # in its change: a hole in the debt line is not a jump in the return on capital.
    lt, lt_before = _over_the_year(v.optional("long_term_debt"))
    st, st_before = _over_the_year(v.optional("short_term_debt"))
    cash, cash_before = _over_the_year(v.optional("cash"))
    dep, dep_before = _over_the_year(v.optional("depreciation"), absent=np.nan)
    cx, cx_before = _over_the_year(_outflow(v.optional("capex")), absent=np.nan)

    def cash_roic(ocf, be, ta, debt, cash, dep, cx, financial):
        maint = np.where(
            np.isfinite(dep) & np.isfinite(cx),
            np.minimum(np.maximum(dep, 0.0), cx),
            np.where(np.isfinite(dep), np.maximum(dep, 0.0), 0.5 * _zero(cx)),
        )
        inv_cap = np.maximum(be + debt - cash, 0.25 * ta)
        return np.where(financial, np.nan, np.clip(ratio(ocf - maint, inv_cap), -1.5, 2.0))

    croic = cash_roic(ocf, be, ta, lt + st, cash, dep, cx, v.financial)
    d_croic = croic - cash_roic(lagged(ocf, YEAR), lagged(be, YEAR), lagged(ta, YEAR), lt_before + st_before,
                                cash_before, dep_before, cx_before, _a_year_ago(v.financial))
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
    # A line that has dropped out of the data is not a repayment (see ``_over_the_year``).
    covered = (~v.financial) & (np.isfinite(raw_lt) | np.isfinite(raw_st) | np.isfinite(raw_cash))
    lt, lt_before = _over_the_year(raw_lt)
    st, st_before = _over_the_year(raw_st)
    cash, cash_before = _over_the_year(raw_cash)
    net_cash_ta = np.where(covered, np.clip(ratio(cash - lt - st, ta), -2.0, 2.0), np.nan)
    net_cash_before = np.where(_a_year_ago(covered),
                               np.clip(ratio(cash_before - lt_before - st_before, lagged(ta, YEAR)), -2.0, 2.0), np.nan)
    d_net_cash = net_cash_ta - net_cash_before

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
    (no change); indices are clipped to ``[0.25, 4]``. Three lines are read at the two ends of the year
    together (see ``_over_the_year``), so that a hole in the data is not a change: PPE in the asset quality,
    current liabilities and long-term debt in the leverage. Financial companies are left out.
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
    # The optional lines of the asset-quality and leverage indices are read at the two ends of the year together
    # (see ``_over_the_year``): a tag absent from one filing is not a change over the year.
    ta_before, ca_before = lagged(ta, YEAR), lagged(ca, YEAR)
    ppe_now, ppe_before = _over_the_year(ppe)
    soft = np.where(np.isfinite(ca), 1.0 - ratio(ca + ppe_now, ta), np.nan)
    soft_before = np.where(np.isfinite(ca_before), 1.0 - ratio(ca_before + ppe_before, ta_before), np.nan)
    aqi = _index(np.where(soft > 0.0, soft, np.nan), np.where(soft_before > 0.0, soft_before, np.nan))
    sgi = np.clip(ratio(sales, lagged(sales, YEAR)), 0.25, 4.0)
    dep = v.optional("depreciation")
    depi = yoy_inverse(np.where(np.isfinite(ppe), ratio(dep, dep + ppe), np.nan))
    sgai = yoy(ratio(v.optional("sga_expense"), sales))
    cl, ltd = v.optional("current_liabilities"), v.optional("long_term_debt")
    known = _any_known(cl, ltd)
    cl_now, cl_before = _over_the_year(cl)
    ltd_now, ltd_before = _over_the_year(ltd)
    lvgi = _index(ratio(np.where(known, cl_now + ltd_now, np.nan), ta),
                  ratio(np.where(_a_year_ago(known), cl_before + ltd_before, np.nan), ta_before))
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
    The debt and cash lines are read at the two ends of the year together, so that a hole in the data is not
    a change in turnover (see ``_over_the_year``). Financial companies are left out.
    """
    lt, lt_before = _over_the_year(v.optional("long_term_debt"))
    st, st_before = _over_the_year(v.optional("short_term_debt"))
    cash, cash_before = _over_the_year(v.optional("cash"))
    equity, sales = v.wide("book_equity"), v.wide("revenue")

    def turnover(sales, noa, financial):
        return np.where(financial, np.nan, np.clip(ratio(sales, noa), 0.0, cap))

    return (turnover(sales, lt + st + equity - cash, v.financial)
            - turnover(lagged(sales, YEAR), lt_before + st_before + lagged(equity, YEAR) - cash_before,
                       _a_year_ago(v.financial)))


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
    daily ``dividends`` corporate-action column (no statement publication lag); non-payers are zero. The price
    is the unadjusted close ``close_unadj`` (over ``split_factor`` where the panel has splits), never the
    total-return price, which is scaled by the dividends paid after the date.
    """
    raw = np.where(v.present, np.maximum(_zero(v.wide("dividends")), 0.0), np.nan)
    price = _traded_price(v)
    if price is None:
        raise KeyError("dividend_yield needs the unadjusted close 'close_unadj' (and 'split_factor' where the "
                       "panel has a 'splits' or a 'share_factor' column).")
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


# --------------------------------------------------------------------------------------------- wave 4: published & new
def _industry_or_universe_median(v: PanelView, values: np.ndarray) -> np.ndarray:
    """
    Row-wise industry median among active universe members (falling back to cross-sectional median when an
    industry is missing or has only one member on the date). Zero warnings on empty rows.
    """
    import warnings

    n_rows, _ = v.shape
    out = np.full(v.shape, np.nan, dtype=float)
    valid = v.member & np.isfinite(values)
    if not valid.any():
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        univ_med = np.nanmedian(np.where(valid, values, np.nan), axis=1, keepdims=True)
    out[:] = np.broadcast_to(univ_med, v.shape)
    if not v.has(v.industry_col):
        # no industry column at all: every stock is compared with the universe, as for an unknown industry
        return np.where(v.member, out, np.nan)
    ind = v.industry
    has_ind = valid & (ind >= 0)
    if has_ind.any():
        max_g = int(ind[has_ind].max())
        for g in range(max_g + 1):
            m_g = has_ind & (ind == g)
            if not m_g.any():
                continue
            has_two = m_g.sum(axis=1) >= 2
            if not has_two.any():
                continue
            sub = np.where(m_g[has_two], values[has_two], np.nan)
            med_g = np.nanmedian(sub, axis=1, keepdims=True)
            rows = np.flatnonzero(has_two)
            out[rows] = np.where(m_g[has_two], med_g, out[rows])
    return np.where(v.member, out, np.nan)


def mohanram_g_score(v: PanelView) -> np.ndarray:
    """
    Mohanram (2005, *RAST*, "Separating Winners from Losers among Low Book-to-Market Stocks") eight-signal
    growth-quality G-score (0 to 8): industry-beating return on assets (``G1``), industry-beating operating
    cash flow to assets (``G2``), operating cash flow above net income (``G3``), below-industry earnings
    variability (``G4``) and sales-growth variability (``G5``), and above-industry R&D (``G6``), capital
    expenditure (``G7``), and SG&A/marketing intensity (``G8``). Financial companies are left out.

    Departures from the paper: the variability of earnings and of sales growth is measured over eight quarterly
    snapshots (two years) where the paper uses five years, and ``G8`` uses SG&A because the free statements
    carry no advertising line. Without an industry column the comparison is with the universe median.
    """
    ta = np.where(v.wide("total_assets") > 0.0, v.wide("total_assets"), np.nan)
    ni = v.wide("net_income")
    ocf = v.wide("operating_cash_flow")
    roa = np.where(v.financial, np.nan, ratio(ni, ta))
    cf_ta = np.where(v.financial, np.nan, ratio(ocf, ta))
    _, roa_std, _ = _snapshot_moments(roa, n=8, step=63, min_n=4)
    sg = np.where(v.financial, np.nan, sales_growth(v))
    _, sg_std, _ = _snapshot_moments(np.clip(sg, -2.0, 5.0), n=8, step=63, min_n=4)

    rd_ta = np.where(v.financial, np.nan, ratio(np.maximum(_zero(v.optional("rd_expense")), 0.0), ta))
    cx_ta = np.where(v.financial, np.nan, ratio(np.maximum(_zero(_outflow(v.optional("capex"))), 0.0), ta))
    sga_ta = np.where(v.financial, np.nan, ratio(np.maximum(_zero(v.optional("sga_expense")), 0.0), ta))

    med_roa = _industry_or_universe_median(v, roa)
    med_cf = _industry_or_universe_median(v, cf_ta)
    med_roa_std = _industry_or_universe_median(v, roa_std)
    med_sg_std = _industry_or_universe_median(v, sg_std)
    med_rd = _industry_or_universe_median(v, rd_ta)
    med_cx = _industry_or_universe_median(v, cx_ta)
    med_sga = _industry_or_universe_median(v, sga_ta)

    with np.errstate(invalid="ignore"):
        g1 = np.isfinite(roa) & np.isfinite(med_roa) & (roa > med_roa)
        g2 = np.isfinite(cf_ta) & np.isfinite(med_cf) & (cf_ta > med_cf)
        g3 = np.isfinite(ocf) & np.isfinite(ni) & (ocf > ni)
        g4 = np.isfinite(roa_std) & np.isfinite(med_roa_std) & (roa_std < med_roa_std)
        g5 = np.isfinite(sg_std) & np.isfinite(med_sg_std) & (sg_std < med_sg_std)
        g6 = np.isfinite(rd_ta) & np.isfinite(med_rd) & (rd_ta > med_rd) & (rd_ta > 0.0)
        g7 = np.isfinite(cx_ta) & np.isfinite(med_cx) & (cx_ta > med_cx) & (cx_ta > 0.0)
        g8 = np.isfinite(sga_ta) & np.isfinite(med_sga) & (sga_ta > med_sga) & (sga_ta > 0.0)
    score = (
        g1.astype(float)
        + g2.astype(float)
        + g3.astype(float)
        + g4.astype(float)
        + g5.astype(float)
        + g6.astype(float)
        + g7.astype(float)
        + g8.astype(float)
    )
    usable = np.isfinite(roa) & np.isfinite(cf_ta) & np.isfinite(med_roa) & (~v.financial)
    return np.where(usable, score, np.nan)


def expected_investment_growth(
    v: PanelView, step: int = 21, n_betas: int = 12, min_betas: int = 3, ridge: float = 0.05
) -> np.ndarray:
    """
    Expected one-year investment-to-assets growth ``E_t[Delta(I/A)]`` of the Hou, Mo, Xue and Zhang (2021,
    *Review of Finance*, "An Augmented q-Factor Model with Expected Growth") ``q^5`` model. Every ``step`` bars, realized
    one-year change in investment-to-assets ``Delta(I/A)_f = ag_f - ag_{f-252}`` is regressed cross-sectionally
    on predictors known 252 bars earlier — Tobin's log ``q``, operating cash profitability
    (``cash_operating_profitability``, or ``operating_cash_flow / total_assets`` before a full year of
    working-capital lags is observed), and standardized change in ``return_on_equity`` — and the causal
    trailing average of the Fama-MacBeth slopes is applied to today's standardized predictors. High expected
    investment growth earns higher returns (``sign = +1``), in sharp contrast to past realized ``asset_growth``
    (``sign = -1``).
    """
    ta = np.where(v.wide("total_assets") > 0.0, v.wide("total_assets"), np.nan)
    debt = _zero(v.optional("long_term_debt")) + _zero(v.optional("short_term_debt"))
    with np.errstate(invalid="ignore", divide="ignore"):
        log_q = np.where((~v.financial) & (v.cap > 0.0), np.log(ratio(v.cap + debt, ta)), np.nan)
    cop_raw = cash_operating_profitability(v)
    ocf_ta = np.where(v.financial, np.nan, ratio(v.optional("operating_cash_flow"), ta))
    cop_eff = np.where(np.isfinite(cop_raw), cop_raw, np.where(np.isfinite(ocf_ta), ocf_ta, operating_profitability(v)))
    roe = np.where(v.financial, np.nan, np.clip(return_on_equity(v), -2.0, 2.0))
    z_droe_1y = cs_zscore(roe - lagged(roe, YEAR), v.member)
    z_droe_1q = cs_zscore(roe - lagged(roe, 63), v.member)
    z_droe = np.where(np.isfinite(z_droe_1y), z_droe_1y, z_droe_1q)

    # Realized 1-year change in investment-to-assets Delta(I/A)_f = (I/A)_f - (I/A)_{f-252} (never level I/A):
    # uses full 1-year pre-formation ag_{f-252} once f >= 504, and annualized 2-quarter pre-formation investment rate
    # at bars 378..503 so steady-state high-growth firms have Delta(I/A) = 0 without level-ag sign contamination.
    ag = np.where(v.financial, np.nan, np.clip(asset_growth(v), -0.8, 3.0))
    ta_lag_6m = lagged(ta, 126)
    with np.errstate(invalid="ignore", divide="ignore"):
        ia_6m = np.where(
            (~v.financial) & (ta_lag_6m > 0.0),
            np.clip((ta / ta_lag_6m) ** 2 - 1.0, -0.8, 3.0),
            np.nan,
        )
    ag_pre_1y = lagged(ag, YEAR)
    ag_pre_6m = lagged(ia_6m, YEAR)
    ag_pre = np.where(np.isfinite(ag_pre_1y), ag_pre_1y, ag_pre_6m)
    d_ia = ag - ag_pre

    signals = np.stack(
        [
            cs_zscore(log_q, v.member),
            cs_zscore(cop_eff, v.member),
            z_droe,
        ]
    )
    n_sig = signals.shape[0]
    n_rows = v.shape[0]
    first = YEAR + 126
    out = np.full(v.shape, np.nan, dtype=float)
    if n_rows <= first:
        return out
    formations = list(range(first, n_rows, int(step)))
    slopes = np.full((len(formations), n_sig), np.nan, dtype=float)
    for i, f in enumerate(formations):
        x = signals[:, f - YEAR, :].T
        y = d_ia[f]
        ok = v.member[f - YEAR] & v.member[f] & np.isfinite(x).all(axis=1) & np.isfinite(y)
        n_ok = int(ok.sum())
        if n_ok < n_sig + 1:
            continue
        xo = x[ok] - x[ok].mean(axis=0, keepdims=True)
        yo = y[ok] - float(y[ok].mean())
        slopes[i] = np.linalg.solve(xo.T @ xo + float(ridge) * n_ok * np.eye(n_sig), xo.T @ yo)
    good = np.isfinite(slopes).all(axis=1)
    for i, f in enumerate(formations):
        win_slice = slice(max(0, i - int(n_betas) + 1), i + 1)
        recent = slopes[win_slice][good[win_slice]]
        if len(recent) < int(min_betas):
            continue
        stop = formations[i + 1] if i + 1 < len(formations) else n_rows
        pred = np.einsum("k,ktn->tn", recent.mean(axis=0), signals[:, f:stop, :])
        valid_now = np.isfinite(signals[:, f:stop, :]).all(axis=0) & (~v.financial[f:stop])
        out[f:stop] = np.where(valid_now, pred, np.nan)
    return out


def chs_distress_risk(v: PanelView) -> np.ndarray:
    """
    Hybrid market-and-accounting financial distress logit index of Campbell, Hilscher and Szilagyi (2008,
    *JF*, "In Search of Distress Risk", Table IV 12-month model, size-neutralized): combines geometrically
    weighted 4-quarter market-valued profitability ``NIMTAAVG`` (scaling trailing-12-month ``net_income`` by
    ``0.25`` to quarterly ``NIMTA`` units), market-valued leverage ``TLMTA = TL / (ME + TL)``, liquidity
    ``CASHMTA = Cash / (ME + TL)``, 12-month geometrically decaying monthly excess log return ``EXRETAVG``
    (half-life 3 months, ``phi = 2^(-1/3)``), annualized 63-bar daily return volatility ``SIGMA``, and
    market-to-adjusted-book ``MB``. Distressed firms with high failure scores earn anomalously low subsequent
    returns (``sign = -1``).

    Departures from the paper: the paper averages four quarterly profits with weights that halve every quarter
    (0.533 on the latest). The panel carries trailing-twelve-month figures, so the four lags here overlap and
    the latest quarter ends with a weight of about 0.09. Relative size and the price per share, two of the
    paper's eight variables, are left out. Read the value as a distress score "after" the paper, not as its
    fitted failure probability.
    """
    ta = np.where(v.wide("total_assets") > 0.0, v.wide("total_assets"), np.nan)
    be = v.wide("book_equity")
    tl_opt = v.optional("total_liabilities")
    tl = np.maximum(np.where(np.isfinite(tl_opt), tl_opt, ta - be), 0.0)
    mta = np.where((v.cap > 0.0) & np.isfinite(tl), v.cap + tl, np.nan)

    nimta_0 = np.clip(ratio(0.25 * v.wide("net_income"), mta), -1.0, 1.0)
    # 4-quarter geometric weighting (phi = 2^(-1/3) across lags 0, 63, 126, 189) as in CHS (2008) eq. (2)
    q_phi = 2.0 ** (-1.0 / 3.0)
    q_weights = np.array([q_phi ** k for k in range(4)], dtype=float)
    nimta_num = np.zeros(v.shape, dtype=float)
    nimta_den = np.zeros(v.shape, dtype=float)
    for k, w_k in enumerate(q_weights):
        nk = lagged(nimta_0, k * 63)
        fin_k = np.isfinite(nk)
        nimta_num += np.where(fin_k, w_k * nk, 0.0)
        nimta_den += np.where(fin_k, w_k, 0.0)
    nimta = np.where(nimta_den > 0.0, nimta_num / np.where(nimta_den > 0.0, nimta_den, 1.0), np.nan)

    tlmta = np.clip(ratio(tl, mta), 0.0, 1.0)
    cashmta = np.clip(ratio(np.maximum(v.wide("cash"), 0.0), mta), 0.0, 1.0)

    with np.errstate(invalid="ignore"):
        m_log = np.log1p(np.clip(v.market, -0.95, None))[:, None]
    ex_daily = v.logret - m_log
    ex_1m_sum, ex_1m_cnt = window_sum(ex_daily, 21)
    ex_1m = _masked(ex_1m_sum, ex_1m_cnt, 15)
    ex_num = np.zeros(v.shape, dtype=float)
    ex_den = np.zeros(v.shape, dtype=float)
    m_weights = np.array([q_phi ** m for m in range(12)], dtype=float)
    for m_idx, w_m in enumerate(m_weights):
        em = lagged(ex_1m, m_idx * 21)
        fin_m = np.isfinite(em)
        ex_num += np.where(fin_m, w_m * em, 0.0)
        ex_den += np.where(fin_m, w_m, 0.0)
    exret = np.where(ex_den >= float(m_weights[:3].sum()) - 1e-9, np.clip(ex_num / np.where(ex_den > 0.0, ex_den, 1.0), -1.5, 1.5), np.nan)
    sigma = np.clip(rolling_std(v.ret, 63, min_periods=30) * np.sqrt(float(YEAR)), 0.02, 3.0)

    adj_be = be + 0.10 * (v.cap - be)
    adj_be = np.where(np.isfinite(adj_be), np.where(adj_be > 0.0, adj_be, 0.01 * mta), np.nan)
    mb = np.clip(ratio(v.cap, adj_be), 0.05, 20.0)

    logit = (
        -9.16
        - 20.26 * nimta
        + 1.42 * tlmta
        - 7.13 * exret
        + 1.41 * sigma
        - 2.13 * cashmta
        + 0.075 * mb
    )
    ok = np.isfinite(nimta) & np.isfinite(tlmta) & np.isfinite(exret) & np.isfinite(sigma) & np.isfinite(cashmta)
    return np.where(ok, logit, np.nan)


def equity_duration(
    v: PanelView,
    horizon_years: int = 12,
    discount_rate: float = 0.12,
    long_run_growth: float = 0.06,
    roe_persist: float = 0.57,
    growth_persist: float = 0.41,
) -> np.ndarray:
    """
    Implied Macaulay equity cash-flow duration (Dechow, Sloan and Soliman 2004, *RAST*; Weber 2018, *JFE*;
    Gormsen and Lazarus 2023, *JF*, "Duration-Driven Returns"). Projects ``horizon_years`` of clean-surplus
    equity distributions ``CF_t = BE_{t-1} * (ROE_t - g_t)`` as ``ROE`` and sustainable reinvestment growth
    ``g`` (blending trailing sales growth and asset reinvestment growth) mean-revert toward ``discount_rate``
    and ``long_run_growth`` via AR(1) persistence ``roe_persist`` and ``growth_persist``, assigning remaining
    market value ``ME - PV_finite`` to a terminal perpetuity of duration ``T + (1 + r) / r``. Short-duration
    equities outperform long-duration growth equities (catalogue ``sign = -1``).
    """
    be = np.where(v.wide("book_equity") > 0.0, v.wide("book_equity"), np.nan)
    me = np.where(v.cap > 0.0, v.cap, np.nan)
    roe = np.clip(ratio(v.wide("net_income"), be), -0.50, 1.00)
    sg = sales_growth(v)
    ag = asset_growth(v) if v.has("total_assets") else sg
    g_raw = np.where(np.isfinite(sg) & np.isfinite(ag), 0.65 * sg + 0.35 * ag, sg)
    g = np.clip(g_raw, -0.35, 0.80)
    ok = np.isfinite(be) & np.isfinite(me) & np.isfinite(roe) & np.isfinite(g)

    r = float(discount_rate)
    g_inf = float(long_run_growth)
    be_curr = np.where(ok, be, np.nan)
    roe_curr = np.where(ok, roe, np.nan)
    g_curr = np.where(ok, g, np.nan)
    pv_sum = np.zeros(v.shape, dtype=float)
    w_pv_sum = np.zeros(v.shape, dtype=float)

    for yr in range(1, int(horizon_years) + 1):
        roe_curr = r + float(roe_persist) * (roe_curr - r)
        g_curr = g_inf + float(growth_persist) * (g_curr - g_inf)
        be_next = be_curr * (1.0 + g_curr)
        cf_t = be_curr * roe_curr - (be_next - be_curr)
        disc = (1.0 + r) ** yr
        pv_t = cf_t / disc
        pv_sum += np.where(ok, pv_t, 0.0)
        w_pv_sum += np.where(ok, float(yr) * pv_t, 0.0)
        be_curr = be_next

    term_dur = float(horizon_years) + (1.0 + r) / r
    dur = ratio(w_pv_sum + term_dur * (me - pv_sum), me)
    return np.where(ok, np.clip(dur, 1.0, 50.0), np.nan)


def composite_debt_issuance(v: PanelView) -> np.ndarray:
    """
    One-year log growth in total book debt ``log((LTD_t + STD_t) / (LTD_{t-252} + STD_{t-252}))`` (Spiess and
    Affleck-Graves 1999, *JFE*; Lyandres, Sun and Zhang 2008, *RFS*; the JKP ``debt_issuance`` cluster), with
    ``1% * TA`` boundary padding when either endpoint is zero so debt initiations (``0 -> >0``) and full debt
    retirements (``>0 -> 0``) remain finite. A debt line counts as zero before the company first reports it,
    and one that drops out of the data is not read as repaid: against net borrowing from the cash-flow
    statement, a line that appears is debt raised and a line that vanishes is a hole in the data (see
    ``_over_the_year``). Firms expanding debt aggressively earn lower subsequent stock returns
    (``sign = -1``; financial companies excluded).
    """
    lt, st = v.optional("long_term_debt"), v.optional("short_term_debt")
    ta = v.optional("total_assets")
    covered = _any_known(lt, st) & (~v.financial)
    lt_now, lt_before = _over_the_year(lt)
    st_now, st_before = _over_the_year(st)
    debt = np.where(covered, np.maximum(lt_now + st_now, 0.0), np.nan)
    debt_lag = np.where(_a_year_ago(covered), np.maximum(lt_before + st_before, 0.0), np.nan)
    ta_lag = lagged(ta, YEAR)
    both_fin = np.isfinite(debt) & np.isfinite(debt_lag)
    both_pos = both_fin & (debt > 0.0) & (debt_lag > 0.0)
    both_zero = both_fin & (debt == 0.0) & (debt_lag == 0.0)
    boundary = both_fin & (~both_pos) & (~both_zero) & np.isfinite(ta) & (ta > 0.0) & np.isfinite(ta_lag) & (ta_lag > 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        exact_log = np.where(both_pos, np.log(ratio(debt, debt_lag)), np.nan)
        bound_log = np.where(boundary, np.log(ratio(debt + 0.01 * ta, debt_lag + 0.01 * ta_lag)), np.nan)
        raw = np.where(both_zero, 0.0, np.where(both_pos, exact_log, bound_log))
        return np.clip(raw, -3.0, 3.0)


def working_capital_accruals(v: PanelView) -> np.ndarray:
    """
    Balance-sheet non-cash working-capital accruals ``(Delta(AR + Inv - AP - DefRev) - Dep) / avg(TA)``
    (Sloan 1996, *TAR*; Richardson, Sloan, Soliman and Tuna 2005, *JAE*). Isolates operating working-capital
    bloat (channel-stuffing receivables and unsold inventory net of supplier credit) directly from balance
    sheets rather than cash-flow-statement ``NI - OCF`` accruals; high working-capital accruals mean-revert
    and earn lower returns (``sign = -1``; financial companies excluded).
    """
    ta = np.where(v.wide("total_assets") > 0.0, v.wide("total_assets"), np.nan)
    ta_lag = np.where(lagged(ta, YEAR) > 0.0, lagged(ta, YEAR), np.nan)
    avg_ta = 0.5 * (ta + ta_lag)

    ar, inv = v.optional("receivables"), v.optional("inventory")
    ap, drev = v.optional("payables"), v.optional("deferred_revenue")
    ca, cl = v.optional("current_assets"), v.optional("current_liabilities")
    cash, std = v.optional("cash"), v.optional("short_term_debt")
    dep = _zero(v.optional("depreciation"))

    def _delta_known(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        prev = lagged(arr, YEAR)
        both = np.isfinite(arr) & np.isfinite(prev)
        return np.where(both, arr - prev, 0.0), both

    d_ar, k_ar = _delta_known(ar)
    d_inv, k_inv = _delta_known(inv)
    d_ap, k_ap = _delta_known(ap)
    d_drev, k_drev = _delta_known(drev)
    has_line_delta = k_ar | k_inv | k_ap | k_drev
    d_nwc_lines = d_ar + d_inv - d_ap - d_drev

    d_ca, k_ca = _delta_known(ca)
    d_cash, _ = _delta_known(cash)
    d_cl, k_cl = _delta_known(cl)
    d_std, _ = _delta_known(std)
    d_nwc_broad = (d_ca - d_cash) - (d_cl - d_std)
    d_nwc = np.where(has_line_delta, d_nwc_lines, np.where(k_ca | k_cl, d_nwc_broad, np.nan))
    ok = (~v.financial) & np.isfinite(d_nwc) & np.isfinite(avg_ta)
    return np.where(ok, np.clip(ratio(d_nwc - dep, avg_ta), -1.5, 1.5), np.nan)


def clientele_confirmed_value(v: PanelView, flow_window: int = 63, min_coverage: float = 0.75) -> np.ndarray:
    """
    NEW (factorlab). Intangible-adjusted value confirmed by daytime institutional accumulation: combines
    centred cross-sectional ranks ``r_v`` of ``intangible_value`` and ``r_f`` of ``flow_window``-bar daytime
    minus half-overnight log return ``sum(day - 0.5 * night)`` via ``min(max(r_v, 0), max(r_f, 0)) -
    min(max(-r_v, 0), max(-r_f, 0)) + 0.20 * (r_v + r_f)``. Hypothesis (after Eisfeldt, Kim and Papanikolaou
    2022 and Lou, Polk and Skouras 2019): value traps are cheap stocks that institutions sell during regular
    hours while retail traders buy at the open; requiring positive daytime institutional accumulation isolates
    undervalued firms undergoing genuine institutional re-rating.
    """
    from factorlab.factors.library.equity.price import _day_night

    rv = cs_rank(intangible_value(v), v.member)
    day, night = _day_night(v)
    f_sum, f_cnt = window_sum(day - 0.5 * night, flow_window)
    flow = _masked(f_sum, f_cnt, min_coverage * flow_window)
    rf = cs_rank(flow, v.member)
    both = np.isfinite(rv) & np.isfinite(rf)
    pos = np.minimum(np.maximum(rv, 0.0), np.maximum(rf, 0.0))
    neg = np.minimum(np.maximum(-rv, 0.0), np.maximum(-rf, 0.0))
    return np.where(both, (pos - neg) + 0.20 * (rv + rf), np.nan)


def margin_stability_moat(
    v: PanelView, quarters: int = 12, min_quarters: int = 6, step: int = 63
) -> np.ndarray:
    """
    NEW (factorlab). Pricing-power stability and trajectory moat index (financial companies excluded):
    equal-weighted cross-sectional z-score composite of low multi-year gross-margin dispersion
    ``-log(std(GP / Sales) + 0.005)`` across ``quarters`` quarterly snapshots and one-year gross-margin
    expansion ``Delta(GP / Sales)``. Hypothesis (after Novy-Marx 2013): isolating margin *stability and
    direction* rather than static margin level separates durable pricing-power franchises from cyclical
    commodity peak-margin traps.
    """
    sales = np.where(v.wide("revenue") > 0.0, v.wide("revenue"), np.nan)
    gm = np.where(v.financial, np.nan, np.clip(ratio(_gross_profit(v), sales), -1.0, 1.0))
    _, std_gm, _ = _snapshot_moments(gm, n=quarters, step=step, min_n=min_quarters)
    with np.errstate(invalid="ignore"):
        low_vol_gm = np.where(np.isfinite(std_gm), -np.log(std_gm + 0.005), np.nan)
    d_gm = gm - lagged(gm, YEAR)
    z_stab = cs_zscore(low_vol_gm, v.member)
    z_exp = cs_zscore(d_gm, v.member)
    both = (~v.financial) & np.isfinite(z_stab) & np.isfinite(z_exp)
    return np.where(both, 0.5 * (z_stab + z_exp), np.nan)


def self_funded_growth_efficiency(v: PanelView) -> np.ndarray:
    """
    NEW (factorlab). Capital-light organic scale efficiency (financial companies excluded):
    ``0.5 * (z(sales_growth) - z(asset_growth)) + 0.5 * z(operating_cash_flow / total_assets)``. Hypothesis
    (after Cooper, Gulen and Schill 2008 and Ball et al. 2016): top-line expansion that outpaces balance-sheet
    asset growth while generating abundant operating cash flow captures scalable, self-funding business models
    free of empire-building dilution.
    """
    ta = np.where(v.wide("total_assets") > 0.0, v.wide("total_assets"), np.nan)
    sg = np.where(v.financial, np.nan, np.clip(sales_growth(v), -0.9, 3.0))
    ag = np.where(v.financial, np.nan, np.clip(asset_growth(v), -0.9, 3.0))
    ocf_ta = np.where(v.financial, np.nan, np.clip(ratio(v.wide("operating_cash_flow"), ta), -1.5, 1.5))
    z_sg = cs_zscore(sg, v.member)
    z_ag = cs_zscore(ag, v.member)
    z_cf = cs_zscore(ocf_ta, v.member)
    ok = (~v.financial) & np.isfinite(z_sg) & np.isfinite(z_ag) & np.isfinite(z_cf)
    return np.where(ok, 0.5 * (z_sg - z_ag) + 0.5 * z_cf, np.nan)


def inventory_productivity(v: PanelView) -> np.ndarray:
    """
    One-year log growth in inventory turnover ``Delta log(COGS / Inventory)`` (falling back to
    ``Revenue / Inventory`` at both dates when ``cost_of_revenue`` is absent at either; financial companies excluded) (Alan, Gao and
    Gaur 2014, *Management Science*, "Does Inventory Productivity Predict Future Stock Returns?"). Rising
    inventory turnover reflects accelerating end-demand sell-through and lean supply-chain execution ahead of
    consensus earnings revisions (``sign = +1``).
    """
    inv = np.where((~v.financial) & (v.wide("inventory") > 0.0), v.wide("inventory"), np.nan)
    cogs, cogs_lag = v.optional("cost_of_revenue"), lagged(v.optional("cost_of_revenue"), YEAR)
    rev, rev_lag = v.wide("revenue"), lagged(v.wide("revenue"), YEAR)
    # The same measure at both dates: cost of revenue where both filings report it, revenue at both otherwise.
    # Cost of revenue over inventory against revenue over inventory a year earlier is not a change in turnover.
    has_cogs = np.isfinite(cogs) & (cogs > 0.0) & np.isfinite(cogs_lag) & (cogs_lag > 0.0)
    flow = np.where(has_cogs, cogs, np.where(rev > 0.0, rev, np.nan))
    flow_lag = np.where(has_cogs, cogs_lag, np.where(rev_lag > 0.0, rev_lag, np.nan))
    turn = ratio(flow, inv)
    turn_lag = ratio(flow_lag, lagged(inv, YEAR))
    ok = (~v.financial) & np.isfinite(turn) & (turn > 0.0) & np.isfinite(turn_lag) & (turn_lag > 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok, np.clip(np.log(ratio(turn, turn_lag)), -2.5, 2.5), np.nan)


def gross_margin_growth(v: PanelView) -> np.ndarray:
    """
    One-year change in gross profit margin ``(GP_t / Sales_t) - (GP_{t-252} / Sales_{t-252})`` (Abarbanell and
    Bushee 1997, *TAR*; Piotroski 2000, *JAR*; Novy-Marx 2013, *JFE*). Isolates pure unit pricing-power
    expansion independent of asset-scale growth (``sign = +1``; financial companies excluded).
    """
    sales = np.where((~v.financial) & (v.wide("revenue") > 0.0), v.wide("revenue"), np.nan)
    gm = np.where(v.financial, np.nan, np.clip(ratio(_gross_profit(v), sales), -1.0, 1.0))
    gm_lag = lagged(gm, YEAR)
    ok = (~v.financial) & np.isfinite(gm) & np.isfinite(gm_lag)
    return np.where(ok, np.clip(gm - gm_lag, -1.0, 1.0), np.nan)


def retained_earnings_to_market(v: PanelView) -> np.ndarray:
    """
    Retained earnings-to-market ratio ``RE_t / ME_t`` (Ball, Gerakos, Linnainmaa and Nikolaev 2020, *JFE*,
    "Earnings, retained earnings, and book-to-market in the cross section of expected returns"). Book-to-market
    predicts stock returns through accumulated *earned* undistributed profits rather than contributed
    share-issuance capital. Uses reported balance-sheet ``retained_earnings / mkt_cap`` directly wherever
    ``retained_earnings`` is present (SEC XBRL ``RetainedEarningsAccumulatedDeficit`` and Yahoo balance-sheet
    ``Retained Earnings``), falling back to trailing 3-year cumulative retained income minus net external share
    issuance over ``mkt_cap`` when balance-sheet ``retained_earnings`` is absent (``sign = +1``).
    """
    me = np.where(v.cap > 0.0, v.cap, np.nan)
    re_col = v.optional("retained_earnings")
    ni = v.wide("net_income")
    be = v.wide("book_equity")
    div_paid = np.maximum(_zero(v.optional("dividends_paid")), 0.0)
    stk_iss = v.optional("stock_issued")
    buybacks = v.optional("buybacks")

    retained_1y = ni - div_paid
    be_lag = lagged(be, YEAR)
    cs_iss_1y = np.where(
        np.isfinite(be) & np.isfinite(be_lag) & np.isfinite(retained_1y),
        np.maximum((be - be_lag) - retained_1y, 0.0),
        0.0,
    )
    has_cf_iss = _any_known(stk_iss, buybacks)
    net_iss_1y = np.where(has_cf_iss, _zero(stk_iss) - _zero(buybacks), cs_iss_1y)
    flow_1y = retained_1y - net_iss_1y

    cum_num = np.zeros(v.shape, dtype=float)
    cum_cnt = np.zeros(v.shape, dtype=float)
    for k_yr in range(3):
        fk = lagged(flow_1y, k_yr * YEAR)
        fin_k = np.isfinite(fk)
        cum_num += np.where(fin_k, fk, 0.0)
        cum_cnt += np.where(fin_k, 1.0, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cum_flow_3y = np.where(cum_cnt > 0.0, cum_num * (3.0 / np.maximum(cum_cnt, 1.0)), np.nan)
        proxy_re = np.where(np.isfinite(be) & np.isfinite(cum_flow_3y), 0.35 * be + cum_flow_3y, cum_flow_3y)

    eff_re = np.where(np.isfinite(re_col), re_col, proxy_re)
    ok = np.isfinite(eff_re) & np.isfinite(me)
    return np.where(ok, np.clip(ratio(eff_re, me), -5.0, 10.0), np.nan)


def elastic_inventory_momentum(v: PanelView) -> np.ndarray:
    """
    NEW (factorlab). Demand-pulled inventory velocity confirmed by gross-margin expansion (financial companies
    excluded): ``0.5 * (z_inv + z_gm) + 0.5 * (min(max(z_inv, 0), max(z_gm, 0)) - min(max(-z_inv, 0),
    max(-z_gm, 0)))``, where ``z_inv`` and ``z_gm`` are cross-sectional z-scores of ``inventory_productivity``
    and ``gross_margin_growth``. Hypothesis (after Alan, Gao and Gaur 2014 and Abarbanell and Bushee 1997):
    separates genuine customer demand pull (inventory turns faster *while* margins expand) from distressed
    clearance markdowns (inventory liquidated by sacrificing margins; ``sign = +1``).
    """
    z_inv = cs_zscore(inventory_productivity(v), v.member)
    z_gm = cs_zscore(gross_margin_growth(v), v.member)
    ok = (~v.financial) & np.isfinite(z_inv) & np.isfinite(z_gm)
    pos = np.minimum(np.maximum(z_inv, 0.0), np.maximum(z_gm, 0.0))
    neg = np.minimum(np.maximum(-z_inv, 0.0), np.maximum(-z_gm, 0.0))
    return np.where(ok, 0.5 * (z_inv + z_gm) + 0.5 * (pos - neg), np.nan)


# --------------------------------------------------------------------------------------------- wave 6: intangibles & credit impulse
def _peters_taylor_intangibles(
    v: PanelView,
    delta_rd: float = 0.15,
    delta_org: float = 0.20,
    growth: float = 0.10,
    years: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Separate perpetual-inventory Knowledge Capital (100% of R&D depreciated at ``delta_rd=0.15``) and
    Organization Capital (30% of SG&A depreciated at ``delta_org=0.20``), alongside physical PPE and
    balance-sheet external intangibles, following Peters and Taylor (2017, *JFE*).
    """
    ta = np.where(v.wide("total_assets") > 0.0, v.wide("total_assets"), np.nan)
    sga_raw = v.wide("sga_expense")
    sga_flow = np.where(np.isfinite(ta) & (sga_raw >= 0.0), 0.30 * sga_raw, np.nan)
    rd_opt = v.optional("rd_expense")
    # Non-reporting industrial filers have zero R&D flow rather than missing knowledge capital
    rd_flow = np.where(np.isfinite(ta), np.maximum(_zero(rd_opt), 0.0), np.nan)

    k_know = _capitalized(rd_flow, delta_rd, growth, years)
    k_org = _capitalized(sga_flow, delta_org, growth, years)

    ppe_opt = v.optional("ppe_net")
    ca_opt = v.optional("current_assets")
    gw = np.maximum(_zero(v.optional("goodwill")), 0.0)
    intang = np.maximum(_zero(v.optional("intangibles")), 0.0)
    k_ext = gw + intang
    ppe_proxy = np.where(
        np.isfinite(ca_opt),
        np.maximum(ta - np.maximum(ca_opt, 0.0) - k_ext, 0.10 * ta),
        0.35 * ta,
    )
    k_phy = np.where(np.isfinite(ppe_opt) & (ppe_opt >= 0.0), ppe_opt, ppe_proxy)
    return k_know, k_org, k_phy, k_ext, rd_flow, sga_flow


def knowledge_capital_yield(v: PanelView) -> np.ndarray:
    """
    Internal intangible capital yield ``(K_know + K_org) / EV`` (Peters and Taylor 2017, *JFE*; Eisfeldt, Kim
    and Papanikolaou 2022, *RFS*). Capitalizes 100% of R&D at 15% annual depreciation (Knowledge Capital) and
    30% of SG&A at 20% annual depreciation (Organization Capital) separately via perpetual inventory and scales
    by enterprise value (financial companies excluded; ``sign = +1``).
    """
    k_know, k_org, _, _, _, _ = _peters_taylor_intangibles(v)
    net_debt = np.maximum(
        _zero(v.optional("long_term_debt")) + _zero(v.optional("short_term_debt")) - _zero(v.optional("cash")),
        0.0,
    )
    ev = np.where(v.cap > 0.0, v.cap + net_debt, np.nan)
    ok = (~v.financial) & np.isfinite(k_know) & np.isfinite(k_org) & np.isfinite(ev)
    return np.where(ok, np.clip(ratio(k_know + k_org, ev), 0.0, 10.0), np.nan)


def intangible_roe(v: PanelView) -> np.ndarray:
    """
    Intangible-capitalized Return on Equity ``(NetIncome + RD + 0.30*SGA - Amort_int) / (BookEquity + K_int)``
    (Lev and Srivastava 2019; Peters and Taylor 2017, *JFE*). Restores GAAP-expensed knowledge and organization
    investments to earnings while deducting economic amortization ``0.15 * K_know_{t-1} + 0.20 * K_org_{t-1}``
    and adding ``K_int = K_know + K_org`` to book equity, removing conservative accounting distortion across R&D
    and brand franchises (financial companies excluded; ``sign = +1``).
    """
    k_know, k_org, _, _, rd_flow, sga_flow = _peters_taylor_intangibles(v)
    ni = v.wide("net_income")
    be = v.wide("book_equity")
    k_know_lag = lagged(k_know, YEAR)
    k_org_lag = lagged(k_org, YEAR)
    k_know_prev = np.where(np.isfinite(k_know_lag), k_know_lag, k_know / 1.10)
    k_org_prev = np.where(np.isfinite(k_org_lag), k_org_lag, k_org / 1.10)
    amort = 0.15 * k_know_prev + 0.20 * k_org_prev
    ni_adj = ni + rd_flow + sga_flow - amort
    be_adj = np.where((be + k_know + k_org) > 0.0, be + k_know + k_org, np.nan)
    ok = (~v.financial) & np.isfinite(ni_adj) & np.isfinite(be_adj)
    return np.where(ok, np.clip(ratio(ni_adj, be_adj), -2.0, 3.0), np.nan)


def total_q_investment(v: PanelView) -> np.ndarray:
    """
    NEW (factorlab). Total physical plus intangible investment rate ``(CapEx + RD + 0.30*SGA) / K_tot``, where
    replacement-cost total capital ``K_tot = K_phy + K_know + K_org + K_ext`` combines physical PPE, capitalized
    knowledge and organization stocks, and balance-sheet external intangibles. The rate and the capital stocks are
    those of Peters and Taylor (2017, *JFE* 123(2), "Intangible capital and the investment-q relation"), who relate
    investment to total q and do not test returns. The hypothesis is factorlab's: under q-theory a high total
    investment rate relative to replacement capital is followed by lower stock returns, as a high rate of physical
    investment is (financial companies excluded; ``sign = -1``). Gulen, Li, Peters and Zekhnini (2025, *Management
    Science* 71(2)) test factor models whose investment characteristic is adjusted for intangible capital off the
    balance sheet, a different construction.
    """
    k_know, k_org, k_phy, k_ext, rd_flow, sga_flow = _peters_taylor_intangibles(v)
    cx = np.maximum(_zero(_outflow(v.optional("capex"))), 0.0)
    k_tot = np.where((k_phy + k_know + k_org + k_ext) > 0.0, k_phy + k_know + k_org + k_ext, np.nan)
    ok = (~v.financial) & np.isfinite(k_tot) & np.isfinite(rd_flow) & np.isfinite(sga_flow)
    return np.where(ok, np.clip(ratio(cx + rd_flow + sga_flow, k_tot), 0.0, 3.0), np.nan)


def credit_impulse_lead(v: PanelView, window: int = 21) -> np.ndarray:
    """
    NEW (factorlab). Equity-implied structural credit-impulse diffusion (after Friewald, Wagner and Zechner
    2014, *JF*, and Merton 1974).

    Constructs each non-financial firm's structural solvency score ``z_solv`` from 1-year market-leverage
    reduction ``-Delta(TL / (ME + TL))`` and operating cash-flow debt coverage ``OCF / max(Debt, 0.05 * TA)``,
    measures the causal daily cross-sectional credit-health factor return ``f_cred(t) = mean_i(z_solv(t-1, i) * r(t, i))``,
    and interacts its trailing ``window``-session standardized impulse with firm-level solvency and market
    leverage so delayed equity repricing of credit-spread compression and flight-to-quality regimes is captured
    causally without look-ahead (``sign = +1``).
    """
    ta = np.where(v.wide("total_assets") > 0.0, v.wide("total_assets"), np.nan)
    be = v.wide("book_equity")
    ocf = v.wide("operating_cash_flow")
    me = np.where(v.cap > 0.0, v.cap, np.nan)
    tl_opt = v.optional("total_liabilities")
    tl = np.maximum(np.where(np.isfinite(tl_opt), tl_opt, ta - be), 0.0)
    debt = np.maximum(_zero(v.optional("long_term_debt")) + _zero(v.optional("short_term_debt")), 0.0)

    mkt_lev = np.where((~v.financial) & np.isfinite(me) & np.isfinite(tl), ratio(tl, me + tl), np.nan)
    delev_1y = -(mkt_lev - lagged(mkt_lev, YEAR))
    cf_cov = np.where(
        (~v.financial) & np.isfinite(ocf) & np.isfinite(ta),
        np.clip(ratio(ocf, np.maximum(debt, 0.05 * ta)), -2.0, 4.0),
        np.nan,
    )
    z_delev = cs_zscore(delev_1y, v.member)
    z_cov = cs_zscore(cf_cov, v.member)
    solv_raw = np.where(np.isfinite(z_delev) & np.isfinite(z_cov), 0.5 * (z_delev + z_cov), z_cov)
    z_solv = cs_zscore(solv_raw, v.member)

    z_lag = lagged(z_solv, 1)
    r_mat = v.ret
    pair_ok = v.member & np.isfinite(z_lag) & np.isfinite(r_mat)
    cnt = pair_ok.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f_cred = np.where(
            cnt >= 4,
            np.where(pair_ok, z_lag * r_mat, 0.0).sum(axis=1) / np.maximum(cnt, 1),
            np.nan,
        )

    w = max(int(window), 5)
    f_col = f_cred[:, None]
    f_sum, f_cnt = window_sum(f_col, w)
    f_vol = rolling_std(f_col, max(3 * w, 42), min_periods=w)
    with np.errstate(invalid="ignore", divide="ignore"):
        imp = np.where(
            (f_cnt >= int(0.7 * w)) & (f_vol > 1e-10),
            np.clip(f_sum / (np.sqrt(float(w)) * np.maximum(f_vol, 1e-10)), -2.5, 2.5),
            0.0,
        )

    u_lev = cs_rank(mkt_lev, v.member)
    ok = (~v.financial) & v.member & np.isfinite(z_solv) & np.isfinite(u_lev) & (f_cnt >= int(0.7 * w))
    score = 0.55 * (1.0 + 0.5 * np.maximum(imp, 0.0)) * z_solv - 0.45 * imp * u_lev
    return np.where(ok, score, np.nan)



