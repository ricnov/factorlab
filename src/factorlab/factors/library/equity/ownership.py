"""
Equity factors from who owns and trades a stock: its insiders, and the investment managers that report to the SEC.

The inputs are point-in-time panel columns of the data layer:

``insider_buys``, ``insider_sales``, ``insider_silent_sellers``, ``insider_silent_buyers``
    From Forms 4 and 5, by :func:`factorlab.data.sources.sec_insiders.insider_panel`: what became public on the day (zero on
    a day without news), purchases and sales as a share of the company's market value.
``fund_ownership``, ``fund_ownership_usual``, ``fund_conviction``, ``ownership_breadth_change``
    From Form 13F, by :func:`factorlab.data.sources.sec_13f.fund_ownership_panel`: the latest quarter whose reporting deadline
    has passed. "Funds" are the FOCUSED managers of that module, a stand-in for hedge funds.

Seven factors, all with a positive sign:

* :func:`insider_opportunistic_trading` (Cohen, Malloy and Pomorski 2012) and :func:`insider_silence` (Hong and Li 2019).
* :func:`abnormal_fund_ownership` and, with the short side, :func:`net_arbitrage_trading` (Chen, Da and Huang 2019).
* :func:`fund_conviction` (Anton, Cohen and Polk 2021) and :func:`ownership_breadth_change` (Chen, Hong and Stein 2002).
* :func:`informed_agreement` (new): funds, short sellers and insiders on the same side.

Each function takes a :class:`~factorlab.factors.library.equity._wide.PanelView` and returns the raw characteristic as a
``dates x assets`` array (row ``t`` uses rows ``<= t`` only). A missing input gives NaN, never zero.

References
----------
* Cohen, L., Malloy, C. and Pomorski, L. (2012), "Decoding Inside Information", Journal of Finance 67(3), 1009-1043.
* Hong, C. and Li, F. (2019), "The Information Content of Sudden Insider Silence", Journal of Financial and
  Quantitative Analysis 54(4), 1499-1538.
* Chen, Y., Da, Z. and Huang, D. (2019), "Arbitrage Trading: The Long and the Short of It", Review of Financial
  Studies 32(4), 1608-1646.
* Anton, M., Cohen, R. B. and Polk, C. (2021), "Best Ideas", working paper (April 2021).
* Chen, J., Hong, H. and Stein, J. (2002), "Breadth of ownership and stock returns", Journal of Financial Economics
  66(2-3), 171-205.
"""
from __future__ import annotations

import numpy as np

from factorlab.factors.library.equity._wide import PanelView, cs_rank, lagged, window_sum
from factorlab.factors.library.equity.shorting import _positive_int, short_interest_ratio

__all__ = [
    "insider_opportunistic_trading", "insider_silence", "abnormal_fund_ownership", "fund_conviction",
    "ownership_breadth_change", "net_arbitrage_trading", "informed_agreement",
]

QUARTER = 63


def _news_sum(v: PanelView, plus: str, minus: str, window: int) -> np.ndarray:
    """Sum of ``plus - minus`` over the last ``window`` sessions; missing until the columns cover the whole window."""
    window = _positive_int(window, "window")
    total, count = window_sum(v.wide(plus) - v.wide(minus), window)
    rows = np.minimum(np.arange(v.shape[0]) + 1, window)[:, None]
    present, _ = window_sum(v.present.astype(float), window)
    with np.errstate(invalid="ignore"):
        # a stock listed for less than the window is judged on the sessions it has
        return np.where((rows == window) & (count > 0) & (count >= present - 0.5), total, np.nan)


def insider_opportunistic_trading(v: PanelView, window: int = QUARTER) -> np.ndarray:
    """
    Net purchases of officers and directors who do not trade by habit, as a share of market value (Cohen, Malloy and
    Pomorski 2012): insiders who depart from their routine act on what they know.

    Sum over the last ``window`` sessions of ``insider_buys - insider_sales``. Both leave out insiders who traded in the same
    calendar month in each of the three years before, and trades under a plan fixed in advance. Zero when nobody traded,
    which is the most frequent value, so the factor is traded by rank weights.

    Differences from the paper: it forms portfolios for one month on whether there was an opportunistic purchase or sale;
    here the size of the trades counts, over a quarter, because purchases are rare in large companies: of the members of the S&P 500
    on an average day since 2016, 53% had net sales in the last quarter, 38% nothing and 9% net purchases. Insiders with less than
    three years of history stay in; the paper drops them.
    """
    return _news_sum(v, "insider_buys", "insider_sales", window)


def insider_silence(v: PanelView, window: int = QUARTER) -> np.ndarray:
    """
    Insiders who broke a habit of selling, less insiders who broke a habit of buying (Hong and Li 2019): one who sold in
    this calendar month two years running and does not sell now expects a better price.

    Number of silent sellers less silent buyers that became known in the last ``window`` sessions (about three calendar
    months, the holding period of the paper). Mostly zero, so the factor is traded by rank weights.
    """
    return _news_sum(v, "insider_silent_sellers", "insider_silent_buyers", window)


def abnormal_fund_ownership(v: PanelView) -> np.ndarray:
    """
    Share of the company held by the focused managers, less what the same managers held on average over the four quarters
    before (the long side of Chen, Da and Huang 2019): stocks that hedge funds have been buying earn more.

    ``fund_ownership - fund_ownership_usual``, both from the latest quarter that is public (45 days after its end). The paper
    uses commercial lists of hedge funds; here a rule on the number of positions and the turnover picks the managers.
    """
    return v.wide("fund_ownership") - v.wide("fund_ownership_usual")


def fund_conviction(v: PanelView) -> np.ndarray:
    """
    How large the stock is in the books of the focused managers that hold it (after Anton, Cohen and Polk 2021, "Best Ideas"):
    the positions a manager makes large are the ones that earn more.

    Log of the mean over the holders of the position's weight against the average position of the same manager, at the latest
    quarter that is public; missing with fewer than five holders. The paper follows each manager's single best idea, measured
    against the market or against the manager's own portfolio; here every stock gets the average conviction of its holders, and
    the yardstick is the manager's own book (against the market's weights the measure would be company size).
    """
    return v.wide("fund_conviction").copy()


def ownership_breadth_change(v: PanelView) -> np.ndarray:
    """
    Change of the number of managers that hold the stock (Chen, Hong and Stein 2002): when fewer hold it, more of the bad
    news of those who may not sell short is missing from the price.

    Managers with a position at the end of the quarter less those with one a quarter before, over the number of managers,
    counting only managers that reported for both quarters. The paper counts mutual funds; Form 13F has every large manager.
    """
    return v.wide("ownership_breadth_change").copy()


def _abnormal_short_interest(v: PanelView) -> np.ndarray:
    """Short interest over shares outstanding, less its mean one, two, three and four quarters earlier."""
    def build() -> np.ndarray:
        ratio = short_interest_ratio(v)
        return ratio - sum(lagged(ratio, k * QUARTER) for k in range(1, 5)) / 4.0
    return v._memo("__abnormal_short_interest", build)


def net_arbitrage_trading(v: PanelView) -> np.ndarray:
    """
    Buying by hedge funds net of selling by short sellers (Chen, Da and Huang 2019): the two sides of arbitrage together
    say more than either alone, because one offsets the hedges in the other.

    :func:`abnormal_fund_ownership` less abnormal short interest, which is short interest over shares outstanding less its mean
    63, 126, 189 and 252 sessions before. FINRA's short interest starts in 2018, so the factor starts in 2019. The paper reads both
    at the end of a quarter; here each is the latest that is public.
    """
    return abnormal_fund_ownership(v) - _abnormal_short_interest(v)


def informed_agreement(v: PanelView, window: int = QUARTER) -> np.ndarray:
    """
    NEW (factorlab). Funds, short sellers and insiders on the same side.

    Hypothesis: each of the three trades for reasons of its own as well (a fund to meet redemptions, a short seller to hedge
    a convertible bond, an insider to pay taxes), and these reasons have nothing to do with one another. What the three do
    at the same time is what they know about the company.

    Mean of three cross-sectional ranks over the universe: :func:`abnormal_fund_ownership`, abnormal short interest with the
    sign changed (as in :func:`net_arbitrage_trading`), and :func:`insider_opportunistic_trading`. All three must be known.
    """
    parts = (abnormal_fund_ownership(v), -_abnormal_short_interest(v), insider_opportunistic_trading(v, window))
    known = v.member & np.all([np.isfinite(p) for p in parts], axis=0)
    return np.where(known, sum(cs_rank(p, known) for p in parts) / 3.0, np.nan)
