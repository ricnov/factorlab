"""
Equity factors from prices and volumes.

Each function takes a :class:`~factorlab.factors.library.equity._wide.PanelView` and returns a
``dates x assets`` array whose row ``t`` uses data up to the close of date ``t`` only. The values are the raw
characteristics as the papers define them; which direction earns the premium is recorded in the catalogue
(:data:`~factorlab.factors.library.equity.catalog.EQUITY_FACTORS`), not folded into the value.
"""
from __future__ import annotations

import warnings
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from factorlab.factors.library.equity._wide import (
    PanelView, _masked, cs_rank, cs_zscore, lagged, ratio, rolling_mean, rolling_std, window_sum,
)

__all__ = [
    "size", "market_beta", "idiosyncratic_volatility", "short_term_reversal", "share_turnover",
    "momentum", "intermediate_momentum", "residual_momentum", "industry_momentum", "industry_relative_return",
    "seasonality", "turnover_momentum", "intraday_momentum", "overnight_momentum", "tug_of_war", "left_tail",
    "market_correlation", "abnormal_volume", "volume_variability", "capital_gains_overhang",
    "pairs_return_divergence", "residual_peer_lead", "similar_stock_momentum", "volume_weighted_momentum",
]


# --------------------------------------------------------------------------------------------- the usual styles
def size(v: PanelView) -> np.ndarray:
    """Log of the market capitalization (Banz 1981)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(np.where(v.present, v.cap, np.nan))


def _market_model(v: PanelView, window: int, min_periods: int) -> Tuple[np.ndarray, np.ndarray]:
    def build() -> np.ndarray:
        r = v.ret
        m = np.where(np.isfinite(r), v.market[:, None], np.nan)
        sr, n = window_sum(r, window)
        sm, _ = window_sum(m, window)
        srr, _ = window_sum(r * r, window)
        srm, _ = window_sum(r * m, window)
        smm, _ = window_sum(m * m, window)
        with np.errstate(invalid="ignore", divide="ignore"):
            var_m = smm - sm * sm / n
            beta = (srm - sr * sm / n) / var_m
            residual = (srr - sr * sr / n) - beta * beta * var_m
            vol = np.sqrt(np.clip(residual, 0.0, None) / (n - 2.0))
        ok = n >= min_periods
        return np.stack([np.where(ok, beta, np.nan), np.where(ok, vol, np.nan)])
    both = v._memo(f"__market_model_{window}_{min_periods}", build)
    return both[0], both[1]


def market_beta(v: PanelView, window: int = 252, min_periods: int = 126) -> np.ndarray:
    """Slope of the daily return on the market return over the last ``window`` bars (low beta earns more than the CAPM says: Frazzini and Pedersen 2014)."""
    return _market_model(v, window, min_periods)[0]


def idiosyncratic_volatility(v: PanelView, window: int = 252, min_periods: int = 126) -> np.ndarray:
    """Standard deviation of the market-model residuals over the last ``window`` bars (Ang, Hodrick, Xing and Zhang 2006)."""
    return _market_model(v, window, min_periods)[1]


def short_term_reversal(v: PanelView, window: int = 21, min_coverage: float = 0.8) -> np.ndarray:
    """Log return over the last ``window`` bars (Jegadeesh 1990: last month's winners lose)."""
    total, count = window_sum(v.logret, window)
    return _masked(total, count, min_coverage * window)


def share_turnover(v: PanelView, window: int = 63) -> np.ndarray:
    """Log of the average daily traded value over the capitalization (Datar, Naik and Radcliffe 1998: heavily traded stocks earn less)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(_turnover(v, window))


# --------------------------------------------------------------------------------------------- momentum family
def momentum(v: PanelView, window: int = 252, skip: int = 21, min_coverage: float = 0.8) -> np.ndarray:
    """Log return from ``window`` to ``skip`` bars ago (Jegadeesh and Titman 1993)."""
    total, count = window_sum(v.logret, window, skip)
    return _masked(total, count, min_coverage * (window - skip))


def intermediate_momentum(v: PanelView, window: int = 252, skip: int = 126, min_coverage: float = 0.8) -> np.ndarray:
    """Log return from 12 to 7 months ago: Novy-Marx (2012) finds momentum sits in this older half of the year."""
    return momentum(v, window=window, skip=skip, min_coverage=min_coverage)


def residual_momentum(v: PanelView, window: int = 252, skip: int = 21, beta_window: int = 504,
                      min_coverage: float = 0.8) -> np.ndarray:
    """
    Momentum of the return left after the market: the sum of market-model residuals from ``window`` to ``skip``
    bars ago over their standard deviation (Blitz, Huij and Martens 2011, with the market as the only factor).

    The beta is the one of the last ``beta_window`` bars. The intercept is not removed, so a stock that beat
    its beta-adjusted benchmark steadily scores high; dividing by the residual volatility favours steady
    winners over volatile ones.
    """
    r = v.ret
    m = np.where(np.isfinite(r), v.market[:, None], np.nan)
    sr, n = window_sum(r, beta_window)
    sm, _ = window_sum(m, beta_window)
    srm, _ = window_sum(r * m, beta_window)
    smm, _ = window_sum(m * m, beta_window)
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = (srm - sr * sm / n) / (smm - sm * sm / n)
    beta = np.where(n >= min_coverage * beta_window / 2.0, beta, np.nan)

    wr, k = window_sum(r, window, skip)
    wm, _ = window_sum(m, window, skip)
    wrr, _ = window_sum(r * r, window, skip)
    wrm, _ = window_sum(r * m, window, skip)
    wmm, _ = window_sum(m * m, window, skip)
    with np.errstate(invalid="ignore", divide="ignore"):
        total = wr - beta * wm
        var = (wrr - 2.0 * beta * wrm + beta * beta * wmm) / k - (total / k) ** 2
        out = total / np.sqrt(np.clip(var, 1e-12, None) * k)
    return np.where(k >= min_coverage * (window - skip), out, np.nan)


def _industry_return(v: PanelView) -> np.ndarray:
    return v._memo("__industry_return", lambda: v.industry_mean(v.ret, weighted=True))


def industry_momentum(v: PanelView, window: int = 126, skip: int = 0, min_coverage: float = 0.8) -> np.ndarray:
    """
    Return of the stock's industry over the last ``window`` bars (Moskowitz and Grinblatt 1999). With
    ``window=21`` it is the one-month industry momentum of Blitz, Hanauer, Honarvar, Huisman and van Vliet (2023).
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        log_industry = np.log1p(np.where(v.present, _industry_return(v), np.nan))
    total, count = window_sum(log_industry, window, skip)
    return _masked(total, count, min_coverage * (window - skip))


def industry_relative_return(v: PanelView, window: int = 21, min_coverage: float = 0.8) -> np.ndarray:
    """
    The stock's return over the last ``window`` bars minus the average of its industry. Its reversal is
    stronger and cleaner than that of the raw return (Da, Liu and Schaumburg 2014).
    """
    total, count = window_sum(v.logret, window)
    own = _masked(total, count, min_coverage * window)
    return own - v.industry_mean(own, weighted=False)


def seasonality(v: PanelView, years: int = 5, window: int = 21, min_years: int = 2, year_bars: int = 252) -> np.ndarray:
    """
    Average return over the ``window`` bars that followed the same date in each of the last ``years`` years
    (Heston and Sadka 2008: stocks tend to repeat their relative return of the same calendar month).
    """
    total = np.zeros(v.shape)
    seen = np.zeros(v.shape)
    for k in range(1, years + 1):
        part, count = window_sum(v.logret, year_bars * k, year_bars * k - window)
        ok = count >= 0.7 * window
        total += np.where(ok, part, 0.0)
        seen += ok
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(seen >= min_years, total / seen, np.nan)


def _turnover(v: PanelView, window: int) -> np.ndarray:
    return rolling_mean(ratio(v.dollar_volume, v.cap), window, min_periods=max(window // 2, 1))


def turnover_momentum(v: PanelView, window: int = 21, min_coverage: float = 0.8) -> np.ndarray:
    """
    Last month's return times last month's share turnover, both as centred cross-sectional ranks
    (Medhat and Schmeling 2022: among heavily traded stocks the last month's winners keep winning, among
    thinly traded ones they reverse). Positive for high-turnover winners and low-turnover losers.
    """
    total, count = window_sum(v.logret, window)
    past = _masked(total, count, min_coverage * window)
    return 4.0 * cs_rank(past, v.member) * cs_rank(_turnover(v, window), v.member)


def _day_night(v: PanelView) -> Tuple[np.ndarray, np.ndarray]:
    def build() -> np.ndarray:
        opening = v.wide("open")
        with np.errstate(invalid="ignore", divide="ignore"):
            day = np.log(np.where((opening > 0.0) & v.present, v.price / opening, np.nan))
            night = np.log(np.where(opening > 0.0, opening / lagged(v.price, 1), np.nan))
        return np.stack([day, night])
    both = v._memo("__day_night", build)
    return both[0], both[1]


def intraday_momentum(v: PanelView, window: int = 252, skip: int = 21, min_coverage: float = 0.8) -> np.ndarray:
    """
    Momentum from open-to-close returns only. Barardehi, Bogousslavsky and Muravyev (2023) find that momentum
    and reversal come from the returns made while the market trades.
    """
    total, count = window_sum(_day_night(v)[0], window, skip)
    return _masked(total, count, min_coverage * (window - skip))


def overnight_momentum(v: PanelView, window: int = 252, skip: int = 21, min_coverage: float = 0.8) -> np.ndarray:
    """Momentum from close-to-open returns only (the companion of :func:`intraday_momentum`)."""
    total, count = window_sum(_day_night(v)[1], window, skip)
    return _masked(total, count, min_coverage * (window - skip))


def tug_of_war(v: PanelView, window: int = 21, baseline: int = 252) -> np.ndarray:
    """
    How often a positive overnight return was followed by a negative open-to-close return in the last
    ``window`` bars, minus the stock's frequency over the ``baseline`` bars before (Akbas, Boehmer, Jiang and
    Koch 2022: an unusually intense daily tug of war between overnight buyers and daytime sellers is followed
    by higher returns).
    """
    day, night = _day_night(v)
    both = np.isfinite(day) & np.isfinite(night)
    flag = np.where(both, ((night > 0.0) & (day < 0.0)).astype(float), np.nan)
    recent = rolling_mean(flag, window, min_periods=int(0.7 * window))
    usual = rolling_mean(flag, baseline, min_periods=baseline // 2, skip=window)
    return recent - usual


# --------------------------------------------------------------------------------------------- risk and volume
def left_tail(v: PanelView, window: int = 252, quantile: float = 0.05, min_periods: int = 200) -> np.ndarray:
    """
    The ``quantile`` of daily returns over the last ``window`` bars: a negative number, more negative for stocks
    with a heavier left tail. Atilgan, Bali, Demirtas and Gunaydin (2020): stocks with large recent losses
    keep under-performing ("left-tail momentum"), so a higher (milder) value goes with a higher return.
    """
    return v.frame(v.ret).rolling(window, min_periods=min_periods).quantile(quantile).to_numpy()


def market_correlation(v: PanelView, window: int = 756, min_periods: int = 252, overlap: int = 3) -> np.ndarray:
    """
    Correlation with the market of overlapping ``overlap``-day returns over the last ``window`` bars. Low
    correlation earns the premium in "betting against correlation" (Asness, Frazzini, Gormsen and Pedersen 2020).
    """
    r, n = window_sum(v.logret, overlap)
    r = np.where(n >= overlap, r, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        m, _ = window_sum(np.log1p(v.market)[:, None], overlap)
    m = np.where(np.isfinite(r), m, np.nan)
    sr, k = window_sum(r, window)
    sm, _ = window_sum(m, window)
    srr, _ = window_sum(r * r, window)
    smm, _ = window_sum(m * m, window)
    srm, _ = window_sum(r * m, window)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = srm - sr * sm / k
        out = cov / np.sqrt(np.clip((srr - sr * sr / k) * (smm - sm * sm / k), 1e-24, None))
    return np.where(k >= min_periods, out, np.nan)


def abnormal_volume(v: PanelView, window: int = 5, baseline: int = 63) -> np.ndarray:
    """
    Log of the average traded value over the last ``window`` bars over the average of the ``baseline`` bars
    before. Gervais, Kaniel and Mingelgrin (2001): unusually high volume is followed by higher returns.
    """
    volume = np.where(v.dollar_volume > 0.0, v.dollar_volume, np.nan)
    recent = rolling_mean(volume, window, min_periods=max(window - 1, 1))
    usual = rolling_mean(volume, baseline, min_periods=baseline // 2, skip=window)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(ratio(recent, usual))


def volume_variability(v: PanelView, window: int = 252, min_periods: int = 126) -> np.ndarray:
    """
    Standard deviation over mean of the daily traded value. Chordia, Subrahmanyam and Anshuman (2001): stocks
    with more variable trading activity earn lower returns.
    """
    volume = np.where(v.dollar_volume > 0.0, v.dollar_volume, np.nan)
    return ratio(rolling_std(volume, window, min_periods), rolling_mean(volume, window, min_periods))


def capital_gains_overhang(v: PanelView, min_updates: int = 126) -> np.ndarray:
    """
    ``(price - reference price) / price``, where the reference price is the average cost of today's holders:
    each day the fraction of shares that traded resets to today's price (Grinblatt and Han 2005). Holders
    with gains sell too early and those with losses hold on, so a high value is followed by higher returns.
    """
    price = v.price
    turnover = np.clip(np.nan_to_num(ratio(v.dollar_volume, v.cap), nan=0.0), 0.0, 1.0)
    reference = np.full(v.shape[1], np.nan)
    updates = np.zeros(v.shape[1])
    out = np.full(v.shape, np.nan)
    for t in range(v.shape[0]):
        p, share = price[t], turnover[t]
        ok = np.isfinite(p)
        start = ok & ~np.isfinite(reference)
        reference = np.where(start, p, reference)
        move = ok & ~start
        reference = np.where(move, share * p + (1.0 - share) * reference, reference)
        updates += move & (share > 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[t] = np.where(ok & (updates >= min_updates), (p - reference) / p, np.nan)
    return out


def volume_weighted_momentum(v: PanelView, window: int = 252, skip: int = 21, min_coverage: float = 0.8) -> np.ndarray:
    """
    NEW (factorlab). Momentum that counts each day's return in proportion to that day's traded value, minus
    plain momentum over the same days. The hypothesis: a return made on heavy volume reflects information and
    persists, one made on thin volume reflects price pressure and fades (the daily logic of Llorente,
    Michaely, Saar and Wang 2002, applied to the 12-month formation window).
    """
    volume = np.where((v.dollar_volume > 0.0) & np.isfinite(v.logret), v.dollar_volume, np.nan)
    r = np.where(np.isfinite(volume), v.logret, np.nan)
    weighted, count = window_sum(r * volume, window, skip)
    total_volume, _ = window_sum(volume, window, skip)
    plain, _ = window_sum(r, window, skip)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = weighted / (total_volume / count) - plain
    return np.where(count >= min_coverage * (window - skip), out, np.nan)


# --------------------------------------------------------------------------------------------- peer groups
def _formation_rows(n_rows: int, first: int, step: int) -> List[int]:
    return list(range(first, n_rows, step))


def _top_correlated(returns: np.ndarray, n_peers: int) -> Tuple[np.ndarray, np.ndarray]:
    """For each column: indices of the ``n_peers`` most correlated other columns (returns have no NaN)."""
    x = returns - returns.mean(axis=0)
    norm = np.sqrt((x * x).sum(axis=0))
    x = x / np.where(norm > 0.0, norm, np.inf)
    corr = x.T @ x
    np.fill_diagonal(corr, -np.inf)
    k = min(n_peers, corr.shape[0] - 1)
    peers = np.argpartition(-corr, k - 1, axis=1)[:, :k]
    return peers, corr


def _peer_signal(v: PanelView, base: np.ndarray, payoff: np.ndarray, n_peers: int, window: int, step: int,
                 min_coverage: float, with_beta: bool) -> np.ndarray:
    """
    Shared engine of the correlation-peer factors. Every ``step`` bars the peers of each universe member are
    the ``n_peers`` members whose ``base`` series correlated most with its own over the last ``window`` bars.
    Until the next formation the value is ``beta x (mean payoff of the peers) - own payoff``. A universe with
    fewer than ``2 x n_peers + 1`` members uses half of the other members as peers.
    """
    n_rows, n_assets = v.shape
    out = np.full(v.shape, np.nan)
    finite = np.isfinite(base)
    for f in _formation_rows(n_rows, window - 1, step):
        block = slice(f - window + 1, f + 1)
        ok = v.member[f] & (finite[block].sum(axis=0) >= min_coverage * window)
        cols = np.flatnonzero(ok)
        k = min(n_peers, (len(cols) - 1) // 2)             # in a small universe: at most half of the others
        if k < 1:
            continue
        history = np.where(finite[block][:, cols], base[block][:, cols], 0.0)
        peers, _ = _top_correlated(history, k)
        beta = np.ones(len(cols))
        if with_beta:
            basket = history[:, peers].mean(axis=2)
            centred = basket - basket.mean(axis=0)
            var = (centred * centred).sum(axis=0)
            cov = (centred * (history - history.mean(axis=0))).sum(axis=0)
            beta = np.where(var > 0.0, cov / np.where(var > 0.0, var, 1.0), 1.0)
        rows = slice(f, min(f + step, n_rows))
        value = payoff[rows][:, cols]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            basket_now = np.nanmean(value[:, peers], axis=2)
        out[rows, cols] = beta * basket_now - value
    return out


def pairs_return_divergence(v: PanelView, n_peers: int = 50, window: int = 252, step: int = 21, horizon: int = 21,
                            min_coverage: float = 0.9) -> np.ndarray:
    """
    Return of the stock's ``n_peers`` most correlated stocks over the last ``horizon`` bars, scaled by the
    stock's beta to that basket, minus the stock's own return (Chen, Chen, Chen and Li 2019). A stock that
    lagged its pairs catches up.
    """
    total, count = window_sum(v.logret, horizon)
    recent = np.expm1(_masked(total, count, 0.8 * horizon))
    return _peer_signal(v, v.ret, recent, n_peers, window, step, min_coverage, with_beta=True)


def residual_peer_lead(v: PanelView, n_peers: int = 20, window: int = 252, step: int = 21, horizon: int = 5,
                       min_coverage: float = 0.9) -> np.ndarray:
    """
    NEW (factorlab). Catch-up to the peers a stock shares its *residual* return with. Returns are first taken
    relative to the stock's industry, so that the peers are not simply the other members of the sector;
    the peers are the ``n_peers`` stocks whose industry-relative returns moved most with the stock's own over
    the last ``window`` bars. The value is their average industry-relative return over the last ``horizon``
    bars minus the stock's own: news that reached the peers first.
    """
    residual = v.ret - _industry_return(v)
    total, count = window_sum(residual, horizon)
    recent = _masked(total, count, horizon - 1)
    return _peer_signal(v, residual, recent, n_peers, window, step, min_coverage, with_beta=False)


def similar_stock_momentum(v: PanelView, n_peers: int = 50, horizon: int = 21, step: int = 21,
                           characteristics: Optional[List[np.ndarray]] = None) -> np.ndarray:
    """
    Capitalization-weighted return over the last ``horizon`` bars of the ``n_peers`` stocks most similar in
    characteristics (He, Wang and Yu, "Similar Stocks"): share price, size, book-to-market, operating
    profitability and asset growth, each standardized across the universe. Similar stocks lead.

    ``characteristics`` replaces the default list with ``dates x assets`` arrays of your own.
    """
    from factorlab.factors.library.equity import fundamental as fnd

    if characteristics is None:
        raw_price = v.optional("close_unadj")
        raw_price = np.where(np.isfinite(raw_price), raw_price, v.price)
        with np.errstate(invalid="ignore", divide="ignore"):
            characteristics = [np.log(raw_price), np.log(v.cap)]
        if v.has("book_equity"):
            characteristics.append(ratio(v.wide("book_equity"), v.cap))
        if v.has("revenue", "total_assets"):
            characteristics.append(fnd.operating_profitability(v))
            characteristics.append(fnd.asset_growth(v))
    total, count = window_sum(v.logret, horizon)
    recent = np.expm1(_masked(total, count, 0.8 * horizon))
    n_rows = v.shape[0]
    out = np.full(v.shape, np.nan)
    for f in _formation_rows(n_rows, horizon, step):
        cols = np.flatnonzero(v.member[f])
        k = min(n_peers, (len(cols) - 1) // 2)
        if k < 1:
            continue
        z = np.column_stack([np.nan_to_num(cs_zscore(c[f:f + 1, cols])[0], nan=0.0) for c in characteristics])
        square = (z * z).sum(axis=1)
        distance = square[:, None] + square[None, :] - 2.0 * z @ z.T
        np.fill_diagonal(distance, np.inf)
        peers = np.argpartition(distance, k - 1, axis=1)[:, :k]
        rows = slice(f, min(f + step, n_rows))
        value = recent[rows][:, cols][:, peers]
        weight = np.where(np.isfinite(value), np.nan_to_num(v.cap[f, cols])[peers][None, :, :], 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            basket = (np.where(np.isfinite(value), value, 0.0) * weight).sum(axis=2) / weight.sum(axis=2)
        out[rows, cols] = np.where(weight.sum(axis=2) > 0.0, basket, np.nan)
    return out
