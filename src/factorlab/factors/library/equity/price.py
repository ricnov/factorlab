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
    "frog_in_the_pan", "high_52_week", "realized_semibeta", "signed_jump_asymmetry", "illiquidity_shock",
    "salience_theory", "overnight_reversal_1m", "smart_money_accumulation", "cross_industry_network_lead",
    "max_daily_return", "coskewness", "relative_downside_beta", "amihud_illiquidity", "echo_momentum",
    "intraday_range_efficiency", "downside_liquidity_resilience", "volatility_compressed_breakout",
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
        if v.price_col != "close" and v.has("close"):
            raw_close = v.wide("close")
            with np.errstate(invalid="ignore", divide="ignore"):
                adj_ratio = np.where(raw_close > 0.0, v.price / raw_close, np.nan)
            opening = opening * adj_ratio
        carried_price = v.price.copy()
        for _ in range(3):
            miss = ~np.isfinite(carried_price)
            if not miss.any():
                break
            carried_price = np.where(miss, lagged(carried_price, 1), carried_price)
        prev_price = lagged(carried_price, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            day = np.log(np.where((opening > 0.0) & v.present, v.price / opening, np.nan))
            night = np.log(np.where((opening > 0.0) & v.present, opening / prev_price, np.nan))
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


def _top_correlated(
    returns: np.ndarray,
    n_peers: int,
    exclude_same_group: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """For each column: indices of the ``n_peers`` most correlated other columns (finite-demeaned)."""
    valid = np.isfinite(returns)
    counts = np.maximum(valid.sum(axis=0, keepdims=True), 1)
    mean = np.where(valid, returns, 0.0).sum(axis=0, keepdims=True) / counts
    x = np.where(valid, returns - mean, 0.0)
    norm = np.sqrt((x * x).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        x = x / np.where(norm > 0.0, norm, np.inf)
    corr = x.T @ x
    np.fill_diagonal(corr, -np.inf)
    if exclude_same_group is not None:
        same = (exclude_same_group[:, None] == exclude_same_group[None, :]) & (exclude_same_group[:, None] >= 0)
        corr = np.where(same, -np.inf, corr)
    k = min(n_peers, corr.shape[0] - 1)
    peers = np.argpartition(-corr, k - 1, axis=1)[:, :k]
    return peers, corr


def _peer_signal(v: PanelView, base: np.ndarray, payoff: np.ndarray, n_peers: int, window: int, step: int,
                 min_coverage: float, with_beta: bool, horizon_lag: int = 0) -> np.ndarray:
    """
    Shared engine of the correlation-peer factors. Every ``step`` bars the peers of each universe member are
    the ``n_peers`` members whose ``base`` series correlated most with its own over the ``window`` bars ending
    ``horizon_lag`` bars before formation (disjoint from the current payoff window). Until the next formation
    the value is ``beta x (mean payoff of the peers) - own payoff``.
    """
    n_rows, _ = v.shape
    out = np.full(v.shape, np.nan)
    finite = np.isfinite(base)
    lag = max(int(horizon_lag), 0)
    first_row = min(window + lag - 1, n_rows)
    for f in _formation_rows(n_rows, first_row, step):
        end_pos = f - lag + 1
        start_pos = end_pos - window
        if start_pos < 0:
            continue
        block = slice(start_pos, end_pos)
        ok = v.member[f] & (finite[block].sum(axis=0) >= min_coverage * window)
        cols = np.flatnonzero(ok)
        k = min(n_peers, (len(cols) - 1) // 2)             # in a small universe: at most half of the others
        if k < 1:
            continue
        raw_hist = base[block][:, cols]
        peers, _ = _top_correlated(raw_hist, k)
        beta = np.ones(len(cols))
        if with_beta:
            valid_h = np.isfinite(raw_hist)
            h_mean = np.where(valid_h, raw_hist, 0.0).sum(axis=0, keepdims=True) / np.maximum(valid_h.sum(axis=0, keepdims=True), 1)
            history = np.where(valid_h, raw_hist - h_mean, 0.0)
            basket = history[:, peers].mean(axis=2)
            centred = basket - basket.mean(axis=0)
            var = (centred * centred).sum(axis=0)
            cov = (centred * history).sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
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
    return _peer_signal(v, v.ret, recent, n_peers, window, step, min_coverage, with_beta=True, horizon_lag=horizon)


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
    return _peer_signal(v, residual, recent, n_peers, window, step, min_coverage, with_beta=False, horizon_lag=horizon)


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
        c_row = max(f - horizon, 0)
        z = np.column_stack([np.nan_to_num(cs_zscore(c[c_row : c_row + 1, cols])[0], nan=0.0) for c in characteristics])
        square = (z * z).sum(axis=1)
        distance = square[:, None] + square[None, :] - 2.0 * z @ z.T
        np.fill_diagonal(distance, np.inf)
        peers = np.argpartition(distance, k - 1, axis=1)[:, :k]
        rows = slice(f, min(f + step, n_rows))
        value = recent[rows][:, cols][:, peers]
        cap_base = np.where(np.isfinite(v.cap[c_row, cols]), v.cap[c_row, cols], v.cap[f, cols])
        weight = np.where(np.isfinite(value), np.nan_to_num(cap_base)[peers][None, :, :], 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            basket = (np.where(np.isfinite(value), value, 0.0) * weight).sum(axis=2) / weight.sum(axis=2)
        out[rows, cols] = np.where(weight.sum(axis=2) > 0.0, basket, np.nan)
    return out


# --------------------------------------------------------------------------------------------- SOTA & novel extensions
def frog_in_the_pan(v: PanelView, window: int = 252, skip: int = 21, min_coverage: float = 0.8) -> np.ndarray:
    """
    Continuous-information momentum (Da, Gurun and Warachka 2014, "Frog in the Pan"): 12-1 month log momentum
    scaled by ``(1 - ID) / 2``, where information discreteness ``ID = sign(PRET) * (%neg - %pos)`` penalises
    returns that arrived in a few discrete jumps and rewards steady daily drift to which investors underreact.
    """
    r = v.ret
    pret, count = window_sum(v.logret, window, skip)
    pos_sum, _ = window_sum(np.where(np.isfinite(r), (r > 0.0).astype(float), np.nan), window, skip)
    neg_sum, _ = window_sum(np.where(np.isfinite(r), (r < 0.0).astype(float), np.nan), window, skip)
    need = min_coverage * (window - skip)
    with np.errstate(invalid="ignore", divide="ignore"):
        pct_pos = pos_sum / np.where(count > 0.0, count, np.nan)
        pct_neg = neg_sum / np.where(count > 0.0, count, np.nan)
        info_disc = np.sign(pret) * (pct_neg - pct_pos)
        score = pret * 0.5 * (1.0 - info_disc)
    return np.where(count >= need, score, np.nan)


def high_52_week(v: PanelView, window: int = 252, min_periods: int = 126) -> np.ndarray:
    """
    Current split- and dividend-adjusted price relative to its trailing ``window``-bar high (George and Hwang
    2004): investors anchor on the 52-week high and underreact to good news as a stock approaches it.
    """
    high_max = v.frame(v.price).rolling(window, min_periods=min_periods).max().to_numpy()
    return ratio(v.price, high_max)


def realized_semibeta(v: PanelView, window: int = 252, min_periods: int = 126) -> np.ndarray:
    """
    Concordant upside realized semibeta ``sum(max(r_i, 0) * max(r_m, 0)) / sum(r_m^2)`` over the last
    ``window`` bars (Bollerslev, Patton and Quaedvlieg 2022). Stocks with high upside co-movement with market
    rallies earn lower subsequent risk-adjusted returns.
    """
    r = v.ret
    m = np.where(np.isfinite(r), v.market[:, None], np.nan)
    r_pos = np.where(np.isfinite(r), np.maximum(r, 0.0), np.nan)
    m_pos = np.where(np.isfinite(m), np.maximum(m, 0.0), np.nan)
    num, n = window_sum(r_pos * m_pos, window)
    den, _ = window_sum(m * m, window)
    with np.errstate(invalid="ignore", divide="ignore"):
        beta_plus = np.where((n >= min_periods) & (den > 1e-18), num / np.where(den > 1e-18, den, 1.0), np.nan)
    return beta_plus


def signed_jump_asymmetry(v: PanelView, window: int = 63, min_periods: int = 42) -> np.ndarray:
    """
    Relative signed jump variation ``(RV+ - RV-) / RV`` over the last ``window`` bars, where ``RV+`` and
    ``RV-`` sum squared positive and squared negative daily returns (Bollerslev, Li and Zhao 2020; Patton and
    Sheppard 2015). Positively skewed jump volatility commands a negative return premium.
    """
    r = v.ret
    rv_pos, n = window_sum(np.where(np.isfinite(r), np.where(r > 0.0, r * r, 0.0), np.nan), window)
    rv_neg, _ = window_sum(np.where(np.isfinite(r), np.where(r < 0.0, r * r, 0.0), np.nan), window)
    rv = rv_pos + rv_neg
    with np.errstate(invalid="ignore", divide="ignore"):
        rsj = np.where((n >= min_periods) & (rv > 1e-18), (rv_pos - rv_neg) / np.where(rv > 1e-18, rv, 1.0), np.nan)
    return rsj


def illiquidity_shock(v: PanelView, recent_window: int = 21, baseline_window: int = 252) -> np.ndarray:
    """
    Negative log shock to Amihud (2002) illiquidity ``-log(ILLIQ_21 / ILLIQ_252_prior)`` (Bali, Peng, Shen
    and Tang 2014). An improvement in stock liquidity (falling price impact per dollar traded) predicts
    positive return continuation over the following month.
    """
    dv = np.where(v.dollar_volume > 0.0, v.dollar_volume, np.nan)
    amihud = ratio(np.abs(v.ret), dv)
    recent = rolling_mean(amihud, recent_window, min_periods=max(int(0.7 * recent_window), 5))
    baseline = rolling_mean(amihud, baseline_window, min_periods=baseline_window // 2, skip=recent_window)
    with np.errstate(invalid="ignore", divide="ignore"):
        shock = -np.log(ratio(np.where(recent > 0.0, recent, np.nan), np.where(baseline > 0.0, baseline, np.nan)))
    return shock


def salience_theory(
    v: PanelView, window: int = 21, min_periods: int = 15, theta: float = 0.10, delta: float = 0.70
) -> np.ndarray:
    """
    Salience-weighted return distortion over the last ``window`` bars (Cosemans and Frehen 2021, after
    Bordalo, Gennaioli and Shleifer 2012). Days whose return stood out against the market receive decision
    weight ``delta ** rank``; stocks with positive covariance between salience weights and returns attract
    behavioral demand and earn lower future returns.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    r = v.ret
    m = v.market[:, None]
    n_rows, _ = r.shape
    out = np.full(r.shape, np.nan)
    eff_w = int(window)
    if n_rows < max(eff_w, int(min_periods)):
        return out
    with np.errstate(invalid="ignore", divide="ignore"):
        sal = np.abs(r - m) / (np.abs(r) + np.abs(m) + float(theta))
    ok = np.isfinite(r) & np.isfinite(sal)
    r_win = sliding_window_view(r, eff_w, axis=0)
    s_win = sliding_window_view(sal, eff_w, axis=0)
    ok_win = sliding_window_view(ok, eff_w, axis=0)
    counts = ok_win.sum(axis=2)
    s_masked = np.where(ok_win, s_win, -np.inf)
    order = np.argsort(-s_masked, axis=2, kind="mergesort")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(1, eff_w + 1)[None, None, :], axis=2)
    raw_w = np.where(ok_win, float(delta) ** ranks, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        w_sum = raw_w.sum(axis=2, keepdims=True)
        pi = np.where(ok_win & (w_sum > 0.0), raw_w * (counts[:, :, None] / np.where(w_sum > 0.0, w_sum, 1.0)), 0.0)
        r_clean = np.where(ok_win, r_win, 0.0)
        r_mean = r_clean.sum(axis=2, keepdims=True) / np.where(counts[:, :, None] > 0, counts[:, :, None], 1.0)
        cov = np.where(ok_win, (pi - 1.0) * (r_clean - r_mean), 0.0).sum(axis=2) / np.where(
            counts > 1, counts - 1.0, 1.0
        )
    out[eff_w - 1 :] = np.where(counts >= int(min_periods), cov, np.nan)
    return out


def overnight_reversal_1m(v: PanelView, window: int = 21, min_coverage: float = 0.75) -> np.ndarray:
    """
    One-month overnight minus intraday cumulative log return spread (Lou, Polk and Skouras 2019). Short-term
    retail buying pressure at the open versus daytime institutional liquidity provision reverses strongly over
    the following month.
    """
    day, night = _day_night(v)
    spread = night - day
    total, count = window_sum(spread, window)
    return _masked(total, count, min_coverage * window)


def smart_money_accumulation(v: PanelView, window: int = 63, min_coverage: float = 0.75) -> np.ndarray:
    """
    NEW (factorlab). Institutional daytime accumulation versus retail overnight noise over ``window`` bars.
    Each day's open-to-close return is weighted by relative dollar volume ``clip(DV_t / mean(DV_{t-63..t-1}),
    0.25, 4.0)`` and contrasted against half the cumulative overnight gap return, scaled by trailing return
    volatility. The hypothesis: high-volume daytime advances without overnight hype reflect informed execution
    splitting and persist over medium horizons.
    """
    day, night = _day_night(v)
    dv = np.where(v.dollar_volume > 0.0, v.dollar_volume, np.nan)
    dv_base = rolling_mean(dv, window, min_periods=window // 2, skip=1)
    rel_vol = np.clip(ratio(dv, dv_base), 0.25, 4.0)
    flow_day = np.where(np.isfinite(day) & np.isfinite(rel_vol), day * rel_vol, np.nan)
    day_sum, count = window_sum(flow_day, window)
    night_sum, _ = window_sum(night, window)
    vol = rolling_std(v.logret, window, min_periods=max(int(min_coverage * window), 10))
    need = min_coverage * window
    with np.errstate(invalid="ignore", divide="ignore"):
        denom = np.sqrt(float(window)) * np.where(vol > 1e-12, vol, np.nan)
        raw = (day_sum - 0.5 * night_sum) / denom
    return np.where(count >= need, raw, np.nan)


def cross_industry_network_lead(
    v: PanelView,
    n_peers: int = 10,
    window: int = 252,
    step: int = 21,
    horizon: int = 10,
    min_coverage: float = 0.85,
) -> np.ndarray:
    """
    NEW (factorlab). Cross-sector economic network lead-lag momentum. Every ``step`` bars, each stock is
    linked to its ``n_peers`` most correlated peers *strictly outside its own industry* over a pre-payoff
    ``window``-bar correlation window. The signal is the correlation-weighted ``horizon``-bar return of those
    cross-industry partners minus half the stock's own return: supply-chain and customer shocks that diffuse
    across sector boundaries with a short lag.
    """
    ind_codes = v.industry
    total, count = window_sum(v.logret, horizon)
    recent = np.expm1(_masked(total, count, 0.7 * horizon))
    n_rows, _ = v.shape
    out = np.full(v.shape, np.nan)
    finite = np.isfinite(v.ret)
    first_row = min(window + horizon - 1, n_rows)
    for f in _formation_rows(n_rows, first_row, step):
        end_pos = f - horizon + 1
        start_pos = end_pos - window
        if start_pos < 0:
            continue
        block = slice(start_pos, end_pos)
        ok = v.member[f] & (ind_codes[f] >= 0) & (finite[block].sum(axis=0) >= min_coverage * window)
        cols = np.flatnonzero(ok)
        if len(cols) < 4:
            continue
        groups_f = ind_codes[f, cols]
        if len(np.unique(groups_f)) < 2:
            continue
        max_other = int(len(cols) - np.bincount(groups_f).max())
        k = min(n_peers, max(max_other, 0))
        if k < 1:
            continue
        peers, corr = _top_correlated(v.ret[block][:, cols], k, exclude_same_group=groups_f)
        peer_corr = np.take_along_axis(corr, peers, axis=1)
        pos_w = np.where(np.isfinite(peer_corr) & (peer_corr > 0.0), peer_corr, 0.0)
        rows = slice(f, min(f + step, n_rows))
        own_val = recent[rows][:, cols]
        peer_val = own_val[:, peers]
        eff_w = np.where(np.isfinite(peer_val), pos_w[None, :, :], 0.0)
        w_sum = eff_w.sum(axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            basket = (np.where(np.isfinite(peer_val), peer_val, 0.0) * eff_w).sum(axis=2) / np.where(
                w_sum > 0.0, w_sum, 1.0
            )
        out[rows, cols] = np.where((w_sum > 0.0) & np.isfinite(own_val), basket - 0.5 * own_val, np.nan)
    return out


def _adjusted_hl(v: PanelView) -> Tuple[np.ndarray, np.ndarray]:
    """High and Low prices placed on the exact same split/dividend adjustment basis as ``v.price``."""
    def build() -> np.ndarray:
        hi = v.wide("high")
        lo = v.wide("low")
        if v.price_col != "close" and v.has("close"):
            raw_close = v.wide("close")
            with np.errstate(invalid="ignore", divide="ignore"):
                adj_ratio = np.where(raw_close > 0.0, v.price / raw_close, np.nan)
            hi = hi * adj_ratio
            lo = lo * adj_ratio
        ok = v.present & np.isfinite(hi) & np.isfinite(lo) & (hi > 0.0) & (lo > 0.0) & (hi >= lo - 1e-12)
        hi_c = np.where(ok, np.maximum(hi, lo), np.nan)
        lo_c = np.where(ok, np.minimum(hi, lo), np.nan)
        return np.stack([hi_c, lo_c])

    both = v._memo("__adjusted_hl", build)
    return both[0], both[1]


def max_daily_return(v: PanelView, window: int = 21, top_k: int = 5, min_periods: int = 15) -> np.ndarray:
    """
    Lottery-demand anomaly ``MAX(k)`` (Bali, Cakici and Whitelaw 2011, *JFE*): the average of the ``top_k``
    highest daily simple returns over the last ``window`` bars. Retail and lottery-preference investors
    overpay for extreme right-tail daily payoffs, leading to lower subsequent risk-adjusted returns.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    r = v.ret
    n_rows, _ = r.shape
    out = np.full(r.shape, np.nan)
    eff_w = int(window)
    k = max(1, min(int(top_k), eff_w))
    if n_rows < max(eff_w, int(min_periods)):
        return out
    ok = np.isfinite(r)
    r_win = sliding_window_view(r, eff_w, axis=0)
    ok_win = sliding_window_view(ok, eff_w, axis=0)
    counts = ok_win.sum(axis=2)
    masked = np.where(ok_win, r_win, -np.inf)
    top_vals = -np.partition(-masked, kth=k - 1, axis=2)[:, :, :k]
    valid_top = np.isfinite(top_vals)
    top_cnt = valid_top.sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        avg_top = np.where(valid_top, top_vals, 0.0).sum(axis=2) / np.where(top_cnt > 0, top_cnt, 1.0)
    out[eff_w - 1 :] = np.where((counts >= int(min_periods)) & (top_cnt >= k), avg_top, np.nan)
    return out


def coskewness(v: PanelView, window: int = 252, min_periods: int = 126) -> np.ndarray:
    """
    Systematic CAPM coskewness ``E[eps_i * eps_m^2] / (sqrt(E[eps_i^2]) * E[eps_m^2])`` over the last
    ``window`` bars (Harvey and Siddique 2000, *JF*). Assets with negative coskewness suffer sharper losses
    when market volatility spikes and command a positive risk premium (high coskewness earns less).
    """
    r = v.ret
    m = np.where(np.isfinite(r), v.market[:, None], np.nan)
    sr, n = window_sum(r, window)
    sm, _ = window_sum(m, window)
    srr, _ = window_sum(r * r, window)
    srm, _ = window_sum(r * m, window)
    smm, _ = window_sum(m * m, window)
    srm2, _ = window_sum(r * m * m, window)
    sm3, _ = window_sum(m * m * m, window)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu_r = sr / n
        mu_m = sm / n
        # Centered moments E[(m - mu_m)^2], E[(m - mu_m)^3], Cov(r, m), Cov(r, (m - mu_m)^2)
        var_m = (smm / n) - mu_m * mu_m
        m3_c = (sm3 / n) - 3.0 * mu_m * (smm / n) + 2.0 * (mu_m ** 3)
        cov_rm = (srm / n) - mu_r * mu_m
        beta = cov_rm / np.where(var_m > 1e-18, var_m, np.nan)
        var_eps = np.clip(((srr / n) - mu_r * mu_r) - beta * beta * var_m, 0.0, None)
        # E[(r - mu_r) * (m - mu_m)^2] = E[r m^2] - 2 mu_m E[r m] + mu_m^2 mu_r - mu_r var_m
        e_r_dm2 = (srm2 / n) - 2.0 * mu_m * (srm / n) + (mu_m * mu_m) * mu_r - mu_r * var_m
        num = e_r_dm2 - beta * m3_c
        den = np.sqrt(var_eps) * var_m
        cosk = np.where((n >= int(min_periods)) & (den > 1e-18), num / np.where(den > 1e-18, den, 1.0), np.nan)
    return cosk


def relative_downside_beta(v: PanelView, window: int = 252, min_periods: int = 126) -> np.ndarray:
    """
    Relative downside beta ``beta_minus - beta`` conditioned on down-market sessions ``r_m < mean(r_m)``
    over the last ``window`` bars (Ang, Chen and Xing 2006, *RFS*). Isolates pure crash-state market
    sensitivity beyond unconditional CAPM beta; stocks with higher downside beta command a positive premium.
    """
    r = v.ret
    m_vec = v.market
    m_mean = pd.Series(m_vec).rolling(window, min_periods=max(min_periods // 2, 20)).mean().to_numpy()
    down = np.isfinite(r) & np.isfinite(m_vec[:, None]) & np.isfinite(m_mean[:, None]) & (m_vec[:, None] < m_mean[:, None])
    r_d = np.where(down, r, np.nan)
    m_d = np.where(down, m_vec[:, None], np.nan)
    sr, n_d = window_sum(r_d, window)
    sm, _ = window_sum(m_d, window)
    srm, _ = window_sum(r_d * m_d, window)
    smm, _ = window_sum(m_d * m_d, window)
    beta_all = market_beta(v, window=window, min_periods=min_periods)
    min_down = max(int(0.30 * min_periods), 25)
    with np.errstate(invalid="ignore", divide="ignore"):
        var_md = smm - (sm * sm) / n_d
        beta_minus = (srm - (sr * sm) / n_d) / np.where(var_md > 1e-18, var_md, np.nan)
    return np.where((n_d >= min_down) & np.isfinite(beta_all), beta_minus - beta_all, np.nan)


def amihud_illiquidity(v: PanelView, window: int = 252, min_periods: int = 126) -> np.ndarray:
    """
    Log of trailing ``window``-bar Amihud (2002, *JFM*) price-impact illiquidity ``mean(|r_t| / DollarVolume_t)``.
    Less liquid stocks with higher price impact per dollar traded earn a structural illiquidity premium.
    """
    dv = np.where(v.dollar_volume > 0.0, v.dollar_volume, np.nan)
    illiq = rolling_mean(ratio(np.abs(v.ret), dv), window, min_periods=min_periods)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(np.where(illiq > 0.0, illiq, np.nan))


def echo_momentum(
    v: PanelView, far_window: int = 252, split_bar: int = 126, skip: int = 21, min_coverage: float = 0.8
) -> np.ndarray:
    """
    Intermediate-vs-recent momentum term-structure contrast ``log_ret(t-252..t-126) - log_ret(t-126..t-21)``
    (Novy-Marx 2012, *JFE*; Goyal and Wahal 2015, *JFE*). Isolates the 12-to-7 month US return echo relative
    to recent 6-to-2 month continuation (note Goyal and Wahal document that outside the US, 6-to-2 month
    continuation remains at least as strong as 12-to-7 month echo).
    """
    older = momentum(v, window=far_window, skip=split_bar, min_coverage=min_coverage)
    recent = momentum(v, window=split_bar, skip=skip, min_coverage=min_coverage)
    return older - recent


def intraday_range_efficiency(v: PanelView, window: int = 21, min_coverage: float = 0.75) -> np.ndarray:
    """
    NEW (factorlab). Microstructure intraday path efficiency over ``window`` bars: signed cumulative
    open-to-close log return divided by cumulative intraday high-to-low log range ``sum(log(C/O)) /
    sum(log(H/L))``. High positive efficiency means daytime institutional buying advanced price cleanly near
    session highs with minimal intraday rejection or whipsaw, predicting medium-term continuation.
    """
    day, _ = _day_night(v)
    hi, lo = _adjusted_hl(v)
    with np.errstate(invalid="ignore", divide="ignore"):
        hl_range = np.log(np.where((hi > 0.0) & (lo > 0.0), hi / lo, np.nan))
    valid = np.isfinite(day) & np.isfinite(hl_range)
    day_sum, count = window_sum(np.where(valid, day, np.nan), window)
    rng_sum, _ = window_sum(np.where(valid, hl_range, np.nan), window)
    need = min_coverage * window
    with np.errstate(invalid="ignore", divide="ignore"):
        eff = np.where((count >= need) & (rng_sum > 1e-8), day_sum / np.where(rng_sum > 1e-8, rng_sum, 1.0), np.nan)
    return np.clip(eff, -1.5, 1.5)


def downside_liquidity_resilience(v: PanelView, window: int = 63, min_side_bars: int = 12) -> np.ndarray:
    """
    NEW (factorlab). Asymmetric Kyle's-lambda liquidity resilience over ``window`` bars:
    ``log(mean(|r_t| / DV_t | r_t > 0) / mean(|r_t| / DV_t | r_t < 0))``. When sell-offs require heavy dollar
    volume to move price (low downside price impact) while advances occur easily on light ask-side supply
    (higher upside price impact), patient limit-buy liquidity is absorbing supply ahead of upward revaluation.
    """
    r = v.ret
    dv = np.where(v.dollar_volume > 0.0, v.dollar_volume, np.nan)
    imp = ratio(np.abs(r), dv)
    up_imp = np.where(np.isfinite(imp) & (r > 0.0), imp, np.nan)
    dn_imp = np.where(np.isfinite(imp) & (r < 0.0), imp, np.nan)
    up_sum, n_up = window_sum(up_imp, window)
    dn_sum, n_dn = window_sum(dn_imp, window)
    with np.errstate(invalid="ignore", divide="ignore"):
        up_mean = up_sum / np.where(n_up > 0, n_up, np.nan)
        dn_mean = dn_sum / np.where(n_dn > 0, n_dn, np.nan)
        res = np.log(ratio(np.where(up_mean > 0.0, up_mean, np.nan), np.where(dn_mean > 0.0, dn_mean, np.nan)))
    ok = (n_up >= int(min_side_bars)) & (n_dn >= int(min_side_bars)) & np.isfinite(res)
    return np.where(ok, np.clip(res, -3.0, 3.0), np.nan)


def volatility_compressed_breakout(
    v: PanelView, short_vol_window: int = 21, long_vol_window: int = 126, channel_window: int = 63
) -> np.ndarray:
    """
    NEW (factorlab). Coiled-spring range compression breakout: relative position of price inside its
    ``channel_window``-bar high-low channel ``(P - 0.5*(H_63 + L_63)) / (0.5*(H_63 - L_63))`` multiplied by
    strictly positive Parkinson range-volatility compression ``clip(sigma_PK(126) / sigma_PK(21), 0.25, 3.0)``.
    Breakouts emerging from multi-month volatility contraction exhibit stronger short-horizon follow-through
    than high-volatility exhaustion spikes.
    """
    hi, lo = _adjusted_hl(v)
    with np.errstate(invalid="ignore", divide="ignore"):
        log_hl_sq = np.log(np.where((hi > 0.0) & (lo > 0.0), hi / lo, np.nan)) ** 2
    pk_short = np.sqrt(
        np.clip(rolling_mean(log_hl_sq, short_vol_window, min_periods=int(0.75 * short_vol_window)), 0.0, None)
    )
    pk_long = np.sqrt(
        np.clip(
            rolling_mean(log_hl_sq, long_vol_window, min_periods=long_vol_window // 2, skip=short_vol_window),
            0.0,
            None,
        )
    )
    ch_hi = v.frame(hi).rolling(channel_window, min_periods=int(0.75 * channel_window)).max().to_numpy()
    ch_lo = v.frame(lo).rolling(channel_window, min_periods=int(0.75 * channel_window)).min().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        half_span = 0.5 * (ch_hi - ch_lo)
        mid = 0.5 * (ch_hi + ch_lo)
        pos = np.where(half_span > 1e-10, np.clip((v.price - mid) / np.where(half_span > 1e-10, half_span, 1.0), -1.0, 1.0), np.nan)
        compression = np.clip(ratio(np.where(pk_long > 1e-12, pk_long, np.nan), np.where(pk_short > 1e-12, pk_short, np.nan)), 0.25, 3.0)
    return pos * compression

