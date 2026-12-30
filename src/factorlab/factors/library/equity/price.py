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
from numpy.lib.stride_tricks import sliding_window_view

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
    # wave 3
    "idiosyncratic_skewness", "price_delay", "high_low_spread", "trend_factor", "volatility_of_volatility",
    "long_term_reversal",
    "confirmed_momentum", "low_volume_reversal", "drawdown_recovery", "crowding_adjusted_momentum",
    # wave 4
    "peer_intraday_momentum", "big_firm_industry_lead", "recency_of_52_week_high", "day_night_beta_spread",
    "tail_risk_beta", "abdi_ranaldo_spread",
    "salience_filtered_momentum", "panic_hedged_momentum", "peer_overnight_intraday_divergence",
    "delayed_information_drift",
    # wave 5
    "overnight_intraday_vol_ratio", "abnormal_intraday_persistence", "downside_tail_corr",
    "liquidity_confirmed_breakout", "asymmetric_residual_reversal",
    # wave 6 (RMT subspace cross-covariance network lead)
    "bbp_intraday_network_lead",
]


#: Cells of one ``dates x assets x window`` temporary inside the factors that look at whole windows
#: (64 MB of float64). The windows are worked through in blocks of dates of this size, so that the memory
#: these factors need does not grow with the length of the panel.
_WINDOW_BLOCK_CELLS = 8_000_000


def _date_blocks(n_rows: int, n_cols: int, window: int) -> List[slice]:
    """Slices of consecutive dates whose ``assets x window`` cube stays under :data:`_WINDOW_BLOCK_CELLS`."""
    step = max(1, int(_WINDOW_BLOCK_CELLS // max(int(n_cols) * int(window), 1)))
    return [slice(start, min(start + step, int(n_rows))) for start in range(0, int(n_rows), step)]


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


def _characteristic_residuals(v: PanelView) -> np.ndarray:
    """
    Daily returns less what industry and seven characteristics of the day before explain, by a regression across the
    members of each day (weights: square root of the capitalization).

    The characteristics are size, beta, residual volatility, momentum, the last month's return, turnover and, where the panel
    has book equity, book-to-price, each as a clipped z-score; a missing one counts as average. A day with fewer than two stocks
    per coefficient has no residuals.
    """
    def build() -> np.ndarray:
        traits = [size(v), market_beta(v), idiosyncratic_volatility(v), momentum(v), short_term_reversal(v)]
        if v.has("dollar_volume") or v.has("volume"):
            traits.append(share_turnover(v))
        if v.has("book_equity"):
            traits.append(ratio(v.wide("book_equity"), v.cap))
        exposures = np.stack([np.nan_to_num(cs_zscore(np.where(v.member, t, np.nan))) for t in traits], axis=2)
        codes = v.industry if v.has(v.industry_col) else np.zeros(v.shape, dtype=int)
        out = np.full(v.shape, np.nan)
        for t in range(1, v.shape[0]):
            use = np.flatnonzero(v.member[t - 1] & np.isfinite(v.ret[t]) & np.isfinite(v.cap[t - 1]))
            groups, place = np.unique(codes[t - 1, use], return_inverse=True)
            if len(use) < 2 * (len(groups) + exposures.shape[2]):
                continue
            x = np.hstack([np.eye(len(groups))[place], exposures[t - 1, use]])
            root = np.sqrt(np.sqrt(v.cap[t - 1, use]))
            coef = np.linalg.lstsq(x * root[:, None], v.ret[t, use] * root, rcond=None)[0]
            out[t, use] = v.ret[t, use] - x @ coef
        return out
    return v._memo("__characteristic_residuals", build)


def asymmetric_residual_reversal(v: PanelView, window: int = 21, loser_weight: float = 0.4, min_coverage: float = 0.7,
                                 column: str = "earnings_announcement") -> np.ndarray:
    """
    Sum of the last month's residual returns, the rises at full weight and the falls at 0.4 (Baldi-Lanfranchi,
    Collin-Dufresne and Daniel 2026): what industry and characteristics do not explain reverses, for a rise slowly over
    weeks, for a fall mostly on the next day, before anyone can trade on it.

    Residuals of :func:`_characteristic_residuals`. The day before, of and after an earnings release are left out, because
    a move on news continues; a panel without the column ``earnings_announcement`` keeps them. The day before a release is left
    out once the release is known, not in advance. At least ``min_coverage`` of the window must be there.

    Differences from the paper: it regresses on more characteristics across the whole market, and weighs the days of the
    window by their age; here every day counts the same.
    """
    if not 0.0 <= loser_weight <= 1.0:
        raise ValueError("loser_weight must be between 0 and 1.")
    residual = _characteristic_residuals(v)
    shock = np.where(residual > 0.0, residual, loser_weight * residual)
    flag = v.optional(column)
    release = np.isfinite(flag) & (flag > 0.0)
    known = release.copy()
    known[1:] |= release[:-1]
    ahead = np.zeros(v.shape, dtype=bool)
    ahead[:-1] = release[1:]
    kept = np.where(known | ahead, 0.0, shock)
    total, count = window_sum(np.where(np.isfinite(shock), kept, np.nan), window)
    total = total + np.where(ahead & ~known & np.isfinite(shock), shock, 0.0)       # tomorrow's release is not known today
    return _masked(total, count, min_coverage * window)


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
    r_all = sliding_window_view(r, eff_w, axis=0)
    s_all = sliding_window_view(sal, eff_w, axis=0)
    ok_all = sliding_window_view(ok, eff_w, axis=0)
    # The sort needs the whole window of every stock-day at once: a block of dates at a time
    for block in _date_blocks(r_all.shape[0], r_all.shape[1], eff_w):
        r_win, s_win, ok_win = r_all[block], s_all[block], ok_all[block]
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
        out[eff_w - 1 + block.start : eff_w - 1 + block.stop] = np.where(counts >= int(min_periods), cov, np.nan)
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
    r_all = sliding_window_view(r, eff_w, axis=0)
    ok_all = sliding_window_view(ok, eff_w, axis=0)
    for block in _date_blocks(r_all.shape[0], r_all.shape[1], eff_w):
        r_win, ok_win = r_all[block], ok_all[block]
        counts = ok_win.sum(axis=2)
        masked = np.where(ok_win, r_win, -np.inf)
        top_vals = -np.partition(-masked, kth=k - 1, axis=2)[:, :, :k]
        valid_top = np.isfinite(top_vals)
        top_cnt = valid_top.sum(axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            avg_top = np.where(valid_top, top_vals, 0.0).sum(axis=2) / np.where(top_cnt > 0, top_cnt, 1.0)
        out[eff_w - 1 + block.start : eff_w - 1 + block.stop] = np.where(
            (counts >= int(min_periods)) & (top_cnt >= k), avg_top, np.nan
        )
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


# --------------------------------------------------------------------------------------------- wave 3: published
def idiosyncratic_skewness(v: PanelView, window: int = 252, min_periods: int = 126) -> np.ndarray:
    """
    Skewness of the daily market-model residuals over the last ``window`` bars (Boyer, Mitton and Vorkink
    2010, *RFS*; the daily-residual form of Bali, Engle and Murray 2016). Investors with a taste for
    lottery-like payoffs overpay for stocks whose idiosyncratic returns are right-skewed, which then earn less.
    The alpha and beta are those of the same window; the third central moment of the residuals is expanded
    in window sums of ``r^a m^b`` (``a + b <= 3``), so no per-date regression is run.
    """
    r = v.ret
    m = np.broadcast_to(v.market[:, None], r.shape)
    ok = np.isfinite(r) & np.isfinite(m)
    r = np.where(ok, r, np.nan)
    m = np.where(ok, m, np.nan)
    s10, n = window_sum(r, window)
    s01, _ = window_sum(m, window)
    s20, _ = window_sum(r * r, window)
    s11, _ = window_sum(r * m, window)
    s02, _ = window_sum(m * m, window)
    s30, _ = window_sum(r * r * r, window)
    s21, _ = window_sum(r * r * m, window)
    s12, _ = window_sum(r * m * m, window)
    s03, _ = window_sum(m * m * m, window)
    with np.errstate(invalid="ignore", divide="ignore"):
        s10, s01, s20, s11, s02, s30, s21, s12, s03 = (x / n for x in (s10, s01, s20, s11, s02, s30, s21, s12, s03))
        var_m = s02 - s01 * s01
        cov = s11 - s10 * s01
        beta = cov / np.where(var_m > 1e-18, var_m, np.nan)
        c30 = s30 - 3.0 * s10 * s20 + 2.0 * s10 ** 3
        c21 = s21 - s01 * s20 - 2.0 * s10 * s11 + 2.0 * s10 * s10 * s01
        c12 = s12 - s10 * s02 - 2.0 * s01 * s11 + 2.0 * s01 * s01 * s10
        c03 = s03 - 3.0 * s01 * s02 + 2.0 * s01 ** 3
        e3 = c30 - 3.0 * beta * c21 + 3.0 * beta * beta * c12 - beta ** 3 * c03
        var_e = (s20 - s10 * s10) - beta * cov
        skew = e3 / np.where(var_e > 1e-14, var_e, np.nan) ** 1.5
    return np.where(n >= min_periods, skew, np.nan)


def price_delay(v: PanelView, window: int = 252, lags: int = 4, min_periods: int = 126, step: int = 5) -> np.ndarray:
    """
    Price delay ``D1 = 1 - R2(r_t on m_t) / R2(r_t on m_t, m_{t-1}, ..., m_{t-lags})`` over the last ``window``
    bars (Hou and Moskowitz 2005, *RFS*). Stocks whose prices respond to market news with a delay are neglected
    by investors and earn a premium. Estimated every ``step`` bars from window sums (the regressors are the
    same market series for every stock, so all the stocks are solved in one batched call) and held until the
    next estimate; clipped to ``[0, 1]``.
    """
    r = v.ret
    n_rows, n_cols = v.shape
    k = lags + 1
    mkt = np.column_stack([lagged(v.market[:, None], j)[:, 0] for j in range(k)])     # m_t, m_{t-1}, ...
    ok = np.isfinite(r) & np.isfinite(mkt).all(axis=1)[:, None]
    first = window - 1 + lags
    if n_rows <= first:
        return np.full(v.shape, np.nan)
    rows = np.arange(first, n_rows, step)
    lo = np.clip(rows - window + 1, 0, None)
    hi = rows + 1

    def at_rows(a: np.ndarray) -> np.ndarray:
        cum = np.concatenate([np.zeros((1, n_cols)), np.cumsum(np.where(ok, a, 0.0), axis=0)])
        return cum[hi] - cum[lo]

    y = np.where(ok, r, 0.0)
    xs = [np.where(ok, mkt[:, j][:, None], 0.0) for j in range(k)]
    count = at_rows(np.ones(v.shape))
    sy, syy = at_rows(y), at_rows(y * y)
    sx = [at_rows(x) for x in xs]
    sxy = [at_rows(x * y) for x in xs]
    cross = {(i, j): at_rows(xs[i] * xs[j]) for i in range(k) for j in range(i, k)}
    usable = count >= max(min_periods, k + 3)
    eye = np.eye(k + 1)
    coef_dot_xty = np.full(count.shape, np.nan)
    block = max(1, int(4_000_000 // max(1, len(rows) * (k + 1) ** 2)))       # bound the (rows, block, k+1, k+1) array
    for c0 in range(0, n_cols, block):
        cs = slice(c0, min(c0 + block, n_cols))
        shape = (len(rows), cs.stop - cs.start)
        xtx = np.empty(shape + (k + 1, k + 1))
        xty = np.empty(shape + (k + 1,))
        xtx[..., 0, 0], xty[..., 0] = count[:, cs], sy[:, cs]
        for i in range(k):
            xtx[..., 0, i + 1] = xtx[..., i + 1, 0] = sx[i][:, cs]
            xty[..., i + 1] = sxy[i][:, cs]
            for j in range(i, k):
                xtx[..., i + 1, j + 1] = xtx[..., j + 1, i + 1] = cross[(i, j)][:, cs]
        use = usable[:, cs]
        scale = np.trace(xtx, axis1=-2, axis2=-1)[..., None, None]
        xtx = np.where(use[..., None, None], xtx + 1e-12 * scale * eye, eye)
        rhs = np.where(use[..., None], xty, 0.0)
        coef = np.linalg.solve(xtx, rhs[..., None])[..., 0]
        coef_dot_xty[:, cs] = (coef * rhs).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sst = syy - sy * sy / count
        ssr_full = syy - coef_dot_xty
        r2_full = 1.0 - ssr_full / sst
        var_m = cross[(0, 0)] - sx[0] * sx[0] / count
        cov = sxy[0] - sx[0] * sy / count
        r2_market = cov * cov / (var_m * sst)
        delay = np.clip(1.0 - r2_market / r2_full, 0.0, 1.0)
    delay = np.where(usable & (sst > 0.0) & (r2_full > 1e-12), delay, np.nan)
    out = np.full(v.shape, np.nan)
    slot = (np.arange(n_rows) - first) // step
    live = slot >= 0
    out[live] = delay[slot[live]]
    return out


def high_low_spread(v: PanelView, window: int = 21, min_periods: int = 15) -> np.ndarray:
    """
    Corwin and Schultz (2012, *JF*) bid-ask spread estimated from daily highs and lows, averaged over the last
    ``window`` bars. The two-day range contains twice the variance but the same spread as a one-day range;
    ``alpha = (sqrt(2 beta) - sqrt(beta)) / (3 - 2 sqrt 2) - sqrt(gamma / (3 - 2 sqrt 2))``,
    ``S = 2 (e^alpha - 1) / (1 + e^alpha)``, negative two-day estimates set to zero, and each day's range
    shifted by the overnight gap as in the paper. Wider spreads are illiquidity, which earns a premium.
    """
    hi_raw, lo_raw = _adjusted_hl(v)
    prev = lagged(v.price, 1)
    with np.errstate(invalid="ignore"):
        gap_up = np.where(np.isfinite(prev) & (lo_raw > prev), lo_raw - prev, 0.0)
        gap_down = np.where(np.isfinite(prev) & (hi_raw < prev), prev - hi_raw, 0.0)
    # day t of the pair (t-1, t) is shifted by its overnight gap; day t-1 keeps its own range, as in the paper
    hi, lo = hi_raw - gap_up + gap_down, lo_raw - gap_up + gap_down
    hi_1, lo_1 = lagged(hi_raw, 1), lagged(lo_raw, 1)
    kappa = 3.0 - 2.0 * np.sqrt(2.0)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        beta = np.log(hi / lo) ** 2 + np.log(hi_1 / lo_1) ** 2
        gamma = np.log(np.fmax(hi, hi_1) / np.fmin(lo, lo_1)) ** 2
        gamma = np.where(np.isfinite(hi_1) & np.isfinite(lo_1), gamma, np.nan)
        alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / kappa - np.sqrt(gamma / kappa)
        alpha = np.clip(alpha, -20.0, 20.0)
        spread = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    spread = np.where(np.isfinite(spread), np.maximum(spread, 0.0), np.nan)
    return rolling_mean(spread, window, min_periods=min_periods)


def trend_factor(v: PanelView, lags: Tuple[int, ...] = (3, 5, 10, 20, 50, 100, 200), horizon: int = 21,
                 window: int = 252, min_regressions: int = 126, ridge: float = 0.05,
                 min_assets: Optional[int] = None) -> np.ndarray:
    """
    Trend factor after Han, Zhou and Zhu (2016, *JFE*), the moving-average forerunner of the price-trend
    signals of Jiang, Kelly and Xiu (2023, *JF*): the expected return implied by a stock's moving-average
    signals ``A_L = MA_L(P) / P`` (``L`` in ``lags``), with the cross-sectional slopes of each signal averaged
    over the regressions of the last ``window`` bars. On every bar the ``horizon``-bar return just realized is
    regressed across the universe on the signals as they stood ``horizon`` bars earlier (cross-sectionally
    standardized and lightly ridge-shrunk, because the moving averages are close to collinear); the value is
    the average of those slopes times today's standardized signals. Only past returns enter the slopes. A
    regression needs ``min_assets`` stocks (default: the number of signals plus three, which the ridge keeps
    well posed on small universes).

    The paper runs one regression a month and averages twelve. On daily bars that needs a grid of formation
    days, and a grid counted from the first row of the panel made every value depend on where the history
    starts: dropping three early rows changed the ranks of all later days (rank correlation 0.59 with the
    values of the full history). Here a regression is run on every bar, which is the monthly estimator averaged
    over its 21 possible starting days, and a value needs its whole ``window`` to lie after the first bar on
    which a regression is possible, with at least ``min_regressions`` of them run. The value of a day is then
    the same on any history that is long enough to give one: ``max(lags) + horizon + window - 1`` bars.
    """
    price, member = v.price, v.member
    signals = np.stack([cs_zscore(ratio(rolling_mean(price, lag, min_periods=lag), price), member) for lag in lags])
    total, count = window_sum(v.logret, horizon)
    realized = _masked(total, count, 0.8 * horizon)
    n_rows, n_sig = v.shape[0], len(lags)
    window = int(window)
    first = max(lags) - 1 + horizon
    need = n_sig + 3 if min_assets is None else int(min_assets)
    slopes = np.zeros((n_rows, n_sig))
    done = np.zeros(n_rows, dtype=bool)
    for t in range(first, n_rows):
        x = signals[:, t - horizon, :].T
        y = realized[t]
        ok = member[t - horizon] & member[t] & np.isfinite(x).all(axis=1) & np.isfinite(y)
        n_ok = int(ok.sum())
        if n_ok < need:
            continue
        xo, yo = x[ok] - x[ok].mean(axis=0), y[ok] - y[ok].mean()
        beta = np.linalg.solve(xo.T @ xo + ridge * n_ok * np.eye(n_sig), xo.T @ yo)
        if np.isfinite(beta).all():
            slopes[t], done[t] = beta, True
    out = np.full(v.shape, np.nan)
    start = first + window - 1                    # the first bar whose whole window lies on regression bars
    if n_rows <= start:
        return out
    sums = sliding_window_view(slopes, window, axis=0).sum(axis=-1)[first:]            # windows ending at start, start + 1, ...
    runs = sliding_window_view(done, window).sum(axis=-1)[first:]
    enough = runs >= int(min_regressions)
    mean = sums / np.maximum(runs, 1)[:, None]
    values = np.einsum("tk,ktn->tn", mean, signals[:, start:, :])
    out[start:] = np.where(enough[:, None], values, np.nan)
    return out


def volatility_of_volatility(v: PanelView, vol_window: int = 21, window: int = 252, min_periods: int = 126) -> np.ndarray:
    """
    Realized volatility of volatility: the coefficient of variation, over the last ``window`` bars, of the
    stock's ``vol_window``-bar Parkinson (high-low) volatility, or of its close-to-close volatility where the
    highs and lows are missing. Baltussen, van Bekkum and van der Grient (2018, *JFQA*) find that stocks whose
    risk is itself uncertain (high vol-of-vol, measured from options) earn lower returns; this is the
    option-free, daily-bar proxy.
    """
    def vov(sigma: np.ndarray) -> np.ndarray:
        return ratio(rolling_std(sigma, window, min_periods), rolling_mean(sigma, window, min_periods))

    with np.errstate(invalid="ignore"):
        close_vol = vov(rolling_std(v.logret, vol_window, min_periods=int(0.75 * vol_window)))
    if not v.has("high", "low"):
        return close_vol
    hi, lo = _adjusted_hl(v)
    with np.errstate(invalid="ignore", divide="ignore"):
        range_var = rolling_mean(np.log(hi / lo) ** 2 / (4.0 * np.log(2.0)), vol_window, min_periods=int(0.75 * vol_window))
        range_vol = vov(np.sqrt(np.clip(range_var, 0.0, None)))
    return np.where(np.isfinite(range_vol), range_vol, close_vol)


def long_term_reversal(v: PanelView, window: int = 756, skip: int = 252, min_obs: int = 200) -> np.ndarray:
    """
    Long-term reversal (De Bondt and Thaler 1985, *JF*; the Fama-French ``LT_Rev`` sort): the log return from
    ``window`` to ``skip`` bars ago, three years to one year back. Investors overreact to long runs of news;
    long-term losers outperform long-term winners. A stock needs ``min_obs`` returns (about ten months) in the
    formation window, so a young listing gets the return of the history it has rather than no value.
    """
    total, count = window_sum(v.logret, window, skip)
    return _masked(total, count, min_obs)


# --------------------------------------------------------------------------------------------- wave 3: new in factorlab
def confirmed_momentum(v: PanelView, window: int = 252, skip: int = 21) -> np.ndarray:
    """
    NEW (factorlab). Price momentum confirmed by fundamental momentum: given centred cross-sectional
    ranks ``r_p`` of 12-1 month price momentum and ``r_f`` of the one-year change in return on assets
    ``Delta(NI / TA)``, computes the monotone signed conjunction
    ``min(max(r_p, 0), max(r_f, 0)) - min(max(-r_p, 0), max(-r_f, 0))``. The score is strictly positive
    only when both legs exceed the cross-sectional median (bounded by the weaker leg), strictly negative
    only when both legs fall below the median, and zero whenever price and fundamentals disagree in direction,
    preserving global monotonicity in both arguments. Hypothesis (after Novy-Marx 2015, "Fundamentally,
    momentum is fundamental momentum", and Chan, Jegadeesh and Lakonishok 1996): price trends backed by
    improving profitability reflect underreaction to fundamental news and persist, whereas unbacked trends
    fade.
    """
    rp = cs_rank(momentum(v, window=window, skip=skip), v.member)
    roa = ratio(v.wide("net_income"), v.wide("total_assets"))
    rf = cs_rank(roa - lagged(roa, 252), v.member)
    both = np.isfinite(rp) & np.isfinite(rf)
    pos = np.minimum(np.maximum(rp, 0.0), np.maximum(rf, 0.0))
    neg = np.minimum(np.maximum(-rp, 0.0), np.maximum(-rf, 0.0))
    return np.where(both, pos - neg, np.nan)


def low_volume_reversal(v: PanelView, window: int = 5, vol_window: int = 252, baseline: int = 63) -> np.ndarray:
    """
    NEW (factorlab). Volume-discounted short-term move: the last ``window``-bar log return in units of the
    stock's prior ``vol_window``-bar volatility, divided by the square root of its relative traded value
    ``clip(DV_5 / DV_63_prior, 0.25, 4)``. Hypothesis (after Campbell, Grossman and Wang 1993 and Llorente,
    Michaely, Saar and Wang 2002): a large move on light volume is liquidity pressure that reverses, a move
    on heavy volume carries information; the catalogue sign is -1 (the scaled move reverses).
    """
    total, count = window_sum(v.logret, window)
    move = _masked(total, count, window - 1)
    sigma = rolling_std(v.logret, vol_window, min_periods=vol_window // 2, skip=window)
    volume = np.where(v.dollar_volume > 0.0, v.dollar_volume, np.nan)
    recent = rolling_mean(volume, window, min_periods=max(window - 1, 1))
    usual = rolling_mean(volume, baseline, min_periods=baseline // 2, skip=window)
    relative = np.clip(ratio(recent, usual), 0.25, 4.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = move / (np.where(sigma > 1e-8, sigma, np.nan) * np.sqrt(float(window)))
        return z / np.sqrt(relative)


def drawdown_recovery(v: PanelView, peak_window: int = 252, trough_window: int = 126, floor: float = 0.10,
                      min_periods: int = 126) -> np.ndarray:
    """
    NEW (factorlab). Share of the worst recent drawdown already recovered: with ``dd_t = P_t / max_252(P) - 1``
    and ``worst = min_126(dd)``, the value is ``(dd_t - worst) / max(-worst, floor)`` clipped to ``[0, 1]``.
    Hypothesis: a stock that has won back most of a deep sell-off shows buyers absorbing the supply of
    disposition-prone holders (Grinblatt and Han 2005) and keeps rising, whereas one still at its trough has
    not found them; ``floor`` keeps shallow, noise-sized dips from looking like recoveries.
    """
    frame = v.frame(v.price)
    peak = frame.rolling(peak_window, min_periods=min_periods).max().to_numpy()
    dd = ratio(v.price, peak) - 1.0
    worst = v.frame(dd).rolling(trough_window, min_periods=trough_window // 2).min().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.clip((dd - worst) / np.maximum(-worst, floor), 0.0, 1.0)


def crowding_adjusted_momentum(v: PanelView, window: int = 252, skip: int = 21, crowd_window: int = 126,
                               baseline: int = 252) -> np.ndarray:
    """
    NEW (factorlab). Crowding-conditional momentum: the cross-sectional z-score of 12-1 month momentum times
    ``(1 - 2u)``, where ``u`` in ``(0, 1)`` is the cross-sectional rank of the growth of share turnover over
    the last ``crowd_window`` bars against the ``baseline`` bars before (``u = 0.5``, a zero weight, where the
    turnover history is missing). It is momentum among stocks the crowd has not reached and reversal among
    those it has piled into. Hypothesis (after Lou and Polk 2022, "Comomentum", and Daniel and Moskowitz
    2016): a surge of trading into winners (or out of losers) is arbitrage capital crowding the same trade,
    the setting in which momentum crashes, while uncrowded trends keep the underreaction premium. Unlike a
    plain shrinkage of momentum (which is 0.9+ rank-correlated with momentum itself), the value is nearly
    orthogonal to momentum and isolates the crowding effect.
    """
    z = cs_zscore(momentum(v, window=window, skip=skip), v.member)
    turnover = ratio(v.dollar_volume, v.cap)
    recent = rolling_mean(turnover, crowd_window, min_periods=crowd_window // 2)
    usual = rolling_mean(turnover, baseline, min_periods=baseline // 2, skip=crowd_window)
    with np.errstate(invalid="ignore", divide="ignore"):
        crowd = np.log(ratio(recent, usual))
    u = cs_rank(crowd, v.member) + 0.5
    u = np.where(np.isfinite(u), u, 0.5)            # no turnover history: neither crowded nor uncrowded
    return z * (1.0 - 2.0 * u)


# --------------------------------------------------------------------------------------------- wave 4: published & new
def _industry_loo_mean(v: PanelView, values: np.ndarray) -> np.ndarray:
    """Leave-one-out equal-weighted industry peer mean on each row among active universe members."""
    ind = v.industry
    valid = v.member & np.isfinite(values) & (ind >= 0)
    out = np.full(v.shape, np.nan, dtype=float)
    if not valid.any():
        return out
    max_g = int(ind[valid].max())
    for g in range(max_g + 1):
        m = valid & (ind == g)
        if not m.any():
            continue
        cnt = m.sum(axis=1, keepdims=True).astype(float)
        tot = np.where(m, values, 0.0).sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            loo = np.where(m & (cnt >= 2.0), (tot - values) / np.where(cnt >= 2.0, cnt - 1.0, 1.0), np.nan)
        out = np.where(m, loo, out)
    return out


def _rolling_ols_slope(y: np.ndarray, x: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    """Closed-form rolling OLS slope of ``y`` on ``x`` over ``window`` bars using O(T*N) window sums."""
    ok = np.isfinite(y) & np.isfinite(x)
    yc = np.where(ok, y, np.nan)
    xc = np.where(ok, x, np.nan)
    sy, n = window_sum(yc, window)
    sx, _ = window_sum(xc, window)
    sxy, _ = window_sum(yc * xc, window)
    sxx, _ = window_sum(xc * xc, window)
    with np.errstate(invalid="ignore", divide="ignore"):
        var_x = sxx - (sx * sx) / n
        cov_xy = sxy - (sy * sx) / n
        slope = cov_xy / np.where(var_x > 1e-18, var_x, np.nan)
    return np.where(n >= int(min_periods), slope, np.nan)


def peer_intraday_momentum(v: PanelView, window: int = 21, min_coverage: float = 0.75) -> np.ndarray:
    """
    Leave-one-out industry-peer ``window``-bar cumulative open-to-close log return (Wang 2025, *JFQA*,
    "Decoding Momentum Spillover Effects"). High peer intraday returns reflect slow-moving institutional
    arbitrage across economically linked firms and positively predict focal-stock future returns without the
    reversal that plagues peer overnight returns.
    """
    day, _ = _day_night(v)
    day_sum, count = window_sum(day, window)
    own_day = _masked(day_sum, count, min_coverage * window)
    return _industry_loo_mean(v, own_day)


def big_firm_industry_lead(
    v: PanelView, window: int = 21, top_share: float = 0.35, min_coverage: float = 0.75
) -> np.ndarray:
    """
    Intra-industry big-firm lead-lag return ``IndRetBig`` (Hou 2007, *RFS*, "Industry Information Diffusion
    and the Lead-Lag Effect in Stock Returns"): capitalization-weighted ``window``-bar log return of the
    largest ``top_share`` firms in the stock's industry (sorted on pre-window market capitalization
    ``lagged(cap, window)`` so return realizations do not contaminate the size sort, excluding the focal stock
    itself when it belongs to the big-firm basket). Industry news is impounded into large bellwethers first
    and diffuses to industry peers over subsequent weeks.
    """
    tot, cnt = window_sum(v.logret, window)
    own_ret = _masked(tot, cnt, min_coverage * window)
    cap_ff = pd.DataFrame(v.cap).ffill(limit=3).to_numpy(dtype=float)
    cap_pre = lagged(cap_ff, window)
    ind = v.industry
    valid = v.member & np.isfinite(own_ret) & np.isfinite(cap_pre) & (cap_pre > 0.0) & (ind >= 0)
    out = np.full(v.shape, np.nan, dtype=float)
    if not valid.any():
        return out
    max_g = int(ind[valid].max())
    n_rows = v.shape[0]
    for g in range(max_g + 1):
        m_g = valid & (ind == g)
        if not m_g.any():
            continue
        for t in np.flatnonzero(m_g.sum(axis=1) >= 2):
            cols = np.flatnonzero(m_g[t])
            caps = cap_pre[t, cols]
            rets = own_ret[t, cols]
            k_big = max(1, int(np.ceil(float(top_share) * len(cols))))
            # Ensure at least 2 leaders when industry has >= 3 members so leave-one-out on leaders is non-empty
            if len(cols) >= 3:
                k_big = max(k_big, 2)
            order = np.argsort(-caps, kind="mergesort")
            big_idx = order[:k_big]
            big_cols = cols[big_idx]
            big_w = caps[big_idx]
            big_r = rets[big_idx]
            w_tot = float(big_w.sum())
            wr_tot = float((big_w * big_r).sum())
            if w_tot <= 0.0:
                continue
            full_big_ret = wr_tot / w_tot
            out[t, cols] = full_big_ret
            if len(big_cols) >= 2:
                for b_pos, c_idx in enumerate(big_cols):
                    rem_w = w_tot - float(big_w[b_pos])
                    if rem_w > 0.0:
                        out[t, c_idx] = (wr_tot - float(big_w[b_pos] * big_r[b_pos])) / rem_w
            else:
                # 2-stock industry: small firm hears the big leader; lone big leader has no big-firm peer
                out[t, cols[order[0]]] = np.nan
    return out


def recency_of_52_week_high(v: PanelView, window: int = 252, min_periods: int = 126) -> np.ndarray:
    """
    Recency of the 52-week high ``(W - 1 - bars_since_high) / (W - 1)`` over the trailing ``window`` bars
    (Bhootra and Hur 2013, *JBF*). Distinct from the price-to-high ratio: stocks that reached their 52-week
    high recently exhibit stronger anchoring-induced underreaction and higher subsequent momentum returns than
    stocks whose peak occurred many months earlier.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    eff_w = int(window)
    n_rows, n_cols = v.shape
    if eff_w < 2 or n_rows < int(min_periods):
        return np.full(v.shape, np.nan, dtype=float)
    pad = np.full((eff_w - 1, n_cols), np.nan, dtype=float)
    padded = np.vstack([pad, v.price])
    win = sliding_window_view(padded, eff_w, axis=0)            # (n_rows, n_cols, eff_w), last slot = today
    counts = np.zeros(v.shape, dtype=np.int64)
    bars_since = np.zeros(v.shape, dtype=float)
    # A block of dates at a time: the whole cube of a year of prices for every stock-day is 5 GB on the S&P 500
    for block in _date_blocks(n_rows, n_cols, eff_w):
        # Reverse window axis so slot 0 is today (lag 0) and ties resolve to the most recent high
        rev = win[block, :, ::-1]
        ok = np.isfinite(rev)
        counts[block] = ok.sum(axis=2)
        bars_since[block] = np.argmax(np.where(ok, rev, -np.inf), axis=2)
    recency = np.clip((float(eff_w - 1) - bars_since) / float(eff_w - 1), 0.0, 1.0)
    return np.where((counts >= int(min_periods)) & v.present, recency, np.nan)


def day_night_beta_spread(v: PanelView, window: int = 252, min_periods: int = 126) -> np.ndarray:
    """
    Overnight market beta minus daytime market beta ``beta_night - beta_day`` over the trailing ``window``
    bars (Hendershott, Livdan and Rosch 2020, *JFE*, "Asset pricing: A tale of night and day"). The CAPM
    security market line slopes upward overnight (high ``beta_night`` earns higher returns) and downward
    intraday (high ``beta_day`` earns lower returns), so a positive night-minus-day beta spread predicts
    higher subsequent returns.
    """
    day_log, night_log = _day_night(v)
    r_day = np.expm1(day_log)
    r_night = np.expm1(night_log)
    m_day = np.broadcast_to(v.weighted_mean(r_day)[:, None], v.shape)
    m_night = np.broadcast_to(v.weighted_mean(r_night)[:, None], v.shape)
    beta_day = _rolling_ols_slope(r_day, m_day, window=window, min_periods=min_periods)
    beta_night = _rolling_ols_slope(r_night, m_night, window=window, min_periods=min_periods)
    return beta_night - beta_day


def tail_risk_beta(
    v: PanelView,
    tail_window: int = 21,
    horizon: int = 21,
    window: int = 252,
    min_periods: int = 126,
    quantile: float = 0.05,
) -> np.ndarray:
    """
    Predictive loading on aggregate cross-sectional left-tail risk ``lambda_t`` (Kelly and Jiang 2014, *RFS*,
    "Tail Risk and Asset Prices"). On each session ``t``, ``lambda_t`` is the Hill power-law tail exponent
    ``mean(log(r / u_t) | r < u_t < 0)`` estimated across all universe daily returns over the last
    ``tail_window`` sessions with volatility-floored lower-tail threshold ``u_t <= min(-50 bps, -0.75 * sigma)``
    (preventing near-zero calm-rally thresholds from blowing up ``log(r / u_t)``). Each stock's tail-risk beta
    is the rolling ``window``-bar predictive slope of completed ``horizon``-bar stock returns on ``lambda_{t-h}``;
    crash-sensitive stocks with high positive tail-risk beta earn a positive risk premium.

    Departure from the paper: Kelly and Jiang estimate the loading from 120 monthly returns. The default here
    is one year of daily bars, which holds 12 non-overlapping ``horizon``-bar returns: the value is noisy (its
    rank autocorrelation over a year was about 0.05 in the review of December 2026) and should be read as "after" the
    paper.
    A longer ``window`` brings it closer.
    """
    r_univ = np.where(v.member, v.ret, np.nan)
    n_rows = v.shape[0]
    lam = np.full(n_rows, np.nan, dtype=float)
    tw = max(int(tail_window), 1)
    for t in range(n_rows):
        block = r_univ[max(0, t - tw + 1) : t + 1]
        vals = block[np.isfinite(block)]
        if len(vals) < 20:
            continue
        sigma_pool = float(np.std(vals))
        u_floor = min(-0.005, -0.75 * sigma_pool)
        q_raw = float(np.quantile(vals, float(quantile)))
        u_t = min(q_raw, u_floor) if np.isfinite(q_raw) else u_floor
        exc = vals[vals < u_t]
        if len(exc) < 3:
            lam[t] = lam[t - 1] if t > 0 else np.nan
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            lam[t] = float(np.clip(np.mean(np.log(exc / u_t)), 0.05, 1.50))
    tot, cnt = window_sum(v.logret, horizon)
    ret_h = _masked(tot, cnt, 0.75 * horizon)
    lam_lag = np.broadcast_to(lagged(lam[:, None], horizon), v.shape)
    return _rolling_ols_slope(ret_h, lam_lag, window=window, min_periods=min_periods)


def abdi_ranaldo_spread(v: PanelView, window: int = 21, min_periods: int = 12) -> np.ndarray:
    """
    Close-high-low effective bid-ask spread estimator ``2 * sqrt(max((c_{t-1} - eta_{t-1}) * (c_{t-1} - eta_t), 0))``
    averaged over the trailing ``window`` bars, where ``c`` is log close and ``eta = 0.5 * (log H + log L)``
    is the daily log midrange (Abdi and Ranaldo 2017, *RFS*). Wider effective spreads reflect illiquidity and
    command a positive expected return premium.
    """
    hi, lo = _adjusted_hl(v)
    ok = v.present & (v.price > 0.0) & np.isfinite(hi) & np.isfinite(lo)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(ok, np.log(v.price), np.nan)
        eta = np.where(ok, 0.5 * (np.log(hi) + np.log(lo)), np.nan)
    c_prev = lagged(c, 1)
    eta_prev = lagged(eta, 1)
    prod = (c_prev - eta_prev) * (c_prev - eta)
    two_day = np.where(np.isfinite(prod), 2.0 * np.sqrt(np.maximum(prod, 0.0)), np.nan)
    return rolling_mean(two_day, window=window, min_periods=min_periods)


def salience_filtered_momentum(
    v: PanelView, window: int = 252, skip: int = 21, sal_window: int = 21
) -> np.ndarray:
    """
    NEW (factorlab). Quiet-compounder momentum filtered for upside lottery salience: combines centred
    cross-sectional ranks ``r_m`` of 12-1 month momentum and ``r_q = -rank(salience_theory)`` via the
    monotone signed conjunction ``min(max(r_m, 0), max(r_q, 0)) - min(max(-r_m, 0), max(-r_q, 0)) + 0.25 *
    (r_m + r_q)``. Hypothesis (after Cosemans and Frehen 2021 and Da, Gurun and Warachka 2014): winners whose
    gains arrived without salient market-relative outlier spikes attract less retail lottery overpayment and
    sustain cleaner medium-horizon continuation.
    """
    rm = cs_rank(momentum(v, window=window, skip=skip), v.member)
    rq = -cs_rank(salience_theory(v, window=sal_window), v.member)
    both = np.isfinite(rm) & np.isfinite(rq)
    pos = np.minimum(np.maximum(rm, 0.0), np.maximum(rq, 0.0))
    neg = np.minimum(np.maximum(-rm, 0.0), np.maximum(-rq, 0.0))
    return np.where(both, (pos - neg) + 0.25 * (rm + rq), np.nan)


def panic_hedged_momentum(v: PanelView, window: int = 252, skip: int = 21) -> np.ndarray:
    """
    NEW (factorlab). Crash-convexity-hedged momentum (after Daniel and Moskowitz 2016, *JFE*, "Momentum
    crashes"): scales standardized 12-1 month momentum ``z_m`` by state-dependent upside-semibeta attenuation
    ``1 - (0.5 + 1.5 * panic_t) * u_up`` and adds a causal bear-market short-squeeze shield
    ``(0.35 + 0.65 * panic_t) * (u_up - 0.5) * max(-z_m, 0)``. Preserves positive momentum continuation in calm
    markets (``panic_t = 0``) while dynamically hedging high-semibeta crash and short-squeeze exposure during
    bear-market volatility spikes.
    """
    z_mom = cs_zscore(momentum(v, window=window, skip=skip), v.member)
    u_up = cs_rank(realized_semibeta(v, window=window), v.member) + 0.5
    u_up = np.where(np.isfinite(u_up), np.clip(u_up, 0.0, 1.0), 0.5)

    with np.errstate(invalid="ignore"):
        m_log = np.log1p(np.clip(v.market, -0.95, None))
    m_1y = pd.Series(m_log).rolling(252, min_periods=126).sum().to_numpy()
    v_21 = pd.Series(v.market).rolling(21, min_periods=15).std().to_numpy()
    v_252 = pd.Series(v.market).rolling(252, min_periods=126).std().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        bear = np.clip(-m_1y / np.maximum(v_252 * np.sqrt(252.0), 1e-6), 0.0, 2.0)
        vspike = np.clip(v_21 / np.maximum(v_252, 1e-6) - 0.85, 0.0, 2.0)
    panic_01 = np.nan_to_num(np.clip(0.5 * bear * vspike, 0.0, 1.0), nan=0.0)[:, None]

    core = z_mom * (1.0 - (0.5 + 1.5 * panic_01) * u_up)
    squeeze_shield = (0.35 + 0.65 * panic_01) * (u_up - 0.5) * np.maximum(-z_mom, 0.0)
    return np.where(np.isfinite(z_mom), core + squeeze_shield, np.nan)


def peer_overnight_intraday_divergence(
    v: PanelView, window: int = 10, min_coverage: float = 0.70
) -> np.ndarray:
    """
    NEW (factorlab). Sector-wide retail overnight hype versus daytime institutional distribution over
    ``window`` bars: ``0.5 * (night_own + night_peers) - 0.5 * (day_own + day_peers)``. Hypothesis (after
    Lou, Polk and Skouras 2019 and Wang 2025, *JFQA*): when both a stock and its industry peers gap up
    overnight while daytime sessions sell off across the group, attention-driven retail demand has stretched
    opening prices above fundamental value and reverses over the next 1-2 weeks (catalogue ``sign = -1``).
    """
    day, night = _day_night(v)
    d_sum, d_cnt = window_sum(day, window)
    n_sum, n_cnt = window_sum(night, window)
    own_d = _masked(d_sum, d_cnt, min_coverage * window)
    own_n = _masked(n_sum, n_cnt, min_coverage * window)
    peer_d = _industry_loo_mean(v, own_d)
    peer_n = _industry_loo_mean(v, own_n)
    ok = np.isfinite(own_d) & np.isfinite(own_n) & np.isfinite(peer_d) & np.isfinite(peer_n)
    return np.where(ok, 0.5 * (own_n + peer_n) - 0.5 * (own_d + peer_d), np.nan)


def delayed_information_drift(
    v: PanelView, drift_window: int = 63, skip: int = 5, corr_window: int = 252
) -> np.ndarray:
    """
    NEW (factorlab). Quarterly return drift amplified by Hou-Moskowitz price delay and idiosyncratic
    non-synchronicity: ``z(ret_{63..5}) * (0.5 + u_delay) * (1.25 - 0.75 * u_corr)``, where ``u_delay`` and
    ``u_corr`` in ``(0, 1)`` are the cross-sectional percentile ranks of ``price_delay`` and
    ``market_correlation``. Hypothesis: news arriving in neglected, slow-diffusion, low-synchronicity stocks
    takes months rather than days to be arbitraged into prices, generating stronger medium-term continuation.
    """
    z_qtr = cs_zscore(momentum(v, window=drift_window, skip=skip), v.member)
    u_delay = cs_rank(price_delay(v), v.member) + 0.5
    u_corr = cs_rank(market_correlation(v, window=corr_window, min_periods=corr_window // 2), v.member) + 0.5
    both = np.isfinite(z_qtr) & np.isfinite(u_delay) & np.isfinite(u_corr)
    return np.where(both, z_qtr * (0.5 + u_delay) * (1.25 - 0.75 * u_corr), np.nan)


def overnight_intraday_vol_ratio(v: PanelView, window: int = 63, min_periods: int = 42) -> np.ndarray:
    """
    Log ratio of trailing ``window``-session overnight return variance to Parkinson (1980) intraday range
    variance ``log((Var(r_night) + 1e-8) / (Var_Parkinson(H/L) + 1e-8))`` (Bogousslavsky 2021, *JFE*, "The
    cross-section of intraday and overnight returns"; Hendershott, Livdan and Rosch 2020, *JFE*). Stocks whose
    volatility arrives primarily overnight around scheduled fundamental/macro news command a positive risk
    premium, whereas stocks dominated by uninformed daytime trading noise underperform (``sign = +1``).
    """
    _, night = _day_night(v)
    hi, lo = _adjusted_hl(v)
    ok_hl = v.present & np.isfinite(hi) & np.isfinite(lo) & (hi >= lo) & (lo > 0.0)
    inv_4ln2 = 1.0 / (4.0 * np.log(2.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        hl_log = np.where(ok_hl, np.log(hi / np.where(ok_hl, lo, 1.0)), np.nan)
    park_var = rolling_mean(inv_4ln2 * (hl_log * hl_log), window=window, min_periods=min_periods)
    night_sd = rolling_std(night, window=window, min_periods=min_periods)
    night_var = night_sd * night_sd
    both = np.isfinite(night_var) & np.isfinite(park_var)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(both, np.clip(np.log((night_var + 1e-8) / (park_var + 1e-8)), -6.0, 6.0), np.nan)


def abnormal_intraday_persistence(v: PanelView, window: int = 63, skip: int = 5) -> np.ndarray:
    """
    Medium-horizon daytime open-to-close minus overnight close-to-open return spread summed from ``t - window``
    to ``t - skip`` (Lou, Polk and Skouras 2019, *JFE*, "A tug of war: Overnight versus intraday expected
    returns"). Skipping the most recent ``skip`` sessions removes short-horizon microstructure reversal and
    isolates persistent multi-month daytime institutional accumulation relative to retail overnight demand
    (``sign = +1``).
    """
    day, night = _day_night(v)
    spread_lag = lagged(day - night, skip)
    span = max(int(window) - int(skip), 5)
    tot, cnt = window_sum(spread_lag, span)
    return _masked(tot, cnt, 0.75 * span)


def downside_tail_corr(v: PanelView, window: int = 252, min_periods: int = 126, quantile: float = 0.25) -> np.ndarray:
    """
    Asymmetric downside market correlation excess ``rho(r_i, r_m | r_m < q_25) - rho(r_i, r_m)`` estimated
    strictly causally over each trailing ``window``-session block (Ang and Chen 2002, *JFE*, "Asymmetric
    correlations of equity portfolios"; Hong, Tu and Zhou 2007, *RFS*). Stocks whose correlation with the
    market jumps during market selloffs fail to provide crash diversification and earn a higher expected return
    premium (``sign = +1``).

    Departure from the papers: Ang and Chen compare the downside correlation with the value a bivariate normal
    implies for the same tail, which is lower than the full-sample correlation. This factor subtracts the
    full-sample correlation instead, so it is negative for most stocks of a symmetric market (91% of the values
    in a Gaussian one-factor simulation) and ranks stocks by the level of their correlation as much as by its
    asymmetry.
    """
    r_mat = np.where(v.present, v.ret, np.nan)
    mkt = v.market
    n_rows, n_cols = r_mat.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=float)
    min_obs = max(40, int(min_periods))
    min_down = max(12, int(0.15 * min_obs))
    _, cnt_r = window_sum(np.where(np.isfinite(r_mat), 1.0, np.nan), window)

    for t in range(min_obs - 1, n_rows):
        lo = max(0, t - window + 1)
        m_win = mkt[lo : t + 1]
        m_fin = np.isfinite(m_win)
        if int(m_fin.sum()) < min_obs:
            continue
        ok_cols = np.isfinite(r_mat[t]) & (cnt_r[t] >= min_obs)
        if not ok_cols.any():
            continue
        q_cut = float(np.quantile(m_win[m_fin], float(quantile)))
        down_days = m_fin & (m_win < q_cut)
        if int(down_days.sum()) < min_down:
            continue

        r_sub = r_mat[lo : t + 1, ok_cols]
        fin_sub = np.isfinite(r_sub) & m_fin[:, None]
        n_f = fin_sub.sum(axis=0)
        m_b = np.where(fin_sub, m_win[:, None], 0.0)
        r_b = np.where(fin_sub, r_sub, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu_m = m_b.sum(axis=0) / np.maximum(n_f, 1)
            mu_r = r_b.sum(axis=0) / np.maximum(n_f, 1)
            dm = np.where(fin_sub, m_win[:, None] - mu_m[None, :], 0.0)
            dr = np.where(fin_sub, r_sub - mu_r[None, :], 0.0)
            denom_all = np.sqrt((dm * dm).sum(axis=0) * (dr * dr).sum(axis=0))
            corr_all = np.where((n_f >= min_obs) & (denom_all > 1e-12), (dm * dr).sum(axis=0) / denom_all, np.nan)

            fin_dn = fin_sub & down_days[:, None]
            n_d = fin_dn.sum(axis=0)
            md_b = np.where(fin_dn, m_win[:, None], 0.0)
            rd_b = np.where(fin_dn, r_sub, 0.0)
            mu_md = md_b.sum(axis=0) / np.maximum(n_d, 1)
            mu_rd = rd_b.sum(axis=0) / np.maximum(n_d, 1)
            dmd = np.where(fin_dn, m_win[:, None] - mu_md[None, :], 0.0)
            drd = np.where(fin_dn, r_sub - mu_rd[None, :], 0.0)
            denom_dn = np.sqrt((dmd * dmd).sum(axis=0) * (drd * drd).sum(axis=0))
            corr_dn = np.where((n_d >= min_down) & (denom_dn > 1e-12), (dmd * drd).sum(axis=0) / denom_dn, np.nan)

        diff = corr_dn - corr_all
        out[t, ok_cols] = np.where(np.isfinite(diff), np.clip(diff, -2.0, 2.0), np.nan)
    return out


def liquidity_confirmed_breakout(v: PanelView, window: int = 252) -> np.ndarray:
    """
    NEW (factorlab). Microstructure-confirmed 52-week-high breakout: combines proximity and recency to the
    ``window``-session high with trailing 21-vs-126-day Abdi-Ranaldo effective spread compression and
    dollar-volume expansion. Hypothesis (after George and Hwang 2004, Bhootra and Hur 2013, and Abdi and
    Ranaldo 2017): breakouts accompanied by *narrowing* effective bid-ask spreads and rising institutional
    dollar volume reflect informed fundamental re-rating rather than illiquid retail short squeezes
    (``sign = +1``).
    """
    r_prox = cs_rank(high_52_week(v, window=window), v.member)
    r_rec = cs_rank(recency_of_52_week_high(v, window=window), v.member)
    sp_21 = abdi_ranaldo_spread(v, window=21, min_periods=12)
    sp_126 = abdi_ranaldo_spread(v, window=126, min_periods=63)
    dv = np.where(v.present & (v.dollar_volume > 0.0), v.dollar_volume, np.nan)
    dv_21 = rolling_mean(dv, window=21, min_periods=12)
    dv_126 = rolling_mean(dv, window=126, min_periods=63)
    with np.errstate(invalid="ignore", divide="ignore"):
        sp_comp = np.where(
            np.isfinite(sp_21) & np.isfinite(sp_126),
            -np.log((np.maximum(sp_21, 0.0) + 1e-4) / (np.maximum(sp_126, 0.0) + 1e-4)),
            np.nan,
        )
        dv_surge = np.where(
            np.isfinite(dv_21) & np.isfinite(dv_126) & (dv_126 > 0.0),
            np.log((dv_21 + 1.0) / (dv_126 + 1.0)),
            np.nan,
        )
    u_liq = 0.5 * (cs_rank(sp_comp, v.member) + 0.5) + 0.5 * (cs_rank(dv_surge, v.member) + 0.5)
    brk = 0.5 * (r_prox + r_rec)
    ok = np.isfinite(r_prox) & np.isfinite(r_rec) & np.isfinite(u_liq)
    return np.where(ok, brk * (0.5 + u_liq) + 0.20 * (u_liq - 0.5), np.nan)


def bbp_intraday_network_lead(
    v: PanelView,
    window: int = 252,
    refit_every: int = 21,
    min_obs: int = 63,
    horizon: int = 5,
    max_subspace_dim: int = 20,
) -> np.ndarray:
    """
    NEW (factorlab). Walk-forward subspace-compressed Random Matrix Theory (Benaych-Georges, Bouchaud and
    Potters 2023; Manolakis and Bongiorno 2026) cross-asset daytime specific-return lead-lag network momentum
    (after Lou, Polk and Skouras 2019 and *JFQA* Nov 2025).

    Every ``refit_every`` sessions, projects past daytime market-adjusted returns ``r_day(tau - 1)`` and
    next-session daytime market-adjusted returns ``r_day(tau)`` strictly over completed pre-formation pairs
    ``tau <= f`` onto ``K <= min(max_subspace_dim, floor(0.15 * n_pairs))`` orthonormal basis portfolios
    formed strictly from ``r_day(tau - 1)`` (reducing ``q_K = K / T <= 0.15`` so genuine lead-lag modes
    clear the BBP phase-transition threshold on large ``N = 500`` panels without collapsing), cleans
    subspace singular values via :func:`~factorlab.risk.rmt_cleaning.bbp_clean_subspace_cross_covariance`
    (with light subspace ridge fallback ``0.15 * Q_K Pi_K Q_K'`` only inside the low-dimensional ``K``-subspace
    when zero spikes exceed the bulk edge, never on raw ``N x N`` pairwise noise), zeroes the own-asset
    diagonal, and projects trailing ``horizon``-session daytime returns through the cleaned off-diagonal
    spillover operator (``sign = +1``).
    """
    from factorlab.risk.rmt_cleaning import bbp_clean_subspace_cross_covariance

    day_log, _ = _day_night(v)
    r_day = np.expm1(day_log)
    abn_day = r_day - v.weighted_mean(r_day)[:, None]

    h = max(int(horizon), 1)
    d_sum, d_cnt = window_sum(abn_day, h)
    day_h = _masked(d_sum, d_cnt, max(h // 2 + 1, 2))
    z_day_h = cs_zscore(day_h, v.member)

    n_rows, _ = v.shape
    out = np.full(v.shape, np.nan, dtype=float)
    min_pairs = max(int(min_obs), 20)
    win = max(int(window), min_pairs + 2)
    step = max(int(refit_every), 1)
    first = min_pairs + 2
    if n_rows <= first:
        return out

    fin_day = np.isfinite(abn_day)
    for f in range(first, n_rows, step):
        lo = max(0, f - win)
        x_raw = abn_day[lo:f]
        y_raw = abn_day[lo + 1 : f + 1]
        n_p = x_raw.shape[0]
        if n_p < min_pairs:
            continue
        pair_fin = fin_day[lo:f] & fin_day[lo + 1 : f + 1]
        need_col = max(int(0.75 * n_p), min_pairs // 2)
        col_ok = v.member[f] & (pair_fin.sum(axis=0) >= need_col)
        cols = np.flatnonzero(col_ok)
        if len(cols) < 4:
            continue

        x_sub = np.where(np.isfinite(x_raw[:, cols]), x_raw[:, cols], 0.0)
        y_sub = np.where(np.isfinite(y_raw[:, cols]), y_raw[:, cols], 0.0)
        sx = x_sub.std(axis=0)
        sy = y_sub.std(axis=0)
        keep = (sx > 1e-10) & (sy > 1e-10)
        if int(keep.sum()) < 4:
            continue
        cols = cols[keep]
        x_std = (x_sub[:, keep] - x_sub[:, keep].mean(axis=0, keepdims=True)) / sx[keep][None, :]
        y_std = (y_sub[:, keep] - y_sub[:, keep].mean(axis=0, keepdims=True)) / sy[keep][None, :]

        res = bbp_clean_subspace_cross_covariance(
            x_std,
            y_std,
            max_subspace_dim=int(max_subspace_dim),
            max_aspect_ratio=0.15,
        )
        if res.n_retained > 0:
            op = np.asarray(res.cleaned, dtype=float).copy()
        else:
            # Low-rank subspace ridge fallback (strictly inside the top-K basis of x_std, never raw N x N)
            k_fb = min(int(max_subspace_dim), len(cols), max(2, int(np.floor(0.10 * float(n_p)))))
            _, s_x, vt_x = np.linalg.svd(x_std, full_matrices=False)
            q_fb = vt_x[:k_fb, :].T
            ux = x_std @ q_fb
            uy = y_std @ q_fb
            op = 0.15 * (q_fb @ ((ux.T @ uy) / float(n_p)) @ q_fb.T)

        np.fill_diagonal(op, 0.0)
        col_norm = np.sqrt((op * op).sum(axis=0, keepdims=True))
        with np.errstate(invalid="ignore", divide="ignore"):
            op_norm = np.where(col_norm > 1e-8, op / np.maximum(col_norm, 1e-8), 0.0)

        stop = min(f + step, n_rows)
        z_blk = z_day_h[f:stop][:, cols]
        z_clean = np.where(np.isfinite(z_blk), z_blk, 0.0)
        pred = z_clean @ op_norm
        valid_pred = v.member[f:stop][:, cols] & np.isfinite(z_blk) & (col_norm > 1e-8)
        out[f:stop, cols] = np.where(valid_pred, pred, np.nan)

    return out
