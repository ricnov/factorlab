"""
How much risk a strategy deserves, how deep it will fall, and how small an account may be.

Four questions that come after the portfolio is built, each answered for a strategy known by its Sharpe ratio (or, for the
part that replaces an index fund, its information ratio) and its volatility.

**How much risk?** Wealth grows at ``S v - v^2 / 2`` a year when a strategy of Sharpe ratio ``S`` is run at volatility
``v``, so growth is highest at ``v = S`` (Kelly 1956; Thorp 2006) and gone at ``v = 2 S``. The Sharpe ratio is an estimate.
Growth is linear in it, hence the best volatility under uncertainty is exactly the *posterior mean* of the Sharpe ratio, and
:func:`growth_optimal_volatility` returns that: a record of few years is mostly the prior.

**How deep?** A good strategy that is held for long falls further than most owners expect. :func:`drawdown_odds` gives the
probability of a fall of each size within a number of years, and the mean time to it, *for a strategy that works as
assumed*. It is the number to look at before the start: a fall that had a probability of one third is no evidence that
the strategy has stopped working.

**What does a promise not to fall further cost?** The rule of Grossman & Zhou (1993), :func:`drawdown_control_exposure`, sells
as the fall comes near the limit ``D`` and never passes it (when it can trade at every moment). It gives up a share
``1 - D`` of the highest growth rate.

**How small?** An order costs a fixed fee. :func:`smallest_account` is the capital at which the fees of a year eat what the
strategy adds.

None of this creates return. On the US market from 1926 to 2026 the drawdown rule bounded the largest loss at its limit (20%,
against 39% for a constant exposure of the same average) with no measurable change of growth, before costs. Stop orders on
single stocks, tested on S&P 500 lists, were no better than selling another stock of the list on the same day.

References
----------
- Paleologo, G. A. (2025). The Elements of Quantitative Investing. Wiley. Chapter 13.
- Paleologo, G. A. (2021). Advanced Portfolio Management. Wiley. Chapters 9 and 10.
- Kelly, J. L. (1956). A New Interpretation of Information Rate. Bell System Technical Journal 35(4).
- Thorp, E. O. (2006). The Kelly Criterion in Blackjack, Sports Betting, and the Stock Market. In Handbook of Asset and
  Liability Management, vol. 1. North-Holland.
- Grossman, S. J., & Zhou, Z. (1993). Optimal Investment Strategies for Controlling Drawdowns. Mathematical Finance 3(3).
- Taylor, H. M. (1975). A Stopped Brownian Motion Formula. Annals of Probability 3(2).
"""
from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd

__all__ = [
    "growth_rate",
    "growth_optimal_volatility",
    "drawdown_odds",
    "drawdown_control_exposure",
    "smallest_account",
    "horizon_compounded_metrics",
]

# Wealth that is looked at once a step misses a part of the peak and of the fall, each 0.5826 steps of volatility on
# average (Broadie, Glasserman & Kou 1999, Finance and Stochastics 3(1)).
_MISSED = 2.0 * 0.5826


def _positive(value: float, name: str) -> float:
    out = float(value)
    if not (np.isfinite(out) and out > 0.0):
        raise ValueError(f"{name} must be a positive number, got {value!r}.")
    return out


def growth_rate(sharpe: float, volatility: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Growth of wealth a year beyond cash, ``S v - v^2 / 2``, in logarithms."""
    v = np.asarray(volatility, dtype=float)
    out = float(sharpe) * v - 0.5 * v ** 2
    return float(out) if out.ndim == 0 else out


def growth_optimal_volatility(
    sharpe: float,
    years: float,
    prior_mean: float = 0.0,
    prior_sd: float = 0.3,
    periods_per_year: float = 252.0,
    alpha_decay: float = 1.0,
) -> pd.Series:
    """
    The annual volatility with the highest expected growth, for a Sharpe ratio measured over ``years``.

    Parameters
    ----------
    sharpe : float
        Annual Sharpe ratio of the record, net of costs. If it is the best of several, correct it first
        (:mod:`factorlab.research.data_snooping` or :func:`~factorlab.research.sharpe_statistics.bayesian_selected_sharpe`).
    years : float
        Length of the record. The variance of the measured ratio is ``(1 + S^2 / (2 p)) / years`` with ``p`` returns a
        year: more frequent returns measure the volatility better, not the mean.
    prior_mean, prior_sd : float
        What was plausible before the record: normal, by default 0 with a standard deviation of 0.3 a year, about the
        range of long-only strategies against their index.
    periods_per_year : float
        How often the record was measured: 252 for daily returns, 12 for monthly ones.
    alpha_decay : float, default 1.0
        Post-selection out-of-sample retention factor ``delta in (0, 2]`` (Jacquier et al. 2026; McLean & Pontiff 2016).
        ``1.0`` assumes no structural decay beyond Bayesian shrinkage.

    Returns
    -------
    Series
        ``volatility`` (the posterior mean scaled by ``alpha_decay``, not below zero), ``plug_in`` (the measured ratio
        taken at its word), ``low`` and ``high`` (90% range of the true forward ratio), ``growth`` (expected a year at
        ``volatility``) and ``growth_plug_in`` (expected at ``plug_in``: often negative).
    """
    s, n, sd = float(sharpe), _positive(years, "years"), _positive(prior_sd, "prior_sd")
    delta = _positive(alpha_decay, "alpha_decay")
    if delta > 2.0:
        raise ValueError("alpha_decay must not exceed 2.0.")
    if not np.isfinite(s):
        raise ValueError("sharpe must be finite.")
    noise = (1.0 + 0.5 * s ** 2 / _positive(periods_per_year, "periods_per_year")) / n
    weight = sd ** 2 / (sd ** 2 + noise)
    mean = delta * (float(prior_mean) + weight * (s - float(prior_mean)))
    spread = delta * np.sqrt(weight * noise)
    best = max(mean, 0.0)
    plug = max(s, 0.0)
    return pd.Series(
        {
            "volatility": best,
            "plug_in": plug,
            "low": mean - 1.6449 * spread,
            "high": mean + 1.6449 * spread,
            "growth": mean * best - 0.5 * best ** 2,
            "growth_plug_in": mean * plug - 0.5 * plug ** 2,
        }
    )


def _mean_years_to_fall(drift: float, volatility: float, depth: float) -> float:
    """Mean time until a Brownian motion is ``depth`` below its peak (Taylor 1975)."""
    g = 2.0 * drift / volatility ** 2
    x = g * depth
    if abs(x) < 1e-4:                                   # the series, where the formula subtracts equal numbers
        return depth ** 2 / volatility ** 2 * (1.0 + x / 3.0)
    if x > 700.0:
        return float("inf")
    return ((np.expm1(x)) / g - depth) / drift


def drawdown_odds(
    sharpe: float,
    volatility: float,
    limits: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5),
    years: float = 5.0,
    df: Optional[float] = None,
    periods: int = 252,
    paths: int = 10_000,
    seed: Optional[int] = 0,
) -> pd.DataFrame:
    """
    Probability that wealth falls by each limit from its peak within ``years``, and the mean time until it does.

    Simulated with independent returns at a constant volatility. Real returns have volatile spells, in which falls are
    deeper than this says; ``df`` gives the single returns fat tails but does not repair that.

    Parameters
    ----------
    sharpe, volatility : float
        A year, beyond cash.
    limits : sequence of float
        Falls from the peak as fractions of it, between 0 and 1.
    df : float, optional
        Degrees of freedom of Student returns with the same volatility (above 2). Default: normal.
    periods : int
        Times a year at which the wealth is looked at.

    Returns
    -------
    DataFrame
        One row per limit: ``probability``, its simulation error ``std_error``, and ``mean_years``, the mean time to the fall
        when the strategy is held for as long as it takes (closed form for normal returns).
    """
    s, vol, span = float(sharpe), _positive(volatility, "volatility"), _positive(years, "years")
    cut = np.asarray(list(limits), dtype=float)
    if len(cut) == 0 or not ((cut > 0.0) & (cut < 1.0)).all():
        raise ValueError("limits must be fractions between 0 and 1.")
    if df is not None and not df > 2.0:
        raise ValueError("df must be above 2.")
    if int(paths) < 100 or int(periods) < 1:
        raise ValueError("paths must be at least 100 and periods at least 1.")
    rng = np.random.default_rng(seed)
    n, m = int(paths), max(int(round(span * periods)), 1)
    step = vol / np.sqrt(periods)
    drift = (s * vol - 0.5 * vol ** 2)
    level, peak, deepest = np.zeros(n), np.zeros(n), np.zeros(n)
    for _ in range(m):
        shock = rng.standard_normal(n) if df is None else rng.standard_t(df, n) * np.sqrt((df - 2.0) / df)
        level += drift / periods + step * shock
        np.maximum(peak, level, out=peak)
        np.maximum(deepest, peak - level, out=deepest)
    depth = -np.log1p(-cut)
    p = np.array([(deepest >= d).mean() for d in depth])
    mean = [_mean_years_to_fall(drift, vol, d + _MISSED * step) for d in depth]
    return pd.DataFrame(
        {"probability": p, "std_error": np.sqrt(p * (1.0 - p) / n), "mean_years": mean}, index=pd.Index(cut, name="limit")
    )


def drawdown_control_exposure(drawdown: Union[float, pd.Series], limit: float, exposure: float = 1.0) -> Union[float, pd.Series]:
    """
    Exposure that keeps the fall from the peak within ``limit`` (Grossman & Zhou 1993).

    ``exposure x (1 - (1 - limit) / (1 - drawdown))``: at a new peak ``limit x exposure``, at the limit zero.

    Parameters
    ----------
    drawdown : float or Series
        Fall from the peak so far, as a fraction of it (0.1 for ten per cent; the sign is ignored).
    limit : float
        The largest fall allowed, between 0 and 1.
    exposure : float
        Exposure without the rule. With the growth-optimal one (volatility equal to the Sharpe ratio) this is the
        policy with the highest long-run growth among all that respect the limit, and its growth is ``limit`` times the
        unrestricted one.

    Notes
    -----
    The bound holds for trading at every moment. A gap in the prices, or a rule that is only looked at once a month, can
    break it. In an account that pays a fee an order, and taxes on gains, a lower constant exposure is usually the better
    way to fall less.
    """
    d_max = float(limit)
    if not 0.0 < d_max < 1.0:
        raise ValueError("limit must be between 0 and 1.")
    fall = drawdown.astype(float).abs() if isinstance(drawdown, pd.Series) else np.abs(float(drawdown))
    if np.any(np.asarray(fall) >= 1.0):
        raise ValueError("drawdown must be a fraction below 1.")
    share = 1.0 - (1.0 - d_max) / (1.0 - fall)
    out = float(exposure) * (share.clip(lower=0.0) if isinstance(share, pd.Series) else max(float(share), 0.0))
    return out


def smallest_account(
    orders_per_year: float,
    fee: float,
    information_ratio: float,
    tracking_error: float,
    kept: float = 0.0,
) -> float:
    """
    Capital from which picking stocks beats an index fund after fixed fees.

    The picks add ``information_ratio x tracking_error - tracking_error^2 / 2`` of the capital a year in growth, the orders
    cost ``orders_per_year x fee``. At the returned capital the fees take the share ``1 - kept`` of what is added; with
    ``kept = 0`` all of it. Infinite if the picks add nothing. The information ratio is before the fixed fees and after all
    other costs, in the currency of the fee.
    """
    n, f, te = float(orders_per_year), float(fee), _positive(tracking_error, "tracking_error")
    if n < 0.0 or f < 0.0:
        raise ValueError("orders_per_year and fee must not be negative.")
    if not 0.0 <= kept < 1.0:
        raise ValueError("kept must be at least 0 and below 1.")
    gain = float(information_ratio) * te - 0.5 * te ** 2
    return n * f / ((1.0 - kept) * gain) if gain > 0.0 else float("inf")


def horizon_compounded_metrics(
    sharpe: float,
    volatility: float,
    horizons: Sequence[float] = (1.0, 3.0, 5.0, 10.0, 20.0, 30.0),
    excess_kurtosis: float = 0.0,
) -> pd.DataFrame:
    """
    Multi-horizon compounded wealth risk-reward tradeoffs vs naive ``sqrt(T)`` Sharpe scaling
    (Ivo Welch 2025, "Long-Term Risk-Reward Tradeoffs and Sharpe Ratios").

    The ``sqrt(H) * SR`` rule treats multi-year returns as additive sums. Compounding makes terminal
    excess wealth ``W_H = exp(sum r_t)`` right-skewed: as the horizon ``H`` grows, the variance of
    ``W_H`` grows exponentially faster than ``(E[W_H])^2`` at high volatility, so the true compounded
    wealth Sharpe ratio ``(E[W_H] - 1) / SD[W_H]`` peaks and eventually asymptotes toward zero, while
    long-run investor outcomes are governed by the geometric log growth rate ``g = S v - v^2 / 2``.

    Parameters
    ----------
    sharpe : float
        Annualized arithmetic Sharpe ratio (excess over cash or benchmark).
    volatility : float
        Annualized return volatility (must be > 0).
    horizons : sequence of float
        Holding horizons in years (each > 0).
    excess_kurtosis : float, default 0.0
        Annual excess kurtosis ``>= 0`` used for a fourth-cumulant tail drag ``-kurt * v^4 / 24`` on
        annual log growth (0.0 = lognormal diffusion).

    Returns
    -------
    pd.DataFrame indexed by ``horizon_years`` with columns:
    * ``sqrt_h_sharpe``: naive ``sqrt(H) * sharpe`` scaling;
    * ``compounded_wealth_sharpe``: exact ``(E[W_H] - 1) / SD[W_H]``;
    * ``sharpe_inflation_ratio``: ``sqrt_h_sharpe / compounded_wealth_sharpe`` (when positive);
    * ``log_growth_rate``: annual geometric excess growth rate ``g``;
    * ``median_wealth``: ``exp(g * H)``;
    * ``mean_wealth``: ``exp((g + 0.5 * v^2) * H)``;
    * ``p10_wealth``, ``p90_wealth``: 10th and 90th percentile terminal wealth multiples;
    * ``prob_underperform_cash``: ``Phi(-g * sqrt(H) / v)``.
    """
    from scipy.stats import norm

    s = float(sharpe)
    vol = _positive(volatility, "volatility")
    ek = float(excess_kurtosis)
    if not np.isfinite(s):
        raise ValueError("sharpe must be finite.")
    if not (np.isfinite(ek) and ek >= 0.0):
        raise ValueError("excess_kurtosis must be finite and >= 0.")
    h_arr = np.asarray(list(horizons), dtype=float)
    if h_arr.size == 0 or not (np.isfinite(h_arr).all() and (h_arr > 0.0).all()):
        raise ValueError("horizons must contain positive finite numbers of years.")

    g = s * vol - 0.5 * (vol ** 2) - (ek / 24.0) * (vol ** 4)
    z90 = float(norm.ppf(0.90))

    rows = []
    for h in h_arr:
        sqrt_h_sr = s * np.sqrt(h)
        log_mean = g * h
        log_sd = vol * np.sqrt(h)
        mean_w = float(np.exp(min(log_mean + 0.5 * (vol ** 2) * h, 700.0)))
        var_factor = float(np.expm1(min((vol ** 2) * h, 700.0)))
        sd_w = mean_w * np.sqrt(max(var_factor, 1e-300))
        comp_sr = (mean_w - 1.0) / sd_w if sd_w > 0.0 else 0.0
        infl = sqrt_h_sr / comp_sr if comp_sr > 1e-12 and sqrt_h_sr > 0.0 else float("nan")
        rows.append(
            {
                "horizon_years": float(h),
                "sqrt_h_sharpe": float(sqrt_h_sr),
                "compounded_wealth_sharpe": float(comp_sr),
                "sharpe_inflation_ratio": float(infl),
                "log_growth_rate": float(g),
                "median_wealth": float(np.exp(min(log_mean, 700.0))),
                "mean_wealth": mean_w,
                "p10_wealth": float(np.exp(min(log_mean - z90 * log_sd, 700.0))),
                "p90_wealth": float(np.exp(min(log_mean + z90 * log_sd, 700.0))),
                "prob_underperform_cash": float(norm.cdf(-g * np.sqrt(h) / vol)),
            }
        )
    return pd.DataFrame(rows).set_index("horizon_years")

