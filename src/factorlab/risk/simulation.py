"""
A simulated equity market with a known factor structure.

Real returns never reveal the true covariance matrix, so a risk model cannot be
checked against it. :func:`simulate_factor_panel` builds a ``(date, ticker)``
panel whose returns follow

    r_t = B_{t-1} f_t + e_t

with exposures, factor covariance and specific volatilities that are returned
next to the panel. It is used by the tests and examples of
:class:`~factorlab.risk.factor_model.FactorRiskModel` and is useful for trying
any covariance estimator or optimizer where the right answer is known.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = ["simulate_factor_panel"]


def _uneven_groups(n_assets: int, n_groups: int, skew: float, rng: np.random.Generator) -> np.ndarray:
    """
    A group number per asset, group ``k`` holding a share of the assets proportional to
    ``(k + 1) ** -skew`` and at least two of them. Group 0 is the largest.
    """
    share = (1.0 + np.arange(n_groups)) ** -float(skew)
    size = np.maximum(np.floor(n_assets * share / share.sum()).astype(int), 2)
    k = 0
    while size.sum() != n_assets:                 # rounding: give to, or take from, the largest groups in turn
        step = 1 if size.sum() < n_assets else -1
        if step > 0 or size[k % n_groups] > 2:
            size[k % n_groups] += step
        k += 1
    return rng.permutation(np.repeat(np.arange(n_groups), size))


def _ar1(shocks: np.ndarray, a: float) -> np.ndarray:
    """Shocks (dates x series) with first-order autocorrelation ``a`` and the variance they had; untouched when ``a`` is 0."""
    if a == 0.0:
        return shocks
    out = shocks.copy()
    gain = np.sqrt(1.0 - a * a)
    for t in range(1, len(out)):
        out[t] = a * out[t - 1] + gain * shocks[t]
    return out


def simulate_factor_panel(
    n_dates: int = 750,
    n_assets: int = 200,
    n_industries: int = 6,
    n_styles: int = 3,
    seed: int = 0,
    market_vol: float = 0.010,
    industry_vol: float = 0.005,
    style_vol: float = 0.003,
    specific_vol: float = 0.020,
    style_persistence: float = 0.995,
    regime: Optional[Tuple[int, int, float]] = None,
    t_dof: Optional[float] = None,
    ic: float = 0.0,
    late_assets: int = 0,
    delisted_assets: int = 0,
    start: str = "2015-01-02",
    n_subindustries: int = 0,
    subindustry_vol: float = 0.004,
    n_countries: int = 0,
    country_vol: float = 0.004,
    group_skew: float = 1.0,
    market_garch: Optional[Sequence[float]] = None,
    factor_autocorr: float = 0.0,
    specific_autocorr: float = 0.0,
    style_structure: float = 0.0,
    specific_vol_style: float = 0.0,
    n_macro: int = 0,
    macro_vol: float = 0.004,
    macro_market_corr: float = 0.0,
    event_every: int = 0,
    event_multiple: float = 16.0,
    event_after: float = 2.0,
    event_spread: float = 0.0,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Simulate daily returns of ``n_assets`` stocks driven by a market factor, industries and styles,
    and optionally by finer industries inside each industry and by countries.

    Parameters
    ----------
    n_dates, n_assets, n_industries, n_styles : int
        Size of the panel and of the factor structure.
    seed : int
        Seed of the random generator.
    market_vol, industry_vol, style_vol : float
        Daily volatility of the market factor, of every industry factor and of
        every style factor. The market is correlated 0.3 with the first style;
        the second and third styles are correlated -0.4.
    specific_vol : float
        Typical daily specific volatility. Each stock gets its own level,
        higher for small capitalizations.
    style_persistence : float
        Daily autocorrelation of the style characteristics.
    regime : (start, length, multiple), optional
        Multiply all volatilities by ``multiple`` for ``length`` bars from bar
        ``start`` (a crisis).
    t_dof : float, optional
        Draw specific returns from a Student t with this many degrees of
        freedom (rescaled to unit variance) instead of a normal.
    ic : float
        Information coefficient of the ``signal`` column: its correlation with
        the next bar's standardized specific return. The expected specific
        return of the next bar is ``ic * specific_vol_i * signal``.
    late_assets, delisted_assets : int
        Number of stocks whose rows start late (listings) or stop early
        (delistings), to exercise short and ended histories.
    start : str
        First date; dates are business days.
    n_subindustries, subindustry_vol : int, float
        Number of finer industries and the daily volatility of their factors.
        Every industry is split into finer ones (``IND00.0``, ``IND00.1``,
        ...) of unequal size. A stock's return then has two industry parts:
        the factor of its industry and the factor of its finer industry, the
        return of the finer industry relative to its industry. A model with
        the ``industry`` column misses the second part; a model with the
        ``subindustry`` column estimates the sum of the two, with few stocks
        behind the thin ones. Needs ``n_industries >= 1`` and at least as
        many finer industries as industries.
    n_countries, country_vol : int, float
        Number of countries and the daily volatility of their factors. Every
        stock belongs to one country (``CTY00``, ...), drawn independently of
        its industry.
    group_skew : float
        How unequal the finer industries and the countries are: group ``k``
        gets a share of the stocks proportional to ``(k + 1) ** -group_skew``
        and at least two of them. 0 gives equal sizes; with 1, the tenth
        group has a tenth of the stocks of the first.
    market_garch : (alpha, beta) or (alpha, beta, gamma), optional
        Let the variance of the market factor follow a GARCH(1,1) process
        around ``market_vol ** 2``: the variance of the next bar is
        ``omega + (alpha + gamma * 1[f < 0]) * f ** 2 + beta * variance``,
        with ``f`` the market factor's return and ``gamma`` 0 unless given.
        The volatility of the market then moves apart from the volatility of
        the other factors. The shock that moves the market factor is scaled,
        and with it the part of the first style that is correlated with the
        market: the style keeps its sensitivity to the market factor, not its
        correlation with it. ``truth["market_variance"]`` has the path.
    factor_autocorr, specific_autocorr : float
        First-order autocorrelation of the factor returns and of the specific
        returns (both follow an AR(1) process with the same variance of one
        bar as without it). A return over ``h`` bars then has the variance
        ``h * v * (1 + 2 * sum((1 - l / h) * a ** l for l in 1..h-1))`` with
        ``v`` the variance of one bar and ``a`` the autocorrelation: more than
        ``h * v`` when ``a`` is positive (returns that trend), less when it is
        negative (returns that bounce, as with stale or noisy prices). It is
        what the Newey-West lags of ``FactorRiskModel`` are for. Default 0:
        returns are independent from one bar to the next.
    style_structure : float
        Share of the variance of every style characteristic, across stocks,
        that comes from the stock's industry and its size: each industry
        has its own typical value of each style, and each style rises or
        falls with capitalization. A stock whose characteristic is missing
        can then be given a better value than the average of all stocks
        (``FactorRiskModel(missing_exposures="fit")``). Default 0: the
        characteristics have nothing to do with industry or size.
    specific_vol_style : float
        How much the logarithm of a stock's specific volatility rises with
        its exposure to the first style: 0.3 makes a stock one standard
        deviation above the average 35% more volatile, as if the style were
        a measure of residual volatility. The specific volatility of a stock
        then moves with its exposure, and the variances of each date are
        scaled so that their mean stays what it was
        (``truth["specific_volatility"]`` has the path). It is what the
        structural specific risk model of ``FactorRiskModel`` reads when a
        stock has too short a history of its own. Default 0: a stock's
        specific volatility depends on its size and on chance only.
    n_macro, macro_vol, macro_market_corr : int, float, float
        Number of macroeconomic series that move the stocks, the standard
        deviation across stocks of the daily return one standard deviation
        of a series brings, and the correlation of every series with the
        market factor. Each stock has a fixed loading on each series, with
        a mean of zero across stocks, and the panel has no column that
        tells it: the series are in ``truth["macro_shocks"]`` (dates x
        series, unit variance), the loadings in ``truth["macro_loadings"]``
        (assets x series), and only the part of a series that is independent
        of the market moves the stocks. A regression of a stock's return on
        a series and the market
        (:func:`~factorlab.risk.characteristics.macro_sensitivities`)
        therefore estimates ``loading / sqrt(1 - macro_market_corr ** 2)``,
        and one without the market mixes the stock's beta into it. The
        common movement is one a model with the panel's industries and
        styles cannot see. Default 0: no such series.
    event_every : int
        Bars between two scheduled events of a stock, such as the release of
        its quarterly results (63). Every stock gets its own first event bar.
        On an event bar the stock's specific return is drawn with
        ``event_multiple`` times the variance of an ordinary bar, and on the
        bar after with ``event_after`` times. The panel then has the column
        ``bars_to_event``: the number of bars from the row's date to the
        stock's next event bar (1 on the bar before it), which is what the
        date of a scheduled release tells the day before. It is what
        ``FactorRiskModel(event_col=...)`` reads. Default 0: no events, and
        no such column.
    event_multiple, event_after : float
        Specific variance on the event bar and on the bar after it, as
        multiples of the variance of an ordinary bar.
    event_spread : float
        Standard deviation, across stocks, of the logarithm of a stock's own
        multiple on its event bars: the stocks then differ in how much their
        events move them, around the same mean ``event_multiple``
        (``truth["event_multiples"]``). Default 0: one multiple for all.

    Returns
    -------
    panel : pd.DataFrame
        Indexed by ``(date, ticker)`` with ``ret``, ``close``, ``mkt_cap``,
        ``industry``, ``subindustry`` and ``country`` when asked for, the raw
        characteristics ``style0``, ``style1``, ..., ``signal`` and, with
        ``event_every``, ``bars_to_event``.
    truth : dict
        ``factors`` (names: ``"market"``, the industries, the finer
        industries, the countries, the styles), ``factor_cov`` (covariance
        the factor returns are drawn from, before the constraints on the 0/1
        factors and the regime multiple), ``factor_returns``,
        ``specific_vol`` (per asset, calm regime), ``specific_returns``,
        ``specific_volatility`` (dates x assets: the volatility the specific
        return of each bar was drawn with, known the bar before),
        ``vol_scale`` (per date), ``market_variance`` (per date: the variance
        the market factor's return of that bar was drawn with, known the bar
        before), ``exposures`` (array dates x assets x
        factors; row ``t`` drives the returns of ``t + 1``), ``industry``,
        ``subindustry``, ``country`` (label per asset, ``None`` when absent),
        ``subindustry_parent`` (industry of each finer industry), ``ic``,
        ``macro_shocks`` and ``macro_loadings`` (``None`` without ``n_macro``),
        ``event_bars`` (dates x assets: True on a stock's event bars; all
        False without events) and ``event_multiples`` (per asset).

    Notes
    -----
    Style exposures are the characteristics standardized in each cross-section
    with a capitalization-weighted mean of zero and unit standard deviation,
    and the capitalization-weighted industry factor returns sum to zero each
    day, the conventions of ``FactorRiskModel``. So do the country factor
    returns, and the factor returns of the finer industries inside each
    industry: the true factor of a finer industry, as a model with the
    ``subindustry`` column estimates it, is the sum of its own column and the
    column of its industry in ``factor_returns``. Capitalizations compound
    with the returns.

    The finer industries and the countries are drawn from a random stream of
    their own: with the same seed, the market, industry and style factor
    returns, the specific returns and the characteristics are the same with
    and without them (the assignment of stocks to industries is not, once
    there are finer industries).

    ``market_garch`` draws no random numbers of its own, so the shocks are the
    same with and without it; the returns are not, and through the
    capitalizations neither is anything that depends on them. The same holds
    for ``factor_autocorr``, ``specific_autocorr`` and ``specific_vol_style``.
    ``style_structure`` draws from a stream of its own, which leaves the
    shocks as they are and changes the characteristics. The macroeconomic
    series draw from a stream of their own too: they add a term to the
    returns and leave every other shock as it is.
    ``event_every`` draws the first event bars and the multiples from a
    stream of its own and scales the specific returns of the bars of an
    event window: the shocks are the same with and without events.
    """
    T, N, J, Ks = int(n_dates), int(n_assets), int(n_industries), int(n_styles)
    S, C = int(n_subindustries), int(n_countries)
    if T < 3 or N < 3:
        raise ValueError("n_dates and n_assets must be >= 3.")
    if J < 0 or Ks < 0 or (J and N < 2 * J):
        raise ValueError("n_industries must be >= 0 with at least two assets per industry; n_styles must be >= 0.")
    if S < 0 or C < 0 or N < 2 * max(S, C):
        raise ValueError("n_subindustries and n_countries must be >= 0 with at least two assets each.")
    if S and (J < 1 or S < J):
        raise ValueError("n_subindustries needs n_industries >= 1 and at least one finer industry per industry.")
    if float(group_skew) < 0.0:
        raise ValueError("group_skew must be >= 0.")
    if not 0.0 <= float(ic) < 1.0:
        raise ValueError("ic must be in [0, 1).")
    if int(late_assets) + int(delisted_assets) > N // 2:
        raise ValueError("late_assets + delisted_assets must not exceed half of the assets.")
    f_ar, s_ar = float(factor_autocorr), float(specific_autocorr)
    if not (-1.0 < f_ar < 1.0 and -1.0 < s_ar < 1.0):
        raise ValueError("factor_autocorr and specific_autocorr must be between -1 and 1.")
    M, macro_corr = int(n_macro), float(macro_market_corr)
    if M < 0 or float(macro_vol) < 0.0:
        raise ValueError("n_macro and macro_vol must be >= 0.")
    if not -1.0 < macro_corr < 1.0:
        raise ValueError("macro_market_corr must be between -1 and 1.")
    structure, vol_slope = float(style_structure), float(specific_vol_style)
    if not 0.0 <= structure < 1.0:
        raise ValueError("style_structure must be in [0, 1).")
    if vol_slope != 0.0 and Ks < 1:
        raise ValueError("specific_vol_style needs n_styles >= 1.")
    every, ev_spread = int(event_every), float(event_spread)
    if every < 0 or (every and every < 3):
        raise ValueError("event_every must be 0 (no events) or at least 3 bars.")
    if not (float(event_multiple) > 0.0 and float(event_after) > 0.0) or ev_spread < 0.0:
        raise ValueError("event_multiple and event_after must be > 0 and event_spread >= 0.")
    garch: Optional[Tuple[float, float, float]] = None
    if market_garch is not None:
        values = [float(v) for v in market_garch]
        if len(values) not in (2, 3):
            raise ValueError("market_garch must be (alpha, beta) or (alpha, beta, gamma).")
        garch = (values[0], values[1], values[2] if len(values) == 3 else 0.0)
        if min(garch) < 0.0 or garch[0] + 0.5 * garch[2] + garch[1] >= 1.0:
            raise ValueError("market_garch needs alpha, beta, gamma >= 0 and alpha + gamma / 2 + beta < 1.")
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=T, name="date")
    assets = [f"A{i:04d}" for i in range(N)]
    ind_names = [f"IND{j:02d}" for j in range(J)]
    style_names = [f"style{k}" for k in range(Ks)]
    sub_parent = np.arange(S) % J if S else np.zeros(0, dtype=int)      # finer industry k belongs to industry k mod J
    sub_names = [f"{ind_names[sub_parent[k]]}.{k // J}" for k in range(S)]
    cty_names = [f"CTY{c:02d}" for c in range(C)]
    names = ["market"] + ind_names + sub_names + cty_names + style_names
    K, K0, X0 = len(names), 1 + J + Ks, 1 + J                           # X0: first of the S + C extra factors
    # everything the plain panel does not have comes from a second stream, so that the plain panel never changes
    extra = np.random.default_rng([int(seed), 1]) if (S or C) else None

    ind = rng.permutation(np.arange(N) % J) if J else np.zeros(N, dtype=int)
    sub_of = _uneven_groups(N, S, group_skew, extra) if S else np.zeros(N, dtype=int)
    if S:
        ind = sub_parent[sub_of]
    cty = _uneven_groups(N, C, group_skew, extra) if C else np.zeros(N, dtype=int)
    dummies = np.eye(J)[ind] if J else np.zeros((N, 0))
    sub_dummies = np.eye(S)[sub_of] if S else np.zeros((N, 0))
    cty_dummies = np.eye(C)[cty] if C else np.zeros((N, 0))
    cap0 = np.exp(rng.normal(9.0, 1.2, size=N))
    spec = float(specific_vol) * (cap0 / cap0.mean()) ** -0.15 * np.exp(rng.normal(0.0, 0.25, size=N))
    spec = np.clip(spec, 0.3 * float(specific_vol), 3.0 * float(specific_vol))

    vols = np.r_[float(market_vol), np.full(J, float(industry_vol)), np.full(Ks, float(style_vol))]
    corr = np.eye(K0)
    if Ks >= 1:
        corr[0, 1 + J] = corr[1 + J, 0] = 0.3
    if Ks >= 3:
        corr[1 + J + 1, 1 + J + 2] = corr[1 + J + 2, 1 + J + 1] = -0.4
    factor_cov = np.outer(vols, vols) * corr
    scale = np.ones(T)
    if regime is not None:
        r_start, r_len, r_mult = int(regime[0]), int(regime[1]), float(regime[2])
        scale[max(r_start, 0): max(r_start, 0) + max(r_len, 0)] = r_mult
    shocks = _ar1(rng.normal(size=(T, K0)), f_ar)
    chol = np.linalg.cholesky(factor_cov)
    f = (shocks @ chol.T) * scale[:, None]
    market_var = float(market_vol) ** 2 * scale ** 2
    if garch is not None:
        g_alpha, g_beta, g_gamma = garch
        level = float(market_vol) ** 2
        omega = level * (1.0 - g_alpha - 0.5 * g_gamma - g_beta)
        s = level
        for t in range(T):
            gain = np.sqrt(s / level)
            # the first shock moves the market factor and the part of the other factors correlated with it
            f[t] += (gain - 1.0) * scale[t] * shocks[t, 0] * chol[:, 0]
            market_var[t] = s * scale[t] ** 2
            move = gain * shocks[t, 0] * chol[0, 0]             # the market factor's return before the regime multiple
            s = omega + (g_alpha + g_gamma * (move < 0.0)) * move ** 2 + g_beta * s
    if extra is not None:
        # the factors of the finer industries and of the countries are independent of the others
        extra_vols = np.r_[np.full(S, float(subindustry_vol)), np.full(C, float(country_vol))]
        fx = _ar1(extra.normal(size=(T, S + C)), f_ar) * extra_vols[None, :] * scale[:, None]
        f = np.concatenate([f[:, :X0], fx, f[:, X0:]], axis=1)
        base = np.r_[np.arange(X0), np.arange(X0 + S + C, K)]
        full_cov = np.zeros((K, K))
        full_cov[np.ix_(base, base)] = factor_cov
        full_cov[np.arange(X0, X0 + S + C), np.arange(X0, X0 + S + C)] = extra_vols ** 2
        factor_cov = full_cov

    macro_names = [f"macro{m}" for m in range(M)]
    macro_move = np.zeros((T, N))
    macro_series = np.zeros((T, 0))
    macro_load = np.zeros((N, 0))
    if M:
        # a stream of its own: the series add a term to the returns and leave every other shock as it is
        macro_rng = np.random.default_rng([int(seed), 3])
        own_part = macro_rng.normal(size=(T, M))
        macro_load = macro_rng.normal(size=(N, M))
        macro_load = float(macro_vol) * (macro_load - macro_load.mean(axis=0)) / macro_load.std(axis=0)
        macro_series = macro_corr * shocks[:, [0]] + np.sqrt(1.0 - macro_corr ** 2) * own_part
        macro_move = (own_part @ macro_load.T) * scale[:, None]

    if t_dof is not None:
        if not float(t_dof) > 2.0:
            raise ValueError("t_dof must be > 2.")
        z = rng.standard_t(float(t_dof), size=(T, N)) * np.sqrt((float(t_dof) - 2.0) / float(t_dof))
    else:
        z = rng.normal(size=(T, N))
    z = _ar1(z, s_ar)
    eps = z * spec[None, :] * scale[:, None]
    event_bar = np.zeros((T, N), dtype=bool)
    event_gain: Optional[np.ndarray] = None
    own_multiple = np.full(N, float(event_multiple) if every else 1.0)
    countdown: Optional[np.ndarray] = None
    if every:
        happenings = np.random.default_rng([int(seed), 4])
        first = happenings.integers(1, every + 1, size=N)          # the first bar has no return
        if ev_spread > 0.0:
            own_multiple = float(event_multiple) * np.exp(ev_spread * happenings.normal(size=N) - 0.5 * ev_spread ** 2)
        bars = np.arange(T)[:, None]
        elapsed = bars - first[None, :]
        event_bar = (elapsed >= 0) & (elapsed % every == 0)
        event_gain = np.ones((T, N))
        event_gain[1:][event_bar[:-1]] = np.sqrt(float(event_after))
        event_gain = np.where(event_bar, np.sqrt(own_multiple)[None, :], event_gain)
        eps = eps * event_gain
        # bars to the next event bar, as the calendar tells at the close of each date
        countdown = np.where(elapsed < 0, -elapsed, every - elapsed % every).astype(float)

    phi = float(style_persistence)
    raw = np.zeros((T, N, Ks))
    x = rng.normal(size=(N, Ks))
    for t in range(T):
        x = phi * x + np.sqrt(max(1.0 - phi ** 2, 0.0)) * rng.normal(size=(N, Ks))
        raw[t] = x
    if structure > 0.0 and Ks:
        # a part of every characteristic that stays with the stock: the typical value of its industry and a tilt with size
        own = np.random.default_rng([int(seed), 2])
        size = np.log(cap0)
        fixed = own.choice([-1.0, 1.0], size=Ks)[None, :] * ((size - size.mean()) / size.std())[:, None]
        if J:
            fixed = (fixed + own.normal(size=(J, Ks))[ind]) / np.sqrt(2.0)
        raw = np.sqrt(1.0 - structure) * raw + np.sqrt(structure) * fixed[None, :, :]

    ret = np.full((T, N), np.nan)
    cap = np.zeros((T, N))
    cap[0] = cap0
    B = np.zeros((T, N, K))
    spec_path = np.full((T, N), np.nan)
    for t in range(T):
        if t > 0:
            if J:
                share = dummies.T @ cap[t - 1]
                f[t, 1:1 + J] -= float(f[t, 1:1 + J] @ share) / float(share.sum())
            if S:
                # inside each industry the cap-weighted factor returns of its finer industries sum to zero
                share = sub_dummies.T @ cap[t - 1]
                mean = np.bincount(sub_parent, weights=share * f[t, X0:X0 + S], minlength=J) / np.bincount(sub_parent, weights=share, minlength=J)
                f[t, X0:X0 + S] -= mean[sub_parent]
            if C:
                share = cty_dummies.T @ cap[t - 1]
                f[t, X0 + S:X0 + S + C] -= float(f[t, X0 + S:X0 + S + C] @ share) / float(share.sum())
            spec_path[t] = spec * scale[t]
            if event_gain is not None:
                spec_path[t] *= event_gain[t]
            if vol_slope != 0.0:
                tilt = np.exp(vol_slope * B[t - 1, :, K - Ks])
                tilt /= np.sqrt(np.mean(tilt ** 2))             # the average variance of the cross-section is kept
                eps[t] *= tilt
                spec_path[t] *= tilt
            ret[t] = B[t - 1] @ f[t] + eps[t]
            if M:
                ret[t] += macro_move[t]
            cap[t] = cap[t - 1] * (1.0 + ret[t])
        B[t, :, 0] = 1.0
        B[t, :, 1:1 + J] = dummies
        if S:
            B[t, :, X0:X0 + S] = sub_dummies
        if C:
            B[t, :, X0 + S:X0 + S + C] = cty_dummies
        if Ks:
            xs = raw[t]
            mean = (cap[t][:, None] * xs).sum(axis=0) / cap[t].sum()
            B[t, :, K - Ks:] = (xs - mean) / xs.std(axis=0)

    f[0], eps[0] = np.nan, np.nan   # the first bar has no return

    noise = rng.normal(size=(T, N))
    signal = noise.copy()
    signal[:-1] = float(ic) * z[1:] + np.sqrt(1.0 - float(ic) ** 2) * noise[:-1]
    close = 50.0 * np.cumprod(1.0 + np.where(np.isfinite(ret), ret, 0.0), axis=0)

    index = pd.MultiIndex.from_product([dates, assets], names=["date", "ticker"])
    columns: Dict[str, Any] = {
        "ret": ret.ravel(),
        "close": close.ravel(),
        "mkt_cap": cap.ravel(),
        "industry": np.tile(np.asarray(ind_names, dtype=object)[ind], T) if J else None,
        "subindustry": np.tile(np.asarray(sub_names, dtype=object)[sub_of], T) if S else None,
        "country": np.tile(np.asarray(cty_names, dtype=object)[cty], T) if C else None,
    }
    for k, name in enumerate(style_names):
        # raw characteristics on an arbitrary scale: the model has to standardize them
        columns[name] = (5.0 + 2.0 * (k + 1) * raw[:, :, k]).ravel()
    columns["signal"] = signal.ravel()
    if countdown is not None:
        columns["bars_to_event"] = countdown.ravel()
    panel = pd.DataFrame({k: v for k, v in columns.items() if v is not None}, index=index)

    alive = np.ones((T, N), dtype=bool)
    n_late, n_gone = int(late_assets), int(delisted_assets)
    if n_late:
        first = rng.integers(T // 4, max(T // 4 + 1, 3 * T // 4), size=n_late)
        for a, t0 in zip(range(N - n_late, N), first):
            alive[:t0, a] = False
    if n_gone:
        last = rng.integers(T // 4, max(T // 4 + 1, 3 * T // 4), size=n_gone)
        for a, t1 in zip(range(N - n_late - n_gone, N - n_late), last):
            alive[t1:, a] = False
    if n_late or n_gone:
        panel = panel[alive.ravel()]

    truth = {
        "factors": names,
        "factor_cov": pd.DataFrame(factor_cov, index=names, columns=names),
        "factor_returns": pd.DataFrame(f, index=dates, columns=names),
        "specific_vol": pd.Series(spec, index=assets, name="specific_vol"),
        "specific_returns": pd.DataFrame(eps, index=dates, columns=assets),
        "specific_volatility": pd.DataFrame(spec_path, index=dates, columns=assets),
        "vol_scale": pd.Series(scale, index=dates, name="vol_scale"),
        "market_variance": pd.Series(market_var, index=dates, name="market_variance"),
        "exposures": B,
        "industry": pd.Series(np.asarray(ind_names, dtype=object)[ind], index=assets, name="industry") if J else None,
        "subindustry": pd.Series(np.asarray(sub_names, dtype=object)[sub_of], index=assets, name="subindustry") if S else None,
        "country": pd.Series(np.asarray(cty_names, dtype=object)[cty], index=assets, name="country") if C else None,
        "subindustry_parent": pd.Series(np.asarray(ind_names, dtype=object)[sub_parent], index=sub_names, name="industry") if S else None,
        "ic": float(ic),
        "macro_shocks": pd.DataFrame(macro_series, index=dates, columns=macro_names) if M else None,
        "macro_loadings": pd.DataFrame(macro_load, index=assets, columns=macro_names) if M else None,
        "event_bars": pd.DataFrame(event_bar, index=dates, columns=assets),
        "event_multiples": pd.Series(own_multiple, index=assets, name="event_multiple"),
    }
    return panel, truth
