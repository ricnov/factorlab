"""
Style characteristics for a fundamental factor risk model.

:class:`~factorlab.risk.factor_model.FactorRiskModel` takes its style factors
as columns of raw characteristics and standardizes them itself.
:func:`style_characteristics` builds them from the columns of the equity data
layer. The first eight need prices, volume, the capitalization, book equity
and net income:

==================== =========================================================
``size``             log of the market capitalization
``beta``             slope of the stock's daily return on the market return
                     over ``beta_window`` bars
``residual_volatility`` standard deviation of the residuals of that regression
``momentum``         log return from ``momentum_window`` to ``momentum_skip``
                     bars ago (12 months skipping the last one)
``reversal``         log return over the last ``reversal_window`` bars
``liquidity``        log of the annualized turnover: mean dollar volume over
                     ``liquidity_window`` bars over the capitalization
``book_to_price``    book equity over the capitalization
``earnings_yield``   trailing net income over the capitalization
==================== =========================================================

Five more complete the style set of the Barra US equity model:

==================== =========================================================
``nonlinear_size``   cube of the standardized size, less the part a
                     regression on size explains: what is left separates mid
                     caps from the largest and the smallest names
``nonlinear_beta``   the same construction on beta
``leverage``         liabilities over liabilities plus capitalization (market
                     leverage) and liabilities over total assets (book
                     leverage), each standardized, then averaged with the
                     weights of :data:`STYLE_DESCRIPTORS`
``growth``           trend of trailing sales and of trailing earnings over
                     ``growth_years`` annual points, each divided by the mean
                     absolute level, standardized and averaged
``dividend_yield``   cash dividends of the last year per share over the price
==================== =========================================================

Two more are carried by later commercial models and passed the same tests:

==================== =========================================================
``long_term_reversal`` log return from ``long_term_window`` to
                     ``long_term_skip`` bars ago (five years skipping the
                     last one)
``profitability``    trailing net income over total assets and trailing sales
                     over total assets, each standardized, then averaged
==================== =========================================================

The first thirteen are the style set of commercial equity risk models
(Menchero, Orr & Wang 2011, "The Barra US Equity Model (USE4)") plus
short-term reversal, within what free data give: there is no analyst
forecast, and the descriptors of leverage and growth are the ones that
explained most on the S&P 500 (see the notes of
:func:`style_characteristics`). Every value on a row uses data up to the close
of that row's date only, so the frame can be joined to the panel and given to
the risk model with its default ``exposure_lag=1``.

:func:`standardize_exposures` and :func:`orthogonalize_exposures` are the two
cross-sectional steps the composite and non-linear styles are built with; use
them to assemble a style of your own from several descriptors.

The work is done on dense ``dates x assets`` arrays, with no loop over assets.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.risk.factor_model import _standardize

__all__ = [
    "STYLE_CHARACTERISTICS",
    "CORE_STYLES",
    "STYLE_DESCRIPTORS",
    "style_characteristics",
    "standardize_exposures",
    "orthogonalize_exposures",
]

#: The first eight characteristics, each built from one descriptor (the whole set before the wider one).
CORE_STYLES: Tuple[str, ...] = (
    "size",
    "beta",
    "residual_volatility",
    "momentum",
    "reversal",
    "liquidity",
    "book_to_price",
    "earnings_yield",
)

#: Characteristics :func:`style_characteristics` can build, in the order they are returned.
STYLE_CHARACTERISTICS: Tuple[str, ...] = CORE_STYLES + (
    "nonlinear_size",
    "nonlinear_beta",
    "leverage",
    "growth",
    "dividend_yield",
    "long_term_reversal",
    "profitability",
)

#: Descriptors of the composite styles and their weights. A stock that lacks some of the
#: descriptors is given the weighted mean of those it has.
STYLE_DESCRIPTORS: Dict[str, Dict[str, float]] = {
    "leverage": {"market_leverage": 0.5, "book_leverage": 0.5},
    "growth": {"sales_growth": 0.5, "earnings_growth": 0.5},
    "profitability": {"return_on_assets": 0.5, "asset_turnover": 0.5},
}

_NEEDS_RETURNS = {"beta", "residual_volatility", "momentum", "reversal", "nonlinear_beta", "long_term_reversal"}
_CLIP = 3.0                 # winsorization of the descriptors, as FactorRiskModel's default exposure_clip
_DIVIDEND_COVERAGE = 0.95   # a dividend yield needs rows on this share of its year: fewer would miss payments


class _Grid:
    """Positions of the ``(date, asset)`` rows of an index on a dense ``dates x assets`` grid."""

    def __init__(self, index: pd.MultiIndex) -> None:
        lvl_dates, lvl_assets = index.get_level_values(0), index.get_level_values(1)
        self.dates = pd.Index(lvl_dates.unique()).sort_values()
        self.assets = pd.Index(lvl_assets.unique()).sort_values()
        self.di, self.ai = self.dates.get_indexer(lvl_dates), self.assets.get_indexer(lvl_assets)
        self.shape = (len(self.dates), len(self.assets))

    def wide(self, values: pd.Series) -> np.ndarray:
        out = np.full(self.shape, np.nan)
        out[self.di, self.ai] = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        return out

    def flag(self, values: Optional[pd.Series]) -> np.ndarray:
        """Boolean grid: the rows of the index when ``values`` is None, else the rows flagged True."""
        out = np.zeros(self.shape, dtype=bool)
        if values is None:
            out[self.di, self.ai] = True
        else:
            out[self.di, self.ai] = values.where(values.notna(), False).astype(bool).to_numpy()
        return out


def _shifted(x: np.ndarray, lag: int) -> np.ndarray:
    """``x`` shifted down by ``lag`` rows, the first rows filled with NaN."""
    if lag <= 0:
        return x
    out = np.full_like(x, np.nan)
    if lag < len(x):
        out[lag:] = x[:-lag]
    return out


def _residual(y: np.ndarray, xs: Sequence[np.ndarray], w: np.ndarray) -> np.ndarray:
    """
    Residual of the weighted regression of ``y`` on a constant and ``xs``, date by date.

    Rows with a positive weight estimate the regression; every row with a value of ``y`` and of
    each regressor gets a residual. A date with too few estimation rows gives NaN.
    """
    seen = np.isfinite(y)
    for x in xs:
        seen &= np.isfinite(x)
    fit = seen & np.isfinite(w) & (w > 0.0)
    wf = np.where(fit, w, 0.0)
    total = wf.sum(axis=1, keepdims=True)
    wf = wf / np.where(total > 0.0, total, 1.0)
    design = np.stack([np.ones_like(y)] + [np.where(seen, x, 0.0) for x in xs], axis=-1)
    target = np.where(seen, y, 0.0)
    gram = np.einsum("tn,tni,tnj->tij", wf, design, design)
    moment = np.einsum("tn,tni,tn->ti", wf, design, target)
    coef = np.einsum("tij,tj->ti", np.linalg.pinv(gram, hermitian=True), moment)
    resid = target - np.einsum("tni,ti->tn", design, coef)
    enough = fit.sum(axis=1) >= design.shape[-1] + 1
    return np.where(seen & enough[:, None], resid, np.nan)


def _regression_weights(univ: np.ndarray, cap: Optional[np.ndarray]) -> np.ndarray:
    """Square root of the capitalization inside the estimation universe (equal weights without one), else 0."""
    if cap is None:
        return univ.astype(float)
    return np.where(univ & np.isfinite(cap) & (cap > 0.0), np.sqrt(np.where(cap > 0.0, cap, 1.0)), 0.0)


def _nonlinear(x: np.ndarray, univ: np.ndarray, cap: Optional[np.ndarray]) -> np.ndarray:
    """Cube of the standardized ``x``, orthogonal to ``x`` in the metric of the regression weights."""
    z, _ = _standardize(x, univ, cap, _CLIP)
    return _residual(z ** 3, [z], _regression_weights(univ, cap))


def _composite(parts: Sequence[Tuple[np.ndarray, float]], univ: np.ndarray, cap: Optional[np.ndarray]) -> np.ndarray:
    """Weighted mean of standardized descriptors over the descriptors each row has."""
    total = np.zeros(univ.shape)
    weight = np.zeros(univ.shape)
    for values, w in parts:
        if w <= 0.0:
            continue
        z, _ = _standardize(values, univ, cap, _CLIP)
        ok = np.isfinite(z)
        total += np.where(ok, w * z, 0.0)
        weight += np.where(ok, w, 0.0)
    return np.where(weight > 0.0, total / np.where(weight > 0.0, weight, 1.0), np.nan)


def _trend(x: np.ndarray, points: int, step: int, min_points: int) -> np.ndarray:
    """
    Slope of ``x`` over its values ``0, step, 2 * step, ...`` rows back, per step, over their mean absolute value.

    The newest value must exist, with at least ``min_points`` of the ``points`` values.
    """
    stack = np.stack([_shifted(x, k * step) for k in range(points)])
    ok = np.isfinite(stack)
    n = ok.sum(axis=0)
    n_safe = np.where(n > 0, n, 1)
    when = -np.arange(points, dtype=float)[:, None, None] * ok
    values = np.where(ok, stack, 0.0)
    when_mean, value_mean = when.sum(axis=0) / n_safe, values.sum(axis=0) / n_safe
    dev = np.where(ok, when - when_mean, 0.0)
    sxx = (dev * dev).sum(axis=0)
    sxy = (dev * (values - value_mean)).sum(axis=0)
    level = np.abs(values).sum(axis=0) / n_safe
    good = ok[0] & (n >= min_points) & (sxx > 0.0) & (level > 0.0)
    return np.where(good, sxy / np.where(good, sxx * level, 1.0), np.nan)


def _as_series(values: Optional[pd.Series], index: pd.MultiIndex, name: str) -> Optional[pd.Series]:
    if values is None:
        return None
    if not isinstance(values, pd.Series):
        raise TypeError(f"{name} must be a Series indexed like the values.")
    return values if values.index is index else values.reindex(index)


def _check_long(values: Union[pd.Series, pd.DataFrame], name: str) -> None:
    if not isinstance(values, (pd.Series, pd.DataFrame)) or not isinstance(values.index, pd.MultiIndex) or values.index.nlevels != 2:
        raise TypeError(f"{name} must be a Series or DataFrame indexed by (date, asset).")
    if values.index.has_duplicates:
        raise ValueError(f"{name} has duplicate (date, asset) rows.")


def standardize_exposures(
    values: Union[pd.Series, pd.DataFrame],
    universe: Optional[pd.Series] = None,
    cap: Optional[pd.Series] = None,
    clip: Optional[float] = 3.0,
) -> Union[pd.Series, pd.DataFrame]:
    """
    Winsorize and standardize characteristics date by date, as :class:`FactorRiskModel` does.

    Values beyond five scaled median absolute deviations of the median are
    pulled in first. The mean taken out is weighted by ``cap`` and the
    standard deviation is equally weighted, both over the estimation
    universe, so that a capitalization-weighted portfolio of the universe has
    no exposure. Values are then cut at ``clip`` standard deviations and
    standardized once more.

    Parameters
    ----------
    values : pd.Series or pd.DataFrame
        Indexed by ``(date, asset)``; each column is treated on its own.
    universe : pd.Series of bool, optional
        Rows that set the mean and the standard deviation. Default: all rows.
    cap : pd.Series, optional
        Capitalization for the mean. Default: an equally weighted mean.
    clip : float, optional
        Bound in standard deviations; None switches the winsorization off.

    Returns
    -------
    Same type and index as ``values``; missing values stay missing.
    """
    _check_long(values, "values")
    grid = _Grid(values.index)
    univ = grid.flag(_as_series(universe, values.index, "universe"))
    cap_series = _as_series(cap, values.index, "cap")
    cap_wide = None
    if cap_series is not None:
        cap_wide = grid.wide(cap_series)
        cap_wide = np.where(np.isfinite(cap_wide) & (cap_wide > 0.0), cap_wide, np.nan)
    if isinstance(values, pd.Series):
        z, _ = _standardize(grid.wide(values), univ, cap_wide, clip)
        return pd.Series(z[grid.di, grid.ai], index=values.index, name=values.name)
    out = {col: _standardize(grid.wide(values[col]), univ, cap_wide, clip)[0][grid.di, grid.ai] for col in values.columns}
    return pd.DataFrame(out, index=values.index, columns=values.columns)


def orthogonalize_exposures(
    values: pd.Series,
    against: Union[pd.Series, pd.DataFrame],
    universe: Optional[pd.Series] = None,
    weights: Optional[pd.Series] = None,
) -> pd.Series:
    """
    Part of a characteristic that other characteristics do not explain, date by date.

    Each date's values are regressed on a constant and ``against`` over the
    estimation universe, with ``weights``; the residual is returned for every
    row that has all the inputs. A commercial model builds its non-linear size
    this way (the cube of size against size) and takes beta out of its
    residual volatility.

    Parameters
    ----------
    values : pd.Series
        Indexed by ``(date, asset)``.
    against : pd.Series or pd.DataFrame
        One or more characteristics on the same index.
    universe : pd.Series of bool, optional
        Rows that estimate the regression. Default: all rows.
    weights : pd.Series, optional
        Regression weights; pass the square root of the capitalization to
        match the default regression of :class:`FactorRiskModel`. Default:
        equal weights.

    Returns
    -------
    pd.Series
        Residuals, indexed like ``values``. The risk model standardizes them
        again when they are used as a style factor.
    """
    _check_long(values, "values")
    if not isinstance(values, pd.Series):
        raise TypeError("values must be a Series; orthogonalize one characteristic at a time.")
    if not isinstance(against, (pd.Series, pd.DataFrame)):
        raise TypeError("against must be a Series or a DataFrame indexed like values.")
    frame = against.to_frame() if isinstance(against, pd.Series) else against
    if frame.shape[1] == 0:
        raise ValueError("against has no column.")
    if frame.index is not values.index:
        frame = frame.reindex(values.index)
    grid = _Grid(values.index)
    univ = grid.flag(_as_series(universe, values.index, "universe"))
    if weights is None:
        w = univ.astype(float)
    else:
        w = grid.wide(_as_series(weights, values.index, "weights"))
        w = np.where(univ & np.isfinite(w) & (w > 0.0), w, 0.0)
    resid = _residual(grid.wide(values), [grid.wide(frame[col]) for col in frame.columns], w)
    return pd.Series(resid[grid.di, grid.ai], index=values.index, name=values.name)


def _window_sum(x: np.ndarray, window: int) -> np.ndarray:
    """Sum of the last ``window`` rows (fewer at the start), for an array without NaN."""
    total = np.cumsum(x, axis=0)
    out = total.copy()
    if window < len(x):
        out[window:] = total[window:] - total[:-window]
    return out


def _lagged(x: np.ndarray, lag: int) -> np.ndarray:
    """``x`` shifted down by ``lag`` rows, the first rows filled with zeros."""
    if lag <= 0:
        return x
    out = np.zeros_like(x)
    if lag < len(x):
        out[lag:] = x[:-lag]
    return out


def style_characteristics(
    panel: pd.DataFrame,
    styles: Optional[Sequence[str]] = None,
    price_col: str = "close",
    return_col: Optional[str] = None,
    cap_col: str = "mkt_cap",
    dollar_volume_col: str = "dollar_volume",
    book_col: str = "book_equity",
    earnings_col: str = "net_income",
    universe_col: Optional[str] = None,
    market_return: Optional[pd.Series] = None,
    beta_window: int = 252,
    momentum_window: int = 252,
    momentum_skip: int = 21,
    reversal_window: int = 21,
    liquidity_window: int = 63,
    min_coverage: float = 0.5,
    ann_factor: int = 252,
    assets_col: str = "total_assets",
    sales_col: str = "revenue",
    dividend_col: str = "dividends",
    raw_price_col: str = "close_unadj",
    split_factor_col: str = "split_factor",
    growth_years: int = 5,
    dividend_smooth: int = 21,
    long_term_window: int = 1260,
    long_term_skip: int = 252,
    descriptor_weights: Optional[Mapping[str, Mapping[str, float]]] = None,
    descriptors: bool = False,
) -> pd.DataFrame:
    """
    Raw style characteristics of every ``(date, asset)`` row of a panel.

    Parameters
    ----------
    panel : pd.DataFrame
        Indexed by ``(date, asset)``. The equity data layer's panel
        (:func:`~factorlab.data.sources.load_us_equity_panel`) has every
        column used here.
    styles : sequence of str, optional
        Names from :data:`STYLE_CHARACTERISTICS`. Default: every
        characteristic whose input columns are in the panel
        (:data:`CORE_STYLES` asks for the first eight only). Asking by name
        for one whose inputs are missing raises.
    price_col : str
        Total-return price (adjusted for splits and dividends). Returns are
        ``price[t] / price[t - 1] - 1`` between consecutive dates of the
        panel; a date on which an asset has no row gives no return.
    return_col : str, optional
        Column of simple returns to use instead of ``price_col``.
    cap_col, dollar_volume_col, book_col, earnings_col : str
        Market capitalization, daily traded value, book equity and trailing
        net income, the last two as known on the row's date (point in time).
    universe_col : str, optional
        Boolean column of the estimation universe (for example
        ``in_universe``): the market return is computed on these rows, and
        they set the means, standard deviations and regressions of the
        non-linear and composite styles. Default: every row.
    market_return : pd.Series, optional
        Market return by date for ``beta`` and ``residual_volatility``.
        Default: the return of the universe weighted by the capitalization of
        the day before, or equally weighted when ``cap_col`` is absent.
    beta_window, momentum_window, momentum_skip, reversal_window, liquidity_window : int
        Window lengths in bars.
    min_coverage : float
        Share of a window's bars an asset needs for a value; below it the
        characteristic is NaN (the risk model then gives the neutral
        exposure). For ``growth`` it is the share of the annual points; the
        dividend yield always needs a full year (see ``dividend_col``).
    ann_factor : int
        Bars per year: annualizes turnover, spaces the annual points of
        ``growth`` and is the window of the dividend yield.
    assets_col : str
        Total assets, point in time: with ``book_col`` it gives the
        liabilities of ``leverage``, and it is the denominator of
        ``profitability``.
    sales_col : str
        Trailing sales, point in time, for ``growth`` and ``profitability``
        (each with ``earnings_col``; one of the two columns is enough).
    dividend_col, raw_price_col, split_factor_col : str
        Cash dividend per share on its ex-date (0 or NaN on other days), the
        price as traded, and the product of the split ratios after each date,
        as the data layer writes them: the dividend is restated for later
        splits and ``raw_price / split_factor`` is the price on the same
        basis. Without a ``split_factor`` column the two are taken to be on
        one basis already. A stock needs rows on 95% of the last year for a
        dividend yield.
    growth_years : int
        Number of annual points of the growth trend (at least 3).
    dividend_smooth : int
        The dividends of the last year are averaged over this many bars, so
        that a payment a few days early or late does not count twice or drop
        out. 1 switches the averaging off.
    long_term_window, long_term_skip : int
        ``long_term_reversal`` is the log return from ``long_term_window`` to
        ``long_term_skip`` bars ago; with ``min_coverage`` 0.5 a stock has a
        value after three years of prices.
    descriptor_weights : mapping, optional
        Weights that replace those of :data:`STYLE_DESCRIPTORS`, for example
        ``{"growth": {"sales_growth": 1.0, "earnings_growth": 0.0}}``.
    descriptors : bool
        Also return the raw descriptors of the composite styles asked for
        (``market_leverage``, ``book_leverage``, ``sales_growth``,
        ``earnings_growth``, ``return_on_assets``, ``asset_turnover``), after
        the styles.

    Returns
    -------
    pd.DataFrame
        One column per characteristic, same index as ``panel``.
        ``attrs["market_return"]`` is not set, to keep the frame light; pass
        your own ``market_return`` when you need to control it.

    Notes
    -----
    ``nonlinear_size`` and ``nonlinear_beta`` standardize size and beta as the
    risk model does, cube them and keep the residual of a regression of the
    cube on the standardized value, weighted by the square root of the
    capitalization. With the mean weighted by capitalization most stocks sit
    below it, and the residual is positive for mid caps and negative for the
    largest and the smallest names. The risk model winsorizes the residual
    again, so its own exposures are close to orthogonal to size and beta, not
    exactly.

    Leverage is measured on all liabilities, total assets less book equity,
    and not on long-term debt as in commercial models: over liabilities plus
    capitalization, and over total assets. A negative book equity then reads
    as a book leverage above one. The debt reported in free filings is
    missing for one company in eight, and on the S&P 500 from 2016 to 2026 a
    leverage factor built on it was significant on 17% of the days with 12
    sectors or with finer industries; this one on 32% and 25%.

    The growth of sales, and of earnings, is the least-squares slope through
    the trailing figure today and ``1, 2, ...`` years of bars ago, divided by
    the mean of their absolute values: dividing by the plain mean, as is
    usual, turns the sign of the growth of a company whose earnings average
    out negative. The totals are used, not the figures per share, which
    explained slightly less on the same data and need a share count restated
    for splits.

    ``long_term_reversal`` is, like ``reversal``, the past return itself:
    long-term winners have the high value, and the reversal is a negative
    factor return. The window is that of the long-term reversal factor of
    Fama and French, months 13 to 60 before the date.

    ``profitability`` uses the two measures the free filings data cover for
    almost every company, return on assets and asset turnover. Gross profit,
    which commercial models add, is usable there for two S&P 500 companies
    in five.

    Examples
    --------
    >>> styles = style_characteristics(panel, universe_col="in_universe")        # doctest: +SKIP
    >>> panel = panel.join(styles)                                               # doctest: +SKIP
    >>> model = FactorRiskModel(style_factors=list(styles.columns), industry_col="industry",
    ...                         weight_col="mkt_cap", universe_col="in_universe").fit(panel)   # doctest: +SKIP
    """
    if not isinstance(panel, pd.DataFrame) or not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
        raise TypeError("panel must be a DataFrame indexed by (date, asset).")
    if panel.index.has_duplicates:
        raise ValueError("panel has duplicate (date, asset) rows.")
    if not 0.0 < float(min_coverage) <= 1.0:
        raise ValueError("min_coverage must be in (0, 1].")
    windows = {"beta_window": beta_window, "momentum_window": momentum_window, "reversal_window": reversal_window,
               "liquidity_window": liquidity_window}
    for name, value in windows.items():
        if int(value) < 2:
            raise ValueError(f"{name} must be >= 2.")
    if not 0 <= int(momentum_skip) < int(momentum_window):
        raise ValueError("momentum_skip must be >= 0 and below momentum_window.")
    if not 0 <= int(long_term_skip) < int(long_term_window):
        raise ValueError("long_term_skip must be >= 0 and below long_term_window.")
    if int(growth_years) < 3:
        raise ValueError("growth_years must be >= 3.")
    if int(dividend_smooth) < 1:
        raise ValueError("dividend_smooth must be >= 1.")
    if int(ann_factor) < 2:
        raise ValueError("ann_factor must be >= 2.")
    if universe_col is not None and universe_col not in panel.columns:
        raise ValueError(f"panel has no '{universe_col}' column.")

    weights_of: Dict[str, Dict[str, float]] = {style: dict(parts) for style, parts in STYLE_DESCRIPTORS.items()}
    for style, parts in (descriptor_weights or {}).items():
        if style not in weights_of:
            raise ValueError(f"'{style}' is not a composite style. Composite styles: {sorted(weights_of)}.")
        unknown = [name for name in parts if name not in weights_of[style]]
        if unknown:
            raise ValueError(f"Unknown descriptor(s) {unknown} of '{style}'. Descriptors: {list(weights_of[style])}.")
        weights_of[style].update({name: float(value) for name, value in parts.items()})
        values = np.array(list(weights_of[style].values()))
        if not np.all(np.isfinite(values)) or np.any(values < 0.0) or values.sum() <= 0.0:
            raise ValueError(f"The descriptor weights of '{style}' must be non-negative with a positive sum.")

    has_returns = (return_col in panel.columns) if return_col is not None else (price_col in panel.columns)
    if return_col is not None and return_col not in panel.columns:
        raise ValueError(f"panel has no '{return_col}' column.")
    has = panel.columns.__contains__
    # columns a style cannot do without, and groups of columns of which it needs at least one
    needs: Dict[str, List[str]] = {
        "size": [cap_col],
        "liquidity": [cap_col, dollar_volume_col],
        "book_to_price": [cap_col, book_col],
        "earnings_yield": [cap_col, earnings_col],
        "nonlinear_size": [cap_col],
        "leverage": [assets_col, book_col],
        "growth": [],
        "dividend_yield": [dividend_col, raw_price_col],
        "profitability": [assets_col],
    }
    one_of: Dict[str, List[str]] = {"growth": [sales_col, earnings_col], "profitability": [earnings_col, sales_col]}

    def available(style: str) -> bool:
        if style in _NEEDS_RETURNS:
            return has_returns
        return all(has(c) for c in needs[style]) and (style not in one_of or any(has(c) for c in one_of[style]))

    if styles is None:
        chosen = [s for s in STYLE_CHARACTERISTICS if available(s)]
        if not chosen:
            raise ValueError("panel has none of the columns the style characteristics are built from.")
    else:
        chosen = [str(s) for s in styles]
        unknown = [s for s in chosen if s not in STYLE_CHARACTERISTICS]
        if unknown:
            raise ValueError(f"Unknown style(s) {unknown}. Available: {list(STYLE_CHARACTERISTICS)}.")
        if len(set(chosen)) != len(chosen):
            raise ValueError("styles contains duplicates.")
        for style in chosen:
            if available(style):
                continue
            if style in _NEEDS_RETURNS:
                raise ValueError(f"'{style}' needs column(s) {[price_col if return_col is None else return_col]}, missing from the panel.")
            lacking = [c for c in needs[style] if not has(c)]
            if lacking:
                raise ValueError(f"'{style}' needs column(s) {needs[style]}, missing from the panel.")
            raise ValueError(f"'{style}' needs at least one of the columns {one_of[style]}, missing from the panel.")

    grid = _Grid(panel.index)
    dates, di, ai = grid.dates, grid.di, grid.ai
    T, N = grid.shape

    def wide(column: str) -> np.ndarray:
        return grid.wide(panel[column])

    def positive(column: str) -> np.ndarray:
        values = wide(column)
        return np.where(np.isfinite(values) & (values > 0.0), values, np.nan)

    cap = positive(cap_col) if cap_col in panel.columns else None
    present = grid.flag(None)
    univ = grid.flag(panel[universe_col]) if universe_col is not None else present
    year = int(ann_factor)
    result: Dict[str, np.ndarray] = {}
    extra: Dict[str, np.ndarray] = {}

    with np.errstate(divide="ignore", invalid="ignore"):
        if _NEEDS_RETURNS & set(chosen):
            if return_col is not None:
                ret = wide(return_col)
            else:
                px = positive(price_col)
                ret = np.full((T, N), np.nan)
                ret[1:] = px[1:] / px[:-1] - 1.0
            ret = np.where(np.isfinite(ret) & (ret > -1.0), ret, np.nan)
            seen = np.isfinite(ret)
            seen_f = seen.astype(float)
            log_ret = np.where(seen, np.log1p(np.where(seen, ret, 0.0)), 0.0)

            def window_log_return(window: int, skip: int) -> np.ndarray:
                """Sum of log returns over bars ``t - window + 1 .. t - skip``."""
                length = window - skip
                total = _lagged(_window_sum(log_ret, length), skip)
                count = _lagged(_window_sum(seen_f, length), skip)
                return np.where(count >= max(1.0, min_coverage * length), total, np.nan)

            if "momentum" in chosen:
                result["momentum"] = window_log_return(int(momentum_window), int(momentum_skip))
            if "reversal" in chosen:
                result["reversal"] = window_log_return(int(reversal_window), 0)
            if "long_term_reversal" in chosen:
                result["long_term_reversal"] = window_log_return(int(long_term_window), int(long_term_skip))

            if {"beta", "residual_volatility", "nonlinear_beta"} & set(chosen):
                if market_return is not None:
                    mkt = pd.Series(market_return).astype(float)
                    mkt.index = pd.DatetimeIndex(mkt.index) if not isinstance(mkt.index, pd.DatetimeIndex) else mkt.index
                    mkt = mkt[~mkt.index.duplicated(keep="last")].reindex(dates).to_numpy(dtype=float)
                else:
                    member = seen.copy()
                    if universe_col is not None:
                        member &= univ
                    if cap is not None:
                        weight = np.zeros((T, N))
                        weight[1:] = np.where(np.isfinite(cap[:-1]), cap[:-1], 0.0)
                        weight = np.where(member, weight, 0.0)
                        # a date on which no member has a capitalization falls back to equal weights
                        weight = np.where(weight.sum(axis=1, keepdims=True) > 0.0, weight, member.astype(float))
                    else:
                        weight = member.astype(float)
                    total_w = weight.sum(axis=1)
                    mkt = (weight * np.where(seen, ret, 0.0)).sum(axis=1) / np.where(total_w > 0.0, total_w, np.nan)
                # a bar counts for an asset only when both its return and the market return exist
                both = seen & np.isfinite(mkt)[:, None]
                both_f = both.astype(float)
                x = np.where(np.isfinite(mkt), mkt, 0.0)[:, None] * both_f
                y = np.where(both, ret, 0.0)
                w = int(beta_window)
                n = _window_sum(both_f, w)
                ok = n >= max(3.0, min_coverage * w)
                n_safe = np.where(n > 0.0, n, 1.0)
                mean_x, mean_y = _window_sum(x, w) / n_safe, _window_sum(y, w) / n_safe
                var_x = _window_sum(x * x, w) / n_safe - mean_x ** 2
                var_y = _window_sum(y * y, w) / n_safe - mean_y ** 2
                cov_xy = _window_sum(x * y, w) / n_safe - mean_x * mean_y
                ok &= var_x > 1e-14
                beta = np.where(ok, cov_xy / np.where(ok, var_x, 1.0), np.nan)
                if "beta" in chosen:
                    result["beta"] = beta
                if "residual_volatility" in chosen:
                    resid_var = np.maximum(var_y - beta ** 2 * var_x, 0.0)
                    result["residual_volatility"] = np.where(ok, np.sqrt(resid_var), np.nan)
                if "nonlinear_beta" in chosen:
                    result["nonlinear_beta"] = _nonlinear(beta, univ, cap)

        if "size" in chosen:
            result["size"] = np.log(cap)
        if "nonlinear_size" in chosen:
            result["nonlinear_size"] = _nonlinear(np.log(cap), univ, cap)
        if "liquidity" in chosen:
            volume = wide(dollar_volume_col)
            traded = np.isfinite(volume) & (volume >= 0.0)
            w = int(liquidity_window)
            count = _window_sum(traded.astype(float), w)
            mean_volume = _window_sum(np.where(traded, volume, 0.0), w) / np.where(count > 0.0, count, 1.0)
            turnover = float(ann_factor) * mean_volume / cap
            good = (count >= max(1.0, min_coverage * w)) & np.isfinite(turnover) & (turnover > 0.0)
            result["liquidity"] = np.where(good, np.log(np.where(good, turnover, 1.0)), np.nan)
        if "book_to_price" in chosen:
            result["book_to_price"] = wide(book_col) / cap
        if "earnings_yield" in chosen:
            result["earnings_yield"] = wide(earnings_col) / cap

        if "leverage" in chosen:
            assets = positive(assets_col)
            liabilities = assets - wide(book_col)
            liabilities = np.where(liabilities >= 0.0, liabilities, np.nan)
            parts: Dict[str, np.ndarray] = {}
            if cap is not None:
                parts["market_leverage"] = liabilities / (liabilities + cap)
            parts["book_leverage"] = liabilities / assets
            result["leverage"] = _composite([(v, weights_of["leverage"][k]) for k, v in parts.items()], univ, cap)
            extra.update(parts)

        if "growth" in chosen:
            min_points = max(3, int(np.ceil(min_coverage * int(growth_years))))
            parts = {}
            for name, column in (("sales_growth", sales_col), ("earnings_growth", earnings_col)):
                if has(column):
                    parts[name] = _trend(wide(column), int(growth_years), year, min_points)
            result["growth"] = _composite([(v, weights_of["growth"][k]) for k, v in parts.items()], univ, cap)
            extra.update(parts)

        if "profitability" in chosen:
            assets = positive(assets_col)
            parts = {}
            for name, column in (("return_on_assets", earnings_col), ("asset_turnover", sales_col)):
                if has(column):
                    parts[name] = wide(column) / assets
            result["profitability"] = _composite([(v, weights_of["profitability"][k]) for k, v in parts.items()], univ, cap)
            extra.update(parts)

        if "dividend_yield" in chosen:
            # the price on the split basis of the dividends
            split_price = positive(raw_price_col)
            if has(split_factor_col):
                split_price = split_price / positive(split_factor_col)
            cash = wide(dividend_col)
            cash = np.where(np.isfinite(cash) & (cash > 0.0), cash, 0.0)
            paid = _window_sum(cash, year)
            smooth = int(dividend_smooth)
            if smooth > 1:
                paid = _window_sum(paid, smooth) / np.minimum(np.arange(1, T + 1), smooth)[:, None]
            rows = _window_sum(present.astype(float), year)
            full = rows >= max(float(min_coverage), _DIVIDEND_COVERAGE) * year
            result["dividend_yield"] = np.where(full, paid / split_price, np.nan)

    columns = {name: result[name][di, ai] for name in chosen}
    if descriptors:
        columns.update({name: values[di, ai] for name, values in extra.items()})
    out = pd.DataFrame(columns, index=panel.index)
    return out.where(np.isfinite(out))
