"""
Style characteristics for a fundamental factor risk model.

:class:`~factorlab.risk.factor_model.FactorRiskModel` takes its style factors
as columns of raw characteristics and standardizes them itself.
:func:`style_characteristics` builds the usual set from the columns of the
equity data layer (``close``, ``mkt_cap``, ``dollar_volume``, ``book_equity``,
``net_income``):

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

The definitions follow the style factors of commercial equity risk models
(Menchero, Orr & Wang 2011, "The Barra US Equity Model (USE4)"), each reduced
to one descriptor. Every value on a row uses data up to the close of that
row's date only, so the frame can be joined to the panel and given to the
risk model with its default ``exposure_lag=1``.

The work is done on dense ``dates x assets`` arrays, with no loop over assets.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = ["STYLE_CHARACTERISTICS", "style_characteristics"]

#: Characteristics :func:`style_characteristics` can build, in the order they are returned.
STYLE_CHARACTERISTICS: Tuple[str, ...] = (
    "size",
    "beta",
    "residual_volatility",
    "momentum",
    "reversal",
    "liquidity",
    "book_to_price",
    "earnings_yield",
)

_NEEDS_RETURNS = {"beta", "residual_volatility", "momentum", "reversal"}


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
        characteristic whose input columns are in the panel. Asking by name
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
        Boolean column; the market return is computed on these rows only (for
        example ``in_universe``). Default: every row.
    market_return : pd.Series, optional
        Market return by date for ``beta`` and ``residual_volatility``.
        Default: the return of the universe weighted by the capitalization of
        the day before, or equally weighted when ``cap_col`` is absent.
    beta_window, momentum_window, momentum_skip, reversal_window, liquidity_window : int
        Window lengths in bars.
    min_coverage : float
        Share of a window's bars an asset needs for a value; below it the
        characteristic is NaN (the risk model then gives the neutral exposure).
    ann_factor : int
        Bars per year, used to annualize turnover.

    Returns
    -------
    pd.DataFrame
        One column per characteristic, same index as ``panel``.
        ``attrs["market_return"]`` is not set, to keep the frame light; pass
        your own ``market_return`` when you need to control it.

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

    has_returns = (return_col in panel.columns) if return_col is not None else (price_col in panel.columns)
    if return_col is not None and return_col not in panel.columns:
        raise ValueError(f"panel has no '{return_col}' column.")
    needs: Dict[str, List[str]] = {
        "size": [cap_col],
        "liquidity": [cap_col, dollar_volume_col],
        "book_to_price": [cap_col, book_col],
        "earnings_yield": [cap_col, earnings_col],
    }

    def available(style: str) -> bool:
        if style in _NEEDS_RETURNS:
            return has_returns
        return all(c in panel.columns for c in needs[style])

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
            if not available(style):
                cols = [price_col if return_col is None else return_col] if style in _NEEDS_RETURNS else needs[style]
                raise ValueError(f"'{style}' needs column(s) {cols}, missing from the panel.")

    lvl_dates, lvl_assets = panel.index.get_level_values(0), panel.index.get_level_values(1)
    dates = pd.Index(lvl_dates.unique()).sort_values()
    assets = pd.Index(lvl_assets.unique()).sort_values()
    di, ai = dates.get_indexer(lvl_dates), assets.get_indexer(lvl_assets)
    T, N = len(dates), len(assets)

    def wide(column: str) -> np.ndarray:
        out = np.full((T, N), np.nan)
        out[di, ai] = pd.to_numeric(panel[column], errors="coerce").to_numpy(dtype=float)
        return out

    def positive(column: str) -> np.ndarray:
        values = wide(column)
        return np.where(np.isfinite(values) & (values > 0.0), values, np.nan)

    cap = positive(cap_col) if cap_col in panel.columns else None
    result: Dict[str, np.ndarray] = {}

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

            if {"beta", "residual_volatility"} & set(chosen):
                if market_return is not None:
                    mkt = pd.Series(market_return).astype(float)
                    mkt.index = pd.DatetimeIndex(mkt.index) if not isinstance(mkt.index, pd.DatetimeIndex) else mkt.index
                    mkt = mkt[~mkt.index.duplicated(keep="last")].reindex(dates).to_numpy(dtype=float)
                else:
                    member = seen.copy()
                    if universe_col is not None:
                        if universe_col not in panel.columns:
                            raise ValueError(f"panel has no '{universe_col}' column.")
                        flag = panel[universe_col]
                        in_univ = np.zeros((T, N), dtype=bool)
                        in_univ[di, ai] = flag.where(flag.notna(), False).astype(bool).to_numpy()
                        member &= in_univ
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

        if "size" in chosen:
            result["size"] = np.log(cap)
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

    out = pd.DataFrame({name: result[name][di, ai] for name in chosen}, index=panel.index)
    return out.where(np.isfinite(out))
