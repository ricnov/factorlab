"""
Many factors into one score, without looking ahead.

A single factor is rarely worth trading after costs; the question that matters in practice is whether a
combination is. This module has four ways of building one, from nothing estimated to a fitted model. Each
returns a factor like any other: the value at date ``t`` uses data up to ``t`` only, so it can go through
:func:`factorlab.research.factor_zoo.evaluate_factor_zoo` next to the factors it is made of.

:func:`equal_weight_composite`
    The average of the factors' cross-sectional ranks, each in its expected direction. Nothing is estimated,
    which is why it is so hard to beat (DeMiguel, Garlappi and Uppal 2009; Stambaugh and Yuan 2017).
:func:`factor_momentum_composite`
    Each factor counts with the sign of its own long-short return over the past year: factors that worked keep
    working for a while (Gupta and Kelly 2019; Ehsani and Linnainmaa 2022). The expected directions are not
    used at all, so this is also a test of whether they were needed.
:func:`walk_forward_combination`
    A model refitted through time on past dates only: ridge regression of the future return rank on the factor
    ranks by default (Lewellen 2015; Haugen and Baker 1996), or any scikit-learn regressor, for example boosted
    trees (Gu, Kelly and Xiu 2020). A return enters the training sample only once it is fully known.
:func:`principal_portfolios`
    Kelly, Malamud and Pedersen (2023): estimate the whole matrix of who predicts whom,
    ``E[R(t+1) S(t)']``, and trade its singular vectors. Own-signal strategies (momentum in each asset from
    its own signal) are the diagonal of that matrix; the rest, which they ignore, is cross-predictability.

:func:`oriented_ranks` and :func:`rank_factor_returns` are the building blocks.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.factors.library.equity._wide import cs_rank

__all__ = [
    "oriented_ranks",
    "rank_factor_returns",
    "equal_weight_composite",
    "factor_momentum_composite",
    "walk_forward_combination",
    "principal_portfolios",
]


class _Grid:
    """Positions of a ``(date, asset)`` index on a dense ``dates x assets`` array."""

    def __init__(self, index: pd.Index) -> None:
        if not isinstance(index, pd.MultiIndex) or index.nlevels != 2:
            raise ValueError("The factors must be indexed by (date, asset).")
        if index.has_duplicates:
            raise ValueError("The (date, asset) index has duplicate rows.")
        self.index = index
        dates, assets = index.get_level_values(0), index.get_level_values(1)
        self.dates = pd.Index(dates.unique()).sort_values()
        self.assets = pd.Index(assets.unique()).sort_values()
        self.di, self.ai = self.dates.get_indexer(dates), self.assets.get_indexer(assets)
        self.shape = (len(self.dates), len(self.assets))

    def wide(self, values: Any, fill: float = np.nan) -> np.ndarray:
        out = np.full(self.shape, fill, dtype=float)
        out[self.di, self.ai] = np.asarray(values, dtype=float)
        return out

    def flags(self, values: Optional[pd.Series]) -> np.ndarray:
        out = np.zeros(self.shape, dtype=bool)
        if values is None:
            out[self.di, self.ai] = True
        else:
            out[self.di, self.ai] = values.reindex(self.index).fillna(False).astype(bool).to_numpy()
        return out

    def long(self, wide: np.ndarray, name: Optional[str] = None) -> pd.Series:
        return pd.Series(wide[self.di, self.ai], index=self.index, name=name)


def _signs(names: Sequence[str], signs: Optional[Mapping[str, int]]) -> np.ndarray:
    """Expected direction of each factor: the caller's, else the equity catalogue's, else +1."""
    from factorlab.factors.library.equity.catalog import EQUITY_FACTORS

    out = []
    for name in names:
        if signs is not None and name in signs:
            value = int(signs[name])
        else:
            value = int(EQUITY_FACTORS[name].sign) if name in EQUITY_FACTORS else 1
        if value not in (-1, 1):
            raise ValueError("signs must be +1 or -1.")
        out.append(value)
    return np.asarray(out, dtype=float)


def _rank_cube(factors: pd.DataFrame, grid: _Grid, member: np.ndarray, signs: Optional[np.ndarray] = None) -> np.ndarray:
    """``dates x assets x factors`` centred ranks among the members, missing where the factor is."""
    cube = np.empty(grid.shape + (factors.shape[1],), dtype=np.float32)
    for k, name in enumerate(factors.columns):
        ranks = cs_rank(grid.wide(factors[name].to_numpy(dtype=float)), member)
        cube[:, :, k] = ranks if signs is None else ranks * signs[k]
    return cube


def _forward_log_return(log_return: np.ndarray, horizon: int) -> np.ndarray:
    """Sum of the next ``horizon`` rows (rows ``t+1 .. t+horizon``), missing unless all of them are there."""
    n_dates = log_return.shape[0]
    finite = np.isfinite(log_return)
    total = np.concatenate([np.zeros((1,) + log_return.shape[1:]), np.cumsum(np.where(finite, log_return, 0.0), axis=0)])
    count = np.concatenate([np.zeros((1,) + log_return.shape[1:]), np.cumsum(finite, axis=0)])
    out = np.full(log_return.shape, np.nan)
    if n_dates > horizon:
        rows = np.arange(n_dates - horizon)
        window_sum = total[rows + horizon + 1] - total[rows + 1]
        complete = (count[rows + horizon + 1] - count[rows + 1]) == horizon
        out[: n_dates - horizon] = np.where(complete, window_sum, np.nan)
    return out


def oriented_ranks(factors: pd.DataFrame, signs: Optional[Mapping[str, int]] = None,
                   universe: Optional[pd.Series] = None) -> pd.DataFrame:
    """
    Each factor as a rank across the stocks of the day, from -0.5 to 0.5, with high meaning "expected to do well".

    Parameters
    ----------
    factors : pd.DataFrame
        Raw factor values on a ``(date, asset)`` index.
    signs : mapping, optional
        ``+1`` or ``-1`` per factor. Default: the equity catalogue's sign for factors it knows, ``+1`` otherwise.
    universe : pd.Series, optional
        Boolean ``(date, asset)``: ranks are taken among these rows only; the others are missing.
    """
    grid = _Grid(factors.index)
    cube = _rank_cube(factors, grid, grid.flags(universe), _signs(list(factors.columns), signs))
    return pd.DataFrame(cube[grid.di, grid.ai, :].astype(float), index=factors.index, columns=factors.columns)


def _rank_returns(cube: np.ndarray, ret: np.ndarray, lag: int) -> np.ndarray:
    """``dates x factors``: return of the rank-weighted long-short portfolio formed ``1 + lag`` bars earlier."""
    n_dates, _, n_factors = cube.shape
    out = np.full((n_dates, n_factors), np.nan)
    shift = 1 + int(lag)
    if n_dates <= shift:
        return out
    earned = np.where(np.isfinite(ret[shift:]), ret[shift:], 0.0)
    live = np.isfinite(ret[shift:])
    for k in range(n_factors):
        weights = np.nan_to_num(cube[:-shift, :, k].astype(float)) * live
        gross = np.abs(weights).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[shift:, k] = np.where(gross > 0.0, 2.0 * (weights * earned).sum(axis=1) / gross, np.nan)
    return out


def rank_factor_returns(factors: pd.DataFrame, returns: pd.Series, signs: Optional[Mapping[str, int]] = None,
                        universe: Optional[pd.Series] = None, lag: int = 1) -> pd.DataFrame:
    """
    Daily return of each factor's rank-weighted long-short portfolio, one dollar on each side, before costs.

    The portfolio held over bar ``t`` uses the ranks of bar ``t - 1 - lag``. A quick, smooth yardstick of how a
    factor is doing; :func:`factorlab.factors.analysis.net_of_cost.net_factor_returns` is the careful one.
    """
    grid = _Grid(factors.index)
    cube = _rank_cube(factors, grid, grid.flags(universe), _signs(list(factors.columns), signs))
    ret = grid.wide(returns.reindex(factors.index).to_numpy(dtype=float))
    return pd.DataFrame(_rank_returns(cube, ret, lag), index=grid.dates, columns=factors.columns)


def _blend(cube: np.ndarray, weights: np.ndarray, min_factors: int) -> np.ndarray:
    """Weighted average over the factors present, ``weights`` being ``factors`` or ``dates x factors``."""
    finite = np.isfinite(cube)
    w = np.broadcast_to(weights[:, None, :] if weights.ndim == 2 else weights[None, None, :], cube.shape)
    used = np.where(finite, np.abs(w), 0.0).sum(axis=2)
    total = np.where(finite, cube * w, 0.0).sum(axis=2)
    enough = (finite & (w != 0.0)).sum(axis=2) >= min_factors
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(enough & (used > 0.0), total / used, np.nan)


def equal_weight_composite(factors: pd.DataFrame, signs: Optional[Mapping[str, int]] = None,
                           universe: Optional[pd.Series] = None, min_factors: Optional[int] = None,
                           name: str = "equal_weight_composite") -> pd.Series:
    """
    Average of the factors' oriented ranks: the combination with nothing to estimate.

    Parameters
    ----------
    factors, signs, universe
        As in :func:`oriented_ranks`.
    min_factors : int, optional
        A stock needs this many factors on the day to get a score. Default: half of them.
    """
    grid = _Grid(factors.index)
    cube = _rank_cube(factors, grid, grid.flags(universe), _signs(list(factors.columns), signs))
    need = max(1, int(np.ceil(factors.shape[1] / 2.0))) if min_factors is None else int(min_factors)
    return grid.long(_blend(cube, np.ones(factors.shape[1]), need), name)


def factor_momentum_composite(
    factors: pd.DataFrame,
    returns: pd.Series,
    universe: Optional[pd.Series] = None,
    lookback: int = 252,
    min_history: Optional[int] = None,
    lag: int = 1,
    min_factors: Optional[int] = None,
    name: str = "factor_momentum_composite",
    return_weights: bool = False,
) -> Union[pd.Series, Tuple[pd.Series, pd.DataFrame]]:
    """
    Factors weighted by the sign of their own recent return.

    For each factor, the return of its rank-weighted long-short portfolio (:func:`rank_factor_returns`, high
    minus low, no expected direction) is averaged over the last ``lookback`` bars. The score of a stock is the
    average of its factor ranks, each multiplied by the sign of that average: +1 for a factor that has paid,
    -1 for one that has cost. The weights at ``t`` use returns up to ``t``.

    Parameters
    ----------
    factors : pd.DataFrame
        Raw factor values on a ``(date, asset)`` index.
    returns : pd.Series
        One-bar simple returns on the same index.
    lookback, min_history : int
        Bars of factor returns averaged, and how many of them must exist (default: half of ``lookback``).
    lag : int
        Bars between observing a factor and holding the portfolio that measures it, as in the backtest.
    return_weights : bool
        Also return the ``dates x factors`` table of signs used.
    """
    if int(lookback) < 2:
        raise ValueError("lookback must be at least 2.")
    grid = _Grid(factors.index)
    cube = _rank_cube(factors, grid, grid.flags(universe))
    ret = grid.wide(returns.reindex(factors.index).to_numpy(dtype=float))
    earned = _rank_returns(cube, ret, lag)
    finite = np.isfinite(earned)
    total = np.concatenate([np.zeros((1, earned.shape[1])), np.cumsum(np.where(finite, earned, 0.0), axis=0)])
    count = np.concatenate([np.zeros((1, earned.shape[1])), np.cumsum(finite, axis=0)])
    rows = np.arange(earned.shape[0])
    start = np.clip(rows + 1 - int(lookback), 0, None)
    window_sum, window_n = total[rows + 1] - total[start], count[rows + 1] - count[start]
    need_history = int(lookback) // 2 if min_history is None else int(min_history)
    weights = np.where(window_n >= max(need_history, 1), np.sign(window_sum), 0.0)
    need = max(1, int(np.ceil(factors.shape[1] / 2.0))) if min_factors is None else int(min_factors)
    scores = grid.long(_blend(cube, weights, need), name)
    if return_weights:
        return scores, pd.DataFrame(weights, index=grid.dates, columns=factors.columns)
    return scores


def walk_forward_combination(
    factors: pd.DataFrame,
    returns: pd.Series,
    horizon: int = 21,
    estimator: Optional[Any] = None,
    ridge: float = 0.1,
    universe: Optional[pd.Series] = None,
    min_train: int = 504,
    max_train: Optional[int] = None,
    refit_every: int = 21,
    train_step: int = 1,
    embargo: int = 1,
    min_features: Optional[int] = None,
    name: str = "walk_forward_combination",
    return_weights: bool = False,
) -> Union[pd.Series, Tuple[pd.Series, pd.DataFrame]]:
    """
    A combination of the factors learned on the past and applied to the present, refitted as time passes.

    Features are the factors' ranks across the stocks of each day; the target is the rank of the stock's
    return over the next ``horizon`` bars. At a refit date ``t`` the model sees only days ``d`` whose target
    was fully known ``embargo`` bars before ``t`` (``d + horizon + embargo <= t``); it then scores every day
    until the next refit from that day's factor values. Nothing is tuned inside: ``ridge`` and the settings of
    ``estimator`` are yours to fix beforehand, and every variant you try belongs in the trial registry.

    Parameters
    ----------
    factors : pd.DataFrame
        Raw factor values on a ``(date, asset)`` index. Signs do not matter: the model learns them.
    returns : pd.Series
        One-bar simple returns on the same index.
    horizon : int
        Bars of the return the model predicts; use the holding period you will trade.
    estimator : scikit-learn regressor, optional
        Cloned and fitted at each refit. ``None`` (default) is a ridge regression solved in closed form, with
        missing factor values at the middle rank; an estimator receives them as NaN, so it must accept
        them (``HistGradientBoostingRegressor`` does) or sit behind an imputer in a pipeline.
    ridge : float
        Penalty of the default model, as a fraction of the average variance of the features (0 is least
        squares).
    universe : pd.Series, optional
        Boolean ``(date, asset)``: the stocks ranked, trained on and scored.
    min_train, max_train : int
        Training days needed before the first score, and the most recent training days kept (default: all).
    refit_every : int
        Bars between refits.
    train_step : int
        Use every ``train_step``-th training day when fitting an ``estimator`` (neighbouring days of an
        overlapping target say almost the same thing). The closed-form ridge always uses every day.
    embargo : int
        Extra bars between the end of a target's return and the refit that may use it.
    min_features : int, optional
        Factors a stock needs on a day to be trained on or scored. Default: half of them.
    return_weights : bool
        Also return the ridge coefficients, one row per refit date (empty for an ``estimator``).

    Returns
    -------
    pd.Series, or (pd.Series, pd.DataFrame)
        The score on the index of ``factors``; missing until ``min_train`` training days exist.
    """
    horizon, refit_every, train_step, embargo = int(horizon), int(refit_every), int(train_step), int(embargo)
    if horizon < 1 or refit_every < 1 or train_step < 1 or embargo < 0 or int(min_train) < 1:
        raise ValueError("horizon, refit_every, train_step and min_train must be positive, embargo not negative.")
    if float(ridge) < 0.0:
        raise ValueError("ridge must not be negative.")
    grid = _Grid(factors.index)
    member = grid.flags(universe)
    cube = _rank_cube(factors, grid, member)
    n_dates, n_assets, n_factors = cube.shape
    need = max(1, int(np.ceil(n_factors / 2.0))) if min_features is None else int(min_features)
    finite = np.isfinite(cube)
    scored = member & (finite.sum(axis=2) >= need)
    ret = grid.wide(returns.reindex(factors.index).to_numpy(dtype=float))
    with np.errstate(invalid="ignore", divide="ignore"):
        log_return = np.where(ret > -1.0, np.log1p(ret), np.nan)
    target = cs_rank(_forward_log_return(log_return, horizon), member)
    trained = scored & np.isfinite(target)
    has_rows = trained.any(axis=1)
    seen = np.concatenate([[0], np.cumsum(has_rows)])               # training days among the first t

    scores = np.full((n_dates, n_assets), np.nan)
    weights: dict = {}
    if estimator is None:
        gram = np.zeros((n_dates + 1, n_factors, n_factors))
        moment = np.zeros((n_dates + 1, n_factors))
        for t in range(n_dates):
            rows = trained[t]
            if rows.any():
                x = np.nan_to_num(cube[t][rows].astype(float))
                gram[t + 1], moment[t + 1] = x.T @ x, x.T @ target[t][rows]
        gram, moment = np.cumsum(gram, axis=0), np.cumsum(moment, axis=0)
    else:
        from sklearn.base import clone

    for t in range(0, n_dates, refit_every):
        last = t - horizon - embargo                                # last training day, inclusive
        if last < 0:
            continue
        first = 0
        if max_train is not None:
            # keep the most recent ``max_train`` training days
            wanted = seen[last + 1] - int(max_train)
            first = int(np.searchsorted(seen, wanted, side="right") - 1) if wanted > 0 else 0
            first = max(first, 0)
        if seen[last + 1] - seen[first] < int(min_train):
            continue
        stop = min(t + refit_every, n_dates)
        if estimator is None:
            g, m = gram[last + 1] - gram[first], moment[last + 1] - moment[first]
            scale = float(np.trace(g)) / n_factors
            if not scale > 0.0:
                continue
            beta = np.linalg.solve(g + (float(ridge) * scale + 1e-12 * scale) * np.eye(n_factors), m)
            weights[grid.dates[t]] = beta
            block = np.nan_to_num(cube[t:stop].astype(float)) @ beta
            scores[t:stop] = np.where(scored[t:stop], block, np.nan)
        else:
            days = [d for d in range(first, last + 1, train_step) if has_rows[d]]
            x = np.concatenate([cube[d][trained[d]] for d in days]).astype(float)
            y = np.concatenate([target[d][trained[d]] for d in days])
            model = clone(estimator).fit(x, y)
            for s in range(t, stop):
                if scored[s].any():
                    scores[s, scored[s]] = model.predict(cube[s][scored[s]].astype(float))
    out = grid.long(scores, name)
    if return_weights:
        table = pd.DataFrame.from_dict(weights, orient="index", columns=list(factors.columns)) if weights else \
            pd.DataFrame(columns=list(factors.columns))
        table.index.name = "refit"
        return out, table
    return out


def principal_portfolios(
    signals: pd.DataFrame,
    returns: pd.DataFrame,
    horizon: int = 21,
    window: int = 756,
    part: str = "all",
    n_components: Optional[int] = None,
    refit_every: int = 21,
    embargo: int = 1,
    min_obs: int = 252,
    demean: bool = True,
    rank_signals: bool = True,
) -> pd.DataFrame:
    """
    Positions of the principal-portfolio strategy of Kelly, Malamud and Pedersen (2023), estimated walk-forward.

    With ``N`` assets (portfolios, industries: a fixed, small set), signals ``S(t)`` and the returns that
    follow ``R(t+1)``, the prediction matrix is ``P = E[R(t+1) S(t)']``: entry ``(i, j)`` says how the signal of
    ``j`` predicts the return of ``i``. A strategy that trades each asset on its own signal only uses the
    diagonal. The best linear strategy ``w(t) = L' S(t)`` with a bounded ``L`` uses all of it:

    ``part="all"``
        ``L = V U'`` from the singular value decomposition ``P = U D V'``; its expected return is the sum of
        the singular values.
    ``part="symmetric"``
        the eigenvectors of ``(P + P') / 2``, long those with a positive eigenvalue and short the others:
        the "principal exposure portfolios", which bet on the signals' own factor.
    ``part="antisymmetric"``
        the same for ``(P - P') / 2``: the "principal alpha portfolios", which have no exposure to the
        signal factor and earn only from asymmetric cross-predictability.

    Parameters
    ----------
    signals : pd.DataFrame
        ``dates x assets``; the row of date ``t`` uses data up to ``t``.
    returns : pd.DataFrame
        ``dates x assets`` one-bar simple returns, same columns.
    horizon : int
        Bars of the return predicted.
    window : int
        Past days in the estimate of ``P``. A day enters once its ``horizon`` return is known ``embargo`` bars
        before the refit.
    n_components : int, optional
        Keep the largest components only (singular values, or eigenvalues by size). Default: all.
    refit_every, min_obs : int
        Bars between two estimates, and days needed for the first.
    demean : bool
        Take the average asset's return out of each day's returns, so that the strategy is about which asset
        does better, not about the market.
    rank_signals : bool
        Replace each day's signals by their ranks from -0.5 to 0.5, as in the paper.

    Returns
    -------
    pd.DataFrame
        ``dates x assets`` positions with absolute values summing to one, missing until ``min_obs`` days exist.
    """
    if part not in ("all", "symmetric", "antisymmetric"):
        raise ValueError("part must be 'all', 'symmetric' or 'antisymmetric'.")
    horizon, window, refit_every, embargo = int(horizon), int(window), int(refit_every), int(embargo)
    if horizon < 1 or window < 2 or refit_every < 1 or embargo < 0:
        raise ValueError("horizon, window and refit_every must be positive, embargo not negative.")
    columns = list(signals.columns)
    if set(columns) != set(returns.columns):
        raise ValueError("signals and returns must have the same columns.")
    dates = signals.index.intersection(returns.index).sort_values()
    s = signals.reindex(index=dates, columns=columns).to_numpy(dtype=float)
    r = returns.reindex(index=dates, columns=columns).to_numpy(dtype=float)
    if rank_signals:
        s = cs_rank(s)
    with np.errstate(invalid="ignore", divide="ignore"):
        ahead = _forward_log_return(np.where(r > -1.0, np.log1p(r), np.nan), horizon)
    if demean:
        present = np.isfinite(ahead)
        with np.errstate(invalid="ignore", divide="ignore"):
            ahead = ahead - np.where(present, ahead, 0.0).sum(axis=1, keepdims=True) / present.sum(axis=1, keepdims=True)
    usable = np.isfinite(ahead).any(axis=1) & np.isfinite(s).any(axis=1)
    s0, a0 = np.nan_to_num(s), np.nan_to_num(ahead)
    n_dates, n_assets = s.shape
    outer = np.zeros((n_dates + 1, n_assets, n_assets))
    outer[1:] = np.where(usable[:, None, None], a0[:, :, None] * s0[:, None, :], 0.0)
    outer = np.cumsum(outer, axis=0)
    seen = np.concatenate([[0], np.cumsum(usable)])

    positions = np.full((n_dates, n_assets), np.nan)
    for t in range(0, n_dates, refit_every):
        last = t - horizon - embargo
        if last < 0:
            continue
        first = max(0, last + 1 - window)
        n = seen[last + 1] - seen[first]
        if n < int(min_obs):
            continue
        matrix = (outer[last + 1] - outer[first]) / float(n)
        if part == "symmetric":
            values, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
            order = np.argsort(-np.abs(values))[: n_components or n_assets]
            rule = (vectors[:, order] * np.sign(values[order])) @ vectors[:, order].T
        else:
            if part == "antisymmetric":
                matrix = (matrix - matrix.T) / 2.0
            u, d, vt = np.linalg.svd(matrix)
            keep = np.arange(len(d))[: n_components or n_assets]
            keep = keep[d[keep] > 1e-12 * max(float(d[0]), 1e-300)]
            rule = u[:, keep] @ vt[keep]                            # L' = U V'
        stop = min(t + refit_every, n_dates)
        block = s0[t:stop] @ rule.T
        gross = np.abs(block).sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            positions[t:stop] = np.where(gross > 0.0, block / gross, np.nan)
    return pd.DataFrame(positions, index=dates, columns=columns)
