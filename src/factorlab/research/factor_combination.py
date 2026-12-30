"""
Many factors into one score, without looking ahead.

A single factor is rarely worth trading after costs; the question that matters in practice is whether a
combination is. This module has six ways of building one, from nothing estimated to a fitted model. Each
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
:func:`cost_aware_ridge_combination`
    The ridge regression of :func:`walk_forward_combination` with three terms added: a penalty on the trades
    the factors ask for, weighted by each stock's cost (after DeMiguel, Martin-Utrera, Nogales and Uppal 2020),
    a prior on the published signs, and momentum in the main principal components (after Ehsani and Linnainmaa
    2022). Released as ``cost_aware_sdf_combination``, a name that still works; it regresses ranks on ranks and
    is not the SDF estimator of Kozak, Nagel and Santosh (2020).
:func:`random_feature_ridge_combination`
    The same regression on random Fourier features of the factor ranks (after Didisheim, Ke, Kelly and Malamud
    2024) with the same trade penalty (after Jensen, Kelly, Malamud and Pedersen 2024). Released as
    ``nonlinear_rff_sdf_combination``, a name that still works. One draw of features is noisy; ``n_draws``
    averages several.
:func:`portfolio_kernel_combination`
    The deterministic infinite-width (``P -> infinity``) dual Portfolio Kernel limit of
    :func:`random_feature_ridge_combination` (Didisheim, Ke, Kelly and Malamud 2024/2025, *APT or AIPT?*):
    solves ``(z I + T^{-1} K_dual) xi = 1`` over a ``T x T`` time-attention kernel matrix with RBF, Laplace or
    deep-ReLU Arc-Cosine NNGP kernels and optional closed-form Leave-One-Out ridge selection. Seed-free and
    invariant to factor column order.
:func:`supervised_pca_combination`
    Sparse Scaled Supervised Principal Component Analysis (Huang, Jiang, Li, Tong and Zhou 2022, *Management
    Science*; Giglio, Xiu and Zhang 2025, *Journal of Finance*): soft-thresholds each factor by its causal
    Hansen-Hodrick overlapping-horizon predictive ``t``-statistic before extracting principal components, so
    large clusters of noisy correlated factors cannot drown out quieter predictive factors.
:func:`implementable_sdf_combination`
    True characteristic-managed Stochastic Discount Factor and Implementable Efficient Frontier combiner
    (Kozak, Nagel and Santosh 2020, *Journal of Financial Economics*; Jensen, Kelly, Malamud and Pedersen 2024,
    *Review of Financial Studies*): weights characteristic portfolios by their expected return in the inverse
    **time-series factor-return covariance & calibrated stock-level trade-cancellation metric**
    ``(Sigma_F + lambda_2 * bar_sigma^2 * I + tau_tc * Omega_tc)^-1 mu_F`` with Principal-Component L1/L2
    shrinkage, resolving the homoscedastic rank-on-rank distortion of :func:`cost_aware_ridge_combination`.

:func:`oriented_ranks` and :func:`rank_factor_returns` are the building blocks.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from factorlab.factors.library.equity._wide import cs_rank

__all__ = [
    "oriented_ranks",
    "rank_factor_returns",
    "equal_weight_composite",
    "factor_momentum_composite",
    "walk_forward_combination",
    "principal_portfolios",
    "cost_aware_ridge_combination",
    "implementable_sdf_combination",
    "random_feature_ridge_combination",
    "portfolio_kernel_combination",
    "supervised_pca_combination",
    "cost_aware_sdf_combination",
    "nonlinear_rff_sdf_combination",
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
            aligned = values.reindex(self.index)
            out[self.di, self.ai] = aligned.where(aligned.notna(), False).astype(bool).to_numpy()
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
    cube = np.empty(grid.shape + (factors.shape[1],), dtype=np.float64)
    for k, name in enumerate(factors.columns):
        ranks = cs_rank(grid.wide(factors[name].to_numpy(dtype=float)), member)
        cube[:, :, k] = ranks if signs is None else ranks * signs[k]
    return cube


def _forward_log_return(
    log_return: np.ndarray,
    horizon: int,
    lag: int = 0,
    allow_closed_bars: int = 0,
) -> np.ndarray:
    """
    Sum of ``horizon`` bars starting after ``lag`` bars (rows ``t+1+lag .. t+lag+horizon``).

    When ``allow_closed_bars > 0`` (for multi-exchange panels where a stock has no bar on local holidays
    and its reopening bar carries the multi-day return), up to ``allow_closed_bars`` missing bars inside the
    window are permitted provided the terminal bar ``t + lag + horizon`` is observed (so delisted assets remain NaN).
    """
    n_dates = log_return.shape[0]
    shift = int(lag)
    max_missing = max(int(allow_closed_bars), 0)
    finite = np.isfinite(log_return)
    total = np.concatenate([np.zeros((1,) + log_return.shape[1:]), np.cumsum(np.where(finite, log_return, 0.0), axis=0)])
    count = np.concatenate([np.zeros((1,) + log_return.shape[1:]), np.cumsum(finite, axis=0)])
    out = np.full(log_return.shape, np.nan)
    span = horizon + shift
    if n_dates > span:
        rows = np.arange(n_dates - span)
        end_pos = rows + span + 1
        start_pos = rows + shift + 1
        window_sum = total[end_pos] - total[start_pos]
        observed = count[end_pos] - count[start_pos]
        if max_missing == 0:
            complete = observed == horizon
        else:
            terminal_ok = finite[rows + span]
            complete = terminal_ok & (observed >= max(1, horizon - max_missing))
        out[: n_dates - span] = np.where(complete, window_sum, np.nan)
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


_BLEND_BLOCK_CELLS = 8_000_000


def _blend(cube: np.ndarray, weights: np.ndarray, min_factors: int) -> np.ndarray:
    """
    Weighted average over the factors present, ``weights`` being ``factors`` or ``dates x factors``.

    The dates are worked through in blocks: in one piece the three temporary arrays of the size of the cube
    took 8 GB on the S&P 500 with 132 factors, the peak of the whole factor zoo run.
    """
    n_dates = cube.shape[0]
    out = np.full(cube.shape[:2], np.nan, dtype=float)
    step = max(1, int(_BLEND_BLOCK_CELLS // max(int(cube.shape[1]) * int(cube.shape[2]), 1)))
    for start in range(0, n_dates, step):
        block = cube[start:start + step]
        finite = np.isfinite(block)
        w = np.broadcast_to(weights[start:start + step, None, :] if weights.ndim == 2 else weights[None, None, :], block.shape)
        used = np.where(finite, np.abs(w), 0.0).sum(axis=2)
        total = np.where(finite, block * w, 0.0).sum(axis=2)
        enough = (finite & (w != 0.0)).sum(axis=2) >= min_factors
        with np.errstate(invalid="ignore", divide="ignore"):
            out[start:start + step] = np.where(enough & (used > 0.0), total / used, np.nan)
    return out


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
    lag: int = 0,
    allow_closed_bars: int = 0,
    target: Optional[pd.Series] = None,
) -> Union[pd.Series, Tuple[pd.Series, pd.DataFrame]]:
    """
    A combination of the factors learned on the past and applied to the present, refitted as time passes.

    Features are the factors' ranks across the stocks of each day; the target is the rank of the stock's
    return over the next ``horizon`` bars (optionally shifted by ``lag`` execution bars). At a refit date ``t``
    the model sees only days ``d`` whose target was fully known ``embargo`` bars before ``t``
    (``d + lag + horizon + embargo <= t``); it then scores every day until the next refit from that day's
    factor values. Nothing is tuned inside: ``ridge`` and the settings of ``estimator`` are yours to fix
    beforehand, and every variant you try belongs in the trial registry.

    ``target`` replaces the return rank by labels of your own on the ``(date, asset)`` index, for example
    :func:`factorlab.research.hedged_learning.hedged_labels`. A label of day ``d`` must be known at
    ``d + lag + horizon``: pass the ``horizon`` and ``lag`` it was made with, because they decide which days a fit
    may see. A target that carries them in ``attrs``, as ``hedged_labels`` does, is refused when they do not fit.
    Labels are used as they are; stocks outside ``universe`` and missing labels are left out.
    """
    horizon, refit_every, train_step, embargo, lag = (
        int(horizon), int(refit_every), int(train_step), int(embargo), int(lag)
    )
    if horizon < 1 or refit_every < 1 or train_step < 1 or embargo < 0 or lag < 0 or int(min_train) < 1:
        raise ValueError("horizon, refit_every, train_step and min_train must be positive, embargo and lag not negative.")
    if float(ridge) < 0.0:
        raise ValueError("ridge must not be negative.")
    grid = _Grid(factors.index)
    member = grid.flags(universe)
    cube = _rank_cube(factors, grid, member)
    n_dates, n_assets, n_factors = cube.shape
    need = max(1, int(np.ceil(n_factors / 2.0))) if min_features is None else int(min_features)
    finite = np.isfinite(cube)
    scored = member & (finite.sum(axis=2) >= need)
    if target is None:
        ret = grid.wide(returns.reindex(factors.index).to_numpy(dtype=float))
        with np.errstate(invalid="ignore", divide="ignore"):
            log_return = np.where(ret > -1.0, np.log1p(ret), np.nan)
        label = cs_rank(_forward_log_return(log_return, horizon, lag=lag, allow_closed_bars=allow_closed_bars), member)
    else:
        if not isinstance(target, pd.Series) or target.index.has_duplicates:
            raise ValueError("target must be a Series on the (date, asset) index, without duplicate rows.")
        made = [target.attrs.get(k) for k in ("horizon", "lag")]
        if None not in made and sum(map(int, made)) > horizon + lag + embargo:
            raise ValueError(f"target was made with horizon={made[0]} and lag={made[1]}: with horizon={horizon}, lag={lag} and "
                             f"embargo={embargo} the model would learn from returns it cannot know yet. Pass the horizon and lag of the target.")
        label = grid.wide(target.reindex(factors.index).to_numpy(dtype=float))
        if not np.isfinite(label).any():
            raise ValueError("target has no finite value on the dates and assets of the factors.")
    trained = scored & np.isfinite(label)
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
                gram[t + 1], moment[t + 1] = x.T @ x, x.T @ label[t][rows]
        gram, moment = np.cumsum(gram, axis=0), np.cumsum(moment, axis=0)
    else:
        from sklearn.base import clone

    for t in range(0, n_dates, refit_every):
        last = t - horizon - lag - embargo                          # last training day, inclusive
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
            if target is None:
                days = [d for d in range(first, last + 1, train_step) if has_rows[d]]
            else:                                                   # labels of your own may exist on some days only
                days = (first + np.flatnonzero(has_rows[first:last + 1])[::train_step]).tolist()
            if not days:
                continue
            x = np.concatenate([cube[d][trained[d]] for d in days]).astype(float)
            y = np.concatenate([label[d][trained[d]] for d in days])
            # Factors with longer lookbacks than the early training window can be 100% NaN at early refits;
            # drop completely empty columns so tree binnners (e.g. HistGradientBoostingRegressor) never crash.
            active_cols = np.isfinite(x).any(axis=0)
            if not active_cols.any():
                continue
            model = clone(estimator).fit(x[:, active_cols], y)
            rows = scored[t:stop]
            if rows.any():                                          # one call for all days: a call has a fixed cost
                block = np.full(rows.shape, np.nan)
                block[rows] = model.predict(cube[t:stop][rows][:, active_cols].astype(float))
                scores[t:stop] = block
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
    singular_value_weighted: bool = False,
    allow_closed_bars: int = 0,
    sv_cleaning: str = "none",
    whiten_returns: bool = False,
    max_subspace_dim: int = 25,
) -> pd.DataFrame:
    """
    Positions of the principal-portfolio strategy of Kelly, Malamud and Pedersen (2023), estimated walk-forward,
    with optional Benaych-Georges, Bouchaud and Potters (2023) cross-covariance singular-value cleaning
    (``sv_cleaning="bbp"``) and causal volatility whitening (``whiten_returns=True``).

    With ``N`` assets (portfolios, industries, or stocks), signals ``S(t)`` and the returns that
    follow ``R(t+1)``, the prediction matrix is ``P = E[R(t+1) S(t)']``: entry ``(i, j)`` says how the signal of
    ``j`` predicts the return of ``i``. A strategy that trades each asset on its own signal only uses the
    diagonal. The best linear strategy ``w(t) = L' S(t)`` with a bounded ``L`` uses all of it:

    ``part="all"``
        ``L = V U'`` from the singular value decomposition ``P = U D V'`` (or Frobenius singular-value
        shrinkage ``L' = U (D / ||D||_2) V'`` when ``singular_value_weighted=True``).
    ``part="symmetric"``
        the eigenvectors of ``(P + P') / 2``, long those with a positive eigenvalue and short the others:
        the "principal exposure portfolios", which bet on the signals' own factor.
    ``part="antisymmetric"``
        the same for ``(P - P') / 2``: the "principal alpha portfolios", which have no exposure to the
        signal factor and earn only from asymmetric cross-predictability.
    """
    if part not in ("all", "symmetric", "antisymmetric"):
        raise ValueError("part must be 'all', 'symmetric' or 'antisymmetric'.")
    clean_key = str(sv_cleaning).lower().strip()
    if clean_key not in ("none", "bbp"):
        raise ValueError("sv_cleaning must be 'none' or 'bbp'.")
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
        ahead = np.expm1(_forward_log_return(np.where(r > -1.0, np.log1p(r), np.nan), horizon,
                                             allow_closed_bars=allow_closed_bars))
    if demean:
        present = np.isfinite(ahead)
        with np.errstate(invalid="ignore", divide="ignore"):
            ahead = ahead - np.where(present, ahead, 0.0).sum(axis=1, keepdims=True) / present.sum(axis=1, keepdims=True)
    s_finite = np.isfinite(s)
    a_finite = np.isfinite(ahead)
    usable = a_finite.any(axis=1) & s_finite.any(axis=1)
    s0, a0 = np.nan_to_num(s), np.nan_to_num(ahead)
    n_dates, n_assets = s.shape
    outer = np.zeros((n_dates + 1, n_assets, n_assets))
    outer[1:] = np.where(usable[:, None, None], a0[:, :, None] * s0[:, None, :], 0.0)
    outer = np.cumsum(outer, axis=0)
    seen = np.concatenate([[0], np.cumsum(usable)])

    need_moments = whiten_returns or (clean_key == "bbp")
    if need_moments:
        a_sq_cum = np.concatenate([np.zeros((1, n_assets)), np.cumsum(np.where(a_finite, a0 * a0, 0.0), axis=0)])
        a_cnt_cum = np.concatenate([np.zeros((1, n_assets)), np.cumsum(a_finite.astype(float), axis=0)])
        s_sq_cum = np.concatenate([np.zeros((1, n_assets)), np.cumsum(np.where(s_finite, s0 * s0, 0.0), axis=0)])
        s_cnt_cum = np.concatenate([np.zeros((1, n_assets)), np.cumsum(s_finite.astype(float), axis=0)])
    else:
        a_sq_cum = a_cnt_cum = s_sq_cum = s_cnt_cum = np.empty((0, 0))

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
        inv_vol = np.ones(n_assets, dtype=float)
        if whiten_returns:
            cnt_a = np.maximum(a_cnt_cum[last + 1] - a_cnt_cum[first], 1.0)
            var_a = (a_sq_cum[last + 1] - a_sq_cum[first]) / cnt_a
            pos_v = var_a[var_a > 1e-18]
            med_sd = float(np.sqrt(np.median(pos_v))) if pos_v.size else 1.0
            sd_a = np.where(var_a > 1e-18, np.sqrt(np.maximum(var_a, 1e-18)), med_sd)
            sd_a = np.maximum(sd_a, 0.15 * med_sd)
            inv_vol = 1.0 / sd_a
            matrix = matrix * inv_vol[:, None]

        if clean_key == "bbp":
            from factorlab.risk.rmt_cleaning import (
                bbp_clean_cross_covariance,
                bbp_clean_subspace_cross_covariance,
            )

            n_eff = max(2, int(round(float(n) / max(1.0, float(horizon)))))
            if n_assets > int(max_subspace_dim) and (float(n_assets) / float(n_eff)) > 0.25:
                u_rows = usable[first : last + 1]
                s_win = s0[first : last + 1][u_rows]
                a_win = (a0[first : last + 1][u_rows]) * inv_vol[None, :]
                sub_res = bbp_clean_subspace_cross_covariance(
                    s_win,
                    a_win,
                    max_subspace_dim=min(int(max_subspace_dim), max(4, int(round(0.20 * n_eff)))),
                    max_aspect_ratio=0.20,
                    mode="optimal",
                    max_rank=n_components,
                )
                # cleaned is (1/T) S' A, whereas P = E[R S'] = ((1/T) S' A)'
                matrix = np.asarray(sub_res.cleaned, dtype=float).T
                n_ret_bbp = sub_res.n_retained
            else:
                cnt_a_b = np.maximum(a_cnt_cum[last + 1] - a_cnt_cum[first], 1.0)
                var_a_b = ((a_sq_cum[last + 1] - a_sq_cum[first]) / cnt_a_b) * (inv_vol * inv_vol)
                cnt_s_b = np.maximum(s_cnt_cum[last + 1] - s_cnt_cum[first], 1.0)
                var_s_b = (s_sq_cum[last + 1] - s_sq_cum[first]) / cnt_s_b
                rms_a = float(np.sqrt(max(float(np.mean(var_a_b)), 1e-18)))
                rms_s = float(np.sqrt(max(float(np.mean(var_s_b)), 1e-18)))
                bbp_res = bbp_clean_cross_covariance(
                    matrix,
                    n_obs=n_eff,
                    noise_scale=rms_a * rms_s,
                    mode="optimal",
                    max_rank=n_components,
                )
                matrix = np.asarray(bbp_res.cleaned, dtype=float)
                n_ret_bbp = bbp_res.n_retained
            if n_ret_bbp == 0:
                stop = min(t + refit_every, n_dates)
                live_mask = s_finite[t:stop]
                positions[t:stop] = np.where(live_mask, 0.0, np.nan)
                continue

        if part == "symmetric":
            values, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
            order = np.argsort(-np.abs(values))[: n_components or n_assets]
            max_ev = max(float(np.abs(values).max()), 1e-300)
            order = order[np.abs(values[order]) > 1e-12 * max_ev]
            if len(order) == 0:
                continue
            use_sv_w = singular_value_weighted or (clean_key == "bbp")
            weights_ev = (values[order] / max(float(np.linalg.norm(values[order])), 1e-300)) if use_sv_w else np.sign(values[order])
            rule = (vectors[:, order] * weights_ev) @ vectors[:, order].T
        else:
            if part == "antisymmetric":
                matrix = (matrix - matrix.T) / 2.0
            u, d, vt = np.linalg.svd(matrix)
            keep = np.arange(len(d))[: n_components or n_assets]
            keep = keep[d[keep] > 1e-12 * max(float(d[0]), 1e-300)]
            if len(keep) == 0:
                if clean_key == "bbp":
                    stop = min(t + refit_every, n_dates)
                    positions[t:stop] = np.where(s_finite[t:stop], 0.0, np.nan)
                continue
            if singular_value_weighted or (clean_key == "bbp"):
                sv_w = d[keep] / max(float(np.linalg.norm(d[keep])), 1e-300)
                rule = (u[:, keep] * sv_w) @ vt[keep]
            else:
                rule = u[:, keep] @ vt[keep]                        # L' = U V'
        if whiten_returns:
            rule = inv_vol[:, None] * rule
        stop = min(t + refit_every, n_dates)
        block = s0[t:stop] @ rule.T
        live_mask = s_finite[t:stop]
        block = np.where(live_mask, block, np.nan)
        gross = np.where(live_mask, np.abs(block), 0.0).sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            positions[t:stop] = np.where(live_mask & (gross > 0.0), block / gross, np.nan)
    return pd.DataFrame(positions, index=dates, columns=columns)


def cost_aware_ridge_combination(
    factors: pd.DataFrame,
    returns: pd.Series,
    cost_bps: Union[float, pd.Series] = 10.0,
    horizon: int = 21,
    ridge: float = 0.25,
    cost_aversion: float = 1.0,
    prior_shrinkage: float = 0.20,
    pc_momentum_weight: float = 0.15,
    n_pc_factors: int = 6,
    mom_lookback: int = 252,
    signs: Optional[Mapping[str, int]] = None,
    universe: Optional[pd.Series] = None,
    min_train: int = 504,
    max_train: Optional[int] = None,
    refit_every: int = 21,
    embargo: int = 1,
    min_features: Optional[int] = None,
    name: str = "cost_aware_sdf_combination",
    return_weights: bool = False,
    lag: int = 0,
    allow_closed_bars: int = 0,
) -> Union[pd.Series, Tuple[pd.Series, pd.DataFrame]]:
    """
    Walk-forward ridge regression of return ranks on factor ranks, with a penalty on the trades the factors
    ask for, a prior on the factors' published signs and a principal-component momentum term.

    What it is, and what it is not. The function was released as ``cost_aware_sdf_combination``, a name that
    still works. It is not an estimator of the stochastic discount factor in the sense of Kozak, Nagel and
    Santosh (2020), who weight the portfolio of a characteristic by its mean return over its variance: a
    characteristic with seven times the volatility of another gets a relative weight of 0.69 to 0.73 from
    this regression of ranks on ranks, and 0.025 from the SDF estimator. It is
    :func:`walk_forward_combination` with three terms added, and it reduces to it when they are switched off.
    At realistic costs the trade penalty is small (5.5% of the trace of ``G_t`` with the costs of the S&P 500
    example, scores 0.9988 rank-correlated with ``cost_aversion=0``). On the S&P 500 from 2016 to 2026, with
    the 132 catalogue factors, its long-short portfolio lost 2.5% a year before costs and 3.6% after
    (``docs/equity_factor_zoo.md``, section 4).

    At each causal refit date ``t`` (using only purged training days ``d + lag + horizon + embargo <= t``),
    solves the closed-form positive-definite linear system across all ``T x N`` stock-days:

    ``(G_t + lambda_t I + tau_tc * Omega_{Delta Z, t}) beta_t = (1 - a_p - a_m) m_t + a_p G_t (b_+ s) + a_m G_t beta_{pc, t}``

    unifying three econometric mechanisms in one exact closed-form generalization of
    :func:`walk_forward_combination` and :func:`equal_weight_composite`:

    1. **Cross-Sectional Characteristic Gram & Eigenvalue Shrinkage** (Kozak, Nagel and Santosh 2020, *JFE*):
       Estimates ``G_t = sum_d Z_d' Z_d`` and ``m_t = sum_d Z_d' y_d`` across all ``T x N`` stock-days rather
       than ``T / h`` noisy time-series months, and shrinks toward the oriented economic-sign prior ``b_+ s``
       when broad anomaly premia are positive (reducing exactly to :func:`walk_forward_combination` when
       ``cost_aversion=0, prior_shrinkage=0, pc_momentum_weight=0``).
    2. **Stock-Level Cost-Weighted Trade-Cancellation Matrix ``Omega_{Delta Z, t}``** (DeMiguel,
       Martin-Utrera, Nogales and Uppal 2020, *RFS*):
       Penalizes ``beta' Omega_{Delta Z, t} beta`` where
       ``Omega_{Delta Z, d} = 1.5 * Delta_h Z_d' diag(c_{d-1}) Delta_h Z_d + 0.5 * Delta_1 Z_d' diag(c_{d-1}) Delta_1 Z_d``
       (``h = min(horizon, min_train // 2)`` bars; ``2.0 * Delta_1 Z_d' diag(c_{d-1}) Delta_1 Z_d`` alone when
       ``h = 1``) uses each stock's lagged one-way cost ``c_{d-1}`` (commission, half-spread, and transaction
       taxes such as European FTT). Negative off-diagonals ``(Omega_{Delta Z})_{k,l} < 0`` explicitly reward signal pairs
       whose stock-level trades offset one another while large diagonals penalize standalone high-turnover churn.
    3. **Principal-Component Factor Momentum ``beta_{pc, t}``** (Ehsani and Linnainmaa 2022, *JF*):
       Projects recent ``mom_lookback`` purged cross-sectional predictability onto the top ``n_pc_factors``
       eigenvectors of ``G_t``, capturing regime persistence in dominant factor PCs without chasing noise.
    """
    horizon, refit_every, embargo, lag, min_train = (
        int(horizon),
        int(refit_every),
        int(embargo),
        int(lag),
        int(min_train),
    )
    if horizon < 1 or refit_every < 1 or min_train < 1 or embargo < 0 or lag < 0:
        raise ValueError("horizon, refit_every and min_train must be positive; embargo and lag not negative.")
    if float(ridge) < 0.0 or float(cost_aversion) < 0.0:
        raise ValueError("ridge and cost_aversion must not be negative.")
    w_prior = float(prior_shrinkage)
    w_pc = float(pc_momentum_weight)
    if w_prior < 0.0 or w_pc < 0.0 or (w_prior + w_pc) > 1.0 + 1e-12:
        raise ValueError("prior_shrinkage and pc_momentum_weight must be >= 0 and sum to <= 1.")
    if int(mom_lookback) < 2 or int(n_pc_factors) < 1:
        raise ValueError("mom_lookback must be >= 2 and n_pc_factors >= 1.")

    grid = _Grid(factors.index)
    member = grid.flags(universe)
    sign_vec = _signs(list(factors.columns), signs)
    cube = _rank_cube(factors, grid, member)
    n_dates, n_assets, n_factors = cube.shape
    need = max(1, int(np.ceil(n_factors / 2.0))) if min_features is None else int(min_features)
    finite_cube = np.isfinite(cube)
    scored = member & (finite_cube.sum(axis=2) >= need)

    # Per-stock decimal one-way transaction cost matrix (dates x assets), strictly causal row-by-row
    if isinstance(cost_bps, pd.Series):
        c_wide = grid.wide(cost_bps.reindex(factors.index).to_numpy(dtype=float)) / 1e4
        c_wide = np.where(np.isfinite(c_wide), np.maximum(c_wide, 0.0), np.nan)
        c_ffill = pd.DataFrame(c_wide).ffill().to_numpy(dtype=float)
        c_mat = np.empty_like(c_ffill)
        running_med = 10.0 / 1e4
        for d in range(n_dates):
            row_c = c_ffill[d]
            fin_c = np.isfinite(row_c)
            fin_mem = fin_c & member[d]
            if fin_mem.any():
                running_med = float(np.median(row_c[fin_mem]))
            elif fin_c.any():
                running_med = float(np.median(row_c[fin_c]))
            c_mat[d] = np.where(fin_c, row_c, running_med)
    else:
        c_mat = np.full(grid.shape, max(float(cost_bps), 0.0) / 1e4, dtype=float)

    ret = grid.wide(returns.reindex(factors.index).to_numpy(dtype=float))
    with np.errstate(invalid="ignore", divide="ignore"):
        log_return = np.where(ret > -1.0, np.log1p(ret), np.nan)
    target = cs_rank(_forward_log_return(log_return, horizon, lag=lag, allow_closed_bars=allow_closed_bars), member)
    trained = scored & np.isfinite(target)
    has_rows = trained.any(axis=1)
    seen = np.concatenate([[0], np.cumsum(has_rows)])

    # Prefix cumulative sums for O(1) walk-forward refits across all T x N stock-days
    gram = np.zeros((n_dates + 1, n_factors, n_factors), dtype=float)
    moment = np.zeros((n_dates + 1, n_factors), dtype=float)
    for d in range(n_dates):
        rows = trained[d]
        if rows.any():
            x = np.nan_to_num(cube[d][rows].astype(float))
            gram[d + 1] = x.T @ x
            moment[d + 1] = x.T @ target[d][rows]
    gram = np.cumsum(gram, axis=0)
    moment = np.cumsum(moment, axis=0)

    turn_step = max(1, min(horizon, max(1, min_train // 2)))
    omega_cum = np.zeros((n_dates + 1, n_factors, n_factors), dtype=float)
    omega_days = np.zeros(n_dates + 1, dtype=int)
    # Dimensionless calibration constant amortized by sqrt(5 / horizon) so multi-week combiners penalize
    # holding-period rebalance churn rather than untraded intra-period daily valuation fluctuations
    cost_scale = 500.0 * float(cost_aversion) * float(np.sqrt(5.0 / max(float(horizon), 1.0)))
    if cost_scale > 0.0 and n_dates > 1:
        # Carry rank scores up to allow_closed_bars across single-exchange holidays (where ret is NaN) so closed
        # exchanges are not penalized as fake 100% liquidations and buybacks, and mask each factor's first-ever
        # inception bar so late-starting fundamental factors do not register a one-off inception jump as churn.
        # The scores are worked through one date at a time and only the last ``turn_step + 1`` dates are kept,
        # so that this step adds nothing of the size of the ``dates x assets x factors`` cube to the memory.
        w1_mult = 2.0 if turn_step <= 1 else 0.5
        wh_mult = 1.5
        allow = int(allow_closed_bars)
        mem_eff = member.copy()
        fac_started = np.zeros((n_dates, n_factors), dtype=bool)
        started = np.zeros(n_factors, dtype=bool)
        streak = np.zeros(n_assets, dtype=int)
        recent: dict = {}                                       # date position -> its scores, zero where missing
        eff_prev = np.empty((0, n_factors), dtype=float)        # yesterday's scores after the carry, NaN where missing
        for d in range(n_dates):
            eff_d = np.where(member[d][:, None] & finite_cube[d], cube[d], np.nan)
            if allow > 0 and d >= 1:
                is_cl = ~np.isfinite(ret[d])
                streak = np.where(is_cl, streak + 1, 0)
                carry_mask = is_cl & (streak <= allow) & mem_eff[d - 1]
                if carry_mask.any():
                    mem_eff[d, carry_mask] = True
                    miss_f = carry_mask[:, None] & (~np.isfinite(eff_d))
                    eff_d = np.where(miss_f, eff_prev, eff_d)
            live_d = mem_eff[d][:, None] & np.isfinite(eff_d)
            started = started | live_d.any(axis=0)
            fac_started[d] = started
            recent[d] = np.where(live_d, eff_d, 0.0)
            recent.pop(d - turn_step - 1, None)
            eff_prev = eff_d
            if d == 0:
                continue
            # Lagged cost c_mat[d - 1] ensures day-d return volatility never leaks into day-d cost weights
            c_prev = np.maximum(c_mat[d - 1], 0.0)
            live_1 = mem_eff[d] | mem_eff[d - 1]
            if not live_1.any():
                continue
            dx1 = recent[d][live_1, :] - recent[d - 1][live_1, :]
            # Zero out factor columns whose very first active cross-section occurs on day d
            dx1 = np.where(fac_started[d - 1][None, :], dx1, 0.0)
            w1 = np.sqrt(w1_mult * c_prev[live_1])[:, None]
            part = (dx1 * w1).T @ (dx1 * w1)
            if turn_step > 1 and d >= turn_step:
                live_h = mem_eff[d] | mem_eff[d - turn_step]
                if live_h.any():
                    dxh = recent[d][live_h, :] - recent[d - turn_step][live_h, :]
                    dxh = np.where(fac_started[d - turn_step][None, :], dxh, 0.0)
                    wh = np.sqrt(wh_mult * c_prev[live_h])[:, None]
                    part = part + (dxh * wh).T @ (dxh * wh)
            omega_cum[d + 1] = part
            omega_days[d + 1] = 1
        del recent, eff_prev
        omega_cum = np.cumsum(omega_cum, axis=0)
        omega_days = np.cumsum(omega_days, axis=0)

    scores = np.full((n_dates, n_assets), np.nan, dtype=float)
    weights: dict = {}

    for t in range(0, n_dates, refit_every):
        last = t - horizon - lag - embargo
        if last < 0:
            continue
        first = 0
        if max_train is not None:
            wanted = seen[last + 1] - int(max_train)
            first = int(np.searchsorted(seen, wanted, side="right") - 1) if wanted > 0 else 0
            first = max(first, 0)
        n_tr = int(seen[last + 1] - seen[first])
        if n_tr < min_train:
            continue

        g = gram[last + 1] - gram[first]
        m = moment[last + 1] - moment[first]
        diag_g = np.diag(g)
        active = diag_g > 1e-12
        if not active.any():
            continue
        act_idx = np.flatnonzero(active)
        k_act = len(act_idx)
        g_act = g[np.ix_(act_idx, act_idx)]
        m_act = m[act_idx]
        s_act = sign_vec[act_idx]

        scale = float(np.trace(g_act)) / float(k_act)
        if not scale > 0.0:
            continue
        ridge_diag = (float(ridge) * scale + 1e-12 * scale) * np.eye(k_act)

        # 1. Oriented Empirical-Bayes cross-factor anomaly prior (shrinks toward equal-weight when median > 0)
        if w_prior > 0.0:
            uni_oriented = (s_act * m_act) / np.maximum(diag_g[act_idx], 1e-12)
            b_plus = max(float(np.median(uni_oriented)), 0.0)
            m_prior = g_act @ (b_plus * s_act)
        else:
            m_prior = np.zeros(k_act, dtype=float)

        # 2. Principal-Component Factor Momentum solved on the exact recent-window Gram matrix G_{rec, t}
        m_pc = m_act
        if w_pc > 0.0:
            rec_wanted = seen[last + 1] - min(int(mom_lookback), n_tr)
            rec_first = int(np.searchsorted(seen, rec_wanted, side="right") - 1) if rec_wanted > 0 else 0
            rec_first = max(rec_first, first)
            n_rec = int(seen[last + 1] - seen[rec_first])
            if n_rec >= max(10, min(30, min_train // 2)):
                g_rec = (gram[last + 1] - gram[rec_first])[np.ix_(act_idx, act_idx)]
                m_rec_raw = moment[last + 1, act_idx] - moment[rec_first, act_idx]
                scale_rec = float(np.trace(g_rec)) / float(k_act)
                if scale_rec > 1e-12:
                    ridge_rec = (float(ridge) * scale_rec + 1e-12 * scale_rec) * np.eye(k_act)
                    beta_rec = np.linalg.solve(g_rec + ridge_rec, m_rec_raw)
                    _, eigvecs = np.linalg.eigh(0.5 * (g_act + g_act.T))
                    j_pc = min(int(n_pc_factors), k_act)
                    top_u = eigvecs[:, -j_pc:]
                    beta_pc = top_u @ (top_u.T @ beta_rec)
                    m_pc = g_act @ beta_pc

        rhs = (1.0 - w_prior - w_pc) * m_act + w_prior * m_prior + w_pc * m_pc

        # 3. Stock-level cost-weighted trade-cancellation penalty Omega_{Delta Z, t}
        omega_pen = np.zeros((k_act, k_act), dtype=float)
        om_last = t - 1 - embargo
        if cost_scale > 0.0 and om_last >= 1:
            om_end = min(om_last + 1, n_dates)
            om_start = min(first, om_end)
            n_om = int(omega_days[om_end] - omega_days[om_start])
            if n_om >= 1:
                om_avg = (omega_cum[om_end] - omega_cum[om_start]) / float(n_om)
                om_act = om_avg[np.ix_(act_idx, act_idx)]
                omega_pen = cost_scale * float(n_tr) * 0.5 * (om_act + om_act.T)

        beta_act = np.linalg.solve(g_act + ridge_diag + omega_pen, rhs)
        beta = np.zeros(n_factors, dtype=float)
        beta[act_idx] = beta_act
        weights[grid.dates[t]] = beta

        stop = min(t + refit_every, n_dates)
        block = np.nan_to_num(cube[t:stop].astype(float)) @ beta
        scores[t:stop] = np.where(scored[t:stop], block, np.nan)

    out = grid.long(scores, name)
    if return_weights:
        table = (
            pd.DataFrame.from_dict(weights, orient="index", columns=list(factors.columns))
            if weights
            else pd.DataFrame(columns=list(factors.columns))
        )
        table.index.name = "refit"
        return out, table
    return out


def _random_feature_ridge_one_draw(
    factors: pd.DataFrame,
    returns: pd.Series,
    horizon: int = 21,
    lag: int = 0,
    min_train: int = 252,
    window: Optional[int] = None,
    refit_every: int = 21,
    n_rff: int = 64,
    gamma: Sequence[float] = (0.5, 1.0, 2.0),
    ridge: float = 2.0,
    cost_bps: Union[float, pd.Series] = 10.0,
    cost_aversion: float = 1.0,
    embargo: int = 1,
    allow_closed_bars: int = 0,
    universe: Optional[pd.Series] = None,
    signs: Optional[Mapping[str, int]] = None,
    random_state: int = 42,
    return_weights: bool = False,
    name: str = "nonlinear_rff_sdf",
) -> Union[pd.Series, Tuple[pd.Series, pd.DataFrame]]:
    """One draw of random features: see :func:`random_feature_ridge_combination`."""
    if horizon < 1 or lag < 0 or min_train < 2 or refit_every < 1:
        raise ValueError("horizon >= 1, lag >= 0, min_train >= 2 and refit_every >= 1 are required.")
    # the counts index arrays below: 21.0 is taken as 21, and one bandwidth may be given as a number
    horizon, lag, min_train, refit_every, embargo = int(horizon), int(lag), int(min_train), int(refit_every), int(embargo)
    window = None if window is None else int(window)
    gamma = [gamma] if np.isscalar(gamma) else gamma
    if int(n_rff) < 2:
        raise ValueError("n_rff must be >= 2.")
    if float(ridge) <= 0.0:
        raise ValueError("ridge must be > 0 for nonlinear RFF SDF shrinkage.")
    if float(cost_aversion) < 0.0:
        raise ValueError("cost_aversion must be >= 0.")
    if int(embargo) < 0:
        raise ValueError("embargo must be >= 0.")
    gammas = [float(g) for g in gamma if np.isfinite(float(g)) and float(g) > 0.0]
    if not gammas:
        raise ValueError("gamma must contain at least one positive bandwidth.")

    grid = _Grid(factors.index)
    n_dates, n_assets = grid.shape
    n_factors = factors.shape[1]
    m_feat = int(n_rff)
    p_dim = 2 * m_feat
    feat_cols = [f"rff_cos_{j}" for j in range(m_feat)] + [f"rff_sin_{j}" for j in range(m_feat)]

    if n_factors == 0 or n_dates == 0 or n_assets == 0:
        empty_s = pd.Series(np.nan, index=factors.index, name=name, dtype=float)
        if return_weights:
            empty_w = pd.DataFrame(columns=feat_cols)
            empty_w.index.name = "refit"
            return empty_s, empty_w
        return empty_s

    member = grid.flags(universe)
    sign_vec = _signs(list(factors.columns), signs)
    cube = _rank_cube(factors, grid, member, sign_vec)
    ret = grid.wide(returns.reindex(factors.index).to_numpy(dtype=float))
    with np.errstate(invalid="ignore", divide="ignore"):
        log_return = np.where(ret > -1.0, np.log1p(ret), np.nan)
    fwd = cs_rank(_forward_log_return(log_return, int(horizon), lag=int(lag), allow_closed_bars=int(allow_closed_bars)), member)

    # Strictly causal cost matrix (decimal one-way cost per unit traded)
    if isinstance(cost_bps, pd.Series):
        c_wide = grid.wide(cost_bps.reindex(factors.index).to_numpy(dtype=float)) * 1e-4
        c_wide = np.where(np.isfinite(c_wide), np.maximum(c_wide, 0.0), np.nan)
        c_ffill = pd.DataFrame(c_wide).ffill().to_numpy(dtype=float)
        c_mat = np.empty_like(c_ffill)
        running_med = 0.0010
        for d in range(n_dates):
            row_c = c_ffill[d]
            fin_c = np.isfinite(row_c)
            fin_mem = fin_c & member[d]
            if fin_mem.any():
                running_med = float(np.median(row_c[fin_mem]))
            elif fin_c.any():
                running_med = float(np.median(row_c[fin_c]))
            c_mat[d] = np.where(fin_c, row_c, running_med)
        c_mat = np.clip(c_mat, 0.0, 0.05)
    else:
        c_val = max(float(cost_bps), 0.0) * 1e-4
        c_mat = np.full((n_dates, n_assets), c_val, dtype=float)

    # Deterministic data-independent multi-scale Gaussian RFF projection matrix W in R^{K x M},
    # normalized by 1 / sqrt(K) so inner products X_{d, i} @ W remain O(1) for any factor zoo size K.
    rng = np.random.default_rng(int(random_state))
    scale_k = 1.0 / np.sqrt(float(max(n_factors, 1)))
    w_blocks = []
    base_chunk = m_feat // len(gammas)
    rem_chunk = m_feat % len(gammas)
    for idx_g, g_val in enumerate(gammas):
        m_g = base_chunk + (1 if idx_g < rem_chunk else 0)
        if m_g > 0:
            w_blocks.append(rng.normal(0.0, g_val * scale_k, size=(n_factors, m_g)))
    w_proj = np.hstack(w_blocks)  # (n_factors, m_feat)
    inv_sqrt_m = 1.0 / np.sqrt(float(m_feat))

    # Strictly cross-sectional nonlinear RFF managed-portfolio characteristics Phi_d in R^{N x 2M}, built one
    # date at a time: the whole ``dates x assets x 2M`` array would be 2.6 GB for the S&P 500 over 14 years with
    # 64 features, and the cost matrix below would need it twice.
    finite_cube = np.isfinite(cube)
    has_any_char = member & finite_cube.any(axis=2)

    def features(d: int) -> Tuple[np.ndarray, np.ndarray]:
        """Features of date ``d`` (zero for the stocks that are not scored) and the stocks that are scored."""
        phi_d = np.zeros((n_assets, p_dim), dtype=float)
        act_d = has_any_char[d]
        if int(act_d.sum()) < 3:
            return phi_d, np.zeros(n_assets, dtype=bool)
        x_d = np.where(member[d][:, None] & finite_cube[d], cube[d], 0.0)
        proj_d = x_d[act_d, :] @ w_proj
        raw_phi_d = inv_sqrt_m * np.hstack([np.cos(proj_d), np.sin(proj_d)])
        # Cross-sectional demeaning across active universe members makes every RFF column dollar-neutral
        phi_d[act_d, :] = raw_phi_d - raw_phi_d.mean(axis=0, keepdims=True)
        return phi_d, act_d

    # Prefix-sum Gram matrix G and mean vector m of realized nonlinear RFF managed-portfolio returns, and the
    # prefix-sum cost-weighted nonlinear turnover matrix Omega_{Delta Phi}, in one pass over the dates
    gram = np.zeros((n_dates + 1, p_dim, p_dim), dtype=float)
    moment = np.zeros((n_dates + 1, p_dim), dtype=float)
    seen = np.zeros(n_dates + 1, dtype=int)
    scored = np.zeros((n_dates, n_assets), dtype=bool)

    turn_step = max(1, min(horizon, max(1, min_train // 2)))
    omega_cum = np.zeros((n_dates + 1, p_dim, p_dim), dtype=float)
    omega_days = np.zeros(n_dates + 1, dtype=int)
    cost_scale = 500.0 * float(cost_aversion) * float(np.sqrt(5.0 / max(float(horizon), 1.0)))
    with_costs = cost_scale > 0.0 and n_dates > 1
    allow = int(allow_closed_bars)
    w1_mult = 2.0 if turn_step <= 1 else 0.5
    wh_mult = 1.5
    mem_eff = np.zeros((n_dates, n_assets), dtype=bool)
    streak = np.zeros(n_assets, dtype=int)
    recent: dict = {}                                           # date position -> its features after the carry

    for d in range(n_dates):
        phi_d, act_d = features(d)
        scored[d] = act_d

        ok = act_d & np.isfinite(fwd[d])
        n_ok = int(ok.sum())
        if n_ok >= 3:
            y = fwd[d, ok] - float(fwd[d, ok].mean())
            phi_ok = phi_d[ok, :]
            # Re-center on stocks with finite forward return so m_d is strictly zero-cost, and combine
            # cross-sectional RFF Gram (Phi_d' Phi_d) with managed-portfolio covariance (m_d m_d' / N_d)
            # so G_t, m_t, and Omega_{Delta Phi, t} share exact O(T * N) scaling for any universe size N.
            phi_ok = phi_ok - phi_ok.mean(axis=0, keepdims=True)
            m_d = phi_ok.T @ y
            gram[d + 1] = (phi_ok.T @ phi_ok) + (np.outer(m_d, m_d) / float(n_ok))
            moment[d + 1] = m_d
            seen[d + 1] = 1

        if not with_costs:
            continue
        # Carry the features of a stock across up to allow_closed_bars closed bars (where ret is NaN), so that a
        # closed exchange is not counted as a sale and a purchase
        mem_eff[d] = act_d
        eff_d = phi_d
        if allow > 0 and d >= 1:
            is_cl = ~np.isfinite(ret[d])
            streak = np.where(is_cl, streak + 1, 0)
            carry_mask = is_cl & (streak <= allow) & mem_eff[d - 1]
            if carry_mask.any():
                mem_eff[d, carry_mask] = True
                eff_d = phi_d.copy()
                eff_d[carry_mask, :] = recent[d - 1][carry_mask, :]
        recent[d] = eff_d
        recent.pop(d - turn_step - 1, None)
        if d == 0:
            continue
        c_prev = np.maximum(c_mat[d - 1], 0.0)
        live_1 = mem_eff[d] | mem_eff[d - 1]
        if not live_1.any():
            continue
        dx1 = recent[d][live_1, :] - recent[d - 1][live_1, :]
        w1 = np.sqrt(w1_mult * c_prev[live_1])[:, None]
        part = (dx1 * w1).T @ (dx1 * w1)
        if turn_step > 1 and d >= turn_step:
            live_h = mem_eff[d] | mem_eff[d - turn_step]
            if live_h.any():
                dxh = recent[d][live_h, :] - recent[d - turn_step][live_h, :]
                wh = np.sqrt(wh_mult * c_prev[live_h])[:, None]
                part = part + (dxh * wh).T @ (dxh * wh)
        omega_cum[d + 1] = part
        omega_days[d + 1] = 1
    del recent

    gram = np.cumsum(gram, axis=0)
    moment = np.cumsum(moment, axis=0)
    seen = np.cumsum(seen)
    if with_costs:
        omega_cum = np.cumsum(omega_cum, axis=0)
        omega_days = np.cumsum(omega_days, axis=0)

    scores = np.full((n_dates, n_assets), np.nan, dtype=float)
    weights: dict = {}
    eye_p = np.eye(p_dim, dtype=float)

    for t in range(0, n_dates, refit_every):
        last = t - horizon - lag - embargo
        if last < 0 or seen[last + 1] < min_train:
            continue
        if window is None:
            first = 0
        else:
            wanted = seen[last + 1] - window
            first = int(np.searchsorted(seen, wanted, side="right") - 1) if wanted > 0 else 0
            if seen[last + 1] - seen[first] < min_train:
                continue

        n_tr = int(seen[last + 1] - seen[first])
        g_mat = gram[last + 1] - gram[first]
        m_vec = moment[last + 1] - moment[first]
        scale = float(np.trace(g_mat)) / float(p_dim)
        if not scale > 0.0:
            continue
        ridge_diag = (float(ridge) * scale + 1e-12 * scale) * eye_p

        omega_pen = np.zeros((p_dim, p_dim), dtype=float)
        om_last = t - 1 - embargo
        if cost_scale > 0.0 and om_last >= 1:
            om_end = min(om_last + 1, n_dates)
            om_start = min(first, om_end)
            n_om = int(omega_days[om_end] - omega_days[om_start])
            if n_om >= 1:
                om_avg = (omega_cum[om_end] - omega_cum[om_start]) / float(n_om)
                omega_pen = cost_scale * float(n_tr) * 0.5 * (om_avg + om_avg.T)

        beta = np.linalg.solve(g_mat + ridge_diag + omega_pen, m_vec)
        weights[grid.dates[t]] = beta

        stop = min(t + refit_every, n_dates)
        block = np.stack([features(d)[0] for d in range(t, stop)]) @ beta
        scores[t:stop] = np.where(scored[t:stop], block, np.nan)

    out = grid.long(scores, name)
    if return_weights:
        table = (
            pd.DataFrame.from_dict(weights, orient="index", columns=feat_cols)
            if weights
            else pd.DataFrame(columns=feat_cols)
        )
        table.index.name = "refit"
        return out, table
    return out


def random_feature_ridge_combination(
    factors: pd.DataFrame,
    returns: pd.Series,
    horizon: int = 21,
    lag: int = 0,
    min_train: int = 252,
    window: Optional[int] = None,
    refit_every: int = 21,
    n_rff: int = 64,
    gamma: Sequence[float] = (0.5, 1.0, 2.0),
    ridge: float = 2.0,
    cost_bps: Union[float, pd.Series] = 10.0,
    cost_aversion: float = 1.0,
    embargo: int = 1,
    allow_closed_bars: int = 0,
    universe: Optional[pd.Series] = None,
    signs: Optional[Mapping[str, int]] = None,
    random_state: int = 42,
    return_weights: bool = False,
    name: str = "nonlinear_rff_sdf",
    n_draws: int = 1,
) -> Union[pd.Series, Tuple[pd.Series, pd.DataFrame]]:
    """
    Walk-forward ridge regression of return ranks on random Fourier features of the factor ranks, with a
    penalty on the trades the features ask for.

    What it is, and what it is not. The function was released as ``nonlinear_rff_sdf_combination``, a name
    that still works. Like :func:`cost_aware_ridge_combination` it regresses ranks on features and is not an
    estimator of the stochastic discount factor. Three things were measured in December 2026:

    * With many factors the features are close to linear in the ranks. At 132 factors the scores are 0.975
      rank-correlated with their linear part, and an interaction planted in two factors is found when only
      those two are given (IC 0.43) and lost among 132 (0.011). ``walk_forward_combination`` with scikit-learn's
      ``RBFSampler`` in a pipeline gave the same out-of-sample IC in a simulation (0.678).
    * One draw of features is noisy: the scores of two seeds were 0.61 to 0.75 rank-correlated at 132
      factors, and reordering or dropping one column changes them as much. ``n_draws`` averages the scores of
      several draws (seeds ``random_state``, ``random_state + 1``, ...), at ``n_draws`` times the cost.
    * On the S&P 500 from 2016 to 2026, with the 132 catalogue factors and one draw, its long-short portfolio
      lost 2.5% a year before costs and 3.5% after (``docs/equity_factor_zoo.md``, section 4).

    It combines two ideas in a closed-form, strictly causal walk-forward combiner:

    1. **Nonlinear Characteristic-Managed SDF ("Virtue of Complexity")** — Didisheim, Ke, Kelly and Malamud
       (2024, NBER w31689 / w33012, *Complexity in Factor Pricing Models* / *APT or AIPT?*): maps
       cross-sectionally rank-normalized stock characteristics ``X_{t, i} in [-0.5, +0.5]^K`` onto
       ``P = 2 * n_rff`` multi-scale trigonometric Random Fourier Features
       ``Phi_{t, i} = (1 / sqrt(n_rff)) * [cos(X_{t, i} W), sin(X_{t, i} W)]`` (demeaned across active
       universe members on every session ``t`` so each feature defines a zero-cost dollar-neutral nonlinear
       characteristic-managed portfolio ``f^{RFF}_{t, p} = (1 / N_t) * sum_i Phi_{t, i, p} * y_{t, i}``),
       capturing arbitrary smooth nonlinear factor interactions (e.g. Value x Momentum, Quality x Distress,
       Liquidity x Reversal) without tree-split instability.
    2. **Implementable Efficient Frontier Turnover Penalty** — Jensen, Kelly, Malamud and Pedersen (2024,
       *Review of Financial Studies*, *Machine Learning and the Implementable Efficient Frontier*): augments
       the ridge-shrunk nonlinear factor Gram matrix ``G_t`` with a lagged-cost-weighted RFF rank-churn matrix
       ``Omega_{Delta Phi, t}`` so high-frequency nonlinear interaction features that induce excessive stock
       turnover in high-spread or European FTT jurisdictions are automatically shrunk toward slower-moving
       implementable interaction modes:
           ``(G_t + ridge * (tr(G_t) / P) * I + kappa_c * Omega_{Delta Phi, t}) w_t = m_t``.

    Causality Invariant
    -------------------
    The random projection matrix ``W`` depends solely on ``(K, n_rff, gamma, random_state)``. At refit date
    ``t``, only nonlinear managed-portfolio realizations ``d`` whose entire forward return window has closed
    with embargo (``d + lag + horizon + embargo <= t``) enter ``G_t`` and ``m_t``, and ``Omega_{Delta Phi, t}``
    uses strictly lagged per-stock costs ``c_{d-1}`` through ``om_last = t - 1 - embargo``.

    Parameters
    ----------
    n_draws : int
        Number of feature draws whose scores are averaged. With more than one, ``return_weights`` gives the
        weights of all draws side by side, the columns labelled ``(draw, feature)``.
    """
    if int(n_draws) != n_draws or int(n_draws) < 1:
        raise ValueError("n_draws must be a whole number >= 1.")
    common = dict(horizon=horizon, lag=lag, min_train=min_train, window=window, refit_every=refit_every, n_rff=n_rff,
                  gamma=gamma, ridge=ridge, cost_bps=cost_bps, cost_aversion=cost_aversion, embargo=embargo,
                  allow_closed_bars=allow_closed_bars, universe=universe, signs=signs, name=name)
    if int(n_draws) == 1:
        return _random_feature_ridge_one_draw(factors, returns, random_state=random_state,
                                              return_weights=return_weights, **common)
    total: Optional[np.ndarray] = None
    tables: Dict[int, pd.DataFrame] = {}
    for draw in range(int(n_draws)):
        scores, table = _random_feature_ridge_one_draw(factors, returns, random_state=int(random_state) + draw,
                                                       return_weights=True, **common)
        values = scores.to_numpy(dtype=float)
        total = values.copy() if total is None else total + values          # a stock-day missing in one draw is missing
        tables[draw] = table
    out = pd.Series(total / float(int(n_draws)), index=factors.index, name=name)
    if return_weights:
        return out, pd.concat(tables, axis=1, names=["draw", "feature"])
    return out


cost_aware_sdf_combination = cost_aware_ridge_combination            # the names of the first release
nonlinear_rff_sdf_combination = random_feature_ridge_combination


def _stock_kernel_block(
    x_a: np.ndarray,
    x_b: np.ndarray,
    kernel: str,
    gammas: Tuple[float, ...],
    arccosine_depth: int = 2,
) -> np.ndarray:
    """
    Deterministic infinite-width stock-by-stock kernel ``K(X_a, X_b)`` on normalized rank rows ``X * (1 / sqrt(K))``.

    Supported kernels:
      * ``"rbf"``: multi-scale Gaussian kernel ``mean_g exp(-0.5 * g^2 * ||u - v||_2^2)``, the exact ``P -> inf``
        limit of :func:`random_feature_ridge_combination`.
      * ``"laplace"``: multi-scale exponential ``L_2`` Laplace RKHS kernel ``mean_g exp(-g * ||u - v||_2)`` capturing
        sharper tabular kinks without tree splits.
      * ``"arccosine"``: Cho & Saul (2009) / Lee et al. (2018) exact infinite-width deep-ReLU Neural Network
        Gaussian Process (NNGP) kernel of depth ``arccosine_depth`` with unit bias ``[1, g * u]``.
    """
    if kernel == "rbf":
        d2 = cdist(x_a, x_b, metric="sqeuclidean")
        acc = np.zeros_like(d2)
        for g in gammas:
            acc += np.exp((-0.5 * g * g) * d2)
        return acc / float(len(gammas))

    if kernel == "laplace":
        d1 = cdist(x_a, x_b, metric="euclidean")
        acc = np.zeros_like(d1)
        for g in gammas:
            acc += np.exp((-g) * d1)
        return acc / float(len(gammas))

    if kernel == "arccosine":
        dot_ab = x_a @ x_b.T
        norm_a2 = np.einsum("ij,ij->i", x_a, x_a)[:, None]
        norm_b2 = np.einsum("ij,ij->i", x_b, x_b)[None, :]
        acc = np.zeros_like(dot_ab)
        inv_pi = 1.0 / np.pi
        depth = max(int(arccosine_depth), 1)
        for g in gammas:
            g2 = g * g
            na = np.sqrt(1.0 + g2 * norm_a2)
            nb = np.sqrt(1.0 + g2 * norm_b2)
            prod_norm = na * nb
            cos_t = np.clip((1.0 + g2 * dot_ab) / np.maximum(prod_norm, 1e-15), -1.0, 1.0)
            for _ in range(depth):
                theta = np.arccos(cos_t)
                j1 = np.sin(theta) + (np.pi - theta) * cos_t
                # Next layer correlation in deep ReLU NNGP (plus unit bias Variance 1 -> normalized)
                k_layer = inv_pi * prod_norm * j1
                # Update correlation and norms for subsequent ReLU layer if depth > 1
                na = np.sqrt(1.0 + prod_norm[:, :1] * 0.0 + (na ** 2) * 0.5)
                nb = np.sqrt(1.0 + (nb ** 2) * 0.5)
                cos_t = np.clip(inv_pi * j1, -1.0, 1.0)
            acc += k_layer
        return acc / float(len(gammas))

    raise ValueError(f"Unsupported kernel {kernel!r}. Expected 'rbf', 'laplace' or 'arccosine'.")


def _solve_dual_portfolio_kernel(
    k_sub: np.ndarray,
    ridge: Union[float, str],
    ridge_grid: Tuple[float, ...],
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Solves the dual Portfolio Kernel SDF system ``(M + z_eff I_T) alpha = 1_T`` where ``M = K_sub / T``,
    returning ``xi = alpha / T`` and spectral complexity diagnostics.

    When ``ridge == "loo"``, evaluates exact Leave-One-Out SDF portfolio returns
    ``R_{s, (-s)} = 1 - alpha_s / [(M + z_eff I)^{-1}]_{s, s}`` across ``ridge_grid`` using a single
    eigendecomposition of ``M`` in ``O(T)`` operations per candidate penalty.
    """
    t_tr = int(k_sub.shape[0])
    m_mat = 0.5 * (k_sub + k_sub.T) / float(t_tr)
    eigvals, eigvecs = np.linalg.eigh(m_mat)
    mu = np.maximum(eigvals, 0.0)
    tr_mean = float(np.mean(mu))
    scale = tr_mean if tr_mean > 1e-15 else 1.0

    ones = np.ones(t_tr, dtype=float)
    q1 = eigvecs.T @ ones
    q_sq = eigvecs ** 2

    def eval_z(z_mult: float) -> Tuple[np.ndarray, float, float]:
        z_eff = max(float(z_mult) * scale, 1e-12 * scale)
        inv_d = 1.0 / (mu + z_eff)
        alpha = eigvecs @ (q1 * inv_d)
        diag_a = q_sq @ inv_d
        r_loo = 1.0 - alpha / np.maximum(diag_a, 1e-15)
        sd_loo = float(np.std(r_loo, ddof=1)) if t_tr > 2 else float(np.std(r_loo))
        sr_loo = float(np.mean(r_loo)) / sd_loo if sd_loo > 1e-12 else -np.inf
        return alpha, sr_loo, z_eff

    if isinstance(ridge, str):
        if ridge.lower() != "loo":
            raise ValueError(f"ridge string mode must be 'loo', got {ridge!r}.")
        best_z = float(ridge_grid[0])
        best_alpha, best_sr, best_zeff = eval_z(best_z)
        for z_cand in ridge_grid[1:]:
            alp, sr_c, zeff_c = eval_z(float(z_cand))
            if sr_c > best_sr:
                best_z, best_alpha, best_sr, best_zeff = float(z_cand), alp, sr_c, zeff_c
    else:
        best_z = float(ridge)
        best_alpha, best_sr, best_zeff = eval_z(best_z)

    xi = best_alpha / float(t_tr)
    df_eff = float(np.sum(mu / np.maximum(mu + best_zeff, 1e-18)))
    top_share = float(mu[-1] / np.sum(mu)) if float(np.sum(mu)) > 1e-18 else 0.0
    # Dual in-sample quadratic SDF objective value 1' M alpha / T
    in_sample_sr2 = float(np.clip(ones @ (m_mat @ best_alpha) / float(t_tr), 0.0, np.inf))
    diag = {
        "n_train": float(t_tr),
        "ridge_used": float(best_z),
        "effective_complexity": df_eff,
        "top_eigenvalue_share": top_share,
        "dual_sharpe2": in_sample_sr2,
        "loo_sharpe": float(best_sr) if np.isfinite(best_sr) else 0.0,
        "max_time_attention": float(np.max(np.abs(xi))),
    }
    return xi, diag


def portfolio_kernel_combination(
    factors: pd.DataFrame,
    returns: pd.Series,
    horizon: int = 21,
    lag: int = 0,
    min_train: int = 252,
    window: Optional[int] = 504,
    refit_every: int = 21,
    kernel: str = "rbf",
    gamma: Union[float, Sequence[float]] = (0.5, 1.0, 2.0),
    arccosine_depth: int = 2,
    ridge: Union[float, str] = "loo",
    ridge_grid: Sequence[float] = (0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
    embargo: int = 1,
    allow_closed_bars: int = 0,
    universe: Optional[pd.Series] = None,
    signs: Optional[Mapping[str, int]] = None,
    target: Optional[pd.Series] = None,
    rank_target: bool = False,
    return_weights: bool = False,
    name: str = "portfolio_kernel_sdf",
) -> Union[pd.Series, Tuple[pd.Series, pd.DataFrame]]:
    """
    Deterministic infinite-width (``P -> infinity``) Dual Time-Attention Portfolio Kernel combiner
    (Didisheim, Ke, Kelly and Malamud, 2024/2025, ``arXiv:2402.06635``, *APT or AIPT?*).

    Replaces the finite Monte Carlo draw of :func:`random_feature_ridge_combination` with its exact analytical
    infinite-feature limit:

    1. On each session ``s``, active universe characteristics are cross-sectionally rank-normalized onto
       ``[-0.5, +0.5]^K`` and scaled by ``1 / sqrt(K)`` so bandwidth ``gamma`` is dimension-invariant.
    2. For every pair of strictly closed past sessions ``(s, t)`` satisfying ``d + lag + horizon + embargo <= refit_t``,
       the dual Portfolio Kernel entry is the cross-date covariance of infinitely many dollar-neutral
       characteristic-managed portfolios:
           ``K_dual[s, t] = (y_tilde_s / N_s)' K(X_s, X_t) (y_tilde_t / N_t)``,
       where ``y_tilde_s = y_s - mean(y_s)`` automatically double-centers ``K(X_s, X_t)`` across active universe
       stocks without materializing any ``P``-dimensional primal feature matrix.
    3. At refit date ``t``, dual time-attention SDF weights solve
           ``(z_eff I + T_tr^{-1} K_dual) alpha = 1``,   ``xi = alpha / T_tr``,
       with either fixed ``ridge`` or exact Leave-One-Out Sharpe optimization (``ridge="loo"``).
    4. Out-of-sample stock scores on session ``tau in [t, t + refit_every)`` are cross-sectionally demeaned
       weighted similarities to historical characteristic-return realizations:
           ``score_tau = C_{N_tau} sum_{s in train_t} xi_s K(X_tau, X_s) (y_tilde_s / N_s)``.

    Properties
    ----------
    * **100% seed-free & column-permutation invariant:** columns are canonically ordered before kernel evaluation,
      eliminating both Monte Carlo seed variance and column-order sensitivity.
    * **Zero look-ahead:** training days enter ``K_dual`` only after ``d + lag + horizon + embargo <= t``, and custom
      ``target`` Series (such as :func:`~factorlab.research.hedged_learning.hedged_labels`) enforce ``attrs``
      horizon/lag guards identically to :func:`walk_forward_combination`.
    * **Diagnostics:** ``out.attrs["diagnostics"]`` stores per-refit spectral complexity, LOO Sharpe, and maximum
      time-attention weight; ``out.attrs["time_attention"]`` stores the latest refit's date-indexed ``xi`` vector.
      When ``return_weights=True``, returns ``(out, diagnostics_df)``.
    """
    if factors.shape[1] < 1:
        raise ValueError("factors must have at least one column.")
    horizon, lag, min_train, refit_every, embargo = (
        int(horizon),
        int(lag),
        int(min_train),
        int(refit_every),
        int(embargo),
    )
    if horizon < 1 or min_train < 2 or refit_every < 1:
        raise ValueError("horizon >= 1, min_train >= 2 and refit_every >= 1 are required.")
    if lag < 0 or embargo < 0:
        raise ValueError("lag and embargo must be >= 0.")
    if window is not None and int(window) < min_train:
        raise ValueError("window must be None or >= min_train.")

    kernel_key = str(kernel).lower().strip()
    if kernel_key not in {"rbf", "laplace", "arccosine"}:
        raise ValueError(f"kernel must be 'rbf', 'laplace' or 'arccosine', got {kernel!r}.")

    gammas = (float(gamma),) if isinstance(gamma, (int, float)) else tuple(float(g) for g in gamma)
    if not gammas or any((not np.isfinite(g)) or g <= 0.0 for g in gammas):
        raise ValueError("gamma must contain positive finite bandwidth(s).")

    r_grid = tuple(float(z) for z in ridge_grid)
    if isinstance(ridge, str):
        if ridge.lower() != "loo":
            raise ValueError("ridge must be a positive float or 'loo'.")
        if not r_grid or any((not np.isfinite(z)) or z <= 0.0 for z in r_grid):
            raise ValueError("ridge_grid must contain positive finite floats when ridge='loo'.")
    else:
        if (not np.isfinite(float(ridge))) or float(ridge) <= 0.0:
            raise ValueError("numeric ridge must be finite and > 0.")

    # Canonical lexicographic column ordering guarantees bit-for-bit column-permutation invariance
    canon_cols = sorted(list(factors.columns), key=str)
    factors_ord = factors[canon_cols]

    grid = _Grid(factors_ord.index)
    member = grid.flags(universe)
    sign_vec = _signs(factors_ord.columns, signs)
    cube = _rank_cube(factors_ord, grid, member, sign_vec)
    n_dates, n_assets, n_factors = cube.shape
    inv_sqrt_k = 1.0 / np.sqrt(float(n_factors))

    if target is None:
        ret = grid.wide(returns.reindex(factors_ord.index).to_numpy(dtype=float))
        with np.errstate(invalid="ignore", divide="ignore"):
            log_ret = np.where(ret > -1.0, np.log1p(ret), np.nan)
        fwd_raw = _forward_log_return(log_ret, horizon, lag=lag, allow_closed_bars=int(allow_closed_bars))
        fwd = cs_rank(fwd_raw, member) if rank_target else fwd_raw
    else:
        if not isinstance(target, pd.Series) or target.index.has_duplicates:
            raise ValueError("target must be a Series on the (date, asset) index, without duplicate rows.")
        made = [target.attrs.get(k) for k in ("horizon", "lag")]
        if None not in made and sum(map(int, made)) > horizon + lag + embargo:
            raise ValueError(
                f"target was made with horizon={made[0]} and lag={made[1]}: with horizon={horizon}, lag={lag} "
                f"and embargo={embargo} the model would learn from returns it cannot know yet."
            )
        fwd = grid.wide(target.reindex(factors_ord.index).to_numpy(dtype=float))
        if not np.isfinite(fwd).any():
            raise ValueError("target has no finite value on the dates and assets of the factors.")

    finite_cube = np.isfinite(cube)
    scored = member & finite_cube.any(axis=2)

    # Pre-extract per-date compact normalized rank arrays X_d (N_d x K) and centered weights ytil_d = (y - mean(y))/N_d
    train_x: Dict[int, np.ndarray] = {}
    train_ytil: Dict[int, np.ndarray] = {}
    valid_train_days: List[int] = []

    for d in range(n_dates):
        ok = scored[d] & np.isfinite(fwd[d])
        n_ok = int(ok.sum())
        if n_ok >= 3:
            xd = np.where(finite_cube[d, ok, :], cube[d, ok, :], 0.0) * inv_sqrt_k
            yd = fwd[d, ok] - float(np.mean(fwd[d, ok]))
            if float(np.dot(yd, yd)) > 1e-24:
                train_x[d] = np.ascontiguousarray(xd, dtype=float)
                train_ytil[d] = np.ascontiguousarray(yd / float(n_ok), dtype=float)
                valid_train_days.append(d)

    valid_arr = np.asarray(valid_train_days, dtype=int)
    n_valid_total = valid_arr.size
    k_dual_full = np.zeros((n_valid_total, n_valid_total), dtype=float)
    built_count = 0
    chunk_dates = 48

    def ensure_dual_built(up_to_pos: int) -> None:
        """Incrementally populates k_dual_full[:up_to_pos, :up_to_pos] without repeating earlier date blocks."""
        nonlocal built_count
        if up_to_pos <= built_count:
            return
        new_indices = list(range(built_count, up_to_pos))
        for b_start in range(0, len(new_indices), chunk_dates):
            b_pos = new_indices[b_start : b_start + chunk_dates]
            xb_list = [train_x[int(valid_arr[p])] for p in b_pos]
            yb_list = [train_ytil[int(valid_arr[p])] for p in b_pos]
            xb_stack = np.vstack(xb_list)
            yb_stack = np.concatenate(yb_list)
            b_offsets = np.cumsum([0] + [arr.shape[0] for arr in xb_list[:-1]])

            max_a_pos = b_pos[-1] + 1
            for a_start in range(0, max_a_pos, chunk_dates):
                a_end = min(a_start + chunk_dates, max_a_pos)
                a_pos = list(range(a_start, a_end))
                xa_list = [train_x[int(valid_arr[p])] for p in a_pos]
                ya_list = [train_ytil[int(valid_arr[p])] for p in a_pos]
                xa_stack = np.vstack(xa_list)
                ya_stack = np.concatenate(ya_list)
                a_offsets = np.cumsum([0] + [arr.shape[0] for arr in xa_list[:-1]])

                kab = _stock_kernel_block(xa_stack, xb_stack, kernel_key, gammas, arccosine_depth=arccosine_depth)
                # Reduce columns by date in B, then rows by date in A
                col_red = np.add.reduceat(kab * yb_stack[None, :], b_offsets, axis=1)
                block_dual = np.add.reduceat(col_red * ya_stack[:, None], a_offsets, axis=0)
                k_dual_full[np.ix_(a_pos, b_pos)] = block_dual
                k_dual_full[np.ix_(b_pos, a_pos)] = block_dual.T
        built_count = up_to_pos

    scores = np.full((n_dates, n_assets), np.nan, dtype=float)
    diag_records: Dict[Any, Dict[str, float]] = {}
    last_xi_series = pd.Series(dtype=float, name="time_attention")

    for t in range(0, n_dates, refit_every):
        last_day = t - horizon - lag - embargo
        if last_day < 0 or n_valid_total == 0:
            continue
        hi_pos = int(np.searchsorted(valid_arr, last_day, side="right"))
        if hi_pos < min_train:
            continue
        lo_pos = max(0, hi_pos - int(window)) if window is not None else 0
        if hi_pos - lo_pos < min_train:
            continue

        ensure_dual_built(hi_pos)
        k_sub = k_dual_full[lo_pos:hi_pos, lo_pos:hi_pos]
        xi, diag_info = _solve_dual_portfolio_kernel(k_sub, ridge=ridge, ridge_grid=r_grid)
        diag_records[grid.dates[t]] = diag_info

        active_train_pos = range(lo_pos, hi_pos)
        tr_dates = [grid.dates[int(valid_arr[p])] for p in active_train_pos]
        last_xi_series = pd.Series(xi, index=pd.Index(tr_dates, name="train_date"), name="time_attention")

        # Score out-of-sample sessions tau in [t, stop) against stacked weighted training stock rows
        stop = min(t + refit_every, n_dates)
        test_days = [tau for tau in range(t, stop) if int(scored[tau].sum()) >= 2]
        if not test_days:
            continue

        x_test_list = [
            np.where(finite_cube[tau, scored[tau], :], cube[tau, scored[tau], :], 0.0) * inv_sqrt_k
            for tau in test_days
        ]
        test_sizes = [arr.shape[0] for arr in x_test_list]
        x_test_stack = np.vstack(x_test_list)
        raw_pred = np.zeros(x_test_stack.shape[0], dtype=float)

        tr_pos_list = list(active_train_pos)
        for c_start in range(0, len(tr_pos_list), chunk_dates):
            c_slice = tr_pos_list[c_start : c_start + chunk_dates]
            x_tr_chunk = np.vstack([train_x[int(valid_arr[p])] for p in c_slice])
            w_tr_chunk = np.concatenate(
                [xi[c_start + j] * train_ytil[int(valid_arr[p])] for j, p in enumerate(c_slice)]
            )
            k_ts = _stock_kernel_block(x_test_stack, x_tr_chunk, kernel_key, gammas, arccosine_depth=arccosine_depth)
            raw_pred += k_ts @ w_tr_chunk

        cursor = 0
        for tau, sz in zip(test_days, test_sizes):
            s_tau = raw_pred[cursor : cursor + sz]
            # Cross-sectional demeaning produces dollar-neutral characteristic-managed SDF scores
            scores[tau, scored[tau]] = s_tau - float(np.mean(s_tau))
            cursor += sz

    diag_cols = [
        "n_train",
        "ridge_used",
        "effective_complexity",
        "top_eigenvalue_share",
        "dual_sharpe2",
        "loo_sharpe",
        "max_time_attention",
    ]
    diag_df = (
        pd.DataFrame.from_dict(diag_records, orient="index", columns=diag_cols)
        if diag_records
        else pd.DataFrame(columns=diag_cols)
    )
    diag_df.index.name = "refit"

    out = grid.long(scores, name)
    out.attrs["diagnostics"] = diag_df
    out.attrs["time_attention"] = last_xi_series
    out.attrs["kernel"] = kernel_key
    if return_weights:
        return out, diag_df
    return out


def supervised_pca_combination(
    factors: pd.DataFrame,
    returns: pd.Series,
    horizon: int = 21,
    lag: int = 0,
    embargo: int = 1,
    n_components: int = 5,
    t_threshold: float = 1.25,
    ridge: float = 0.25,
    cost_bps: Union[float, pd.Series] = 10.0,
    cost_aversion: float = 1.0,
    min_train: int = 126,
    refit_every: int = 21,
    window: Optional[int] = None,
    universe: Optional[pd.Series] = None,
    signs: Optional[Mapping[str, int]] = None,
    min_features: Optional[int] = None,
    allow_closed_bars: int = 0,
    target: Optional[pd.Series] = None,
    return_weights: bool = False,
    name: str = "combo_supervised_pca",
) -> Union[pd.Series, Tuple[pd.Series, pd.DataFrame]]:
    """
    Sparse Scaled Supervised Principal Component Analysis (sPCA / SPCA) factor combiner.

    Synthesizes **Huang, Jiang, Li, Tong and Zhou (2022, *Management Science*, "Scaled PCA: A New Approach
    to Dimension Reduction")** and **Giglio, Xiu and Zhang (2025, *Journal of Finance*, "Prediction When
    Factors Are Weak: Supervised PCA")**:

    1. **Weak-Factor Screening & Target-Slope Scaling**:
       Unsupervised PCA extracts latent components explaining the largest variance of the *predictors*
       themselves, allowing large clusters of correlated low-alpha predictors to drown out orthogonal
       weak-variance high-IC predictors. At each refit date ``t`` (using strictly resolved forward return
       windows ``d + lag + horizon + embargo <= t``), each factor ``k``'s univariate cross-sectional
       predictive payoff ``r_{d, k} = Z_{d, k}' y_d / N_d`` is evaluated with an overlapping-horizon
       Hansen-Hodrick standard error ``SE_k = sigma_k * sqrt(min(horizon, n_tr) / n_tr)`` and
       soft-thresholded by ``t_threshold``:
           ``s_k = mu_k * max(1 - t_threshold / |t_k|, 0)``.
    2. **Supervised Subspace Extraction & Cost-Aware Projection**:
       Extracts the top ``n_components`` principal eigenvectors ``U`` of the target-scaled Gram matrix
       ``S G_t S`` (``S = diag(s)``), solves the ridge- and turnover-penalized (``Omega_{Delta Z, t}``)
       regression in the ``K``-dimensional supervised latent subspace ``B = S U``, and maps weights
       back to original factors ``beta = B theta``.
    """
    horizon, lag, embargo, n_components, min_train, refit_every = (
        int(horizon),
        int(lag),
        int(embargo),
        int(n_components),
        int(min_train),
        int(refit_every),
    )
    if horizon < 1 or min_train < 2 or refit_every < 1 or n_components < 1:
        raise ValueError("horizon >= 1, min_train >= 2, refit_every >= 1 and n_components >= 1 are required.")
    if lag < 0 or embargo < 0:
        raise ValueError("lag and embargo must be >= 0.")
    if float(t_threshold) < 0.0 or float(ridge) < 0.0 or float(cost_aversion) < 0.0:
        raise ValueError("t_threshold, ridge and cost_aversion must be >= 0.")
    if window is not None and int(window) < min_train:
        raise ValueError("window must be None or >= min_train.")

    grid = _Grid(factors.index)
    n_dates, n_assets = grid.shape
    n_factors = factors.shape[1]
    fac_cols = list(factors.columns)

    if n_factors == 0 or n_dates == 0 or n_assets == 0:
        empty_s = pd.Series(np.nan, index=factors.index, name=name, dtype=float)
        if return_weights:
            empty_w = pd.DataFrame(columns=fac_cols)
            empty_w.index.name = "refit"
            return empty_s, empty_w
        return empty_s

    member = grid.flags(universe)
    sign_vec = _signs(fac_cols, signs)
    cube = _rank_cube(factors, grid, member, sign_vec)
    finite_cube = np.isfinite(cube)
    need = max(1, int(np.ceil(n_factors / 2.0))) if min_features is None else int(min_features)
    scored = member & (finite_cube.sum(axis=2) >= need)

    ret = grid.wide(returns.reindex(factors.index).to_numpy(dtype=float))
    if target is None:
        with np.errstate(invalid="ignore", divide="ignore"):
            log_return = np.where(ret > -1.0, np.log1p(ret), np.nan)
        fwd = cs_rank(_forward_log_return(log_return, horizon, lag=lag, allow_closed_bars=int(allow_closed_bars)), member)
    else:
        if not isinstance(target, pd.Series) or target.index.has_duplicates:
            raise ValueError("target must be a Series on the (date, asset) index, without duplicate rows.")
        made = [target.attrs.get(k) for k in ("horizon", "lag")]
        if None not in made and sum(map(int, made)) > horizon + lag + embargo:
            raise ValueError(
                f"target was made with horizon={made[0]} and lag={made[1]}: with horizon={horizon}, lag={lag} "
                f"and embargo={embargo} the model would learn from returns it cannot know yet."
            )
        fwd = grid.wide(target.reindex(factors.index).to_numpy(dtype=float))
        if not np.isfinite(fwd).any():
            raise ValueError("target has no finite value on the dates and assets of the factors.")

    if isinstance(cost_bps, pd.Series):
        c_wide = grid.wide(cost_bps.reindex(factors.index).to_numpy(dtype=float)) * 1e-4
        c_wide = np.where(np.isfinite(c_wide), np.maximum(c_wide, 0.0), np.nan)
        c_ffill = pd.DataFrame(c_wide).ffill().to_numpy(dtype=float)
        c_mat = np.empty_like(c_ffill)
        running_med = 0.0010
        for d in range(n_dates):
            row_c = c_ffill[d]
            fin_c = np.isfinite(row_c)
            fin_mem = fin_c & member[d]
            if fin_mem.any():
                running_med = float(np.median(row_c[fin_mem]))
            elif fin_c.any():
                running_med = float(np.median(row_c[fin_c]))
            c_mat[d] = np.where(fin_c, row_c, running_med)
        c_mat = np.clip(c_mat, 0.0, 0.05)
    else:
        c_mat = np.full((n_dates, n_assets), max(float(cost_bps), 0.0) * 1e-4, dtype=float)

    # Low-memory date-by-date prefix sums (Gram, moment, univariate payoff slopes, and lagged turnover penalty)
    gram = np.zeros((n_dates + 1, n_factors, n_factors), dtype=float)
    moment = np.zeros((n_dates + 1, n_factors), dtype=float)
    slope_sum = np.zeros((n_dates + 1, n_factors), dtype=float)
    slope_sq = np.zeros((n_dates + 1, n_factors), dtype=float)
    seen = np.zeros(n_dates + 1, dtype=int)

    for d in range(n_dates):
        ok_d = scored[d] & np.isfinite(fwd[d])
        n_ok = int(ok_d.sum())
        if n_ok >= 3:
            yd = fwd[d, ok_d] - float(np.mean(fwd[d, ok_d]))
            xd = np.where(finite_cube[d, ok_d, :], cube[d, ok_d, :], 0.0)
            xd = xd - np.mean(xd, axis=0, keepdims=True)
            m_d = xd.T @ yd
            r_d = m_d / float(n_ok)
            gram[d + 1] = xd.T @ xd
            moment[d + 1] = m_d
            slope_sum[d + 1] = r_d
            slope_sq[d + 1] = r_d * r_d
            seen[d + 1] = 1

    gram = np.cumsum(gram, axis=0)
    moment = np.cumsum(moment, axis=0)
    slope_sum = np.cumsum(slope_sum, axis=0)
    slope_sq = np.cumsum(slope_sq, axis=0)
    seen = np.cumsum(seen)

    turn_step = max(1, min(horizon, max(1, min_train // 2)))
    omega_cum = np.zeros((n_dates + 1, n_factors, n_factors), dtype=float)
    omega_days = np.zeros(n_dates + 1, dtype=int)
    cost_scale = 500.0 * float(cost_aversion) * float(np.sqrt(5.0 / max(float(horizon), 1.0)))
    if cost_scale > 0.0 and n_dates > 1:
        w1_mult = 2.0 if turn_step <= 1 else 0.5
        wh_mult = 1.5
        allow = int(allow_closed_bars)
        mem_eff = member.copy()
        fac_started = np.zeros((n_dates, n_factors), dtype=bool)
        started = np.zeros(n_factors, dtype=bool)
        streak = np.zeros(n_assets, dtype=int)
        recent: dict = {}
        eff_prev = np.empty((0, n_factors), dtype=float)
        for d in range(n_dates):
            eff_d = np.where(member[d][:, None] & finite_cube[d], cube[d], np.nan)
            if allow > 0 and d >= 1:
                is_cl = ~np.isfinite(ret[d])
                streak = np.where(is_cl, streak + 1, 0)
                carry_mask = is_cl & (streak <= allow) & mem_eff[d - 1]
                if carry_mask.any():
                    mem_eff[d, carry_mask] = True
                    miss_f = carry_mask[:, None] & (~np.isfinite(eff_d))
                    eff_d = np.where(miss_f, eff_prev, eff_d)
            live_d = mem_eff[d][:, None] & np.isfinite(eff_d)
            started = started | live_d.any(axis=0)
            fac_started[d] = started
            recent[d] = np.where(live_d, eff_d, 0.0)
            recent.pop(d - turn_step - 1, None)
            eff_prev = eff_d
            if d == 0:
                continue
            c_prev = np.maximum(c_mat[d - 1], 0.0)
            live_1 = mem_eff[d] | mem_eff[d - 1]
            if not live_1.any():
                continue
            dx1 = recent[d][live_1, :] - recent[d - 1][live_1, :]
            dx1 = np.where(fac_started[d - 1][None, :], dx1, 0.0)
            w1 = np.sqrt(w1_mult * c_prev[live_1])[:, None]
            part = (dx1 * w1).T @ (dx1 * w1)
            if turn_step > 1 and d >= turn_step:
                live_h = mem_eff[d] | mem_eff[d - turn_step]
                if live_h.any():
                    dxh = recent[d][live_h, :] - recent[d - turn_step][live_h, :]
                    dxh = np.where(fac_started[d - turn_step][None, :], dxh, 0.0)
                    wh = np.sqrt(wh_mult * c_prev[live_h])[:, None]
                    part = part + (dxh * wh).T @ (dxh * wh)
            omega_cum[d + 1] = part
            omega_days[d + 1] = 1
        del recent, eff_prev
        omega_cum = np.cumsum(omega_cum, axis=0)
        omega_days = np.cumsum(omega_days, axis=0)

    scores = np.full((n_dates, n_assets), np.nan, dtype=float)
    weights: dict = {}
    t_thresh = float(t_threshold)

    for t in range(0, n_dates, refit_every):
        last = t - horizon - lag - embargo
        if last < 0 or seen[last + 1] < min_train:
            continue
        if window is None:
            first = 0
        else:
            wanted = seen[last + 1] - int(window)
            first = int(np.searchsorted(seen, wanted, side="right") - 1) if wanted > 0 else 0
            first = max(first, 0)
            if seen[last + 1] - seen[first] < min_train:
                continue

        n_tr = int(seen[last + 1] - seen[first])
        g_mat = gram[last + 1] - gram[first]
        m_vec = moment[last + 1] - moment[first]
        if not float(np.trace(g_mat)) > 0.0:
            continue

        # Step 1: Causal Hansen-Hodrick overlapping-horizon t-statistics and soft-thresholded slope scaling
        mu_r = (slope_sum[last + 1] - slope_sum[first]) / float(n_tr)
        var_r = np.maximum((slope_sq[last + 1] - slope_sq[first]) / float(n_tr) - mu_r * mu_r, 0.0)
        hh_factor = float(min(horizon, n_tr)) / float(max(n_tr, 1))
        se_r = np.sqrt(np.maximum(var_r * hh_factor, 1e-18))
        has_var = np.diag(g_mat) > 1e-12
        t_stat = np.where(has_var, mu_r / se_r, 0.0)
        abs_t = np.abs(t_stat)

        if t_thresh > 0.0:
            with np.errstate(invalid="ignore", divide="ignore"):
                shrink = np.where(abs_t > t_thresh, 1.0 - (t_thresh / np.maximum(abs_t, 1e-12)), 0.0)
            s_vec = mu_r * shrink
        else:
            s_vec = mu_r.copy()
        s_vec = np.where(has_var & np.isfinite(s_vec), s_vec, 0.0)

        # Fallback when no single predictor clears t_threshold on short/pure-noise histories:
        # retain the top min(max(2 * K, 5), P_active) predictors by |t_stat| scaled by mu_r
        if np.count_nonzero(np.abs(s_vec) > 1e-15) == 0:
            active_idx = np.flatnonzero(has_var)
            if len(active_idx) == 0:
                continue
            k_keep = min(max(2 * n_components, 5), len(active_idx))
            top_local = active_idx[np.argsort(abs_t[active_idx])[::-1][:k_keep]]
            s_vec = np.zeros(n_factors, dtype=float)
            s_vec[top_local] = mu_r[top_local]
            if float(np.max(np.abs(s_vec))) <= 1e-18:
                s_vec[top_local] = 1.0

        s_max = float(np.max(np.abs(s_vec)))
        if s_max <= 1e-18:
            continue
        s_norm = s_vec / s_max

        # Step 2: Principal eigenvectors of the target-scaled Gram matrix S G_t S
        g_scaled = (s_norm[:, None] * g_mat) * s_norm[None, :]
        g_scaled = 0.5 * (g_scaled + g_scaled.T)
        evals, evecs = np.linalg.eigh(g_scaled)
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]
        pos_mask = evals > (1e-12 * max(float(evals[0]), 1e-30))
        k_eff = min(n_components, int(pos_mask.sum()))
        if k_eff < 1:
            continue
        u_k = evecs[:, :k_eff]
        b_map = s_norm[:, None] * u_k  # (P x k_eff) mapping Z -> supervised latent factors F = Z B

        # Step 3: Cost-aware ridge regression inside the k_eff-dimensional supervised subspace
        omega_pen = np.zeros((n_factors, n_factors), dtype=float)
        om_last = t - 1 - embargo
        if cost_scale > 0.0 and om_last >= 1:
            om_end = min(om_last + 1, n_dates)
            om_start = min(first, om_end)
            n_om = int(omega_days[om_end] - omega_days[om_start])
            if n_om >= 1:
                om_avg = (omega_cum[om_end] - omega_cum[om_start]) / float(n_om)
                omega_pen = cost_scale * float(n_tr) * 0.5 * (om_avg + om_avg.T)

        g_sub = b_map.T @ g_mat @ b_map
        g_sub = 0.5 * (g_sub + g_sub.T)
        m_sub = b_map.T @ m_vec
        om_sub = b_map.T @ omega_pen @ b_map
        om_sub = 0.5 * (om_sub + om_sub.T)
        sub_scale = max(float(np.trace(g_sub)) / float(k_eff), 1e-18)
        ridge_sub = (float(ridge) * sub_scale + 1e-12 * sub_scale) * np.eye(k_eff, dtype=float)

        theta = np.linalg.solve(g_sub + ridge_sub + om_sub, m_sub)
        beta = b_map @ theta
        weights[grid.dates[t]] = beta

        stop = min(t + refit_every, n_dates)
        block = np.nan_to_num(cube[t:stop].astype(float)) @ beta
        scores[t:stop] = np.where(scored[t:stop], block, np.nan)

    out = grid.long(scores, name)
    if return_weights:
        table = (
            pd.DataFrame.from_dict(weights, orient="index", columns=fac_cols)
            if weights
            else pd.DataFrame(columns=fac_cols)
        )
        table.index.name = "refit"
        return out, table
    return out


def _newey_west_psd_cov(series_mat: np.ndarray, max_lags: int) -> np.ndarray:
    """
    Bartlett-kernel Newey-West HAC covariance matrix of ``(T x K)`` demeaned return matrix ``series_mat``,
    projected onto the symmetric positive semi-definite cone.
    """
    n_obs, k_dim = series_mat.shape
    if n_obs <= 1:
        return np.eye(k_dim, dtype=float) * 1e-8
    xc = series_mat - np.mean(series_mat, axis=0, keepdims=True)
    denom = float(max(n_obs - 1, 1))
    cov = (xc.T @ xc) / denom
    lags = min(max(int(max_lags), 0), n_obs - 2)
    for lag_idx in range(1, lags + 1):
        w_b = 1.0 - float(lag_idx) / float(lags + 1)
        gamma_l = (xc[lag_idx:].T @ xc[:-lag_idx]) / denom
        cov = cov + w_b * (gamma_l + gamma_l.T)
    cov = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(cov)
    avg_d = max(float(np.mean(np.maximum(np.diag(cov), 0.0))), 1e-16)
    pos_evals = np.maximum(evals, 1e-10 * avg_d)
    out = (evecs * pos_evals[None, :]) @ evecs.T
    return 0.5 * (out + out.T)


def implementable_sdf_combination(
    factors: pd.DataFrame,
    returns: pd.Series,
    cost_bps: Union[float, pd.Series] = 10.0,
    horizon: int = 21,
    l2_penalty: float = 0.25,
    l1_penalty: float = 0.0,
    risk_aversion: float = 1.0,
    cost_aversion: float = 1.0,
    prior_shrinkage: float = 0.20,
    nw_lags: Optional[int] = None,
    transform: str = "rank",
    signs: Optional[Mapping[str, int]] = None,
    universe: Optional[pd.Series] = None,
    min_train: int = 252,
    max_train: Optional[int] = None,
    refit_every: int = 21,
    embargo: int = 1,
    min_features: Optional[int] = None,
    name: str = "implementable_sdf_combination",
    return_weights: bool = False,
    lag: int = 0,
    allow_closed_bars: int = 0,
) -> Union[pd.Series, Tuple[pd.Series, pd.DataFrame]]:
    """
    Walk-forward Implementable Characteristic Stochastic Discount Factor combiner
    (Kozak, Nagel and Santosh 2020, *Journal of Financial Economics*; Jensen, Kelly, Malamud and
    Pedersen 2024, *Review of Financial Studies*).

    Why this differs fundamentally from :func:`cost_aware_ridge_combination`:
    Rank-on-rank regression uses the cross-sectional rank Gram matrix ``sum_d Z_d' Z_d``, which assigns
    identical diagonal variance ``N / 12`` to every factor regardless of the time-series return variance
    of its managed portfolio — giving a characteristic with ``7x`` the portfolio return volatility (`49x`
    variance) nearly the same weight as a low-volatility factor. ``implementable_sdf_combination`` instead:

    1. Forms each characteristic's calendar-time ``horizon``-cohort managed long-short portfolio
       ``bar_W_{tau, k}`` (from signals strictly prior to ``tau - lag``) and records its realized daily
       return ``r_{F, tau, k} = bar_W_{tau, k}' r_tau``;
    2. Estimates the Newey-West HAC **factor-return covariance matrix** ``Sigma_{F, t}`` and mean
       ``mu_{F, t}`` strictly on purged bars ``tau <= t - embargo``;
    3. Applies Kozak-Nagel-Santosh (2020) **Principal-Component L1 + L2 shrinkage** in the eigenbasis of
       ``Sigma_{F, t}`` (soft-thresholding noisy minor PCs by ``l1_penalty * sqrt(d_j / T)`` and stabilizing
       denominators by ``l2_penalty * mean(d)``);
    4. Penalizes stock-level rebalance churn in exact per-bar return units via a calibrated smooth SOCP
       trade-cancellation norm ``cost_aversion * sqrt(b' Omega_{Delta F, t} b)`` solved by monotonically
       convergent IRLS, where negative off-diagonals of ``Omega_{Delta F, t}`` explicitly reward factor
       pairs whose stock-level trades cancel.
    """
    horizon, refit_every, embargo, lag, min_train = (
        int(horizon),
        int(refit_every),
        int(embargo),
        int(lag),
        int(min_train),
    )
    if horizon < 1 or refit_every < 1 or min_train < 2 or embargo < 0 or lag < 0:
        raise ValueError("horizon, refit_every >= 1, min_train >= 2, and embargo, lag >= 0 are required.")
    if float(l2_penalty) < 0.0 or float(l1_penalty) < 0.0 or float(cost_aversion) < 0.0:
        raise ValueError("l2_penalty, l1_penalty, and cost_aversion must be >= 0.")
    if float(risk_aversion) <= 0.0 or not np.isfinite(float(risk_aversion)):
        raise ValueError("risk_aversion must be finite and > 0.")
    w_prior = float(prior_shrinkage)
    if not (0.0 <= w_prior <= 1.0):
        raise ValueError("prior_shrinkage must lie in [0, 1].")
    t_mode = str(transform).lower().strip()
    if t_mode not in {"rank", "zscore", "raw"}:
        raise ValueError(f"transform must be 'rank', 'zscore', or 'raw', got {transform!r}.")

    grid = _Grid(factors.index)
    member = grid.flags(universe)
    fac_cols = list(factors.columns)
    sign_vec = _signs(fac_cols, signs)
    n_dates, n_assets = grid.shape
    n_factors = len(fac_cols)
    need = max(1, int(np.ceil(n_factors / 2.0))) if min_features is None else int(min_features)

    # Build unit-gross (or cross-sectionally centered) characteristic portfolio cube W (dates x assets x factors)
    w_cube = np.zeros((n_dates, n_assets, n_factors), dtype=float)
    fin_count = np.zeros((n_dates, n_assets), dtype=int)
    for k, col in enumerate(fac_cols):
        raw_w = grid.wide(factors[col].to_numpy(dtype=float))
        fin_k = member & np.isfinite(raw_w)
        fin_count += fin_k.astype(int)
        if t_mode == "rank":
            rk = cs_rank(raw_w, member)
            rk0 = np.where(np.isfinite(rk), rk, 0.0)
            gross = np.sum(np.abs(rk0), axis=1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                w_cube[:, :, k] = np.where(gross > 1e-12, 2.0 * rk0 / gross, 0.0)
        elif t_mode == "zscore":
            cnt = np.maximum(fin_k.sum(axis=1, keepdims=True), 1)
            mean_k = np.where(fin_k, raw_w, 0.0).sum(axis=1, keepdims=True) / cnt
            centered = np.where(fin_k, raw_w - mean_k, 0.0)
            var_k = np.sum(centered * centered, axis=1, keepdims=True) / cnt
            sd_k = np.sqrt(np.maximum(var_k, 1e-24))
            z_clip = np.where(fin_k & (var_k > 1e-24), np.clip(centered / sd_k, -3.0, 3.0), 0.0)
            z_mean = np.sum(z_clip, axis=1, keepdims=True) / cnt
            zc = np.where(fin_k, z_clip - z_mean, 0.0)
            gross = np.sum(np.abs(zc), axis=1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                w_cube[:, :, k] = np.where(gross > 1e-12, 2.0 * zc / gross, 0.0)
        else:  # "raw": centered characteristic portfolio preserving cross-sectional spread dispersion
            cnt = np.maximum(fin_k.sum(axis=1, keepdims=True), 1)
            mean_k = np.where(fin_k, raw_w, 0.0).sum(axis=1, keepdims=True) / cnt
            centered = np.where(fin_k, raw_w - mean_k, 0.0)
            w_cube[:, :, k] = np.where(cnt >= 2, centered / cnt, 0.0)

    scored = member & (fin_count >= need)

    # Strictly causal per-stock decimal one-way transaction cost matrix (dates x assets)
    if isinstance(cost_bps, pd.Series):
        c_wide = grid.wide(cost_bps.reindex(factors.index).to_numpy(dtype=float)) / 1e4
        c_wide = np.where(np.isfinite(c_wide), np.maximum(c_wide, 0.0), np.nan)
        c_ffill = pd.DataFrame(c_wide).ffill().to_numpy(dtype=float)
        c_mat = np.empty_like(c_ffill)
        running_med = 10.0 / 1e4
        for d in range(n_dates):
            row_c = c_ffill[d]
            fin_c = np.isfinite(row_c)
            fin_mem = fin_c & member[d]
            if fin_mem.any():
                running_med = float(np.median(row_c[fin_mem]))
            elif fin_c.any():
                running_med = float(np.median(row_c[fin_c]))
            c_mat[d] = np.where(fin_c, row_c, running_med)
    else:
        c_mat = np.full(grid.shape, max(float(cost_bps), 0.0) / 1e4, dtype=float)

    ret = grid.wide(returns.reindex(factors.index).to_numpy(dtype=float))
    ret_fin = np.isfinite(ret)
    ret0 = np.where(ret_fin, ret, 0.0)

    # Optional holiday carry on signal weights across up to allow_closed_bars closed exchange sessions
    allow = max(int(allow_closed_bars), 0)
    if allow > 0 and n_dates > 1:
        streak = np.zeros(n_assets, dtype=int)
        for d in range(1, n_dates):
            is_cl = ~ret_fin[d]
            streak = np.where(is_cl, streak + 1, 0)
            carry = is_cl & (streak <= allow) & (np.abs(w_cube[d]).sum(axis=1) <= 1e-15)
            if carry.any():
                w_cube[d, carry, :] = w_cube[d - 1, carry, :]
                scored[d, carry] = scored[d, carry] | scored[d - 1, carry]

    # Stream calendar-time horizon-cohort weights bar_W_tau = mean_{s=0..H-1} W_{tau - 1 - lag - s}
    # to compute realized daily factor returns r_F[tau] and L1-calibrated trade-cancellation matrix Omega[tau]
    fac_ret = np.full((n_dates, n_factors), np.nan, dtype=float)
    bar_valid = np.zeros(n_dates, dtype=bool)
    omega_cum = np.zeros((n_dates + 1, n_factors, n_factors), dtype=float)
    omega_days = np.zeros(n_dates + 1, dtype=int)

    shift = 1 + lag
    win_sum = np.zeros((n_assets, n_factors), dtype=float)
    win_cnt = np.zeros(n_factors, dtype=int)
    fac_active = (np.abs(w_cube).sum(axis=1) > 1e-12)  # (n_dates, n_factors)
    prev_cohort = np.zeros((n_assets, n_factors), dtype=float)
    prev_had_cohort = np.zeros(n_factors, dtype=bool)

    for tau in range(shift, n_dates):
        add_idx = tau - shift
        win_sum += w_cube[add_idx]
        win_cnt += fac_active[add_idx].astype(int)
        drop_idx = add_idx - horizon
        if drop_idx >= 0:
            win_sum -= w_cube[drop_idx]
            win_cnt -= fac_active[drop_idx].astype(int)

        has_c = win_cnt > 0
        if not has_c.any():
            prev_cohort.fill(0.0)
            prev_had_cohort[:] = False
            continue

        denom_c = np.maximum(win_cnt, 1).astype(float)[None, :]
        cohort_w = np.where(has_c[None, :], win_sum / denom_c, 0.0)

        if ret_fin[tau].any():
            live_r = ret_fin[tau][:, None]
            w_live = cohort_w * live_r
            r_row = (w_live * ret0[tau][:, None]).sum(axis=0)
            fac_ret[tau] = np.where(has_c, r_row, np.nan)
            bar_valid[tau] = True

        if float(cost_aversion) > 0.0 and tau > shift:
            both_active = has_c & prev_had_cohort
            if both_active.any():
                dw = np.where(both_active[None, :], cohort_w - prev_cohort, 0.0)
                c_prev = np.maximum(c_mat[tau - 1], 0.0)
                # Exact L1 per-factor decimal cost l_k = sum_i c_i |dw_{i,k}|
                l1_cost = (c_prev[:, None] * np.abs(dw)).sum(axis=0)
                dw_c = dw * c_prev[:, None]
                q_raw = dw_c.T @ dw_c
                q_diag = np.diag(q_raw)
                scale_c = np.where(q_diag > 1e-30, l1_cost / np.sqrt(np.maximum(q_diag, 1e-30)), 0.0)
                om_tau = (scale_c[:, None] * q_raw) * scale_c[None, :]
                omega_cum[tau + 1] = 0.5 * (om_tau + om_tau.T)
                omega_days[tau + 1] = 1

        prev_cohort[:] = cohort_w
        prev_had_cohort[:] = has_c

    omega_cum = np.cumsum(omega_cum, axis=0)
    omega_days = np.cumsum(omega_days, axis=0)
    seen = np.concatenate([[0], np.cumsum(bar_valid.astype(int))])
    eff_nw_lags = min(max(horizon // 4, 2), 10) if nw_lags is None else max(int(nw_lags), 0)

    scores = np.full((n_dates, n_assets), np.nan, dtype=float)
    weights: Dict[Any, np.ndarray] = {}

    for t in range(0, n_dates, refit_every):
        last_tau = t - embargo
        if last_tau < shift:
            continue
        first_tau = shift
        if max_train is not None:
            wanted = seen[last_tau + 1] - int(max_train)
            first_tau = max(shift, int(np.searchsorted(seen, wanted, side="right") - 1) if wanted > 0 else shift)

        n_tr = int(seen[last_tau + 1] - seen[first_tau])
        if n_tr < min_train:
            continue

        r_win = fac_ret[first_tau : last_tau + 1]
        valid_rows = bar_valid[first_tau : last_tau + 1]
        r_win = r_win[valid_rows]
        obs_per_fac = np.isfinite(r_win).sum(axis=0)
        active = obs_per_fac >= max(min_train // 2, 10)
        if not active.any():
            continue

        act_idx = np.flatnonzero(active)
        k_act = len(act_idx)
        r_act = np.where(np.isfinite(r_win[:, act_idx]), r_win[:, act_idx], 0.0)
        mu_hat = np.nanmean(r_win[:, act_idx], axis=0)
        mu_hat = np.where(np.isfinite(mu_hat), mu_hat, 0.0)

        sigma_f = _newey_west_psd_cov(r_act, max_lags=eff_nw_lags)
        var_diag = np.maximum(np.diag(sigma_f), 1e-18)
        sd_diag = np.sqrt(var_diag)
        mean_var = max(float(np.mean(var_diag)), 1e-18)

        # Oriented equal-Sharpe Empirical-Bayes prior in return units: mu_prior_k = sr_+ * sign_k * sigma_{F,k}
        s_act = sign_vec[act_idx]
        if w_prior > 0.0:
            sr_oriented = (s_act * mu_hat) / sd_diag
            sr_plus = max(float(np.median(sr_oriented)), 0.0)
            mu_prior = sr_plus * s_act * sd_diag
            mu_blend = (1.0 - w_prior) * mu_hat + w_prior * mu_prior
        else:
            mu_blend = mu_hat.copy()

        # Kozak-Nagel-Santosh (2020) Principal-Component L1 soft-thresholding in eigenbasis of Sigma_F
        evals, evecs = np.linalg.eigh(sigma_f)
        evals = np.maximum(evals, 1e-10 * mean_var)
        if float(l1_penalty) > 0.0:
            pc_mu = evecs.T @ mu_blend
            pc_se = np.sqrt(evals / float(max(n_tr, 1)))
            pc_shrunk = np.sign(pc_mu) * np.maximum(np.abs(pc_mu) - float(l1_penalty) * pc_se, 0.0)
            mu_eff = evecs @ pc_shrunk
        else:
            mu_eff = mu_blend

        gamma = float(risk_aversion)
        med_var = max(float(np.median(var_diag)), 1e-18)
        # Variance-preserving diagonal ridge (EPO / correlation shrinkage): shrinks noisy off-diagonal factor
        # correlations by 1 / (1 + l2_penalty) and guarantees full rank K >> T without distorting relative
        # factor variances toward homoscedasticity when one factor is 7x more volatile than another.
        reg_diag = float(l2_penalty) * var_diag + 1e-6 * min(float(l2_penalty), 1.0) * med_var + 1e-12 * med_var
        a_base = gamma * (sigma_f + np.diag(reg_diag))

        n_om = int(omega_days[last_tau + 1] - omega_days[first_tau])
        if float(cost_aversion) > 0.0 and n_om >= 1:
            om_full = (omega_cum[last_tau + 1] - omega_cum[first_tau]) / float(n_om)
            om_act = 0.5 * (om_full[np.ix_(act_idx, act_idx)] + om_full[np.ix_(act_idx, act_idx)].T)
            # Both Sigma_F and om_act have exact (decimal return / bar)^2 units (diag(om_act)_k == E[TC_k]^2),
            # yielding an exact closed-form SPD solve without dead-zone collapse or magic constants (JKMP 2024).
            b_act = np.linalg.solve(a_base + float(cost_aversion) * om_act, mu_eff)
        else:
            b_act = np.linalg.solve(a_base, mu_eff)

        beta = np.zeros(n_factors, dtype=float)
        beta[act_idx] = b_act
        weights[grid.dates[t]] = beta

        stop = min(t + refit_every, n_dates)
        block = np.tensordot(w_cube[t:stop], beta, axes=([2], [0]))
        scores[t:stop] = np.where(scored[t:stop], block, np.nan)

    out = grid.long(scores, name)
    if return_weights:
        table = (
            pd.DataFrame.from_dict(weights, orient="index", columns=fac_cols)
            if weights
            else pd.DataFrame(columns=fac_cols)
        )
        table.index.name = "refit"
        return out, table
    return out



