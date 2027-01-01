"""
The mosaic permutation test: are the residuals of a factor model independent across assets?

A factor model says that what its factors leave of the returns is specific to each asset. The usual checks
of that claim (the correlations of the regression residuals, their largest eigenvalue) have no
distribution to be read against: residuals of one cross-sectional regression are correlated by
construction, and returns have fat tails and volatilities that drift. **Spector, Barber, Hastie, Kahn &
Candès (2024)** give a test that is exact in finite samples. The panel of returns is cut into tiles, a
batch of consecutive dates by a group of assets, and the residuals of each tile are estimated from its own
assets only. Under the null hypothesis the tiles of one batch are then independent of each other, so the
dates of each tile can be shuffled separately without changing the distribution of the whole. Whatever
statistic is computed on the residuals, its rank among the values on shuffled copies is a valid p-value.

`mosaic_residuals` builds the residuals and `mosaic_permutation_test` reads them.

The exposures of a tile must not change inside it, and must owe nothing to the returns of the tile. A
model with daily exposures is therefore tested as the model that reads its exposures at the close before a
batch and holds them through it: what the exposures move by inside the batch counts against it, so the
batches of such a model are best two bars long. The paper's remedy for exposures that change at every
observation (its section 5.3: the exposures of two neighbouring bars side by side) is not offered here,
because it needs exposures that are given from outside. The styles of an equity model are not: size,
value, momentum, reversal and any sensitivity estimated from returns move with the return of the day, so
the exposures of the second bar of a tile would contain the specific returns of the first, and the
regression would take those out of the first bar's residuals (on a simulated model that is right, with
one exposure that follows the price, that variant refuses it 25 times in 30 at the 5% level).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import linalg, stats

__all__ = ["MOSAIC_STATISTICS", "mosaic_residuals", "mosaic_permutation_test"]

#: Names `mosaic_permutation_test(statistic=...)` accepts.
MOSAIC_STATISTICS = ("mean_max_corr", "max_corr_quantile", "top_eigenvalue")
_TIE = 1e-9          # relative margin within which a shuffled statistic equals the observed one
_EXACT = 1e-10       # a residual this small next to the returns of its tile is the rounding of an exact fit

Exposures = Union[pd.DataFrame, Mapping[Any, pd.DataFrame], Callable[[pd.Timestamp], pd.DataFrame], Any]


def _exposure_reader(exposures: Exposures) -> Callable[[pd.Timestamp], pd.DataFrame]:
    """A function `date -> exposures (assets x factors) known at the close of the date`, from any accepted form."""
    if isinstance(exposures, pd.DataFrame):
        return lambda date: exposures
    if hasattr(exposures, "exposures") and hasattr(exposures, "factors_"):          # a fitted FactorRiskModel
        return exposures.exposures
    if callable(exposures):
        return exposures
    if isinstance(exposures, Mapping):
        by_date = {pd.Timestamp(key): value for key, value in exposures.items()}
        keys = pd.DatetimeIndex(sorted(by_date))

        def latest(date: pd.Timestamp) -> pd.DataFrame:
            at = int(keys.searchsorted(date, side="right")) - 1
            if at < 0:
                raise ValueError(f"No exposures on or before {date.date()}.")
            return by_date[keys[at]]

        return latest
    raise TypeError("exposures must be a fitted FactorRiskModel, a DataFrame, a mapping of dates to DataFrames or a callable.")


def mosaic_residuals(
    returns: pd.DataFrame,
    exposures: Exposures,
    batch: int = 10,
    n_groups: Optional[int] = None,
    weights: Optional[pd.DataFrame] = None,
    universe: Optional[pd.DataFrame] = None,
    start: Optional[Any] = None,
    end: Optional[Any] = None,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Residuals of a factor model, estimated tile by tile for the mosaic permutation test.

    The dates are cut into consecutive batches of ``batch`` bars. In each batch the assets are split at
    random into ``n_groups`` groups, and the returns of each group are regressed, date by date, on the
    exposures of that group alone. A tile is one batch of one group. Its residuals are a fixed linear
    map of the specific returns of its own assets, which is what the test needs: under the null
    hypothesis the tiles of a batch are independent, and shuffling the dates of one of them changes
    nothing.

    Parameters
    ----------
    returns : pd.DataFrame
        Wide realised returns (dates x assets).
    exposures : FactorRiskModel, pd.DataFrame, mapping or callable
        The exposures of the model that is tested: a fitted :class:`~factorlab.risk.FactorRiskModel`
        (its ``exposures(date)``), one DataFrame (assets x factors) for exposures that never change,
        a mapping of dates to such DataFrames (the latest one not after the date is used) or a
        callable ``date -> DataFrame``. They are read once per batch, at the close of the last date
        before the batch, and held through it: the test needs the exposures of a tile to be fixed
        and to owe nothing to its returns. The model tested is therefore the one that refreshes its
        exposures every ``batch`` bars. If the real exposures move inside a batch, what they move
        by counts against the model, and a rejection no longer says that a factor is missing.
    batch : int
        Bars per batch, at least 2. Use the pace at which the exposures are refreshed (the paper has
        weekly exposures and batches of a week at most), and 2 for a model with daily exposures:
        the exposures held are then one bar old on every second bar and never older. Short batches
        also ask less of the residuals, which must be exchangeable within a batch (their volatility
        may differ from one batch to the next). Their price: a shuffle of a tile of two bars leaves
        it as it was half of the time, so the copies keep half of what the tiles share, and
        ``excess`` in :func:`mosaic_permutation_test` reads about half of what long tiles would
        show. The p-value is valid for every length.
    n_groups : int, optional
        Groups per batch, at least 2. Default ``max(2, n_assets // (5 * n_factors))``, the paper's
        choice: each group then has about five assets per factor, and a regression within a group
        costs a fifth of the variance of its residuals.
    weights : pd.DataFrame, optional
        Regression weights (dates x assets), read like the exposures at the close before the batch,
        for example the inverse of the model's specific variances. Default: equal weights. Any
        weights known before the batch keep the test exact; good ones make it more powerful.
    universe : pd.DataFrame, optional
        Boolean (dates x assets): the assets that take part in a batch are those marked at the close
        before it.
    start, end : date-like, optional
        First and last date of the returns to use. The dates left over after the last whole batch
        are not used.
    seed : int
        Seed of the random split into groups.

    Returns
    -------
    pd.DataFrame
        Residuals (dates x assets), ``nan`` where an asset is in no tile: it had no exposures at the
        start of the batch, it was outside the universe, or one of its returns in the batch is
        missing. Zero where the exposures fit an asset exactly, as they do a stock that is alone in its
        industry within its group. ``.attrs["tiles"]`` has one row per tile (``batch``, ``group``, ``first``, ``last``,
        ``known``, ``n_assets``, ``rank``), ``.attrs["batch"]`` the batch number of every date,
        ``.attrs["groups"]`` the group of every asset in every batch (batches x assets, -1 for none)
        and ``.attrs["bars"]`` the batch length. :func:`mosaic_permutation_test` reads them.

    Raises
    ------
    ValueError
        If a group would have too few assets to leave residuals (fewer than two more than the rank of
        its exposures): use fewer groups, fewer factors or more assets. If the exposures of a date list
        an asset twice: its return would enter two tiles that the test takes as independent.

    Notes
    -----
    The regressions are not regularized, on purpose. A ridge penalty or a robust loss would leave a
    trace of the factors in the residuals, and the residuals of two tiles would no longer be
    independent under the null hypothesis.

    Examples
    --------
    >>> residuals = mosaic_residuals(returns, model, batch=2, start="2016-01-01")        # doctest: +SKIP
    >>> mosaic_permutation_test(residuals, "top_eigenvalue")                              # doctest: +SKIP
    """
    if int(batch) < 2:
        raise ValueError("batch must be at least 2 bars: a tile of one date has nothing to shuffle.")
    if n_groups is not None and int(n_groups) < 2:
        raise ValueError("n_groups must be at least 2: the test compares tiles of the same batch.")
    batch = int(batch)
    values = returns.sort_index()
    dates = values.index
    first = 1 if start is None else max(1, int(dates.searchsorted(pd.Timestamp(start), side="left")))
    last = len(dates) if end is None else int(dates.searchsorted(pd.Timestamp(end), side="right"))
    n_batches = (last - first) // batch
    if n_batches < 1:
        raise ValueError(f"Fewer than {batch} dates between start and end after the first date of the returns.")
    rows = np.arange(first, first + n_batches * batch)
    assets = values.columns
    Y = values.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    read = _exposure_reader(exposures)
    resid = np.full((len(rows), len(assets)), np.nan)
    groups = np.full((n_batches, len(assets)), -1, dtype=np.int32)
    tiles: List[Dict[str, Any]] = []
    for b in range(n_batches):
        lo = first + b * batch
        known = dates[lo - 1]
        frame = read(known)
        if frame.index.has_duplicates:
            twice = frame.index[frame.index.duplicated()].unique()
            raise ValueError(f"The exposures of {known.date()} list {len(twice)} asset(s) more than once: {list(twice[:5])}.")
        pos = assets.get_indexer(frame.index)
        frame, pos = frame[pos >= 0], pos[pos >= 0]
        block = Y[lo:lo + batch][:, pos]
        ok = np.isfinite(block).all(axis=0) & np.isfinite(frame.to_numpy(dtype=float)).all(axis=1)
        if universe is not None:
            member = universe.reindex(index=[known], columns=assets[pos]).iloc[0]
            ok &= member.astype("boolean").fillna(False).to_numpy(dtype=bool)
        w = None
        if weights is not None:
            w = weights.reindex(index=[known], columns=assets[pos]).to_numpy(dtype=float)[0]
            ok &= np.isfinite(w) & (w > 0.0)
        pos, block = pos[ok], block[:, ok]
        L = frame.to_numpy(dtype=float)[ok]
        L = L[:, np.abs(L).sum(axis=0) > 0.0]
        if w is not None:
            w = np.sqrt(w[ok])
        m = len(pos)
        rank = int(np.linalg.matrix_rank(L)) if L.size else 0
        D = int(n_groups) if n_groups is not None else max(2, m // (5 * max(rank, 1)))
        if m == 0:
            raise ValueError(
                f"Batch starting {dates[lo].date()}: no asset has exposures on {known.date()}, a place in the universe "
                "that day and every return of the batch. Start later, or check the universe and the exposures."
            )
        if m // D < rank + 2:
            raise ValueError(
                f"Batch starting {dates[lo].date()}: {m} assets in {D} groups leave {m // D} per group for exposures of "
                f"rank {rank}. A group needs at least {rank + 2} assets; use fewer groups, fewer factors or more assets."
            )
        code = rng.permutation(m) % D
        groups[b, pos] = code
        for g in range(D):
            sel = np.flatnonzero(code == g)
            Lg, Yg = L[sel], block[:, sel].T                                  # assets x factors, assets x dates
            keep = np.abs(Lg).sum(axis=0) > 0.0
            Lg = Lg[:, keep]
            if w is None:
                coef = np.linalg.lstsq(Lg, Yg, rcond=None)[0]
            else:
                coef = np.linalg.lstsq(Lg * w[sel, None], Yg * w[sel, None], rcond=None)[0]
            left = Yg - Lg @ coef
            # An asset the exposures fit exactly (alone in its industry within the group) leaves no residual, only
            # rounding of 1e-16 that differs from machine to machine. It is written as the zero it is, or the test
            # would scale it up to an asset like any other.
            exact = np.sqrt((left ** 2).mean(axis=1)) <= _EXACT * np.sqrt((Yg ** 2).mean())
            left[exact] = 0.0
            resid[b * batch:(b + 1) * batch, pos[sel]] = left.T
            tiles.append({"batch": b, "group": g, "first": dates[lo], "last": dates[lo + batch - 1], "known": known,
                          "n_assets": len(sel), "rank": int(np.linalg.matrix_rank(Lg)) if Lg.size else 0})
    out = pd.DataFrame(resid, index=dates[rows], columns=assets)
    out.attrs["tiles"] = pd.DataFrame(tiles)
    out.attrs["batch"] = pd.Series(np.repeat(np.arange(n_batches), batch), index=dates[rows], name="batch")
    out.attrs["groups"] = pd.DataFrame(groups, index=pd.Index(np.arange(n_batches), name="batch"), columns=assets)
    out.attrs["bars"] = batch
    return out


def _whole_batches(residuals: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    The rows of ``residuals`` that make whole batches, and the group of every asset in each of these batches.

    The tiles are found by label, not by position: pandas keeps ``attrs`` on a slice of a frame, so the frame may
    hold some of the assets or some of the dates the tiles were made for.
    """
    bars, batch, groups = int(residuals.attrs["bars"]), residuals.attrs["batch"], residuals.attrs["groups"]
    if residuals.columns.has_duplicates or not residuals.columns.isin(groups.columns).all():
        raise ValueError("residuals has assets that mosaic_residuals did not put into tiles, or an asset twice.")
    if residuals.index.has_duplicates or not residuals.index.isin(batch.index).all():
        raise ValueError("residuals has dates that mosaic_residuals did not put into tiles, or a date twice.")
    number = batch.reindex(residuals.index).to_numpy()
    if len(number):
        # a slice of the dates may begin and end inside a batch: that batch is left out
        use = np.ones(len(number), dtype=bool)
        for edge in (number[0], number[-1]):
            if (number == edge).sum() < bars:
                use[number == edge] = False
        residuals, number = residuals.loc[use], number[use]
    if len(number) == 0:
        raise ValueError(f"residuals has no whole batch of {bars} bars.")
    whole = len(number) % bars == 0 and bool((number == np.repeat(number[::bars], bars)).all())
    if not whole or not bool((np.diff(number[::bars]) > 0).all()):
        raise ValueError(f"the dates of residuals must be whole batches of {bars} bars in their order: a tile that lost some of "
                         "its dates cannot be shuffled as one.")
    return residuals, groups.loc[number[::bars], residuals.columns].to_numpy()


def _correlations(Z: np.ndarray, pairs: np.ndarray, valid: np.ndarray) -> np.ndarray:
    C = (Z.T @ Z) / pairs
    C[~valid] = 0.0
    return C


def _statistic(name: Union[str, Callable[[np.ndarray], float]], C: np.ndarray, quantile: float) -> float:
    if callable(name):
        return float(name(C))
    if name == "top_eigenvalue":
        p = C.shape[0]
        return float(linalg.eigh(C, eigvals_only=True, subset_by_index=[p - 1, p - 1], check_finite=False)[0]) / p
    A = np.abs(C)
    np.fill_diagonal(A, 0.0)
    best = A.max(axis=1)
    return float(best.mean()) if name == "mean_max_corr" else float(np.quantile(best, quantile))


def mosaic_permutation_test(
    residuals: pd.DataFrame,
    statistic: Union[str, Callable[[np.ndarray], float]] = "mean_max_corr",
    n_permutations: int = 500,
    window: Optional[int] = None,
    step: Optional[int] = None,
    quantile: float = 0.9,
    min_share: float = 0.5,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Exact test of the hypothesis that the specific returns of a factor model are independent across assets.

    ``residuals`` come from :func:`mosaic_residuals`. The statistic is computed on them and on
    ``n_permutations`` copies in which the dates of every tile have been shuffled, each tile on its
    own. If the model's specific returns are independent across assets, and those of one asset
    exchangeable within a batch, the copies have the distribution of the original, so the share of
    them that reach its statistic is a p-value, valid for any number of assets and dates, any tails
    and any statistic (**Spector, Barber, Hastie, Kahn & Candès 2024**, theorem 3.2). What the test
    rejects is common movement between assets of different groups; what it cannot see is a
    correlation inside a group, which the shuffle keeps.

    Parameters
    ----------
    residuals : pd.DataFrame
        The frame :func:`mosaic_residuals` returned, with its ``attrs``, or a part of it: some of the
        assets (``residuals[names]``) or a stretch of the dates (``residuals.loc["2020":]``; a batch
        that is cut at either end is left out).
    statistic : str or callable
        ``"mean_max_corr"`` (default): the mean over the assets of the largest absolute correlation
        each has with another asset, the paper's statistic, sensitive to pairs and small clusters
        that move together. ``"max_corr_quantile"``: the ``quantile`` of those largest correlations
        instead of their mean, for the case where few assets are concerned. ``"top_eigenvalue"``:
        the largest eigenvalue of the correlation matrix over the number of assets, the share of
        the residual variance on its first principal component, sensitive to a weak factor that
        touches many assets, which the pairwise statistics miss. Or a callable that takes the
        correlation matrix (assets x assets, zero where two assets share too few dates) and returns
        a number that is larger when the residuals depend on each other more. The number must be
        finite: the diagonal of the matrix is 1, which Fisher's z, for one, turns into infinity.
    n_permutations : int
        Shuffled copies. The smallest p-value is ``1 / (n_permutations + 1)``.
        A copy whose statistic equals the observed one (to nine digits) counts as reaching it.
    window : int, optional
        Bars per test, rounded down to whole batches. Default: one test on all the residuals. With a
        window the test is repeated on rolling windows, which shows when a model was missing
        something; the p-values of overlapping windows are not independent, and the lowest of many
        is not a p-value.
    step : int, optional
        Bars between the ends of two windows (default: ``window``, windows that do not overlap).
    quantile : float
        For ``"max_corr_quantile"``.
    min_share : float
        An asset takes part in a window if it has a residual on this share of its dates, and a pair
        of assets counts if they share that many.
    seed : int
        Seed of the shuffles.

    Returns
    -------
    pd.DataFrame
        One row per window, indexed by its last date: ``statistic``, ``null_mean``, ``null_q95``
        (mean and 95% quantile of the statistic on the shuffled copies), ``excess`` (how far the
        statistic is above ``null_mean``, as a share of its size: how far the residuals are from
        independent, in units that compare across models of the same panel; ``nan`` when
        ``null_mean`` is zero), ``p_value``, ``z_score`` (the normal quantile of
        ``1 - p_value``, zero when the p-value is above a half), ``n_dates`` and ``n_assets``.
        ``.attrs["null"]`` holds the shuffled statistics (windows x copies).

    Notes
    -----
    Choose the statistic before looking: the p-value of the best of several is not valid. A
    rejection says the residuals of the tested model co-move, with exposures held through each
    batch; it does not name the missing factor. To ask whether a candidate factor is the missing one,
    test the model with it and compare ``excess``.

    Examples
    --------
    >>> residuals = mosaic_residuals(returns, model, start="2016-01-01")                 # doctest: +SKIP
    >>> mosaic_permutation_test(residuals, "top_eigenvalue", window=252)[["excess", "p_value"]]   # doctest: +SKIP
    """
    for key in ("batch", "groups", "bars"):
        if key not in residuals.attrs:
            raise ValueError("residuals must be the frame mosaic_residuals returned, with its attrs (a frame built "
                             "again from its values has lost them).")
    if not callable(statistic) and statistic not in MOSAIC_STATISTICS:
        raise ValueError(f"statistic must be one of {MOSAIC_STATISTICS} or a callable, got {statistic!r}.")
    if int(n_permutations) < 1:
        raise ValueError("n_permutations must be at least 1.")
    if not 0.0 < float(min_share) <= 1.0:
        raise ValueError("min_share must be in (0, 1].")
    bars = int(residuals.attrs["bars"])
    residuals, codes_all = _whole_batches(residuals)
    E_all = residuals.to_numpy(dtype=float)
    n_batches = codes_all.shape[0]
    per_window = n_batches if window is None else int(window) // bars
    if per_window < 1:
        raise ValueError(f"window must be at least one batch ({bars} bars).")
    if per_window > n_batches:
        raise ValueError(f"window ({window} bars) is longer than the residuals ({n_batches * bars} bars).")
    per_step = per_window if step is None else max(1, int(step) // bars)
    rng = np.random.default_rng(seed)
    R = int(n_permutations)
    records: List[Dict[str, Any]] = []
    null_rows: List[np.ndarray] = []
    for stop in range(per_window, n_batches + 1, per_step):
        lo = stop - per_window
        E = E_all[lo * bars:stop * bars]
        codes = codes_all[lo:stop]
        have = np.isfinite(E)
        # an asset whose residuals are all zero (the exposures fit it exactly) has no correlation with any other
        cols = np.flatnonzero((have.mean(axis=0) >= float(min_share)) & (np.where(have, E, 0.0) != 0.0).any(axis=0))
        if len(cols) < 3:
            raise ValueError("Fewer than three assets have residuals on enough dates of a window.")
        E, have, codes = E[:, cols], have[:, cols], codes[:, cols]
        count = have.sum(axis=0)
        mean = np.where(have, E, 0.0).sum(axis=0) / count
        Z = np.where(have, E - mean, 0.0)
        scale = np.sqrt((Z ** 2).sum(axis=0) / count)
        Z = Z / np.where(scale > 0.0, scale, 1.0)
        M = have.astype(float)
        pairs = M.T @ M
        valid = pairs >= float(min_share) * E.shape[0]
        pairs = np.where(valid, pairs, 1.0)
        observed = _statistic(statistic, _correlations(Z, pairs, valid), quantile)
        # Shuffle the dates of every tile on its own: one permutation of the batch's rows per (batch, group).
        n_groups = int(codes.max()) + 1
        ext = np.where(codes < 0, n_groups, codes)                       # assets in no tile keep their rows (all nan)
        starts = (np.arange(per_window) * bars)[:, None, None]
        identity = np.broadcast_to(np.arange(bars), (per_window, 1, bars))
        batch_index = np.arange(per_window)[:, None]
        null = np.empty(R)
        for r in range(R):
            perms = np.argsort(rng.random((per_window, n_groups, bars)), axis=2)
            source = np.concatenate([perms, identity], axis=1)[batch_index, ext]          # batches x assets x bars
            index = (source.transpose(0, 2, 1) + starts).reshape(per_window * bars, len(cols))
            null[r] = _statistic(statistic, _correlations(np.take_along_axis(Z, index, axis=0), pairs, valid), quantile)
        if not (np.isfinite(observed) and np.isfinite(null).all()):
            raise ValueError(f"The statistic is not finite in the window that ends on {pd.Timestamp(residuals.index[stop * bars - 1]).date()}: "
                             "no p-value can be read from it. The diagonal of the correlation matrix is 1.")
        null_mean = float(null.mean())
        # A copy that equals the statistic counts as reaching it. Rows in another order sum to the same number only up
        # to rounding, so equal is read with a margin far above rounding and far below any difference that matters.
        p_value = (1.0 + float((null >= observed - _TIE * abs(observed)).sum())) / (R + 1.0)
        records.append({
            "date": residuals.index[stop * bars - 1], "statistic": observed, "null_mean": null_mean,
            "null_q95": float(np.quantile(null, 0.95)), "excess": (observed - null_mean) / abs(null_mean) if null_mean else np.nan,
            "p_value": p_value, "z_score": max(0.0, float(stats.norm.ppf(1.0 - p_value))),
            "n_dates": int(E.shape[0]), "n_assets": int(len(cols)),
        })
        null_rows.append(null)
    out = pd.DataFrame.from_records(records).set_index("date")
    out.attrs["null"] = pd.DataFrame(np.vstack(null_rows), index=out.index)
    out.attrs["statistic"] = statistic if isinstance(statistic, str) else getattr(statistic, "__name__", "callable")
    return out
