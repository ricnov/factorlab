"""
Teach a model what the portfolio will earn, and hold the portfolio the model was taught on.

A model that ranks stocks is usually trained on one thing and paid for another. The label is the rank of the
stock's raw return, part of which is the market acting through beta (a tenth of the differences between the
stocks in an average month, a quarter on a day the market moves by 3%); the portfolio is a fifth of the list
bought and a fifth sold, whose risk doubles in a crisis and whose beta drifts with the names in it. This module
puts label and portfolio on the same footing, with the exposures and specific variances of a fitted
:class:`~factorlab.risk.factor_model.FactorRiskModel`.

Write ``G`` for the exposures of the stocks to the factors to hedge (the market and beta by default), ``D``
for their specific variances, and ``P`` for the projection that removes ``D^(-1/2) G``. Then

* the label is ``z = P D^(-1/2) r``, the return with the hedge factors taken out, in units of the stock's own
  risk (:func:`hedged_labels`);
* the portfolio of a score ``s`` is ``w = D^(-1/2) P s`` (:func:`hedged_portfolio_weights`).

``P`` is symmetric, so ``w'r = s'z``: what the portfolio earns is the covariance of the score with the label, and
a least-squares fit of ``z`` maximises the profit of the portfolio for a given size of score. That is exact for
the two maps; the functions also rescale every day and cut extreme values, which keeps the sign and nearly all
of the correlation. ``G'w = 0``: the portfolio has no exposure to the hedge factors.

The two maps are those of a generalised least squares regression in which the covariance between stocks comes
from the hedge factors only. Kozak and Nagel (2023) show that the portfolios of a regression with the full
covariance matrix span the stochastic discount factor when expected returns are linear in the characteristics.
Hedging market and beta goes part of the way there. Hedging every risk factor is possible (``hedge="all"``)
but not the default: the styles of a risk model are also where much of the expected return sits.

Three more pieces make the effect of every choice visible:

:func:`constant_risk_weights`
    any table of weights, each day resized to the same forecast volatility (Barroso and Santa-Clara 2015), with
    the full risk model rather than the portfolio's own past. Moreira and Muir (2017) scale by the inverse of the
    variance instead.
:func:`design_ladder`
    the same scores through six portfolios, each of which changes one thing: rank weights, the same at constant
    risk, hedged, sized by specific risk, built from the size of the scores instead of their ranks, and traded
    part of the way every day (Garleanu and Pedersen 2013). Every step comes with a paired test.
:func:`~factorlab.research.factor_combination.walk_forward_combination` with ``target=``
    fits any scikit-learn regressor, or the closed-form ridge, on the labels made here.

Nothing here uses a value that was not known at the close of the day: exposures, specific variances and the
factor covariance of date ``t`` come from the model's forecasts at ``t``, and a label of date ``t`` is only
known ``lag + horizon`` bars later, which the walk-forward fit accounts for.

References
----------
Barroso, P., and Santa-Clara, P. (2015). Momentum has its moments. Journal of Financial Economics 116(1).
Garleanu, N., and Pedersen, L. H. (2013). Dynamic trading with predictable returns and transaction costs. Journal
of Finance 68(6).
Kozak, S., and Nagel, S. (2023). When do cross-sectional asset pricing factors span the stochastic discount
factor? NBER Working Paper 31275.
Moreira, A., and Muir, T. (2017). Volatility-managed portfolios. Journal of Finance 72(4).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.factors.analysis.net_of_cost import factor_portfolio_weights, net_portfolio_returns
from factorlab.factors.library.equity._wide import cs_rank
from factorlab.research.factor_combination import _forward_log_return, _Grid
from factorlab.research.overfitting import TrialRegistry, sharpe_difference_test

__all__ = ["hedged_labels", "hedged_portfolio_weights", "constant_risk_weights", "design_ladder", "DesignLadder",
           "LADDER_RUNGS"]

LADDER_RUNGS = ("rank weights", "constant risk", "hedged", "specific risk", "score size", "slow trading")

_STEP_TEXT = {
    "constant risk": "resize each day's portfolio to the same forecast volatility",
    "hedged": "take the hedge factors out of the weights",
    "specific risk": "size the positions by specific risk",
    "score size": "keep the size of the scores instead of their ranks",
    "slow trading": "trade a share of the gap every day instead of holding cohorts",
}
_TRANSFORMS = ("zscore", "rank", "none")


def _hedge_columns(risk_model: Any, hedge: Union[None, str, Sequence[str]]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Positions of the hedge factors among the model's factors, and which of them must be measured on a date.

    Factors are given by name or by kind (``"industry"``). One asked for by name must have exposures, unless it is a
    group of stocks, which may have no member on a date. One that comes with its kind may still be waiting for its
    history: the model then gives it no exposure and no risk.
    """
    names = [str(f) for f in risk_model.factors_]
    kinds = {str(k): [str(f) for f in v] for k, v in (getattr(risk_model, "factor_groups_", None) or {}).items()}
    groups = {f for kind in ("industry", "country") for f in kinds.get(kind, [])}
    required: Dict[int, bool] = {}
    if isinstance(hedge, str):
        hedge = [hedge]
    for item in hedge if hedge is not None else []:
        if item in names:
            required[names.index(item)] = item not in groups
        elif item == "all" or kinds.get(item):
            for f in names if item == "all" else kinds[item]:
                required.setdefault(names.index(f), False)
        else:
            raise ValueError(f"hedge: the risk model has no factor or kind of factor {item!r}. Its factors are {names}"
                             + (f" and its kinds {sorted(k for k, v in kinds.items() if v)}." if kinds else "."))
    cols = np.array(sorted(required), dtype=int)
    return cols, np.array([required[c] for c in cols], dtype=bool)


def _measured(exposures: np.ndarray, required: np.ndarray) -> bool:
    """
    False when a factor that must be hedged has exposures for less than half of the stocks. A style is 0 for a stock
    until its window is full (beta needs months of returns), and a label or a portfolio would only look hedged.
    """
    return bool((np.mean(exposures[:, required] != 0.0, axis=0) >= 0.5).all())


def _check_event_horizon(risk_model: Any, bars: int, what: str) -> None:
    own = getattr(risk_model, "horizon", None)
    if getattr(risk_model, "event_col", None) is not None and own is not None and int(own) != int(bars):
        warnings.warn(
            f"The risk model knows the calendar of events (event_col) and its specific variances are forecasts for {int(own)} bars, but "
            f"{what} covers {int(bars)}: a stock with an event tomorrow is treated as if every bar were an event. Fit the model with "
            f"horizon={int(bars)}.", RuntimeWarning, stacklevel=3)


class _Metric:
    """The hedge factors and the unit of risk of one date's stocks: the two maps of the module's docstring."""

    def __init__(self, exposures: np.ndarray, specific_variance: np.ndarray, specific_risk: bool) -> None:
        d = specific_variance if specific_risk else np.full(len(specific_variance), float(np.median(specific_variance)))
        self.unit = np.sqrt(d)
        self.basis = np.zeros((len(d), 0))
        if exposures.shape[1]:
            u, size, _ = np.linalg.svd(exposures / self.unit[:, None], full_matrices=False)
            self.basis = u[:, size > 1e-8 * max(float(size[0]), 1e-300)]

    def _project(self, x: np.ndarray) -> np.ndarray:
        return x - self.basis @ (self.basis.T @ x)

    def label(self, returns: np.ndarray) -> np.ndarray:
        return self._project(returns / self.unit)

    def weights(self, scores: np.ndarray) -> np.ndarray:
        """Missing when the hedge factors explain the scores: what is left is rounding error, not a portfolio."""
        rest = self._project(scores)
        if np.linalg.norm(rest) <= 1e-8 * np.linalg.norm(scores):
            return np.full(len(scores), np.nan)
        return rest / self.unit


def _positive(value: Any, name: str) -> float:
    out = float(value)
    if not np.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be a positive number.")
    return out


def _model_dates(risk_model: Any, dates: pd.Index) -> np.ndarray:
    """True where the model has a row of its own for the date (an older forecast is not used in its place)."""
    known = getattr(risk_model, "dates_", None)
    if known is None:
        raise ValueError("risk_model must be a fitted FactorRiskModel.")
    return dates.isin(pd.Index(known))


class _Snapshots:
    """
    The risk model's forecasts by date, as arrays, kept while several portfolios are built on the same dates.

    What is kept is bounded (``budget`` bytes): dates beyond it are read from the model again every time.
    """

    def __init__(self, risk_model: Any, budget: float = 1e9) -> None:
        self._model, self._kept, self._room = risk_model, {}, float(budget)
        self._number: Dict[Any, int] = {}                           # a number for every asset name seen
        self.dates_ = getattr(risk_model, "dates_", None)
        self.factors_ = risk_model.factors_
        self.factor_groups_ = getattr(risk_model, "factor_groups_", None)
        self.event_col, self.horizon = getattr(risk_model, "event_col", None), getattr(risk_model, "horizon", None)

    @classmethod
    def of(cls, risk_model: Any) -> "_Snapshots":
        return risk_model if isinstance(risk_model, cls) else cls(risk_model)

    def numbers(self, assets: pd.Index) -> np.ndarray:
        """The assets as numbers, to be passed to :meth:`structure`: names are compared once, not on every date."""
        return np.fromiter((self._number.setdefault(a, len(self._number)) for a in assets), dtype=np.int64, count=len(assets))

    def _day(self, date: Any) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        if date in self._kept:
            return self._kept[date]
        try:
            exposures, covariance, specific = self._model.factor_structure(date)
        except ValueError:                                          # before the model's first covariance
            day, size = None, 0
        else:
            b, d = exposures.to_numpy(dtype=float), specific.to_numpy(dtype=float)
            ok = (d > 0.0) & np.isfinite(b).all(axis=1)
            day = (self.numbers(exposures.index[ok]), b[ok], covariance.to_numpy(dtype=float), d[ok])
            size = day[1].nbytes + day[2].nbytes
        if size <= self._room:
            self._room -= size
            self._kept[date] = day
        return day

    def structure(self, date: Any, assets: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """``(positions in assets, B, F, d)`` of the stocks among ``assets`` the model covers on ``date``, if any."""
        day = self._day(date)
        if day is None:
            return None
        known, b, f, d = day
        row = np.full(len(self._number), -1)
        row[known] = np.arange(len(known))
        at = row[assets]
        pos = np.flatnonzero(at >= 0)
        return (pos, b[at[pos]], f, d[at[pos]]) if len(pos) else None


def _variance(x: np.ndarray, b: np.ndarray, f: np.ndarray, d: np.ndarray) -> float:
    e = b.T @ x
    return float(e @ f @ e + (x * x) @ d)


def _resize(x: np.ndarray, variance: float, target_vol: Optional[float], ann_factor: int, max_gross: Optional[float]) -> np.ndarray:
    gross = float(np.abs(x).sum())
    if not gross > 0.0 or not (variance > 0.0 and np.isfinite(variance)):
        return np.full(len(x), np.nan)
    scale = 2.0 / gross if target_vol is None else float(target_vol) / np.sqrt(variance * int(ann_factor))
    if max_gross is not None:
        scale = min(scale, float(max_gross) / gross)
    return x * scale


def hedged_labels(
    returns: pd.Series,
    risk_model: Any,
    horizon: int = 21,
    lag: int = 1,
    hedge: Union[None, str, Sequence[str]] = ("market", "beta"),
    specific_risk: bool = True,
    standardize: bool = True,
    clip: Optional[float] = 4.0,
    universe: Optional[pd.Series] = None,
    min_assets: int = 20,
    allow_closed_bars: int = 0,
    name: str = "hedged_label",
) -> pd.Series:
    """
    The return of each stock over the next ``horizon`` bars as the hedged portfolio will earn it.

    The simple return over bars ``t + 1 + lag`` to ``t + lag + horizon`` is divided by the stock's specific
    volatility over the horizon, and what the exposures to the ``hedge`` factors explain across the stocks of the
    day is taken out. Exposures and specific variances are the model's forecasts at ``t``.

    A label of date ``t`` is known at ``t + lag + horizon`` only. Give the same ``horizon`` and ``lag`` to
    :func:`~factorlab.research.factor_combination.walk_forward_combination` with ``target=labels``: it leaves
    out of every fit the days whose label was not known yet.

    Parameters
    ----------
    returns : pd.Series
        One-bar simple returns on a ``(date, asset)`` index.
    risk_model : FactorRiskModel
        Fitted on the same stocks. Dates and stocks it does not cover get no label. Nor do dates on which a factor
        named in ``hedge`` has no exposures for half of the stocks (the first months of a panel for beta); a factor
        that comes with its kind (``"style"``, ``"all"``) is left out until it has some, so write ``("beta", "all")``
        to have no label before beta is known. A model with ``event_col``
        should be fitted with the ``horizon`` of the label, so that one event counts as one bar of it.
    hedge : sequence of str, str or None
        Factors to take out: names of the model's factors, or kinds of factors (``"industry"``, ``"country"``,
        ``"style"``). ``"all"`` takes every factor out, ``None`` none.
    specific_risk : bool
        Divide by each stock's own specific volatility. With ``False`` all stocks are divided by the same number.
    standardize : bool
        Give the labels of every day a root mean square of 1, so that wide days do not carry the fit.
    clip : float, optional
        Bound on the standardized label. Needs ``standardize``.
    universe : pd.Series, optional
        Boolean ``(date, asset)``: labels are formed among these rows only.
    min_assets : int
        A day with fewer stocks gets no labels.
    allow_closed_bars : int
        Missing bars allowed inside the horizon, for panels of several exchanges.
    """
    horizon, lag = int(horizon), int(lag)
    if horizon < 1 or lag < 0:
        raise ValueError("horizon must be positive and lag not negative.")
    if clip is not None:
        clip = _positive(clip, "clip")
        if not standardize:
            raise ValueError("clip needs standardize=True.")
    cols, required = _hedge_columns(risk_model, hedge)
    _check_event_horizon(risk_model, horizon, "the label")
    need = max(int(min_assets), len(cols) + 2)
    grid = _Grid(returns.index)
    member = grid.flags(universe)
    ret = grid.wide(returns.to_numpy(dtype=float))
    with np.errstate(invalid="ignore", divide="ignore"):
        log_return = np.where(ret > -1.0, np.log1p(ret), np.nan)
    ahead = np.expm1(_forward_log_return(log_return, horizon, lag=lag, allow_closed_bars=allow_closed_bars))
    known = _model_dates(risk_model, grid.dates)
    moved = None
    if lag > 0 and getattr(risk_model, "event_col", None) is not None:
        # the forecast of t is for bars t + 1 to t + horizon, the label starts lag bars later: move the events with it
        inside = risk_model.event_multipliers().reindex(index=grid.dates, columns=grid.assets).to_numpy(dtype=float)
        moved = np.ones(grid.shape)
        moved[:-lag] = inside[lag:] / inside[:-lag]
        moved[~np.isfinite(moved)] = 1.0
    out = np.full(grid.shape, np.nan)
    for t in range(grid.shape[0]):
        rows = np.flatnonzero(member[t] & np.isfinite(ahead[t]))
        if not known[t] or len(rows) < need:
            continue
        b = risk_model.exposures(grid.dates[t], grid.assets[rows], "drop")
        d = risk_model.specific_variance(grid.dates[t], b.index).to_numpy(dtype=float)
        ok = d > 0.0
        if ok.sum() < need:
            continue
        rows = grid.assets.get_indexer(b.index[ok])
        g = b.to_numpy(dtype=float)[ok][:, cols]
        if not _measured(g, required):
            continue
        variance = d[ok] * horizon if moved is None else d[ok] * horizon * moved[t, rows]
        z = _Metric(g, variance, specific_risk).label(ahead[t, rows])
        if standardize:
            size = float(np.sqrt(np.mean(z * z)))
            if not size > 0.0:
                continue
            z = z / size
            if clip is not None:
                z = np.clip(z, -clip, clip)
        out[t, rows] = z
    labels = grid.long(out, name)
    labels.attrs.update({"horizon": horizon, "lag": lag})           # walk_forward_combination checks them
    return labels


def hedged_portfolio_weights(
    scores: pd.Series,
    risk_model: Any,
    hedge: Union[None, str, Sequence[str]] = ("market", "beta"),
    specific_risk: bool = True,
    target_vol: Optional[float] = 0.10,
    ann_factor: int = 252,
    max_gross: Optional[float] = None,
    transform: str = "zscore",
    universe: Optional[pd.Series] = None,
    min_assets: int = 20,
) -> pd.DataFrame:
    """
    Weights of the long-short portfolio of a score, with no exposure to the hedge factors and constant forecast risk.

    The day's scores are standardized, the exposures to the ``hedge`` factors are projected out of them, each stock
    is divided by its specific volatility, and the whole is resized to a forecast volatility of ``target_vol`` a year
    with the full risk model (hedged and unhedged factors, and specific risk). Hedging the market makes the weights
    add up to zero.

    A day whose scores the hedge factors explain completely (an industry score with the industries hedged) has no
    portfolio. With a risk model that knows the calendar of events (``event_col``) the sizes use its forecast for the
    bars right after the day of the score, while a label with a ``lag`` uses the forecast for its own bars: around an
    event the two differ a little.

    Hedge and size are those of the day the portfolio is formed. Held as overlapping cohorts (``holding_period`` of
    :func:`~factorlab.factors.analysis.net_of_cost.net_portfolio_returns`), the book is the average of the last
    portfolios, and its risk follows a jump in volatility with a delay. Doing both again for the whole book every day
    was tried and cost more than it was worth (``docs/hedged_learning.md``). Trading a small share of the gap to the
    newest portfolio every day (``holding_period=1`` and ``trade_rate`` of the same function) was better than either.

    Parameters
    ----------
    scores : pd.Series
        Any score or factor on a ``(date, asset)`` index, high for stocks expected to do well.
    risk_model, hedge, universe, min_assets
        As in :func:`hedged_labels`.
    specific_risk : bool
        Size positions by specific risk. With ``False`` the hedge treats all stocks as equally risky.
    target_vol : float, optional
        Annual forecast volatility. ``None`` gives a gross exposure of 2 instead (one unit long, one short).
    max_gross : float, optional
        Upper bound on the gross exposure, applied after the resizing.
    transform : str
        What is done to the scores of a day first. ``"zscore"``: mean 0 and standard deviation 1, cut at three
        standard deviations, which keeps the size of a model's forecasts. ``"rank"``: centred ranks, for raw
        factors with long tails. ``"none"``: only the mean is taken out.

    Returns
    -------
    pd.DataFrame
        ``dates x assets``: 0 for a stock without a position, missing on a day without a portfolio. Feed it to
        :func:`~factorlab.factors.analysis.net_of_cost.net_portfolio_returns`.
    """
    if target_vol is not None:
        target_vol = _positive(target_vol, "target_vol")
    if max_gross is not None:
        max_gross = _positive(max_gross, "max_gross")
    if transform not in _TRANSFORMS:
        raise ValueError(f"transform must be one of {_TRANSFORMS}.")
    risk_model = _Snapshots.of(risk_model)
    cols, required = _hedge_columns(risk_model, hedge)
    need = max(int(min_assets), len(cols) + 2)
    grid = _Grid(scores.index)
    member = grid.flags(universe)
    raw = np.where(member, grid.wide(scores.to_numpy(dtype=float)), np.nan)
    raw[~np.isfinite(raw)] = np.nan
    known, numbers = _model_dates(risk_model, grid.dates), risk_model.numbers(grid.assets)
    out = np.full(grid.shape, np.nan)
    for t in range(grid.shape[0]):
        rows = np.flatnonzero(np.isfinite(raw[t]))
        if not known[t] or len(rows) < need:
            continue
        parts = risk_model.structure(grid.dates[t], numbers[rows])
        if parts is None or len(parts[0]) < need:
            continue
        pos, b, f, d = parts
        if not _measured(b[:, cols], required):
            continue
        rows = rows[pos]
        s = raw[t, rows]
        if not np.any(s != s[0]):
            continue
        if transform == "rank":
            s = cs_rank(s[None, :])[0]
        else:
            s = s - s.mean()
            if transform == "zscore":
                s = np.clip(s / s.std(), -3.0, 3.0)
                s = s - s.mean()
        x = _Metric(b[:, cols], d, specific_risk).weights(s)
        x = _resize(x, _variance(x, b, f, d), target_vol, ann_factor, max_gross)
        if np.isfinite(x).all():
            out[t] = 0.0
            out[t, rows] = x
    if np.isfinite(raw).any() and not np.isfinite(out).any():
        warnings.warn("hedged_portfolio_weights: no portfolio on any date. Either the risk model covers fewer than min_assets="
                      f"{int(min_assets)} of the stocks, or a factor to hedge has no exposures, or the hedge factors explain the "
                      "scores completely.", RuntimeWarning, stacklevel=2)
    return pd.DataFrame(out, index=grid.dates, columns=grid.assets)


def _fresh(formed: pd.Index, given: pd.Index, dates: pd.Index, holding_period: int, lag: int,
           per_date: bool = False, at_least: int = 1) -> Tuple[pd.Series, pd.Series]:
    """
    Which returns are earned by a portfolio that is still being renewed.

    The cost accounting goes on holding the last portfolio when no new one is formed. That is right between two dates
    of a weekly score. It is not a test of the method when there were scores on later dates and no portfolio came of
    them for ``holding_period`` bars (the risk model ended or covered too few stocks), nor long after the last score.

    Parameters
    ----------
    formed, given : pd.Index
        Dates with a portfolio, and dates with scores.
    dates : pd.Index
        All bars.
    per_date : bool
        ``holding_period`` counts dates with scores instead of bars.
    at_least : int
        Lower bound of the holding period in bars, for a book that trades slowly and lives on its older targets.

    Returns
    -------
    fresh : pd.Series
        True while the last portfolio is younger than the holding period, or than one and a half times the usual distance
        between two dates with scores where that is longer, and was not passed over.
    passed_over : pd.Series
        True where scores existed for ``holding_period`` bars and no portfolio came of them.
    """
    bar = pd.Series(np.arange(len(dates), dtype=float), index=dates)
    has_scores = dates.isin(given)
    steps = np.diff(np.flatnonzero(has_scores))
    gap = float(np.median(steps)) if len(steps) else 1.0
    hold = max(int(holding_period * gap) if per_date else int(holding_period), int(at_least))
    last, asked = bar.where(dates.isin(formed)).ffill(), bar.where(has_scores).ffill()
    passed_over = last <= asked - hold
    fresh = last.notna() & ~passed_over & (bar - last < max(hold, int(1.5 * gap)))
    return tuple(x.shift(int(lag) + 1, fill_value=False) for x in (fresh, passed_over))


def _dates_with_values(values: pd.Series, at_least: int = 1) -> pd.Index:
    count = values.notna().groupby(level=0).sum()
    return count.index[count >= at_least]


def constant_risk_weights(
    weights: pd.DataFrame,
    risk_model: Any,
    target_vol: float = 0.10,
    ann_factor: int = 252,
    max_gross: Optional[float] = None,
    min_coverage: float = 0.9,
) -> pd.DataFrame:
    """
    The same portfolio every day, resized to the same forecast volatility.

    Parameters
    ----------
    weights : pd.DataFrame
        ``dates x assets``, for example from
        :func:`~factorlab.factors.analysis.net_of_cost.factor_portfolio_weights`. A row of zeros is a flat portfolio
        and stays one; a row of missing values is a day without a portfolio.
    min_coverage : float
        Share of the gross exposure the risk model must cover. The positions it does not cover are dropped; on a
        day below this share there is no portfolio.
    """
    target_vol = _positive(target_vol, "target_vol")
    if max_gross is not None:
        max_gross = _positive(max_gross, "max_gross")
    if not 0.0 < float(min_coverage) <= 1.0:
        raise ValueError("min_coverage must be above 0 and at most 1.")
    risk_model = _Snapshots.of(risk_model)
    values = weights.to_numpy(dtype=float)
    out = np.full(values.shape, np.nan)
    known, numbers = _model_dates(risk_model, weights.index), risk_model.numbers(weights.columns)
    for t in range(values.shape[0]):
        rows = np.flatnonzero(np.isfinite(values[t]) & (values[t] != 0.0))
        if not len(rows):
            if np.isfinite(values[t]).any():                        # flat on purpose: no risk to resize
                out[t] = 0.0
            continue
        if not known[t]:
            continue
        parts = risk_model.structure(weights.index[t], numbers[rows])
        if parts is None:
            continue
        pos, b, f, d = parts
        x = values[t, rows[pos]]
        if np.abs(x).sum() < float(min_coverage) * np.abs(values[t, rows]).sum():
            continue
        x = _resize(x, _variance(x, b, f, d), target_vol, ann_factor, max_gross)
        if np.isfinite(x).all():
            out[t] = 0.0
            out[t, rows[pos]] = x
    return pd.DataFrame(out, index=weights.index, columns=weights.columns)


@dataclass
class DesignLadder:
    """
    Result of :func:`design_ladder`.

    Attributes
    ----------
    table : pd.DataFrame
        One row per score and portfolio: Sharpe ratios before and after costs, annual mean and volatility after
        costs, turnover, and mean gross exposure.
    steps : pd.DataFrame
        Paired tests of the Sharpe ratio after costs (Ledoit and Wolf 2008). ``kind`` is ``"portfolio"`` (one rung
        against the rung below, same score), ``"score"`` (one score against the first, same rung) or ``"whole"``
        (last score and rung against first score and rung).
    returns : dict
        ``{(score, rung): daily return after costs}``.
    """

    table: pd.DataFrame
    steps: pd.DataFrame
    returns: Dict[Tuple[str, str], pd.Series] = field(repr=False, default_factory=dict)


def _sharpe(x: pd.Series, ann_factor: int) -> float:
    sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    return float(x.mean() / sd * np.sqrt(ann_factor)) if sd > 0.0 else np.nan


def design_ladder(
    scores: Union[pd.Series, pd.DataFrame, Mapping[str, pd.Series]],
    returns: pd.Series,
    risk_model: Any,
    hedge: Union[None, str, Sequence[str]] = ("market", "beta"),
    cost_bps: Union[float, pd.Series] = 10.0,
    borrow_bps: float = 0.0,
    holding_period: int = 21,
    lag: int = 1,
    target_vol: float = 0.10,
    universe: Optional[pd.Series] = None,
    start: Any = None,
    end: Any = None,
    ann_factor: int = 252,
    delisting_return: Optional[float] = None,
    registry: Optional[TrialRegistry] = None,
    min_assets: int = 20,
    trade_rate: Optional[float] = 0.05,
) -> DesignLadder:
    """
    Which part of the portfolio's construction earns the difference: six portfolios, each changing one thing.

    =================  ===============================================================================
    rung               weights
    =================  ===============================================================================
    ``rank weights``   centred ranks, one unit long and one short
    ``constant risk``  the same, each day's portfolio resized to a forecast volatility of ``target_vol``
    ``hedged``         the same with the exposures to ``hedge`` taken out
    ``specific risk``  the same with every stock measured in units of its specific volatility
    ``score size``     the same from standardized scores, cut at three standard deviations, instead of ranks
    ``slow trading``   no cohorts: ``trade_rate`` of the gap to the newest of these targets, traded on every bar
    =================  ===============================================================================

    With several scores, for example the same model trained on raw return ranks and on :func:`hedged_labels`,
    every score is also compared with the first at each rung.

    All but the last are held as overlapping cohorts of ``holding_period`` bars, traded ``lag`` bars after the score,
    and all series are compared on the dates on which every one of them is invested. A portfolio that was not formed
    again for ``holding_period`` bars although there were scores is not counted as invested, and a warning says so. The
    comparison ends when the scores do: ``holding_period`` bars after the last one, or one and a half times the usual
    distance between two dates with scores where that is longer.
    Each score at each rung is one trial: pass a ``registry`` to have them counted.

    Parameters
    ----------
    scores : pd.Series, pd.DataFrame or mapping of str to pd.Series
        One or several scores on a ``(date, asset)`` index.
    borrow_bps : float
        Annual cost of the short side, per unit of short exposure.
    min_assets : int
        The hedged portfolios need this many stocks on a day.
    trade_rate : float, optional
        For the last portfolio, see :func:`~factorlab.factors.analysis.net_of_cost.net_portfolio_returns`. ``None``
        leaves it out.
    """
    if isinstance(scores, pd.Series):
        scores = {str(scores.name or "score"): scores}
    elif isinstance(scores, pd.DataFrame):
        scores = {str(c): scores[c] for c in scores.columns}
    else:
        scores = {str(k): v for k, v in scores.items()}
    if not scores:
        raise ValueError("No scores given.")
    borrow = float(borrow_bps)
    if not np.isfinite(borrow) or borrow < 0.0:
        raise ValueError("borrow_bps must be finite and not negative.")
    risk_model = _Snapshots.of(risk_model)                          # every portfolio reads the same dates
    _check_event_horizon(risk_model, holding_period, "the holding period")
    days = returns.index.get_level_values(0)
    lo = days.min() if start is None else pd.Timestamp(start)
    hi = days.max() if end is None else pd.Timestamp(end)
    rungs = LADDER_RUNGS if trade_rate is not None else LADDER_RUNGS[:-1]
    book = dict(target_vol=target_vol, ann_factor=ann_factor, min_assets=min_assets)
    results: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for label, score in scores.items():
        if universe is not None:
            inside = universe.reindex(score.index)
            score = score.where(inside.where(inside.notna(), False).astype(bool))
        plain = factor_portfolio_weights(score, weighting="rank")
        books = {
            "rank weights": plain,
            "constant risk": constant_risk_weights(plain, risk_model, target_vol, ann_factor),
            "hedged": hedged_portfolio_weights(score, risk_model, hedge, False, transform="rank", **book),
            "specific risk": hedged_portfolio_weights(score, risk_model, hedge, True, transform="rank", **book),
            "score size": hedged_portfolio_weights(score, risk_model, hedge, True, transform="zscore", **book),
        }
        if trade_rate is not None:
            books["slow trading"] = books["score size"]
        given, lapsed = _dates_with_values(score), {}
        for rung, weights in books.items():
            slow = rung == "slow trading"
            results[(label, rung)] = net_portfolio_returns(
                weights, returns, cost_bps=cost_bps, holding_period=1 if slow else holding_period, lag=lag, borrow_bps=borrow,
                ann_factor=ann_factor, delisting_return=delisting_return, trade_rate=trade_rate if slow else 1.0)
            if not weights.notna().any(axis=None):
                raise ValueError(f"The portfolio '{rung}' of '{label}' never forms: the risk model covers fewer than min_assets="
                                 f"{int(min_assets)} of its stocks, or a factor to hedge has no exposures, or the hedge factors "
                                 "explain the score completely.")
            res = results[(label, rung)]
            fresh, passed_over = _fresh(weights.index[weights.notna().any(axis=1)], given, res["net_series"].index, holding_period, lag)
            left = int((res["net_series"].loc[lo:hi].notna() & passed_over.loc[lo:hi]).sum())
            if left:
                lapsed[rung] = left
            for key in ("net_series", "gross_series", "turnover_series", "exposure_series"):
                res[key] = res[key].where(fresh)
        if lapsed:
            worst = max(lapsed, key=lapsed.get)
            warnings.warn(f"design_ladder: '{label}' has scores on {lapsed[worst]} days for which the portfolio '{worst}' was not formed "
                          "again (the risk model has no row for them, or covers too few stocks). They are left out for every portfolio.",
                          RuntimeWarning, stacklevel=2)
    frame = pd.DataFrame({key: res["net_series"] for key, res in results.items()})
    live = frame.loc[(frame.index >= lo) & (frame.index <= hi)].dropna().index
    if len(live) < 30:
        raise ValueError("Fewer than 30 dates on which every portfolio is invested.")

    rows, net = [], {}
    for (label, rung), res in results.items():
        n, g = res["net_series"].reindex(live), res["gross_series"].reindex(live)
        net[(label, rung)] = n
        rows.append({"score": label, "portfolio": rung, "gross_sharpe": _sharpe(g, ann_factor), "net_sharpe": _sharpe(n, ann_factor),
                     "ann_net": float(n.mean() * ann_factor), "ann_vol": float(n.std(ddof=1) * np.sqrt(ann_factor)),
                     "ann_turnover": float(res["turnover_series"].reindex(live).mean() * ann_factor),
                     "gross_exposure": float(res["exposure_series"].reindex(live).mean())})
        if registry is not None:
            registry.log(n, name=f"{label} | {rung}", params={
                "score": label, "portfolio": rung, "hedge": "none" if hedge is None else hedge if isinstance(hedge, str) else list(hedge),
                "holding_period": 1 if rung == "slow trading" else int(holding_period), "lag": int(lag),
                "trade_rate": float(trade_rate) if rung == "slow trading" else 1.0, "target_vol": float(target_vol),
                "borrow_bps": borrow, "cost": f"{float(cost_bps):g} bps" if np.isscalar(cost_bps) else "per asset and date"})
    names = list(scores)

    def compare(kind: str, what: str, new: Tuple[str, str], old: Tuple[str, str]) -> Dict[str, Any]:
        t = sharpe_difference_test(net[new], net[old], ann_factor=ann_factor)
        return {"kind": kind, "score": new[0], "portfolio": new[1], "against": f"{old[0]} | {old[1]}", "what": what,
                "sharpe": t["sharpe_a"], "sharpe_against": t["sharpe_b"], "difference": t["difference"],
                "std_error": t["std_error"], "p_value": t["p_value"]}

    steps = [compare("portfolio", _STEP_TEXT[rung], (n, rung), (n, below))
             for n in names for below, rung in zip(rungs[:-1], rungs[1:])]
    steps += [compare("score", f"{n} in place of {names[0]}", (n, rung), (names[0], rung)) for n in names[1:] for rung in rungs]
    steps += [compare("whole", "all steps together", (n, rungs[-1]), (names[0], rungs[0])) for n in names[-1:]]
    return DesignLadder(pd.DataFrame(rows).set_index(["score", "portfolio"]), pd.DataFrame(steps), net)
