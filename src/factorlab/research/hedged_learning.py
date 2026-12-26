"""
Teach a model what the portfolio will earn, and hold the portfolio the model was taught on.

A model that ranks stocks is usually trained on one thing and paid for another. The label is the rank of the
stock's raw return, half of which on a wide day is the market acting through beta; the portfolio is a fifth
of the list bought and a fifth sold, whose risk doubles in a crisis and whose beta drifts with the names in
it. This module puts label and portfolio on the same footing, with the exposures and specific variances of a
fitted :class:`~factorlab.risk.factor_model.FactorRiskModel`.

Write ``G`` for the exposures of the stocks to the factors to hedge (the market and beta by default), ``D``
for their specific variances, and ``P`` for the projection that removes ``D^(-1/2) G``. Then

* the label is ``z = P D^(-1/2) r``, the return with the hedge factors taken out, in units of the stock's own
  risk (:func:`hedged_labels`);
* the portfolio of a score ``s`` is ``w = D^(-1/2) P s`` (:func:`hedged_portfolio_weights`).

``P`` is symmetric, so ``w'r = s'z``: what the portfolio earns is exactly the covariance of the score with
the label, and a least-squares fit of ``z`` maximises the profit of the portfolio for a given size of score.
``G'w = 0``: the portfolio has no exposure to the hedge factors. The two maps are the two halves of a
generalised least squares regression (Kozak and Nagel 2023 discuss when a portfolio that hedges with
characteristics alone is the efficient one), and hedging the whole set of risk factors is one end of the
scale, not the default: the styles of a risk model are also where much of the expected return sits.

Three more pieces make the effect of every choice visible:

:func:`constant_risk_weights`
    any table of weights, each day resized to the same forecast volatility (Barroso and Santa-Clara 2015; Moreira
    and Muir 2017), with the full risk model rather than the portfolio's own past.
:func:`design_ladder`
    the same scores through four portfolios, each of which changes one thing: rank weights, the same at
    constant risk, the same hedged, the same sized by specific risk. Every step comes with a paired test.
:func:`~factorlab.research.factor_combination.walk_forward_combination` with ``target=``
    fits any scikit-learn regressor, or the closed-form ridge, on the labels made here.

Nothing here uses a value that was not known at the close of the day: exposures, specific variances and the
factor covariance of date ``t`` come from the model's forecasts at ``t``, and a label of date ``t`` is only
known ``lag + horizon`` bars later, which the walk-forward fit accounts for.

References
----------
Barroso, P., and Santa-Clara, P. (2015). Momentum has its moments. Journal of Financial Economics 116(1).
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

LADDER_RUNGS = ("rank weights", "constant risk", "hedged", "specific risk")

_STEP_TEXT = {
    "constant risk": "resize each day's portfolio to the same forecast volatility",
    "hedged": "take the hedge factors out of the weights",
    "specific risk": "size the positions by specific risk",
}


def _hedge_columns(risk_model: Any, hedge: Union[None, str, Sequence[str]]) -> np.ndarray:
    """Positions of the hedge factors among the model's factors. Names, or kinds such as ``"industry"``."""
    names = [str(f) for f in risk_model.factors_]
    if hedge is None:
        return np.zeros(0, dtype=int)
    if isinstance(hedge, str):
        if hedge == "all":
            return np.arange(len(names))
        hedge = [hedge]
    kinds = {str(k): [str(f) for f in v] for k, v in (getattr(risk_model, "factor_groups_", None) or {}).items()}
    out: List[int] = []
    for item in hedge:
        if item in names:
            out.append(names.index(item))
        elif kinds.get(item):
            out.extend(names.index(f) for f in kinds[item])
        else:
            raise ValueError(f"hedge: the risk model has no factor or kind of factor {item!r}. Its factors are {names}"
                             + (f" and its kinds {sorted(k for k, v in kinds.items() if v)}." if kinds else "."))
    return np.unique(np.asarray(out, dtype=int))


def _groups_only(risk_model: Any) -> np.ndarray:
    """True for the factors that are groups of stocks: such a factor may have no member on a date."""
    kinds = getattr(risk_model, "factor_groups_", None) or {}
    groups = {str(f) for kind, members in kinds.items() if str(kind) in ("industry", "country") for f in members}
    return np.array([str(f) in groups for f in risk_model.factors_], dtype=bool)


def _measured(exposures: np.ndarray, may_be_empty: np.ndarray) -> bool:
    """
    False when a factor to hedge has no exposures on the date: a style is 0 for every stock until its window is full
    (beta needs a year), and a label or a portfolio of that date would only look hedged.
    """
    return bool((np.any(exposures != 0.0, axis=0) | may_be_empty).all())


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
        return self._project(scores) / self.unit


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
        Fitted on the same stocks. Dates and stocks it does not cover get no label, nor do dates on which a factor to
        hedge has no exposures yet (the first year of a panel for beta). A model with ``event_col`` should be fitted
        with the ``horizon`` of the label, so that one event counts as one bar of it.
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
    cols = _hedge_columns(risk_model, hedge)
    empty = _groups_only(risk_model)[cols]
    _check_event_horizon(risk_model, horizon, "the label")
    need = max(int(min_assets), len(cols) + 2)
    grid = _Grid(returns.index)
    member = grid.flags(universe)
    ret = grid.wide(returns.to_numpy(dtype=float))
    with np.errstate(invalid="ignore", divide="ignore"):
        log_return = np.where(ret > -1.0, np.log1p(ret), np.nan)
    ahead = np.expm1(_forward_log_return(log_return, horizon, lag=lag, allow_closed_bars=allow_closed_bars))
    out = np.full(grid.shape, np.nan)
    known = _model_dates(risk_model, grid.dates)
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
        if not _measured(g, empty):
            continue
        z = _Metric(g, d[ok] * horizon, specific_risk).label(ahead[t, rows])
        if standardize:
            size = float(np.sqrt(np.mean(z * z)))
            if not size > 0.0:
                continue
            z = z / size
            if clip is not None:
                z = np.clip(z, -clip, clip)
        out[t, rows] = z
    return grid.long(out, name)


def hedged_portfolio_weights(
    scores: pd.Series,
    risk_model: Any,
    hedge: Union[None, str, Sequence[str]] = ("market", "beta"),
    specific_risk: bool = True,
    target_vol: Optional[float] = 0.10,
    ann_factor: int = 252,
    max_gross: Optional[float] = None,
    rank: bool = True,
    universe: Optional[pd.Series] = None,
    min_assets: int = 20,
) -> pd.DataFrame:
    """
    Weights of the long-short portfolio of a score, with no exposure to the hedge factors and constant forecast risk.

    The day's scores are turned into centred ranks, the exposures to the ``hedge`` factors are projected out of
    them, each stock is divided by its specific volatility, and the whole is resized to a forecast volatility of
    ``target_vol`` a year with the full risk model (hedged and unhedged factors, and specific risk). Hedging the
    market makes the weights add up to zero.

    Hedge and size are those of the day the portfolio is formed. Held as overlapping cohorts (``holding_period`` of
    :func:`~factorlab.factors.analysis.net_of_cost.net_portfolio_returns`), the book is the average of the last
    portfolios, and its risk follows a jump in volatility with a delay. Doing both again for the whole book every day
    was tried and cost more than it was worth (``docs/hedged_learning.md``).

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
    rank : bool
        Use centred ranks of the scores. With ``False`` the scores enter as they are.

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
    risk_model = _Snapshots.of(risk_model)
    cols = _hedge_columns(risk_model, hedge)
    empty = _groups_only(risk_model)[cols]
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
        if not _measured(b[:, cols], empty):
            continue
        rows = rows[pos]
        s = raw[t, rows]
        if rank:
            s = cs_rank(s[None, :])[0]
        else:
            s = s - s.mean()
        if not np.any(s != s[0]):
            continue
        x = _Metric(b[:, cols], d, specific_risk).weights(s)
        x = _resize(x, _variance(x, b, f, d), target_vol, ann_factor, max_gross)
        if np.isfinite(x).all():
            out[t] = 0.0
            out[t, rows] = x
    return pd.DataFrame(out, index=grid.dates, columns=grid.assets)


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
) -> DesignLadder:
    """
    Which part of the portfolio's construction earns the difference: four portfolios, each changing one thing.

    =================  ===============================================================================
    rung               weights
    =================  ===============================================================================
    ``rank weights``   centred ranks, one unit long and one short
    ``constant risk``  the same, each day's portfolio resized to a forecast volatility of ``target_vol``
    ``hedged``         the same with the exposures to ``hedge`` taken out
    ``specific risk``  the same with every stock measured in units of its specific volatility
    =================  ===============================================================================

    With several scores, for example the same model trained on raw return ranks and on :func:`hedged_labels`,
    every score is also compared with the first at each rung.

    Portfolios are held as overlapping cohorts of ``holding_period`` bars, traded ``lag`` bars after the score,
    and all series are compared on the dates on which every one of them is invested. Each score at each rung is
    one trial: pass a ``registry`` to have them counted.

    Parameters
    ----------
    scores : pd.Series, pd.DataFrame or mapping of str to pd.Series
        One or several scores on a ``(date, asset)`` index.
    borrow_bps : float
        Annual cost of the short side, per unit of short exposure.
    min_assets : int
        The hedged portfolios need this many stocks on a day.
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
    risk_model = _Snapshots.of(risk_model)                          # eight portfolios read the same dates
    _check_event_horizon(risk_model, holding_period, "the holding period")
    results: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for label, score in scores.items():
        if universe is not None:
            inside = universe.reindex(score.index)
            score = score.where(inside.where(inside.notna(), False).astype(bool))
        plain = factor_portfolio_weights(score, weighting="rank")
        books = {
            "rank weights": plain,
            "constant risk": constant_risk_weights(plain, risk_model, target_vol, ann_factor),
            "hedged": hedged_portfolio_weights(score, risk_model, hedge, False, target_vol, ann_factor, min_assets=min_assets),
            "specific risk": hedged_portfolio_weights(score, risk_model, hedge, True, target_vol, ann_factor, min_assets=min_assets),
        }
        for rung, weights in books.items():
            results[(label, rung)] = net_portfolio_returns(
                weights, returns, cost_bps=cost_bps, holding_period=holding_period, lag=lag, borrow_bps=borrow,
                ann_factor=ann_factor, delisting_return=delisting_return)
            if not weights.notna().any(axis=None):
                raise ValueError(f"The portfolio '{rung}' of '{label}' never forms: the risk model covers fewer than min_assets="
                                 f"{int(min_assets)} of its stocks, or a hedge factor has no exposures, on every date.")
    frame = pd.DataFrame({key: res["net_series"] for key, res in results.items()})
    lo = frame.index[0] if start is None else pd.Timestamp(start)
    hi = frame.index[-1] if end is None else pd.Timestamp(end)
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
                "holding_period": int(holding_period), "lag": int(lag), "target_vol": float(target_vol),
                "borrow_bps": borrow, "cost": f"{float(cost_bps):g} bps" if np.isscalar(cost_bps) else "per asset and date"})
    names = list(scores)

    def compare(kind: str, what: str, new: Tuple[str, str], old: Tuple[str, str]) -> Dict[str, Any]:
        t = sharpe_difference_test(net[new], net[old], ann_factor=ann_factor)
        return {"kind": kind, "score": new[0], "portfolio": new[1], "against": f"{old[0]} | {old[1]}", "what": what,
                "sharpe": t["sharpe_a"], "sharpe_against": t["sharpe_b"], "difference": t["difference"],
                "std_error": t["std_error"], "p_value": t["p_value"]}

    steps = [compare("portfolio", _STEP_TEXT[rung], (n, rung), (n, below))
             for n in names for below, rung in zip(LADDER_RUNGS[:-1], LADDER_RUNGS[1:])]
    steps += [compare("score", f"{n} in place of {names[0]}", (n, rung), (names[0], rung)) for n in names[1:] for rung in LADDER_RUNGS]
    steps += [compare("whole", "all steps together", (n, LADDER_RUNGS[-1]), (names[0], LADDER_RUNGS[0])) for n in names[-1:]]
    return DesignLadder(pd.DataFrame(rows).set_index(["score", "portfolio"]), pd.DataFrame(steps), net)
