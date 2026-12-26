"""
A short list of stocks to buy, and the test that says whether it is more than a bet on risk.

A private investor who only buys, holds ten or twenty names and pays 0.2% to 0.5% a trade needs three things that a
long-short study does not give.

**A rule that hardly trades** (:func:`buy_only_list`). The list is read every few days. A name is sold only when it has
fallen below ``exit_share`` of the ranking, not when it leaves the top; what the sale brings buys the best names not yet
held, and nothing else is touched. This is the buy/hold spread that Novy-Marx and Velikov (2019) find to be the most
effective way to save trading costs, taken to the size of a list. Ten names of 500 with a selling limit at half of the
ranking are held for one to four years on average; renewed every month they are held for two to three months.

**A forecast that lasts as long as the position** (:func:`multi_horizon_scores`). A model trained on the next month and
held for a year is paid for something it was not taught. The scores of several models, each trained on the hedged return
(:func:`~factorlab.research.hedged_learning.hedged_labels`) over its own horizon, are averaged.

**A benchmark that takes the same risks** (:func:`compare_picks`). The stocks at the top of a list are often those with
the highest beta and volatility, and in a rising market such a list beats the average stock with no skill at all. Every
list is therefore compared with what stocks of the same beta and specific volatility earned on the day,
``active = style + selection``, and a second time with the same exposures to every factor of the risk model, industries
included. Daniel, Grinblatt, Titman and Wermers (1997) made such benchmarks from groups of stocks with similar size,
book-to-market and momentum; here a regression across the stocks of the day gives the return at exactly the exposures of
the list, which matters for lists that sit at the edge of the groups. Lists sorted on beta and on volatility alone run
beside it as controls. And because ten names are ten accidents, every rule is run on random halves of the stocks and the
lists are averaged. That makes the result less one of ten names. It does not add years: the standard errors are those of
the sample's length, and a few stocks that dominate a market are in the halves of every score.

References
----------
Blitz, D., Hanauer, M. X., Hoogteijling, T., and Howard, C. (2023). The term structure of machine learning alpha. Journal of
Financial Data Science.
Daniel, K., Grinblatt, M., Titman, S., and Wermers, R. (1997). Measuring mutual fund performance with
characteristic-based benchmarks. Journal of Finance 52(3), 1035-1058.
Novy-Marx, R., and Velikov, M. (2019). Comparing cost-mitigation techniques. Financial Analysts Journal 75(1), 85-102.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.factors.analysis.ic import _newey_west_se_mean
from factorlab.research.factor_combination import _Grid, walk_forward_combination
from factorlab.research.hedged_learning import _model_dates, _Snapshots, hedged_labels
from factorlab.research.overfitting import TrialRegistry

__all__ = ["buy_only_list", "BuyOnlyList", "compare_picks", "PickComparison", "multi_horizon_scores"]

STALE_BARS = 5                     # a stock is gone after so many bars without a price, when none comes later


# ----------------------------------------------------------------------------------------------------------- the list
def _ranks(scores: np.ndarray, allowed: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The ranked columns, best first, and the rank of every column (1 is the best, inf without a score)."""
    values = np.where(allowed, scores, np.nan)
    order = np.argsort(-values, kind="stable")                      # missing values sort last
    order = order[:int(np.isfinite(values).sum())]
    rank = np.full(len(values), np.inf)
    rank[order] = np.arange(1, len(order) + 1)
    return order, rank


def _run_list(scores: np.ndarray, member: np.ndarray, rets: np.ndarray, cost: np.ndarray, n: int, exit_share: float,
              reviews: np.ndarray, lag: int, matched: Sequence[np.ndarray] = (), window: slice = slice(None)) -> Dict[str, Any]:
    """
    One list, bar by bar, on arrays ``dates x assets``. A review of bar ``t`` is traded at the close of ``t + lag``.

    ``matched`` are other tables of returns: ``matched`` in the result is what the same weights would have earned on each, and
    ``added`` the sum of the differences to the first over the bars of ``window``, by asset. ``held_bars`` counts the bars of
    all positions.
    """
    n_t, n_a = rets.shape
    w, invested = np.zeros(n_a), False
    gross, turnover, paid = (np.full(n_t, np.nan) for _ in range(3))
    instead = np.full((len(matched), n_t), np.nan)
    held, trades, added, held_bars, sold = [], [], np.zeros(n_a), 0, 0
    counted = np.zeros(n_t, dtype=bool)
    counted[window] = True
    priced = np.isfinite(rets)
    last_bar = np.where(priced.any(axis=0), n_t - 1 - priced[::-1].argmax(axis=0), -1)
    traded_on = np.zeros(n_t, dtype=bool)
    traded_on[reviews[reviews + lag < n_t] + lag] = True
    for t in range(int(reviews[0]) + lag if len(reviews) else n_t, n_t):
        if invested:
            r = np.where(priced[t], rets[t], 0.0)
            gross[t] = g = float(w @ r)
            held_bars += int((w > 0.0).sum())
            if len(matched):
                instead[:, t] = [w @ table[t] for table in matched]
                if counted[t]:
                    added += w * (r - matched[0][t])
            w = w * (1.0 + r) / (1.0 + g)
            turnover[t] = paid[t] = 0.0
        if traded_on[t]:
            order, rank = _ranks(scores[t - lag], member[t - lag] & priced[t])
            own, gone = w > 0.0, t >= last_bar + STALE_BARS
            too_low = np.isfinite(rank) & (rank > max(exit_share * len(order), n))
            keep = own & ~((priced[t] & (too_low | ~member[t - lag])) | gone)      # no price today: it cannot be sold today
            room = n - int(keep.sum())
            new = order[~keep[order]][:max(room, 0)]
            if invested or len(new) == n:                           # the first list is a full one
                after = np.where(keep, w, 0.0)
                cash = 1.0 - after.sum()
                after[new] = cash / max(len(new), 1) if cash > 1e-12 else 0.0
                if not len(new) and keep.any():
                    after /= after.sum()
                change = after - w
                if np.abs(change).sum() > 1e-12:
                    trades += [(t, a, change[a], rank[a]) for a in np.flatnonzero(np.abs(change) > 1e-12)]
                    if invested:
                        turnover[t], paid[t] = float(np.abs(change).sum()), float(np.abs(change) @ cost[t])
                    sold += int((own & ~keep).sum())
                w, invested = after, bool((after > 0.0).any())
        if invested:
            held.append((t, w))
    net = (1.0 - np.concatenate([[0.0], np.nan_to_num(paid)[:-1]])) * (1.0 + gross) - 1.0
    return {"gross": gross, "net": net, "matched": instead, "turnover": turnover, "held": held, "trades": trades,
            "held_bars": held_bars, "sold": sold, "added": added}


def _rule(n: int, exit_share: float, review_every: int, lag: int) -> None:
    if int(n) < 1 or int(review_every) < 1 or int(lag) < 0:
        raise ValueError("n and review_every must be positive and lag not negative.")
    if not 0.0 <= float(exit_share) <= 1.0:
        raise ValueError("exit_share must be between 0 and 1.")


def _inside(grid: _Grid, universe: Optional[pd.Series]) -> np.ndarray:
    """Members by date. A stock without a row on a day has not left: nothing is known about it."""
    return grid.flags(universe) | ~(grid.wide(np.ones(len(grid.index)), 0.0) > 0.0)


def _review_bars(scores: np.ndarray, member: np.ndarray, first: int, last: int, review_every: int, offset: int = 0) -> np.ndarray:
    bars = np.flatnonzero((np.isfinite(scores) & member).any(axis=1))
    return bars[(bars >= first) & (bars <= last)][int(offset)::int(review_every)]


def _cost_table(cost_bps: Union[float, pd.Series], grid: _Grid, caller: str) -> np.ndarray:
    """Cost of a trade as a fraction of its value, ``dates x assets``. Missing costs are filled, never free."""
    if np.isscalar(cost_bps):
        if not (np.isfinite(float(cost_bps)) and float(cost_bps) >= 0.0):
            raise ValueError("cost_bps must be finite and not negative.")
        return np.full(grid.shape, float(cost_bps) / 1e4)
    table = pd.DataFrame(grid.wide(cost_bps.reindex(grid.index).to_numpy(dtype=float))).ffill().to_numpy()
    if not np.isfinite(table).any():
        raise ValueError("cost_bps has no finite value on the dates and assets of `returns`.")
    if np.nanmin(table) < 0.0:
        raise ValueError("cost_bps must not be negative.")
    fill = float(np.nanmedian(table))
    missing = np.isnan(table) & (grid.wide(np.ones(len(grid.index)), 0.0) > 0.0)
    if missing.any():
        warnings.warn(f"{caller}: {int(missing.sum())} asset-dates have no cost; the median of the panel ({fill:.2f} bps) is used for them.",
                      RuntimeWarning, stacklevel=3)
    return np.where(np.isfinite(table), table, fill) / 1e4


@dataclass
class BuyOnlyList:
    """
    Result of :func:`buy_only_list`.

    Attributes
    ----------
    returns : pd.DataFrame
        By date: ``gross`` and ``net`` return of the list, and ``turnover`` (sum of the absolute changes of the weights).
    weights : pd.DataFrame
        ``dates x assets``, after the trades of the day. The last row is what is held now.
    trades : pd.DataFrame
        One row per trade: ``date``, ``asset``, ``change`` of the weight (negative for a sale) and ``rank`` on the day the
        list was read (missing for a stock that had left the universe).
    holding_bars : float
        Mean life of a position: bars held by all positions over the number of sales. The mean life of the sold positions
        alone would be too short, because the long ones are still held at the end.
    """

    returns: pd.DataFrame
    weights: pd.DataFrame = field(repr=False)
    trades: pd.DataFrame = field(repr=False)
    holding_bars: float = np.nan


def buy_only_list(
    scores: pd.Series,
    returns: pd.Series,
    n: int = 20,
    exit_share: float = 0.5,
    review_every: int = 5,
    lag: int = 1,
    cost_bps: Union[float, pd.Series] = 0.0,
    universe: Optional[pd.Series] = None,
    start: Any = None,
    end: Any = None,
) -> BuyOnlyList:
    """
    Hold ``n`` stocks, and sell one only when its rank has become bad, not when it is no longer among the best.

    Every ``review_every`` days with a score the list is read. A stock ranked below ``exit_share`` of the ranking is sold,
    and so is one that left the ``universe``; the money buys the best stocks not yet held, in equal parts. Everything else
    drifts with its price. The first list is bought in equal parts. A stock without a score, or without a price, on the day
    is left alone. One that has had no price for five bars and gets none later is closed at its last price: put the return
    of a delisting into ``returns``. When a sale finds no stock to buy, the money goes to the stocks held, and the list is
    full again only after the next sale.

    Parameters
    ----------
    scores : pd.Series
        ``(date, asset)``, high for the stocks expected to do best. The value of a date must be known at its close.
    returns : pd.Series
        Simple one-bar returns on the same kind of index; the value at ``t`` is earned over ``(t-1, t]``.
    exit_share : float
        Share of the ranking a stock may fall to before it is sold: 0.5 sells what ranks in the lower half. 0 sells all
        that is not among the ``n`` best, which with ``review_every=21`` is the usual monthly renewal.
    lag : int
        Bars between reading the list and trading on it.
    cost_bps : float or pd.Series
        Cost of a trade in basis points of its value, also per ``(date, asset)``. The first purchase is not charged.
    universe : pd.Series, optional
        Boolean ``(date, asset)``: stocks that may be held. By default all.
    start, end : date-like, optional
        First and last day on which the list is read.
    """
    _rule(n, exit_share, review_every, lag)
    grid = _Grid(returns.index)
    rets = grid.wide(returns.to_numpy(dtype=float))
    rets[~np.isfinite(rets)] = np.nan
    member = _inside(grid, universe)
    values = grid.wide(scores.reindex(grid.index).to_numpy(dtype=float))
    first = 0 if start is None else int(grid.dates.searchsorted(pd.Timestamp(start)))
    last = len(grid.dates) - 1 if end is None else int(grid.dates.searchsorted(pd.Timestamp(end), side="right")) - 1
    reviews = _review_bars(values, member, first, last, review_every)
    out = _run_list(values, member, rets, _cost_table(cost_bps, grid, "buy_only_list"), int(n), float(exit_share), reviews, int(lag))
    if not out["held"]:
        raise ValueError(f"No list was bought: no day had {int(n)} stocks with a score and a price.")
    bars = [t for t, _ in out["held"]]
    keep = slice(bars[0], None)
    trades = pd.DataFrame(out["trades"], columns=["date", "asset", "change", "rank"])
    trades["date"], trades["asset"] = grid.dates[trades["date"].to_numpy(dtype=int)], grid.assets[trades["asset"].to_numpy(dtype=int)]
    trades["rank"] = trades["rank"].replace(np.inf, np.nan)
    return BuyOnlyList(
        returns=pd.DataFrame({k: out[k] for k in ("gross", "net", "turnover")}, index=grid.dates).iloc[keep],
        weights=pd.DataFrame(np.array([w for _, w in out["held"]]), index=grid.dates[bars], columns=grid.assets),
        trades=trades, holding_bars=out["held_bars"] / out["sold"] if out["sold"] else np.nan)


# ------------------------------------------------------------------------------------------------------ the comparison
@dataclass
class PickComparison:
    """
    Result of :func:`compare_picks`.

    Attributes
    ----------
    table : pd.DataFrame
        One row per score and size of the list, all numbers a year: ``turnover``; ``holding_years`` of a position (all bars held over
        the number of sales);
        ``beta`` against the average stock; ``active`` (return above the average stock) and its two parts ``style`` (what
        stocks with the same ``match`` measures earned above the average stock) and ``selection`` (the rest), before costs;
        ``active_net`` after costs with ``active_std_error``; ``selection_net`` after costs with ``std_error`` and ``t``, and its
        ``first_half`` and ``second_half``; ``specific_net``, the return after costs above stocks with the same exposures to every factor of
        the risk model, with ``specific_std_error``; ``tracking_error`` of a single list; ``five_best``, what the five stocks that
        added most brought of the selection, and their ``names``; ``above_benchmark`` after costs with ``benchmark_std_error``, when one is given.
    against : pd.DataFrame
        Every score against the first, same size and rule: difference of the return after costs, of the selection after costs
        and of ``specific_net``, with standard errors.
    returns : dict
        ``{(score, n): DataFrame}`` with the daily ``net`` return of the averaged lists, and the returns at the same measures
        (``matched``), at the same exposures to all factors (``same_factors``) and of the ``average`` stock.
    """

    table: pd.DataFrame
    against: pd.DataFrame
    returns: Dict[Tuple[str, int], pd.DataFrame] = field(repr=False, default_factory=dict)


class _AtExposures:
    """
    What a stock with given exposures earned on a day: the fitted value of a regression across the members of the day before.

    For a stock that is in the regression its own return is left out (the leave-one-out value of least squares), so that the
    best stock of a list is not compared with itself.
    """

    def __init__(self, x: np.ndarray, inside: np.ndarray) -> None:
        a = x[inside]
        self.inside, self.center, self.usable = inside, a.mean(axis=0), np.isfinite(x).all(axis=1)
        u, size, v = np.linalg.svd(a - self.center, full_matrices=False)
        k = size > 1e-8 * max(size[0], np.abs(a).max(), 1e-300) * np.sqrt(len(a))
        self.u, self.slope = u[:, k], v[k].T / size[k]
        self.own = 1.0 / len(a) + (self.u ** 2).sum(axis=1)
        self.x = np.where(self.usable[:, None], x - self.center, 0.0)

    def returns(self, r: np.ndarray, otherwise: float) -> np.ndarray:
        y = r[self.inside]
        mean = float(y.mean())
        fit = mean + self.x @ (self.slope @ (self.u.T @ (y - mean)))
        fit[self.inside] = np.where(self.own < 1.0 - 1e-6, (fit[self.inside] - self.own * y) / np.maximum(1.0 - self.own, 1e-6), otherwise)
        return np.where(self.usable, fit, otherwise)


def _matched_returns(risk_model: Any, grid: _Grid, rets: np.ndarray, member: np.ndarray, average: np.ndarray,
                     match: Sequence[str]) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """
    The ``match`` measures by date (specific risk as the logarithm of the volatility), and the return of every stock and day
    that its ``match`` measures, and all its exposures, of the day before explain. A stock the model no longer covers keeps its
    last exposures. A day with fewer than twenty members, or three per factor, gives the average stock.
    """
    model = _Snapshots.of(risk_model)
    names = [str(f) for f in model.factors_]
    unknown = [m for m in match if m != "specific risk" and m not in names]
    if unknown:
        raise ValueError(f"match: the risk model has no factor {unknown}. Give names among {names} or 'specific risk'.")
    known, numbers = _model_dates(model, grid.dates), model.numbers(grid.assets)
    measures = {m: np.full(grid.shape, np.nan) for m in match}
    last = np.full((grid.shape[1], len(names) + 1), np.nan)
    columns = [len(names) if m == "specific risk" else names.index(m) for m in match]
    same, all_factors = (np.repeat(average[:, None], grid.shape[1], axis=1) for _ in range(2))
    for t in range(grid.shape[0] - 1):
        parts = model.structure(grid.dates[t], numbers) if known[t] else None
        if parts is None:
            continue
        last[parts[0]] = np.column_stack([parts[1], 0.5 * np.log(parts[3])])
        for m, c in zip(match, columns):
            measures[m][t, parts[0]] = last[parts[0], c]
        inside = np.zeros(grid.shape[1], dtype=bool)
        inside[parts[0]] = True
        inside &= member[t] & np.isfinite(rets[t + 1])
        for out, x in ((same, last[:, columns]), (all_factors, last[:, :-1])):
            if inside.sum() >= max(20, 3 * x.shape[1]):
                out[t + 1] = _AtExposures(x, inside).returns(rets[t + 1], average[t + 1])
    return measures, same, all_factors


def compare_picks(
    scores: Mapping[str, pd.Series],
    returns: pd.Series,
    risk_model: Any,
    n: Union[int, Sequence[int]] = (10, 20),
    exit_share: float = 0.5,
    review_every: int = 5,
    lag: int = 1,
    cost_bps: Union[float, pd.Series] = 20.0,
    universe: Optional[pd.Series] = None,
    start: Any = None,
    end: Any = None,
    match: Sequence[str] = ("beta", "specific risk"),
    controls: bool = True,
    benchmark: Optional[pd.Series] = None,
    n_splits: int = 12,
    random_state: int = 0,
    ann_factor: int = 252,
    registry: Optional[TrialRegistry] = None,
) -> PickComparison:
    """
    Which score makes the better list of ``n`` stocks, and is it more than a list of risky stocks?

    Every score is run through :func:`buy_only_list` with the same rule. Three things make the answer worth more than one
    backtest of ten names:

    * the return above the average stock is split into what other stocks with the same ``match`` measures earned (``style``)
      and the rest (``selection``). ``specific_net`` goes further and asks for the same exposures to every factor of the risk
      model: what is left is the choice of single stocks, without the industries and styles they come from;
    * lists sorted on each of the ``match`` measures alone are added as ``control: ...`` rows. A score whose list earns no
      more than those has found risk, not stocks;
    * the stocks are split ``n_splits`` times into two random halves, a list is held in each half and the lists are averaged,
      each read on other days of the review period. ``tracking_error`` is that of a single list.

    The standard errors (Newey-West, 21 bars) are those of the days, not of the splits: averaging over halves makes the
    result depend less on single names and adds no years.

    Parameters
    ----------
    scores : mapping of str to pd.Series
        The first is the one the others are compared with. All are run on the days on which every one of them is available.
    returns, exit_share, review_every, lag, cost_bps, universe, start, end
        As in :func:`buy_only_list`.
    risk_model : FactorRiskModel
        Gives the measures to match on.
    match : sequence of str
        Names of the model's factors, or ``"specific risk"``.
    benchmark : pd.Series, optional
        Daily return of an index to compare the lists with too, for example one weighted by market value. Days it does not
        have are left out of this comparison, with a warning.
    n_splits : int
        0 runs lists on all stocks, averaged over (at most five) starting days of the review period.
    registry : TrialRegistry, optional
        Where every list that is not a control is logged as a trial, with its return above the average stock after costs.
    """
    sizes = [int(k) for k in np.atleast_1d(n)]
    for k in sizes:
        _rule(k, exit_share, review_every, lag)
    if not isinstance(scores, Mapping) or not scores:
        raise ValueError("scores must be a mapping of names to scores.")
    if int(n_splits) < 0:
        raise ValueError("n_splits must not be negative.")
    grid = _Grid(returns.index)
    rets = grid.wide(returns.to_numpy(dtype=float))
    rets[~np.isfinite(rets)] = np.nan
    inside = _inside(grid, universe)
    member = grid.flags(universe) & np.isfinite(rets)
    usual = float(np.median(member.sum(axis=1)[member.any(axis=1)]))
    if max(sizes) * 2 > usual / (2 if n_splits else 1):
        raise ValueError(f"Lists of {max(sizes)} stocks need at least twice as many to choose from: there are {usual:.0f} on a usual day"
                         + (" and half of them in every split; n_splits=0 uses all." if n_splits else "."))
    tables = {str(k): np.where(member, grid.wide(v.reindex(grid.index).to_numpy(dtype=float)), np.nan) for k, v in scores.items()}
    names = list(tables)
    held_before = np.vstack([np.zeros((1, grid.shape[1]), dtype=bool), member[:-1]]) & np.isfinite(rets)
    average = np.where(held_before, rets, 0.0).sum(axis=1) / np.maximum(held_before.sum(axis=1), 1)
    measures, same_risk, same_factors = _matched_returns(risk_model, grid, rets, member, average, list(match))
    if controls:
        tables.update({f"control: highest {m}": np.where(member, x, np.nan) for m, x in measures.items()})
    cost = _cost_table(cost_bps, grid, "compare_picks")

    enough = np.all([np.isfinite(x).sum(axis=1) >= 2 * max(sizes) * (2 if n_splits else 1) for x in tables.values()], axis=0)
    first = 0 if start is None else int(grid.dates.searchsorted(pd.Timestamp(start)))
    last = len(grid.dates) - 1 if end is None else int(grid.dates.searchsorted(pd.Timestamp(end), side="right")) - 1
    bars = np.flatnonzero(enough)
    bars = bars[(bars >= first) & (bars <= last)]
    begin = int(bars[0]) + int(lag) + int(review_every) if len(bars) else len(grid.dates)
    stop = min(int(bars[-1]) + int(lag) + int(review_every), len(grid.dates) - 1) if len(bars) else 0
    if stop - begin < 60:
        raise ValueError("Fewer than 60 days on which every score has enough stocks for two lists.")

    rng, every = np.random.default_rng(random_state), np.arange(grid.shape[1])
    lists = [(every, int(k)) for k in np.unique(np.linspace(0, int(review_every), 5, endpoint=False).astype(int))]
    if n_splits:
        lists = []
        for k in range(int(n_splits)):
            half = np.sort(rng.permutation(grid.shape[1])[:grid.shape[1] // 2])
            lists += [(half, 2 * k), (np.setdiff1d(every, half), 2 * k + 1)]
    window, rows, daily = slice(begin, stop + 1), [], {}
    years, middle = (stop + 1 - begin) / ann_factor, (stop + 1 - begin) // 2
    index = None if benchmark is None else benchmark.reindex(grid.dates[window])
    if index is not None and index.isna().any():
        if index.isna().all():
            raise ValueError("benchmark has no return on the days of the comparison: are its dates those of `returns`?")
        warnings.warn(f"compare_picks: the benchmark has no return on {int(index.isna().sum())} of {len(index)} days; "
                      "above_benchmark leaves them out.", RuntimeWarning, stacklevel=2)

    def mean(x: np.ndarray) -> float:
        return float(np.mean(x) * ann_factor)

    def error(x: np.ndarray) -> float:
        return float(_newey_west_se_mean(np.asarray(x, dtype=float), max_lags=21) * ann_factor)

    for label, table in tables.items():
        for size in sizes:
            runs = []
            for columns, offset in lists:
                part = table[:, columns]
                reviews = _review_bars(part, inside[:, columns], int(bars[0]), int(bars[-1]), review_every, offset % int(review_every))
                runs.append(_run_list(part, inside[:, columns], rets[:, columns], cost[:, columns], size, float(exit_share), reviews, int(lag),
                                      (same_risk[:, columns], same_factors[:, columns]), window))
            gross, net, turnover = (np.mean([np.nan_to_num(run[k][window]) for run in runs], axis=0) for k in ("gross", "net", "turnover"))
            matched, factors = np.mean([np.nan_to_num(run["matched"][:, window]) for run in runs], axis=0)
            added = np.zeros(grid.shape[1])
            for (columns, _), run in zip(lists, runs):
                added[columns] += run["added"] / len(runs)
            best, base = np.argsort(-added)[:5], average[window]
            picked, sold = net - matched, sum(run["sold"] for run in runs)
            se = error(picked)
            rows.append({
                "score": label, "n": size, "turnover": mean(turnover), 
                "holding_years": sum(run["held_bars"] for run in runs) / sold / ann_factor if sold else np.nan,
                "beta": float(np.cov(gross, base)[0, 1] / np.var(base, ddof=1)), "active": mean(gross - base), "style": mean(matched - base),
                "selection": mean(gross - matched), "active_net": mean(net - base),
                "active_std_error": error(net - base), "selection_net": mean(picked), "std_error": se,
                "t": mean(picked) / se if se > 0.0 else np.nan, "first_half": mean(picked[:middle]), "second_half": mean(picked[middle:]),
                "specific_net": mean(net - factors), "specific_std_error": error(net - factors),
                "tracking_error": float(np.mean([np.std(run["gross"][window] - base) for run in runs]) * np.sqrt(ann_factor)),
                "five_best": float(added[best].sum() / years), "names": ", ".join(str(a) for a in grid.assets[best])})
            daily[(label, size)] = pd.DataFrame({"net": net, "matched": matched, "same_factors": factors, "average": base}, index=grid.dates[window])
            if index is not None:
                above = (daily[(label, size)]["net"] - index).dropna().to_numpy()
                rows[-1].update(above_benchmark=mean(above), benchmark_std_error=error(above))
            if registry is not None and label in names:
                registry.log(daily[(label, size)]["net"] - daily[(label, size)]["average"], name=f"{label} | {size} stocks", params={
                    "score": label, "n": size, "exit_share": float(exit_share), "review_every": int(review_every), "lag": int(lag),
                    "cost": f"{float(cost_bps):g} bps" if np.isscalar(cost_bps) else "per asset and date", "n_splits": int(n_splits)})
    against = []
    for label in list(tables)[1:]:
        for size in sizes:
            new, old = daily[(label, size)], daily[(names[0], size)]
            total = (new["net"] - old["net"]).to_numpy()
            chosen, specific = (total - (new[c] - old[c]).to_numpy() for c in ("matched", "same_factors"))
            against.append({"score": label, "n": size, "against": names[0], "net": mean(total), "net_std_error": error(total),
                            "selection_net": mean(chosen), "selection_std_error": error(chosen),
                            "specific_net": mean(specific), "specific_std_error": error(specific)})
    return PickComparison(pd.DataFrame(rows).set_index(["score", "n"]), pd.DataFrame(against), daily)


# ---------------------------------------------------------------------------------------------------------- the scores
def multi_horizon_scores(
    factors: pd.DataFrame,
    returns: pd.Series,
    risk_model: Any,
    horizons: Sequence[int] = (21, 63, 126),
    lag: int = 1,
    smooth: int = 21,
    hedge: Union[None, str, Sequence[str]] = ("market", "beta"),
    specific_risk: bool = True,
    universe: Optional[pd.Series] = None,
    estimator: Optional[Any] = None,
    allow_closed_bars: int = 0,
    return_parts: bool = False,
    name: str = "multi_horizon_score",
    **fit: Any,
) -> Union[pd.Series, Tuple[pd.Series, pd.DataFrame]]:
    """
    Average of walk-forward models that were each trained on the hedged return over another horizon.

    For every horizon the factors are fitted on :func:`~factorlab.research.hedged_learning.hedged_labels` with
    :func:`~factorlab.research.factor_combination.walk_forward_combination`, which leaves out the days whose label was not
    known yet: the longer the horizon, the later the first score. The scores of each day are standardized, averaged over the
    horizons, and averaged again over the last ``smooth`` days. There is a score from the day on which the model of the
    longest horizon has one.

    Blitz, Hanauer, Hoogteijling and Howard (2023) compare training horizons of one month to a year on US stocks and find
    that since 2004 the longer ones earn more after costs. Averaging takes the choice away.

    Parameters
    ----------
    factors, universe, estimator
        As in ``walk_forward_combination``.
    returns, risk_model, hedge, specific_risk, allow_closed_bars
        As in ``hedged_labels``. Stocks of several exchanges need ``allow_closed_bars``: without it a label whose window holds
        a holiday is missing, and with long horizons that is every label.
    smooth : int
        Bars of the trailing mean; 1 for none. It lowers the turnover of a list by a quarter to a third.
    return_parts : bool
        Also return the standardized scores of every horizon, one column each.
    **fit
        Passed to ``walk_forward_combination`` (``ridge``, ``min_train``, ``refit_every``, ...).
    """
    steps = [int(h) for h in horizons]
    if not steps or min(steps) < 1 or len(set(steps)) != len(steps):
        raise ValueError("horizons must be different positive numbers of bars.")
    if int(smooth) < 1:
        raise ValueError("smooth must be at least 1.")
    parts = {}
    for h in steps:
        labels = hedged_labels(returns, risk_model, horizon=h, lag=lag, hedge=hedge, specific_risk=specific_risk, universe=universe,
                               allow_closed_bars=allow_closed_bars)
        score = walk_forward_combination(factors, returns, horizon=h, lag=lag, target=labels, universe=universe, estimator=estimator, **fit)
        by_day = score.groupby(level=0)
        parts[h] = (score - by_day.transform("mean")) / by_day.transform("std")
    table = pd.DataFrame(parts)
    out = table.mean(axis=1, skipna=False)
    if int(smooth) > 1:
        wide = out.unstack(level=1)
        trailing = wide.rolling(int(smooth), min_periods=1).mean().where(wide.notna())
        out = trailing.stack(future_stack=True).reindex(out.index)
    out = out.rename(name)
    return (out, table) if return_parts else out
