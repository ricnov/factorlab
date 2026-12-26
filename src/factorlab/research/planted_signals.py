"""
Scores of known skill on real returns: a test bench for portfolio construction.

A backtest of a real signal mixes three things: how good the signal is, how well the portfolio uses it and luck. With an
information coefficient of 0.02 the first and the last drown the second, so two rules for building a portfolio can hardly be
told apart. Here the skill is planted: the score of a stock is a mixture of its own future returns and of noise::

    score_t = a * u_t + sqrt(1 - a^2) * e_t,      u_t = r_(t+1) + d r_(t+2) + d^2 r_(t+3) + ...,      d = 0.5 ** (1 / half_life)

with ``r`` the returns divided by the volatility known before them, and ``e`` noise with the same memory. Both parts
are standardized across the stocks of each date. ``a`` is set so that the score has the information coefficient that was asked
for. Because both parts fade at the same rate, today's score holds what its own past knows, up to the jumps that ``clip`` cuts and
to changes of volatility. The returns stay the real ones: fat tails, sectors, crises and the handful of stocks that make the index.
The sum ``u`` runs to the last bar of the panel; in the last few half-lives there is less future left to know, and ``a`` shrinks with it,
so that the skill for the next bars is the same on every date.

The same draw of noise with ``ic=0`` is the *placebo*. The difference between the two runs of a rule is what the rule keeps of the
skill; the placebo alone shows what the rule earns without any, such as a tilt to volatile stocks in a rising market, and its costs.
Costs are in both runs, so they largely cancel in the difference: a rule is better than another only if its return is.

The information coefficient is the correlation with returns divided by volatility. Against plain returns it reads about a tenth
lower, because the stocks of high volatility make the most noise; :meth:`PlantedSignals.realised_ic` measures it.

The scores know the future. They are for comparing rules, never for an estimate of what a strategy would have earned.
"""
from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.factors.analysis.ic import _newey_west_se_mean

__all__ = ["PlantedSignals", "skill_kept"]


class PlantedSignals:
    """
    Scores with a chosen information coefficient for a panel of returns.

    Parameters
    ----------
    returns : pd.DataFrame
        Returns by date and asset. With the specific returns of a risk model the skill is about single stocks only; with total
        returns the scores also know the future of sectors and styles.
    half_life : float
        Half-life of the scores in bars.
    horizon : int
        Bars over which the information coefficient is measured.
    universe : pd.DataFrame, optional
        True where a stock can be scored. Default: where the return is known.
    volatility : pd.DataFrame, optional
        Volatility of one bar, known at the end of each date. Default: the standard deviation of the last ``window`` returns.
    window : int
        Bars of the default volatility.
    volatility_power : float
        How the payoff to a score grows with the volatility of the stock: 1 (default) makes the expected return proportional to
        volatility times score, as the optimizers of this library assume with ``ic``; 0 makes it the same for every stock. The
        information coefficient is the one asked for in every case.
    clip : float
        Largest standardized future return, in absolute terms, so that single jumps do not decide who gets a high score.
    seed : int
        Seed of the noise.

    Attributes
    ----------
    volatility : pd.DataFrame
        The volatilities used.
    """

    def __init__(
        self, returns: pd.DataFrame, half_life: float = 63.0, horizon: int = 21, universe: Optional[pd.DataFrame] = None,
        volatility: Optional[pd.DataFrame] = None, window: int = 126, volatility_power: float = 1.0, clip: float = 4.5, seed: int = 0,
    ):
        if not (np.isfinite(half_life) and float(half_life) > 0.0):
            raise ValueError("half_life must be finite and > 0.")
        if int(horizon) < 1 or int(horizon) != float(horizon):
            raise ValueError("horizon must be a whole number >= 1.")
        if not float(clip) > 0.0:
            raise ValueError("clip must be > 0.")
        self.returns = returns.astype(float).sort_index()
        self.half_life, self.horizon, self.seed = float(half_life), int(horizon), int(seed)
        self.volatility_power, self.clip = float(volatility_power), float(clip)
        if volatility is None:
            volatility = self.returns.rolling(int(window), min_periods=max(2, int(window) // 2)).std()
        self.volatility = volatility.reindex(index=self.returns.index, columns=self.returns.columns).astype(float)
        known = self.returns.notna() if universe is None else universe.reindex(index=self.returns.index, columns=self.returns.columns).fillna(False).astype(bool)
        self._known = known.to_numpy() & (self.volatility.to_numpy() > 0.0)
        if not self._known.any():
            raise ValueError("No stock has a volatility on any date: the returns are shorter than the window.")
        self._decay = 0.5 ** (1.0 / self.half_life)
        self._future = self._standardize(self._future_returns())
        self._share = self._loading_by_date()

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        x = np.where(self._known, x, np.nan)
        count = self._known.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.nansum(x, axis=1, keepdims=True) / count
            sd = np.sqrt(np.nansum((x - mean) ** 2, axis=1, keepdims=True) / count)
            return np.where(sd > 1e-12, (x - mean) / sd, np.where(self._known, 0.0, np.nan))

    def _future_returns(self) -> np.ndarray:
        r = np.nan_to_num(self.returns.to_numpy(dtype=float))
        vol = self.volatility.to_numpy(dtype=float)
        ahead = np.zeros_like(r)
        for t in range(len(r) - 2, -1, -1):
            ahead[t] = r[t + 1] + self._decay * ahead[t + 1]
        scale = np.sqrt(1.0 - self._decay ** 2)
        with np.errstate(invalid="ignore", divide="ignore"):
            u = np.clip(ahead * scale / vol, -self.clip, self.clip)
            return u if self.volatility_power == 1.0 else u * vol ** (self.volatility_power - 1.0)        # its level is standardized away

    def _loading_by_date(self) -> np.ndarray:
        """
        What ``a`` is multiplied by on each date.

        The future returns are standardized to a spread of one. Where fewer bars are left the sum is shorter, so each of its returns gets a
        larger weight; and where the payoff does not grow with volatility, the sum is less correlated with returns over volatility.
        """
        n = len(self._known)
        left = np.arange(n - 1, -1, -1, dtype=float)
        share = np.sqrt(1.0 - self._decay ** (2.0 * left))
        if self.volatility_power != 1.0:
            v = np.where(self._known, self.volatility.to_numpy(dtype=float), np.nan) ** (self.volatility_power - 1.0)
            count = np.maximum(self._known.sum(axis=1), 1)
            share = share / np.maximum(np.nansum(v, axis=1) / count / np.sqrt(np.maximum(np.nansum(v * v, axis=1) / count, 1e-300)), 1e-12)
            share = np.where(self._known.any(axis=1), share, 0.0)
        return share

    def _noise(self, draw: int) -> np.ndarray:
        # numpy pads short seeds with zeros: [0, 0] is the stream of default_rng(0), which often made the returns themselves
        rng = np.random.default_rng([self.seed, int(draw), 20261226])
        shocks = rng.standard_normal(self._known.shape)
        fresh, out = np.sqrt(1.0 - self._decay ** 2), np.empty(self._known.shape)
        out[0] = shocks[0]
        for t in range(1, len(out)):
            out[t] = self._decay * out[t - 1] + fresh * shocks[t]
        return out

    def loading(self, ic: float) -> float:
        """The weight ``a`` of the future returns in a score with this information coefficient over ``horizon`` bars."""
        d, h = self._decay, self.horizon
        a = float(ic) * np.sqrt(h) * (1.0 - d) / ((1.0 - d ** h) * np.sqrt(1.0 - d * d))
        if not abs(a) <= 1.0:
            raise ValueError(f"An information coefficient of {ic:g} over {h} bars is out of reach with a half-life of {self.half_life:g} bars.")
        return float(a)

    def scores(self, ic: float, draw: int = 0) -> pd.DataFrame:
        """
        Standardized scores with information coefficient ``ic`` (0: the placebo), NaN outside the universe.

        Equal ``draw`` numbers share the same noise, whatever the skill.
        """
        a = (self.loading(ic) * self._share)[:, None]
        if np.abs(a).max() > 1.0:
            raise ValueError(f"An information coefficient of {ic:g} is out of reach with volatility_power={self.volatility_power:g}: volatilities differ too much.")
        out = self._standardize(a * np.nan_to_num(self._future) + np.sqrt(1.0 - a * a) * self._noise(draw))
        return pd.DataFrame(out, index=self.returns.index, columns=self.returns.columns)

    def realised_ic(self, scores: pd.DataFrame, returns: Optional[pd.DataFrame] = None, rank: bool = True) -> float:
        """
        Average cross-sectional correlation of the scores with the returns of the next ``horizon`` bars, dates ``horizon`` apart.

        ``returns`` are the panel's own by default. Against total returns a skill about specific returns looks smaller. To plant
        a skill that reads 0.02 against some returns, scale ``ic`` by what this method finds for a first guess.
        """
        r = np.nan_to_num((self.returns if returns is None else returns.reindex_like(self.returns)).to_numpy(dtype=float))
        total = np.vstack([np.zeros(r.shape[1]), np.cumsum(r, axis=0)])
        values: list = []
        s = scores.reindex_like(self.returns).to_numpy(dtype=float)
        for t in range(0, len(r) - self.horizon, self.horizon):
            ok = np.isfinite(s[t])
            if ok.sum() < 3:
                continue
            x, y = pd.Series(s[t][ok]), pd.Series((total[t + 1 + self.horizon] - total[t + 1])[ok])
            values.append((x.rank() if rank else x).corr(y.rank() if rank else y))
        return float(np.nanmean(values)) if values else np.nan


def skill_kept(
    run: Callable[[pd.DataFrame], Union[pd.Series, Dict[str, pd.Series]]], signals: PlantedSignals, ics: Union[float, Sequence[float]] = (0.02,),
    draws: Union[int, Sequence[int]] = 10, ann_factor: float = 252.0, baseline: Optional[str] = None, lags: Optional[int] = None,
) -> pd.DataFrame:
    """
    What one or several portfolio rules keep of a planted skill, and how sure the differences between them are.

    Parameters
    ----------
    run : callable
        Takes scores (dates by assets) and returns the net returns of a portfolio, or a dictionary of them by name of the rule.
    signals : PlantedSignals
    ics : float or sequence of float
        Information coefficients to plant; the placebo is always run.
    draws : int or sequence of int
        Draws of noise.
    ann_factor : float
        Number of returns a year.
    baseline : str, optional
        Name of the rule that the others are compared with, on the same draws and dates.
    lags : int, optional
        Lags of the Newey-West errors over time. Default: the half-life of the scores in bars, which suits returns by bar, and at most
        a quarter of the sample.

    Returns
    -------
    pd.DataFrame
        By rule and ``ic``: ``growth`` (compound growth a year of the typical draw, net), ``placebo`` (the same without skill), ``kept`` (mean return
        a year with skill minus without), its two standard errors ``draw_error`` and ``history_error``, ``volatility`` a year and
        ``draws``. With ``baseline`` also ``ahead`` (mean net return a year with skill less that of the baseline), ``ahead_draw_error`` and
        ``ahead_history_error``.

    Notes
    -----
    All draws share one history of returns. ``draw_error`` is the spread over the draws: how well the number is known *for this history*.
    ``history_error`` comes from the variation over time of the average of the draws (Newey and West 1987): how much the number would
    move in another history like this one. The second is the one to judge by when a rule is meant for the future, and it does not shrink
    with more draws. It is itself an estimate: over ten years and a half-life of three months two such errors cover the truth about 19 times
    in 20, over two years about 9 times in 10. All numbers use the dates on which every run has a return, with a warning when that
    leaves out a return.
    """
    numbers = list(range(int(draws))) if isinstance(draws, (int, np.integer)) else [int(d) for d in draws]
    if len(numbers) < 2 or len(set(numbers)) < len(numbers):
        raise ValueError("At least two different draws are needed for a standard error.")
    levels = [float(v) for v in np.atleast_1d(np.asarray(ics, dtype=float))]
    if not levels or 0.0 in levels or len(set(levels)) < len(levels):
        raise ValueError("ics must be different from zero (the placebo is always run) and from each other.")
    year = float(ann_factor)
    if not year > 0.0:
        raise ValueError("ann_factor must be > 0.")
    if lags is not None and int(lags) < 0:
        raise ValueError("lags must be >= 0.")

    results: Dict[float, List[Dict[str, pd.Series]]] = {ic: [] for ic in (0.0, *levels)}
    for d in numbers:
        for ic, runs in results.items():
            res = run(signals.scores(ic, d))
            runs.append({"rule": res} if isinstance(res, pd.Series) else dict(res))
    names = list(results[0.0][0])
    for ic, runs in results.items():
        for d, one in zip(numbers, runs):
            if set(one) != set(names) or any(not s.notna().any() for s in one.values()):
                raise ValueError(f"Every run must return the same rules, each with returns: draw {d} with ic={ic:g} does not.")
    if baseline is not None and baseline not in names:
        raise ValueError(f"baseline must be one of the rules, got {baseline!r}.")

    every = [one[name] for runs in results.values() for one in runs for name in names]
    dates = pd.concat([s.dropna() for s in every], axis=1, join="inner").index
    if len(dates) < 3:
        raise ValueError("The runs have fewer than three dates in common.")
    if any(int(s.notna().sum()) > len(dates) for s in every):
        warnings.warn(f"Not every run has a return on every date: only the {len(dates)} dates that all runs share are used.", RuntimeWarning, stacklevel=2)
    paths = {ic: {name: [one[name].reindex(dates).astype(float) for one in runs] for name in names} for ic, runs in results.items()}
    n = len(dates)
    n_lags = min(max(int(round(signals.half_life)), 1), n // 4) if lags is None else min(int(lags), n - 2)
    if n < 10 * n_lags:
        warnings.warn(f"{n} returns are few for errors with {n_lags} lags: take history_error as a rough guide.", RuntimeWarning, stacklevel=2)

    def compare(one: List[pd.Series], other: List[pd.Series]) -> Tuple[float, float, float]:
        """Mean of the difference a year, its error over the draws and its error over time."""
        gaps = np.array([(a - b).to_numpy() for a, b in zip(one, other)])
        by_draw, by_date = gaps.mean(axis=1), gaps.mean(axis=0)
        history = 0.0
        if np.ptp(by_date) > 1e-15:         # deviations from the sample's own mean are too small by the share of the lags in the sample
            history = float(_newey_west_se_mean(by_date, n_lags)) / float(np.sqrt(1.0 - (n_lags + 1) / n))
        return float(by_draw.mean()) * year, float(by_draw.std(ddof=1) / np.sqrt(len(by_draw))) * year, history * year

    def growth(one: List[pd.Series]) -> float:
        return float(np.expm1(np.mean([np.log1p(s).mean() for s in one]) * year))

    rows: list = []
    for name in names:
        for ic in levels:
            skilled = paths[ic][name]
            kept = compare(skilled, paths[0.0][name])
            row: Dict[str, Any] = {
                "rule": name, "ic": ic, "growth": growth(skilled), "placebo": growth(paths[0.0][name]),
                "kept": kept[0], "draw_error": kept[1], "history_error": kept[2],
                "volatility": float(np.mean([s.std() for s in skilled]) * np.sqrt(year)), "draws": len(numbers),
            }
            if baseline is not None:
                row.update(zip(("ahead", "ahead_draw_error", "ahead_history_error"), compare(skilled, paths[ic][baseline])))
            rows.append(row)
    return pd.DataFrame(rows).set_index(["rule", "ic"])
