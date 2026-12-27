"""
Performance attribution of the positions of a portfolio, with the errors of the attribution.

A factor risk model says what each position should have earned from the factors it is exposed to. What is left is
the specific return, the part that stock picking can claim::

    return of the portfolio  =  sum of exposure x factor return  +  specific return

:func:`attribute_performance` does this for a history of weights and a fitted
:class:`~factorlab.risk.FactorRiskModel`, and answers four questions that the plain sum leaves open.

**How exact is the split?** Factor returns are estimates. The return of a factor is that of a portfolio of stocks which
carries specific risk of its own, so a part of the specific return ends up in the factors and back. The split is given
with its standard error, ``b' P D P' b`` per bar (``b`` the exposures, ``P`` the factor portfolios of the regression,
``D`` the specific variances), Paleologo (2025), section 14.2, for any regression weights.

**Which factor gets the credit when factors move together?** The plain split gives momentum only what momentum's own
return paid, even when the exposure to momentum was a bet on the market. The nested split goes through the groups in
order (market, industries, countries, styles): each group takes everything that its factors explain of the return that
is left, through the factor covariance of the day, and passes on a rest that is uncorrelated with it. This is the nested
maximal attribution of section 14.3; with one group it is the maximal attribution to that group.

**What was the skill?** The specific return per unit of specific risk is, exactly,

    selection x breadth + sizing,

with *selection* the average, over the positions, of the standardized specific return on the side of the position,
*breadth* the square root of the effective number of positions, and *sizing* the covariance between being right and being
large (section 14.4). Over time a fourth term appears, *timing*: more risk on the days that pay more. Here it is not
found by simulating a second portfolio with equal sizes, as in Paleologo (2021), section 8.2, but as the covariance that
completes the sum, so the four parts add up to the specific return without a rest:

    mean specific return = mean risk x (mean of selection x breadth) + mean risk x mean sizing + timing.

**Is it more than luck?** Every line has the standard error of its mean over time (Newey & West 1987), which is a
different and usually larger uncertainty than the error of the split.

For a portfolio with a benchmark all of this is done on the active weights, and the specific return is divided into the
names that are held and those that are not: a list of ten stocks has ten picks and hundreds of small underweights, and
the skill of the list is in the first.

References
----------
- Paleologo, G. A. (2025). The Elements of Quantitative Investing. Wiley. Chapter 14.
- Paleologo, G. A. (2021). Advanced Portfolio Management. Wiley. Chapter 8.
- Frongello, A. S. B. (2002). Attribution Linking: Proofed and Clarified. Journal of Performance Measurement 7(1).
- Grinold, R. C., & Kahn, R. N. (2000). Active Portfolio Management, 2nd ed. McGraw-Hill. Chapter 17.
- Newey, W. K., & West, K. D. (1987). A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation
  Consistent Covariance Matrix. Econometrica 55(3).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

__all__ = [
    "DaySplit",
    "FactorDay",
    "PerformanceAttribution",
    "attribute_performance",
    "drifted_weights",
    "factor_day",
    "link_parts",
    "split_day",
]

_EIGEN_CUT = 1e-6     # eigenvalues of a block of the factor correlations below this share of the largest are left out
_EMPTY_CUT = 1e-10    # the same for the errors of the factor returns, whose empty directions are exact up to rounding


def drifted_weights(targets: pd.DataFrame, returns: pd.DataFrame, cash: Union[float, pd.Series] = 0.0) -> pd.DataFrame:
    """
    Weights at the close of every bar of a portfolio that is only traded on the dates of ``targets``.

    Between two trades the weights move with the returns. What is not invested earns ``cash`` (per bar). Row ``t`` holds
    the weights after the trade of that close, which earn the return of the next bar, the form that
    :func:`attribute_performance` takes.

    Parameters
    ----------
    targets : DataFrame, dates x assets
        Weights bought at the close of each date. An asset that is missing has weight zero.
    returns : DataFrame, dates x assets
        Simple returns; row ``t`` is the return from the close before to the close of ``t``. A missing return counts
        as zero.
    """
    goal = targets.astype(float).fillna(0.0).sort_index()
    r = returns.astype(float).sort_index()
    missing = goal.columns.difference(r.columns)
    if len(missing):
        raise ValueError(f"No returns for {len(missing)} asset(s) of the targets: {[str(a) for a in missing[:8]]}.")
    if not goal.index.isin(r.index).all():
        raise ValueError("Every date of the targets must be a date of the returns.")
    r = r.loc[goal.index[0]:, goal.columns]
    move = r.fillna(0.0).to_numpy()
    rate = pd.Series(cash, index=r.index).astype(float).to_numpy() if np.isscalar(cash) else cash.reindex(r.index).fillna(0.0).to_numpy(dtype=float)
    at = {int(i): row for i, row in zip(r.index.get_indexer(goal.index), goal.to_numpy())}
    out = np.empty_like(move)
    w = np.zeros(move.shape[1])
    for t in range(len(r)):
        if t > 0:
            growth = 1.0 + float(w @ move[t]) + (1.0 - float(w.sum())) * rate[t]
            if not growth > 0.0:
                raise ValueError(f"The portfolio is wiped out on {r.index[t].date()}.")
            w = w * (1.0 + move[t]) / growth
        if t in at:
            w = at[t].copy()
        out[t] = w
    return pd.DataFrame(out, index=r.index, columns=r.columns)


def _hac_se(y: np.ndarray, lags: Optional[int]) -> float:
    """Standard error of the mean (Newey-West; default lags ``4 (T / 100)^(2/9)``)."""
    n = len(y)
    if n < 3:
        return np.nan
    e = y - y.mean()
    k = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))) if lags is None else int(lags)
    k = min(max(k, 0), n - 1)
    v = float(e @ e)
    for j in range(1, k + 1):
        v += 2.0 * (1.0 - j / (k + 1.0)) * float(e[j:] @ e[:-j])
    return float(np.sqrt(max(v, 0.0) / n / (n - 1)))


def _project(block: np.ndarray, cross: np.ndarray) -> np.ndarray:
    """``cross @ inv(block)`` for a covariance ``block`` that may be singular, on the correlation scale."""
    sd = np.sqrt(np.maximum(np.diag(block), 0.0))
    live = sd > 0.0
    out = np.zeros_like(cross)
    if not live.any():
        return out
    scale = sd[live]
    corr = block[np.ix_(live, live)] / np.outer(scale, scale)
    lam, vec = np.linalg.eigh(0.5 * (corr + corr.T))
    keep = lam > _EIGEN_CUT * lam[-1]
    inv = (vec[:, keep] / lam[keep]) @ vec[:, keep].T
    out[:, live] = (cross[:, live] / scale) @ inv / scale
    return out


def _possible(F: np.ndarray, noise: Optional[np.ndarray]) -> np.ndarray:
    """
    The factor covariance ``F`` without the directions in which no factor return can come out of the regression of the day.

    Industries and countries add up to the market, so the regression sets their weighted sum to zero. The weights move with
    the market values, and a covariance estimated over months leaves a sliver of variance in the direction that is empty
    today. Divided by it, a small covariance becomes a coefficient of ten or more. ``noise``, the error covariance of the
    factor returns, is exactly zero in those directions, which is how they are found. It is also zero for a group that no
    share belongs to any more.
    """
    if noise is None:
        return F
    sd = np.sqrt(np.maximum(np.diag(noise), 0.0))
    live = sd > 0.0
    if not live.any():
        return F
    F = np.where(np.outer(live, live), F, 0.0)
    lam, vec = np.linalg.eigh(noise[np.ix_(live, live)] / np.outer(sd[live], sd[live]))
    empty = np.zeros((len(F), int((lam <= _EMPTY_CUT * lam[-1]).sum())))
    empty[live] = vec[:, lam <= _EMPTY_CUT * lam[-1]] / sd[live][:, None]
    if not empty.shape[1]:
        return F
    q, _ = np.linalg.qr(empty)
    keep = np.eye(len(F)) - q @ q.T
    return keep @ F @ keep


def _nested_stages(b: np.ndarray, F: np.ndarray, stages: Sequence[np.ndarray]) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """
    For each stage the coefficients on what is left of its own factors, and the map from the factor returns to that.

    ``T`` maps the factor returns to what is left of them after the stages so far; each stage takes the projection of
    everything that is left on its own factors. The second result is what no stage takes, zero when they cover all factors.
    A factor that the stages before explain in full keeps a variance made of rounding, by which nothing may be divided.
    """
    T = np.eye(len(b))
    whole = np.diag(F)
    out = []
    for own in stages:
        if len(own) == 0:
            out.append((np.zeros(0), np.zeros((0, len(b)))))
            continue
        left = T @ F @ T.T
        some = np.diag(left)[own] > _EMPTY_CUT * whole[own]
        A = np.zeros((len(b), len(own)))
        A[:, some] = _project(left[np.ix_(own[some], own[some])], left[:, own[some]])
        A[own] = np.eye(len(own))                      # a group always takes the whole of its own factors
        out.append((b @ A, T[own]))
        T = T - A @ T[own]
    return out, b @ T


def _nested_coefficients(b: np.ndarray, F: np.ndarray, stages: Sequence[np.ndarray]) -> np.ndarray:
    """One row per stage: the coefficients on the factor returns that the stage takes. The rows add up to ``b``."""
    taken, rest = _nested_stages(b, F, stages)
    rows = np.zeros((len(stages), len(b)))
    for k, (c, left) in enumerate(taken):
        if len(c):
            rows[k] = c @ left
    last = max((k for k, own in enumerate(stages) if len(own)), default=0)
    rows[last] += rest
    return rows


@dataclass
class FactorDay:
    """
    What a factor risk model says about the returns of one bar; everything but the returns was known at the close before.

    Attributes
    ----------
    date, before : Timestamp
        The bar the returns belong to and the one before it.
    exposures : DataFrame
        Shares x factors, at the close before.
    returns : Series
        Estimated return of each factor on the bar.
    covariance : DataFrame
        Factor covariance matrix for the bar, as of the close before.
    specific_variance : Series
        Variance of the specific return of each share, as of the close before.
    error : DataFrame, optional
        Covariance matrix of the errors of ``returns``: the factor returns are those of portfolios of shares, which carry
        specific risk. Missing when the shares of the day before were too few for a regression.
    groups : mapping
        Group of factors (``market``, ``industry``, ``country``, ``style``) -> its factors.
    """

    date: pd.Timestamp
    before: pd.Timestamp
    exposures: pd.DataFrame
    returns: pd.Series
    covariance: pd.DataFrame
    specific_variance: pd.Series
    error: Optional[pd.DataFrame] = None
    groups: Mapping[str, Sequence[str]] = field(default_factory=dict)


def factor_day(model: Any, date: Any) -> Optional[FactorDay]:
    """
    The :class:`FactorDay` of ``date`` from a fitted :class:`~factorlab.risk.FactorRiskModel`.

    None when ``date`` is not a bar of the model, when no covariance matrix was known at the close before, and when too few
    shares traded to estimate a factor return.
    """
    dates = model.dates_
    at = int(dates.get_indexer([pd.Timestamp(date)])[0])
    if at < 1 or dates[at - 1] < model.first_date():
        return None
    before = dates[at - 1]
    returns = model.factor_returns_.loc[dates[at]].reindex(list(model.factors_))
    if returns.isna().all():
        return None
    exposures, covariance, specific = model.factor_structure(before, on_missing="drop")
    return FactorDay(
        date=dates[at], before=before, exposures=exposures, returns=returns.fillna(0.0).astype(float), covariance=covariance,
        specific_variance=specific, error=_return_error(model, before), groups=dict(model.factor_groups_),
    )


def _return_error(model: Any, before: Any) -> Optional[pd.DataFrame]:
    """Covariance of the errors of the factor returns of the bar after ``before``: ``P D P'``."""
    try:
        P = model.pure_factor_portfolios(before)
    except ValueError:                                  # too few shares on that day for the portfolios of the regression
        return None
    d = model.specific_variance(before, list(P.columns), on_missing="drop").reindex(P.columns).fillna(0.0).to_numpy()
    p = P.to_numpy()
    return pd.DataFrame((p * d) @ p.T, index=P.index, columns=P.index)


def _group_stages(order: Sequence[Union[str, Sequence[str]]], groups: Mapping[str, Sequence[str]], factors: Sequence[str]) -> Dict[str, List[int]]:
    """Positions of the factors of each group in ``order``; what no group names comes last as ``other``."""
    factors = list(factors)
    stages: Dict[str, List[int]] = {}
    taken: set = set()
    for item in order:
        if isinstance(item, str):
            if item in groups:
                label, members = item, list(groups[item])
            elif item in factors:
                label, members = item, [item]
            else:
                continue
        else:
            members = list(item)
            label = "+".join(str(m) for m in members)
            unknown = [m for m in members if m not in factors]
            if unknown:
                raise ValueError(f"order names factors the model does not have: {unknown[:8]}.")
        pos = [factors.index(m) for m in members if m not in taken]
        if pos:
            stages[label] = pos
            taken.update(members)
    rest = [i for i, f in enumerate(factors) if f not in taken]
    if rest:
        stages["other"] = rest
    return stages


@dataclass
class DaySplit:
    """
    The return of some positions on one bar, divided by a factor risk model (:func:`split_day`).

    Attributes
    ----------
    parts : Series
        Part of each group of factors in the nested order, ``specific`` and ``uncovered`` (shares the model does not know).
        They add up to the return of the positions.
    factors : Series
        The parts of the groups divided once more among their own factors, each after what the groups before it explain.
    specific : Series
        Specific return of each share the model knows.
    error : float
        Standard error of the sum of the factor parts, and with the other sign of ``specific``; NaN when it is not known.
    """

    parts: pd.Series
    factors: pd.Series
    specific: pd.Series
    error: float


def split_day(
    day: FactorDay, weights: pd.Series, returns: pd.Series, order: Sequence[Union[str, Sequence[str]]] = ("market", "industry", "country", "style")
) -> DaySplit:
    """
    Divide the return of ``weights`` on one bar, as :func:`attribute_performance` does for every bar.

    For positions whose returns are booked elsewhere, such as those of an account with funds and costs. ``weights`` were
    held at the close before; ``returns`` needs a number for each of them.
    """
    w = weights[weights != 0.0].astype(float)
    r = returns.reindex(w.index).to_numpy(dtype=float)
    if not np.isfinite(r).all():
        raise ValueError(f"No return for {list(w.index[~np.isfinite(r)])[:8]}.")
    factors = list(day.returns.index)
    stages = _group_stages(order, day.groups, factors)
    at = day.exposures.index.get_indexer(w.index)
    known = at >= 0
    B = day.exposures.to_numpy(dtype=float)[at[known]]
    f = day.returns.to_numpy(dtype=float)
    hold = w.to_numpy()
    own = r[known] - B @ f
    x = B.T @ hold[known]
    noise = None if day.error is None else day.error.reindex(index=factors, columns=factors).to_numpy(dtype=float)
    F = _possible(day.covariance.reindex(index=factors, columns=factors).to_numpy(dtype=float), noise)
    taken, rest = _nested_stages(x, F, [np.asarray(v, dtype=int) for v in stages.values()])
    detail = np.zeros(len(factors))
    parts = {}
    for (label, pos), (c, left) in zip(stages.items(), taken):
        detail[pos] = c * (left @ f)
        parts[label] = float(detail[pos].sum())
    parts[list(stages)[-1]] += float(rest @ f)
    parts["specific"] = float(hold[known] @ own)
    parts["uncovered"] = float(hold[~known] @ r[~known])
    error = np.nan if noise is None else float(np.sqrt(max(float(x @ noise @ x), 0.0)))
    return DaySplit(pd.Series(parts, dtype=float), pd.Series(detail, index=factors), pd.Series(own, index=w.index[known]), error)


def link_parts(parts: pd.DataFrame, portfolio: pd.Series, reference: Optional[pd.Series] = None) -> pd.DataFrame:
    """
    Add up the parts of daily returns so that they give the return over the whole time, on every day.

    The parts of a day add up to its return (or to the difference to a reference), but the sum over many days is not the
    return over those days, because gains are earned on gains. Here what a part has brought stays invested in the portfolio
    and earns its return from then on::

        total of a part today  =  total yesterday x (1 + return of the portfolio)  +  part of today x value of the reference yesterday

    with values that start at 1. The totals of all parts add up to the difference of the two values without a rest. This is
    the linking of Frongello (2002) with the roles exchanged: he scales the part of today by the past growth of the
    portfolio and carries the totals at the return of the reference. Both add up; the totals of single parts differ.
    Without ``reference`` the parts are those of the portfolio's own return, and the value yesterday is that of a reference
    that never moves.

    Parameters
    ----------
    parts : DataFrame, days x parts
        Parts of the return of each day.
    portfolio, reference : Series
        Returns of the portfolio and the reference on the same days.
    """
    r = portfolio.reindex(parts.index).to_numpy(dtype=float)
    b = np.zeros(len(r)) if reference is None else reference.reindex(parts.index).to_numpy(dtype=float)
    x = parts.to_numpy(dtype=float)
    if not (np.isfinite(r).all() and np.isfinite(b).all() and np.isfinite(x).all()):
        raise ValueError("link_parts needs a number for every day.")
    out = np.empty_like(x)
    total, value = np.zeros(x.shape[1]), 1.0
    for t in range(len(x)):
        total = total * (1.0 + r[t]) + x[t] * value
        value *= 1.0 + b[t]
        out[t] = total
    return pd.DataFrame(out, index=parts.index, columns=parts.columns)


@dataclass
class PerformanceAttribution:
    """
    Result of :func:`attribute_performance`. Every table has one row per bar, dated by the day the return was earned.

    Attributes
    ----------
    pnl : DataFrame
        ``total``, ``factor``, ``specific`` (with a benchmark also ``specific_held`` and ``specific_not_held``),
        ``uncovered`` (positions the model has no exposures for, and bars on which it has no factor returns) and, when the portfolio's own returns were given,
        ``trading`` (what they have beyond the positions: costs, fees, trades within the day). ``total`` is the sum of the
        rest.
    factor_pnl : DataFrame
        Plain split: exposure x factor return, one column per factor. Adds up to ``factor``.
    nested_pnl : DataFrame
        Nested split, one column per group in the order used. Adds up to ``factor``.
    split_error : DataFrame
        Standard error of the split per bar: ``factor`` (the same for the specific return, with the other sign) and one
        column per group of the nested split.
    exposures : DataFrame
        Exposure of the (active) portfolio to each factor at the close before.
    factor_returns : DataFrame
        Estimated return of each factor, as the model has it.
    predicted_vol : DataFrame
        Volatility per bar the model expected at the close before: ``factor``, ``specific``, ``total``.
    skill : DataFrame
        Of the positions judged (``held`` names with a benchmark, else all): ``ratio`` (specific return over specific
        risk), ``selection``, ``breadth``, ``sizing``, ``risk``, ``selection_long``, ``selection_short`` (their sum is
        ``selection``) and ``hit_rate``.
    assets : DataFrame
        One row per asset: ``specific`` and ``factor`` contribution over the whole period, ``bars`` with a position and
        ``mean_weight`` over them.
    """

    pnl: pd.DataFrame
    factor_pnl: pd.DataFrame
    nested_pnl: pd.DataFrame
    split_error: pd.DataFrame
    exposures: pd.DataFrame
    factor_returns: pd.DataFrame
    predicted_vol: pd.DataFrame
    skill: pd.DataFrame
    assets: pd.DataFrame
    ann_factor: float
    lags: Optional[int] = None
    notes: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------------------------------- tables
    def _line(self, y: pd.Series, error: Optional[pd.Series] = None) -> Dict[str, float]:
        v = y.to_numpy(dtype=float)
        a, n = float(self.ann_factor), len(v)
        se = _hac_se(v, self.lags)
        sd = float(v.std(ddof=1)) if n > 1 else np.nan
        return {
            "return": float(v.mean()) * a,
            "volatility": sd * np.sqrt(a),
            "sharpe": float(v.mean()) / sd * np.sqrt(a) if sd > 0.0 else np.nan,
            "std_error": se * a,
            "t_stat": float(v.mean()) / se if se > 0.0 else np.nan,
            "split_error": np.nan if error is None else self._mean_error(error.to_numpy(dtype=float)) * a,
        }

    @staticmethod
    def _mean_error(error: np.ndarray) -> float:
        """Error of the mean over all bars; a bar whose error is not known counts as an average one."""
        known = error[np.isfinite(error)]
        return float(np.sqrt(np.mean(known ** 2) / len(error))) if len(known) else np.nan

    def summary(self) -> pd.DataFrame:
        """
        Annual return, volatility and Sharpe ratio of every part, with two errors: ``std_error`` (and ``t_stat``) of the
        mean over time, luck included, and ``split_error`` of the attribution itself.

        The lines are the total, the groups of the nested split, all factors, the specific return and what the model
        does not cover. A specific return within two ``split_error`` of zero cannot be told from factor return even
        after the fact.
        """
        rows = {"total": self._line(self.pnl["total"])}
        for name in self.nested_pnl.columns:
            rows[name] = self._line(self.nested_pnl[name], self.split_error[name])
        rows["factor"] = self._line(self.pnl["factor"], self.split_error["factor"])
        for name in ("specific", "specific_held", "specific_not_held"):
            if name in self.pnl:
                rows[name] = self._line(self.pnl[name], self.split_error["factor"] if name == "specific" else None)
        for name in ("uncovered", "trading"):
            if name in self.pnl and (self.pnl[name] != 0.0).any():
                rows[name] = self._line(self.pnl[name])
        return pd.DataFrame(rows).T

    def factor_table(self) -> pd.DataFrame:
        """
        Plain split by factor: mean exposure, annual return with its error over time, and that return in two parts,
        ``held`` (mean exposure x mean factor return) and ``timing`` (more exposure on the days the factor paid).

        A factor with a mean exposure of zero can still move the result through ``timing``: exposures change with the
        positions and with the prices.
        """
        rows = {}
        for name in self.factor_pnl.columns:
            x, y = self.exposures[name], self.factor_pnl[name]
            if not (x != 0.0).any():
                continue
            line = self._line(y)
            held = float(x.mean()) * float(self.factor_returns[name].mean()) * float(self.ann_factor)
            rows[name] = {
                "mean_exposure": float(x.mean()),
                **{k: line[k] for k in ("return", "volatility", "std_error", "t_stat")},
                "held": held,
                "timing": line["return"] - held,
            }
        return pd.DataFrame(rows).T

    def skill_table(self) -> pd.DataFrame:
        """
        The specific return of the judged positions as selection, sizing and timing, a sum without a rest.

        ``return`` is the annual return of each part, ``ratio`` its contribution to the information ratio at constant risk
        (timing has none), with the standard error of the mean over time and its t-statistic. ``.attrs`` holds ``breadth``
        (mean effective number of positions), ``positions``, ``hit_rate``, ``risk`` (mean annual specific risk),
        ``invested`` (share of the bars with a position) and ``needed_years``: how long a record with this information
        ratio has to be for a t-statistic of two.

        The split is made on the bars with a position. Returns, errors and ratios are per calendar year all the same, so
        ``specific`` agrees with :meth:`summary` for a portfolio that is sometimes in cash.
        """
        s = self.skill
        a = float(self.ann_factor)
        risk = float(s["risk"].mean())
        share = len(s) / max(len(self.pnl), 1)
        parts = {
            "selection": s["selection"] * s["breadth"],
            "sizing": s["sizing"],
        }
        rows: Dict[str, Dict[str, float]] = {}
        for name, y in parts.items():
            se = _hac_se(y.to_numpy(dtype=float), self.lags)
            m = float(y.mean())
            rows[name] = {
                "return": risk * m * a * share,
                "ratio": m * np.sqrt(a * share),
                "std_error": risk * se * a * share,
                "t_stat": m / se if se > 0.0 else np.nan,
            }
        y = (s["risk"] - risk) * (s["ratio"] - s["ratio"].mean())
        se = _hac_se(y.to_numpy(dtype=float), self.lags)
        rows["timing"] = {
            "return": float(y.mean()) * a * share,
            "ratio": np.nan,
            "std_error": se * a * share,
            "t_stat": float(y.mean()) / se if se > 0.0 else np.nan,
        }
        total = s["ratio"] * s["risk"]
        se = _hac_se(total.to_numpy(dtype=float), self.lags)
        rows["specific"] = {
            "return": float(total.mean()) * a * share,
            "ratio": float(s["ratio"].mean()) * np.sqrt(a * share),
            "std_error": se * a * share,
            "t_stat": float(total.mean()) / se if se > 0.0 else np.nan,
        }
        out = pd.DataFrame(rows).T
        ir = float(rows["specific"]["ratio"])
        out.attrs.update(
            breadth=float((s["breadth"] ** 2).mean()),
            positions=float(s["positions"].mean()),
            invested=share,
            hit_rate=float(s["hit_rate"].mean()),
            risk=risk * np.sqrt(a),
            needed_years=float(4.0 / ir ** 2) if ir != 0.0 else np.inf,
        )
        return out


def attribute_performance(
    weights: pd.DataFrame,
    model: Any,
    returns: pd.DataFrame,
    benchmark: Optional[pd.DataFrame] = None,
    portfolio_returns: Optional[pd.Series] = None,
    order: Sequence[Union[str, Sequence[str]]] = ("market", "industry", "country", "style"),
    lags: Optional[int] = None,
) -> PerformanceAttribution:
    """
    Split the return of a history of positions into factors, specific return and skill. See the module's text.

    Parameters
    ----------
    weights : DataFrame, dates x assets
        Weights at the close of each date, held over the next bar of the model. One row per bar; for a portfolio traded
        less often use :func:`drifted_weights`. Shorts are negative; what is not invested is cash and earns nothing here.
    model : FactorRiskModel
        Fitted on a panel that covers the dates and the assets. Exposures, factor covariance and specific risk are those of
        the close before the return.
    returns : DataFrame, dates x assets
        Simple returns, row ``t`` from the close before to the close of ``t``, in excess of cash if the model's are.
    benchmark : DataFrame, dates x assets, optional
        Benchmark weights at the same closes. The attribution is then of ``weights - benchmark``.
    portfolio_returns : Series, optional
        The return that was actually booked (net of costs) on each date, in excess of the benchmark's when there is one.
        The difference to the positions is reported as ``trading``.
    order : sequence of str or of lists of str
        Order of the nested split: names of the model's factor groups (``model.factor_groups_``) or lists of factor
        names. Groups the model has not are skipped; factors not named come last, as ``other``.
    lags : int, optional
        Lags of the standard errors over time. Default ``4 (T / 100)^(2/9)``.
    """
    if not isinstance(weights, pd.DataFrame) or weights.empty:
        raise ValueError("weights must be a non-empty DataFrame, dates x assets.")
    held = weights.astype(float).fillna(0.0).sort_index()
    if held.index.has_duplicates or held.columns.has_duplicates:
        raise ValueError("weights has duplicate dates or assets.")
    if not np.isfinite(held.to_numpy()).all():
        raise ValueError("weights has infinite values.")
    active = held
    if benchmark is not None:
        base = benchmark.astype(float).fillna(0.0).reindex(held.index)
        if base.isna().any().any():
            raise ValueError("benchmark needs a row for every date of the weights.")
        active = held.sub(base, fill_value=0.0)
    names = active.columns
    held = held.reindex(columns=names).fillna(0.0)
    dates = model.dates_
    at = dates.get_indexer(held.index)
    if (at < 0).any():
        raise ValueError(f"{int((at < 0).sum())} date(s) of the weights are not bars of the model, first {held.index[at < 0][0]}.")
    if len(at) > 1 and (np.diff(at) != 1).any():
        raise ValueError("weights must have one row for every bar of the model between its first and last date (see drifted_weights).")
    use = at + 1 < len(dates)
    at, active, held = at[use], active.loc[use], held.loc[use]
    first = dates.get_loc(model.first_date())
    late = at >= first
    if not late.any():
        raise ValueError(f"No date of the weights has a factor covariance; the first is {model.first_date().date()}.")
    if not late.all():
        warnings.warn(f"{int((~late).sum())} bar(s) before the first factor covariance are left out.", stacklevel=2)
        at, active, held = at[late], active.loc[late], held.loc[late]
    earned = dates[at + 1]
    ret = returns.reindex(index=earned, columns=names).astype(float).to_numpy()

    factors: List[str] = list(model.factors_)
    stages = _group_stages(order, model.factor_groups_, factors)
    stage_pos = [np.asarray(v, dtype=int) for v in stages.values()]

    T, K = len(at), len(factors)
    cols = ["total", "factor", "specific", "specific_held", "specific_not_held", "uncovered"]
    pnl = np.zeros((T, len(cols)))
    f_pnl, expo = np.zeros((T, K)), np.zeros((T, K))
    n_pnl, n_err = np.zeros((T, len(stages))), np.zeros((T, len(stages)))
    err, pvol = np.zeros(T), np.zeros((T, 2))
    sk = np.full((T, 9), np.nan)
    by_asset = np.zeros((len(names), 4))
    estimated = model.factor_returns_.reindex(index=earned, columns=factors)
    silent = estimated.isna().all(axis=1).to_numpy()    # too few stocks traded for a regression: nothing can be split
    f_all = estimated.fillna(0.0).to_numpy(dtype=float)
    h_all, w_all = active.to_numpy(), held.to_numpy()
    n_missing = n_silent = 0
    column = {a: j for j, a in enumerate(names)}
    for i, t in enumerate(at):
        day = dates[t]
        h = h_all[i]
        own = np.flatnonzero(h != 0.0)
        if len(own) == 0:
            continue
        r = ret[i, own]
        gone = ~np.isfinite(r)
        n_missing += int(gone.sum())
        r = np.where(gone, 0.0, r)
        hv = h[own]
        contribution = hv * r
        pnl[i, 0] = contribution.sum()
        if silent[i]:
            pnl[i, 5] = pnl[i, 0]
            err[i], n_err[i] = np.nan, np.nan
            n_silent += 1
            continue
        B, F, d = model.factor_structure(day, list(names[own]), on_missing="drop")
        inside = np.fromiter((column[a] for a in B.index), dtype=int, count=len(B))
        known = np.isin(own, inside)
        pnl[i, 5] = contribution[~known].sum()
        if len(inside) == 0:
            continue
        b, Fm, dv = B.to_numpy(), F.to_numpy(), d.to_numpy()
        hk, rk = hv[known], r[known]                    # own is sorted and factor_structure keeps the order
        f = f_all[i]
        x = b.T @ hk
        e = np.where(gone[known], 0.0, rk - b @ f)      # no return, no specific return: the model saw none either
        lost = gone[known]
        if lost.any():                                  # its factor part would be booked against a return that is not there
            x_live = b[~lost].T @ hk[~lost]
        else:
            x_live = x
        expo[i] = x
        f_pnl[i] = x_live * f
        part = hk * e
        pnl[i, 1], pnl[i, 2] = f_pnl[i].sum(), part.sum()
        mine = w_all[i, inside] != 0.0 if benchmark is not None else np.ones(len(inside), dtype=bool)
        pnl[i, 3], pnl[i, 4] = part[mine].sum(), part[~mine].sum()
        wrong = _return_error(model, day)
        noise = None if wrong is None else wrong.to_numpy()
        coef = _nested_coefficients(x_live, _possible(Fm, noise), stage_pos)
        n_pnl[i] = coef @ f
        if noise is None:                               # too few stocks on the day before for the portfolios of the regression
            err[i], n_err[i] = np.nan, np.nan
        else:
            err[i] = float(np.sqrt(max(x_live @ noise @ x_live, 0.0)))
            n_err[i] = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", coef, noise, coef), 0.0))
        pvol[i] = [np.sqrt(max(float(x @ Fm @ x), 0.0)), np.sqrt(float(np.sum(hk ** 2 * dv)))]
        by_asset[inside, 0] += part
        by_asset[inside, 1] += hk * rk - part
        by_asset[own, 2] += 1.0
        by_asset[own, 3] += hv
        if mine.any():
            bet = hk[mine] * np.sqrt(dv[mine])
            right = np.sign(bet) * e[mine] / np.sqrt(dv[mine])
            size, norm = np.abs(bet), float(np.sqrt(np.sum(bet ** 2)))
            m = len(bet)
            up = bet > 0.0
            sk[i] = [
                float(np.sum(size * right)) / norm,
                right.mean(),
                size.sum() / norm,
                m * float(np.mean(right * size) - right.mean() * size.mean()) / norm,
                norm,
                right[up].sum() / m,
                right[~up].sum() / m,
                float(np.mean(right > 0.0)),
                m,
            ]
    if n_missing:
        warnings.warn(f"{n_missing} position(s) had no return on the next bar; they count as zero return.", stacklevel=2)

    if n_silent:
        warnings.warn(f"{n_silent} bar(s) without factor returns (too few stocks traded) are booked as uncovered.", stacklevel=2)

    frame = pd.DataFrame(pnl, index=earned, columns=cols)
    if benchmark is None:
        frame = frame.drop(columns=["specific_held", "specific_not_held"])
    if portfolio_returns is not None:
        booked = portfolio_returns.astype(float).reindex(earned)
        if booked.isna().any():
            raise ValueError(f"portfolio_returns has no value on {int(booked.isna().sum())} of the {T} dates.")
        frame["trading"] = booked - frame["total"]
        frame["total"] = booked
    skill = pd.DataFrame(
        sk,
        index=earned,
        columns=["ratio", "selection", "breadth", "sizing", "risk", "selection_long", "selection_short", "hit_rate", "positions"],
    ).dropna(how="all")
    assets = pd.DataFrame(by_asset, index=names, columns=["specific", "factor", "bars", "mean_weight"])
    assets["mean_weight"] = assets["mean_weight"] / assets["bars"].where(assets["bars"] > 0.0)
    assets = assets[assets["bars"] > 0.0].sort_values("specific", ascending=False)
    labels = list(stages)
    errors = pd.DataFrame(np.column_stack([err, n_err]), index=earned, columns=["factor", *labels])
    vols = pd.DataFrame(pvol, index=earned, columns=["factor", "specific"])
    vols["total"] = np.sqrt(vols["factor"] ** 2 + vols["specific"] ** 2)
    return PerformanceAttribution(
        pnl=frame,
        factor_pnl=pd.DataFrame(f_pnl, index=earned, columns=factors),
        nested_pnl=pd.DataFrame(n_pnl, index=earned, columns=labels),
        split_error=errors,
        exposures=pd.DataFrame(expo, index=earned, columns=factors),
        factor_returns=pd.DataFrame(f_all, index=earned, columns=factors),
        predicted_vol=vols,
        skill=skill,
        assets=assets,
        ann_factor=float(getattr(model, "ann_factor", 252)),
        lags=lags,
        notes={"missing_returns": n_missing, "bars_without_factor_returns": n_silent},
    )
