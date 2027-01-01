"""
Promotion ledger: when may a forward-tested rule start trading, if its record is read every day and new
candidates keep arriving?

``TrialRegistry`` answers a question about a search that has ended: given every backtest that was run, is the
best one more than luck? A live research process never ends. A rule is put on paper, its record is looked at
every day, it is promoted on the first day the numbers convince, and meanwhile new rules are added. No
fixed-sample statistic survives that routine: checked daily, a 5% test promotes a rule without any edge with
near certainty sooner or later, and every added candidate is one more chance.

The ledger of this module follows the protocol of Benhamou, Ohana, Guez, Setrouk, Saadi and Jacquot (2026),
built on the betting tests of ``factorlab.research.anytime``:

1. **Birth.** A candidate is registered with its definition (hashed, so that any later edit is a new
   candidate), a birth date, a scale for its returns fixed from data before birth, and a share ``pi`` of a
   lifetime testing budget. The shares of all candidates ever registered sum to at most one. Abandoning a
   candidate refunds nothing; a restart is a new candidate with a new share.
2. **Evidence.** Only returns after birth count. Each net return is turned into a bounded score
   ``Y_t = clip(r_t / scale, -1, 1)`` and the evidence is the capital of a bettor who spreads one unit over a
   fixed grid of bets: ``E_t = mean_k prod_{s <= t} (1 + lambda_k Y_s)``. It starts at one, is never reset and
   never restricted to a recent window.
3. **Promotion.** The candidate is promoted on the first day ``E_t >= 1 / (alpha * pi)``; trading may start
   the session after.

Under the null "the score of candidate ``h`` never had a positive mean given the past", ``E_t`` is a
non-negative supermartingale, so by Ville's inequality the chance that it ever reaches ``1 / (alpha pi_h)`` is
at most ``alpha pi_h``. Summing over candidates, **the chance of ever promoting any rule without an edge is at
most ``alpha``**, however the candidates depend on each other, whenever they are born (a birth may react to
everything seen so far) and however often the ledger is read.

What the guarantee does not cover, and what the ledger therefore shows next to it:

* It is a statement about the *clipped* score. A rule that earns a little most days and loses several times
  ``scale`` on rare days can have a positive clipped mean and a negative mean return. ``status()`` reports the
  share of observations cut and the return the cut removed.
* It says nothing about the edge lasting after promotion. ``decay_detector`` is the mirror image for that: an
  alarm when the record is no longer consistent with a pre-declared expectation, with a guaranteed average
  time between false alarms (Shin, Ramdas and Rinaldo 2024).
* Its price is time. ``years_to_promotion``, ``promotion_odds`` and ``plan_budget`` give the arithmetic before a
  candidate is registered: with a one-day Sharpe ratio ``SR / sqrt(252)`` the evidence grows by about ``SR^2 / 2`` per year
  in log units, and the boundary is ``ln(1 / (alpha pi))``.

Functions
---------
``promotion_scale``, ``promotion_scores``   the bounded score and its scale
``grid_log_evidence``                       the evidence path on a fixed grid of bets
``PromotionLedger``                         births, budget, daily records, promotions, alarms, a file
``years_to_promotion``, ``promotion_odds``, ``plan_budget``     how long, how likely within a horizon, and how to split the budget
``decay_detector``                          the alarm after promotion
``PromotionLedger.shortlist``               a wider list with a bound on the false discovery rate

References
----------
Benhamou, E., Ohana, J.-J., Guez, B., Setrouk, E., Saadi, C. & Jacquot, T. (2026). Can We Stop the Backtest
    Yet? Anytime-Valid Promotion Tests for Adaptive Financial Research Agents. arXiv:2611.03384.
Qu, B., Chen, M. & Wang, L. (2026). Propose, Don't Judge: An Anytime-Valid Referee for LLM Agents That Mine
    Investment Factors. arXiv:2609.27051. (Uses the same Shiryaev-Roberts alarm to retire a factor, with a
    level of 1,260 sessions, and a list by false discovery rate over a fixed number of slots.)
Shin, J., Ramdas, A. & Rinaldo, A. (2024). E-detectors: a nonparametric framework for sequential change
    detection. *The New England Journal of Statistics in Data Science* 2(2), 229-260. arXiv:2203.03532.
Ville, J. (1939). *Etude critique de la notion de collectif*. Gauthier-Villars.
Wang, H., Dandapanthula, S. & Ramdas, A. (2025). Anytime-valid FDR control with the stopped e-BH procedure.
    arXiv:2502.08539.
Wang, R. & Ramdas, A. (2022). False discovery rate control with e-values. *Journal of the Royal Statistical
    Society B* 84(3), 822-852.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.research.anytime import betting_log_wealth

DEFAULT_BETS: Tuple[float, ...] = (0.025, 0.05, 0.10, 0.20, 0.35)
SCALE_FLOOR = 0.005
SCALE_QUANTILE = 0.995
_GENESIS = "0" * 64

__all__ = [
    "DEFAULT_BETS",
    "PromotionLedger",
    "decay_detector",
    "grid_log_evidence",
    "plan_budget",
    "promotion_odds",
    "promotion_scale",
    "promotion_scores",
    "years_to_promotion",
]


# --------------------------------------------------------------------------- scores and evidence


def promotion_scale(returns: Any, quantile: float = SCALE_QUANTILE, floor: float = SCALE_FLOOR) -> float:
    """
    Scale that turns a return into a bounded score: ``max(floor, quantile of |returns|)``.

    Compute it on returns from **before** the candidate's birth (a backtest, a training window): the scale has
    to be fixed before the first counted return is seen. The defaults are those of the paper, 50 basis points
    and the 99.5th percentile, for daily returns; pass a ``floor`` in the unit of your returns for other
    frequencies.
    """
    if not (0.0 < float(quantile) <= 1.0):
        raise ValueError("`quantile` must lie in (0, 1].")
    if not (math.isfinite(float(floor)) and float(floor) > 0.0):
        raise ValueError("`floor` must be a positive number.")
    r = pd.to_numeric(pd.Series(np.asarray(returns, dtype=float).ravel()), errors="coerce")
    r = r[np.isfinite(r)]
    if r.empty:
        return float(floor)
    return float(max(float(floor), float(np.quantile(np.abs(r.to_numpy()), float(quantile)))))


def promotion_scores(returns: Any, scale: float) -> pd.Series:
    """``clip(returns / scale, -1, 1)``, the bounded score the evidence is built on (missing values dropped)."""
    scale = float(scale)
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError("`scale` must be a positive number.")
    r = returns if isinstance(returns, pd.Series) else pd.Series(np.asarray(returns, dtype=float).ravel())
    r = pd.to_numeric(r, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return (r / scale).clip(-1.0, 1.0).rename("score")


def _check_bets(bets: Sequence[float], weights: Optional[Sequence[float]]) -> Tuple[np.ndarray, np.ndarray]:
    lam = np.asarray(list(bets), dtype=float).ravel()
    if lam.size == 0 or not np.all(np.isfinite(lam)) or lam.min() <= 0.0 or lam.max() >= 1.0:
        raise ValueError("`bets` must be numbers strictly between 0 and 1 (shares of the capital staked on a score of 1).")
    if weights is None:
        w = np.full(lam.size, 1.0 / lam.size)
    else:
        w = np.asarray(list(weights), dtype=float).ravel()
        if w.size != lam.size or not np.all(np.isfinite(w)) or w.min() < 0.0 or w.sum() <= 0.0:
            raise ValueError("`weights` must be non-negative, one per bet, and not all zero.")
        w = w / w.sum()
    return lam, w


def grid_log_evidence(
    scores: Any,
    bets: Sequence[float] = DEFAULT_BETS,
    weights: Optional[Sequence[float]] = None,
    null_mean: float = 0.0,
) -> pd.Series:
    """
    Log of the evidence ``E_t = sum_k w_k prod_{s <= t} (1 + lambda_k (Y_s - null_mean))`` for scores in ``[-1, 1]``.

    Each component is the capital of a constant bet, a test supermartingale under "the mean of the score
    given the past is at most ``null_mean``", and so is their weighted average. The grid and its weights must
    be fixed before the first score is seen: the average is taken over all components for ever, never the best
    one in hindsight. With the default equal weights the average is within ``ln(len(bets))`` of its best
    component, the price of not knowing the size of the edge.

    ``weights`` may put more of the stake on the bets a backtest suggests, as long as they are set at birth;
    a constant bet ``lambda`` grows fastest when ``lambda`` is near ``mean / (variance + mean^2)`` of the score.

    Returns the path in logs, indexed like the scores kept (missing values are dropped).
    """
    lam, w = _check_bets(bets, weights)
    y = scores if isinstance(scores, pd.Series) else pd.Series(np.asarray(scores, dtype=float).ravel())
    y = pd.to_numeric(y, errors="coerce").dropna()
    if y.empty:
        return pd.Series(dtype=float, name="log_evidence")
    m = float(null_mean)
    if not (-1.0 < m < 1.0):
        raise ValueError("`null_mean` must lie strictly between -1 and 1.")
    if lam.max() * (1.0 + m) >= 1.0:
        raise ValueError("A bet this large can lose the whole capital on a score of -1: lower the largest bet.")
    # a bet of lambda on the [-1, 1] scale is a bet of 2 lambda on the [0, 1] scale of `betting_log_wealth`
    paths = np.vstack([
        betting_log_wealth(y, m, np.full(len(y), 2.0 * float(k)), lower=-1.0, upper=1.0).to_numpy() for k in lam
    ])
    keep = w > 0.0
    shifted = paths[keep] + np.log(w[keep])[:, None]
    top = shifted.max(axis=0)
    out = top + np.log(np.sum(np.exp(shifted - top[None, :]), axis=0))
    return pd.Series(out, index=y.index, name="log_evidence")


# --------------------------------------------------------------------------- how long it takes


def _score_log_moments(mean: float, sd: float, scale: float, bets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and variance of ``log(1 + lambda Y)`` per observation for each bet, for normal returns cut at +/- ``scale``."""
    nodes, wts = np.polynomial.hermite_e.hermegauss(96)
    wts = wts / wts.sum()
    y = np.clip((mean + sd * nodes) / scale, -1.0, 1.0)
    logs = np.log1p(bets[:, None] * y[None, :])
    growth = logs @ wts
    return growth, np.maximum((logs ** 2) @ wts - growth ** 2, 0.0)


def _sample_log_moments(returns: Any, sharpe: float, ann_factor: float, scale: Optional[float], bets: np.ndarray):
    """The same from a sample of returns, moved to the mean that gives the annual Sharpe ratio ``sharpe``."""
    r = pd.to_numeric(pd.Series(np.asarray(returns, dtype=float).ravel()), errors="coerce")
    r = r[np.isfinite(r)].to_numpy(dtype=float)
    if r.size < 30 or not (r.std() > 0.0):
        raise ValueError("`returns` needs at least 30 values that are not all equal.")
    s = promotion_scale(r) if scale is None else float(scale)
    if not (math.isfinite(s) and s > 0.0):
        raise ValueError("`scale` must be a positive number.")
    moved = r - r.mean() + float(sharpe) / math.sqrt(float(ann_factor)) * r.std()
    logs = np.log1p(bets[:, None] * np.clip(moved / s, -1.0, 1.0)[None, :])
    return logs.mean(axis=1), logs.var(axis=1)


def _expected_log_evidence(growth: np.ndarray, n: float) -> float:
    """Log of the grid's average capital after ``n`` observations when each component grows at its expected rate."""
    path = growth * float(n)
    top = float(path.max())
    return top + math.log(float(np.mean(np.exp(path - top))))


def years_to_promotion(
    sharpe: float,
    share: float = 1.0,
    alpha: float = 0.05,
    ann_factor: int = 252,
    scale_in_sigmas: float = 3.0,
    bets: Sequence[float] = DEFAULT_BETS,
    returns: Any = None,
    scale: Optional[float] = None,
) -> float:
    """
    Expected years until a candidate with a true annual Sharpe ratio ``sharpe`` is promoted.

    The log evidence has to travel ``ln(1 / (alpha * share))``. Each bet of the grid grows at its own rate;
    the function finds when the average of the grid, each component growing at its expected rate, reaches
    the boundary. For a small edge the best rate is close to ``sharpe^2 / 2`` per year in log units, whatever
    the frequency of the record.

    The rates depend on the distribution of the score:

    * by default returns are taken as normal and the score is cut at ``scale_in_sigmas`` standard deviations
      (the 99.5th percentile of a normal return is 2.8);
    * with ``returns`` (a sample of the rule's own returns, such as its backtest) the rates are computed on
      that sample, moved to the mean that gives the Sharpe ratio asked for and scored with ``scale``
      (``promotion_scale(returns)`` when not given). The cut matters: the test is about the cut score, so a
      rule whose largest gains exceed the scale more than its largest losses do is credited with less than
      its Sharpe ratio, and the other way round.

    In simulations the figure is within about a tenth of the mean time to promotion for Sharpe ratios from
    1 to 3. The date itself is widely spread around it; ``promotion_odds`` gives the chance of a promotion
    within a horizon.

    Returns ``inf`` for a Sharpe ratio of zero or less, or when no bet of the grid grows.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("`alpha` must lie strictly between 0 and 1.")
    if not (0.0 < float(share) <= 1.0):
        raise ValueError("`share` must lie in (0, 1].")
    if not (float(scale_in_sigmas) > 0.0):
        raise ValueError("`scale_in_sigmas` must be positive.")
    if returns is None and scale is not None:
        raise ValueError("`scale` goes with `returns`; without a sample use `scale_in_sigmas`.")
    lam, _ = _check_bets(bets, None)
    sr = float(sharpe)
    if not math.isfinite(sr) or sr <= 0.0:
        return float("inf")
    if returns is None:
        growth, _ = _score_log_moments(sr / math.sqrt(float(ann_factor)), 1.0, float(scale_in_sigmas), lam)
    else:
        growth, _ = _sample_log_moments(returns, sr, float(ann_factor), scale, lam)
    best = int(np.argmax(growth))
    if growth[best] <= 0.0:
        return float("inf")
    distance = math.log(1.0 / (float(alpha) * float(share)))
    upper = (distance + math.log(lam.size)) / float(growth[best])           # the grid costs at most ln(len(bets))
    lower = distance / float(growth[best])
    if _expected_log_evidence(growth, lower) >= distance:
        n = lower
    else:
        from scipy.optimize import brentq

        n = float(brentq(lambda t: _expected_log_evidence(growth, t) - distance, lower, upper * (1.0 + 1e-9), xtol=1e-9))
    return n / float(ann_factor)


def promotion_odds(
    sharpe: float,
    years: float,
    share: float = 1.0,
    alpha: float = 0.05,
    ann_factor: int = 252,
    scale_in_sigmas: float = 3.0,
    bets: Sequence[float] = DEFAULT_BETS,
    returns: Any = None,
    scale: Optional[float] = None,
    block: int = 21,
    n_paths: int = 2000,
    random_state: int = 0,
) -> pd.Series:
    """
    The chance that a candidate with a true annual Sharpe ratio ``sharpe`` is promoted within ``years``.

    By simulation, because no formula gets the early promotions right: the paths that cross soon are the
    lucky ones, on which the larger bets of the grid pull ahead. Records of ``years`` are drawn

    * from normal returns with the score cut at ``scale_in_sigmas`` standard deviations, or
    * with ``returns``, from that sample moved to the mean that gives the Sharpe ratio asked for, in blocks
      of ``block`` consecutive observations (drawn with wrap-around, so that quiet and turbulent stretches
      stay together) and scored with ``scale`` (``promotion_scale(returns)`` when not given). Use the rule's
      backtest: on S&P 500 factor returns the chance of a promotion within nine years at a Sharpe ratio of
      one ranges from 15% to 56% across factors where the normal figure is 34%, because the cut treats
      their tails differently.

    Returns a Series: ``probability`` of a promotion within ``years``; ``q10``, ``q25``, ``median``, ``q75``
    and ``q90`` of the time to promotion in years (missing when fewer paths than that were promoted within
    ``years``); ``expected_years`` from ``years_to_promotion``; ``paths``.
    """
    if not (math.isfinite(float(years)) and float(years) > 0.0):
        raise ValueError("`years` must be positive.")
    if int(n_paths) < 1 or int(block) < 1:
        raise ValueError("`n_paths` and `block` must be at least 1.")
    expected = years_to_promotion(sharpe, share, alpha, ann_factor, scale_in_sigmas, bets, returns, scale)
    lam, _ = _check_bets(bets, None)
    n_obs = max(1, int(round(float(years) * float(ann_factor))))
    sr = float(sharpe) if math.isfinite(float(sharpe)) else 0.0
    rng = np.random.default_rng(random_state)
    if returns is not None:
        r = pd.to_numeric(pd.Series(np.asarray(returns, dtype=float).ravel()), errors="coerce")
        r = r[np.isfinite(r)].to_numpy(dtype=float)
        if r.size < 30 or not (r.std() > 0.0):
            raise ValueError("`returns` needs at least 30 values that are not all equal.")
        s = promotion_scale(r) if scale is None else float(scale)
        pool = np.clip((r - r.mean() + sr / math.sqrt(float(ann_factor)) * r.std()) / s, -1.0, 1.0)
        size = int(min(int(block), pool.size))
        n_blocks = -(-n_obs // size)
        offsets = np.arange(size)
    boundary = math.log(1.0 / (float(alpha) * float(share)))
    first = np.full(int(n_paths), -1, dtype=np.int64)
    chunk = max(1, 2_000_000 // n_obs)
    for start in range(0, int(n_paths), chunk):
        m = min(chunk, int(n_paths) - start)
        if returns is None:
            y = np.clip((sr / math.sqrt(float(ann_factor)) + rng.standard_normal((m, n_obs))) / float(scale_in_sigmas), -1.0, 1.0)
        else:
            begin = rng.integers(0, pool.size, size=(m, n_blocks))
            y = pool[(begin[:, :, None] + offsets[None, None, :]) % pool.size].reshape(m, -1)[:, :n_obs]
        acc = None
        for k in lam:
            path = np.cumsum(np.log1p(k * y), axis=1)
            acc = path if acc is None else np.logaddexp(acc, path)
        hit = acc - math.log(lam.size) >= boundary - 1e-12
        first[start:start + m] = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, -1)
    crossed = np.sort(first[first > 0]) / float(ann_factor)
    out = {"probability": crossed.size / float(n_paths)}
    for label, q in (("q10", 0.10), ("q25", 0.25), ("median", 0.50), ("q75", 0.75), ("q90", 0.90)):
        rank = int(math.ceil(q * int(n_paths)))
        out[label] = float(crossed[rank - 1]) if 1 <= rank <= crossed.size else float("nan")
    out["expected_years"] = expected
    out["paths"] = int(n_paths)
    return pd.Series(out)


def plan_budget(
    expected_sharpe: Mapping[Any, float],
    horizon_years: float,
    alpha: float = 0.05,
    reserve: float = 0.0,
    ann_factor: int = 252,
    scale_in_sigmas: float = 3.0,
    bets: Sequence[float] = DEFAULT_BETS,
) -> pd.DataFrame:
    """
    Split the testing budget over candidates so that as many as possible can be promoted within a horizon.

    A candidate with a larger share has a lower boundary and is promoted sooner; a candidate that could not
    reach its boundary within ``horizon_years`` even with the whole budget only wastes its share. For each
    candidate the function computes the smallest share with which its expected time to promotion
    (``years_to_promotion``) is within the horizon, and funds the cheapest candidates first until the budget
    (one, less ``reserve`` kept for later births) is spent: that funds the largest possible number. What is
    left is then split so that the sum of the funded candidates' expected times is as small as possible. One
    more unit of log boundary costs a candidate ``1 / growth`` years, so the split gives each candidate a
    share in proportion to ``1 / growth`` (the slower the evidence grows, the more a lower boundary is
    worth), and never less than its minimum.

    ``expected_sharpe`` is what you honestly expect of each candidate out of sample: a backtest Sharpe ratio
    after its haircut (``empirical_bayes_sharpe``, ``TrialRegistry.winner_inference``), never the raw best of
    many. The plan uses only information available before the births, so it does not touch the guarantee;
    a plan built on too high a Sharpe ratio costs time, never validity. Times are those of normal returns
    (see ``years_to_promotion``): fat-tailed strategies are promoted sooner than planned.

    Returns one row per candidate: ``expected_sharpe``, ``min_share`` (above one when the horizon is out of
    reach even with the whole budget, ``inf`` without an edge), ``share`` (zero when not funded), ``boundary``
    and expected ``years`` at the share given, and ``funded``.
    """
    if not (math.isfinite(float(horizon_years)) and float(horizon_years) > 0.0):
        raise ValueError("`horizon_years` must be positive.")
    if not (0.0 <= float(reserve) < 1.0):
        raise ValueError("`reserve` must lie in [0, 1).")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("`alpha` must lie strictly between 0 and 1.")
    lam, _ = _check_bets(bets, None)
    sr = pd.Series(dict(expected_sharpe), dtype=float)
    if sr.empty:
        raise ValueError("`expected_sharpe` is empty.")
    n_obs = float(horizon_years) * float(ann_factor)
    need, rate = {}, {}
    for name, value in sr.items():
        need[name], rate[name] = float("inf"), 0.0
        if not (math.isfinite(value) and value > 0.0):
            continue
        growth, _ = _score_log_moments(value / math.sqrt(float(ann_factor)), 1.0, float(scale_in_sigmas), lam)
        if growth.max() <= 0.0:
            continue
        reach = _expected_log_evidence(growth, n_obs)                         # ln(1 / (alpha share)) <= reach
        need[name], rate[name] = math.exp(min(700.0, -reach)) / float(alpha), float(growth.max())
    min_share = pd.Series(need, dtype=float).reindex(sr.index)
    budget = 1.0 - float(reserve)
    funded = pd.Series(False, index=sr.index)
    spent = 0.0
    for name in min_share.sort_values(kind="stable").index:
        cost = float(min_share[name])
        if not math.isfinite(cost) or spent + cost > budget + 1e-15:
            break
        funded[name] = True
        spent += cost
    share = pd.Series(0.0, index=sr.index)
    if funded.any():
        floor = min_share[funded].to_numpy(dtype=float)
        inverse = 1.0 / pd.Series(rate, dtype=float).reindex(sr.index)[funded].to_numpy(dtype=float)
        lo, hi = 0.0, budget / float(inverse.min())                          # share_h = max(floor_h, kappa / growth_h)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if float(np.maximum(floor, mid * inverse).sum()) > budget:
                hi = mid
            else:
                lo = mid
        split = np.maximum(floor, lo * inverse)
        share[funded] = split * (budget / float(split.sum())) if split.sum() > 0.0 else split
    out = pd.DataFrame({"expected_sharpe": sr, "min_share": min_share, "share": share})
    out["boundary"] = (1.0 / (float(alpha) * out["share"])).where(out["share"] > 0.0, np.inf)
    out["years"] = [
        years_to_promotion(v, p, alpha, ann_factor, scale_in_sigmas, bets) if p > 0.0 else float("inf")
        for v, p in zip(out["expected_sharpe"], out["share"])
    ]
    out["funded"] = funded
    return out


# --------------------------------------------------------------------------- after promotion: decay


def decay_detector(
    scores: Any,
    healthy_mean: float,
    alpha: float = 1.0 / 5040.0,
    bets: Sequence[float] = DEFAULT_BETS,
    kind: str = "sr",
) -> pd.DataFrame:
    """
    Alarm when a record stops being consistent with a pre-declared expectation (an e-detector).

    The state "healthy" is: the score, in ``[-1, 1]``, has a mean of at least ``healthy_mean`` given the
    past. For a bet ``lambda`` the factor ``L_t = 1 - lambda (Y_t - healthy_mean)`` is non-negative and has a
    mean of at most one while the rule is healthy. The Shiryaev-Roberts form ``M_t = L_t (M_{t-1} + 1)``
    (``kind="sr"``) and the CUSUM form ``M_t = L_t max(M_{t-1}, 1)`` (``"cusum"``), both started at zero and
    averaged over the grid of bets, raise an alarm when ``M_t >= 1 / alpha``. While the rule stays healthy,
    the average number of observations until a false alarm is then at least ``1 / alpha``, whatever the
    distribution (Shin, Ramdas and Rinaldo 2024).

    Read the promise for what it is: a *frequency* of false alarms, not a probability of ever raising one. A
    monitor that runs for ever does raise false alarms; ``alpha`` sets how often, and the default is once in
    twenty years of daily data for a rule that earns exactly its declared mean. The Shiryaev-Roberts detector
    sums the capital of a bet started on every past day, so on a rule that is only just healthy it climbs by
    about one unit per observation and its false alarms come close to the stated frequency. The CUSUM
    detector keeps only the best starting day: it is never above the other, alarms no earlier, and its false
    alarms are far rarer than stated, so that it needs a much larger ``alpha`` for the same behaviour (on
    simulated daily returns the CUSUM form at ``alpha = 1 / 20`` and the Shiryaev-Roberts form at
    ``1 / 5040`` raise false alarms and detect a decay about equally often).

    ``healthy_mean`` is declared before monitoring starts, in units of the score: the mean return per period
    the rule is expected to keep, after its haircut, divided by the scale. A rule that does better than its
    haircut pulls the detector down, which is what makes room for a haircut.

    What it can detect. Daily returns say little about a mean, so this is a tripwire for a rule that turns
    clearly bad, not a test of whether an edge has halved. After a fall from ``healthy_mean`` to a mean ``d``
    lower, the detector grows by about ``d^2 / (2 v)`` per observation in logs (``v`` the variance of the
    score), the same arithmetic as a promotion. In simulation (normal daily returns, a rule declared at an
    annual Sharpe ratio of 0.5 that earns 1.0 for five years and then changes, default settings): a rule
    that keeps earning 1.0 raises a false alarm within five years in 1% of cases and within ten years in 3%;
    a fall to a Sharpe ratio of 0 is found within three years in 19% of cases, a fall to -1 in 79% (half of
    them within two years) and a fall to -2 in 99% (half within 14 months). At ``alpha = 1 / 1260`` the
    same falls are found within three years in 84%, 100% and 100% of cases, and a rule that keeps earning
    1.0 raises a false alarm within five years in 23% of cases.

    Returns a frame with the columns ``score``, ``detector`` (the average over the grid) and ``alarm``
    (true from the first crossing on). After an alarm, start a new detector on the observations that follow.
    """
    if kind not in ("sr", "cusum"):
        raise ValueError("`kind` must be 'sr' or 'cusum'.")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("`alpha` must lie strictly between 0 and 1.")
    lam, w = _check_bets(bets, None)
    m0 = float(healthy_mean)
    if not (-1.0 < m0 < 1.0):
        raise ValueError("`healthy_mean` must lie strictly between -1 and 1 (units of the score).")
    if lam.max() * (1.0 - m0) >= 1.0:
        raise ValueError("A bet this large can lose the whole capital on a score of 1: lower the largest bet.")
    y = scores if isinstance(scores, pd.Series) else pd.Series(np.asarray(scores, dtype=float).ravel())
    y = pd.to_numeric(y, errors="coerce").dropna()
    if len(y) and (y.min() < -1.0 - 1e-12 or y.max() > 1.0 + 1e-12):
        raise ValueError("Scores must lie in [-1, 1]: use `promotion_scores` first.")
    values = y.to_numpy(dtype=float)
    state = np.zeros(lam.size)
    path = np.empty(len(values))
    for i, v in enumerate(values):
        factor = 1.0 - lam * (v - m0)
        state = factor * (state + 1.0) if kind == "sr" else factor * np.maximum(state, 1.0)
        path[i] = float(w @ state)
    alarm = np.maximum.accumulate(path >= 1.0 / float(alpha) - 1e-12) if len(path) else np.zeros(0, dtype=bool)
    return pd.DataFrame({"score": values, "detector": path, "alarm": alarm.astype(bool)}, index=y.index)


# --------------------------------------------------------------------------- false discovery rate from e-values


def _weighted_e_bh(e_values: Mapping[Any, float], weights: Mapping[Any, float], alpha: float) -> pd.Series:
    """
    The e-value procedure of Benjamini and Hochberg with a weight per hypothesis (Wang and Ramdas 2022).

    The weights are non-negative and sum to at most one. With ``k*`` the largest ``k`` such that at least
    ``k`` hypotheses have ``w_h e_h >= 1 / (alpha k)``, the ``k*`` hypotheses with the largest ``w_h e_h``
    are selected. The false discovery proportion is then at most ``alpha`` times the sum of ``w_h e_h`` over
    the true nulls, whose mean is at most one, however the e-values depend on each other. Equal weights
    ``1 / K`` give the ordinary procedure. Returns a boolean Series, true for the selected.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("`alpha` must lie strictly between 0 and 1.")
    e = pd.Series(dict(e_values), dtype=float)
    if e.empty:
        return pd.Series(dtype=bool)
    w = pd.Series(dict(weights), dtype=float).reindex(e.index)
    if w.isna().any() or (w < 0.0).any() or float(w.sum()) > 1.0 + 1e-9:
        raise ValueError("Every hypothesis needs a non-negative weight, and the weights sum to at most one.")
    if (e.dropna() < 0.0).any():
        raise ValueError("e-values are non-negative.")
    ranked = (w * e.fillna(0.0)).sort_values(ascending=False, kind="stable")
    k = np.arange(1, len(ranked) + 1, dtype=float)
    ok = np.flatnonzero(k * ranked.to_numpy() >= 1.0 / float(alpha) - 1e-12)
    selected = pd.Series(False, index=e.index)
    if ok.size:
        selected[ranked.index[: int(ok[-1]) + 1]] = True
    return selected


# --------------------------------------------------------------------------- the ledger


def _canonical(obj: Any) -> Any:
    """A JSON-ready copy with sorted keys, so that the same definition always hashes to the same value."""
    if isinstance(obj, Mapping):
        return {str(k): _canonical(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_canonical(v) for v in obj), key=repr)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(float(obj)) else repr(float(obj))
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(obj).isoformat()
    if isinstance(obj, np.ndarray):
        return [_canonical(v) for v in obj.tolist()]
    return repr(obj)


def _fingerprint(definition: Any) -> str:
    return hashlib.sha256(json.dumps(_canonical(definition), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _link(previous: str, date: str, value: float) -> str:
    return hashlib.sha256(f"{previous}|{date}|{float(value)!r}".encode()).hexdigest()


def _stamp(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts is pd.NaT:
        raise ValueError("A date is missing.")
    return ts.tz_localize(None) if ts.tzinfo is not None else ts


class PromotionLedger:
    """
    The record of every candidate rule under forward test: births, budget shares, daily returns, promotions.

    Parameters
    ----------
    alpha : the chance, over the whole life of the ledger, of ever promoting a rule whose score never had a
        positive mean. It is fixed when the ledger is created.
    path : optional JSON file. The ledger is loaded from it if it exists and saved after every change. Each
        candidate's returns are chained by a hash, and loading a file whose returns were edited fails.
    bets : the grid of bets, fixed for the life of the ledger.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> days = pd.bdate_range("2020-01-01", periods=1500)
    >>> past, live = days[:500], days[500:]
    >>> backtest = pd.Series(0.0010 + 0.01 * rng.standard_normal(500), index=past)
    >>> ledger = PromotionLedger(alpha=0.05)
    >>> _ = ledger.register("momentum_v1", {"signal": "mom_12_1", "top": 20}, birth=past[-1], share=0.25,
    ...                     pre_birth_returns=backtest)
    >>> _ = ledger.record("momentum_v1", pd.Series(0.0015 + 0.01 * rng.standard_normal(1000), index=live))
    >>> ledger.status().loc["momentum_v1", "state"]
    'promoted'

    Notes
    -----
    The guarantee is yours to keep in three places the ledger cannot see: returns must be net of the costs
    declared at birth; a return must be recorded whatever its sign, on every day the rule ran; and a rule
    that was changed must be registered again under a new name, with a new share.
    """

    def __init__(self, alpha: float = 0.05, path: Optional[Union[str, Path]] = None, bets: Sequence[float] = DEFAULT_BETS):
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError("`alpha` must lie strictly between 0 and 1.")
        lam, _ = _check_bets(bets, None)
        self.alpha = float(alpha)
        self.bets: Tuple[float, ...] = tuple(float(k) for k in lam)
        self.path = Path(path) if path is not None else None
        self._candidates: Dict[str, Dict[str, Any]] = {}
        self._events: List[Dict[str, Any]] = []
        if self.path is not None and self.path.exists():
            self._load()

    # ------------------------------------------------------------------ file

    def _load(self) -> None:
        raw = json.loads(self.path.read_text())
        if abs(float(raw["alpha"]) - self.alpha) > 1e-15 or tuple(float(k) for k in raw["bets"]) != self.bets:
            raise ValueError(
                f"The ledger in {self.path} was created with alpha={raw['alpha']} and bets={raw['bets']}; "
                "the level and the grid are fixed for the life of a ledger."
            )
        self._candidates = {str(k): dict(v) for k, v in raw["candidates"].items()}
        self._events = list(raw.get("events", []))
        for name, c in self._candidates.items():
            chain = _GENESIS
            for date, value in zip(c["dates"], c["returns"]):
                chain = _link(chain, date, value)
            if chain != c["chain"]:
                raise ValueError(f"The recorded returns of {name!r} in {self.path} do not match their hash: the file was edited.")
        if self.spent > 1.0 + 1e-12:
            raise ValueError(f"The shares in {self.path} sum to {self.spent:.6g}, above the budget of one.")

    def save(self, path: Optional[Union[str, Path]] = None) -> Optional[Path]:
        """Write the ledger as JSON (to ``path`` or to the ledger's own file); returns the file written."""
        target = Path(path) if path is not None else self.path
        if target is None:
            return None
        payload = {"alpha": self.alpha, "bets": list(self.bets), "candidates": self._candidates, "events": self._events}
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=1, sort_keys=True))
        os.replace(tmp, target)
        return target

    # ------------------------------------------------------------------ budget

    @property
    def spent(self) -> float:
        """Share of the lifetime budget debited so far (abandoned candidates included)."""
        return float(sum(float(c["share"]) for c in self._candidates.values()))

    @property
    def remaining(self) -> float:
        return max(0.0, 1.0 - self.spent)

    def __len__(self) -> int:
        return len(self._candidates)

    def __contains__(self, name: Any) -> bool:
        return str(name) in self._candidates

    # ------------------------------------------------------------------ births

    def register(
        self,
        name: str,
        definition: Any,
        birth: Any,
        share: Optional[float] = None,
        fraction_of_remaining: Optional[float] = None,
        scale: Optional[float] = None,
        pre_birth_returns: Any = None,
        healthy_mean: Optional[float] = None,
        decay_alpha: float = 1.0 / 5040.0,
        decay_kind: str = "sr",
        note: str = "",
    ) -> Dict[str, Any]:
        """
        Register a candidate: freeze its definition, fix its scale, debit its share of the budget.

        Parameters
        ----------
        name : the candidate's label, unique in the ledger for ever (an abandoned name cannot be reused).
        definition : anything that pins the rule down: a dict of signal, universe, parameters, rebalance rule
            and cost model, or ``describe_backtest(engine)``. Its hash is stored; a rule whose definition
            changes is another candidate.
        birth : the last date whose data the rule's design may have used. Only returns dated after it count.
        share : this candidate's share of the lifetime budget, or
        fraction_of_remaining : a fraction of what is left (the paper tests a quarter and a half). Exactly one
            of the two. The share may depend on anything known at birth.
        scale : the return that maps to a score of one, or
        pre_birth_returns : returns from before birth, from which ``promotion_scale`` computes it. Exactly one
            of the two; returns dated after ``birth`` are refused.
        healthy_mean : optional, for the alarm after promotion: the mean return per period the rule is
            expected to keep, after its haircut, in the unit of the returns. ``decay_alpha`` is the alarm's
            level (at most one false alarm per ``1 / decay_alpha`` observations on average) and
            ``decay_kind`` its form, ``"sr"`` or ``"cusum"`` (see ``decay_detector``). The alarm starts with
            the first return after the promotion.

        Returns the candidate's record. Raises when the budget does not cover the share.
        """
        name = str(name)
        if not name:
            raise ValueError("`name` is empty.")
        if name in self._candidates:
            raise ValueError(
                f"{name!r} is already in the ledger. A candidate is registered once; a changed or restarted rule "
                "is a new candidate with a new name and a new share."
            )
        if (share is None) == (fraction_of_remaining is None):
            raise ValueError("Give exactly one of `share` and `fraction_of_remaining`.")
        if share is None:
            f = float(fraction_of_remaining)
            if not (0.0 < f <= 1.0):
                raise ValueError("`fraction_of_remaining` must lie in (0, 1].")
            share = f * self.remaining
        share = float(share)
        if not (math.isfinite(share) and share > 0.0):
            raise ValueError("The share must be positive: nothing is left of the budget." if self.remaining <= 0.0 else "`share` must be positive.")
        if self.spent + share > 1.0 + 1e-12:
            raise ValueError(
                f"A share of {share:.6g} exceeds what is left of the budget ({self.remaining:.6g}). Shares of "
                "abandoned candidates are not refunded: that is what keeps the guarantee."
            )
        birth_ts = _stamp(birth)
        if (scale is None) == (pre_birth_returns is None):
            raise ValueError("Give exactly one of `scale` and `pre_birth_returns`.")
        if scale is None:
            pre = pre_birth_returns
            if isinstance(pre, pd.Series) and isinstance(pre.index, pd.DatetimeIndex) and len(pre):
                last = _stamp(pre.dropna().index.max()) if pre.notna().any() else None
                if last is not None and last > birth_ts:
                    raise ValueError(
                        f"`pre_birth_returns` run to {last.date()}, after the birth on {birth_ts.date()}: the scale "
                        "must be fixed from data before birth."
                    )
            scale = promotion_scale(pre)
        scale = float(scale)
        if not (math.isfinite(scale) and scale > 0.0):
            raise ValueError("`scale` must be a positive number.")
        healthy = None
        if healthy_mean is not None:
            healthy = float(healthy_mean) / scale
            if not (-1.0 < healthy < 1.0) or max(self.bets) * (1.0 - healthy) >= 1.0:
                raise ValueError("`healthy_mean` is out of range for this scale and grid of bets.")
            if not (0.0 < float(decay_alpha) < 1.0):
                raise ValueError("`decay_alpha` must lie strictly between 0 and 1.")
            if decay_kind not in ("sr", "cusum"):
                raise ValueError("`decay_kind` must be 'sr' or 'cusum'.")
        record = {
            "fingerprint": _fingerprint(definition),
            "definition": _canonical(definition),
            "birth": birth_ts.isoformat(),
            "share": share,
            "scale": scale,
            "boundary": 1.0 / (self.alpha * share),
            "healthy_score": healthy,
            "decay_alpha": float(decay_alpha) if healthy is not None else None,
            "decay_kind": str(decay_kind) if healthy is not None else None,
            "note": str(note),
            "dates": [],
            "returns": [],
            "chain": _GENESIS,
            "log_components": [0.0] * len(self.bets),
            "log_evidence": 0.0,
            "max_log_evidence": 0.0,
            "promoted_on": None,
            "abandoned_on": None,
            "detector": [0.0] * len(self.bets),
            "alarm_on": None,
            "clipped": 0,
            "clipped_return": 0.0,
        }
        twins = [k for k, c in self._candidates.items() if c["fingerprint"] == record["fingerprint"]]
        self._candidates[name] = record
        self._event(birth_ts, name, "birth", share=share, boundary=record["boundary"], scale=scale,
                    fingerprint=record["fingerprint"], same_definition_as=twins)
        self.save()
        return self.candidate(name)

    def abandon(self, name: str, date: Any, note: str = "") -> None:
        """Stop testing a candidate. Its share stays spent; to test the rule again, register it anew."""
        c = self._require(name)
        if c["abandoned_on"] is None:
            c["abandoned_on"] = _stamp(date).isoformat()
            self._event(_stamp(date), str(name), "abandoned", note=str(note))
            self.save()

    def restart_monitor(self, name: str, date: Any, healthy_mean: Optional[float] = None, note: str = "") -> None:
        """
        After an alarm that was looked into and dismissed: clear it and start the decay detector again from zero.

        The promise on false alarms (their average spacing) holds for each run of the detector. A new
        ``healthy_mean`` may be declared for the new run, in the unit of the returns.
        """
        c = self._require(name)
        if c["promoted_on"] is None or c["healthy_score"] is None:
            raise ValueError(f"{name!r} has no decay monitor running (it needs a promotion and a `healthy_mean`).")
        if healthy_mean is not None:
            healthy = float(healthy_mean) / float(c["scale"])
            if not (-1.0 < healthy < 1.0) or max(self.bets) * (1.0 - healthy) >= 1.0:
                raise ValueError("`healthy_mean` is out of range for this scale and grid of bets.")
            c["healthy_score"] = healthy
        c["detector"] = [0.0] * len(self.bets)
        c["alarm_on"] = None
        self._event(_stamp(date), str(name), "monitor restarted", healthy_score=float(c["healthy_score"]), note=str(note))
        self.save()

    # ------------------------------------------------------------------ daily records

    def record(self, name: str, returns: Any, date: Any = None) -> Dict[str, Any]:
        """
        Append net returns of a candidate and update its evidence.

        ``returns`` is a Series indexed by date, or one number with ``date``. Every date must be after the
        candidate's birth and after the last date recorded. A date already recorded is accepted only with
        the value it was recorded with (so the same history can be passed again), never with another: the
        record is append-only. Missing values are skipped.

        Returns the candidate's record after the update.
        """
        c = self._require(name)
        if c["abandoned_on"] is not None:
            raise ValueError(f"{name!r} was abandoned on {c['abandoned_on'][:10]}; register the rule anew to test it again.")
        if isinstance(returns, pd.Series):
            series = pd.to_numeric(returns, errors="coerce")
        else:
            if date is None:
                raise ValueError("Give `date` with a single return.")
            series = pd.Series([float(returns)], index=[date])
        series = series.replace([np.inf, -np.inf], np.nan).dropna()
        if series.empty:
            return self.candidate(name)
        series.index = pd.DatetimeIndex([_stamp(d) for d in series.index])
        if series.index.has_duplicates:
            raise ValueError("`returns` holds the same date twice.")
        series = series.sort_index()
        birth = pd.Timestamp(c["birth"])
        if series.index[0] <= birth:
            raise ValueError(
                f"Returns dated {series.index[0].date()} are not after the birth of {name!r} on {birth.date()}: only "
                "returns after birth count as evidence."
            )
        known = dict(zip(c["dates"], c["returns"]))
        last = pd.Timestamp(c["dates"][-1]) if c["dates"] else None
        lam = np.asarray(self.bets, dtype=float)
        comp = np.asarray(c["log_components"], dtype=float)
        det = np.asarray(c["detector"], dtype=float)
        scale = float(c["scale"])
        log_w = -math.log(len(lam))
        for ts, value in series.items():
            key = ts.isoformat()
            value = float(value)
            if key in known:
                if known[key] != value:
                    raise ValueError(
                        f"{name!r} already has a return of {known[key]!r} on {ts.date()}; got {value!r}. The record is "
                        "append-only: a corrected history is a new candidate."
                    )
                continue
            if last is not None and ts <= last:
                raise ValueError(f"{ts.date()} is before the last date recorded for {name!r} ({last.date()}).")
            raw = value / scale
            y = min(1.0, max(-1.0, raw))
            if raw != y:
                c["clipped"] = int(c["clipped"]) + 1
                c["clipped_return"] = float(c["clipped_return"]) + (value - y * scale)
            comp = comp + np.log1p(lam * y)
            top = float(comp.max())
            log_e = top + math.log(float(np.sum(np.exp(comp - top)))) + log_w
            c["dates"].append(key)
            c["returns"].append(value)
            c["chain"] = _link(c["chain"], key, value)
            c["log_evidence"] = log_e
            c["max_log_evidence"] = max(float(c["max_log_evidence"]), log_e)
            last = ts
            if c["promoted_on"] is None:
                if log_e >= math.log(float(c["boundary"])) - 1e-12:
                    c["promoted_on"] = key
                    self._event(ts, str(name), "promoted", evidence=math.exp(log_e), boundary=float(c["boundary"]),
                                observations=len(c["dates"]))
            elif c["healthy_score"] is not None and c["alarm_on"] is None:
                factor = 1.0 - lam * (y - float(c["healthy_score"]))
                det = factor * (det + 1.0) if c["decay_kind"] == "sr" else factor * np.maximum(det, 1.0)
                if float(det.mean()) >= 1.0 / float(c["decay_alpha"]) - 1e-12:
                    c["alarm_on"] = key
                    self._event(ts, str(name), "alarm", detector=float(det.mean()), level=1.0 / float(c["decay_alpha"]))
        c["log_components"] = [float(v) for v in comp]
        c["detector"] = [float(v) for v in det]
        self.save()
        return self.candidate(name)

    def record_all(self, date: Any, returns: Mapping[str, float]) -> pd.DataFrame:
        """Record one date for several candidates (missing or abandoned ones are skipped); returns ``status()``."""
        for name, value in dict(returns).items():
            if str(name) in self._candidates and self._candidates[str(name)]["abandoned_on"] is None:
                if value is not None and math.isfinite(float(value)):
                    self.record(str(name), float(value), date=date)
        return self.status()

    # ------------------------------------------------------------------ reading

    def _require(self, name: Any) -> Dict[str, Any]:
        if str(name) not in self._candidates:
            raise KeyError(f"{name!r} is not in the ledger.")
        return self._candidates[str(name)]

    def _event(self, date: pd.Timestamp, name: str, kind: str, **extra: Any) -> None:
        self._events.append({"date": date.isoformat(), "candidate": name, "event": kind, **_canonical(extra)})

    def candidate(self, name: str) -> Dict[str, Any]:
        """A copy of one candidate's record."""
        return json.loads(json.dumps(self._require(name)))

    def returns(self, name: str) -> pd.Series:
        """The returns recorded for a candidate, indexed by date."""
        c = self._require(name)
        return pd.Series(c["returns"], index=pd.DatetimeIndex(c["dates"]), dtype=float, name=str(name))

    def evidence(self, name: str) -> pd.Series:
        """The whole path of a candidate's log evidence, recomputed from its recorded returns."""
        c = self._require(name)
        return grid_log_evidence(promotion_scores(self.returns(name), float(c["scale"])), self.bets)

    def events(self) -> pd.DataFrame:
        """Births, promotions, alarms and abandonments, in the order they were written."""
        return pd.DataFrame(self._events)

    def promoted(self) -> List[str]:
        return [k for k, c in self._candidates.items() if c["promoted_on"] is not None]

    def shortlist(self, alpha: Optional[float] = None) -> pd.Series:
        """
        Candidates selected with a bound on the false discovery rate, from the evidence as it stands.

        A wider net than promotion: among the candidates listed, the expected share without an edge is at
        most ``alpha`` (the ledger's level by default), where promotion bounds the chance of a single false
        one. The procedure is the e-value form of Benjamini and Hochberg's (Wang and Ramdas 2022) with each
        candidate weighted by its share of the budget: with ``k*`` the largest ``k`` such that ``k`` candidates
        have ``share * evidence >= 1 / (alpha k)``, those ``k*`` are listed. A promoted candidate passes with
        ``k = 1``, so the list contains the promotions that still stand at this reading and adds to them
        when several candidates are strong at once.

        The shares are what keeps it valid in a ledger whose number of candidates depends on what was seen:
        with equal weights over the candidates registered so far, registering many after a loss would
        dilute the loss. It holds under any dependence between the candidates, with births that react to
        the past, and at a reading time chosen by any rule that looks only at the past, because the
        evidence of every candidate is judged given everything recorded (Wang, Dandapanthula and Ramdas
        2025). It does not hold for the union of the lists of several readings. Abandoned candidates stay
        in the count with the evidence they had.
        """
        evidence = {k: math.exp(float(c["log_evidence"])) for k, c in self._candidates.items()}
        shares = {k: float(c["share"]) for k, c in self._candidates.items()}
        return _weighted_e_bh(evidence, shares, self.alpha if alpha is None else float(alpha))

    def status(self, ann_factor: int = 252) -> pd.DataFrame:
        """
        One row per candidate.

        ``state`` is ``testing``, ``promoted``, ``alarm`` (promoted, then the decay alarm went off) or
        ``abandoned``. ``evidence`` is the capital now and ``boundary`` what it has to reach;
        ``progress`` is the log of the first over the log of the second (1 at promotion, negative while the
        record is losing). ``years_left`` extrapolates the growth rate observed so far and is ``inf`` when it
        is not positive: an estimate for planning, not part of the guarantee. ``clipped_share`` and
        ``clipped_return`` say how much the cut at the scale removed (a negative return removed means losses
        larger than the scale were counted as the scale).
        """
        rows = {}
        for name, c in self._candidates.items():
            n = len(c["dates"])
            log_e, log_b = float(c["log_evidence"]), math.log(float(c["boundary"]))
            state = "abandoned" if c["abandoned_on"] is not None and c["promoted_on"] is None else (
                "alarm" if c["alarm_on"] is not None else ("promoted" if c["promoted_on"] is not None else "testing")
            )
            rate = log_e / n if n else 0.0
            left = (log_b - log_e) / rate / float(ann_factor) if rate > 0.0 and log_e < log_b else (0.0 if log_e >= log_b else float("inf"))
            r = np.asarray(c["returns"], dtype=float)
            rows[name] = {
                "state": state,
                "birth": pd.Timestamp(c["birth"]),
                "share": float(c["share"]),
                "boundary": float(c["boundary"]),
                "observations": n,
                "evidence": math.exp(log_e),
                "max_evidence": math.exp(float(c["max_log_evidence"])),
                "progress": log_e / log_b if log_b > 0.0 else float("nan"),
                "years_left": left if state == "testing" else float("nan"),
                "promoted_on": pd.Timestamp(c["promoted_on"]) if c["promoted_on"] else pd.NaT,
                "alarm_on": pd.Timestamp(c["alarm_on"]) if c["alarm_on"] else pd.NaT,
                "mean_return": float(r.mean()) if n else float("nan"),
                "sharpe": float(r.mean() / r.std(ddof=1) * math.sqrt(ann_factor)) if n > 1 and r.std(ddof=1) > 0 else float("nan"),
                "scale": float(c["scale"]),
                "clipped_share": int(c["clipped"]) / n if n else 0.0,
                "clipped_return": float(c["clipped_return"]),
            }
        out = pd.DataFrame.from_dict(rows, orient="index")
        out.index.name = "candidate"
        return out
