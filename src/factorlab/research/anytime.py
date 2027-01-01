"""
Anytime-valid evidence: tests and confidence intervals that stay correct however often the record is read.

A t-statistic answers one question once: with the sample size fixed in advance, how often would chance alone
give a value this large? A live record is not read that way. It is looked at every day, and a decision (start
trading the signal, stop trusting the risk model) is taken on the first day the number looks convincing. Under
that rule a 5% test raises a false alarm far more often than 5% of the time, and with enough days it raises
one with certainty (the law of the iterated logarithm).

Testing by betting removes the problem at its root (Ville 1939; Shafer 2021; Ramdas, Grunwald, Vovk & Shafer
2023). Start with one unit of imaginary capital and, before each observation, stake a share of it on the claim
under test at odds that are fair if the null hypothesis holds. The capital after ``t`` rounds,

    K_t = prod_{i <= t} (1 + bet_i * (x_i - m)),

is then a non-negative supermartingale under the null "the mean of ``x_i`` given the past is at most ``m``", as
long as every bet is non-negative and was fixed before ``x_i`` was seen. Ville's inequality bounds the chance
that such a process **ever** reaches ``1 / alpha`` by ``alpha``. So:

* ``K_t`` is an *e-value*: evidence against the null, readable at any time, on any stopping rule;
* ``1 / max_{s <= t} K_s`` is a p-value that stays valid under daily monitoring;
* the means ``m`` whose capital has never reached ``1 / alpha`` form a *confidence sequence*: a band that
  contains the true mean at all times together with probability ``1 - alpha`` (Waudby-Smith & Ramdas 2024;
  Howard, Ramdas, McAuliffe & Sekhon 2021).

Nothing is assumed about the distribution of the observations beyond their bounds: no normality, no
independence, no constant variance. What is needed is that each observation is new information given the past
(a conditional mean), which rules out overlapping forward returns: a 21-day return observed today shares 20
days with yesterday's. Score every day's *one-day* return instead (the calendar-time portfolios of Jegadeesh &
Titman 1993 do the same for holding periods).

The price of validity at every time is sample size. For a small effect ``d`` with standard deviation ``s``
the capital grows by about ``d^2 / (2 s^2)`` per observation at best (Kelly 1956), so reaching ``1 / alpha``
takes about ``2 ln(1 / alpha) s^2 / d^2`` observations (``observations_to_decision``): 2.2 times what a
one-sided 5% test with its sample size fixed in advance needs for a power of 50%.

Functions
---------
``betting_log_wealth``      the capital path for bets you supply (the building block)
``agrapa_bets``             predictable bets that estimate the Kelly bet from the past (Waudby-Smith & Ramdas)
``mixture_log_wealth``      capital spread over a grid of constant bets (Robbins 1970; Cover 1991)
``betting_test``            one call: e-value, anytime p-value, first day the level was reached
``betting_confidence_sequence``  the band for the mean, by inverting the test on a grid
``variance_forecast_test``  is risk under-predicted? on returns standardised by yesterday's forecast
``observations_to_decision``     the arithmetic of how long a record must be

References
----------
Cover, T. M. (1991). Universal portfolios. *Mathematical Finance* 1(1), 1-29.
Howard, S. R., Ramdas, A., McAuliffe, J. & Sekhon, J. (2021). Time-uniform, nonparametric, nonasymptotic
    confidence sequences. *Annals of Statistics* 49(2), 1055-1080.
Jegadeesh, N. & Titman, S. (1993). Returns to buying winners and selling losers. *Journal of Finance* 48(1).
Kelly, J. L. (1956). A new interpretation of information rate. *Bell System Technical Journal* 35(4), 917-926.
Ramdas, A., Grunwald, P., Vovk, V. & Shafer, G. (2023). Game-theoretic statistics and safe anytime-valid
    inference. *Statistical Science* 38(4), 576-601.
Robbins, H. (1970). Statistical methods related to the law of the iterated logarithm. *Annals of Mathematical
    Statistics* 41(5), 1397-1409.
Shafer, G. (2021). Testing by betting: a strategy for statistical and scientific communication. *Journal of
    the Royal Statistical Society A* 184(2), 407-431.
Ville, J. (1939). *Etude critique de la notion de collectif*. Gauthier-Villars.
Waudby-Smith, I. & Ramdas, A. (2024). Estimating means of bounded random variables by betting. *Journal of
    the Royal Statistical Society B* 86(1), 1-27.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

__all__ = [
    "AnytimeTest",
    "betting_log_wealth",
    "agrapa_bets",
    "mixture_log_wealth",
    "betting_test",
    "betting_confidence_sequence",
    "variance_forecast_test",
    "observations_to_decision",
    "prewhiten_causal_ar1",
    "retirement_betting_test",
    "online_ebh_discoveries",
]

ALTERNATIVES = ("greater", "less", "two-sided")
ArrayLike = Union[pd.Series, np.ndarray, list, tuple]


def _clean(x: ArrayLike) -> Tuple[np.ndarray, pd.Index]:
    """Observations as a float array without missing values, and the labels they keep."""
    s = x if isinstance(x, pd.Series) else pd.Series(np.asarray(x, dtype=float).ravel())
    s = pd.to_numeric(s, errors="coerce").dropna()
    return s.to_numpy(dtype=float), s.index


def _to_unit(values: np.ndarray, lower: float, upper: float) -> np.ndarray:
    """Rescale observations from ``[lower, upper]`` to ``[0, 1]`` and refuse any that lie outside."""
    lower, upper = float(lower), float(upper)
    if not (math.isfinite(lower) and math.isfinite(upper) and upper > lower):
        raise ValueError("`lower` and `upper` must be finite with upper > lower.")
    tol = 1e-12 * max(1.0, abs(lower), abs(upper))
    if values.size and (values.min() < lower - tol or values.max() > upper + tol):
        raise ValueError(
            f"Observations must lie in [{lower}, {upper}]; found [{values.min():.6g}, {values.max():.6g}]. "
            "The guarantee rests on the bounds: clip the variable first and state the test for the clipped one."
        )
    return np.clip((values - lower) / (upper - lower), 0.0, 1.0)


def _unit_null(null_mean: float, lower: float, upper: float) -> float:
    m = (float(null_mean) - float(lower)) / (float(upper) - float(lower))
    if not (0.0 < m < 1.0):
        raise ValueError("`null_mean` must lie strictly between `lower` and `upper`.")
    return m


def _check_alternative(alternative: str) -> str:
    if alternative not in ALTERNATIVES:
        raise ValueError(f"`alternative` must be one of {ALTERNATIVES}; got {alternative!r}.")
    return alternative


def _check_fraction(max_fraction: float) -> float:
    c = float(max_fraction)
    if not (0.0 < c < 1.0):
        raise ValueError("`max_fraction` must lie strictly between 0 and 1.")
    return c


def betting_log_wealth(
    x: ArrayLike,
    null_mean: float,
    bets: ArrayLike,
    lower: float = 0.0,
    upper: float = 1.0,
) -> pd.Series:
    """
    Logarithm of the capital of a bettor who stakes ``bets`` against the null mean, one bet per observation.

    With ``u_i = (x_i - lower) / (upper - lower)`` and ``m`` the null mean on the same scale, the capital is
    ``K_t = prod_{i <= t} (1 + bets_i (u_i - m))``. A positive bet backs "the mean is above ``null_mean``", a
    negative one "below". The capital is a test supermartingale, and every guarantee of this module holds,
    only if

    * **each bet was fixed before its observation was seen** (it may depend on ``x_1 .. x_{i-1}`` and on
      anything else known by then, never on ``x_i``): this is yours to ensure, the function cannot check it;
    * bets are non-negative for the null "mean at most ``null_mean``", non-positive for "at least", and of
      either sign only for the null "mean equal to ``null_mean``";
    * no bet can lose the whole capital: ``-1 / (1 - m) < bets_i < 1 / m``, which the function enforces.

    Parameters
    ----------
    x : observations in ``[lower, upper]``; missing values are dropped together with their bets.
    null_mean : the mean under test, strictly between the bounds.
    bets : one number per observation (same length as ``x``; aligned on the index when both are Series).

    Returns
    -------
    pd.Series with the log capital after each observation (index of the observations kept).
    """
    xs = x if isinstance(x, pd.Series) else pd.Series(np.asarray(x, dtype=float).ravel())
    if isinstance(bets, pd.Series):
        bs = bets
    else:
        raw = np.asarray(bets, dtype=float).ravel()
        if raw.size != len(xs):
            raise ValueError("`bets` must have one entry per observation.")
        bs = pd.Series(raw, index=xs.index)
    if len(bs) != len(xs):
        raise ValueError("`bets` must have one entry per observation.")
    both = pd.concat([pd.to_numeric(xs, errors="coerce"), pd.to_numeric(bs.reindex(xs.index), errors="coerce")], axis=1)
    both = both.dropna()
    u = _to_unit(both.iloc[:, 0].to_numpy(dtype=float), lower, upper)
    lam = both.iloc[:, 1].to_numpy(dtype=float)
    m = _unit_null(null_mean, lower, upper)
    if lam.size and (lam.max() >= 1.0 / m or lam.min() <= -1.0 / (1.0 - m)):
        raise ValueError(
            f"Bets must lie strictly between {-1.0 / (1.0 - m):.6g} and {1.0 / m:.6g} (units of the [0, 1] scale): "
            "a larger bet can lose more than the whole capital."
        )
    return pd.Series(np.cumsum(np.log1p(lam * (u - m))), index=both.index, name="log_wealth")


def agrapa_bets(
    x: ArrayLike,
    null_mean: float,
    lower: float = 0.0,
    upper: float = 1.0,
    alternative: str = "greater",
    max_fraction: float = 0.5,
) -> pd.Series:
    """
    Predictable bets that estimate the growth-optimal (Kelly) bet from the observations already seen.

    The bet on observation ``t`` is ``(mu - m) / (s2 + (mu - m)^2)``, where ``mu`` and ``s2`` are the mean and
    variance of ``x_1 .. x_{t-1}`` on the ``[0, 1]`` scale, started at 1/2 and 1/4 (the "approximate GRAPA"
    bets of Waudby-Smith & Ramdas 2024). It is then limited so that no single observation can lose more
    than ``max_fraction`` of the capital, and to the side the ``alternative`` allows. The first bet is zero.

    Returns the bets on the ``[0, 1]`` scale, ready for ``betting_log_wealth``.
    """
    _check_alternative(alternative)
    c = _check_fraction(max_fraction)
    values, index = _clean(x)
    u = _to_unit(values, lower, upper)
    m = _unit_null(null_mean, lower, upper)
    n = u.size
    if n == 0:
        return pd.Series(dtype=float, name="bet")
    counts = np.arange(1, n + 1, dtype=float)
    # mu_hat[t] and var_hat[t] use u_1 .. u_t; the bet on observation t + 1 reads them
    mu_hat = (0.5 + np.cumsum(u)) / (counts + 1.0)
    var_hat = (0.25 + np.cumsum((u - mu_hat) ** 2)) / (counts + 1.0)
    mu_prev = np.concatenate([[0.5], mu_hat[:-1]])
    var_prev = np.concatenate([[0.25], var_hat[:-1]])
    edge = mu_prev - m
    lam = edge / (var_prev + edge ** 2)
    hi = c / m if alternative in ("greater", "two-sided") else 0.0
    lo = -c / (1.0 - m) if alternative in ("less", "two-sided") else 0.0
    lam = np.clip(lam, lo, hi)
    lam[0] = 0.0 if alternative != "two-sided" else float(np.clip((0.5 - m) / (0.25 + (0.5 - m) ** 2), lo, hi))
    return pd.Series(lam, index=index, name="bet")


def _mixture_path(u: np.ndarray, m: float, side: str, c: float, n_bets: int) -> np.ndarray:
    """Log of the average capital over ``n_bets`` constant bets on one side of ``m`` (unit scale)."""
    if u.size == 0:
        return np.zeros(0, dtype=float)
    steps = np.arange(1, int(n_bets) + 1, dtype=float) / float(n_bets)
    lam = steps * (c / m) if side == "greater" else -steps * (c / (1.0 - m))
    paths = np.cumsum(np.log1p(lam[:, None] * (u[None, :] - m)), axis=1)
    top = paths.max(axis=0)
    return top + np.log(np.mean(np.exp(paths - top[None, :]), axis=0))


def mixture_log_wealth(
    x: ArrayLike,
    null_mean: float,
    lower: float = 0.0,
    upper: float = 1.0,
    alternative: str = "greater",
    max_fraction: float = 0.5,
    n_bets: int = 32,
) -> pd.Series:
    """
    Log capital of a bettor who splits the stake evenly over ``n_bets`` constant bets and lets each run.

    Every constant bet is trivially fixed in advance, and an average of test supermartingales is one, so the
    result needs no estimate from the data. The bets that grow fastest come to dominate the average: after
    ``t`` observations the capital is within about ``0.5 ln t`` of the best constant bet in hindsight, the
    price of not knowing the size of the effect beforehand (Robbins 1970; Cover 1991). The grid runs evenly
    from zero to the largest bet that cannot lose more than ``max_fraction`` of its capital on one observation.
    ``"two-sided"`` holds half the capital on each side.
    """
    _check_alternative(alternative)
    c = _check_fraction(max_fraction)
    if int(n_bets) < 1:
        raise ValueError("`n_bets` must be at least 1.")
    values, index = _clean(x)
    u = _to_unit(values, lower, upper)
    m = _unit_null(null_mean, lower, upper)
    if alternative == "two-sided":
        up, down = _mixture_path(u, m, "greater", c, int(n_bets)), _mixture_path(u, m, "less", c, int(n_bets))
        path = np.logaddexp(up, down) - math.log(2.0)
    else:
        path = _mixture_path(u, m, alternative, c, int(n_bets))
    return pd.Series(path, index=index, name="log_wealth")


@dataclass
class AnytimeTest:
    """
    Result of ``betting_test``.

    ``log_wealth`` is the whole path, so the evidence on any earlier day can be read from it. ``e_value`` is
    the capital now, ``max_e_value`` its highest value so far, and ``p_value = min(1, 1 / max_e_value)`` is the
    p-value that stays valid when the record is checked after every observation. ``rejected`` says whether the
    capital has ever reached ``1 / alpha``, ``first_rejection`` when it first did (the label of that
    observation).
    """

    log_wealth: pd.Series
    null_mean: float
    alternative: str
    alpha: float
    method: str
    lower: float
    upper: float

    @property
    def n(self) -> int:
        return int(len(self.log_wealth))

    @property
    def e_value(self) -> float:
        return float(np.exp(self.log_wealth.iloc[-1])) if self.n else 1.0

    @property
    def max_e_value(self) -> float:
        return float(np.exp(max(float(self.log_wealth.max()), 0.0))) if self.n else 1.0

    @property
    def p_value(self) -> float:
        return float(min(1.0, 1.0 / self.max_e_value))

    @property
    def threshold(self) -> float:
        return 1.0 / float(self.alpha)

    @property
    def rejected(self) -> bool:
        return bool(self.n and float(self.log_wealth.max()) >= math.log(self.threshold) - 1e-12)

    @property
    def first_rejection(self) -> Optional[Any]:
        if not self.rejected:
            return None
        hit = np.flatnonzero(self.log_wealth.to_numpy() >= math.log(self.threshold) - 1e-12)
        return self.log_wealth.index[int(hit[0])]

    def summary(self) -> Dict[str, Any]:
        """Plain numbers for a report or a JSON file."""
        first = self.first_rejection
        return {
            "n": self.n,
            "null_mean": float(self.null_mean),
            "alternative": self.alternative,
            "alpha": float(self.alpha),
            "method": self.method,
            "e_value": self.e_value,
            "max_e_value": self.max_e_value,
            "p_value": self.p_value,
            "threshold": self.threshold,
            "rejected": self.rejected,
            "first_rejection": None if first is None else str(first),
        }


def betting_test(
    x: ArrayLike,
    null_mean: float = 0.5,
    lower: float = 0.0,
    upper: float = 1.0,
    alternative: str = "greater",
    alpha: float = 0.05,
    bets: Union[str, ArrayLike] = "mixture",
    max_fraction: float = 0.5,
    n_bets: int = 32,
) -> AnytimeTest:
    """
    Test a conditional mean by betting, with a verdict that holds at every look at the data.

    Null hypothesis, for observations ``x_t`` in ``[lower, upper]`` and their mean given the past:

    * ``alternative="greater"``: the mean is at most ``null_mean`` on every date;
    * ``alternative="less"``: at least ``null_mean``;
    * ``alternative="two-sided"``: equal to ``null_mean``.

    Under the null, the chance that the capital ever reaches ``1 / alpha`` is at most ``alpha``, whatever the
    distribution and the dependence of the observations and however the stopping day is chosen.

    Parameters
    ----------
    bets : ``"mixture"`` (default; ``mixture_log_wealth``), ``"agrapa"`` (``agrapa_bets``), or your own
        predictable bets on the ``[0, 1]`` scale (see ``betting_log_wealth`` for what they must satisfy).
    max_fraction : the largest share of the capital one observation may lose (built-in bets only).
    n_bets : size of the grid of the mixture.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> x = np.clip(0.05 + 0.15 * rng.standard_normal(750), -1.0, 1.0)   # one bounded observation a day
    >>> test = betting_test(x, null_mean=0.0, lower=-1.0, upper=1.0)
    >>> test.rejected, test.e_value > 20
    (True, True)
    """
    _check_alternative(alternative)
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("`alpha` must lie strictly between 0 and 1.")
    if isinstance(bets, str):
        if bets == "mixture":
            path = mixture_log_wealth(x, null_mean, lower, upper, alternative, max_fraction, n_bets)
        elif bets == "agrapa":
            lam = agrapa_bets(x, null_mean, lower, upper, alternative, max_fraction)
            values, index = _clean(x)
            path = betting_log_wealth(pd.Series(values, index=index), null_mean, lam, lower, upper)
        else:
            raise ValueError("`bets` must be 'mixture', 'agrapa' or an array of predictable bets.")
        method = bets
    else:
        lam_arr = np.asarray(bets, dtype=float).ravel()
        finite = lam_arr[np.isfinite(lam_arr)]
        if alternative == "greater" and finite.size and finite.min() < 0.0:
            raise ValueError("Bets must be non-negative for alternative='greater'.")
        if alternative == "less" and finite.size and finite.max() > 0.0:
            raise ValueError("Bets must be non-positive for alternative='less'.")
        path = betting_log_wealth(x, null_mean, bets, lower, upper)
        method = "custom"
    return AnytimeTest(
        log_wealth=path,
        null_mean=float(null_mean),
        alternative=alternative,
        alpha=float(alpha),
        method=method,
        lower=float(lower),
        upper=float(upper),
    )


def _first_crossing(path: np.ndarray, level: float) -> int:
    """Position of the first value at or above ``level``; the length of the path if there is none."""
    hit = np.flatnonzero(path >= level - 1e-12)
    return int(hit[0]) if hit.size else int(path.size)


def betting_confidence_sequence(
    x: ArrayLike,
    lower: float = 0.0,
    upper: float = 1.0,
    alpha: float = 0.05,
    grid: Union[int, ArrayLike] = 200,
    bets: str = "mixture",
    max_fraction: float = 0.5,
    n_bets: int = 32,
) -> pd.DataFrame:
    """
    A band for the mean that holds at all times at once, by inverting ``betting_test`` on a grid.

    For every candidate mean ``m`` of the grid, two one-sided bettors play at level ``alpha / 2``: one against
    "the mean is at most ``m``", one against "at least ``m``". A candidate leaves the band for good on the day
    one of them reaches ``2 / alpha``. The band reported after each observation is one grid step wider than
    the candidates still standing, which covers a true mean lying between two grid points. With probability
    at least ``1 - alpha`` the true mean (the average of the conditional means, when they vary) is inside
    the band on *every* date, so the band can be read daily and acted on the day it clears a value of
    interest (Waudby-Smith & Ramdas 2024).

    Parameters
    ----------
    grid : the candidate means. An integer ``n`` spreads ``n - 1`` candidates evenly between the bounds
        (steps of ``(upper - lower) / n``). An array gives the candidates themselves, for a fine grid where
        the mean is expected: the band then never reports a value inside the range of the array that it has
        not tested, and falls back to ``lower`` / ``upper`` while the outermost candidate still stands.
    bets : ``"mixture"`` or ``"agrapa"``.

    Returns
    -------
    pd.DataFrame indexed like the observations, with columns ``lower`` and ``upper`` (they only ever tighten).
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("`alpha` must lie strictly between 0 and 1.")
    if bets not in ("mixture", "agrapa"):
        raise ValueError("`bets` must be 'mixture' or 'agrapa'.")
    c = _check_fraction(max_fraction)
    values, index = _clean(x)
    u = _to_unit(values, lower, upper)
    span = float(upper) - float(lower)
    if isinstance(grid, (int, np.integer)):
        if int(grid) < 4:
            raise ValueError("`grid` must be at least 4 steps.")
        cand = np.arange(1, int(grid), dtype=float) / float(int(grid))
    else:
        cand = np.unique((np.asarray(grid, dtype=float).ravel() - float(lower)) / span)
        if cand.size < 2 or cand[0] <= 0.0 or cand[-1] >= 1.0 or not np.isfinite(cand).all():
            raise ValueError("`grid` needs at least two candidate means strictly between `lower` and `upper`.")
    n = u.size
    if n == 0:
        return pd.DataFrame({"lower": pd.Series(dtype=float), "upper": pd.Series(dtype=float)})
    level = math.log(2.0 / float(alpha))
    # Position at which each candidate is rejected as too low (cross_low) or too high (cross_high); n = never
    cross_low = np.empty(cand.size, dtype=int)
    cross_high = np.empty(cand.size, dtype=int)
    series = pd.Series(u)
    for k, m in enumerate(cand):
        m = float(m)
        if bets == "mixture":
            up = _mixture_path(u, m, "greater", c, int(n_bets))
            down = _mixture_path(u, m, "less", c, int(n_bets))
        else:
            lam_up = agrapa_bets(series, m, 0.0, 1.0, "greater", c).to_numpy()
            lam_down = agrapa_bets(series, m, 0.0, 1.0, "less", c).to_numpy()
            up = np.cumsum(np.log1p(lam_up * (u - m)))
            down = np.cumsum(np.log1p(lam_down * (u - m)))
        cross_low[k] = _first_crossing(up, level)
        cross_high[k] = _first_crossing(down, level)
    # The band stops one step outside the outermost candidate still standing on each side. Outside the grid
    # nothing was tested, so the step beyond its first or last candidate is the bound of the variable.
    edges = np.concatenate([[0.0], cand, [1.0]])  # edges[j + 1] = cand[j]
    steps = np.arange(n)[None, :]
    standing_low = cross_low[:, None] > steps  # candidate not yet rejected as too low after observation t
    standing_high = cross_high[:, None] > steps
    first_low = np.where(standing_low.any(axis=0), standing_low.argmax(axis=0), cand.size)
    last_high = np.where(standing_high.any(axis=0), cand.size - 1 - standing_high[::-1].argmax(axis=0), -1)
    lo_unit = edges[np.minimum(first_low, cand.size)]  # one step below cand[first_low]; the last candidate if none stands
    hi_unit = edges[np.maximum(last_high + 2, 1)]  # one step above cand[last_high]; the first candidate if none stands
    lo_unit = np.minimum(lo_unit, hi_unit)
    return pd.DataFrame({"lower": float(lower) + span * lo_unit, "upper": float(lower) + span * hi_unit}, index=index)


def variance_forecast_test(
    returns: ArrayLike,
    predicted_vol: ArrayLike,
    cap: float = 4.0,
    alpha: float = 0.05,
    bets: Union[str, ArrayLike] = "mixture",
    max_fraction: float = 0.5,
    n_bets: int = 32,
) -> AnytimeTest:
    """
    Is risk under-predicted? An anytime-valid test on returns standardised by the forecast made the day before.

    With ``z_t = returns_t / predicted_vol_t`` (the forecast for day ``t`` in the units of the return, fixed
    before the day), a model that does not under-predict risk has ``E[z_t^2 | past] <= 1``. The squared ratio
    is cut at ``cap^2`` to bound it, ``y_t = min(z_t^2, cap^2) / cap^2``; cutting can only lower a mean, so
    ``E[y_t | past] <= 1 / cap^2`` still holds under the null and the test stays exact for any return
    distribution, fat tails included. A rejection says that realised variance has run above the forecasts.

    This replaces reading the bias statistic against a band of ``1 +/- sqrt(2 / n)`` each day: that band is
    a 95% band for one look at a fixed ``n`` and is left by chance alone sooner or later when checked daily.

    The opposite claim (risk is *over*-predicted) has no exact version of this kind, because the cut lowers
    the mean of a calibrated fat-tailed model too.

    Returns ``AnytimeTest`` for the null mean ``1 / cap^2`` on ``y`` in ``[0, 1]``.
    """
    cap = float(cap)
    if not (cap > 1.0 and math.isfinite(cap)):
        raise ValueError("`cap` must be a finite number above 1.")
    r = returns if isinstance(returns, pd.Series) else pd.Series(np.asarray(returns, dtype=float).ravel())
    v = (
        predicted_vol
        if isinstance(predicted_vol, pd.Series)
        else pd.Series(np.asarray(predicted_vol, dtype=float).ravel(), index=r.index)
    )
    both = pd.concat([pd.to_numeric(r, errors="coerce"), pd.to_numeric(v.reindex(r.index), errors="coerce")], axis=1)
    both = both.replace([np.inf, -np.inf], np.nan).dropna()
    both = both[both.iloc[:, 1] > 0.0]
    z2 = (both.iloc[:, 0] / both.iloc[:, 1]) ** 2
    y = np.minimum(z2, cap ** 2) / cap ** 2
    return betting_test(
        y, null_mean=1.0 / cap ** 2, lower=0.0, upper=1.0, alternative="greater", alpha=alpha, bets=bets,
        max_fraction=max_fraction, n_bets=n_bets,
    )


def observations_to_decision(effect: float, sd: float, alpha: float = 0.05) -> float:
    """
    Roughly how many observations a betting test needs before its capital reaches ``1 / alpha``.

    For a mean that lies ``effect`` beyond the null, with standard deviation ``sd`` per observation, the best
    constant bet grows the log capital by about ``effect^2 / (2 sd^2)`` per observation, so the level is
    reached after about ``2 ln(1 / alpha) sd^2 / effect^2`` observations. The approximation is for small
    effects (``effect`` well under ``sd``) and ignores the cost of learning the bet (about ``0.5 ln n``).
    For comparison, a one-sided test with its sample size fixed in advance has a power of 50% after
    ``(z_alpha sd / effect)^2`` observations: 2.71 against 5.99 times ``sd^2 / effect^2`` at ``alpha = 0.05``.

    Returns ``inf`` for an effect of zero or less.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("`alpha` must lie strictly between 0 and 1.")
    effect, sd = float(effect), float(sd)
    if not (math.isfinite(effect) and math.isfinite(sd)) or effect <= 0.0 or sd <= 0.0:
        return float("inf")
    return 2.0 * math.log(1.0 / float(alpha)) * sd ** 2 / effect ** 2


def prewhiten_causal_ar1(
    x: ArrayLike,
    null_mean: float = 0.0,
    lower: float = -1.0,
    upper: float = 1.0,
    max_ar1: float = 0.7,
    min_periods: int = 20,
    shrinkage: float = 10.0,
) -> pd.DataFrame:
    """
    Strictly causal AR(1) pre-whitening for anytime-valid betting streams (Qu, Chen & Wang 2026, Sec. 4.2).

    When daily hedged portfolio returns or performance observations exhibit positive serial correlation,
    testing the conditional mean ``E[x_t | past] <= null_mean`` rejects genuine marginal nulls whose recent
    shock carries into today's conditional expectation. At step ``t``, using ONLY past observations
    ``x_0 .. x_{t-1}``, this function estimates a shrunk, capped lag-1 autocorrelation ``rho_t`` and maps
    ``x_t`` to its unit-scale innovation relative to the predictable AR(1) conditional null
    ``m_t = clip(m + rho_t * (u_{t-1} - m), eps, 1 - eps)``.

    Every quantity entering ``m_t`` and the stake cap ``phi / (1 + max(rho_t, 0))`` is ``G_{t-1}``-measurable,
    preserving exact Ville supermartingale validity for the AR(1) innovation null.

    Returns
    -------
    pd.DataFrame indexed like ``x`` (missing values dropped) with columns:
    * ``whitened``: innovation rescaled back to ``[lower, upper]`` around ``null_mean``;
    * ``unit_value``: ``u_t = (x_t - lower) / (upper - lower)`` in ``[0, 1]``;
    * ``unit_null``: predictable conditional null ``m_t`` in ``(0, 1)``;
    * ``ar1``: predictable shrunk lag-1 autocorrelation ``rho_t`` used at step ``t``;
    * ``stake_scale``: ``1 / (1 + max(rho_t, 0))``, predictable stake dampener from Qu et al. (2026).
    """
    rho_cap = float(max_ar1)
    if not (0.0 <= rho_cap < 0.98 and math.isfinite(rho_cap)):
        raise ValueError("`max_ar1` must lie in [0, 0.98).")
    min_p = int(min_periods)
    if min_p < 3:
        raise ValueError("`min_periods` must be at least 3.")
    shr = float(shrinkage)
    if not (shr >= 0.0 and math.isfinite(shr)):
        raise ValueError("`shrinkage` must be finite and >= 0.")

    values, index = _clean(x)
    u = _to_unit(values, lower, upper)
    m = _unit_null(null_mean, lower, upper)
    n = u.size
    if n == 0:
        return pd.DataFrame(columns=["whitened", "unit_value", "unit_null", "ar1", "stake_scale"], dtype=float)

    eps = 1e-4
    ar1 = np.zeros(n, dtype=float)
    unit_null = np.full(n, m, dtype=float)

    # Incremental causal estimation of lag-1 autocorrelation on u_0 .. u_{t-1}
    for t in range(min_p, n):
        past = u[:t]
        c = past - float(past.mean())
        num = float(np.dot(c[1:], c[:-1]))
        den = float(np.dot(c, c)) + shr * 0.25
        rho_t = float(np.clip(num / den, -rho_cap, rho_cap)) if den > 0.0 else 0.0
        ar1[t] = rho_t
        unit_null[t] = float(np.clip(m + rho_t * (u[t - 1] - m), eps, 1.0 - eps))

    # Map (u_t - m_t) cleanly onto [0, 1] with stationary null m so standard betting_test can read it directly:
    # When u_t >= m_t, linear map [m_t, 1] -> [m, 1]; when u_t < m_t, linear map [0, m_t] -> [0, m].
    # Note: piecewise-linear rescaling would distort conditional expectation unless slope is identical on both sides!
    # Keep exact affine slope s_t = min(m / m_t, (1 - m) / (1 - m_t)) <= 1 so u_tilde_t = m + s_t * (u_t - m_t)
    # lies strictly in [0, 1] AND satisfies E[u_tilde_t - m | G_{t-1}] = s_t * E[u_t - m_t | G_{t-1}] with exact sign!
    slope = np.minimum(m / unit_null, (1.0 - m) / (1.0 - unit_null))
    u_tilde = np.clip(m + slope * (u - unit_null), 0.0, 1.0)
    span = float(upper) - float(lower)
    whitened = float(lower) + span * u_tilde
    stake_scale = 1.0 / (1.0 + np.maximum(ar1, 0.0))
    return pd.DataFrame(
        {
            "whitened": whitened,
            "unit_value": u,
            "unit_null": unit_null,
            "ar1": ar1,
            "stake_scale": stake_scale,
        },
        index=index,
    )


def retirement_betting_test(
    x: ArrayLike,
    viability_mean: float = 0.0,
    lower: float = -1.0,
    upper: float = 1.0,
    alpha: float = 0.05,
    restart_period: int = 21,
    bet_halflife: float = 63.0,
    max_fraction: float = 0.5,
    ar1_whiten: bool = False,
    max_ar1: float = 0.7,
) -> AnytimeTest:
    """
    Anytime-valid retirement e-detector for a deployed signal whose edge may decay later
    (Qu, Chen & Wang 2026, Sec. 4.4; Ramdas, Grunwald, Vovk & Shafer 2023).

    Tests the viability null ``H_0: E[x_t | past] >= viability_mean`` against ``alternative="less"``
    (the signal's edge has fallen below the economic viability floor ``viability_mean``).

    Why a standard single-start e-process fails at retirement monitoring
    --------------------------------------------------------------------
    A signal that works well for its first three years drives a single e-process started at ``t = 0``
    deep below ``1.0`` (often ``10^-4`` or smaller), while an expanding-window aGRAPA bettor keeps a high
    historical mean for hundreds of days after the edge dies. Here:

    1. **Causal EWMA-adaptive aGRAPA bets** (half-life ``bet_halflife`` bars, strictly reading ``x_1 .. x_{t-1}``)
       adapt promptly when recent returns fall below ``viability_mean``;
    2. **Ville-exact stitched birth mixture**: every ``restart_period`` bars (cohort ``k = 0, 1, 2, ...``),
       a fresh betting cohort is born with prior reserve share ``p_k = 1 / ((k + 1) * (k + 2))``
       (``sum_{k >= 0} p_k = 1``), while the unallocated reserve ``1 / (k_last + 2)`` sits in cash.
       Total capital ``K_t = reserve_t + active_t`` starts at ``1.0``, stays strictly positive, and is
       an exact non-negative test supermartingale under ``H_0``. By Ville's inequality,
       ``P(sup_{t >= 1} K_t >= 1 / alpha) <= alpha`` holds at ALL stopping times without parametric or
       simulation calibration, while newly born cohorts start fresh without earlier boom-period losses.

    ``result.log_wealth.attrs["log_cusum"]`` also records the Page e-CUSUM path
    ``C_t = max(0, C_{t-1}) + log(1 + lam_t * (u_t - m_t))`` as a fast changepoint diagnostic.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("`alpha` must lie strictly between 0 and 1.")
    period = int(restart_period)
    if period < 1:
        raise ValueError("`restart_period` must be >= 1.")
    hl = float(bet_halflife)
    if not (hl > 0.0 and math.isfinite(hl)):
        raise ValueError("`bet_halflife` must be finite and > 0.")
    c = _check_fraction(max_fraction)

    if ar1_whiten:
        wh = prewhiten_causal_ar1(x, null_mean=viability_mean, lower=lower, upper=upper, max_ar1=max_ar1)
        values, index = wh["whitened"].to_numpy(dtype=float), wh.index
        stake_scale = wh["stake_scale"].to_numpy(dtype=float)
    else:
        values, index = _clean(x)
        stake_scale = np.ones(values.size, dtype=float)

    u = _to_unit(values, lower, upper)
    m = _unit_null(viability_mean, lower, upper)
    n = u.size
    if n == 0:
        empty = pd.Series(dtype=float, name="log_wealth")
        return AnytimeTest(empty, float(viability_mean), "less", float(alpha), "retirement_mixture", float(lower), float(upper))

    decay = 1.0 - math.exp(-math.log(2.0) / hl)
    mu_ewm = m
    var_ewm = 0.25 * min(m, 1.0 - m) + 0.01
    active = 0.0
    reserve = 1.0
    log_capital = np.empty(n, dtype=float)
    log_cusum = np.empty(n, dtype=float)
    cusum_val = 0.0

    for t in range(n):
        if t % period == 0:
            k = t // period
            p_k = 1.0 / ((k + 1.0) * (k + 2.0))
            active += p_k
            reserve = 1.0 / (k + 2.0)

        # Predictable non-positive bet backing E[u_t | past] < m
        edge = mu_ewm - m
        lo_cap = -c * stake_scale[t] / (1.0 - m)
        lam = 0.0 if t == 0 or edge >= 0.0 else float(np.clip(edge / (var_ewm + edge * edge), lo_cap, 0.0))
        mult = 1.0 + lam * (u[t] - m)
        active *= mult
        total_cap = max(reserve + active, 1e-300)
        log_capital[t] = math.log(total_cap)

        cusum_val = max(0.0, cusum_val) + math.log(max(mult, 1e-300))
        log_cusum[t] = cusum_val

        # Update causal EWMA moments AFTER placing bet on observation t
        diff_prev = u[t] - mu_ewm
        mu_ewm = (1.0 - decay) * mu_ewm + decay * u[t]
        var_ewm = max((1.0 - decay) * var_ewm + decay * diff_prev * (u[t] - mu_ewm), 1e-6)

    path = pd.Series(log_capital, index=index, name="log_wealth")
    path.attrs["log_cusum"] = pd.Series(log_cusum, index=index, name="log_cusum")
    return AnytimeTest(
        log_wealth=path,
        null_mean=float(viability_mean),
        alternative="less",
        alpha=float(alpha),
        method="retirement_mixture",
        lower=float(lower),
        upper=float(upper),
    )


def online_ebh_discoveries(
    e_values: Union[Mapping[Any, Any], pd.Series, Sequence[Any]],
    alpha: float = 0.05,
    n_slots: Optional[int] = None,
    weights: Optional[Union[Mapping[Any, float], pd.Series, Sequence[float]]] = None,
    use_max_wealth: bool = False,
) -> pd.DataFrame:
    """
    e-Benjamini-Hochberg (e-BH) false-discovery-rate control over multiple anytime-valid tests
    (Wang & Ramdas 2022; Qu, Chen & Wang 2026, Sec. 4.3).

    Controls ``FDR <= alpha`` under **arbitrary dependence** among candidate factor/strategy tests!

    * When ``use_max_wealth=False`` (default), reads each candidate's stopped/current ``e_value`` (which
      satisfies ``E[E_tau] <= 1`` at any stopping time ``tau`` by the optional stopping theorem, so e-BH
      controls FDR without any extra log penalty).
    * When ``use_max_wealth=True`` and ``AnytimeTest`` objects are passed, converts ``max_e_value`` via the
      exact Vovk-Wang calibrator ``e_cal = 0.5 * max_e_value ** 0.5`` (or uses raw ``e_value`` if larger)
      so supremum-read wealth remains a valid e-variable (`E[e_cal] <= 1`).
    * ``n_slots`` reserves a total campaign slot budget ``M >= K`` (e.g. ``n_slots=2000`` for an ongoing
      agentic search where only ``K`` candidates have arrived so far, preventing early candidates from
      spending the entire FDR budget).

    Returns
    -------
    pd.DataFrame indexed by candidate with ``e_value``, ``weight``, ``weighted_e``, ``rank``,
    ``ebh_threshold`` and ``discovered`` (bool), sorted from strongest to weakest ``weighted_e``.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("`alpha` must lie strictly between 0 and 1.")

    if isinstance(e_values, Mapping):
        names = list(e_values.keys())
        raw_items = [e_values[k] for k in names]
    elif isinstance(e_values, pd.Series):
        names = list(e_values.index)
        raw_items = list(e_values.to_list())
    else:
        raw_items = list(e_values)
        names = list(range(len(raw_items)))

    k_curr = len(raw_items)
    if k_curr == 0:
        return pd.DataFrame(columns=["e_value", "weight", "weighted_e", "rank", "ebh_threshold", "discovered"])

    m_total = int(n_slots) if n_slots is not None else k_curr
    if m_total < k_curr:
        raise ValueError(f"`n_slots` ({m_total}) cannot be smaller than the number of supplied e-values ({k_curr}).")

    vals = np.empty(k_curr, dtype=float)
    for i, item in enumerate(raw_items):
        if isinstance(item, AnytimeTest):
            if use_max_wealth:
                # Calibrated supremum e-value: P(max_t K_t >= u) <= 1/u => E[0.5 * sqrt(max_t K_t)] <= 1
                vals[i] = max(float(item.e_value), 0.5 * math.sqrt(float(item.max_e_value)))
            else:
                vals[i] = float(item.e_value)
        else:
            vals[i] = float(item)
    if not (np.isfinite(vals).all() and (vals >= 0.0).all()):
        raise ValueError("All `e_values` must be finite and non-negative.")

    if weights is None:
        w = np.ones(k_curr, dtype=float)
    elif isinstance(weights, (Mapping, pd.Series)):
        w_ser = pd.Series(weights).reindex(names)
        if w_ser.isna().any():
            raise ValueError("`weights` is missing entries for one or more candidates.")
        w = w_ser.to_numpy(dtype=float)
    else:
        w = np.asarray(list(weights), dtype=float)
        if w.size != k_curr:
            raise ValueError("`weights` must have the same length as `e_values`.")
    if not (np.isfinite(w).all() and (w >= 0.0).all()):
        raise ValueError("`weights` must be finite and non-negative.")
    # Budget constraint for weighted e-BH: sum_{i=1}^K w_i <= M (average weight <= 1 across M slots)
    if float(w.sum()) > float(m_total) + 1e-9:
        w = w * (float(m_total) / float(w.sum()))

    weighted = w * vals
    order = np.argsort(-weighted, kind="stable")
    sorted_we = weighted[order]
    ranks = np.arange(1, k_curr + 1, dtype=float)
    thresholds = float(m_total) / (float(alpha) * ranks)
    passing = np.flatnonzero(sorted_we >= thresholds - 1e-12)
    k_star = int(passing[-1] + 1) if passing.size else 0

    disc = np.zeros(k_curr, dtype=bool)
    if k_star > 0:
        disc[:k_star] = True

    idx_ordered = pd.Index([names[i] for i in order])
    out = pd.DataFrame(
        {
            "e_value": vals[order],
            "weight": w[order],
            "weighted_e": sorted_we,
            "rank": ranks.astype(int),
            "ebh_threshold": thresholds,
            "discovered": disc,
        },
        index=idx_ordered,
    )
    out.attrs.update(alpha=float(alpha), n_candidates=k_curr, n_slots=m_total, n_discoveries=k_star)
    return out

