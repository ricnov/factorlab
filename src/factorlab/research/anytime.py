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
from typing import Any, Dict, Optional, Tuple, Union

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
