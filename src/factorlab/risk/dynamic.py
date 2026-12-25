"""
Covariance forecasts that adapt to the market, from daily returns only.

A covariance estimated with one fixed memory is a compromise: a long memory is
accurate while the market is quiet and slow when it changes, a short memory
follows a crisis and is noisy the rest of the time. This module holds three
forecasters built on that observation, all after Johansson, Ogut, Pelger,
Schmelzer and Boyd (2023):

* :class:`IteratedEWMA`, the iterated EWMA predictor (IEWMA) that the paper
  attributes to Engle (2002): volatilities from an exponentially weighted
  average of squared returns with half-life ``H_vol``, correlations from an
  exponentially weighted average of the outer products of the returns
  standardized by those volatilities, with a longer half-life ``H_cor``, and
  the forecast ``D R D``. The Barra models also use one half-life for
  volatilities and a longer one for correlations (Menchero et al. 2011).
* :class:`CombinedIEWMA`, the paper's CM-IEWMA: several iterated EWMA
  predictors with different pairs of half-lives, combined every day with
  weights that maximise the Gaussian likelihood of the returns of the last few
  days. The weights move to the fast predictors when the market changes and
  back to the slow ones when it is quiet (``weights_`` shows them).
* :class:`FactorCovarianceOverlay`, the paper's recipe for a large universe
  (its section 8.1) on top of the library's fundamental factor model: the
  exposures and specific variances of a fitted
  :class:`~factorlab.risk.factor_model.FactorRiskModel` are kept and its
  factor covariance is replaced by one of the forecasters above run on the
  model's factor returns.

:func:`log_likelihood_regret` scores forecasters the way the paper does
(sections 4.2 and 4.3).

Every forecast is a per-bar covariance "as of" a date: it uses the returns up
to and including that date and is meant for the bars after it. The first two
classes have the ``covariance(date, assets, on_missing)`` method that
:func:`~factorlab.risk.evaluation.evaluate_risk_model` and
:func:`~factorlab.risk.evaluation.compare_risk_models` score; the overlay
also has ``factor_structure`` and can take the place of the factor model in
:class:`~factorlab.portfolio.optimization.ConstrainedMeanVarianceOptimizer`.

The iterated EWMA, exactly
--------------------------
With ``b_v = 0.5 ** (1 / H_vol)``, ``b_c = 0.5 ** (1 / H_cor)`` and ``s``
running over the rows up to ``t`` on which column ``i`` has a return::

    v_t[i]  = sum_s b_v^(t-s) x_s[i]^2 / sum_s b_v^(t-s)        variance forecast made at t
    z_t[i]  = clip(r_t[i] / sqrt(v_{t-1}[i]), -c, c)            c = 4.2
    C_t     = b_c C_{t-1} + z_t z_t'                            a missing z adds nothing
    R_t[i,j] = C_t[i,j] / sqrt(C_t[i,i] C_t[j,j])
    Cov_t   = diag(sqrt(v_t)) R_t diag(sqrt(v_t))

``v_t`` is the EWMA of the paper's equation (2.1) with its normalization, so a
short history is not biased towards zero. A return is standardized by the
volatility predicted for its own day (the forecast of the day before), as in
the paper's section 2.5. ``x_s`` is the return itself, clipped at ``c``
predicted volatilities once the column has ``min_periods`` returns. Returns
are taken to have mean zero, as in the paper: no mean is estimated or
subtracted.

Missing values and columns that start late or stop
--------------------------------------------------
* A missing return is not a return of zero. It adds nothing to the sums of its
  column and no weight to its variance; the estimates of the column keep
  their values and lose weight at the usual rate, so its next returns count
  for more. A row without any return is skipped: nothing decays, the forecast
  of the row before is repeated. Values that are not finite are missing.
* A column is covered from its ``min_periods``-th return. Before that it has
  no forecast (``on_missing`` decides between an error and leaving it out).
* A column that has had no return on more than ``max_stale`` rows in a row is
  forgotten: it is no longer covered, its sums are set to zero and it starts
  again as a new column if returns come back. Up to that point it stays
  covered with the volatility of its last return.
* The first return of a column has no predicted volatility and no
  standardized return. The standardized returns of the days that follow rest
  on a handful of returns and are large more often than later ones; the clip
  bounds what one of them can add.
* The correlation of two columns is ``C[i,j] / sqrt(C[i,i] C[j,j])``. The
  cross sum runs over the rows on which both have a standardized return, each
  own sum over the rows of that column. For columns with the same rows this
  is the paper's formula. For a column with a shorter history, or with gaps,
  it is the correlation over the common rows multiplied by about
  ``W_ij / sqrt(W_i W_j)``, the weight of the common rows over the geometric
  mean of the weights of each column's rows. A young column therefore enters
  with correlations shrunk towards zero that grow to their full size as its
  history fills the memory of the EWMA: next to a column with a long history
  the factor is ``sqrt(1 - 2 ** (-m / H_cor))`` after ``m`` standardized
  returns, which is a half after ``0.4 H_cor`` rows and nine tenths after
  ``2.4 H_cor``. In exchange the correlation matrix is positive semidefinite
  whatever the pattern of missing values, which a matrix of pairwise
  correlations is not.

Width of the panel
------------------
The forecasters are meant for a panel of modest width: factor returns, funds,
a few dozen stocks. The correlation matrix of ``n`` columns cannot be positive
definite with fewer than ``n + 1`` returns (the first return of a column has
no standardized return) and needs clearly more to be usable; the default
``min_periods`` is ``max(60, 2 n)``. ``fit`` stores one ``n x n`` matrix per
date (100 MB for 5,000 dates and 50 columns). When the correlation matrix of
the covered columns is not positive definite, ``fit`` raises an error that
says so. ``shrinkage`` is the documented way out,
``R <- (1 - shrinkage) R + shrinkage I``, with a default of none; nothing is
regularized unless it is asked for. For a wide universe use
:class:`FactorCovarianceOverlay`.

Deviations from the paper and from the authors' code
----------------------------------------------------
* The paper does not treat missing values and its code replaces them by
  zero. The rules above are this module's.
* The authors' code divides a return by a volatility that already contains
  that return. Here it is the volatility predicted the day before, as the
  paper's text has it.
* The paper winsorizes the standardized returns at 4.2 and does not say
  whether the volatility itself is estimated from the clipped return. The
  authors' code clips it, and so does this module, once the column has
  ``min_periods`` returns.
* The paper regularizes the fastest predictor of each CM-IEWMA by adding 5%
  to the diagonal of its covariance. Here nothing is added by default.
  ``shrinkage=0.05 / 1.05`` on that predictor gives the same correlation
  matrix; the paper's version also raises every variance by 5%.
* The paper starts its predictors on two years of data. Here a column is
  covered after ``min_periods`` returns, and the weights of
  :class:`CombinedIEWMA` are equal until ``lookback`` days have been scored.
* On a day on which some covered columns have no return, the likelihood of
  that day is the one of the columns that have one (see
  :class:`CombinedIEWMA`).
* The weights are found by an active-set Newton method written for this
  problem, not by a general convex solver. The tests compare it with CVXPY.
* ``constrained_groups`` of :class:`CombinedIEWMA` is not in the paper. It
  leaves one column of a group of columns that are tied by a linear
  constraint out of the likelihood that the weights are fitted to. Without
  it the weights of the factor returns of a fundamental model go to the
  fastest predictors whatever the market does (see the class).
* The paper's large-universe example takes factors from a principal component
  analysis and forecasts specific variances with a 21-day EWMA.
  :class:`FactorCovarianceOverlay` keeps the fundamental model's exposures
  and specific variances, and its ``sampling_error`` correction is not in
  the paper either (see the class).

The paper writes the likelihood in terms of the diagonal of ``L`` and of
``L' r`` (section 3.2). Stacking the predictors' diagonals and vectors
``L_k' r`` into a problem in ``K`` variables is how the authors'
implementation, https://github.com/cvxgrp/cov_pred_finance (Apache License
2.0), sets the problem up. That code was read; none of it was copied.

References
----------
Engle, R. (2002). Dynamic conditional correlation: a simple class of
    multivariate generalized autoregressive conditional heteroskedasticity
    models. Journal of Business & Economic Statistics 20(3), 339-350.
Johansson, K., Ogut, M. G., Pelger, M., Schmelzer, T. & Boyd, S. (2023). A
    simple method for predicting covariance matrices of financial returns.
    Foundations and Trends in Econometrics 12(4), 324-407. arXiv:2305.19484.
Menchero, J., Orr, D. J. & Wang, J. (2011). The Barra US Equity Model (USE4),
    Methodology Notes. MSCI.
"""
from __future__ import annotations

import copy
import warnings
from collections import deque
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.linalg import lapack

__all__ = [
    "IteratedEWMA",
    "CombinedIEWMA",
    "FactorCovarianceOverlay",
    "log_likelihood_regret",
    "PAPER_HALF_LIVES",
]

# Pairs (H_vol, H_cor), in days, of the five predictors of the paper's CM-IEWMA (table 5.4), by data set:
# 5 Fama-French factors, 25 large US stocks, 49 industry portfolios.
PAPER_HALF_LIVES: Dict[str, Tuple[Tuple[float, float], ...]] = {
    "factors": ((5.0, 10.0), (10.0, 21.0), (21.0, 63.0), (63.0, 125.0), (125.0, 250.0)),
    "stocks": ((10.0, 21.0), (21.0, 63.0), (63.0, 125.0), (125.0, 250.0), (250.0, 500.0)),
    "industries": ((21.0, 63.0), (63.0, 125.0), (125.0, 250.0), (250.0, 500.0), (500.0, 1000.0)),
}

_CLIP = 4.2              # winsorization of standardized returns, in predicted volatilities (paper, section 2.5)
_LOOKBACK = 10           # days of returns the weights are fitted to (paper, sections 3.2 and 5.2)
_MAX_STALE = 10          # rows in a row without a return after which a column is forgotten
_MIN_ROWS = 60           # smallest default of min_periods; the default is max(_MIN_ROWS, 2 * columns)
_PIVOT_TOL = 1e-10       # smallest conditional variance allowed in a correlation matrix (1 = uncorrelated column)
_NEWTON_TOL = 1e-11      # Newton decrement, in units of log-likelihood, at which the weights are final
_NEWTON_MAX_ITER = 100   # iterations of the weight solver; at the limit an SLSQP solve is tried as well
_WEIGHT_ZERO = 1e-12     # weights below this are exactly zero
_MIN_VAR_SHARE = 0.1     # share of its variance every combination of factors keeps when sampling error is removed


class _NotPositiveDefinite(ValueError):
    """A correlation matrix that has no Cholesky factor, or one with a pivot below ``_PIVOT_TOL``."""


def _decay(half_life: float) -> float:
    return float(0.5 ** (1.0 / float(half_life)))


def _check_half_life(value: Any, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be a number of bars, got {value!r}.") from None
    if not np.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be a positive number of bars, got {value!r}.")
    return out


def _check_shrinkage(value: Any, name: str = "shrinkage") -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be a number in [0, 1], got {value!r}.") from None
    if not (0.0 <= out <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {value!r}.")
    return out


def _check_date(date: Any) -> None:
    """A missing date (None, NaT, NaN) sorts after every row, so a lookup would return the last one: refuse it."""
    try:
        missing = date is None or bool(pd.isna(date))
    except (TypeError, ValueError):                           # not a scalar: left to the lookup
        missing = False
    if missing:
        raise ValueError(f"date is missing ({date!r}); pass the date the forecast is wanted for.")


def _as_of(index: pd.Index, date: Any) -> int:
    """Position of the last row of ``index`` at or before ``date``; -1 when there is none."""
    _check_date(date)
    key = pd.Timestamp(date) if isinstance(index, pd.DatetimeIndex) else date
    return int(index.searchsorted(key, side="right")) - 1


def _label(date: Any) -> str:
    return str(date.date()) if isinstance(date, pd.Timestamp) else str(date)


# ---------------------------------------------------------------------------------------------------
# K iterated EWMA estimators, one row at a time
# ---------------------------------------------------------------------------------------------------
class _IEWMAState:
    """
    The sums of ``K`` iterated EWMA estimators with different half-lives, updated one row at a time.

    Arrays carry one slice per estimator: ``S`` and ``W`` (K x n) are the weighted sums of squared
    returns and of weights behind the variances, ``C`` (K x n x n) the weighted sum of outer
    products of standardized returns. ``count`` and ``idle`` (n) are shared: the number of returns
    of each column and the rows since its last one.
    """

    def __init__(self, n: int, vol_half_lives: Sequence[float], corr_half_lives: Sequence[float],
                 clip: Optional[float], min_periods: int, max_stale: int, shrinkage: Sequence[float]):
        k = len(vol_half_lives)
        self.bv = np.asarray([_decay(h) for h in vol_half_lives], dtype=float)[:, None]
        self.bc = np.asarray([_decay(h) for h in corr_half_lives], dtype=float)[:, None, None]
        self.clip = clip
        self.min_periods = int(min_periods)
        self.max_stale = int(max_stale)
        self.shrink = np.asarray(shrinkage, dtype=float)[:, None, None]
        self.S = np.zeros((k, n))
        self.W = np.zeros((k, n))
        self.C = np.zeros((k, n, n))
        self.count = np.zeros(n, dtype=np.int64)
        self.idle = np.zeros(n, dtype=np.int64)

    def update(self, r: np.ndarray, obs: np.ndarray) -> None:
        """Take in one row: ``r`` (n) with anything where ``obs`` is False. ``obs`` must have a True."""
        self.idle = np.where(obs, 0, self.idle + 1)
        gone = (self.idle > self.max_stale) & (self.count > 0)
        if gone.any():
            self.count[gone] = 0
            self.S[:, gone], self.W[:, gone] = 0.0, 0.0
            self.C[:, gone, :], self.C[:, :, gone] = 0.0, 0.0
        r0 = np.where(obs, r, 0.0)
        sq = np.broadcast_to(r0 * r0, self.S.shape)
        ready = obs & (self.S[0] > 0.0)                       # columns with a predicted volatility for this row
        if ready.any():
            var = self.S / np.where(self.W > 0.0, self.W, 1.0)
            z = np.where(ready, r0 / np.sqrt(np.where(var > 0.0, var, 1.0)), 0.0)
            if self.clip is not None:
                np.clip(z, -self.clip, self.clip, out=z)
                mature = ready & (self.count >= self.min_periods)
                if mature.any():
                    sq = np.where(mature, np.minimum(sq, self.clip ** 2 * var), sq)
            self.C *= self.bc
            self.C += z[:, :, None] * z[:, None, :]
        else:
            self.C *= self.bc
        self.S = self.bv * self.S + sq
        self.W = self.bv * self.W + obs
        self.count += obs

    def covered(self) -> np.ndarray:
        """Columns with a forecast: ``min_periods`` returns, the last one recent, and a positive variance."""
        diag = self.C[0].diagonal()
        return (self.count >= self.min_periods) & (self.idle <= self.max_stale) & (self.S[0] > 0.0) & (diag > 0.0)

    def forecast(self, idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Correlation matrices (K x m x m) and volatilities (K x m) of the columns ``idx``."""
        sd = np.sqrt(self.S[:, idx] / self.W[:, idx])
        c = self.C[:, idx[:, None], idx[None, :]]
        scale = np.sqrt(np.diagonal(c, axis1=1, axis2=2))
        corr = c / (scale[:, :, None] * scale[:, None, :])
        if self.shrink.any():
            corr = (1.0 - self.shrink) * corr
        m = len(idx)
        corr[:, np.arange(m), np.arange(m)] = 1.0
        return corr, sd


def _reversed_cholesky(corr: np.ndarray) -> np.ndarray:
    """
    Cholesky factors ``G`` of the correlation matrices ``corr`` (K x m x m) with the order of the columns reversed.

    Raises ``_NotPositiveDefinite`` when a matrix has no factor or a pivot whose square, the variance
    of a column given the columns after it, is below ``_PIVOT_TOL``.
    """
    try:
        g = np.linalg.cholesky(corr[:, ::-1, ::-1])
    except np.linalg.LinAlgError:
        raise _NotPositiveDefinite("no Cholesky factor") from None
    pivots = np.diagonal(g, axis1=1, axis2=2)
    if not np.isfinite(pivots).all() or float(pivots.min()) ** 2 < _PIVOT_TOL:
        raise _NotPositiveDefinite("a pivot is below the tolerance")
    return g


def _precision_factors(corr: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """
    Lower-triangular ``L_k`` with ``L_k L_k' = inv(D_k R_k D_k)`` for every slice ``k``.

    With ``J`` the matrix that reverses the order of the columns and ``J R J = G G'`` (Cholesky),
    ``inv(R) = (J inv(G)' J) (J inv(G)' J)'`` and ``J inv(G)' J`` is lower triangular. One Cholesky
    factorization and one triangular inverse per matrix, and no inverse of ``R`` itself.
    """
    g = _reversed_cholesky(corr)
    out = np.empty_like(g)
    for k in range(len(g)):
        inv, info = lapack.dtrtri(g[k], lower=1)
        if info != 0:  # pragma: no cover - the pivots were checked
            raise _NotPositiveDefinite("the triangular factor is singular")
        out[k] = inv[::-1, ::-1].T / sd[k][:, None]
    return out


def _combine(weights: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """Covariance ``inv(L L')`` of the weighted sum ``L`` of the precision factors (paper, eq. 3.1 and 3.2)."""
    low = np.tensordot(weights, factors, axes=1)
    inv, info = lapack.dtrtri(low, lower=1)
    if info != 0:  # pragma: no cover - a sum of triangular factors with positive diagonals
        raise _NotPositiveDefinite("the combined factor is singular")
    cov = inv.T @ inv
    return 0.5 * (cov + cov.T)


# ---------------------------------------------------------------------------------------------------
# Weights of the combination
# ---------------------------------------------------------------------------------------------------
def _objective(a: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    return float(-np.log(a @ w).sum() + 0.5 * w @ p @ w)


def _likelihood_weights_slsqp(a: np.ndarray, p: np.ndarray, start: np.ndarray) -> np.ndarray:
    """The weight problem of :func:`_likelihood_weights` by SciPy's SLSQP: the fallback, and a check in the tests."""
    k = a.shape[1]

    def fun(w: np.ndarray) -> Tuple[float, np.ndarray]:
        u = np.maximum(a @ w, 1e-300)
        return float(-np.log(u).sum() + 0.5 * w @ p @ w), p @ w - a.T @ (1.0 / u)

    res = optimize.minimize(
        fun, start, jac=True, method="SLSQP", bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(k)}],
        options={"maxiter": 500, "ftol": 1e-14},
    )
    w = np.clip(np.asarray(res.x, dtype=float), 0.0, None)
    if not np.isfinite(w).all() or w.sum() <= 0.0:
        return start
    return w / w.sum()


def _drop_dust(w: np.ndarray) -> np.ndarray:
    """Weights at or below ``_WEIGHT_ZERO`` set to exactly zero, the rest rescaled to sum to one."""
    out = np.where(w > _WEIGHT_ZERO, w, 0.0)
    total = float(out.sum())
    return out / total if total > 0.0 else w


def _likelihood_weights(a: np.ndarray, p: np.ndarray, start: Optional[np.ndarray] = None) -> Tuple[np.ndarray, bool]:
    """
    Weights ``w >= 0``, ``sum(w) = 1`` that maximise ``sum(log(a w)) - 0.5 w' p w``.

    This is the paper's problem (3.3) after the Cholesky factors have been reduced to their
    diagonals and to the vectors ``L' r``: ``a`` (rows x K, positive) stacks the diagonals of the
    ``K`` predictors' factors over the days of the lookback and ``p`` (K x K) is the sum over those
    days of ``B' B``, with ``B`` the matrix whose columns are the predictors' ``L' r``.

    The problem is convex with ``K`` variables. It is solved by Newton's method on the face of the
    simplex spanned by the weights that are not zero. A step that would make a weight negative
    stops there and the weight leaves the face. When the face is solved (Newton decrement below
    ``_NEWTON_TOL``), a weight at zero whose multiplier says that the likelihood would gain more
    than that tolerance from it comes back, until none does (the Karush-Kuhn-Tucker conditions).
    The gain is measured along the direction in which the weights in use make room for the new one
    (the curvature is the Schur complement of the face's system bordered by the candidate): a
    predictor that is nearly a mixture of two in use, such as the half-life between theirs, enters
    at almost no cost in curvature, and its own curvature alone would understate the gain by orders
    of magnitude. Started from the weights of the day before, a few steps are enough.

    Returns
    -------
    (np.ndarray, bool)
        The weights, and False when the iteration limit was reached.
    """
    k = a.shape[1]
    if k == 1:
        return np.ones(1), True
    w = np.full(k, 1.0 / k) if start is None else np.clip(np.asarray(start, dtype=float), 0.0, None)
    if not np.isfinite(w).all() or w.sum() <= 0.0:
        w = np.full(k, 1.0 / k)
    w = _drop_dust(w)
    free = w > 0.0
    stuck = np.zeros(k, dtype=bool)                           # released, and pushed straight back to zero
    value = _objective(a, p, w)
    for _ in range(_NEWTON_MAX_ITER):
        q = 1.0 / (a @ w)
        grad = p @ w - a.T @ q
        aq = a * q[:, None]
        hess = p + aq.T @ aq
        idx = np.flatnonzero(free)
        m = len(idx)
        kkt = np.zeros((m + 1, m + 1))
        kkt[:m, :m] = hess[np.ix_(idx, idx)]
        kkt[np.arange(m), np.arange(m)] += 1e-13 * (1.0 + np.trace(kkt[:m, :m]) / m)   # two identical predictors
        kkt[:m, m] = 1.0
        kkt[m, :m] = 1.0
        rhs = np.append(-grad[idx], 0.0)
        try:
            sol = np.linalg.solve(kkt, rhs)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(kkt, rhs, rcond=None)[0]
        step = np.zeros(k)
        step[idx] = sol[:m]
        nu = float(sol[m])
        decrement = float(-grad @ step)
        if not np.isfinite(decrement):
            return w, False
        if decrement > _NEWTON_TOL:
            shrinking = step < 0.0
            limit = float(np.min(-w[shrinking] / step[shrinking])) if shrinking.any() else np.inf
            length = min(1.0, limit)
            accepted = False
            trial, trial_value = w, value
            while length > 1e-14:
                trial = np.maximum(w + length * step, 0.0)
                trial_value = _objective(a, p, trial)
                if trial_value <= value - 1e-4 * length * decrement:
                    accepted = True
                    break
                length *= 0.5
            if accepted:
                w, value = trial, trial_value
                stuck[:] = False                              # the face moved: a weight sent back may now belong
                blocked = idx[w[idx] <= _WEIGHT_ZERO]
                if len(blocked):                              # these weights reached zero and leave the face
                    w[blocked] = 0.0
                    free[blocked] = False
                    w = w / w.sum()
                    value = _objective(a, p, w)
                continue
            blocked = idx[(w[idx] <= _WEIGHT_ZERO) & (step[idx] < 0.0)]
            if len(blocked):                                  # a weight at zero that the step would make negative
                w[blocked] = 0.0
                free[blocked] = False
                stuck[blocked] = True
                continue
            # no lower value within rounding: the face is solved
        elif (w + step >= 0.0).all():
            w = w + step                                      # the last Newton step, for free
            value = _objective(a, p, w)
        # On a solved face the gradient is -nu on every weight in use. A weight at zero with a gradient
        # below -nu would raise the likelihood, by about mult^2 / (2 * curvature), where the curvature is
        # taken along the direction in which the weights in use give way to it at a constant sum.
        mult = grad + hess @ step + nu
        candidates = np.flatnonzero(~free & ~stuck & (mult < 0.0))
        if not len(candidates):
            return _drop_dust(w), True
        border = np.vstack([hess[np.ix_(idx, candidates)], np.ones((1, len(candidates)))])
        try:
            solved = np.linalg.solve(kkt, border)
        except np.linalg.LinAlgError:
            solved = np.linalg.lstsq(kkt, border, rcond=None)[0]
        own = np.diagonal(hess)[candidates]
        curvature = np.maximum(own - np.einsum("ij,ij->j", border, solved), 1e-13 * (1.0 + own))
        gain = mult[candidates] ** 2 / (2.0 * curvature)
        best = int(np.argmax(gain))
        if gain[best] <= _NEWTON_TOL:
            return _drop_dust(w), True
        free[candidates[best]] = True
    return _drop_dust(w), False


# ---------------------------------------------------------------------------------------------------
# The forecasters
# ---------------------------------------------------------------------------------------------------
class _ReturnsCovariance:
    """What :class:`IteratedEWMA` and :class:`CombinedIEWMA` share: the input checks and the lookups."""

    _fitted = False

    def _configure(self, min_periods: Optional[int], clip: Optional[float], max_stale: int) -> None:
        if min_periods is not None:
            if isinstance(min_periods, bool) or int(min_periods) != min_periods or int(min_periods) < 2:
                raise ValueError(f"min_periods must be an integer >= 2 (or None), got {min_periods!r}.")
            min_periods = int(min_periods)
        if clip is not None:
            if isinstance(clip, bool) or not np.isfinite(float(clip)) or float(clip) <= 0.0:
                raise ValueError(f"clip must be a positive number of volatilities (or None for no clip), got {clip!r}.")
            clip = float(clip)
        if isinstance(max_stale, bool) or int(max_stale) != max_stale or int(max_stale) < 0:
            raise ValueError(f"max_stale must be an integer >= 0, got {max_stale!r}.")
        self.min_periods = min_periods
        self.clip = clip
        self.max_stale = int(max_stale)

    def _prepare(self, returns: Any) -> np.ndarray:
        if not isinstance(returns, pd.DataFrame) or isinstance(returns.index, pd.MultiIndex):
            raise TypeError("returns must be a wide DataFrame (dates x columns).")
        if returns.shape[0] == 0 or returns.shape[1] == 0:
            raise ValueError(f"returns is empty: shape {returns.shape}.")
        if not returns.columns.is_unique:
            repeated = [str(c) for c in returns.columns[returns.columns.duplicated()].unique()[:5]]
            raise ValueError(f"returns has repeated column names: {repeated}.")
        if not returns.index.is_unique:
            repeated = [_label(d) for d in returns.index[returns.index.duplicated()].unique()[:5]]
            raise ValueError(f"returns has repeated dates: {repeated}.")
        ordered = returns.sort_index()
        try:
            values = ordered.to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError):
            raise TypeError("returns must hold numbers only.") from None
        self.dates_ = ordered.index
        self.assets_ = ordered.columns
        self.min_periods_ = self.min_periods if self.min_periods is not None else max(_MIN_ROWS, 2 * values.shape[1])
        return values

    def _not_positive_definite(self, date: Any, n_columns: int, rows: int) -> ValueError:
        return ValueError(
            f"{type(self).__name__}: the correlation matrix of the {n_columns} covered columns is not positive "
            f"definite on {_label(date)} (the column with the fewest returns has {rows}). A correlation matrix "
            f"needs more rows than columns and columns that are not combinations of each other. Raise min_periods "
            f"(now {self.min_periods_}), set shrinkage > 0 to shrink the correlations towards the identity, or, "
            "for a wide universe, forecast the factor covariance of a factor model instead (FactorCovarianceOverlay)."
        )

    def _store(self, cov: np.ndarray) -> None:
        self._cov = cov
        with np.errstate(invalid="ignore"):
            vol = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
        self.volatility_ = pd.DataFrame(vol, index=self.dates_, columns=self.assets_)
        self._fitted = True

    def _check(self) -> None:
        if not self._fitted:
            raise RuntimeError(f"{type(self).__name__} has no returns yet: pass them to the constructor or to fit().")

    def first_date(self) -> Any:
        """First date with a covariance forecast."""
        self._check()
        has = np.flatnonzero(self.volatility_.notna().any(axis=1).to_numpy())
        if len(has) == 0:
            raise ValueError(f"No column reaches {self.min_periods_} returns (min_periods); no covariance is available.")
        return self.dates_[int(has[0])]

    def covariance(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        """
        Covariance per bar forecast with the returns up to and including ``date``.

        Parameters
        ----------
        date : date-like
            The forecast of the last row at or before ``date`` is returned.
        assets : sequence, optional
            Columns wanted, in this order. Default: every column covered on that date.
        on_missing : {"raise", "drop"}
            What to do with columns that are not covered on that date (unknown, fewer than
            ``min_periods`` returns, or forgotten): a ``KeyError``, or leave them out.

        Returns
        -------
        pd.DataFrame
            Columns x columns. Empty when ``on_missing="drop"`` and none of ``assets`` is covered.

        Raises
        ------
        ValueError
            When ``date`` is before the first row or no column is covered yet.
        """
        self._check()
        if on_missing not in {"raise", "drop"}:
            raise ValueError(f"on_missing must be 'raise' or 'drop', got {on_missing!r}.")
        t = _as_of(self.dates_, date)
        if t < 0:
            raise ValueError(f"{date} is before the first row of the returns ({_label(self.dates_[0])}).")
        full = self._cov[t]
        covered = np.isfinite(full.diagonal())
        if not covered.any():
            raise ValueError(
                f"No covariance forecast on {_label(self.dates_[t])}: no column has {self.min_periods_} returns "
                "(min_periods) with a recent one."
            )
        if assets is None:
            pos = np.flatnonzero(covered)
            names = self.assets_[pos]
        else:
            names = pd.Index(assets)
            pos = self.assets_.get_indexer(names)
            ok = pos >= 0
            ok[ok] = covered[pos[ok]]
            if not ok.all():
                if on_missing == "raise":
                    bad = [str(a) for a in names[~ok][:8]]
                    raise KeyError(
                        f"{int((~ok).sum())} column(s) have no forecast on {_label(self.dates_[t])} (unknown, fewer than "
                        f"{self.min_periods_} returns, or without a recent return): {bad}. Pass on_missing='drop' to leave them out."
                    )
                names, pos = names[ok], pos[ok]
        return pd.DataFrame(full[np.ix_(pos, pos)], index=names, columns=names)


class IteratedEWMA(_ReturnsCovariance):
    """
    Iterated EWMA covariance forecast: EWMA volatilities, then EWMA correlations of the standardized returns.

    The predictor of Engle (2002) as described by Johansson et al. (2023, section 2.5); the module
    docstring gives the formulas and the treatment of missing values.

    Parameters
    ----------
    returns : pd.DataFrame, optional
        Wide returns (dates x columns), NaN where a column has no return. When given, the
        forecaster is fitted at once; otherwise call :meth:`fit`.
    vol_half_life, corr_half_life : float
        Half-lives, in bars, of the volatilities and of the correlations. The paper uses 21/63 for
        5 factors, 63/125 (the default) for 25 stocks and 125/250 for 49 industry portfolios, and
        advises a shorter half-life for volatilities than for correlations.
    min_periods : int, optional
        Returns a column needs before it is covered. Default ``max(60, 2 * number of columns)``.
    clip : float, optional
        Standardized returns are clipped at ``+/- clip`` before they enter the correlations, and the
        return that updates a volatility is clipped at ``clip`` predicted volatilities once the
        column has ``min_periods`` returns. 4.2 is the paper's rule of thumb; ``None`` turns it off.
    shrinkage : float
        Weight of the identity in the correlation matrix, ``R <- (1 - shrinkage) R + shrinkage I``.
        Default 0: nothing is changed, and a correlation matrix that is not positive definite is an
        error.
    max_stale : int
        A column without a return on more than this many rows in a row is forgotten.

    Attributes
    ----------
    dates_, assets_ : pd.Index
        Rows and columns of the returns.
    min_periods_ : int
        The value of ``min_periods`` in use.
    volatility_ : pd.DataFrame
        Volatility per bar forecast at each date (dates x columns), NaN where a column is not covered.

    Notes
    -----
    The forecast of a date uses that row and the rows before it only. ``fit`` is one pass over the
    rows and stores one matrix per date.
    """

    def __init__(self, returns: Optional[pd.DataFrame] = None, vol_half_life: float = 63.0, corr_half_life: float = 125.0,
                 min_periods: Optional[int] = None, clip: Optional[float] = _CLIP, shrinkage: float = 0.0,
                 max_stale: int = _MAX_STALE):
        self.vol_half_life = _check_half_life(vol_half_life, "vol_half_life")
        self.corr_half_life = _check_half_life(corr_half_life, "corr_half_life")
        self.shrinkage = _check_shrinkage(shrinkage)
        self._configure(min_periods, clip, max_stale)
        if returns is not None:
            self.fit(returns)

    def fit(self, returns: pd.DataFrame) -> "IteratedEWMA":
        """Compute the forecast of every date of ``returns`` (wide, dates x columns). Returns ``self``."""
        values = self._prepare(returns)
        n_rows, n = values.shape
        state = _IEWMAState(n, [self.vol_half_life], [self.corr_half_life], self.clip, self.min_periods_, self.max_stale,
                            [self.shrinkage])
        cov = np.full((n_rows, n, n), np.nan)
        finite = np.isfinite(values)
        last: Optional[np.ndarray] = None
        for t in range(n_rows):
            obs = finite[t]
            if obs.any():
                state.update(values[t], obs)
                idx = np.flatnonzero(state.covered())
                last = None
                if len(idx):
                    corr, sd = state.forecast(idx)
                    try:
                        _reversed_cholesky(corr)
                    except _NotPositiveDefinite:
                        raise self._not_positive_definite(self.dates_[t], len(idx), int(state.count[idx].min())) from None
                    last = np.full((n, n), np.nan)
                    last[np.ix_(idx, idx)] = corr[0] * (sd[0][:, None] * sd[0][None, :])
            if last is not None:
                cov[t] = last
        self._store(cov)
        return self


def _parse_half_lives(half_lives: Any) -> Tuple[Tuple[float, float], ...]:
    if isinstance(half_lives, str):
        if half_lives not in PAPER_HALF_LIVES:
            raise ValueError(
                f"half_lives must be one of {sorted(PAPER_HALF_LIVES)} or a list of (H_vol, H_cor) pairs, got {half_lives!r}."
            )
        return PAPER_HALF_LIVES[half_lives]
    try:
        pairs = [tuple(pair) for pair in half_lives]
    except TypeError:
        raise TypeError(f"half_lives must be a name or a list of (H_vol, H_cor) pairs, got {half_lives!r}.") from None
    if len(pairs) == 0 or any(len(pair) != 2 for pair in pairs):
        raise ValueError(f"half_lives must be a non-empty list of (H_vol, H_cor) pairs, got {half_lives!r}.")
    out = tuple((_check_half_life(hv, "half_lives: H_vol"), _check_half_life(hc, "half_lives: H_cor")) for hv, hc in pairs)
    if len(set(out)) != len(out):
        raise ValueError(f"half_lives holds the same pair twice: {list(out)}.")
    return out


class CombinedIEWMA(_ReturnsCovariance):
    """
    Combined multiple iterated EWMAs (CM-IEWMA): several :class:`IteratedEWMA` predictors, weighted by recent likelihood.

    Each of the ``K`` predictors gives a covariance ``S_k`` every day. With ``L_k`` the lower
    Cholesky factor of its inverse, ``inv(S_k) = L_k L_k'``, the combined forecast is

        Cov = inv(L L'),      L = sum_k w_k L_k,      w >= 0,  sum(w) = 1

    (Johansson et al. 2023, section 3). The weights of a date maximise the Gaussian log-likelihood
    of the returns of the last ``lookback`` days, each day scored with the predictors made the day
    before:

        sum over days j of  [ sum_i log(sum_k w_k d_kj[i]) - 0.5 || sum_k w_k a_kj ||^2 ]

    with ``d_kj`` the diagonal of ``L_k`` of the day before ``j`` and ``a_kj = L_k' r_j``. The
    problem is concave in the ``K`` weights and is solved to a tolerance of 1e-11 in the
    log-likelihood (see ``_likelihood_weights``). Combining Cholesky factors of the precision
    keeps the forecast positive definite and the problem convex. A Cholesky factor depends on
    the order of the columns, so the combined forecast does too once more than one weight is
    positive (this module's remark, not the paper's; the size of the effect was not measured).

    Parameters
    ----------
    returns : pd.DataFrame, optional
        Wide returns (dates x columns), NaN where a column has no return. When given, the
        forecaster is fitted at once; otherwise call :meth:`fit`.
    half_lives : str or sequence of (H_vol, H_cor)
        The predictors. A name takes the five pairs of the paper's table 5.4 for daily data:
        ``"factors"`` 5/10, 10/21, 21/63, 63/125, 125/250 (5 Fama-French factors); ``"stocks"``
        10/21, 21/63, 63/125, 125/250, 250/500 (25 large stocks; the default); ``"industries"``
        21/63, 63/125, 125/250, 250/500, 500/1000 (49 industry portfolios). The paper uses shorter
        half-lives for fewer columns. They are also in ``PAPER_HALF_LIVES``.
    lookback : int
        Days of returns the weights are fitted to. 10 is the paper's value; it reports that the
        result is not sensitive to it for up to a few hundred columns.
    min_periods, clip, max_stale
        As in :class:`IteratedEWMA`.
    shrinkage : float or sequence of float
        Weight of the identity in the correlation matrix of every predictor, or one value per
        predictor. Default 0. The paper adds 5% to the diagonal of the covariance of its fastest
        predictor; ``shrinkage=[0.05 / 1.05, 0, 0, 0, 0]`` gives that predictor the same
        correlation matrix (the paper's version also raises its variances by 5%).
    constrained_groups : sequence of sequences of column names, optional
        Groups of columns whose returns satisfy a linear constraint on every date, such as the
        industry factor returns of a fundamental factor model with a market factor (their
        capitalization-weighted sum is zero). One column of each group, the first that can be
        scored that day, is left out of the likelihood the weights are fitted to. The forecast
        still covers every column. Default: no groups. See the notes.

    Attributes
    ----------
    weights_ : pd.DataFrame
        Weight of each predictor at each date (dates x predictors, columns named ``"H_vol/H_cor"``),
        NaN on dates without a forecast.
    half_lives_ : tuple of (float, float)
        The pairs in use.
    dates_, assets_, min_periods_, volatility_
        As in :class:`IteratedEWMA`.
    solver_fallbacks_ : int
        Days on which the Newton solver stopped at its iteration limit; the better of its last
        iterate and of a solve by SciPy's SLSQP was used there, and ``fit`` warns.

    Notes
    -----
    * Until ``lookback`` days have been scored the weights are equal (this module's choice; the
      paper starts after two years of data and does not need one).
    * A day is scored on the columns that were covered the day before and have a return that day.
      When that is not all covered columns, the Cholesky factors are those of the predictors'
      covariance of these columns. The window holds the last ``lookback`` days that could be
      scored, which are the last ``lookback`` rows unless rows have no return at all.
    * With one pair the forecast is that of :class:`IteratedEWMA`.
    * No look-ahead: the weights of a date use returns up to that date, each scored with a
      forecast made before it.
    * Cost of ``fit``: per date, ``K`` Cholesky factorizations of the size of the panel and a
      problem in ``K`` variables. The paper's remark that fast predictors need regularizing
      applies: a predictor whose ``H_cor`` is short for the number of columns is poorly
      conditioned and can be regularized with ``shrinkage``.
    * ``constrained_groups``. When a combination of the columns has a return of exactly zero
      every day, the covariance has a direction without variance, and the likelihood rewards
      the predictor that predicts the least variance there. In a factor model the combination
      is the capitalization weights of the industries, which move slowly, so the predictor
      with the shortest memory follows the direction best and takes the weight whatever the
      market does. Leaving one column of the group out removes the direction from the
      likelihood. Measured on one simulated factor model with a constant covariance (900 days,
      10 factors of which 6 industries, predictors ``"industries"``): the 21/63 predictor
      predicted half as much variance along the next day's constraint as the 500/1000 one,
      and 93% of the weight went to the two fastest predictors with all columns scored,
      against about half on the slowest with one industry left out. Which column is left out
      follows the order of the columns.
    """

    def __init__(self, returns: Optional[pd.DataFrame] = None,
                 half_lives: Union[str, Sequence[Tuple[float, float]]] = "stocks", lookback: int = _LOOKBACK,
                 min_periods: Optional[int] = None, clip: Optional[float] = _CLIP,
                 shrinkage: Union[float, Sequence[float]] = 0.0, max_stale: int = _MAX_STALE,
                 constrained_groups: Optional[Sequence[Sequence[Any]]] = None):
        self.half_lives = half_lives
        self.half_lives_ = _parse_half_lives(half_lives)
        if isinstance(lookback, bool) or int(lookback) != lookback or int(lookback) < 1:
            raise ValueError(f"lookback must be an integer >= 1, got {lookback!r}.")
        self.lookback = int(lookback)
        k = len(self.half_lives_)
        if np.ndim(shrinkage) == 0:
            self._shrink = [_check_shrinkage(shrinkage)] * k
        else:
            values = list(shrinkage)
            if len(values) != k:
                raise ValueError(f"shrinkage must be one number or one per predictor ({k}), got {len(values)} values.")
            self._shrink = [_check_shrinkage(v) for v in values]
        self.shrinkage = shrinkage
        if constrained_groups is None:
            groups: List[List[Any]] = []
        else:
            if isinstance(constrained_groups, (str, bytes)) or any(isinstance(g, (str, bytes)) for g in constrained_groups):
                raise TypeError(f"constrained_groups must be a list of lists of column names, got {constrained_groups!r}.")
            groups = [list(g) for g in constrained_groups]
            members = [c for g in groups for c in g]
            if any(len(g) == 0 for g in groups) or len(set(members)) != len(members):
                raise ValueError("constrained_groups must hold non-empty groups without a column in two of them.")
        self.constrained_groups = groups
        self._configure(min_periods, clip, max_stale)
        if returns is not None:
            self.fit(returns)

    def fit(self, returns: pd.DataFrame) -> "CombinedIEWMA":
        """Compute the weights and the forecast of every date of ``returns`` (wide, dates x columns). Returns ``self``."""
        values = self._prepare(returns)
        n_rows, n = values.shape
        k = len(self.half_lives_)
        state = _IEWMAState(n, [hv for hv, _ in self.half_lives_], [hc for _, hc in self.half_lives_], self.clip,
                            self.min_periods_, self.max_stale, self._shrink)
        group_of = np.full(n, -1, dtype=np.int64)              # constrained group of each column, -1 for none
        for number, group in enumerate(self.constrained_groups):
            pos = self.assets_.get_indexer(pd.Index(group))
            if (pos < 0).any():
                unknown = [str(c) for c, q in zip(group, pos) if q < 0]
                raise ValueError(f"constrained_groups names columns that returns does not have: {unknown[:8]}.")
            group_of[pos] = number
        cov = np.full((n_rows, n, n), np.nan)
        weights = np.full((n_rows, k), np.nan)
        finite = np.isfinite(values)
        window: Deque[Tuple[np.ndarray, np.ndarray]] = deque(maxlen=self.lookback)
        equal = np.full(k, 1.0 / k)
        w = equal
        before: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None   # forecast of the row before
        last_cov: Optional[np.ndarray] = None
        last_w: Optional[np.ndarray] = None
        fallbacks = 0
        for t in range(n_rows):
            obs = finite[t]
            if obs.any():
                if before is not None:
                    # score today's returns with yesterday's predictors, on the columns that have a return today
                    idx, corr, sd, factors = before
                    seen = obs[idx]
                    if len(self.constrained_groups):
                        # one column of each constrained group, the first that can be scored, stays out
                        member = group_of[idx]
                        for number in np.unique(member[seen & (member >= 0)]):
                            seen[int(np.argmax(seen & (member == number)))] = False
                    if seen.all():
                        window.append((np.diagonal(factors, axis1=1, axis2=2).T, (values[t, idx] @ factors).T))
                    elif seen.any():
                        part = np.flatnonzero(seen)
                        sub = _precision_factors(corr[:, part[:, None], part[None, :]], sd[:, part])
                        window.append((np.diagonal(sub, axis1=1, axis2=2).T, (values[t, idx[part]] @ sub).T))
                state.update(values[t], obs)
                idx = np.flatnonzero(state.covered())
                before, last_cov, last_w = None, None, None
                if len(idx) == 0:
                    window.clear()                            # scores from before a gap say nothing about what follows it
                else:
                    corr, sd = state.forecast(idx)
                    try:
                        factors = _precision_factors(corr, sd)
                    except _NotPositiveDefinite:
                        raise self._not_positive_definite(self.dates_[t], len(idx), int(state.count[idx].min())) from None
                    if k > 1 and len(window) == self.lookback:
                        a = np.concatenate([d for d, _ in window], axis=0)
                        p = np.zeros((k, k))
                        for _, b in window:
                            p += b.T @ b
                        w, done = _likelihood_weights(a, p, w)
                        if not done:
                            fallbacks += 1
                            other = _likelihood_weights_slsqp(a, p, w)
                            if _objective(a, p, other) < _objective(a, p, w):
                                w = other
                    else:
                        w = equal
                    before = (idx, corr, sd, factors)
                    last_cov = np.full((n, n), np.nan)
                    last_cov[np.ix_(idx, idx)] = _combine(w, factors)
                    last_w = w
            if last_cov is not None:
                cov[t] = last_cov
                weights[t] = last_w
        self.weights_ = pd.DataFrame(weights, index=self.dates_, columns=[f"{hv:g}/{hc:g}" for hv, hc in self.half_lives_])
        self.solver_fallbacks_ = fallbacks
        if fallbacks:
            warnings.warn(
                f"CombinedIEWMA: the Newton solver of the weights reached its iteration limit on {fallbacks} date(s); "
                "the better of its last iterate and of an SLSQP solve was used there.",
                RuntimeWarning,
                stacklevel=2,
            )
        self._store(cov)
        return self

    def effective_half_life(self) -> pd.Series:
        """
        Weighted average of the predictors' correlation half-lives at each date (paper, section 6.1).

        It falls when the weights move to the fast predictors.
        """
        self._check()
        h_cor = np.asarray([hc for _, hc in self.half_lives_], dtype=float)
        return pd.Series(self.weights_.to_numpy() @ h_cor, index=self.dates_, name="effective_half_life")


# ---------------------------------------------------------------------------------------------------
# The factor covariance of a fundamental factor model, replaced
# ---------------------------------------------------------------------------------------------------
def _constrained_factor_groups(model: Any) -> List[List[str]]:
    """
    The groups of 0/1 factors of a factor model whose returns satisfy a linear constraint on every date.

    In :class:`~factorlab.risk.factor_model.FactorRiskModel` the capitalization-weighted returns of the
    industry factors sum to zero when there is a market factor, and those of the country factors
    when there is a market factor or industries.
    """
    groups = getattr(model, "factor_groups_", None) or {}
    intercept = bool(groups.get("market"))
    out: List[List[str]] = []
    for kind in ("industry", "country"):
        labels = list(groups.get(kind) or [])
        if labels and intercept:
            out.append(labels)
        intercept = intercept or bool(labels)
    return out


def _remove_noise(base: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """
    ``base - noise``, bounded: every combination of factors keeps at least ``_MIN_VAR_SHARE`` of its variance under ``base``.

    With ``base = G G'`` and the eigenvalues ``s`` of the noise in the coordinates in which ``base`` is
    the identity, the result is ``G diag(1 - min(s, 1 - _MIN_VAR_SHARE)) G'``.
    """
    vals, vecs = np.linalg.eigh(0.5 * (base + base.T))
    if vals[0] <= 0.0:
        return base
    root = np.sqrt(vals)
    white = (vecs / root).T @ (0.5 * (noise + noise.T)) @ (vecs / root)
    share, rot = np.linalg.eigh(white)
    g = (vecs * root) @ rot
    return (g * (1.0 - np.clip(share, 0.0, 1.0 - _MIN_VAR_SHARE))) @ g.T


class FactorCovarianceOverlay:
    """
    A fitted factor risk model whose factor covariance is replaced by a forecast from its factor returns.

        Cov = B F_new B' + diag(d)

    ``B`` (exposures) and ``d`` (specific variances) are the model's own. ``F_new`` is the forecast
    of ``forecaster`` for the model's factor returns. This is the recipe of Johansson et al.
    (2023, section 8.1) for universes too large for a covariance of the assets themselves: the
    factors are few, so their covariance can be estimated and can adapt quickly.

    The factor return of date ``t`` comes from the regression of the returns of ``t`` and is known
    at the close of ``t``, so the forecast as of ``t`` uses the factor returns up to and including
    ``t``, like the model's own covariance.

    Parameters
    ----------
    model : FactorRiskModel
        A fitted model: anything with ``factor_returns_``, ``factor_structure``,
        ``factor_covariance``, ``dates_`` and ``first_date``.
    forecaster : object, optional
        What forecasts the factor covariance. ``None`` (default): a :class:`CombinedIEWMA` with
        ``half_lives`` on the model's factor returns. An :class:`IteratedEWMA` or
        :class:`CombinedIEWMA` that has not been fitted is copied and the copy is fitted on the
        model's factor returns. Anything else must have ``covariance(date, assets, on_missing)``
        for the model's factor names and is used as it is.
    half_lives : str or sequence of (H_vol, H_cor)
        Predictors of the default forecaster. Default ``"industries"``, the paper's set for 49
        industry portfolios (21/63 to 500/1000 days): a fundamental model has some dozens of
        factors, and the set contains slow predictors for quiet markets. The paper's own
        large-universe example, on ``k`` principal-component factors, uses three pairs:
        ``(ceil(k / 2), k), (k, 3 k), (3 k, 6 k)``.
    sampling_error : bool, optional
        Take the sampling error of the factor returns out of the forecast (see the notes).
        ``None`` (default) follows the model: on when the model's ``bias_correction`` is on,
        which is the model's default.
    **forecaster_options
        Other arguments of the default forecaster (``lookback``, ``min_periods``, ``shrinkage``,
        ``constrained_groups``, ...). ``constrained_groups`` defaults to the model's industry
        factors when it has a market factor, and its country factors when it has a market
        factor or industries: the groups whose factor returns the model constrains.

    Attributes
    ----------
    model, forecaster
        The model and the fitted forecaster.
    sampling_error : bool
        Whether the sampling error is taken out.
    ann_factor, dates_, assets_, factors_, factor_groups_
        The model's.

    Notes
    -----
    * A factor the forecaster does not cover on a date (fewer than ``min_periods`` factor returns:
      a new industry, a style that needs a year of prices; or no return for more than
      ``max_stale`` regressions) keeps the variance the model gives it, which is phased in from
      its group, and has zero correlation with every other factor. When it becomes covered its
      correlations start shrunk towards zero (module docstring).
    * A date has a forecast when both the model and the forecaster have one. With
      ``sampling_error`` it also needs the model's pure factor portfolios of that date.
    * Sampling error. The forecaster sees estimated factor returns, ``f_hat = f + P e`` with
      ``P`` the model's pure factor portfolios and ``e`` the specific returns, so their
      covariance is the factors' plus ``P D P'``. That term is in the specific risk already, and
      counting it twice over-predicts the risk of factor portfolios. With ``sampling_error``
      the forecast is ``F - P D P'`` with ``P`` and ``D`` (the model's specific variances) of
      the date, bounded so that every combination of factors keeps at least a tenth of its
      variance. This is not in the paper, whose example does not correct for it. Measured on
      seven simulated markets with a constant covariance (420 days, 120 assets, market, 4
      industries, 3 styles; mean bias statistic, realised over predicted volatility, 1 is
      calibrated), for the eigenfactors of lowest risk, those of highest risk and the
      minimum-variance portfolio: the model 1.03, 0.96, 0.99; the overlay without the
      correction 0.88, 0.88, 0.98; with it 1.09, 0.96, 1.03.
    * None of the model's other corrections is applied to the forecast: Newey-West lags, regime
      adjustment, eigenfactor adjustment, market volatility forecast. The 9% by which the
      figures above under-predict the eigenfactors of lowest risk is the bias the model's
      eigenfactor adjustment is there for.
    * What to expect next to the model's own regime adjustment. Measured on six simulated markets
      of 700 days and 120 assets in which all volatilities are tripled for 80 days: the QLIKE
      loss of the equal-weight portfolio over the whole sample (lower is better) was 1.45 for
      the model, 1.64 for the model without its regime adjustment, 1.45 for the overlay with
      the default predictors, 1.42 with ``half_lives="stocks"`` or ``"factors"``, and 1.62
      for an overlay with a single 63/125 :class:`IteratedEWMA`. In the first 20 days of the
      crisis every forecast was too low (bias statistic 1.8 for the model, 2.1 for the default
      overlay, 2.4 for the two without adaptation); in the 20 days after it the overlay was
      less far off than the model (0.50 against 0.31). So in that experiment the combination
      adapted about as well as the model's regime adjustment and clearly better than a fixed
      memory; the differences between the first two were not tested for significance. The
      specific variances, which the overlay does not change, carry the model's own adjustment.
    * The industry factor returns of a model with a market factor satisfy one linear constraint
      per date, so their covariance has one direction of very little variance. The forecaster
      must still be positive definite: if ``fit`` reports that it is not, give ``shrinkage``.
      The same constraint is why the default forecaster gets ``constrained_groups``.
    * Methods of the model that depend on its factor covariance (``precision``, ``decompose``,
      ``predicted_beta``) are deliberately not passed on.
    """

    def __init__(self, model: Any, forecaster: Any = None,
                 half_lives: Union[str, Sequence[Tuple[float, float]]] = "industries",
                 sampling_error: Optional[bool] = None, **forecaster_options: Any):
        for name in ("factor_returns_", "factor_structure", "factor_covariance", "dates_", "first_date"):
            if not hasattr(model, name):
                raise TypeError(
                    f"model must be a fitted FactorRiskModel (it has no '{name}'); fit the model before wrapping it."
                )
        factor_returns = model.factor_returns_
        if forecaster is None:
            forecaster_options.setdefault("constrained_groups", _constrained_factor_groups(model))
            forecaster = CombinedIEWMA(half_lives=half_lives, **forecaster_options).fit(factor_returns)
        else:
            if forecaster_options or half_lives != "industries":
                raise ValueError("half_lives and other forecaster options are only used when forecaster is None.")
            if isinstance(forecaster, _ReturnsCovariance) and not forecaster._fitted:
                forecaster = copy.deepcopy(forecaster).fit(factor_returns)
            elif not hasattr(forecaster, "covariance"):
                raise TypeError("forecaster must have covariance(date, assets, on_missing), like IteratedEWMA or CombinedIEWMA.")
        if sampling_error is not None and not isinstance(sampling_error, (bool, np.bool_)):
            raise TypeError(f"sampling_error must be True, False or None, got {sampling_error!r}.")
        if sampling_error is None:
            sampling_error = bool(getattr(model, "bias_correction", False))
        if sampling_error and not (hasattr(model, "pure_factor_portfolios") and hasattr(model, "specific_variance")):
            raise TypeError(
                "sampling_error=True needs a model with pure_factor_portfolios(date) and "
                "specific_variance(date, assets, on_missing)."
            )
        self.model = model
        self.forecaster = forecaster
        self.sampling_error = bool(sampling_error)
        self._last: Optional[Tuple[Any, pd.DataFrame]] = None   # the factor covariance of the date asked for last

    # -------------------------------------------------------------------------- the model's own parts
    @property
    def ann_factor(self) -> Any:
        return self.model.ann_factor

    @property
    def dates_(self) -> pd.Index:
        return self.model.dates_

    @property
    def assets_(self) -> pd.Index:
        return self.model.assets_

    @property
    def factors_(self) -> List[str]:
        return self.model.factors_

    @property
    def factor_groups_(self) -> Dict[str, List[str]]:
        return self.model.factor_groups_

    def exposures(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        """The model's exposures (assets x factors) known at the close of ``date``."""
        return self.model.exposures(date, assets, on_missing)

    def specific_variance(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.Series:
        """The model's specific variance per bar, as of ``date``."""
        return self.model.specific_variance(date, assets, on_missing)

    def pure_factor_portfolios(self, date: Any) -> pd.DataFrame:
        """The model's factor-mimicking portfolios as of ``date`` (factors x assets)."""
        return self.model.pure_factor_portfolios(date)

    # ------------------------------------------------------------------------------- the forecasts
    def first_date(self) -> Any:
        """First date on which both the model and the forecaster have a forecast."""
        first = self.model.first_date()
        if hasattr(self.forecaster, "first_date"):
            first = max(first, self.forecaster.first_date())
        return first

    def factor_covariance(self, date: Any) -> pd.DataFrame:
        """
        Factor covariance per bar as of ``date``: the forecaster's, in the model's order of factors.

        A factor the forecaster does not cover keeps the model's variance and has no correlation
        with the others. With ``sampling_error`` the sampling error of the next bar's factor
        returns is taken out of the forecaster's part. A missing date (None, NaT) raises ValueError.
        """
        _check_date(date)
        key = pd.Timestamp(date) if isinstance(self.model.dates_, pd.DatetimeIndex) else date
        if self._last is not None and self._last[0] == key:
            return self._last[1].copy()
        base = self.model.factor_covariance(date)
        names = base.index
        try:
            new = self.forecaster.covariance(date, list(names), on_missing="drop")
        except ValueError as exc:
            raise ValueError(f"The forecaster of the factor covariance has no forecast as of {_label(key)}: {exc}") from exc
        out = np.diag(np.diag(base.to_numpy(dtype=float)))
        if new.shape[0]:
            pos = names.get_indexer(new.index)
            block = new.to_numpy(dtype=float)
            if not np.isfinite(block).all():
                raise ValueError(f"The forecaster returned a covariance with missing values as of {_label(key)}.")
            if self.sampling_error:
                pure = self.model.pure_factor_portfolios(date)
                dvar = self.model.specific_variance(date, list(pure.columns), on_missing="drop")
                held = pure.reindex(index=new.index, columns=dvar.index).fillna(0.0).to_numpy(dtype=float)
                block = _remove_noise(block, (held * dvar.to_numpy(dtype=float)) @ held.T)
            out[np.ix_(pos, pos)] = block
        result = pd.DataFrame(out, index=names, columns=base.columns)
        self._last = (key, result)
        return result.copy()

    def factor_structure(
        self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """``(B, F_new, d)`` as of ``date``: the model's exposures, the new factor covariance, the model's specific variances."""
        _check_date(date)
        B, _, dvar = self.model.factor_structure(date, assets, on_missing)
        return B, self.factor_covariance(date), dvar

    def covariance(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        """Asset covariance per bar, ``B F_new B' + diag(d)``, as of ``date``."""
        B, F, dvar = self.factor_structure(date, assets, on_missing)
        b = B.to_numpy(dtype=float)
        cov = b @ F.to_numpy(dtype=float) @ b.T
        cov[np.diag_indices_from(cov)] += dvar.to_numpy(dtype=float)
        return pd.DataFrame(cov, index=B.index, columns=B.index)


# ---------------------------------------------------------------------------------------------------
# Log-likelihood and regret
# ---------------------------------------------------------------------------------------------------
def log_likelihood_regret(
    models: Mapping[str, Any],
    returns: pd.DataFrame,
    start: Any = None,
    end: Any = None,
    period: Union[str, int] = "Q",
    assets: Optional[Sequence[Any]] = None,
) -> pd.DataFrame:
    """
    Gaussian log-likelihood regret of covariance forecasts, by period (Johansson et al. 2023, sections 4.2-4.3).

    The return of each bar is scored with the forecast made at the close of the bar before,

        l = -0.5 * (n log(2 pi) + log det S + r' inv(S) r),

    and averaged over the bars of a period. The regret of a model in a period is the average
    log-likelihood of the best constant covariance of that period, its own sample covariance
    ``mean(r r')`` (known only afterwards), minus the model's. Lower is better, and regret takes
    out how much the level of the likelihood changes from one period to the next. It can be
    negative.

    Parameters
    ----------
    models : mapping
        ``{name: model}``, a model being anything with ``covariance(date, assets,
        on_missing="drop")`` or a callable ``(date, assets) -> pd.DataFrame``.
    returns : pd.DataFrame
        Wide realised returns (dates x assets).
    start, end : date-like, optional
        First and last forecast date.
    period : str or int
        A pandas period alias for a date index (``"Q"`` quarters as in the paper, ``"M"``, ``"Y"``)
        or a number of scored bars per period.
    assets : sequence, optional
        Columns to score. Default: all. The likelihood needs the same columns on every bar.

    Returns
    -------
    pd.DataFrame
        Regret per bar (periods x models), in nats. ``.attrs["log_likelihood"]`` holds the average
        log-likelihood per bar in the same shape, ``.attrs["n_obs"]`` the bars per period and
        ``.attrs["summary"]`` the mean, standard deviation and maximum of the regret over periods
        for each model, the figures of the paper's tables.

    Notes
    -----
    A bar is scored only if every model has a positive definite forecast of all ``assets`` on the
    date before and every asset has a return, so that the models are compared on the same bars. A
    period counts only if it has more scored bars than assets, which its sample covariance needs.
    Assets are therefore few: 60 of them cannot be scored by quarter.
    """
    if not isinstance(models, Mapping) or not models:
        raise ValueError("models must be a non-empty mapping {name: model}.")
    if not isinstance(returns, pd.DataFrame) or isinstance(returns.index, pd.MultiIndex):
        raise TypeError("returns must be a wide DataFrame (dates x assets).")
    returns = returns.sort_index()
    names = list(returns.columns) if assets is None else list(assets)
    unknown = [str(a) for a in names if a not in returns.columns]
    if unknown:
        raise KeyError(f"assets not in returns: {unknown[:8]}.")
    n = len(names)
    dates = returns.index
    values = returns[names].to_numpy(dtype=float)
    if start is None:
        lo = 0
    else:
        lo = int(dates.searchsorted(pd.Timestamp(start) if isinstance(dates, pd.DatetimeIndex) else start, side="left"))
    hi = len(dates) - 1 if end is None else _as_of(dates, end)
    hi = min(hi, len(dates) - 2)
    keys = list(models)
    scored: List[int] = []
    rows: List[List[float]] = []
    for t in range(lo, hi + 1):
        r = values[t + 1]
        if not np.isfinite(r).all():
            continue
        row: List[float] = []
        for key in keys:
            model = models[key]
            try:
                cov = model.covariance(dates[t], names, on_missing="drop") if hasattr(model, "covariance") else model(dates[t], names)
            except (ValueError, KeyError):
                break
            if cov is None or cov.shape[0] != n:
                break
            try:
                chol = np.linalg.cholesky(cov.reindex(index=names, columns=names).to_numpy(dtype=float))
            except np.linalg.LinAlgError:
                break
            half = np.linalg.solve(chol, r)
            row.append(-0.5 * (n * np.log(2.0 * np.pi) + 2.0 * float(np.log(chol.diagonal()).sum()) + float(half @ half)))
        if len(row) == len(keys):
            scored.append(t + 1)
            rows.append(row)
    if not rows:
        raise ValueError(
            "No bar could be scored: no date on which every model covers all assets and all have a return on the next bar."
        )
    where = np.asarray(scored)
    if isinstance(period, str):
        if not isinstance(dates, pd.DatetimeIndex):
            raise ValueError("period must be a number of bars when the index of returns is not a DatetimeIndex.")
        labels = pd.Index(dates[where].to_period(period))
    else:
        if isinstance(period, bool) or int(period) != period or int(period) < 2:
            raise ValueError(f"period must be a pandas period alias or an integer >= 2, got {period!r}.")
        labels = pd.Index(np.arange(len(where)) // int(period))
    ll = pd.DataFrame(rows, index=labels, columns=keys)
    realized = values[where]
    regret, average, counts = {}, {}, {}
    for label in labels.unique():
        mask = np.asarray(labels == label)
        count = int(mask.sum())
        if count <= n:
            continue
        sign, logdet = np.linalg.slogdet(realized[mask].T @ realized[mask] / count)
        if sign <= 0.0 or not np.isfinite(logdet):
            continue
        best = -0.5 * (n * (np.log(2.0 * np.pi) + 1.0) + float(logdet))
        mean = ll.loc[mask].mean(axis=0)
        regret[label], average[label], counts[label] = best - mean, mean, count
    if not regret:
        raise ValueError(
            f"No period has more scored bars than assets ({n}), which the sample covariance of a period needs. "
            "Use a longer period or fewer assets."
        )
    out = pd.DataFrame(regret).T
    out.index.name = "period"
    spread = out.std(axis=0, ddof=1) if len(out) > 1 else np.nan
    summary = pd.DataFrame({"mean": out.mean(axis=0), "std": spread, "max": out.max(axis=0)})
    out.attrs["log_likelihood"] = pd.DataFrame(average).T
    out.attrs["n_obs"] = pd.Series(counts, name="n_obs")
    out.attrs["summary"] = summary
    return out
