"""
Enhanced Portfolio Optimization (EPO): mean-variance optimization with shrunk correlations.

A mean-variance optimizer takes its largest positions in the combinations of assets that the
covariance estimate calls nearly riskless: the low-variance principal components. Their risk is
underestimated (they were selected for looking safe) and the noise in their expected returns is large
next to that risk, so the optimizer levers up estimation error. Pedersen, Babu and Levine (2021) show
that multiplying every correlation by ``1 - w`` before optimizing raises the variance of exactly those
components, and that the same operation is the answer of a Bayesian investor (and of a robust
optimizer) who knows that the expected returns are measured with error. This is why the useful ``w``
is much larger than what the errors of a covariance matrix alone would call for: the authors report
that 5-10% is enough to repair a correlation matrix as a risk forecast and that ``w = 75%`` "worked
well" in several of their applications. ``w`` is chosen for the out-of-sample Sharpe ratio of the
portfolio, not for the accuracy of the matrix.

What the module offers
----------------------
``epo_covariance(cov, shrinkage)``
    The shrunk covariance ``S_w = (1 - w) S + w V`` with ``V = diag(S)``: correlations times
    ``1 - w``, variances unchanged (the paper's equation 19).
``epo_weights(signal, cov, shrinkage, risk_aversion=1.0, anchor=None)``
    The simple EPO ``x = S_w^-1 s / gamma`` (equation 20) and, with an anchor portfolio ``a``, the
    anchored EPO ``x = S_w^-1 [(1 - w) s / gamma + w V a]`` (equation 18); ``risk_aversion="anchor"``
    sets ``gamma`` so that the signal portfolio has the variance of the anchor (equations 21-22).
``select_epo_shrinkage(signals, returns, cov_fn | covariances, grid, ...)``
    The authors' rule for ``w``: at each date use the grid value whose EPO strategy had the highest
    realised Sharpe ratio up to that date. Returns the chosen ``w`` per date and the out-of-sample
    returns of every grid value, so each grid value can be logged as a trial.
``EnhancedPortfolioOptimizer``
    The same inside the library's optimizer framework (``fit(returns).transform(signals, weights)``),
    with the bounds, budget, turnover penalty and normalisation of ``MeanVarianceOptimizer``.

Conventions and deviations from the paper
-----------------------------------------
* The functions use the paper's utility ``x's - (gamma / 2) x'S x``. The class keeps the library's
  ``mu'w - risk_aversion * w'S w`` (no factor 1/2, see ``mvo.py``), so its ``risk_aversion`` equals
  ``gamma / 2``. With ``shrinkage=0`` the class therefore returns exactly what
  ``MeanVarianceOptimizer`` returns for the same arguments.
* ``cov`` is the paper's ``Sigma-tilde``: the covariance estimate as supplied, possibly already
  cleaned (the authors first shrink correlations by 5% or use random matrix theory). No such first
  step is applied here; pass any estimator. Variances in equation 21, and volatility targeting in the
  class, use this matrix and not ``S_w``.
* With bounds the class does not have a closed form: it hands ``S_w`` and the (anchored) expected
  returns to the solver of ``MeanVarianceOptimizer``. The paper only treats the unconstrained case.
* ``select_epo_shrinkage`` adds options the paper does not describe (a trailing instead of an
  expanding selection window, an optional volatility target, an initial value). The defaults follow
  the paper: expanding window, no scaling. The paper waits for 15 years of monthly data before the
  first choice; here that length is the argument ``min_periods``.
* A singular ``S_w`` (``w = 0`` with fewer observations than assets) is solved with the
  pseudo-inverse and a ``RuntimeWarning``; the paper assumes full rank.

References
----------
Pedersen, L. H., Babu, A. and Levine, A. (2021). "Enhanced Portfolio Optimization." Financial
Analysts Journal 77(2), 124-151.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union
from warnings import warn

import numpy as np
import pandas as pd

from factorlab.portfolio.optimization.mvo import MeanVarianceOptimizer

__all__ = [
    "DEFAULT_SHRINKAGE_GRID",
    "EPOSelection",
    "EnhancedPortfolioOptimizer",
    "epo_covariance",
    "epo_weights",
    "select_epo_shrinkage",
]

# Grid of the selection rule. The paper speaks of "a finite grid of possible values" without listing it.
DEFAULT_SHRINKAGE_GRID: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99)

# Anchor portfolios known by name. The paper uses 1/N and 1/sigma (its samples "Equity 6" and "Equity 7").
_ANCHOR_NAMES = ("equal_weight", "inverse_volatility", "inverse_variance")

# Eigenvalues below this fraction of the largest one are treated as zero when a matrix is inverted.
_RCOND = 1e-12

# Tolerance of the symmetry check of a covariance matrix, relative to its largest absolute entry.
_SYMMETRY_TOL = 1e-8

ArrayLike = Union[np.ndarray, pd.Series, pd.DataFrame, Sequence[float]]


# ---------------------------------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------------------------------
def _check_shrinkage(shrinkage: Any, what: str = "shrinkage") -> float:
    if isinstance(shrinkage, bool) or not isinstance(shrinkage, (int, float, np.integer, np.floating)):
        raise TypeError(f"{what} must be a number in [0, 1], got {shrinkage!r}.")
    value = float(shrinkage)
    if not np.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{what} must lie in [0, 1], got {shrinkage!r}.")
    return value


def _check_covariance(cov: Any) -> Tuple[np.ndarray, Optional[pd.Index]]:
    """Dense symmetric copy of ``cov`` and its labels (None for an array)."""
    labels: Optional[pd.Index] = None
    if isinstance(cov, pd.DataFrame):
        if not cov.index.equals(cov.columns):
            raise ValueError("cov must have the same labels, in the same order, on rows and columns.")
        if not cov.index.is_unique:
            raise ValueError("cov has duplicated asset labels.")
        labels = cov.index
    matrix = np.array(cov, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError(f"cov must be a non-empty square matrix, got shape {matrix.shape}.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("cov contains NaN or infinite values.")
    scale = float(np.max(np.abs(matrix)))
    if float(np.max(np.abs(matrix - matrix.T))) > _SYMMETRY_TOL * max(scale, 1e-300):
        raise ValueError("cov is not symmetric.")
    variances = np.diag(matrix)
    if np.any(variances <= 0.0):
        bad = int(np.argmin(variances))
        name = labels[bad] if labels is not None else bad
        raise ValueError(f"cov must have positive variances; asset {name!r} has variance {variances[bad]!r}.")
    return 0.5 * (matrix + matrix.T), labels


def _check_vector(values: Any, labels: Optional[pd.Index], n: int, what: str) -> np.ndarray:
    """``values`` as a float vector of length ``n``; a Series is aligned to ``labels`` when both have labels."""
    if isinstance(values, pd.Series) and labels is not None:
        missing = labels.difference(values.index)
        if len(missing):
            raise ValueError(f"{what} has no value for {len(missing)} asset(s) of cov, e.g. {missing[0]!r}.")
        values = values.reindex(labels)
    vector = np.array(values, dtype=float).reshape(-1)
    if vector.shape[0] != n:
        raise ValueError(f"{what} has {vector.shape[0]} entries but cov has {n} assets.")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{what} contains NaN or infinite values.")
    return vector


def _check_risk_aversion(risk_aversion: Any) -> Optional[float]:
    """The paper's gamma, or None for ``"anchor"`` (gamma from equation 21)."""
    if isinstance(risk_aversion, str):
        if risk_aversion != "anchor":
            raise ValueError(f"risk_aversion must be a positive number or 'anchor', got {risk_aversion!r}.")
        return None
    if isinstance(risk_aversion, bool) or not isinstance(risk_aversion, (int, float, np.integer, np.floating)):
        raise TypeError(f"risk_aversion must be a positive number or 'anchor', got {risk_aversion!r}.")
    value = float(risk_aversion)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"risk_aversion must be finite and > 0, got {risk_aversion!r}.")
    return value


def _named_anchor(name: str, variances: np.ndarray, budget: float = 1.0) -> np.ndarray:
    """Anchor portfolio known by name, with weights that sum to ``budget``."""
    if name == "equal_weight":
        raw = np.ones_like(variances)
    elif name == "inverse_volatility":
        raw = 1.0 / np.sqrt(variances)
    elif name == "inverse_variance":
        raw = 1.0 / variances
    else:
        raise ValueError(f"anchor must be None, 'none', one of {_ANCHOR_NAMES} or a vector of weights, got {name!r}.")
    return budget * raw / float(raw.sum())


def _resolve_anchor(anchor: Any, variances: np.ndarray, labels: Optional[pd.Index]) -> Optional[np.ndarray]:
    if anchor is None:
        return None
    if isinstance(anchor, str):
        return None if anchor == "none" else _named_anchor(anchor, variances)
    return _check_vector(anchor, labels, len(variances), "anchor")


def _solve_symmetric(matrix: np.ndarray, rhs: np.ndarray, what: str) -> np.ndarray:
    """
    Solve ``matrix @ x = rhs`` for a symmetric positive semi-definite matrix through its eigenvalues.

    When the matrix is singular to working precision the minimum-norm solution is returned and a
    RuntimeWarning says so: the weights then ignore the directions the matrix calls riskless.
    """
    values, vectors = np.linalg.eigh(matrix)
    top = float(values[-1])
    keep = values > _RCOND * max(top, 0.0)
    if not np.all(keep):
        warn(
            f"{what} is singular (rank {int(keep.sum())} of {len(values)}): the pseudo-inverse is used. "
            "Shrink the correlations (shrinkage > 0) or use more observations than assets.",
            RuntimeWarning,
            stacklevel=3,
        )
    inverse = np.where(keep, 1.0 / np.where(keep, values, 1.0), 0.0)
    return vectors @ (inverse * (vectors.T @ rhs).T).T


# ---------------------------------------------------------------------------------------------------
# Covariance and weights
# ---------------------------------------------------------------------------------------------------
def epo_covariance(
    cov: Union[np.ndarray, pd.DataFrame],
    shrinkage: float,
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Covariance with every correlation multiplied by ``1 - shrinkage`` and the variances unchanged.

    ``S_w = (1 - w) S + w V`` with ``V = diag(S)``, which is ``sigma [(1 - w) Omega + w I] sigma`` for
    the volatilities ``sigma`` and the correlation matrix ``Omega`` (Pedersen, Babu and Levine 2021,
    equation 19).

    Parameters
    ----------
    cov : (N, N) array or DataFrame
        Symmetric covariance matrix with positive variances.
    shrinkage : float
        ``w`` in [0, 1]. 0 returns ``cov``, 1 returns its diagonal.

    Returns
    -------
    array or DataFrame
        The shrunk covariance, of the type of ``cov`` (labels kept). ``cov`` is not modified.

    Notes
    -----
    In the basis of the principal components of the correlation matrix the eigenvalues ``D`` become
    ``(1 - w) D + w``: variances below the average of 1 are raised and those above are lowered, so a
    positive definite input stays positive definite and a singular one becomes invertible for ``w > 0``.
    """
    matrix, labels = _check_covariance(cov)
    w = _check_shrinkage(shrinkage)
    shrunk = (1.0 - w) * matrix
    np.fill_diagonal(shrunk, np.diag(matrix))
    if labels is not None:
        return pd.DataFrame(shrunk, index=labels, columns=labels)
    return shrunk


def _epo_solution(
    signal: np.ndarray,
    cov: np.ndarray,
    shrunk: np.ndarray,
    shrinkage: float,
    gamma: Optional[float],
    anchor: Optional[np.ndarray],
) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    Unconstrained EPO weights, the gamma used and the right-hand side ``b`` of ``S_w x = b``.

    ``gamma=None`` asks for the gamma of equation 21 and needs an anchor.
    """
    variances = np.diag(cov)
    what = f"The EPO covariance (shrinkage={shrinkage:g})"
    if anchor is None:
        if gamma is None:
            raise ValueError("risk_aversion='anchor' needs an anchor portfolio.")
        rhs = signal / gamma
        return _solve_symmetric(shrunk, rhs, what), gamma, rhs
    if gamma is None:
        # Equation 21: gamma such that S_w^-1 s / gamma has the variance of the anchor, both measured with cov
        base = _solve_symmetric(shrunk, signal, what)
        signal_var = float(base @ cov @ base)
        anchor_var = float(anchor @ cov @ anchor)
        if anchor_var <= 0.0:
            raise ValueError("risk_aversion='anchor' needs an anchor with positive variance (it is all zeros).")
        if signal_var <= 0.0:
            # a zero signal has no portfolio to rescale: only the anchor term of equation 22 remains
            gamma_used = np.nan
            rhs = shrinkage * variances * anchor
        else:
            gamma_used = float(np.sqrt(signal_var / anchor_var))
            rhs = (1.0 - shrinkage) * signal / gamma_used + shrinkage * variances * anchor
    else:
        gamma_used = gamma
        rhs = (1.0 - shrinkage) * signal / gamma + shrinkage * variances * anchor
    return _solve_symmetric(shrunk, rhs, what), gamma_used, rhs


def epo_weights(
    signal: ArrayLike,
    cov: Union[np.ndarray, pd.DataFrame],
    shrinkage: float,
    risk_aversion: Union[float, str] = 1.0,
    anchor: Optional[Union[str, ArrayLike]] = None,
) -> Union[np.ndarray, pd.Series]:
    """
    Unconstrained EPO portfolio of Pedersen, Babu and Levine (2021).

    With ``S_w = epo_covariance(cov, w)`` and ``V = diag(cov)``:

    * no anchor (simple EPO, equation 20): ``x = S_w^-1 s / gamma``. ``w = 0`` is the mean-variance
      portfolio ``S^-1 s / gamma``; ``w = 1`` is ``s_i / (gamma * variance_i)`` asset by asset.
    * anchor ``a`` (anchored EPO, equation 18): ``x = S_w^-1 [(1 - w) s / gamma + w V a]``. ``w = 0``
      is again the mean-variance portfolio and ``w = 1`` is the anchor itself. The anchor
      ``a = V^-1 s / gamma`` gives back the simple EPO.
    * anchor and ``risk_aversion="anchor"`` (equations 21-22): ``gamma`` is not given but set to
      ``sqrt(s' S_w^-1 S S_w^-1 s / a' S a)``, which gives the signal portfolio ``S_w^-1 s / gamma``
      the variance of the anchor. Use it when the signal ranks assets but is not in units of return.

    Parameters
    ----------
    signal : (N,) array or Series
        Expected excess returns ``s`` (or, with ``risk_aversion="anchor"``, any signal proportional
        to them). A Series is aligned to the labels of ``cov`` when ``cov`` is a DataFrame.
    cov : (N, N) array or DataFrame
        Covariance matrix of the returns, positive variances.
    shrinkage : float
        ``w`` in [0, 1], the share by which correlations are reduced.
    risk_aversion : float or "anchor", default 1.0
        ``gamma`` of the utility ``x's - (gamma / 2) x'S x``, or ``"anchor"`` (needs ``anchor``).
        The Sharpe ratio of the simple EPO does not depend on it.
    anchor : None, "none", "equal_weight", "inverse_volatility", "inverse_variance" or (N,) weights
        Anchor portfolio. The named ones sum to one.

    Returns
    -------
    array or Series
        Weights on the risky assets (the rest is cash). A Series, indexed like ``cov`` or ``signal``,
        when either carries labels.

    Notes
    -----
    Equation 18 is the general solution ``(tau S + L)^-1 (tau s + gamma L a) / gamma`` (equation 17)
    when the errors of the signal are independent across assets with variance proportional to the
    asset's own, ``L = lambda V``, and ``w = lambda / (tau + lambda)``.

    In the principal components of the correlation matrix (variances ``D_i``) the simple EPO holds
    ``D_i / ((1 - w) D_i + w)`` times the mean-variance position: less in the components with
    ``D_i < 1``, more in those with ``D_i > 1``.

    A singular ``S_w`` is solved with the pseudo-inverse and raises a RuntimeWarning.
    """
    matrix, labels = _check_covariance(cov)
    w = _check_shrinkage(shrinkage)
    gamma = _check_risk_aversion(risk_aversion)
    if labels is None and isinstance(signal, pd.Series):
        out_index: Optional[pd.Index] = signal.index
    else:
        out_index = labels
    s = _check_vector(signal, labels, matrix.shape[0], "signal")
    a = _resolve_anchor(anchor, np.diag(matrix), labels)
    shrunk = (1.0 - w) * matrix
    np.fill_diagonal(shrunk, np.diag(matrix))
    weights, _, _ = _epo_solution(s, matrix, shrunk, w, gamma, a)
    if out_index is not None:
        return pd.Series(weights, index=out_index, name="epo_weight")
    return weights


# ---------------------------------------------------------------------------------------------------
# Choice of the shrinkage
# ---------------------------------------------------------------------------------------------------
class EPOSelection(NamedTuple):
    """
    Result of :func:`select_epo_shrinkage`.

    Attributes
    ----------
    shrinkage : pd.Series
        The ``w`` chosen at each date from the returns realised up to and including that date. It is
        the value used for the position held over the next bar. NaN while there is too little history.
    returns : pd.Series
        Out-of-sample return of the strategy that follows ``shrinkage``, dated at the bar in which it
        is earned (position of the previous date times this bar's returns).
    grid_returns : pd.DataFrame
        The same for every fixed grid value (columns = grid). Each column is one trial.
    weights : pd.DataFrame
        Position decided at each date with the chosen ``w`` (dates x assets), earned over the next bar.
    """

    shrinkage: pd.Series
    returns: pd.Series
    grid_returns: pd.DataFrame
    weights: pd.DataFrame


def _sample_covariance(window: pd.DataFrame) -> np.ndarray:
    # np.cov of one column is a number, not a 1 x 1 matrix
    return np.atleast_2d(np.cov(window.to_numpy(dtype=float), rowvar=False, ddof=1))


def select_epo_shrinkage(
    signals: pd.DataFrame,
    returns: pd.DataFrame,
    cov_fn: Optional[Callable[[pd.DataFrame], Any]] = None,
    covariances: Optional[Union[Mapping[Any, Any], np.ndarray]] = None,
    grid: Sequence[float] = DEFAULT_SHRINKAGE_GRID,
    cov_window: Optional[int] = None,
    min_cov_periods: Optional[int] = None,
    min_periods: int = 60,
    selection_window: Optional[int] = None,
    initial_shrinkage: Optional[float] = None,
    risk_aversion: Union[float, str] = 1.0,
    anchor: Optional[Union[str, ArrayLike]] = None,
    vol_target: Optional[float] = None,
) -> EPOSelection:
    """
    Choose the EPO shrinkage out of sample, as Pedersen, Babu and Levine (2021) do.

    "Each time period, we estimate what choice of w would have produced the highest Sharpe ratio in
    the time period up until today; then, we use this estimate in the next time period" (within a
    finite grid). Here, at every date ``t``:

    1. the positions decided at ``t - 1`` for every grid value earn ``x(t-1, w) . r(t)``;
    2. the Sharpe ratio (mean over standard deviation, not annualised) of every grid value over the
       returns realised up to and including ``t`` is updated;
    3. the grid value with the highest one is the ``w`` of date ``t``;
    4. the positions ``x(t, w) = epo_weights(signals(t), cov(t), w)`` are computed for every grid
       value from data up to and including ``t``, to be earned at ``t + 1``.

    Nothing dated after ``t`` enters what is reported at ``t``.

    Parameters
    ----------
    signals : pd.DataFrame
        Dates x assets. Row ``t`` is the signal known at the end of bar ``t``.
    returns : pd.DataFrame
        Dates x assets, same columns. Row ``t`` is the simple (excess) return earned over bar ``t``.
    cov_fn : callable, optional
        ``cov_fn(window)`` receives the rows of ``returns`` up to and including ``t`` (the last
        ``cov_window`` of them) for the assets with a signal at ``t`` and returns their covariance.
        Default when ``covariances`` is not given either: the sample covariance.
    covariances : mapping or (T, N, N) array, optional
        Covariance as of each date, already computed from data up to that date: a mapping from date to
        matrix (dates without an entry get no position) or an array aligned with the rows of
        ``signals``. DataFrames are aligned by label. Give this or ``cov_fn``, not both.
    grid : sequence of float, default (0, 0.1, ..., 0.9, 0.99)
        Candidate values of ``w``, each in [0, 1].
    cov_window : int, optional
        Rows passed to ``cov_fn`` (None: all rows so far).
    min_cov_periods : int, optional
        Rows needed before ``cov_fn`` is called. Default ``cov_window``, or the number of assets plus
        two when the window is expanding.
    min_periods : int, default 60
        Realised returns needed before a ``w`` is chosen. The paper uses 15 years of monthly data.
    selection_window : int, optional
        Number of most recent realised returns in the Sharpe ratios. None (the paper): all of them.
    initial_shrinkage : float, optional
        Value of ``w`` used until ``min_periods`` is reached. None: no choice and no return until then.
    risk_aversion : float or "anchor", default 1.0
        Passed to :func:`epo_weights`.
    anchor : optional
        Passed to :func:`epo_weights`; a Series is aligned to the assets with a signal.
    vol_target : float, optional
        If given, every position is scaled to this ex-ante volatility per bar, measured with the
        unshrunk covariance of the date, so that a change of ``w`` does not change the risk taken.
        None (the paper): positions are used as :func:`epo_weights` returns them.

    Returns
    -------
    EPOSelection
        ``shrinkage`` (the choice per date), ``returns`` (out-of-sample returns of the choice),
        ``grid_returns`` (out-of-sample returns of every grid value) and ``weights``.

    Notes
    -----
    Assets without a finite signal at ``t``, with a missing return in the covariance window (``cov_fn``
    only) or with a zero variance are left out of the position of ``t``. A date whose covariance has
    missing values gets no position. With ``risk_aversion="anchor"`` a date on which the anchor has
    no risk among the assets that can be held (none of its assets has a signal, say) gets no
    position either, and one warning after the run gives the number of such dates. A position whose
    next return is missing for a held asset has an unknown return (NaN), which the Sharpe ratios skip.
    Ties (Sharpe ratios equal within rounding) go to the smaller ``w``, whatever the order of the grid. Every grid value is a trial: log
    all columns of ``grid_returns``, and the selected series, when computing deflated Sharpe ratios.
    """
    if not isinstance(signals, pd.DataFrame) or not isinstance(returns, pd.DataFrame):
        raise TypeError("signals and returns must be DataFrames of dates x assets.")
    if cov_fn is not None and covariances is not None:
        raise ValueError("Give cov_fn or covariances, not both.")
    if not signals.columns.is_unique or not returns.columns.is_unique:
        raise ValueError("signals and returns must have unique column labels.")
    if set(signals.columns) != set(returns.columns):
        raise ValueError("signals and returns must have the same columns.")
    for name, frame in (("signals", signals), ("returns", returns)):
        if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
            raise ValueError(f"{name} must have a unique, increasing index.")
    grid_values = [_check_shrinkage(g, "every value of grid") for g in grid]
    if len(grid_values) == 0 or len(set(grid_values)) != len(grid_values):
        raise ValueError("grid must hold at least one value and no duplicates.")
    _check_risk_aversion(risk_aversion)
    if isinstance(anchor, str) and anchor != "none" and anchor not in _ANCHOR_NAMES:
        raise ValueError(f"anchor must be None, 'none', one of {_ANCHOR_NAMES} or a Series of weights, got {anchor!r}.")
    if risk_aversion == "anchor" and (anchor is None or (isinstance(anchor, str) and anchor == "none")):
        raise ValueError("risk_aversion='anchor' needs an anchor portfolio.")
    min_periods = int(min_periods)
    if min_periods < 2:
        raise ValueError(f"min_periods must be at least 2, got {min_periods}.")
    if selection_window is not None and int(selection_window) < min_periods:
        raise ValueError(f"selection_window ({selection_window}) must be at least min_periods ({min_periods}).")
    if cov_window is not None and int(cov_window) < 2:
        raise ValueError(f"cov_window must be at least 2, got {cov_window}.")
    if vol_target is not None and not (np.isfinite(float(vol_target)) and float(vol_target) > 0.0):
        raise ValueError(f"vol_target must be finite and > 0, got {vol_target!r}.")
    if initial_shrinkage is not None:
        initial_shrinkage = _check_shrinkage(initial_shrinkage, "initial_shrinkage")
        if initial_shrinkage not in grid_values:
            raise ValueError(f"initial_shrinkage ({initial_shrinkage}) must be one of the grid values.")

    columns = signals.columns
    n_assets = len(columns)
    if covariances is not None and not isinstance(covariances, Mapping):
        cube = np.asarray(covariances, dtype=float)
        if cube.shape != (len(signals), n_assets, n_assets):
            raise ValueError(
                f"covariances must have shape (len(signals), N, N) = {(len(signals), n_assets, n_assets)}, "
                f"got {cube.shape}."
            )
        covariances = {date: cube[k] for k, date in enumerate(signals.index)}
    dates = signals.index.intersection(returns.index)
    if len(dates) < 2:
        raise ValueError("signals and returns share fewer than two dates.")
    sig = signals.reindex(index=dates).to_numpy(dtype=float)
    ret_frame = returns.reindex(index=dates, columns=columns)
    ret = ret_frame.to_numpy(dtype=float)
    sig = np.where(np.isfinite(sig), sig, np.nan)
    if cov_fn is None and covariances is None:
        cov_fn = _sample_covariance
    if min_cov_periods is None:
        min_cov_periods = int(cov_window) if cov_window is not None else n_assets + 2
    min_cov_periods = int(min_cov_periods)
    if min_cov_periods < 2:
        raise ValueError(f"min_cov_periods must be at least 2, got {min_cov_periods}.")
    grid_array = np.asarray(grid_values, dtype=float)
    no_anchor_risk = 0
    anchor_series = anchor if isinstance(anchor, pd.Series) else None
    if anchor is not None and not isinstance(anchor, (str, pd.Series)):
        anchor_series = pd.Series(_check_vector(anchor, None, n_assets, "anchor"), index=columns)

    n_dates, n_grid = len(dates), len(grid_values)
    grid_ret = np.full((n_dates, n_grid), np.nan)
    chosen = np.full(n_dates, np.nan)
    selected = np.full(n_dates, np.nan)
    held = np.full((n_dates, n_assets), np.nan)
    count = np.zeros(n_grid)
    total = np.zeros(n_grid)
    total_sq = np.zeros(n_grid)
    history: List[np.ndarray] = []                      # realised rows, kept only for a trailing selection window
    positions: Optional[np.ndarray] = None              # (n_grid, n_assets) decided at the previous date
    previous_choice = -1                                # grid position chosen at the previous date

    for i in range(n_dates):
        # 1. returns of the positions decided at the previous date
        if positions is not None:
            active = positions != 0.0
            with np.errstate(invalid="ignore"):
                earned = np.where(active, positions * ret[i], 0.0).sum(axis=1)
            unknown = (active & ~np.isfinite(ret[i])).any(axis=1) | ~np.isfinite(positions).all(axis=1)
            earned = np.where(unknown, np.nan, earned)
            grid_ret[i] = earned
            if previous_choice >= 0:
                selected[i] = earned[previous_choice]
            # 2. running moments of every grid value
            ok = np.isfinite(earned)
            filled = np.where(ok, earned, 0.0)
            count += ok
            total += filled
            total_sq += filled * filled
            if selection_window is not None:
                history.append(earned)
                if len(history) > int(selection_window):
                    old = history.pop(0)
                    old_ok = np.isfinite(old)
                    old_filled = np.where(old_ok, old, 0.0)
                    count -= old_ok
                    total -= old_filled
                    total_sq -= old_filled * old_filled
        # 3. the choice of this date
        choice = -1
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = total / count
            variance = (total_sq - count * mean * mean) / (count - 1.0)
            sharpe = np.where((count >= min_periods) & (variance > 0.0), mean / np.sqrt(variance), np.nan)
        if np.isfinite(sharpe).any():
            best = float(np.nanmax(sharpe))
            with np.errstate(invalid="ignore"):                # equal within rounding is a tie: the smaller shrinkage
                tied = np.flatnonzero(sharpe >= best - 1e-12 * abs(best))
            choice = int(tied[np.argmin(grid_array[tied])])
        elif initial_shrinkage is not None:
            choice = grid_values.index(initial_shrinkage)
        if choice >= 0:
            chosen[i] = grid_values[choice]
        # 4. positions for the next bar, from data up to and including this date
        positions = None
        previous_choice = -1
        live = np.isfinite(sig[i])
        if live.sum() < 1:
            continue
        live_cols = columns[live]
        cov_now: Any = None
        if covariances is not None:
            cov_now = covariances.get(dates[i])
            if cov_now is None:
                continue
            if isinstance(cov_now, pd.DataFrame):
                cov_now = cov_now.reindex(index=live_cols, columns=live_cols).to_numpy(dtype=float)
            else:
                cov_now = np.asarray(cov_now, dtype=float)
                if cov_now.shape != (n_assets, n_assets):
                    raise ValueError(
                        f"The covariance of {dates[i]!r} has shape {cov_now.shape}, expected {(n_assets, n_assets)}."
                    )
                cov_now = cov_now[np.ix_(live, live)]
        else:
            if i + 1 < min_cov_periods:
                continue
            start = 0 if cov_window is None else max(0, i + 1 - int(cov_window))
            live = live & np.isfinite(ret[start : i + 1]).all(axis=0)      # complete return history in the window
            if live.sum() < 1:
                continue
            live_cols = columns[live]
            cov_now = cov_fn(ret_frame.iloc[start : i + 1].loc[:, live_cols])
            if isinstance(cov_now, pd.DataFrame):
                cov_now = cov_now.reindex(index=live_cols, columns=live_cols)
            cov_now = np.asarray(cov_now, dtype=float)
            if cov_now.shape != (int(live.sum()), int(live.sum())):
                raise ValueError(
                    f"cov_fn returned shape {cov_now.shape} at {dates[i]!r}, expected {(int(live.sum()),) * 2}."
                )
        if not np.all(np.isfinite(cov_now)):
            continue                                    # covariance unknown at this date: no position
        usable = np.diag(cov_now) > 0.0                 # an asset without variance cannot be optimized: left out
        if not usable.all():
            if not usable.any():
                continue
            cov_now = cov_now[np.ix_(usable, usable)]
            live = live.copy()
            live[np.flatnonzero(live)[~usable]] = False
            live_cols = columns[live]
        anchor_now: Any = anchor
        if anchor_series is not None:
            anchor_now = anchor_series.reindex(live_cols).fillna(0.0).to_numpy(dtype=float)
            if risk_aversion == "anchor" and float(anchor_now @ cov_now @ anchor_now) <= 0.0:
                no_anchor_risk += 1                     # nothing to match the risk of: no position
                continue
        block = np.zeros((n_grid, n_assets))
        for g, w in enumerate(grid_values):
            x = np.asarray(epo_weights(sig[i, live], cov_now, w, risk_aversion=risk_aversion, anchor=anchor_now))
            if vol_target is not None:
                vol = float(np.sqrt(max(float(x @ cov_now @ x), 0.0)))
                x = x * (float(vol_target) / vol) if vol > 0.0 else x
            block[g, live] = x
        positions = block
        previous_choice = choice
        if choice >= 0:
            held[i] = block[choice]

    if no_anchor_risk:
        warn(
            f"select_epo_shrinkage: on {no_anchor_risk} date(s) the anchor had no risk among the assets with a "
            "signal and a covariance, so risk_aversion='anchor' had nothing to match; those dates have no position.",
            RuntimeWarning, stacklevel=2,
        )
    return EPOSelection(
        shrinkage=pd.Series(chosen, index=dates, name="shrinkage"),
        returns=pd.Series(selected, index=dates, name="epo_selected"),
        grid_returns=pd.DataFrame(grid_ret, index=dates, columns=pd.Index(grid_values, name="shrinkage")),
        weights=pd.DataFrame(held, index=dates, columns=columns),
    )


# ---------------------------------------------------------------------------------------------------
# Optimizer class
# ---------------------------------------------------------------------------------------------------
class EnhancedPortfolioOptimizer(MeanVarianceOptimizer):
    """
    Enhanced Portfolio Optimization (Pedersen, Babu and Levine 2021) as a library optimizer.

    ``fit(returns)`` estimates the covariance with ``risk_estimator`` exactly as
    ``MeanVarianceOptimizer`` does and shrinks its correlations by ``shrinkage``;
    ``transform(signals, current_weights)`` then

    * with bounds (the default, long-only with a budget of one as in ``MeanVarianceOptimizer``):
      solves the parent's problem ``max mu'w - risk_aversion * w'S_w w - turnover_penalty * |w - w_prev|_1``
      under the parent's bounds and budget, with the shrunk covariance ``S_w`` in place of ``S``;
    * with ``min_weight=None`` and ``max_weight=None``: returns the closed form of the paper,
      ``S_w^-1 mu / (2 * risk_aversion)``, without bounds or budget. Use ``vol_target`` or
      ``normalize_weights=True`` of the base class to set its scale.

    Signals are handled as in the parent: missing or infinite values count as zero and ``ic`` turns a
    score into ``ic * volatility * score``.

    Parameters
    ----------
    shrinkage : float, default 0.75
        ``w`` in [0, 1]: correlations are multiplied by ``1 - w``. 0.75 is the value Pedersen, Babu
        and Levine report as having "worked well" in several of their applications (momentum signals
        on futures and on industry portfolios); it is their number, not a result measured with this
        library. Choose it on your own data with :func:`select_epo_shrinkage`. 0 is the plain
        mean-variance optimizer.
    anchor : "none", "equal_weight", "inverse_volatility", "inverse_variance" or pd.Series, default "none"
        Anchor portfolio ``a`` of the anchored EPO. The expected returns handed to the optimizer
        become ``(1 - w) mu + 2 * risk_aversion * w * V a`` (equation 18 in the library's units), so
        ``w = 1`` without binding constraints gives the anchor. Named anchors sum to ``budget``; a
        Series is aligned to the assets of each fit and assets it does not list get an anchor weight
        of zero.
    match_anchor_risk : bool, default False
        With an anchor, choose the risk aversion of the signal part by the paper's equation 21, so
        that the signal portfolio ``S_w^-1 mu / gamma`` has the variance of the anchor (equation 22),
        instead of ``gamma = 2 * risk_aversion``. Use it when signals are scores without a unit.
    risk_aversion, turnover_penalty, max_weight, min_weight, budget, dollar_neutral, fully_invested,
    risk_estimator, solver, ic, **kwargs
        As in :class:`MeanVarianceOptimizer` (``kwargs`` reach ``PortfolioOptimizerBase``:
        ``window_size``, ``risk_estimator_params``, ``vol_target``, ``ann_factor``, ``leverage``,
        ``normalize_weights``, ``max_leverage``). ``min_weight=None`` together with ``max_weight=None``
        selects the unconstrained closed form; it cannot be combined with ``dollar_neutral``,
        ``fully_invested`` or a turnover penalty.

    Attributes
    ----------
    epo_covariance_ : pd.DataFrame
        The shrunk covariance of the last fit.
    anchor_weights_ : pd.Series or None
        The anchor used in the last ``transform``.
    effective_risk_aversion_ : float
        The paper's ``gamma`` of the last ``transform``: ``2 * risk_aversion``, or the value of
        equation 21 with ``match_anchor_risk``.

    Notes
    -----
    ``risk_aversion`` here is half the paper's ``gamma`` because the library's objective has no
    factor 1/2. ``estimators["cov_matrix"]`` stays the unshrunk estimate, so the volatility target of
    the base class measures risk with the risk model and not with the shrunk matrix; the shrunk
    matrix is in ``estimators["epo_cov_matrix"]``.

    The bounded problem has no closed form and is not treated in the paper: the shrunk covariance is
    the only change to the parent's optimization.
    """

    VALID_ANCHORS = ("none",) + _ANCHOR_NAMES

    def __init__(
        self,
        shrinkage: float = 0.75,
        anchor: Union[str, pd.Series] = "none",
        match_anchor_risk: bool = False,
        risk_aversion: float = 1.0,
        turnover_penalty: float = 0.0,
        max_weight: Optional[float] = 1.0,
        min_weight: Optional[float] = 0.0,
        budget: float = 1.0,
        dollar_neutral: bool = False,
        fully_invested: bool = False,
        risk_estimator: str = "ledoit_wolf",
        solver: Optional[str] = None,
        ic: Optional[float] = None,
        **kwargs: Any,
    ):
        shrinkage = _check_shrinkage(shrinkage)
        if isinstance(anchor, str):
            if anchor not in self.VALID_ANCHORS:
                raise ValueError(f"anchor must be one of {self.VALID_ANCHORS} or a pd.Series of weights, got {anchor!r}.")
        elif isinstance(anchor, pd.Series):
            if not anchor.index.is_unique:
                raise ValueError("anchor has duplicated asset labels.")
        elif anchor is None:
            anchor = "none"
        else:
            raise TypeError(f"anchor must be a string or a pd.Series of weights, got {type(anchor).__name__}.")
        has_anchor = not (isinstance(anchor, str) and anchor == "none")
        if match_anchor_risk and not has_anchor:
            raise ValueError("match_anchor_risk=True needs an anchor portfolio.")
        if (min_weight is None) != (max_weight is None):
            raise ValueError(
                "Give both min_weight and max_weight, or set both to None for the unconstrained closed form; "
                f"got min_weight={min_weight!r}, max_weight={max_weight!r}."
            )
        unconstrained = min_weight is None
        if unconstrained:
            blocked = [
                name
                for name, on in (
                    ("dollar_neutral", bool(dollar_neutral)),
                    ("fully_invested", bool(fully_invested)),
                    ("turnover_penalty", float(turnover_penalty) != 0.0),
                )
                if on
            ]
            if blocked:
                raise ValueError(
                    f"The unconstrained closed form (min_weight=None, max_weight=None) cannot honour {blocked}; "
                    "give weight bounds to use the solver."
                )
            min_weight, max_weight = -np.inf, np.inf

        super().__init__(
            risk_aversion=risk_aversion,
            turnover_penalty=turnover_penalty,
            max_weight=max_weight,
            min_weight=min_weight,
            budget=budget,
            dollar_neutral=dollar_neutral,
            fully_invested=fully_invested,
            risk_estimator=risk_estimator,
            solver=solver,
            ic=ic,
            **kwargs,
        )
        self.name = "EnhancedPortfolioOptimizer"
        self.description = (
            "Enhanced Portfolio Optimization (Pedersen, Babu, Levine 2021): mean-variance with correlations "
            "shrunk toward zero, optional anchor portfolio."
        )
        self.shrinkage = shrinkage
        self.anchor = anchor
        self.match_anchor_risk = bool(match_anchor_risk)
        self.unconstrained = bool(unconstrained)

        self.epo_covariance_: Optional[pd.DataFrame] = None
        self.anchor_weights_: Optional[pd.Series] = None
        self.effective_risk_aversion_: Optional[float] = None

    def _compute_estimators(self, returns: pd.DataFrame) -> Dict[str, Any]:
        estimators = super()._compute_estimators(returns)
        cov = estimators["cov_matrix_np"]
        shrunk = (1.0 - self.shrinkage) * cov
        np.fill_diagonal(shrunk, np.diag(cov))
        assets = estimators["assets"]
        estimators["epo_cov_matrix_np"] = shrunk
        estimators["epo_cov_matrix"] = pd.DataFrame(shrunk, index=assets, columns=assets)
        self.epo_covariance_ = estimators["epo_cov_matrix"]
        return estimators

    def _anchor_vector(self, assets: List[Any], variances: np.ndarray) -> Optional[np.ndarray]:
        if isinstance(self.anchor, pd.Series):
            aligned = self.anchor.reindex(assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            return aligned.to_numpy(dtype=float)
        if self.anchor == "none":
            return None
        return _named_anchor(self.anchor, variances, budget=self.budget)

    def _compute_weights(
        self,
        estimators: Dict[str, Any],
        signals: Optional[pd.Series],
        current_weights: Optional[pd.Series],
    ) -> pd.Series:
        n_assets = estimators["n_assets"]
        assets = estimators["assets"]
        cov = estimators.get("cov_matrix_np", np.asarray(estimators["cov_matrix"], dtype=float))
        shrunk = estimators.get("epo_cov_matrix_np")
        if shrunk is None:
            shrunk = (1.0 - self.shrinkage) * cov
            np.fill_diagonal(shrunk, np.diag(cov))
        variances = np.maximum(np.diag(cov), 0.0)

        # Expected returns from the signals, as MeanVarianceOptimizer builds them
        if signals is None:
            exp_ret = np.zeros(n_assets, dtype=float)
        else:
            raw = signals.reindex(assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
            exp_ret = self.ic * np.sqrt(variances) * raw if self.ic is not None else raw

        anchor = self._anchor_vector(assets, variances)
        self.anchor_weights_ = None if anchor is None else pd.Series(anchor, index=assets, name="anchor")
        gamma: Optional[float] = 2.0 * self.risk_aversion       # the paper's gamma for the library's objective
        if anchor is not None and self.match_anchor_risk:
            gamma = None
            if float(anchor @ cov @ anchor) <= 0.0:
                warn(
                    f"{self.name}: the anchor has no weight on the fitted assets, so match_anchor_risk cannot "
                    "be applied; risk_aversion is used instead.",
                    RuntimeWarning,
                )
                gamma = 2.0 * self.risk_aversion
        closed_form, gamma_used, rhs = _epo_solution(exp_ret, cov, shrunk, self.shrinkage, gamma, anchor)
        self.effective_risk_aversion_ = float(gamma_used)

        if self.unconstrained:
            return pd.Series(closed_form, index=assets, dtype=float)

        # Bounded: the parent's solver with the shrunk covariance. Its unconstrained optimum for expected
        # returns e is S_w^-1 e / (2 * risk_aversion), so e = 2 * risk_aversion * rhs reproduces the EPO.
        # Without an anchor e is the expected return itself.
        effective = pd.Series(exp_ret if anchor is None else 2.0 * self.risk_aversion * rhs, index=assets, dtype=float)
        shrunk_estimators = dict(estimators)
        shrunk_estimators["cov_matrix_np"] = shrunk
        shrunk_estimators["cov_matrix"] = pd.DataFrame(shrunk, index=assets, columns=assets)
        saved_ic = self.ic
        self.ic = None                                   # already applied above; the parent would apply it again
        try:
            return super()._compute_weights(shrunk_estimators, effective, current_weights)
        finally:
            self.ic = saved_ic
