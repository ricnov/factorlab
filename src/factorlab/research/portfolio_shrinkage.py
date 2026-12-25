"""
Portfolio shrinkage: mean-variance portfolios shrunk for out-of-sample performance, not for the
accuracy of the covariance matrix.

The sample mean-variance (Markowitz) portfolio ``S^-1 m`` puts its largest weights on the directions
whose variance is estimated to be smallest, which are the directions estimated worst. With ``N``
assets (or factors) and ``T`` observations of comparable size its out-of-sample Sharpe ratio falls far
below the in-sample one. The methods of this module shrink the portfolio and choose the amount of
shrinkage by a criterion of out-of-sample portfolio performance:

``ridge_loo_returns(returns, ridge_grid)``
    For every ridge penalty ``z`` the return, at each date ``t``, of the ridge portfolio
    ``(S + z I)^-1 m`` estimated without date ``t``: leave-one-out returns, in closed form from one
    eigendecomposition.
``upsa_weights(returns, ridge_grid=None, ...)``
    Universal Portfolio Shrinkage (Kelly, Malamud, Pourmohammadi and Trojani): the portfolio
    ``sum_i a_i (S + z_i I)^-1 m`` with non-negative mixture weights ``a`` that maximise the
    leave-one-out mean-variance utility. A mixture of ridges is a nonlinear shrinkage of the
    eigenvalues of ``S``; the function returns the portfolio, the mixture and the shrunk eigenvalues.
``default_ridge_grid(returns, n_ridge=10, pad=10.0)``
    Log-spaced penalties that cover the non-zero sample eigenvalues with a margin on both sides.
``avg_upsa_mixture(returns, ridge_grid=None, window=120, ...)``
    AvgUPSA (Ruelloux, Bongiorno and Challet): the mixture of each rolling calibration and its
    average over all calibrations so far, which is less noisy than the latest one.
``three_fund_rule(returns, risk_aversion, rule="shrinkage")``
    Lassance, Vanderveken and Vrins (2024): the combination of the sample mean-variance portfolio,
    the equal-weight portfolio and cash that maximises expected out-of-sample utility under i.i.d.
    normal returns, with estimated coefficients. Also the Tu-Zhou constrained rule.
``walk_forward_portfolios(returns, methods=..., window=120, ...)``
    One causal walk-forward comparison of equal weight, Markowitz, the best single ridge, UPSA,
    AvgUPSA and the three-fund rule on a ``T x N`` frame of asset or factor returns.

Sources and what could be checked
---------------------------------
* UPSA. The text of the paper could not be opened (the NBER, SSRN and journal pages refuse
  automated downloads). The implementation follows the authors' public code (GitHub repository
  ``Universal_Portfolio_Shrinkage``, package ``universal-upsa`` version 0.2.0, MIT licence), which was
  read, and whose README states which choices are the paper's: the uncentred second moment
  ``S = F'F / T``, leave-one-out validation, mixture weights constrained to be non-negative only
  (no sum-to-one), and a final scaling that keeps the trace of the eigenvalues. Nothing is copied
  verbatim; the formulas are re-derived below and checked against refits in the tests.
* AvgUPSA. Ruelloux, Bongiorno and Challet (arXiv 2511.10478), equations 4 and 6, read in full.
  Their Average Oracle pre-filter is not implemented.
* Three-fund rule. Read in chapter 2 and section 3.E.2 of R. Vanderveken's doctoral thesis
  (UCLouvain, 2025), which reproduces the article; the journal's typeset version was not opened.
  The two adjusted estimators were checked against the page image of the thesis (equations 3.72 and
  3.74), not only its text extraction.

Deviations are listed in the docstring of each function.

References
----------
Kelly, B., Malamud, S., Pourmohammadi, M. and Trojani, F. (2026). "Universal Portfolio Shrinkage."
    Review of Financial Studies (NBER working paper 32004, 2024).
Ruelloux, P., Bongiorno, C. and Challet, D. (2025). "Noise-proofing Universal Portfolio Shrinkage."
    arXiv 2511.10478.
Lassance, N., Vanderveken, R. and Vrins, F. (2024). "On the Combination of Naive and Mean-Variance
    Portfolio Strategies." Journal of Business & Economic Statistics 42(3), 875-889.
Kan, R. and Zhou, G. (2007). "Optimal Portfolio Choice with Parameter Uncertainty." Journal of
    Financial and Quantitative Analysis 42(3), 621-656.
Tu, J. and Zhou, G. (2011). "Markowitz Meets Talmud: A Combination of Sophisticated and Naive
    Diversification Strategies." Journal of Financial Economics 99(1), 204-215.
Kan, R. and Wang, X. (2023). "Optimal Portfolio Choice with Unknown Benchmark Efficiency."
    Management Science, doi 10.1287/mnsc.2021.01767 (the adjusted estimator of the Sharpe-ratio gap
    that Lassance et al. use).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union
from warnings import warn

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, nnls
from scipy.special import betainc, betaln, hyp2f1

__all__ = [
    "WALK_FORWARD_METHODS",
    "ThreeFundResult",
    "UPSAResult",
    "avg_upsa_mixture",
    "default_ridge_grid",
    "ridge_loo_returns",
    "three_fund_rule",
    "upsa_weights",
    "walk_forward_portfolios",
]

# Methods of the walk-forward harness, in the default column order.
WALK_FORWARD_METHODS: Tuple[str, ...] = ("equal_weight", "markowitz", "ridge", "upsa", "avg_upsa", "three_fund")

# Methods whose scale is arbitrary (a mean-variance portfolio is defined up to the risk aversion).
_FREE_SCALE = ("markowitz", "ridge", "upsa", "avg_upsa")

# Eigenvalues below this fraction of the largest one are treated as zero.
_RCOND = 1e-12

ArrayOrFrame = Union[np.ndarray, pd.DataFrame]


class _SharedFrames(dict):
    """
    Dict of frames for ``DataFrame.attrs``: shared on copy and compared by identity.

    pandas deep-copies ``attrs`` on most operations and compares them with ``==`` in ``concat``; a
    plain dict of DataFrames is slow in the first case and raises in the second.
    """

    def __copy__(self) -> "_SharedFrames":
        return self

    def __deepcopy__(self, memo: Dict[int, Any]) -> "_SharedFrames":
        return self

    def __eq__(self, other: object) -> bool:
        return self is other

    def __ne__(self, other: object) -> bool:
        return self is not other

    __hash__ = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------------------------------
def _as_panel(returns: Any, what: str = "returns", min_rows: int = 2) -> Tuple[np.ndarray, pd.Index, pd.Index]:
    """Dense float copy of a complete T x N panel, with its row and column labels."""
    if isinstance(returns, pd.DataFrame):
        index, columns = returns.index, returns.columns
        if not columns.is_unique:
            raise ValueError(f"{what} has duplicated column labels.")
    elif isinstance(returns, np.ndarray):
        if returns.ndim != 2:
            raise ValueError(f"{what} must be two-dimensional (T x N), got {returns.ndim} dimension(s).")
        index, columns = pd.RangeIndex(returns.shape[0]), pd.RangeIndex(returns.shape[1])
    else:
        raise TypeError(f"{what} must be a DataFrame or a 2-D array of T x N returns, got {type(returns).__name__}.")
    try:
        values = np.array(returns, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{what} must be numeric.") from exc
    if values.shape[0] < min_rows or values.shape[1] < 1:
        raise ValueError(f"{what} needs at least {min_rows} rows and one column, got shape {values.shape}.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{what} contains NaN or infinite values; pass complete rows and columns.")
    return values, index, columns


def _check_grid(ridge_grid: Any) -> np.ndarray:
    try:
        grid = np.array(ridge_grid, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise TypeError("ridge_grid must be a sequence of positive numbers.") from exc
    if grid.size == 0:
        raise ValueError("ridge_grid is empty.")
    if not np.all(np.isfinite(grid)) or np.any(grid <= 0.0):
        bad = float(grid[~(np.isfinite(grid) & (grid > 0.0))][0])
        raise ValueError(f"ridge_grid must hold finite, strictly positive penalties, got {bad!r}.")
    if len(np.unique(grid)) != grid.size:
        raise ValueError("ridge_grid has duplicated penalties.")
    return grid


def _check_positive_int(value: Any, what: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{what} must be an integer, got {value!r}.")
    if int(value) < minimum:
        raise ValueError(f"{what} must be at least {minimum}, got {value}.")
    return int(value)


# ---------------------------------------------------------------------------------------------------
# Ridge portfolios and their leave-one-out returns
# ---------------------------------------------------------------------------------------------------
class _Spectrum(NamedTuple):
    eigenvalues: np.ndarray     # (r,) eigenvalues of F'F / T, largest first, r = min(T, N)
    vectors: np.ndarray         # (N, r) eigenvectors
    scores: np.ndarray          # (T, r) F @ vectors
    mean: np.ndarray            # (r,) vectors' @ sample mean


def _spectrum(f: np.ndarray) -> _Spectrum:
    """Eigen-system of the uncentred second moment ``F'F / T`` from a thin SVD (works for N > T)."""
    t = f.shape[0]
    u, s, vt = np.linalg.svd(f / np.sqrt(t), full_matrices=False)
    scores = u * (s * np.sqrt(t))
    return _Spectrum(s * s, vt.T, scores, scores.sum(axis=0) / t)


def _ridge_tables(spec: _Spectrum, grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    For every penalty: inverse shrunk eigenvalues, portfolio coordinates and leave-one-out returns.

    Returns ``inverse`` (r, L) with entries ``1 / (lambda_k + z_i)``, ``coef`` (r, L) such that the
    ridge portfolios are ``vectors @ coef``, and ``loo`` (T, L).
    """
    t = spec.scores.shape[0]
    inverse = 1.0 / (spec.eigenvalues[:, None] + grid[None, :])
    coef = spec.mean[:, None] * inverse
    fitted = spec.scores @ coef                                  # R_t(z) = F_t' (S + z)^-1 m
    leverage = (spec.scores * spec.scores) @ inverse / t         # psi_t(z) = F_t' (S + z)^-1 F_t / T
    with np.errstate(divide="ignore", invalid="ignore"):
        loo = (fitted - leverage) / (1.0 - leverage)
    return inverse, coef, loo


def default_ridge_grid(returns: ArrayOrFrame, n_ridge: int = 10, pad: float = 10.0) -> np.ndarray:
    """
    Ridge penalties that cover the non-zero eigenvalues of the sample second moment.

    ``n_ridge`` log-spaced values from ``lambda_min / pad`` to ``lambda_max * pad``, where
    ``lambda_min`` and ``lambda_max`` are the smallest and the largest eigenvalue of ``F'F / T`` above
    the numerical rank threshold (``max(T, N) * eps * lambda_max``). This is the default of the
    authors' package (10 points, margin 10).

    Parameters
    ----------
    returns : (T, N) DataFrame or array
        Complete panel of returns.
    n_ridge : int, default 10
        Number of penalties, at least 2.
    pad : float, default 10.0
        Margin factor on both sides, at least 1.

    Returns
    -------
    np.ndarray
        Increasing penalties, in the squared units of the returns.

    Notes
    -----
    A penalty far below an eigenvalue leaves it almost untouched and one far above flattens it, so a
    grid inside this range can express shrinkage anywhere between none and complete. Ruelloux,
    Bongiorno and Challet (2025) report that on 153 monthly factor returns the out-of-sample Sharpe
    ratio of UPSA depends on the lower end of the grid and improves when it is raised; when ``T`` is
    close to ``N`` the smallest eigenvalue is tiny and so is the lower end given here. Pass your own
    grid to control it.
    """
    f, _, _ = _as_panel(returns)
    n_ridge = _check_positive_int(n_ridge, "n_ridge", minimum=2)
    if not np.isfinite(float(pad)) or float(pad) < 1.0:
        raise ValueError(f"pad must be at least 1, got {pad!r}.")
    eigenvalues = _spectrum(f).eigenvalues
    top = float(eigenvalues.max())
    positive = eigenvalues[eigenvalues > max(f.shape) * np.finfo(float).eps * top]
    if top <= 0.0 or positive.size == 0:
        raise ValueError("returns are all zero: there is no eigenvalue to build a ridge grid from.")
    return np.logspace(np.log10(positive.min() / float(pad)), np.log10(top * float(pad)), n_ridge)


def ridge_loo_returns(returns: ArrayOrFrame, ridge_grid: Sequence[float]) -> pd.DataFrame:
    """
    Leave-one-out returns of the ridge portfolios ``(S + z I)^-1 m``, in closed form.

    With ``F`` the ``T x N`` returns, ``m = F'1 / T`` and ``S = F'F / T`` (second moment, not
    centred), the portfolio estimated without row ``t`` is

        ``pi_(-t)(z) = (S - F_t F_t' / T + z I)^-1 (m - F_t / T)``

    and its return on the row left out is

        ``F_t' pi_(-t)(z) = (R_t(z) - psi_t(z)) / (1 - psi_t(z))``,

    with ``R_t(z) = F_t' (S + z I)^-1 m`` (the in-sample return) and
    ``psi_t(z) = F_t' (S + z I)^-1 F_t / T``. This follows from the Sherman-Morrison formula:
    with ``A = S + z I``, ``(A - F_t F_t'/T)^-1 = A^-1 + A^-1 F_t F_t' A^-1 / (T (1 - psi_t))``.

    Parameters
    ----------
    returns : (T, N) DataFrame or array
        Complete panel of (excess) returns; ``N`` may exceed ``T``.
    ridge_grid : sequence of float
        Strictly positive penalties ``z``.

    Returns
    -------
    pd.DataFrame
        ``T`` rows (index of ``returns``) and one column per penalty.

    Notes
    -----
    The fit without row ``t`` keeps the divisor ``T``. This is the ridge portfolio of the other
    ``T - 1`` rows computed from their own mean and second moment (divisor ``T - 1``) at the penalty
    ``z T / (T - 1)``: both are ``(sum_s F_s F_s' + z T I)^-1 sum_s F_s`` over ``s != t``. The formula
    is the one in the authors' package (``_calculate_loo_returns``); the derivation above was redone
    independently and the tests compare it with ``T`` refits.

    ``psi_t < 1`` for every ``z > 0``, but when ``N >= T`` and ``z`` is far below the eigenvalues it
    is close to one and the leave-one-out return is very large: such penalties interpolate the sample.
    """
    f, index, _ = _as_panel(returns)
    grid = _check_grid(ridge_grid)
    _, _, loo = _ridge_tables(_spectrum(f), grid)
    return pd.DataFrame(loo, index=index, columns=pd.Index(grid, name="ridge"))


def _nnls(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Non-negative least squares, with a bounded-variable fallback if the active-set solver gives up."""
    try:
        return nnls(a, b, maxiter=max(50 * a.shape[1], 500))[0]
    except RuntimeError:
        warn("The non-negative least squares solver did not converge; a bounded least-squares solver is used.",
             RuntimeWarning, stacklevel=3)
        return np.maximum(lsq_linear(a, b, bounds=(0.0, np.inf), method="bvls").x, 0.0)


def _mixture(loo: np.ndarray, sum_to_one: bool) -> np.ndarray:
    """
    Mixture weights ``a >= 0`` maximising ``a'mean - a'M a / 2`` for the leave-one-out returns ``loo``.

    ``mean`` and ``M`` are the mean and the second moment of the columns, so the objective is
    ``-|loo @ a - 1|^2 / (2T)`` up to a constant: a non-negative least-squares regression of a column
    of ones on the leave-one-out returns. Columns are scaled to unit norm for the solver. Penalties
    whose leave-one-out returns are not finite get zero weight.
    """
    n_obs, n_grid = loo.shape
    norms = np.sqrt(np.sum(np.where(np.isfinite(loo), loo, 0.0) ** 2, axis=0))
    usable = np.isfinite(loo).all(axis=0) & (norms > 0.0)
    alpha = np.zeros(n_grid)
    if not usable.any():
        return alpha
    a = loo[:, usable] / norms[usable]
    ones = np.ones(n_obs)
    if not sum_to_one:
        alpha[usable] = _nnls(a, ones) / norms[usable]
        return alpha
    # On the simplex the target is 1 = 1 * sum(alpha), so |loo @ alpha - 1|^2 = |(loo - 1) @ alpha|^2: the
    # point nearest to the origin in the convex hull of the columns of D = loo - 1. One non-negative
    # least-squares problem solves it exactly (Lawson & Hanson 1974, ch. 23): minimise
    # |D y|^2 + (sum(y) - 1)^2 over y >= 0 and rescale. Its optimality conditions are
    # D_i'D y >= 1 - sum(y), with equality where y_i > 0, which are those of the constrained problem for
    # alpha = y / sum(y) with multiplier (1 - sum(y)) / sum(y); and sum(y) > 0, because at y = 0 every
    # coordinate lowers the objective.
    stacked = np.vstack([loo[:, usable] - 1.0, np.ones((1, a.shape[1]))])
    scale = np.sqrt(np.sum(stacked ** 2, axis=0))
    y = _nnls(stacked / scale, np.concatenate([np.zeros(n_obs), [1.0]])) / scale
    total = float(y.sum())
    if total > 0.0 and np.isfinite(total):
        alpha[usable] = y / total
    else:                                            # cannot happen for a finite problem; stay on the simplex
        alpha[np.flatnonzero(usable)[np.argmax(norms[usable])]] = 1.0
    return alpha


class UPSAResult(NamedTuple):
    """
    Result of :func:`upsa_weights`.

    Attributes
    ----------
    weights : pd.Series
        Portfolio weights on the assets (index = columns of the returns).
    mixture : pd.Series
        Weight of each ridge portfolio (index = ridge penalties), non-negative.
    eigenvalues : pd.DataFrame
        One row per principal component of the sample second moment, largest first, with columns
        ``sample`` (the eigenvalue) and ``shrunk`` (the eigenvalue of the covariance the portfolio
        implies, ``1 / (scale * sum_i a_i / (sample + z_i))``). NaN when the mixture is all zero.
    details : dict
        ``scale`` (the factor applied to ``sum_i a_i pi_i``), ``loo_sharpe`` (Series: mean over root
        mean square of each ridge's leave-one-out returns), ``best_ridge`` (the penalty with the
        highest of them), ``loo_utility`` (the maximised objective), ``n_obs`` and ``n_assets``.
    """

    weights: pd.Series
    mixture: pd.Series
    eigenvalues: pd.DataFrame
    details: Dict[str, Any]


def _loo_sharpe(loo: np.ndarray) -> np.ndarray:
    """Mean over root mean square of each column (NaN where undefined)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = loo.mean(axis=0) / np.sqrt((loo * loo).mean(axis=0))
    return np.where(np.isfinite(ratio), ratio, np.nan)


def _best_ridge(loo: np.ndarray) -> int:
    """Position of the penalty with the highest leave-one-out ratio (the first one if none is defined)."""
    ratio = _loo_sharpe(loo)
    return int(np.nanargmax(ratio)) if np.isfinite(ratio).any() else 0


def _combine(
    spec: _Spectrum, inverse: np.ndarray, coef: np.ndarray, alpha: np.ndarray, normalize: str
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Portfolio of a mixture, the shrunk eigenvalues it implies and the scale applied."""
    raw = spec.vectors @ (coef @ alpha)
    shrunk_inverse = inverse @ alpha                              # f(lambda_k) = sum_i a_i / (lambda_k + z_i)
    if not np.all(shrunk_inverse > 0.0):
        return np.zeros_like(raw), np.full(len(spec.eigenvalues), np.nan), np.nan
    scale = 1.0
    if normalize == "trace":
        total = float(spec.eigenvalues.sum())
        scale = float(np.sum(1.0 / shrunk_inverse)) / total if total > 0.0 else np.nan
    return raw * scale, 1.0 / (scale * shrunk_inverse), scale


def upsa_weights(
    returns: ArrayOrFrame,
    ridge_grid: Optional[Sequence[float]] = None,
    mixture: Optional[Sequence[float]] = None,
    sum_to_one: bool = False,
    normalize: str = "trace",
    n_ridge: int = 10,
    grid_pad: float = 10.0,
) -> UPSAResult:
    """
    Universal Portfolio Shrinkage (UPSA) of Kelly, Malamud, Pourmohammadi and Trojani.

    1. ``m = F'1 / T``, ``S = F'F / T`` (uncentred), ``S = V diag(lambda) V'``.
    2. Ridge portfolios ``pi_i = (S + z_i I)^-1 m`` for the penalties ``z_1 .. z_L``.
    3. Their leave-one-out returns (:func:`ridge_loo_returns`), with mean ``mu_loo`` (L) and second
       moment ``M_loo`` (L x L).
    4. Mixture ``a = argmax a'mu_loo - a'M_loo a / 2`` subject to ``a >= 0``.
    5. Portfolio ``sum_i a_i pi_i = V diag(f(lambda)) V' m`` with ``f(lambda) = sum_i a_i / (lambda + z_i)``:
       each sample eigenvalue ``lambda`` is replaced by ``1 / f(lambda)``.
    6. ``normalize="trace"``: the portfolio is multiplied by ``sum_k (1 / f(lambda_k)) / sum_k lambda_k``,
       after which the shrunk eigenvalues sum to the sample ones and the result no longer depends on
       the overall size of ``a``.

    Parameters
    ----------
    returns : (T, N) DataFrame or array
        Complete panel of excess returns of assets or factors, ``T >= 2``. ``N`` may exceed ``T``.
    ridge_grid : sequence of float, optional
        Strictly positive penalties. Default :func:`default_ridge_grid` with ``n_ridge`` and ``grid_pad``.
    mixture : sequence of float, optional
        Use these mixture weights (one per penalty, non-negative) instead of estimating them: this is
        how the averaged mixture of AvgUPSA (:func:`avg_upsa_mixture`) is applied to a window.
    sum_to_one : bool, default False
        Also require ``sum(a) = 1`` (equation 4 of Ruelloux, Bongiorno and Challet). The authors'
        package states that the paper imposes non-negativity only, which is the default here.
    normalize : "trace" or "none", default "trace"
        "trace" as in step 6 (the authors' package calls it the paper's normalisation). "none" returns
        ``sum_i a_i pi_i``, whose size is the one the leave-one-out utility prefers for a risk aversion
        of one.
    n_ridge, grid_pad : int, float
        Size and margin of the default grid.

    Returns
    -------
    UPSAResult
        ``weights``, ``mixture``, ``eigenvalues`` and ``details``.

    Notes
    -----
    Step 4 is solved exactly as a non-negative least-squares regression of a column of ones on the
    leave-one-out returns (the two objectives differ by a constant); the authors' package uses a
    quadratic-programming solver for the same problem. With one penalty the portfolio is that ridge
    portfolio (times ``(sum lambda + r z) / sum lambda`` under "trace", ``r = min(T, N)``).

    If no ridge portfolio has a positive leave-one-out mean the best mixture is zero: the weights are
    then all zero (no position), the shrunk eigenvalues are NaN and a RuntimeWarning is raised.

    Deviations: the moments are not centred (as in the authors' code; Ruelloux et al. write a centred
    covariance). With ``N > T`` only the ``T`` components with data are listed in ``eigenvalues`` and
    enter the trace, as in the authors' code; the portfolio has no weight in the other directions.
    """
    f, _, columns = _as_panel(returns)
    if normalize not in ("trace", "none"):
        raise ValueError(f"normalize must be 'trace' or 'none', got {normalize!r}.")
    grid = default_ridge_grid(f, n_ridge=n_ridge, pad=grid_pad) if ridge_grid is None else _check_grid(ridge_grid)
    spec = _spectrum(f)
    inverse, coef, loo = _ridge_tables(spec, grid)
    if mixture is None:
        alpha = _mixture(loo, bool(sum_to_one))
    else:
        alpha = np.array(mixture, dtype=float).reshape(-1)
        if alpha.shape[0] != grid.shape[0]:
            raise ValueError(f"mixture has {alpha.shape[0]} entries for {grid.shape[0]} ridge penalties.")
        if not np.all(np.isfinite(alpha)) or np.any(alpha < 0.0):
            raise ValueError("mixture must hold finite, non-negative weights.")
    weights, shrunk, scale = _combine(spec, inverse, coef, alpha, normalize)
    if not np.any(alpha > 0.0):
        warn(
            "UPSA: no ridge portfolio has a positive leave-one-out mean return, so the mixture is zero and "
            "the portfolio holds nothing.",
            RuntimeWarning,
            stacklevel=2,
        )
    used = alpha > 0.0
    fitted = loo[:, used] @ alpha[used]                           # leave-one-out returns of the mixture
    utility = float(fitted.mean() - 0.5 * np.mean(fitted * fitted)) if used.any() else 0.0
    ratio = _loo_sharpe(loo)
    index = pd.Index(grid, name="ridge")
    details: Dict[str, Any] = {
        "scale": float(scale),
        "loo_sharpe": pd.Series(ratio, index=index, name="loo_sharpe"),
        "best_ridge": float(grid[_best_ridge(loo)]),
        "loo_utility": utility,
        "n_obs": int(f.shape[0]),
        "n_assets": int(f.shape[1]),
    }
    eigenvalues = pd.DataFrame(
        {"sample": spec.eigenvalues, "shrunk": shrunk}, index=pd.RangeIndex(len(spec.eigenvalues), name="component")
    )
    return UPSAResult(
        weights=pd.Series(weights, index=columns, name="upsa_weight"),
        mixture=pd.Series(alpha, index=index, name="mixture"),
        eigenvalues=eigenvalues,
        details=details,
    )


def _rebalance_positions(
    n_rows: int, window: Optional[int], step: int, min_periods: Optional[int], need_next: bool
) -> Tuple[List[int], int]:
    """Row positions at which a portfolio is fitted, and the resolved ``min_periods``."""
    if window is not None:
        window = _check_positive_int(window, "window", minimum=2)
    step = _check_positive_int(step, "step")
    if min_periods is None:
        if window is None:
            raise ValueError("Give min_periods when window is None (expanding window).")
        min_periods = window
    min_periods = _check_positive_int(min_periods, "min_periods", minimum=2)
    if window is not None and min_periods > window:
        raise ValueError(f"min_periods ({min_periods}) cannot exceed window ({window}).")
    last = n_rows - 1 if need_next else n_rows
    return list(range(min_periods - 1, last, step)), min_periods


def _shares(alpha: np.ndarray) -> np.ndarray:
    total = float(alpha.sum())
    return alpha / total if total > 0.0 else np.zeros_like(alpha)


def avg_upsa_mixture(
    returns: pd.DataFrame,
    ridge_grid: Optional[Sequence[float]] = None,
    window: Optional[int] = 120,
    step: int = 1,
    min_periods: Optional[int] = None,
    sum_to_one: bool = False,
    n_ridge: int = 10,
    grid_pad: float = 10.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    UPSA mixture weights of every rolling calibration and their running average (AvgUPSA).

    Ruelloux, Bongiorno and Challet (2025) observe that the UPSA mixture concentrates on one or two
    penalties and jumps from one calibration to the next, and replace it at date ``t`` by the mean of
    the mixtures of all calibrations up to and including ``t`` (their equation 6). Row ``t`` of both
    outputs uses the rows of ``returns`` up to and including ``t`` only.

    Parameters
    ----------
    returns : pd.DataFrame
        Complete ``T x N`` panel, sorted by date.
    ridge_grid : sequence of float, optional
        Penalties, the same for all calibrations (an average over different grids has no meaning).
        Default: :func:`default_ridge_grid` of the first calibration window, then kept.
    window : int or None, default 120
        Rows per calibration (the last ``window`` rows); None for an expanding window.
    step : int, default 1
        Rows between calibrations.
    min_periods : int, optional
        Rows needed for the first calibration. Default ``window``.
    sum_to_one, n_ridge, grid_pad
        As in :func:`upsa_weights`.

    Returns
    -------
    average : pd.DataFrame
        Calibration dates x penalties: the averaged mixture as of each date. Pass a row to
        ``upsa_weights(window_returns, ridge_grid, mixture=row)`` for the AvgUPSA portfolio.
    mixture : pd.DataFrame
        The mixture of each single calibration, as :func:`upsa_weights` estimates it.

    Notes
    -----
    Deviation: each mixture is divided by its sum before it enters the average, so that every
    calibration counts the same. In the paper the mixtures sum to one by constraint, and with
    ``sum_to_one=True`` this step changes nothing. Without the constraint (the default, as in Kelly
    et al.) the size of a mixture is the leverage the leave-one-out utility prefers, which varies a
    lot over time and would otherwise decide which dates dominate the average. Under the trace
    normalisation of :func:`upsa_weights` the size of the mixture does not affect the portfolio.
    A calibration whose mixture is zero enters as zeros.
    """
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a DataFrame of dates x assets.")
    f, index, _ = _as_panel(returns)
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("returns must have a unique, increasing index.")
    positions, _ = _rebalance_positions(len(index), window, step, min_periods, need_next=False)
    if not positions:
        raise ValueError(f"returns has {len(index)} rows, fewer than the {min_periods or window} needed for one calibration.")
    grid = None if ridge_grid is None else _check_grid(ridge_grid)
    raw: List[np.ndarray] = []
    averaged: List[np.ndarray] = []
    running: Optional[np.ndarray] = None
    for k, t in enumerate(positions):
        block = f[(0 if window is None else max(0, t + 1 - int(window))) : t + 1]
        if grid is None:
            grid = default_ridge_grid(block, n_ridge=n_ridge, pad=grid_pad)
            running = np.zeros(len(grid))
        elif running is None:
            running = np.zeros(len(grid))
        _, _, loo = _ridge_tables(_spectrum(block), grid)
        alpha = _mixture(loo, bool(sum_to_one))
        running = running + _shares(alpha)
        raw.append(alpha)
        averaged.append(running / (k + 1))
    columns = pd.Index(grid, name="ridge")
    dates = index[positions]
    return pd.DataFrame(averaged, index=dates, columns=columns), pd.DataFrame(raw, index=dates, columns=columns)


# ---------------------------------------------------------------------------------------------------
# Three-fund rule
# ---------------------------------------------------------------------------------------------------
class ThreeFundResult(NamedTuple):
    """
    Result of :func:`three_fund_rule`.

    Attributes
    ----------
    weights : pd.Series
        Weights on the risky assets, ``kappa_smv * w_smv + kappa_ew / N``.
    kappa_smv : float
        Coefficient on the sample mean-variance portfolio ``w_smv = S_hat^-1 m / gamma``.
    kappa_ew : float
        Coefficient on the equal-weight portfolio (which is fully invested).
    cash : float
        Share of wealth in the risk-free asset, ``1 - sum(weights)``; negative when the rule borrows.
    details : dict
        The estimated inputs: ``theta2`` and ``psi2`` (sample values), ``theta2_adj`` and ``psi2_adj``
        (adjusted estimators), ``theta2_ew``, ``mu_ew``, ``sigma2_ew``, ``gamma_ew``, ``c``, ``d``
        (estimation risk), ``ell``, ``delta`` (shrinkage intensity of the equal-weight coefficient),
        ``kappa_ew_unshrunk``, ``smv_net`` (sum of the weights of ``w_smv``), ``n_obs``, ``n_assets``.
    """

    weights: pd.Series
    kappa_smv: float
    kappa_ew: float
    cash: float
    details: Dict[str, float]


def _positive_part_term(x: float, a: float, b: float) -> float:
    """
    ``2 x^a (1 - x)^(b - 1) / B_x(a, b)`` with ``B_x`` the incomplete beta function; ``2a`` at ``x = 0``.

    Computed in logarithms. If ``B_x`` underflows, the identity
    ``B_x(a, b) = x^a (1 - x)^b / a * 2F1(a + b, 1; a + 1; x)`` is used instead.
    """
    if x <= 0.0:
        return 2.0 * a
    with np.errstate(divide="ignore"):
        log_incomplete = np.log(betainc(a, b, x)) + betaln(a, b)
    if np.isfinite(log_incomplete):
        return float(2.0 * np.exp(a * np.log(x) + (b - 1.0) * np.log1p(-x) - log_incomplete))
    return float(2.0 * a / ((1.0 - x) * hyp2f1(a + b, 1.0, a + 1.0, x)))


def _adjusted_theta2(theta2: float, n: int, t: int) -> float:
    """Adjusted estimator of the squared maximum Sharpe ratio (Kan and Zhou 2007; thesis equation 3.72)."""
    unbiased = ((t - n - 2) * theta2 - n) / t
    return max(unbiased + _positive_part_term(theta2 / (1.0 + theta2), n / 2.0, (t - n) / 2.0) / t, 0.0)


def _adjusted_psi2(psi2: float, theta2: float, theta2_ew: float, n: int, t: int) -> float:
    """
    Adjusted estimator of ``psi^2 = theta^2 - theta_ew^2`` (Kan and Wang 2023; thesis equation 3.74).

    The printed correction ``2 (1 + th_ew)^((T-N)/2) psi2^((N-1)/2) (1 + th)^((3-T)/2) / (T B_x(a, b))``
    with ``x = psi2 / (1 + th)``, ``a = (N-1)/2``, ``b = (T-N)/2`` equals
    ``(1 + th_ew) * 2 x^a (1-x)^(b-1) / (T B_x(a, b))`` because ``1 - x = (1 + th_ew) / (1 + th)``.
    """
    unbiased = ((t - n - 2) * psi2 - (n - 1) * (1.0 + theta2_ew)) / t
    term = _positive_part_term(psi2 / (1.0 + theta2), (n - 1) / 2.0, (t - n) / 2.0)
    return max(unbiased + (1.0 + theta2_ew) * term / t, 0.0)


def three_fund_rule(
    returns: ArrayOrFrame,
    risk_aversion: float,
    rule: str = "shrinkage",
) -> ThreeFundResult:
    """
    Combination of the sample mean-variance portfolio, the equal-weight portfolio and cash of
    Lassance, Vanderveken and Vrins (2024).

    An investor with utility ``w'mu - (gamma / 2) w'Sigma w`` holds ``k1 * w_smv + k2 * w_ew`` and
    the rest in the risk-free asset, where ``w_smv = S_hat^-1 m / gamma`` and ``w_ew = 1 / N``. With
    known moments and i.i.d. normal returns the coefficients that maximise expected out-of-sample
    utility are

        ``k1 = psi^2 / (psi^2 + d)``,  ``k2 = (gamma_ew / gamma) (1 - k1)``,

    with ``psi^2 = theta^2 - theta_ew^2`` (squared maximum Sharpe ratio minus that of equal weight),
    ``gamma_ew = mu_ew / sigma_ew^2`` and the estimation risk
    ``d = c N / T + (c - 1) theta^2``, ``c = (T - N - 2)(T - 2) / ((T - N - 1)(T - N - 4))``.
    Unlike Tu and Zhou (2011) the two coefficients need not sum to one, so trusting the optimizer
    less does not force more into the risky equal-weight portfolio.

    Estimation, as in the paper:

    * ``m`` the sample mean; ``S_hat = sum (r - m)(r - m)' / (T - N - 2)``, whose inverse is unbiased;
      ``S_ml = sum (r - m)(r - m)' / T``;
    * ``mu_ew = w_ew'm``, ``sigma_ew^2 = w_ew' S_ml w_ew``;
    * ``theta^2`` by the adjusted estimator of Kan and Zhou (2007),
      ``((T-N-2) th - N) / T + 2 th^(N/2) (1 + th)^(-(T-2)/2) / (T B_{th/(1+th)}(N/2, (T-N)/2))``
      with ``th = m' S_ml^-1 m``;
    * ``psi^2`` by the adjusted estimator of Kan and Wang (2023),
      ``((T-N-2) ps - (N-1)(1 + th_ew)) / T + 2 (1 + th_ew)^((T-N)/2) ps^((N-1)/2) (1 + th)^((3-T)/2)
      / (T B_{ps/(1+th)}((N-1)/2, (T-N)/2))`` with ``th_ew = mu_ew^2 / sigma_ew^2``, ``ps = th - th_ew``;
    * ``rule="shrinkage"`` (the authors' recommendation): because ``k2`` is proportional to the noisy
      ``mu_ew`` it is shrunk toward ``1 - k1``: ``k2 <- (1 - delta) k2 + delta (1 - k1)`` with
      ``delta = 1 / (1 + T ell^2)`` and ``ell = sigma_ew (gamma - gamma_ew)``.

    Parameters
    ----------
    returns : (T, N) DataFrame or array
        Complete panel of excess returns with ``T > N + 4`` and ``N >= 2``.
    risk_aversion : float
        ``gamma > 0``. The paper reports results for 1, 5, 10 and 15.
    rule : "shrinkage", "unconstrained" or "constrained", default "shrinkage"
        "unconstrained" uses ``k2`` without the shrinkage step. "constrained" is the Tu-Zhou (2011)
        combination in the closed form of the paper: ``k1 = (psi^2 + ell^2) / (psi^2 + ell^2 + d)``,
        ``k2 = 1 - k1``.

    Returns
    -------
    ThreeFundResult
        ``weights`` on the assets, ``kappa_smv``, ``kappa_ew``, ``cash`` and ``details``.

    Notes
    -----
    As ``T`` grows with ``N`` fixed, ``d -> 0``, ``k1 -> 1`` and ``k2 -> 0``: the rule becomes the
    sample mean-variance portfolio. When ``T`` is close to ``N + 4``, ``d`` is very large, ``k1`` is
    close to zero and the rule holds mostly equal weight and cash (``k1 < 1 / c`` whenever the estimate
    of ``psi^2`` is not above that of ``theta^2``). The sample mean-variance portfolio is itself extreme
    in that case, so a small ``k1`` can still move single weights visibly away from ``k2 / N``.

    The two adjusted estimators are biased upward in short samples (they are positive when the true
    value is zero), so ``k1`` is on average above its oracle value; see the Monte Carlo test.

    The Sharpe-ratio statistics use the maximum-likelihood covariance (divisor ``T``): with it the
    first term of each adjusted estimator is exactly unbiased under normality, since
    ``(T - N) th / N`` is a non-central F variable. The incomplete beta terms are evaluated in logs.

    Not implemented: the authors report better results when the Ledoit-Wolf (2004) covariance
    replaces the sample one, but the source read does not say which of the quantities above it
    replaces, so only the sample-covariance rule of the theory is offered. The paper assumes
    ``mu_ew >= 0``; with a negative sample ``mu_ew`` the formulas are applied as they stand (the
    coefficient on equal weight can then be negative). The theory is for i.i.d. returns.
    """
    f, _, columns = _as_panel(returns, min_rows=2)
    t, n = f.shape
    if isinstance(risk_aversion, bool) or not isinstance(risk_aversion, (int, float, np.integer, np.floating)):
        raise TypeError(f"risk_aversion must be a positive number, got {risk_aversion!r}.")
    gamma = float(risk_aversion)
    if not np.isfinite(gamma) or gamma <= 0.0:
        raise ValueError(f"risk_aversion must be finite and > 0, got {risk_aversion!r}.")
    if rule not in ("shrinkage", "unconstrained", "constrained"):
        raise ValueError(f"rule must be 'shrinkage', 'unconstrained' or 'constrained', got {rule!r}.")
    if n < 2:
        raise ValueError(f"The three-fund rule needs at least 2 assets, got {n}.")
    if t <= n + 4:
        raise ValueError(f"The three-fund rule needs T > N + 4 observations, got T={t} for N={n}.")

    mean = f.mean(axis=0)
    centred = f - mean
    scatter = centred.T @ centred
    values, vectors = np.linalg.eigh(scatter)
    if values[0] <= _RCOND * values[-1]:
        raise ValueError("The sample covariance of returns is singular (collinear or constant columns).")
    scatter_inv_mean = vectors @ ((vectors.T @ mean) / values)
    w_smv = (t - n - 2) * scatter_inv_mean / gamma               # S_hat^-1 m / gamma
    w_ew = np.full(n, 1.0 / n)

    mu_ew = float(mean.mean())
    sigma2_ew = float(scatter.sum()) / (t * n * n)               # w_ew' S_ml w_ew
    gamma_ew = mu_ew / sigma2_ew
    theta2 = float(t * (mean @ scatter_inv_mean))                # m' S_ml^-1 m
    theta2_ew = mu_ew * mu_ew / sigma2_ew
    psi2 = max(theta2 - theta2_ew, 0.0)
    theta2_adj = _adjusted_theta2(theta2, n, t)
    psi2_adj = _adjusted_psi2(psi2, theta2, theta2_ew, n, t)

    c = (t - n - 2) * (t - 2) / ((t - n - 1) * (t - n - 4))
    d = c * n / t + (c - 1.0) * theta2_adj
    ell = float(np.sqrt(sigma2_ew)) * (gamma - gamma_ew)
    delta = 1.0 / (1.0 + t * ell * ell)
    kappa1 = psi2_adj / (psi2_adj + d)
    kappa2_unshrunk = (gamma_ew / gamma) * (1.0 - kappa1)
    if rule == "constrained":
        kappa1 = (psi2_adj + ell * ell) / (psi2_adj + ell * ell + d)
        kappa2 = 1.0 - kappa1
    elif rule == "unconstrained":
        kappa2 = kappa2_unshrunk
    else:
        kappa2 = (1.0 - delta) * kappa2_unshrunk + delta * (1.0 - kappa1)

    weights = kappa1 * w_smv + kappa2 * w_ew
    details = {
        "theta2": theta2, "psi2": psi2, "theta2_adj": theta2_adj, "psi2_adj": psi2_adj, "theta2_ew": theta2_ew,
        "mu_ew": mu_ew, "sigma2_ew": sigma2_ew, "gamma_ew": gamma_ew, "c": float(c), "d": float(d), "ell": ell,
        "delta": float(delta), "kappa_ew_unshrunk": float(kappa2_unshrunk), "smv_net": float(w_smv.sum()),
        "n_obs": float(t), "n_assets": float(n),
    }
    return ThreeFundResult(
        weights=pd.Series(weights, index=columns, name="three_fund_weight"),
        kappa_smv=float(kappa1),
        kappa_ew=float(kappa2),
        cash=float(1.0 - weights.sum()),
        details=details,
    )


# ---------------------------------------------------------------------------------------------------
# Walk-forward comparison
# ---------------------------------------------------------------------------------------------------
def _markowitz(f: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Sample mean-variance direction ``C^-1 m`` (centred covariance); pseudo-inverse if rank deficient."""
    mean = f.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(f, rowvar=False, ddof=1).reshape(f.shape[1], f.shape[1]))
    keep = values > _RCOND * max(float(values[-1]), 0.0)
    inverse = np.where(keep, 1.0 / np.where(keep, values, 1.0), 0.0)
    return vectors @ (inverse * (vectors.T @ mean)), bool(not keep.all())


def _scale_covariance(scale_cov: Union[str, Callable[[np.ndarray], Any]], f: np.ndarray) -> np.ndarray:
    if callable(scale_cov):
        cov = np.asarray(scale_cov(f), dtype=float)
        if cov.shape != (f.shape[1], f.shape[1]):
            raise ValueError(f"scale_cov returned shape {cov.shape}, expected {(f.shape[1], f.shape[1])}.")
        return cov
    if scale_cov == "sample":
        return np.cov(f, rowvar=False, ddof=1).reshape(f.shape[1], f.shape[1])
    from sklearn.covariance import ledoit_wolf

    return ledoit_wolf(f)[0]


def walk_forward_portfolios(
    returns: pd.DataFrame,
    methods: Sequence[str] = WALK_FORWARD_METHODS,
    window: Optional[int] = 120,
    step: int = 1,
    min_periods: Optional[int] = None,
    vol_target: Optional[float] = None,
    ridge_grid: Optional[Sequence[float]] = None,
    n_ridge: int = 10,
    grid_pad: float = 10.0,
    sum_to_one: bool = False,
    risk_aversion: float = 5.0,
    three_fund: str = "shrinkage",
    scale_cov: Union[str, Callable[[np.ndarray], Any]] = "ledoit_wolf",
) -> pd.DataFrame:
    """
    Out-of-sample returns of several portfolio rules on the same walk-forward schedule.

    The intended input is a ``T x K`` frame of long-short factor returns (monthly returns from the
    factor zoo, Ken French or the JKP library), but any panel of excess returns works. At every
    rebalance row ``t`` (the first one is row ``min_periods - 1``, then every ``step`` rows) each
    method is fitted on the last ``window`` rows up to and including ``t``; the weights are held over
    rows ``t + 1 .. t + step`` and the return of row ``s`` is ``weights(t) . returns(s)``. Nothing
    dated after ``t`` enters the weights of ``t``.

    Methods
    -------
    ``equal_weight``
        ``1 / n`` on every asset.
    ``markowitz``
        ``C^-1 m`` with the sample mean and the sample covariance of the window (pseudo-inverse, with
        a warning, when the covariance is rank deficient).
    ``ridge``
        One ridge portfolio ``(S + z I)^-1 m`` with ``z`` from the grid chosen by the highest
        leave-one-out ratio of mean to root mean square, which is the UPSA criterion restricted to a
        single penalty (and the ``best_z`` rule of the authors' package).
    ``upsa``
        :func:`upsa_weights` on the window.
    ``avg_upsa``
        The UPSA portfolio with the mixture averaged over all rebalances so far
        (:func:`avg_upsa_mixture`).
    ``three_fund``
        :func:`three_fund_rule` with ``risk_aversion`` and ``rule=three_fund``. Needs more than
        ``n + 4`` rows in the window; otherwise its weights and returns are NaN.

    Scale
    -----
    Sharpe ratios are compared, so only the changes of scale over time matter. The ex-ante volatility
    of a weight vector at a rebalance is ``sqrt(w' Q w)`` with ``Q`` the covariance of the window by
    ``scale_cov`` (default Ledoit-Wolf linear shrinkage, the same yardstick for all methods and well
    defined when ``N >= T``).

    * ``vol_target=None``: ``markowitz``, ``ridge``, ``upsa`` and ``avg_upsa``, whose scale is
      arbitrary (a mean-variance portfolio is defined up to the risk aversion), are scaled at every
      rebalance to the ex-ante volatility of the equal-weight portfolio at that rebalance.
      ``equal_weight`` is fully invested and ``three_fund`` keeps the cash share its rule chooses.
    * ``vol_target=x`` (per row, in the units of the returns, not annualised): every method,
      including ``equal_weight`` and ``three_fund``, is scaled to ex-ante volatility ``x`` at every
      rebalance. For the three-fund rule this changes the cash share and keeps the mix of the two
      risky funds.

    The yardstick is an in-sample estimate, so realised volatilities still differ between methods
    (optimised portfolios are riskier out of sample than in sample).

    Parameters
    ----------
    returns : pd.DataFrame
        ``T x N`` excess returns, increasing unique index. Missing values are allowed: at a rebalance
        only the columns without a missing value in the window are used.
    methods : sequence of str
        Any of ``WALK_FORWARD_METHODS``; they become the columns of the result.
    window : int or None, default 120
        Rows per fit; None for an expanding window (then give ``min_periods``).
    step : int, default 1
        Rows between rebalances, which is also the holding period.
    min_periods : int, optional
        Rows needed for the first fit. Default ``window``.
    vol_target : float, optional
        See "Scale".
    ridge_grid : sequence of float, optional
        Penalties for ``ridge``, ``upsa`` and ``avg_upsa``, the same at every rebalance. Default:
        :func:`default_ridge_grid` of the first window, then kept (so the choice uses no later data).
    n_ridge, grid_pad, sum_to_one
        As in :func:`upsa_weights`.
    risk_aversion : float, default 5.0
        Risk aversion of the three-fund rule (one of the values of the paper; no other method uses it).
    three_fund : str, default "shrinkage"
        ``rule`` of :func:`three_fund_rule`.
    scale_cov : "ledoit_wolf", "sample" or callable
        The covariance used to measure ex-ante volatility; a callable receives the window as a
        ``(T, n)`` array and returns an ``(n, n)`` matrix.

    Returns
    -------
    pd.DataFrame
        Index of ``returns``, one column per method: the out-of-sample return of each row, NaN before
        the first holding row and where a held asset has no return. ``attrs`` holds

        * ``"weights"``: dict method -> DataFrame (rebalance dates x assets) of the weights held from
          the next row on, after scaling (NaN for assets not in the fit);
        * ``"details"``: dict with ``"mixture"`` and ``"avg_mixture"`` (rebalance dates x penalties),
          ``"ridge_penalty"`` (Series), ``"three_fund"`` (kappa_smv, kappa_ew, cash before scaling),
          ``"ex_ante_vol"`` (volatility of each method before scaling) and ``"scale"`` (the factor
          applied), each present when a method needs it;
        * ``"ridge_grid"`` (tuple) and ``"settings"`` (the scalar arguments).

    Notes
    -----
    Returns are gross of trading costs. A portfolio of all zeros (UPSA when no ridge has a positive
    leave-one-out mean) is a decision to hold nothing and earns zero. Problems are reported once,
    after the run, as RuntimeWarnings with the number of rebalances affected.

    Pass returns before costs. Every method except ``equal_weight`` may hold a factor short, and
    the short side of a return that is net of the factor's own trading costs earns those costs
    back, which no trade does. On 120 catalogue factors of the S&P 500 (2018 to 2026, 504-day
    window, monthly rebalance) the optimized combinations had Sharpe ratios of 0.60 to 0.64 on
    net-of-cost factor returns and 0.04 to 0.45 on the same returns before costs, where none
    differs from equal weight (0.07) by more than its standard error: the first set of figures is
    this artefact.

    Every method is a trial: log all columns in a ``TrialRegistry`` before quoting the best one.
    """
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a DataFrame of dates x assets.")
    if returns.shape[1] < 2:
        raise ValueError(f"returns needs at least 2 columns, got {returns.shape[1]}.")
    if not returns.columns.is_unique:
        raise ValueError("returns has duplicated column labels.")
    if not returns.index.is_unique or not returns.index.is_monotonic_increasing:
        raise ValueError("returns must have a unique, increasing index.")
    methods = list(methods)
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("methods must hold at least one method and no duplicates.")
    unknown = [m for m in methods if m not in WALK_FORWARD_METHODS]
    if unknown:
        raise ValueError(f"Unknown method(s) {unknown}; choose from {WALK_FORWARD_METHODS}.")
    if vol_target is not None and not (np.isfinite(float(vol_target)) and float(vol_target) > 0.0):
        raise ValueError(f"vol_target must be finite and > 0, got {vol_target!r}.")
    if not callable(scale_cov) and scale_cov not in ("ledoit_wolf", "sample"):
        raise ValueError(f"scale_cov must be 'ledoit_wolf', 'sample' or a callable, got {scale_cov!r}.")
    if three_fund not in ("shrinkage", "unconstrained", "constrained"):
        raise ValueError(f"three_fund must be 'shrinkage', 'unconstrained' or 'constrained', got {three_fund!r}.")
    if not np.isfinite(float(risk_aversion)) or float(risk_aversion) <= 0.0:
        raise ValueError(f"risk_aversion must be finite and > 0, got {risk_aversion!r}.")
    try:
        values = returns.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("returns must be numeric.") from exc
    values = np.where(np.isfinite(values), values, np.nan)
    n_rows, n_assets = values.shape
    positions, min_periods = _rebalance_positions(n_rows, window, step, min_periods, need_next=True)
    if not positions:
        raise ValueError(f"returns has {n_rows} rows: at least {min_periods + 1} are needed for one out-of-sample return.")
    step = int(step)
    grid = None if ridge_grid is None else _check_grid(ridge_grid)
    need_ridge = any(m in methods for m in ("ridge", "upsa", "avg_upsa"))
    need_mixture = any(m in methods for m in ("upsa", "avg_upsa"))
    scaled = [m for m in methods if vol_target is not None or m in _FREE_SCALE]

    out = np.full((n_rows, len(methods)), np.nan)
    held: Dict[str, np.ndarray] = {m: np.full((len(positions), n_assets), np.nan) for m in methods}
    ex_ante = np.full((len(positions), len(methods)), np.nan)
    factors = np.full((len(positions), len(methods)), np.nan)
    mixtures: List[Optional[np.ndarray]] = []          # None at a skipped rebalance
    avg_mixtures: List[Optional[np.ndarray]] = []
    penalties = np.full(len(positions), np.nan)
    funds = np.full((len(positions), 3), np.nan)
    running: Optional[np.ndarray] = None
    n_calibrations = 0
    counts = {"skipped": 0, "pinv": 0, "three_fund": 0, "flat": 0, "no_scale": 0}

    for k, t in enumerate(positions):
        start = 0 if window is None else max(0, t + 1 - int(window))
        block = values[start : t + 1]
        eligible = np.isfinite(block).all(axis=0)
        n = int(eligible.sum())
        if n < 2:
            counts["skipped"] += 1
            if need_mixture:
                mixtures.append(None)
                avg_mixtures.append(None)
            continue
        f = block[:, eligible]
        raw: Dict[str, np.ndarray] = {}
        if "equal_weight" in methods:
            raw["equal_weight"] = np.full(n, 1.0 / n)
        if "markowitz" in methods:
            raw["markowitz"], used_pinv = _markowitz(f)
            counts["pinv"] += int(used_pinv)
        if need_ridge:
            if grid is None:
                grid = default_ridge_grid(f, n_ridge=n_ridge, pad=grid_pad)
            spec = _spectrum(f)
            inverse, coef, loo = _ridge_tables(spec, grid)
            if "ridge" in methods:
                best = _best_ridge(loo)
                penalties[k] = grid[best]
                raw["ridge"] = spec.vectors @ coef[:, best]
            if need_mixture:
                alpha = _mixture(loo, bool(sum_to_one))
                running = _shares(alpha) if running is None else running + _shares(alpha)
                n_calibrations += 1
                mixtures.append(alpha)
                avg_mixtures.append(running / n_calibrations)
                if "upsa" in methods:
                    raw["upsa"] = _combine(spec, inverse, coef, alpha, "trace")[0]
                    counts["flat"] += int(not np.any(alpha > 0.0))
                if "avg_upsa" in methods:
                    raw["avg_upsa"] = _combine(spec, inverse, coef, avg_mixtures[-1], "trace")[0]
        if "three_fund" in methods:
            if f.shape[0] > n + 4:
                try:
                    fund = three_fund_rule(f, float(risk_aversion), rule=three_fund)
                    raw["three_fund"] = fund.weights.to_numpy(dtype=float)
                    funds[k] = (fund.kappa_smv, fund.kappa_ew, fund.cash)
                except ValueError:
                    counts["three_fund"] += 1
            else:
                counts["three_fund"] += 1

        yardstick = _scale_covariance(scale_cov, f)
        if vol_target is not None:
            target = float(vol_target)
        else:
            ew = np.full(n, 1.0 / n)
            target = float(np.sqrt(max(float(ew @ yardstick @ ew), 0.0)))
        future = values[t + 1 : t + 1 + step]
        for j, m in enumerate(methods):
            w = raw.get(m)
            if w is None or not np.all(np.isfinite(w)):
                continue
            ex_ante[k, j] = float(np.sqrt(max(float(w @ yardstick @ w), 0.0)))
            if m in scaled and np.any(w != 0.0):
                if not (ex_ante[k, j] > 0.0 and np.isfinite(target)):
                    counts["no_scale"] += 1
                    continue                              # scale unknown: no position, NaN returns
                factors[k, j] = target / ex_ante[k, j]
                w = w * factors[k, j]
            full = np.zeros(n_assets)
            full[eligible] = w
            active = full != 0.0                          # a held asset without a return makes the return unknown
            with np.errstate(invalid="ignore"):
                earned = np.where(active[None, :], future * full[None, :], 0.0)
            for i in range(len(future)):                  # row by row: the sum of a row must not depend on how many rows follow
                out[t + 1 + i, j] = earned[i].sum()
            full[~eligible] = np.nan                      # not in the fit
            held[m][k] = full

    if counts["skipped"]:
        warn(f"walk_forward_portfolios: {counts['skipped']} of {len(positions)} rebalances had fewer than two assets "
             "with a complete window and were skipped.", RuntimeWarning, stacklevel=2)
    if counts["pinv"]:
        warn(f"walk_forward_portfolios: the sample covariance was rank deficient at {counts['pinv']} of {len(positions)} "
             "rebalances; 'markowitz' used the pseudo-inverse there.", RuntimeWarning, stacklevel=2)
    if counts["three_fund"]:
        warn(f"walk_forward_portfolios: 'three_fund' could not be computed at {counts['three_fund']} of {len(positions)} "
             "rebalances (it needs more than N + 4 rows and a non-singular covariance); its returns are NaN there.",
             RuntimeWarning, stacklevel=2)
    if counts["flat"]:
        warn(f"walk_forward_portfolios: the UPSA mixture was zero at {counts['flat']} of {len(positions)} rebalances "
             "(no ridge portfolio with a positive leave-one-out mean); 'upsa' holds nothing there.",
             RuntimeWarning, stacklevel=2)
    if counts["no_scale"]:
        warn(f"walk_forward_portfolios: {counts['no_scale']} portfolio(s) had zero ex-ante volatility and could not be "
             "scaled; their returns are NaN.", RuntimeWarning, stacklevel=2)

    dates = returns.index[positions]
    result = pd.DataFrame(out, index=returns.index, columns=pd.Index(methods, name="method"))
    details = _SharedFrames()
    if need_mixture and grid is not None:
        columns = pd.Index(grid, name="ridge")
        blank = np.full(len(grid), np.nan)
        details["mixture"] = pd.DataFrame([blank if r is None else r for r in mixtures], index=dates, columns=columns)
        details["avg_mixture"] = pd.DataFrame([blank if r is None else r for r in avg_mixtures], index=dates, columns=columns)
    if "ridge" in methods:
        details["ridge_penalty"] = pd.Series(penalties, index=dates, name="ridge_penalty")
    if "three_fund" in methods:
        details["three_fund"] = pd.DataFrame(funds, index=dates, columns=["kappa_smv", "kappa_ew", "cash"])
    details["ex_ante_vol"] = pd.DataFrame(ex_ante, index=dates, columns=methods)
    details["scale"] = pd.DataFrame(factors, index=dates, columns=methods)
    result.attrs["weights"] = _SharedFrames({m: pd.DataFrame(held[m], index=dates, columns=returns.columns) for m in methods})
    result.attrs["details"] = details
    result.attrs["ridge_grid"] = tuple(float(z) for z in grid) if grid is not None else ()
    result.attrs["settings"] = {
        "window": None if window is None else int(window), "step": step, "min_periods": int(min_periods),
        "vol_target": None if vol_target is None else float(vol_target), "sum_to_one": bool(sum_to_one),
        "risk_aversion": float(risk_aversion), "three_fund": three_fund,
        "scale_cov": scale_cov if isinstance(scale_cov, str) else getattr(scale_cov, "__name__", "callable"),
    }
    return result
