"""
Mean-variance optimization with a factor risk model and portfolio-level constraints.

``MeanVarianceOptimizer`` knows weight bounds, a budget and a turnover penalty.
Equity portfolios are usually built against more than that: a benchmark, a
tracking-error budget, limits on sector weights and on exposures to risk
factors, a cap on turnover. :class:`ConstrainedMeanVarianceOptimizer` adds them
and can take its covariance from a
:class:`~factorlab.risk.factor_model.FactorRiskModel`, in which case the risk
term is written in factor form, ``|F^(1/2) B' x|^2 + |D^(1/2) x|^2``, which
stays fast and well conditioned for thousands of assets.

The constraints act as regularization as much as restriction: they keep the
optimizer from loading on the estimation errors of the expected returns and of
the covariance (Jagannathan & Ma 2003; Paleologo 2025, section 10.2).

When the constraints cannot all hold on a date, the optimizer either raises or
(default) finds the portfolio that violates the portfolio-level limits by the
smallest total relative amount, optimizes within that, warns, and records what
was relaxed in ``diagnostics_``. Weight bounds and the budget are never relaxed.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from warnings import warn

import numpy as np
import pandas as pd

try:
    import cvxpy as cp

    _HAS_CVXPY = True
except ImportError:  # pragma: no cover - cvxpy is a declared dependency
    cp = None
    _HAS_CVXPY = False

from factorlab.portfolio.optimization.constraint_attribution import ConstraintAttribution, attribute_constraints
from factorlab.portfolio.optimization.few_names import FewNamesProblem, TooFewNamesError, solve_few_names, split_diagonal
from factorlab.portfolio.optimization.mvo import MeanVarianceOptimizer

__all__ = ["ConstrainedMeanVarianceOptimizer"]

Bounds = Union[float, Tuple[Optional[float], Optional[float]]]

_SHARED_INPUTS = ("risk_model", "benchmark", "factor_exposures", "groups")
_NAMES_TOLERANCE = 1e-5       # utility per year (0.1 basis points) at which the search over names stops
_ALPHA_SE_WARN_RATIO = 20.0   # median alpha_se over median |alpha| above which the two are most likely in different units


def _as_bounds(value: Bounds, what: str) -> Tuple[float, float]:
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return float(value), float(value)
    try:
        lo, hi = value
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what}: give a number (target) or a (low, high) pair; None leaves a side open.") from exc
    lo = -np.inf if lo is None else float(lo)
    hi = np.inf if hi is None else float(hi)
    if lo > hi:
        raise ValueError(f"{what}: low {lo} is above high {hi}.")
    return lo, hi


class ConstrainedMeanVarianceOptimizer(MeanVarianceOptimizer):
    """
    Mean-variance optimizer with benchmark, tracking-error, factor, group and turnover constraints.

    It maximizes ``mu' w - risk_aversion * x' S x - turnover_penalty * |w - w_prev|_1`` where ``x`` is
    ``w`` or, with ``active_risk``, the active weights ``w - benchmark``. All arguments of
    :class:`MeanVarianceOptimizer` (``risk_aversion``, ``min_weight``, ``max_weight``, ``budget``,
    ``fully_invested``, ``dollar_neutral``, ``turnover_penalty``, ``ic``, ``solver``, ...) keep their
    meaning.

    Parameters
    ----------
    risk_model : FactorRiskModel, optional
        Fitted risk model. The covariance of each rebalance is the model's
        forecast as of the last date of the returns passed to ``fit`` (the day
        before the trade in ``BacktestEngine``), so nothing looks ahead. Without
        it the covariance comes from ``risk_estimator`` on the returns window,
        as in ``MeanVarianceOptimizer``.
    benchmark : pd.Series, pd.DataFrame or "equal", optional
        Benchmark weights: by asset, by ``(date, asset)``, or wide (dates x
        assets); the row at or before the rebalance date is used. Restricted to
        the assets being optimized and rescaled to sum to ``budget``.
    tracking_error : float, optional
        Maximum annualized predicted volatility of ``w - benchmark``.
    max_volatility : float, optional
        Maximum annualized predicted volatility of the portfolio.
    factor_exposures : pd.DataFrame, optional
        Exposures to constrain: assets x factors, or indexed by ``(date,
        asset)``. Default: the exposures of ``risk_model``.
    factor_bounds : mapping, optional
        ``{factor: (low, high)}`` or ``{factor: target}`` on the portfolio's
        exposure ``sum_i w_i * exposure_i``. ``None`` leaves a side open.
    groups : pd.Series or pd.DataFrame, optional
        Group (sector, industry, country) of each asset: by asset, by ``(date,
        asset)``, or wide.
    group_bounds : mapping, optional
        ``{group: (low, high)}`` on the summed weight of a group. The key
        ``"*"`` applies to every group that is not listed.
    relative : bool, optional
        Apply ``factor_bounds`` and ``group_bounds`` to active exposures and
        weights (portfolio minus benchmark). Default: ``True`` when a benchmark
        is given.
    active_risk : bool, optional
        Penalize the variance of the active weights instead of the total
        variance. Default: ``True`` when a benchmark is given.
    max_active_weight : float, optional
        Largest absolute difference between an asset's weight and its benchmark
        weight.
    max_turnover : float, optional
        Cap on one-way turnover, ``0.5 * sum |w - w_prev|``. Not applied while
        the portfolio is still empty.
    on_infeasible : {"relax", "raise"}
        What to do when the constraints cannot all hold.
    asset_bounds : mapping, optional
        ``{asset: (low, high)}`` on single weights, on top of ``min_weight`` and ``max_weight``.
    alpha_uncertainty : float
        Weight ``kappa`` of the robust term ``kappa * |se * x|_2`` taken off the objective (Ceria and Stubbs
        2006), ``x`` being the weights, or the active weights with ``active_risk``. ``0`` (default) switches it
        off.
    alpha_se : float, mapping, pd.Series or pd.DataFrame, optional
        Standard error of each alpha, in the units of the signals. Default with ``ic``: ``|ic|`` times the
        specific volatility of the risk model (the asset's volatility without one), the scale of the alphas
        themselves. With ``ic=None`` the signals are the alphas and there is no default: ``alpha_uncertainty >
        0`` then needs ``alpha_se``. An asset without a finite value takes the largest known one, with a
        warning; a warning also says when the median standard error is more than 20 times the median absolute
        alpha, which most often means two different units.
    net_zero_uncertainty : bool
        Use the net-zero form of the robust term, which does not penalize a shift common to all alphas.
    max_names : int, optional
        Largest number of assets with a nonzero weight. The names come from a relaxation that also gives a bound on
        what any other choice of names could reach, followed by a local search (:mod:`~.few_names`).
        ``diagnostics_["names_gap"]`` is the distance from that bound.
    min_position : float, optional
        Smallest weight of a position: a weight is zero or at least this much. Long-only portfolios. An asset whose cap
        in ``asset_bounds`` is lower is not held; one that ``asset_bounds`` forces into the portfolio keeps its own bounds.
    names_search : int
        Largest number of solves of the local search over names. 0 keeps the names of the relaxation, which may then break
        a limit that other names would meet.
    min_effective_holdings : float, optional
        Smallest effective number of holdings, ``(sum w)^2 / sum w^2``: 1 for one stock, ``n`` for ``n`` equal weights. The
        same as a cap on the 2-norm of the weights (DeMiguel, Garlappi, Nogales and Uppal 2009). With short positions
        the invested sum is taken to be ``budget``. More than the number of assets on a date gives equal weights and counts
        as a limit that was relaxed.

    Attributes
    ----------
    diagnostics_ : dict
        Of the last solve: ``status`` ("optimal", "relaxed"), ``as_of``,
        ``n_assets``, ``dropped_assets``, ``predicted_vol``, ``tracking_error``
        (annualized), ``turnover``, ``factor_exposures``, ``group_weights``,
        ``benchmark_coverage`` and ``relaxed`` (constraint -> amount by which
        it is exceeded), ``n_names`` and ``effective_holdings``. With ``max_names`` or
        ``min_position`` also ``names_gap`` (an upper limit of the annual utility
        that the best choice of names would add; NaN when limits were relaxed),
        ``names_cost`` (annual utility given up against the same problem without
        the two arguments) and ``names_solves``.

    :meth:`attribution` splits the last portfolio into what the forecasts want and what
    each constraint and the trading costs did to it, with shadow prices.

    Notes
    -----
    ``vol_target`` and ``leverage`` rescale the weights after the optimization,
    so constraints on weights and exposures no longer hold exactly; prefer
    ``max_volatility`` and ``budget``.

    When the optimizer uses a risk model, the returns passed to ``fit`` only
    tell it the date and the assets, and ``window_size`` only sets how many
    bars ``BacktestEngine`` waits before the first rebalance. When it is not
    given it is the number of bars the fitted risk model needs for its first
    covariance, and ``ann_factor`` is taken from the risk model.

    When the constraints conflict, the relaxation minimizes the sum of the
    violations, each divided by the size of its own limit, so a limit is not
    given up for a slightly smaller breach of another one.
    """

    def __init__(
        self,
        risk_model: Any = None,
        benchmark: Any = None,
        tracking_error: Optional[float] = None,
        max_volatility: Optional[float] = None,
        factor_exposures: Optional[pd.DataFrame] = None,
        factor_bounds: Optional[Mapping[str, Bounds]] = None,
        groups: Any = None,
        group_bounds: Optional[Mapping[Any, Any]] = None,
        relative: Optional[bool] = None,
        active_risk: Optional[bool] = None,
        max_active_weight: Optional[float] = None,
        max_turnover: Optional[float] = None,
        on_infeasible: str = "relax",
        buy_cost: Any = None,
        sell_cost: Any = None,
        holding_period: int = 1,
        asset_bounds: Optional[Mapping[Any, Bounds]] = None,
        alpha_uncertainty: float = 0.0,
        alpha_se: Any = None,
        net_zero_uncertainty: bool = True,
        cov_uncertainty: float = 0.0,
        market_impact: Any = None,
        short_borrow_cost: Any = None,
        max_names: Optional[int] = None,
        min_position: Optional[float] = None,
        names_search: int = 60,
        min_effective_holdings: Optional[float] = None,
        eigen_exponent: float = 1.0,
        **kwargs: Any,
    ):
        if not _HAS_CVXPY:  # pragma: no cover
            raise ImportError("ConstrainedMeanVarianceOptimizer needs cvxpy.")
        if on_infeasible not in {"relax", "raise"}:
            raise ValueError("on_infeasible must be 'relax' or 'raise'.")
        if isinstance(eigen_exponent, bool) or not np.isfinite(float(eigen_exponent)) or not (0.0 <= float(eigen_exponent) <= 1.0):
            raise ValueError(f"eigen_exponent must lie in [0.0, 1.0], got {eigen_exponent!r}.")
        for name, value in (("tracking_error", tracking_error), ("max_volatility", max_volatility),
                            ("max_active_weight", max_active_weight), ("max_turnover", max_turnover)):
            if value is not None and not float(value) > 0.0:
                raise ValueError(f"{name} must be > 0 when given.")
        if not np.isfinite(float(alpha_uncertainty)) or float(alpha_uncertainty) < 0.0:
            raise ValueError("alpha_uncertainty must be finite and >= 0.")
        if not np.isfinite(float(cov_uncertainty)) or float(cov_uncertainty) < 0.0:
            raise ValueError("cov_uncertainty must be finite and >= 0.")
        if int(holding_period) < 1:
            raise ValueError("holding_period must be >= 1.")
        if benchmark is None and (tracking_error is not None or max_active_weight is not None):
            raise ValueError("tracking_error and max_active_weight need a benchmark.")
        if benchmark is None and (relative or active_risk):
            raise ValueError("relative=True and active_risk=True need a benchmark.")
        if isinstance(benchmark, str) and benchmark != "equal":
            raise ValueError("benchmark must be weights or the string 'equal'.")
        if factor_bounds and factor_exposures is None and risk_model is None:
            raise ValueError("factor_bounds needs factor_exposures or a risk_model.")
        if group_bounds and groups is None:
            raise ValueError("group_bounds needs groups.")
        if risk_model is not None and not hasattr(risk_model, "factor_structure"):
            raise TypeError("risk_model must provide factor_structure(date, assets, on_missing), like FactorRiskModel.")
        if risk_model is not None and "ann_factor" not in kwargs and hasattr(risk_model, "ann_factor"):
            kwargs["ann_factor"] = int(risk_model.ann_factor)
        if risk_model is not None and "window_size" not in kwargs:
            try:  # start the backtest on the first bar the model has a covariance for
                kwargs["window_size"] = max(2, int(risk_model.dates_.get_loc(risk_model.first_date())) + 1)
            except Exception:  # a model that is not fitted yet, or one without these attributes
                pass
        super().__init__(**kwargs)
        if self.dollar_neutral and benchmark is not None and isinstance(benchmark, str):
            raise ValueError("dollar_neutral=True cannot be combined with a long-only 'equal' benchmark.")

        self.name = "ConstrainedMeanVarianceOptimizer"
        self.description = "Mean-variance optimizer with a factor risk model and benchmark, factor, group and turnover constraints."
        self.risk_model = risk_model
        self.benchmark = benchmark
        self.tracking_error = None if tracking_error is None else float(tracking_error)
        self.max_volatility = None if max_volatility is None else float(max_volatility)
        self.factor_exposures = factor_exposures
        self.factor_bounds = {str(k): _as_bounds(v, f"factor_bounds[{k!r}]") for k, v in (factor_bounds or {}).items()}
        self.groups = groups
        if isinstance(groups, Mapping):
            parsed_gb: Dict[Any, Any] = {}
            for k, v in (group_bounds or {}).items():
                if k in groups and isinstance(v, Mapping):
                    parsed_gb[k] = {gk: _as_bounds(gv, f"group_bounds[{k!r}][{gk!r}]") for gk, gv in v.items()}
                else:
                    parsed_gb[k] = _as_bounds(v, f"group_bounds[{k!r}]")
            self.group_bounds = parsed_gb
        else:
            self.group_bounds = {k: _as_bounds(v, f"group_bounds[{k!r}]") for k, v in (group_bounds or {}).items()}
        self.relative = (benchmark is not None) if relative is None else bool(relative)
        self.active_risk = (benchmark is not None) if active_risk is None else bool(active_risk)
        self.max_active_weight = None if max_active_weight is None else float(max_active_weight)
        self.max_turnover = None if max_turnover is None else float(max_turnover)
        self.on_infeasible = on_infeasible
        self.buy_cost = buy_cost
        self.sell_cost = sell_cost
        self.holding_period = int(holding_period)
        self.asset_bounds = {str(k): _as_bounds(v, f"asset_bounds[{k!r}]") for k, v in (asset_bounds or {}).items()}
        self.alpha_uncertainty = float(alpha_uncertainty)
        self.alpha_se = alpha_se
        self.net_zero_uncertainty = bool(net_zero_uncertainty)
        self.cov_uncertainty = float(cov_uncertainty)
        self.market_impact = market_impact
        self.short_borrow_cost = short_borrow_cost
        self.eigen_exponent = float(eigen_exponent)
        self._require_alpha_se()
        self.max_names = None if max_names is None else int(max_names)
        self.min_position = None if min_position is None else float(min_position)
        self.names_search = int(names_search)
        self.min_effective_holdings = None if min_effective_holdings is None else float(min_effective_holdings)
        self._check_names(max_names)
        self.diagnostics_: Dict[str, Any] = {}
        self._solution: Optional[Dict[str, Any]] = None
        self._date_cache: Dict[str, Tuple[Any, pd.Index]] = {}

    def __deepcopy__(self, memo: Dict[int, Any]) -> "ConstrainedMeanVarianceOptimizer":
        # run_cpcv clones the optimizer for every path. The fitted risk model and the other inputs are
        # only read, so the clones share them instead of copying arrays of the size of the panel.
        clone = self.__class__.__new__(self.__class__)
        memo[id(self)] = clone
        shared = (*_SHARED_INPUTS, "buy_cost", "sell_cost", "alpha_se", "market_impact", "short_borrow_cost")
        for key, value in self.__dict__.items():
            if key != "_solution":
                setattr(clone, key, value if key in shared else copy.deepcopy(value, memo))
        clone._date_cache, clone._solution = {}, None
        return clone

    def _check_names(self, max_names: Any) -> None:
        if self.max_names is not None and (isinstance(max_names, bool) or self.max_names != float(max_names) or self.max_names < 1):
            raise ValueError("max_names must be a whole number >= 1.")
        if self.names_search < 0:
            raise ValueError("names_search must be >= 0.")
        if self.max_names is not None and self.fully_invested:
            caps = [hi for _, hi in self.asset_bounds.values() if np.isfinite(hi)] + [self.max_weight] * self.max_names
            if sum(sorted(caps, reverse=True)[: self.max_names]) < self.budget - 1e-12:
                raise TooFewNamesError(
                    f"max_names={self.max_names} positions of at most max_weight={self.max_weight:g} cannot hold the budget of {self.budget:g}."
                )
        if self.min_position is not None:
            if not 0.0 < self.min_position <= max([self.max_weight] + [hi for _, hi in self.asset_bounds.values() if np.isfinite(hi)]):
                raise ValueError("min_position must be > 0 and <= max_weight.")
            if self.min_weight < 0.0 or self.dollar_neutral or any(np.isfinite(lo) and lo < 0.0 for lo, _ in self.asset_bounds.values()):
                raise ValueError("min_position is for long-only portfolios (min_weight >= 0 and no negative lower bound in asset_bounds).")
        if self.min_effective_holdings is not None:
            if not (np.isfinite(self.min_effective_holdings) and self.min_effective_holdings >= 1.0):
                raise ValueError("min_effective_holdings must be >= 1.")
            if self.max_names is not None and self.min_effective_holdings > self.max_names:
                raise TooFewNamesError("min_effective_holdings cannot be above max_names.")

    def _effective_holdings(self, weights: np.ndarray) -> float:
        """Effective number of holdings as ``min_effective_holdings`` measures it: with short positions the invested sum is ``budget``."""
        invested = float(np.sum(weights)) if self._effective_bounds(len(weights))[0] >= 0.0 else self.budget
        return max(invested, 0.0) ** 2 / max(float(weights @ weights), 1e-300)

    def _asset_bound_vectors(
        self,
        assets: Sequence[Any],
        lb: Optional[float] = None,
        ub: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = len(assets)
        if lb is None or ub is None:
            lb_eff, ub_eff = self._effective_bounds(n)
            lb = lb_eff if lb is None else lb
            ub = ub_eff if ub is None else ub
        lb_vec = np.full(n, float(lb), dtype=float)
        ub_vec = np.full(n, float(ub), dtype=float)
        if getattr(self, "asset_bounds", None):
            for idx_a, a_name in enumerate(assets):
                b_spec = self.asset_bounds.get(str(a_name))
                if b_spec is not None:
                    if np.isfinite(b_spec[0]):
                        lb_vec[idx_a] = float(b_spec[0])
                    if np.isfinite(b_spec[1]):
                        ub_vec[idx_a] = float(b_spec[1])
        return lb_vec, ub_vec

    def _enforce_box_bounds_if_needed(self, weights: pd.Series, target_budget: float) -> pd.Series:
        if not getattr(self, "asset_bounds", None):
            return super()._enforce_box_bounds_if_needed(weights, target_budget)
        if self.vol_target is not None or getattr(self, "dollar_neutral", False) or len(weights) == 0:
            return weights
        lev = float(self.leverage)
        lb_vec, ub_vec = self._asset_bound_vectors(list(weights.index))
        lb_s, ub_s = lb_vec * lev, ub_vec * lev
        raw = weights.to_numpy(dtype=float)
        w_np = np.clip(raw, lb_s, ub_s)
        total = float(target_budget) * lev
        if (
            not np.allclose(w_np, raw, rtol=0.0, atol=1e-12)
            and np.isclose(float(raw.sum()), total, rtol=1e-4, atol=1e-5)
            and float(lb_s.sum()) <= total + 1e-9 <= float(ub_s.sum()) + 2e-9
        ):
            # Weights rescaled to the budget (normalize_weights) can leave their bounds. Clipping alone would
            # leave the difference in cash: move it to the assets that still have room instead.
            w_np = self._project_box_simplex(raw, total, lb_s, ub_s)
        return pd.Series(w_np, index=weights.index, dtype=float)

    @staticmethod
    def _project_box_simplex(
        w: np.ndarray,
        target_sum: float,
        lb: Union[float, np.ndarray],
        ub: Union[float, np.ndarray],
    ) -> np.ndarray:
        """Exact Euclidean projection onto ``{x : sum(x) == target_sum, lb_i <= x_i <= ub_i}`` via bisection."""
        n = len(w)
        if n == 0:
            return w
        lb_v = np.broadcast_to(np.asarray(lb, dtype=float), (n,))
        ub_v = np.broadcast_to(np.asarray(ub, dtype=float), (n,))
        if float(np.sum(lb_v)) >= target_sum - 1e-12:
            return lb_v.copy()
        if float(np.sum(ub_v)) <= target_sum + 1e-12:
            return ub_v.copy()
        lo = float(np.min(lb_v - w))
        hi = float(np.max(ub_v - w))
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            if float(np.sum(np.clip(w + mid, lb_v, ub_v))) < target_sum:
                lo = mid
            else:
                hi = mid
        return np.clip(w + 0.5 * (lo + hi), lb_v, ub_v)

    # ------------------------------------------------------------------------------- as-of lookups
    def _dates_of(self, obj: Any, what: str) -> pd.Index:
        cached = self._date_cache.get(what)
        if cached is None or cached[0] is not obj:
            idx = obj.index.get_level_values(0) if isinstance(obj.index, pd.MultiIndex) else obj.index
            cached = (obj, pd.Index(idx.unique()).sort_values())
            self._date_cache[what] = cached
        return cached[1]

    def _as_of(self, obj: Any, as_of: Any, what: str) -> Any:
        """Cross-section of a ``(date, asset)`` object at the last date not after ``as_of``."""
        dates = self._dates_of(obj, what)
        pos = int(dates.searchsorted(pd.Timestamp(as_of), side="right")) - 1
        if pos < 0:
            raise ValueError(f"{self.name}: no {what} on or before {pd.Timestamp(as_of).date()}.")
        return obj.xs(dates[pos], level=0) if isinstance(obj.index, pd.MultiIndex) else obj.loc[dates[pos]]

    def _by_asset(self, obj: Any, as_of: Any, what: str) -> pd.Series:
        if isinstance(obj, pd.DataFrame):
            return self._as_of(obj, as_of, what)          # wide: one row per date
        if isinstance(obj, pd.Series):
            return self._as_of(obj, as_of, what) if isinstance(obj.index, pd.MultiIndex) else obj
        if isinstance(obj, Mapping):
            return pd.Series(dict(obj), dtype=object)
        raise TypeError(f"{self.name}: {what} must be a pandas Series or DataFrame.")

    def _cost_vector(self, spec: Any, assets: Sequence[Any], as_of: Any, what: str) -> Optional[np.ndarray]:
        if spec is None:
            return None
        if isinstance(spec, (int, float, np.integer, np.floating)) and not isinstance(spec, bool):
            val = float(spec)
            if val < 0.0:
                raise ValueError(f"{self.name}: {what} must be >= 0.")
            return np.full(len(assets), val, dtype=float)
        if isinstance(spec, Mapping):
            s = pd.Series(dict(spec), dtype=float)
        elif isinstance(spec, (pd.Series, pd.DataFrame)):
            s = self._by_asset(spec, as_of, what).astype(float)
        else:
            raise TypeError(f"{self.name}: {what} must be a non-negative float, dict, Series or DataFrame.")
        vec = s.reindex(assets).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
        if (vec < 0.0).any():
            raise ValueError(f"{self.name}: {what} must be >= 0.")
        return vec

    def _benchmark_weights(self, assets: Sequence[Any], as_of: Any) -> Tuple[np.ndarray, float]:
        """Benchmark restricted to ``assets`` and rescaled to the budget, and the share of the benchmark they cover."""
        n = len(assets)
        bench = np.zeros(n)
        coverage = np.nan
        if self.benchmark is not None:
            if isinstance(self.benchmark, str):
                raw = pd.Series(1.0, index=assets)
            else:
                raw = self._by_asset(self.benchmark, as_of, "benchmark weights").astype(float)
            total = float(raw.abs().sum())
            bench = raw.reindex(assets).fillna(0.0).to_numpy(dtype=float)
            if total <= 0.0 or float(np.abs(bench).sum()) <= 0.0:
                raise ValueError(f"{self.name}: the benchmark has no weight on the optimized assets on {pd.Timestamp(as_of).date()}.")
            if self.dollar_neutral and abs(float(bench.sum())) > 1e-8:
                raise ValueError(f"{self.name}: dollar_neutral=True cannot be combined with a non-zero-sum benchmark.")
            coverage = float(np.abs(bench).sum()) / total
            bench = bench / bench.sum() * self.budget if abs(bench.sum()) > 1e-12 else bench
        return bench, coverage

    def _require_alpha_se(self) -> None:
        """
        The robust term needs a standard error in the units of the alphas. With ``ic`` the signals are scores
        and both the alpha and its default standard error are ``ic`` times a volatility. With ``ic=None`` the
        signals are the alphas themselves and nothing in the optimizer knows their precision: the specific
        volatility, which stood in before, is tens of times a daily alpha and returns the benchmark.
        """
        if getattr(self, "alpha_uncertainty", 0.0) > 0.0 and getattr(self, "alpha_se", None) is None and self.ic is None:
            raise ValueError(
                f"{self.name}: alpha_uncertainty > 0 with ic=None needs alpha_se, the standard error of each alpha "
                "in the units of the signals. There is no default: a volatility is tens of times larger than a "
                "daily alpha and would return the benchmark."
            )

    def _check_alpha_se_scale(self, mu: np.ndarray, se_vec: np.ndarray, as_of: Any) -> None:
        """Warn when the standard errors dwarf the alphas: most often they are in another unit (bp against decimals)."""
        size = np.abs(mu[np.isfinite(mu) & (mu != 0.0)])
        if size.size == 0 or se_vec.size == 0:
            return
        typical_alpha, typical_se = float(np.median(size)), float(np.median(se_vec))
        if typical_se > _ALPHA_SE_WARN_RATIO * typical_alpha:
            warn(
                f"{self.name}: the median alpha_se ({typical_se:.3g}) is {typical_se / typical_alpha:.0f} times the "
                f"median absolute alpha ({typical_alpha:.3g}) on {pd.Timestamp(as_of).date()}. Check that both are in "
                "the same units: at this ratio the robust term leaves little more than the benchmark.",
                RuntimeWarning,
                stacklevel=3,
            )

    def _alpha_se_vector(self, assets: Sequence[Any], as_of: Any) -> np.ndarray:
        """
        Standard error of the alpha of each optimized asset. An asset without a finite standard error is the
        one whose alpha is known least, so it takes the largest standard error of the cross-section (with a
        warning), never zero: zero would make the robust term push the portfolio towards it.
        """
        spec = self.alpha_se
        if isinstance(spec, (int, float, np.integer, np.floating)) and not isinstance(spec, bool):
            if not np.isfinite(float(spec)):
                raise ValueError(f"{self.name}: alpha_se must be finite.")
            return self._cost_vector(spec, assets, as_of, "alpha_se")
        if isinstance(spec, Mapping):
            s = pd.Series(dict(spec), dtype=float)
        elif isinstance(spec, (pd.Series, pd.DataFrame)):
            s = self._by_asset(spec, as_of, "alpha_se").astype(float)
        else:
            raise TypeError(f"{self.name}: alpha_se must be a non-negative float, dict, Series or DataFrame.")
        vec = s.reindex(assets).replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
        known = np.isfinite(vec)
        if (vec[known] < 0.0).any():
            raise ValueError(f"{self.name}: alpha_se must be >= 0.")
        if not known.any():
            raise ValueError(
                f"{self.name}: alpha_se has no finite value for any of the {len(vec)} optimized assets as of "
                f"{pd.Timestamp(as_of).date()}. Give it the asset labels of the signals, or leave it out."
            )
        if not known.all():
            warn(
                f"{self.name}: alpha_se is missing for {int((~known).sum())} of {len(vec)} assets as of "
                f"{pd.Timestamp(as_of).date()}; they take the largest known standard error.",
                RuntimeWarning,
                stacklevel=2,
            )
            vec = np.where(known, vec, float(vec[known].max()))
        return vec

    # ----------------------------------------------------------------------------------- estimators
    def _compute_estimators(self, returns: pd.DataFrame) -> Dict[str, Any]:
        as_of = returns.index[-1]
        if self.risk_model is None:
            est = super()._compute_estimators(returns)
            est.update({"as_of": as_of, "requested": list(returns.columns), "factor_form": None})
            return est
        requested = list(returns.columns)
        try:
            B, F, dvar = self.risk_model.factor_structure(as_of, requested, on_missing="drop")
        except ValueError as exc:
            raise ValueError(
                f"{self.name}: the risk model has no forecast as of {pd.Timestamp(as_of).date()} ({exc}) "
                "Start the backtest later (window_size) or fit the risk model on a longer history."
            ) from exc
        if len(B) == 0:
            raise ValueError(f"{self.name}: the risk model covers none of the assets on {pd.Timestamp(as_of).date()}.")
        assets = list(B.index)
        b, f, dv = B.to_numpy(dtype=float), F.to_numpy(dtype=float), dvar.to_numpy(dtype=float)
        if not (np.isfinite(dv).all() and (dv > 0.0).all()):
            raise ValueError(f"{self.name}: the risk model returned a non-positive specific variance.")
        evals, evecs = np.linalg.eigh(0.5 * (f + f.T))
        f_half = evecs * np.sqrt(np.maximum(evals, 0.0))          # f = f_half f_half'
        cov = b @ f @ b.T
        cov[np.diag_indices_from(cov)] += dv
        self._n_assets, self._asset_names = len(assets), assets
        own = getattr(self.risk_model, "score_volatility", None)
        return {
            "assets": assets,
            "n_assets": len(assets),
            "cov_matrix": pd.DataFrame(cov, index=assets, columns=assets),
            "cov_matrix_np": cov,
            "as_of": as_of,
            "requested": requested,
            "factor_form": (b @ f_half, np.sqrt(dv)),
            "model_exposures": B,
            "score_volatility": None if own is None else own(as_of, assets).to_numpy(dtype=float),
        }

    @staticmethod
    def _score_volatility(estimators: Dict[str, Any], specific: bool = False) -> np.ndarray:
        """
        Volatility per bar that ``ic`` multiplies: the asset's for its alpha, the specific one for the alpha's standard error
        (the asset's without a factor model). A risk model that adds variance to combinations of assets, such as
        :class:`~factorlab.risk.AlphaAlignedRiskModel`, names the volatilities of single assets itself.
        """
        if estimators.get("score_volatility") is not None:
            return estimators["score_volatility"][:, 1 if specific else 0]
        if specific and estimators.get("factor_form") is not None:
            return estimators["factor_form"][1]
        return np.sqrt(np.maximum(np.diag(estimators["cov_matrix_np"]), 0.0))

    # ---------------------------------------------------------------------------------------- solve
    def _compute_weights(self, estimators: Dict[str, Any], signals: Optional[pd.Series], current_weights: Optional[pd.Series]) -> pd.Series:
        assets: List[Any] = estimators["assets"]
        n = estimators["n_assets"]
        as_of = estimators["as_of"]
        cov = estimators["cov_matrix_np"]
        dropped = [a for a in estimators["requested"] if a not in set(assets)]
        if dropped:
            warn(
                f"{self.name}: {len(dropped)} asset(s) have no covariance forecast on {pd.Timestamp(as_of).date()} "
                f"and get zero weight: {[str(a) for a in dropped[:8]]}.",
                RuntimeWarning,
            )

        def clean(series: Optional[pd.Series]) -> np.ndarray:
            if series is None:
                return np.zeros(n)
            return series.reindex(assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)

        mu = clean(signals)
        if self.ic is not None:
            mu = self.ic * self._score_volatility(estimators) * mu
        psi_val = float(getattr(self, "eigen_exponent", 1.0))
        if psi_val < 1.0 - 1e-14 and np.any(mu != 0.0) and n >= 2:
            from factorlab.portfolio.optimization.agnostic_risk_parity import eigen_regularize_expected_returns

            mu = np.asarray(
                eigen_regularize_expected_returns(mu, self._regularize_cov_matrix(cov), psi=psi_val),
                dtype=float,
            )
        prev = clean(current_weights)
        dropped_turnover = 0.0
        if current_weights is not None:
            outside = current_weights.drop(index=assets, errors="ignore").astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            dropped_turnover = 0.5 * float(outside.abs().sum())
        has_prev = current_weights is not None and (float(np.abs(prev).sum()) + 2.0 * dropped_turnover) > 1e-10
        lb, ub = self._effective_bounds(n)

        # benchmark, restricted to the optimized assets and rescaled to the budget
        bench, coverage = self._benchmark_weights(assets, as_of)
        ref = bench if self.relative else np.zeros(n)

        # risk in "root" form: variance(w - center) = |root(center)|^2, scaled so that it is O(1)
        v_scale = float(np.mean(np.maximum(np.diag(cov), 0.0)))
        if not v_scale > 0.0:
            raise ValueError(f"{self.name}: the covariance matrix has no positive variance.")
        root_scale = 1.0 / np.sqrt(v_scale)
        w = cp.Variable(n)
        linked: List[Any] = []
        if estimators.get("factor_form") is not None:
            load, spec_sd = estimators["factor_form"]
            load_t, spec_s = (load * root_scale).T, spec_sd * root_scale
            cov_unc_raw_t, cov_unc_scaled_t = load.T, load_t
            # The factor exposures are variables of their own, so the dense exposure matrix enters once, in one equality,
            # and not in every term that uses the risk. With 500 stocks, 43 factors, a risk penalty and a tracking-error
            # limit that is about 11 times faster.
            expo_w = cp.Variable(load_t.shape[0])
            linked = [expo_w == load_t @ w]

            def root(center: np.ndarray) -> Any:
                return cp.hstack([expo_w - load_t @ center, cp.multiply(spec_s, w - center)])
        else:
            reg_cov = self._regularize_cov_matrix(cov)
            chol = np.linalg.cholesky(reg_cov)
            chol_t = chol.T * root_scale
            expo_w = None
            if getattr(self, "cov_uncertainty", 0.0) > 0.0:
                evals_c, evecs_c = np.linalg.eigh(0.5 * (reg_cov + reg_cov.T))
                pc_half = evecs_c * np.sqrt(np.maximum(evals_c, 0.0))
                cov_unc_raw_t = pc_half.T
                cov_unc_scaled_t = cov_unc_raw_t * root_scale
            else:
                cov_unc_raw_t, cov_unc_scaled_t = chol.T, chol_t

            def root(center: np.ndarray) -> Any:
                return chol_t @ (w - center)

        per_bar = 1.0 / np.sqrt(float(self.ann_factor))
        amort = 1.0 / float(self.holding_period)
        buy_vec = self._cost_vector(self.buy_cost, assets, as_of, "buy_cost")
        sell_vec = self._cost_vector(self.sell_cost, assets, as_of, "sell_cost")
        impact_vec = self._cost_vector(getattr(self, "market_impact", None), assets, as_of, "market_impact")
        borrow_vec = self._cost_vector(getattr(self, "short_borrow_cost", None), assets, as_of, "short_borrow_cost")
        se_vec: Optional[np.ndarray] = None
        if getattr(self, "alpha_uncertainty", 0.0) > 0.0 and n > 0:
            self._require_alpha_se()
            if getattr(self, "alpha_se", None) is not None:
                se_vec = self._alpha_se_vector(assets, as_of)
            else:
                se_vec = abs(float(self.ic)) * self._score_volatility(estimators, specific=True)
            self._check_alpha_se_scale(mu, se_vec, as_of)
        max_unc = (
            float(self.alpha_uncertainty) * float(np.max(se_vec))
            if (se_vec is not None and len(se_vec) > 0)
            else 0.0
        )
        cov_unc_scale = (
            self.risk_aversion * float(getattr(self, "cov_uncertainty", 0.0)) * v_scale * max(cov_unc_scaled_t.shape[0], 1)
            if getattr(self, "cov_uncertainty", 0.0) > 0.0
            else 0.0
        )
        bellman_qp: Optional[Dict[str, Any]] = estimators.get("_bellman_qp")
        bellman_scale = float(bellman_qp.get("scale", 0.0)) if bellman_qp is not None else 0.0
        max_cost = max(
            self.turnover_penalty * amort,
            float(np.max(buy_vec)) * amort if buy_vec is not None and n else 0.0,
            float(np.max(sell_vec)) * amort if sell_vec is not None and n else 0.0,
            float(np.max(impact_vec)) * amort if impact_vec is not None and n else 0.0,
            float(np.max(borrow_vec)) if borrow_vec is not None and n else 0.0,
            max_unc,
            cov_unc_scale,
            bellman_scale,
        )
        obj_scale = max(self.risk_aversion * v_scale, float(np.max(np.abs(mu))) if n else 0.0, max_cost, 1e-30)

        # portfolio-level (soft) constraints: (name, builder(w, slack) -> list of constraints, scale of the slack)
        soft: List[Tuple[str, Any, float]] = []
        slope: Dict[str, Any] = {}   # (weights, dual values) -> pull of a limit on the weights and its price per unit, for the attribution
        if self.tracking_error is not None:
            lim = self.tracking_error * per_bar * root_scale
            soft.append(("tracking_error", lambda s, lim=lim: [cp.norm(root(bench), 2) <= lim + s], lim))
        if self.max_volatility is not None:
            lim = self.max_volatility * per_bar * root_scale
            soft.append(("max_volatility", lambda s, lim=lim: [cp.norm(root(np.zeros(n)), 2) <= lim + s], lim))
        if self.max_active_weight is not None:
            lim = self.max_active_weight
            soft.append(("max_active_weight", lambda s, lim=lim: [cp.abs(w - bench) <= lim + s], lim))
            slope["max_active_weight"] = lambda x, y: (y[0] * np.sign(x - bench), float(np.sum(y[0])))
        if self.min_effective_holdings is not None:
            if self.min_effective_holdings > n and self.on_infeasible == "raise":
                raise ValueError(f"{self.name}: min_effective_holdings={self.min_effective_holdings:g} is more than the {n} assets on {pd.Timestamp(as_of).date()}.")
            root_n = np.sqrt(min(self.min_effective_holdings, float(n)))
            if lb >= 0.0:
                soft.append(("min_effective_holdings", lambda s: [cp.norm(w, 2) <= cp.sum(w) / root_n + s], self.budget / root_n))
                slope["min_effective_holdings"] = lambda x, y: (
                    float(y[0]) * (x / max(np.linalg.norm(x), 1e-300) - 1.0 / root_n), float(y[0]) * float(np.sum(x)) / (2.0 * root_n ** 3),
                )
            else:
                soft.append(("min_effective_holdings", lambda s: [cp.norm(w, 2) <= self.budget / root_n + s], self.budget / root_n))
                slope["min_effective_holdings"] = lambda x, y: (
                    float(y[0]) * x / max(np.linalg.norm(x), 1e-300), float(y[0]) * self.budget / (2.0 * root_n ** 3),
                )
        if self.max_turnover is not None and has_prev:
            lim = self.max_turnover
            soft.append(("max_turnover", lambda s, lim=lim, dto=dropped_turnover: [0.5 * cp.norm1(w - prev) + dto <= lim + s], lim))

        expo: Optional[pd.DataFrame] = None
        if self.factor_bounds:
            if self.factor_exposures is not None:
                fx = self.factor_exposures
                expo = self._as_of(fx, as_of, "factor exposures") if isinstance(fx.index, pd.MultiIndex) else fx
            else:
                expo = estimators.get("model_exposures")
                if expo is None:
                    expo = self.risk_model.exposures(as_of, assets, on_missing="drop")
            unknown = [k for k in self.factor_bounds if k not in expo.columns]
            if unknown:
                raise ValueError(f"{self.name}: unknown factor(s) in factor_bounds: {unknown}. Available: {list(expo.columns)[:20]}.")
            expo = expo.reindex(index=assets, columns=list(self.factor_bounds)).astype(float).fillna(0.0)
            for k, (lo, hi) in self.factor_bounds.items():
                a = expo[k].to_numpy(dtype=float)
                scale = max(float(np.abs(a).mean()), 1e-6) * max(self.budget, 1e-6)
                soft.append((f"factor:{k}", self._two_sided(a, w, ref, lo, hi), scale))
                slope[f"factor:{k}"] = self._two_sided_slope(a, lo, hi)

        labels: Optional[pd.Series] = None
        multi_labels: Optional[Dict[str, pd.Series]] = None
        if isinstance(self.groups, Mapping):
            multi_labels = {
                str(gname): self._by_asset(gobj, as_of, f"groups[{gname!r}]").reindex(assets)
                for gname, gobj in self.groups.items()
            }
            if self.group_bounds:
                global_default = self.group_bounds.get("*") if isinstance(self.group_bounds.get("*"), tuple) else None
                for gname, glab in multi_labels.items():
                    sub_spec = self.group_bounds.get(gname)
                    if isinstance(sub_spec, dict):
                        def_b = sub_spec.get("*", global_default)
                        lookup = sub_spec
                    else:
                        def_b = global_default
                        lookup = self.group_bounds
                    for g in pd.unique(glab.dropna()):
                        bounds = lookup.get(g, def_b)
                        if not isinstance(bounds, tuple):
                            continue
                        member = (glab == g).to_numpy(dtype=float)
                        soft.append((f"group:{gname}:{g}", self._two_sided(member, w, ref, bounds[0], bounds[1]), max(self.budget, 1e-6) * 0.05))
                        slope[f"group:{gname}:{g}"] = self._two_sided_slope(member, bounds[0], bounds[1])
        elif self.groups is not None:
            labels = self._by_asset(self.groups, as_of, "groups").reindex(assets)
            if self.group_bounds and labels is not None:
                default = self.group_bounds.get("*")
                for g in pd.unique(labels.dropna()):
                    bounds = self.group_bounds.get(g, default)
                    if bounds is None:
                        continue
                    member = (labels == g).to_numpy(dtype=float)
                    soft.append((f"group:{g}", self._two_sided(member, w, ref, bounds[0], bounds[1]), max(self.budget, 1e-6) * 0.05))
                    slope[f"group:{g}"] = self._two_sided_slope(member, bounds[0], bounds[1])

        if getattr(self, "asset_bounds", None):
            lb_vec, ub_vec = self._asset_bound_vectors(assets, lb=lb, ub=ub)
            hard = [w >= lb_vec, w <= ub_vec]
        else:
            lb_vec = np.full(n, float(lb), dtype=float)
            ub_vec = np.full(n, float(ub), dtype=float)
            hard = [w >= lb, w <= ub]
        if self.dollar_neutral:
            hard += [cp.sum(w) == 0.0, cp.norm1(w) <= self.budget]
        elif self.fully_invested:
            hard.append(cp.sum(w) == self.budget)
        else:
            hard.append(cp.sum(w) <= self.budget)
        hard += linked

        x_risk = w - bench if self.active_risk else w
        risk_weight = self.risk_aversion * v_scale / obj_scale
        risk_term = risk_weight * cp.sum_squares(root(bench if self.active_risk else np.zeros(n)))
        extra_terms: List[Any] = []                              # costs and the robust term
        if getattr(self, "cov_uncertainty", 0.0) > 0.0 and cov_unc_scaled_t.shape[0] > 0:
            # Exact Boyd et al. (2024, Markowitz++ Sec. 4.2) worst-case PSD factor-correlation uncertainty penalty:
            # sup_{||E||_inf <= rho_Sigma, I + E >= 0} x' V_tilde E V_tilde' x = rho_Sigma * ||V_tilde' x||_1^2
            cov_unc_vec = (expo_w - load_t @ bench if self.active_risk else expo_w) if expo_w is not None else (cov_unc_scaled_t @ x_risk)
            extra_terms.append(
                (self.risk_aversion * float(self.cov_uncertainty) * v_scale / obj_scale)
                * cp.square(cp.norm1(cov_unc_vec))
            )
        if se_vec is not None and getattr(self, "alpha_uncertainty", 0.0) > 0.0:
            se2 = se_vec * se_vec
            se2_sum = float(np.sum(se2))
            if se2_sum > 1e-30:
                if getattr(self, "net_zero_uncertainty", True) and n >= 2:
                    # Exact KKT worst-case penalty under Ceria & Stubbs (2006) net-zero ellipsoidal uncertainty
                    # {delta : sum_i delta_i^2 / se_i^2 <= kappa^2, sum_i delta_i = 0}
                    w_omega = se2 / se2_sum
                    u_expr = cp.multiply(se_vec, x_risk - (w_omega @ x_risk))
                else:
                    u_expr = cp.multiply(se_vec, x_risk)
                extra_terms.append((float(self.alpha_uncertainty) / obj_scale) * cp.norm(u_expr, 2))
        if self.turnover_penalty > 0.0 and current_weights is not None:
            extra_terms.append((self.turnover_penalty * amort / obj_scale) * cp.norm1(w - prev))
        if buy_vec is not None and current_weights is not None:
            extra_terms.append(((buy_vec * amort) / obj_scale) @ cp.pos(w - prev))
        if sell_vec is not None and current_weights is not None:
            extra_terms.append(((sell_vec * amort) / obj_scale) @ cp.pos(prev - w))
        if impact_vec is not None and current_weights is not None and np.any(impact_vec > 0.0):
            # Almgren et al. (2005) / Boyd et al. (2024, Markowitz++ Eq. 5) 3/2-power square-root market impact cone
            extra_terms.append(((impact_vec * amort) / obj_scale) @ cp.power(cp.abs(w - prev), 1.5))
        if borrow_vec is not None and np.any(borrow_vec > 0.0):
            # Boyd et al. (2024, Markowitz++ Eq. 4) per-bar short-position borrow holding cost
            extra_terms.append((borrow_vec / obj_scale) @ cp.pos(-w))
        if bellman_qp is not None:
            # Exact infinite-horizon Bellman continuation Hessian ((1 - rho) / 2) * ||G_cont^T (w - w_ref)||_2^2
            # and physical quadratic market impact ||L_imp^T (w - w_{t-1})||_2^2, keeping physical Sigma on all cones.
            c_root_t = bellman_qp.get("cont_root_t")
            c_center = bellman_qp.get("cont_center")
            if c_root_t is not None and c_root_t.size > 0:
                w_cnt = w if c_center is None else (w - c_center)
                extra_terms.append((1.0 / obj_scale) * cp.sum_squares(c_root_t @ w_cnt))
            if current_weights is not None:
                imp_d_sqrt = bellman_qp.get("imp_diag_sqrt")
                imp_r_t = bellman_qp.get("imp_root_t")
                if imp_d_sqrt is not None:
                    extra_terms.append((1.0 / obj_scale) * cp.sum_squares(cp.multiply(imp_d_sqrt, w - prev)))
                elif imp_r_t is not None:
                    extra_terms.append((1.0 / obj_scale) * cp.sum_squares(imp_r_t @ (w - prev)))
        objective = risk_term - (mu / obj_scale) @ w
        for term in extra_terms:
            objective = objective + term

        to_annual = obj_scale * float(self.ann_factor)           # objective -> utility per year
        names_info: Dict[str, Any] = {}
        few = None
        if self.max_names is not None or self.min_position is not None:
            total = (0.0, 0.0) if self.dollar_neutral else (self.budget if self.fully_invested else -np.inf, self.budget)
            free = self._solve_limits(objective, hard, soft, w, as_of, quiet=True)
            if free is None or not self._few_enough(free[0]):
                few = self._solve_names(
                    objective, sum(extra_terms, -(mu / obj_scale) @ w), risk_weight, hard, soft, w, estimators, cov, root_scale, bench, lb_vec, ub_vec, total,
                    per_bar, to_annual, as_of,
                )
                value, violation, names_info = few.weights, few.violation, {
                    "names_gap": max(few.value - few.bound, 0.0) * to_annual if np.isfinite(few.bound) else np.nan,
                    "names_cost": np.nan if free is None or free[1].any() or few.violation.any() else (few.value - free[2]) * to_annual,
                    "names_solves": few.n_solves,
                }
                built, duals = few.limits, (few.lower.dual_value, few.upper.dual_value)
            else:
                value, violation, _, built = free
                names_info = {"names_gap": 0.0, "names_cost": 0.0, "names_solves": 0}
        if few is None:
            if not names_info:
                value, violation, _, built = self._solve_limits(objective, hard, soft, w, as_of)
            duals = (hard[0].dual_value, hard[1].dual_value)
        unit = {"tracking_error": 1.0 / (per_bar * root_scale), "max_volatility": 1.0 / (per_bar * root_scale)}
        relaxed = {name: float(v * unit.get(name, 1.0)) for (name, _, _), v in zip(soft, violation) if v > 0.0}
        if self.min_effective_holdings is not None:
            if not np.any(np.abs(value) > 1e-7):                 # cash is not concentrated in anything
                relaxed.pop("min_effective_holdings", None)
            elif "min_effective_holdings" in relaxed:            # in names rather than in units of the 2-norm
                relaxed["min_effective_holdings"] = self.min_effective_holdings - self._effective_holdings(value)
            elif self.min_effective_holdings > n:
                relaxed["min_effective_holdings"] = self.min_effective_holdings - n
        status = "optimal"
        if relaxed:
            status = "relaxed"
            names_info.update({k: np.nan for k in ("names_gap", "names_cost") if k in names_info})
            warn(
                f"{self.name}: "
                + ("the constraints cannot all hold" if few is None or few.ruled_out else "the search found no choice of names that meets every limit")
                + f" on {pd.Timestamp(as_of).date()}; exceeded "
                + ", ".join(f"{k} by {v:.4g}" for k, v in relaxed.items()) + ".",
                RuntimeWarning,
            )

        weights = np.clip(np.asarray(value, dtype=float), lb_vec, ub_vec)
        weights[np.abs(weights) < (1e-7 if names_info else 1e-10)] = 0.0   # with a limit on names a trace of a position is none
        active = weights - bench
        if multi_labels is not None:
            grp_diag: Any = {
                gname: pd.Series(weights - ref, index=assets).groupby(glab.to_numpy()).sum()
                for gname, glab in multi_labels.items()
            }
        elif labels is not None:
            grp_diag = pd.Series(weights - ref, index=assets).groupby(labels.to_numpy()).sum()
        else:
            grp_diag = None
        est_impact_cost = 0.0
        if current_weights is not None and impact_vec is not None:
            est_impact_cost = float((impact_vec * (np.abs(weights - prev) ** 1.5)).sum())
        est_holding_cost = 0.0
        if borrow_vec is not None:
            est_holding_cost = float((borrow_vec * np.clip(-weights, 0.0, None)).sum())
        est_trade_cost = None
        if current_weights is not None and (
            buy_vec is not None or sell_vec is not None or impact_vec is not None or self.turnover_penalty > 0.0
        ):
            dw = weights - prev
            c_buy = float((buy_vec * np.clip(dw, 0.0, None)).sum()) if buy_vec is not None else 0.0
            c_sell = float((sell_vec * np.clip(-dw, 0.0, None)).sum()) if sell_vec is not None else 0.0
            c_sym = float(self.turnover_penalty * np.abs(dw).sum())
            est_trade_cost = c_buy + c_sell + c_sym + est_impact_cost
        alpha_unc_pen = 0.0
        if se_vec is not None and getattr(self, "alpha_uncertainty", 0.0) > 0.0:
            se2 = se_vec * se_vec
            se2_sum = float(np.sum(se2))
            if se2_sum > 1e-30:
                x_val = active if self.active_risk else weights
                if getattr(self, "net_zero_uncertainty", True) and n >= 2:
                    x_val = x_val - float((se2 @ x_val) / se2_sum)
                alpha_unc_pen = float(self.alpha_uncertainty * np.linalg.norm(se_vec * x_val, ord=2))
        cov_unc_pen = 0.0
        if getattr(self, "cov_uncertainty", 0.0) > 0.0 and cov_unc_raw_t.shape[0] > 0:
            x_cov = active if self.active_risk else weights
            cov_unc_pen = float(
                self.risk_aversion * float(self.cov_uncertainty) * (float(np.sum(np.abs(cov_unc_raw_t @ x_cov))) ** 2)
            )
        self.diagnostics_ = {
            "status": status,
            "as_of": pd.Timestamp(as_of),
            "n_assets": n,
            "dropped_assets": dropped,
            "predicted_vol": float(np.sqrt(max(weights @ cov @ weights, 0.0) * self.ann_factor)),
            "tracking_error": float(np.sqrt(max(active @ cov @ active, 0.0) * self.ann_factor)) if self.benchmark is not None else None,
            "turnover": float(0.5 * np.abs(weights - prev).sum() + dropped_turnover) if has_prev else None,
            "expected_trade_cost": est_trade_cost,
            "expected_impact_cost": est_impact_cost,
            "expected_holding_cost": est_holding_cost,
            "alpha_uncertainty_penalty": alpha_unc_pen,
            "cov_uncertainty_penalty": cov_unc_pen,
            "factor_exposures": None if expo is None else pd.Series(expo.to_numpy().T @ (weights - ref), index=expo.columns),
            "group_weights": grp_diag,
            "benchmark_coverage": None if self.benchmark is None else coverage,
            "relaxed": relaxed,
            "n_names": int((np.abs(weights) > 1e-7).sum()),
            "effective_holdings": float(np.abs(weights).sum() ** 2 / max(float(weights @ weights), 1e-300)) if weights.any() else 0.0,
            **names_info,
        }
        self._solution = {
            "assets": assets,
            "weights": np.asarray(value, dtype=float),
            "alpha": mu,
            "benchmark": bench if self.benchmark is not None else None,
            "previous": prev if current_weights is not None else None,
            "root": estimators.get("factor_form"),
            "cov": cov,
            "risk_aversion": self.risk_aversion,
            "active_risk": self.active_risk,
            "equality": self.dollar_neutral or self.fully_invested,
            "budget": 0.0 if self.dollar_neutral else self.budget,
            "ann_factor": float(self.ann_factor),
            "scale": obj_scale,
            "lower": lb_vec,
            "bound_duals": duals,
            "budget_dual": 0.0 if hard[2].dual_value is None else hard[2].dual_value,
            "gross_dual": hard[3].dual_value if self.dollar_neutral else None,
            "names": None if few is None else few.names,
            "relaxed": list(relaxed),
            "limits": [
                (name, *(slope[name](np.asarray(value, dtype=float), duals_) if name in slope else (None, float(np.sum(np.abs(duals_[0]))))))
                for name, duals_ in (
                    (name, [np.asarray(c.dual_value, dtype=float) for c in cons])
                    for (name, _, _), cons in zip(soft, built) if cons and all(c.dual_value is not None for c in cons)
                )
            ],
            "root_scale": root_scale,
            "costs": (
                amort * (self.turnover_penalty + (buy_vec if buy_vec is not None else 0.0)) * np.ones(n),
                amort * (self.turnover_penalty + (sell_vec if sell_vec is not None else 0.0)) * np.ones(n),
            ) if current_weights is not None else None,
            "market_impact": (amort * impact_vec) if (current_weights is not None and impact_vec is not None and np.any(impact_vec > 0.0)) else None,
            "short_borrow": borrow_vec if (borrow_vec is not None and np.any(borrow_vec > 0.0)) else None,
            "cov_uncertainty": (self.risk_aversion * float(self.cov_uncertainty), cov_unc_raw_t) if (getattr(self, "cov_uncertainty", 0.0) > 0.0 and cov_unc_raw_t.shape[0] > 0) else None,
            "uncertainty": None if se_vec is None else (self.alpha_uncertainty, se_vec, self.net_zero_uncertainty and n >= 2),
        }
        return pd.Series(weights, index=assets, dtype=float)

    def attribution(self) -> ConstraintAttribution:
        """
        What each constraint did to the last portfolio: see :class:`~.constraint_attribution.ConstraintAttribution`.

        It describes the solution of the optimization, before ``leverage`` and ``vol_target``. For
        :class:`GarleanuPedersenOptimizer` that is the aim portfolio, not the step towards it.
        """
        if self._solution is None:
            raise RuntimeError(f"{self.name}: call transform before attribution.")
        if self._solution["relaxed"]:
            warn(
                f"{self.name}: some limits were relaxed ({', '.join(self._solution['relaxed'])}), which leaves next to no room between "
                "the limits: the parts still add up, but shadow prices and the transfer coefficient mean little.",
                RuntimeWarning,
                stacklevel=2,
            )
        report = attribute_constraints(self._solution)
        if report.residual > 1e-3:
            warn(
                f"{self.name}: the parts miss the weights by up to {report.residual:.2g}, so the solver's multipliers are not accurate enough "
                "to split this portfolio.",
                RuntimeWarning,
                stacklevel=2,
            )
        return report

    def names_frontier(
        self,
        signals: Optional[pd.Series] = None,
        current_weights: Optional[pd.Series] = None,
        names: Sequence[int] = (5, 10, 15, 20, 30, 50),
        order_fee: float = 0.0,
        account: Optional[float] = None,
        orders_per_name: float = 12.0,
    ) -> pd.DataFrame:
        """
        The same problem with at most ``k`` names for several ``k``: what each number of names costs and what it saves in fees.

        A broker that charges a flat fee for an order makes many small positions expensive for a small account, and few names cost
        expected return and tracking error. ``net_utility`` puts both on one scale, so its maximum is the number of names that the
        account should hold for these forecasts.

        Parameters
        ----------
        signals, current_weights
            As in ``transform``. ``fit`` must have been called.
        names : sequence of int
            Values of ``max_names`` to try. A value for which no portfolio was found that holds the budget and meets every limit
            gives a row of missing values.
        order_fee, account : float
            Fee of one order and value of the account, in the same currency.
        orders_per_name : float
            Orders per name held and per year: 12 when every position is adjusted every month.

        Returns
        -------
        pd.DataFrame
            Indexed by ``max_names``: ``n_names``, ``predicted_vol``, ``tracking_error``, ``expected_return`` (of the portfolio, or over
            the benchmark with ``active_risk``), ``names_cost`` and ``names_gap`` (utility per year, see ``diagnostics_``), ``fees`` (per
            year, as a share of the account) and ``net_utility = -names_cost - fees``.
        """
        if not self._is_fitted:
            raise RuntimeError(f"{self.name} must be fitted before names_frontier.")
        if float(order_fee) < 0.0 or float(orders_per_name) < 0.0:
            raise ValueError("order_fee and orders_per_name must be >= 0.")
        if float(order_fee) > 0.0 and (account is None or not float(account) > 0.0):
            raise ValueError("order_fee needs the value of the account.")
        rows = {}
        for k in sorted({int(k) for k in names}):
            trial = copy.deepcopy(self)
            trial.max_names = k
            trial.name = f"{self.name}(max_names={k})"
            try:
                trial._check_names(k)
                trial._compute_weights(trial.estimators, signals, current_weights)
            except TooFewNamesError:
                rows[k] = {}
                continue
            d, s = trial.diagnostics_, trial._solution
            if d["relaxed"]:
                rows[k] = {}
                continue
            held = s["weights"] - (s["benchmark"] if self.active_risk else 0.0)
            rows[k] = {
                "n_names": d["n_names"], "predicted_vol": d["predicted_vol"],
                "tracking_error": np.nan if d["tracking_error"] is None else d["tracking_error"],
                "expected_return": float(s["alpha"] @ held) * s["ann_factor"],
                "names_cost": d["names_cost"], "names_gap": d["names_gap"],
                "fees": 0.0 if not order_fee else d["n_names"] * float(orders_per_name) * float(order_fee) / float(account),
            }
        columns = ["n_names", "predicted_vol", "tracking_error", "expected_return", "names_cost", "names_gap", "fees"]
        out = pd.DataFrame([[row.get(c, np.nan) for c in columns] for row in rows.values()], index=list(rows), columns=columns, dtype=float)
        out["net_utility"] = -out["names_cost"] - out["fees"]
        out.index.name = "max_names"
        return out

    # ------------------------------------------------------------------------------------ few names
    def _few_enough(self, x: np.ndarray) -> bool:
        """Whether the portfolio without a limit on names respects it anyway (weights below 1e-7 count as zero)."""
        size = np.abs(x)
        return bool(
            (self.max_names is None or int((size > 1e-7).sum()) <= self.max_names)
            and (self.min_position is None or not ((size > 1e-7) & (size < self.min_position - 1e-9)).any())
        )

    def _solve_names(
        self, objective: Any, rest: Any, risk_weight: float, hard: List[Any], soft: List[Tuple[str, Any, float]], w: Any,
        estimators: Dict[str, Any], cov: np.ndarray, root_scale: float, bench: np.ndarray, lower: np.ndarray, upper: np.ndarray,
        total: Tuple[float, float], per_bar: float, to_annual: float, as_of: Any,
    ) -> Any:
        if estimators.get("factor_form") is not None:
            load, sd = estimators["factor_form"]
        else:
            load, sd = split_diagonal(self._regularize_cov_matrix(cov))
        limit = {"tracking_error": (self.tracking_error, bench), "max_volatility": (self.max_volatility, np.zeros(len(bench)))}
        problem = FewNamesProblem(
            w=w, objective=objective, rest=rest, risk_weight=risk_weight, load=load * root_scale, sd=sd * root_scale,
            center=bench if self.active_risk else np.zeros(len(bench)), lower=lower, upper=upper, hard=hard[2:],
            soft=lambda slack: [build(slack[j]) for j, (_, build, _) in enumerate(soft)],
            soft_scales=np.array([scale for _, _, scale in soft], dtype=float),
            risk_limits=[(j, limit[name][1], limit[name][0] * per_bar * root_scale) for j, (name, _, _) in enumerate(soft) if name in limit],
            total=total,
            run=lambda prob: self._run(prob, w),
        )
        found = solve_few_names(
            problem, self.max_names, self.min_position, self.names_search, tolerance=_NAMES_TOLERANCE / to_annual,
            relax=self.on_infeasible == "relax",
        )
        if found is None:
            raise TooFewNamesError(
                f"{self.name}: no portfolio with "
                + " and ".join(
                    ([f"at most {self.max_names} names"] if self.max_names is not None else [])
                    + ([f"positions of at least {self.min_position:g}"] if self.min_position is not None else [])
                )
                + f" was found that satisfies the constraints on {pd.Timestamp(as_of).date()}."
            )
        return found

    @staticmethod
    def _two_sided(a: np.ndarray, w: Any, ref: np.ndarray, lo: float, hi: float) -> Any:
        def build(s: Any) -> List[Any]:
            cons = []
            value = a @ (w - ref)
            if np.isfinite(hi):
                cons.append(value <= hi + s)
            if np.isfinite(lo):
                cons.append(value >= lo - s)
            return cons

        return build

    @staticmethod
    def _two_sided_slope(a: np.ndarray, lo: float, hi: float) -> Any:
        def slope(x: np.ndarray, duals: List[np.ndarray]) -> Tuple[np.ndarray, float]:
            # Only the difference is known when both sides hold, as they do for a target (lo == hi).
            sides = ([1.0] if np.isfinite(hi) else []) + ([-1.0] if np.isfinite(lo) else [])
            net = sum((sign * float(y) for sign, y in zip(sides, duals)), 0.0)
            return net * a, abs(net)

        return slope

    def _solve_limits(
        self, objective: Any, hard: List[Any], soft: List[Tuple[str, Any, float]], w: Any, as_of: Any, quiet: bool = False
    ) -> Any:
        """
        ``(weights, violation of each limit, objective, constraints of each limit)``. When the limits conflict, the
        smallest total violation, each measured relative to the size of its own limit. ``quiet`` returns ``None`` where
        the constraints cannot hold and ``on_infeasible`` is "raise".
        """
        built = [build(0.0) for _, build, _ in soft]
        none = np.zeros(len(soft))
        value, best = self._solve(objective, hard + [c for cons in built for c in cons], w)
        if value is not None:
            return value, none, best, built
        if self.on_infeasible == "raise" or not soft:
            if quiet:
                return None
            raise ValueError(
                f"{self.name}: the constraints cannot all be satisfied on {pd.Timestamp(as_of).date()}"
                + ("." if soft else " (weight bounds and budget are inconsistent).")
            )
        slack = cp.Variable(len(soft), nonneg=True)
        scales = np.array([sc for _, _, sc in soft], dtype=float)
        loose = [c for j, (_, build, _) in enumerate(soft) for c in build(slack[j])]
        phase1, _ = self._solve(cp.sum(cp.multiply(1.0 / scales, slack)), hard + loose, w, also=slack)
        if phase1 is None:
            raise ValueError(f"{self.name}: weight bounds and budget are inconsistent on {pd.Timestamp(as_of).date()}.")
        viol = np.maximum(np.asarray(slack.value, dtype=float), 0.0)
        viol = np.where(viol > 1e-7 * scales, viol, 0.0)         # zero: the first solve failed numerically, the retry meets every limit
        allowed = viol * (1.0 + 1e-4) + 1e-7 * scales
        built = [build(allowed[j]) for j, (_, build, _) in enumerate(soft)]
        value, best = self._solve(objective, hard + [c for cons in built for c in cons], w)
        return (phase1 if value is None else value), viol, best, built

    def _solve(self, objective: Any, constraints: List[Any], w: Any, also: Any = None) -> Tuple[Optional[np.ndarray], float]:
        """The weights and the objective, or ``(None, nan)`` when the problem is infeasible or the solver fails."""
        prob = cp.Problem(cp.Minimize(objective), constraints)
        if not self._run(prob, w, also):
            return None, np.nan
        return np.asarray(w.value, dtype=float), float(prob.value)

    def _run(self, prob: Any, w: Any, also: Any = None) -> bool:
        for solver in dict.fromkeys([self.solver, "CLARABEL", "SCS"]):
            try:
                prob.solve(solver=solver)
            except cp.error.DCPError:  # pragma: no cover - a mistake in the formulation, not a failure of the solver
                raise
            except Exception:  # a solver that is not installed, or a numerical failure: try the next one
                continue
            if prob.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} and w.value is not None and np.all(np.isfinite(w.value)):
                if also is not None and (also.value is None or not np.all(np.isfinite(also.value))):
                    continue
                return True
            if prob.status == cp.INFEASIBLE:
                return False
        return False
