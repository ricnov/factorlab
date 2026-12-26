"""
Portfolios with few names or with a smallest position, and how far they can be from the best one.

"At most ``k`` names" and "either nothing or at least ``m``" make a convex portfolio problem a combinatorial one:
with 500 stocks and 20 names there are 10^35 sets to choose from. The usual shortcut keeps the largest weights of the
unrestricted portfolio and says nothing about what it gave up. The method here gives a portfolio and a bound.

**The bound.** Write the variance as ``|L' x|^2 + sum_i d_i x_i^2`` with ``d`` a specific variance of each asset, and
introduce ``0 <= z_i <= 1``, one per asset, with ``sum z_i <= k``. In a portfolio of at most ``k`` names ``z_i`` is 1 for
the names held, and ``x_i^2 <= t_i z_i`` lets ``t_i`` stand for ``x_i^2``. Allowing fractional ``z`` gives a second-order cone
program whose optimum is at least as good as that of every portfolio with ``k`` names: a bound. The term ``x_i^2 / z_i`` (the
perspective of the square; Frangioni and Gentile 2006, Günlük and Linderoth 2010) is what makes it tight. Without it a name
could be held at a fraction of its limit for the same fraction of a name, and the bound would be useless. Bertsimas and
Cory-Wright (2022) use the same relaxation with a ridge penalty in the role of ``d``; a factor risk model does not need the
penalty, because its specific variances are a diagonal term already. A covariance matrix without factors is split into the
largest multiple of its own diagonal that leaves it positive semidefinite and the rest.

**The portfolio.** The ``k`` largest ``z`` are the names (or, where their bounds cannot hold the budget, the best names whose
bounds can), the original problem is solved on them, and a local search adds, drops and swaps names, most promising first,
until nothing improves, the bound is reached or the number of solves is used up. With a smallest position and no need to be
fully invested, holding nothing is a candidate too.

The difference between the two is the *gap*: no portfolio with the same limits can be better by more than that. It says that
the search is good, not that the forecasts are.

References
----------
* Bertsimas, D. and Cory-Wright, R. (2022). A Scalable Algorithm for Sparse Portfolio Selection. INFORMS Journal on Computing
  34(3).
* Frangioni, A. and Gentile, C. (2006). Perspective cuts for a class of convex 0-1 mixed integer programs. Mathematical
  Programming 106.
* Günlük, O. and Linderoth, J. (2010). Perspective reformulations of mixed integer nonlinear programs with indicator
  variables. Mathematical Programming 124.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

try:
    import cvxpy as cp
except ImportError:  # pragma: no cover - cvxpy is a declared dependency
    cp = None

__all__ = ["FewNamesProblem", "FewNamesSolution", "TooFewNamesError", "split_diagonal", "solve_few_names"]

_CANDIDATES_IN, _CANDIDATES_OUT = 6, 4      # names tried for entry and for exit in one round of the search
_NO_VIOLATION = 1e-6                        # sum of the relative violations of the limits that counts as none


class TooFewNamesError(ValueError):
    """The budget or the limits do not fit into the number of names or the smallest position asked for."""


def split_diagonal(cov: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    ``(load, sd)`` with ``cov = load @ load.T + diag(sd ** 2)`` and ``sd ** 2`` the largest common share of the variances.

    The share is the smallest eigenvalue of the correlation matrix. With a nearly singular matrix it is close to zero and
    the bound of a few-names portfolio is loose; a shrunk covariance or a factor model gives more.
    """
    vol = np.sqrt(np.diag(cov))
    evals, evecs = np.linalg.eigh(cov / np.outer(vol, vol))
    share = max(float(evals[0]), 0.0)
    return vol[:, None] * evecs * np.sqrt(np.maximum(evals - share, 0.0)), vol * np.sqrt(share)


@dataclass
class FewNamesProblem:
    """
    A minimization over the weights ``w``: ``objective = risk_weight * |[load' ; sd] (w - center)|^2 + rest``.

    ``hard`` are the constraints that are never given up, without the bounds of single weights. ``soft(slack)`` builds the
    portfolio-level limits, one list of constraints per limit, for a vector of slacks measured against ``soft_scales``.
    ``risk_limits`` repeats the limits on a volatility as ``(position in soft, center, limit)``: the relaxation states them
    with the tighter form of the square. ``total`` is the smallest and the largest sum of the weights that ``hard`` allows.
    ``run`` solves a cvxpy problem and says whether ``w`` has a value.
    """

    w: Any
    objective: Any
    rest: Any
    risk_weight: float
    load: np.ndarray
    sd: np.ndarray
    center: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    hard: List[Any]
    soft: Callable[[Any], List[List[Any]]]
    soft_scales: np.ndarray
    risk_limits: Sequence[Tuple[int, np.ndarray, float]]
    total: Tuple[float, float]
    run: Callable[[Any], bool]


@dataclass
class FewNamesSolution:
    """
    Weights, names held, objective and its bound in the units of the problem, violations, and the constraints with their duals.

    ``ruled_out`` says that no set of names can meet every limit. When it is ``False`` and there are violations, the search
    did not find such a set, which does not prove that there is none.
    """

    weights: np.ndarray
    names: np.ndarray
    value: float
    bound: float
    violation: np.ndarray
    ruled_out: bool
    n_solves: int
    lower: Any
    upper: Any
    limits: List[List[Any]]


def _flat(lists: Sequence[Sequence[Any]]) -> List[Any]:
    return [c for group in lists for c in group]


class _Search:
    def __init__(self, p: FewNamesProblem, k: int, floor: np.ndarray, budget: int, tolerance: float):
        self.p, self.k, self.floor, self.budget, self.tolerance = p, k, floor, budget, tolerance
        self.n, self.n_soft, self.solves = len(p.lower), len(p.soft_scales), 0
        self.forced = (p.lower > 0.0) | (p.upper < 0.0)
        self.usable = (p.upper > 0.0) | (p.lower < 0.0)
        self.lo, self.hi = cp.Parameter(self.n), cp.Parameter(self.n)
        self.allowed = cp.Parameter(max(self.n_soft, 1), nonneg=True, value=np.zeros(max(self.n_soft, 1)))
        self.slack = cp.Variable(max(self.n_soft, 1), nonneg=True)
        self.box = [p.w >= self.lo, p.w <= self.hi]
        self.limits = p.soft(self.allowed)
        self.main = cp.Problem(cp.Minimize(p.objective), self.box + p.hard + _flat(self.limits))
        self.least = None
        if self.n_soft:
            total = cp.sum(cp.multiply(1.0 / p.soft_scales, self.slack))
            self.least = cp.Problem(cp.Minimize(total), self.box + p.hard + _flat(p.soft(self.slack)))

    # ------------------------------------------------------------------------------- one set of names
    def on(self, names: np.ndarray, problem: Any) -> Optional[Tuple[float, np.ndarray]]:
        self.lo.value = np.where(names, self.floor, 0.0)
        self.hi.value = np.where(names, self.p.upper, 0.0)
        self.solves += 1
        if not self.p.run(problem):
            return None
        return float(problem.value), np.asarray(self.p.w.value, dtype=float)

    def top(self, score: np.ndarray, size: int) -> np.ndarray:
        order = np.argsort(-np.where(self.forced, np.inf, np.where(self.usable, score, -np.inf)), kind="stable")
        names = np.zeros(self.n, dtype=bool)
        names[order[:size]] = True
        return names & self.usable

    def first(self, share: np.ndarray, size: int) -> Optional[np.ndarray]:
        """
        The ``size`` names with the largest ``share`` or, when their bounds cannot hold the budget, the best names whose bounds
        can: a small integer program with one row per side of the budget. ``None`` when no ``k`` names can.
        """
        low, high = self.p.total
        rows, need = np.vstack([self.p.upper, -self.floor]), np.array([low, -high])
        names = self.top(share, size)
        if (rows[:, names].sum(axis=1) >= need - 1e-12).all():
            return names
        finite = np.isfinite(need)
        rows = np.clip(rows, -1e6, 1e6)                          # a missing bound is infinite
        found = milp(
            1e-3 - share,                                        # a name without any share comes in only when it is needed
            constraints=[LinearConstraint(rows[finite], need[finite], np.inf), LinearConstraint(np.ones((1, self.n)), -np.inf, self.k)],
            bounds=Bounds(self.forced.astype(float), (self.usable | self.forced).astype(float)), integrality=np.ones(self.n),
        )
        if found.x is None:
            return None
        names = found.x > 0.5
        for i in np.argsort(-share, kind="stable"):              # more names never hurt where a weight can be zero
            if names.sum() >= size:
                break
            names[i] |= self.usable[i] and self.floor[i] <= 0.0 <= self.p.upper[i]
        return names

    # --------------------------------------------------------------------------------- the relaxation
    def relaxation(self) -> Tuple[float, Optional[np.ndarray]]:
        """The bound (``-inf`` when no set of names meets every limit) and the fractional choice ``z``."""
        p, d = self.p, self.p.sd ** 2
        z, t = cp.Variable(self.n), cp.Variable(self.n)

        def variance(center: np.ndarray) -> Any:
            return cp.sum_squares(p.load.T @ (p.w - center)) + d @ t - 2.0 * ((d * center) @ p.w) + float(d @ center ** 2)

        cone = p.hard + [
            z >= self.forced.astype(float), z <= self.usable.astype(float), cp.sum(z) <= self.k,
            p.w >= cp.multiply(self.floor, z), p.w <= cp.multiply(p.upper, z),
            cp.SOC(t + z, cp.vstack([2.0 * p.w, t - z]), axis=0),
        ]
        strict = _flat(p.soft(np.zeros(self.n_soft))) + [variance(c) <= lim ** 2 for _, c, lim in p.risk_limits]
        problem = cp.Problem(cp.Minimize(p.risk_weight * variance(p.center) + p.rest), cone + strict)
        if p.run(problem):
            return float(problem.value), np.asarray(z.value, dtype=float)
        if not self.n_soft:
            return -np.inf, None
        at_risk = {j: (c, lim) for j, c, lim in p.risk_limits}
        extra = cp.Variable(self.n_soft, nonneg=True)            # of the variance for a limit on risk, of the limit otherwise
        size = np.array([2.0 * at_risk[j][1] * s if j in at_risk else s for j, s in enumerate(p.soft_scales)])
        groups = p.soft(extra)
        loose = _flat([[] if j in at_risk else g for j, g in enumerate(groups)])
        loose += [variance(c) <= lim ** 2 + extra[j] for j, (c, lim) in at_risk.items()]
        if not p.run(cp.Problem(cp.Minimize(cp.sum(cp.multiply(1.0 / size, extra))), cone + loose)):
            return -np.inf, None
        return -np.inf, np.asarray(z.value, dtype=float)

    # ------------------------------------------------------------------------------- the local search
    def _steps(self, names: np.ndarray, out: Sequence[Tuple[int, float]], come: Sequence[Tuple[int, float]]) -> List[np.ndarray]:
        """Swaps, drops and additions, best expected improvement first."""
        options = [(g - c, i, j) for i, c in out for j, g in come]
        if names.sum() > 1:
            options += [(-c, i, None) for i, c in out]
        if names.sum() < self.k:
            options += [(g, None, j) for j, g in come]
        steps = []
        for _, drop, add in sorted(options, key=lambda o: -o[0]):
            other = names.copy()
            if drop is not None:
                other[drop] = False
            if add is not None:
                other[add] = True
            steps.append(other)
        return steps

    def by_objective(self, names: np.ndarray, x: np.ndarray) -> List[np.ndarray]:
        """
        Steps ordered by what a quadratic model of the objective expects of them. A name outside is worth its reduced profit,
        read from the dual values of its bounds; a name inside costs ``c x_i^2 / [M^-1]_ii`` with ``M`` the covariance of the
        names held, the rule of the optimal brain surgeon.
        """
        p, d = self.p, self.p.sd ** 2
        curve = p.risk_weight
        for j, center, _ in p.risk_limits:                       # a binding limit on risk acts as more risk aversion
            dual = self.limits[j][0].dual_value
            size = float(np.sqrt(np.sum((p.load.T @ (x - center)) ** 2) + d @ (x - center) ** 2))
            curve += 0.0 if dual is None or size <= 0.0 else float(np.sum(np.abs(dual))) / (2.0 * size)
        lower = np.zeros(self.n) if self.box[0].dual_value is None else np.asarray(self.box[0].dual_value, dtype=float)
        upper = np.zeros(self.n) if self.box[1].dual_value is None else np.asarray(self.box[1].dual_value, dtype=float)
        held, free = np.flatnonzero(names & ~self.forced), np.flatnonzero(~names & self.usable)
        inside = np.flatnonzero(names)
        inner = p.load[inside] @ p.load[inside].T + np.diag(d[inside])
        typical = float(np.mean(np.diag(inner))) if len(inside) else float(np.mean(d))
        inner[np.diag_indices_from(inner)] += 1e-10 * typical
        stiff = np.zeros(self.n)
        stiff[inside] = 1.0 / np.maximum(np.diag(np.linalg.inv(inner)), 1e-300)
        loss = curve * x[held] ** 2 * stiff[held] - np.maximum(lower[held], 0.0) * np.abs(self.floor[held])
        profit = upper[free] - lower[free]
        own = curve * d[free] + 1e-12 * curve * typical + 1e-300
        if not len(inside):                                      # the first name brings its factor risk too
            own = own + curve * np.sum(p.load[free] ** 2, axis=1)
        enter = np.where(
            profit >= 0.0,
            np.clip(profit / (2.0 * own), np.maximum(self.floor[free], 0.0), np.maximum(p.upper[free], 0.0)),
            np.clip(profit / (2.0 * own), np.minimum(self.floor[free], 0.0), 0.0),
        )
        gain = profit * enter - own * enter ** 2
        return self._steps(
            names,
            [(int(held[i]), float(loss[i])) for i in np.argsort(loss, kind="stable")[:_CANDIDATES_OUT]],
            [(int(free[i]), float(gain[i])) for i in np.argsort(-gain, kind="stable")[:_CANDIDATES_IN]],
        )

    def by_share(self, share: np.ndarray) -> Callable[[np.ndarray, np.ndarray], List[np.ndarray]]:
        """Steps that bring in the names with the largest ``z`` for those with the smallest weights."""

        def steps(names: np.ndarray, x: np.ndarray) -> List[np.ndarray]:
            held, free = np.flatnonzero(names & ~self.forced), np.flatnonzero(~names & self.usable)
            top = 1.0 + float(np.max(np.abs(x), initial=0.0))
            return self._steps(
                names,
                [(int(i), float(abs(x[i])) / top) for i in held[np.argsort(np.abs(x[held]), kind="stable")][:_CANDIDATES_OUT]],
                [(int(j), float(share[j])) for j in free[np.argsort(-share[free], kind="stable")][:_CANDIDATES_IN]],
            )

        return steps

    def descend(
        self, problem: Any, names: np.ndarray, steps: Callable[[np.ndarray, np.ndarray], List[np.ndarray]], target: float, budget: int,
        tolerance: float,
    ) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
        """First improvement among the steps, again and again; ``(value, weights, names)``."""
        first = self.on(names, problem)
        if first is None:
            return None
        value, x = first
        tried, end = {names.tobytes()}, self.solves + budget
        while self.solves < end and value - target > tolerance:
            for other in steps(names, x):
                if self.solves >= end:
                    break
                if other.tobytes() in tried:
                    continue
                tried.add(other.tobytes())
                found = self.on(other, problem)
                if found is not None and found[0] < value - 1e-8 * max(abs(value), 1e-4):
                    value, x, names = found[0], found[1], other
                    break
            else:
                break
        return value, x, names


def solve_few_names(
    p: FewNamesProblem,
    max_names: Optional[int] = None,
    min_position: Optional[float] = None,
    search: int = 60,
    tolerance: float = 0.0,
    relax: bool = True,
) -> Optional[FewNamesSolution]:
    """
    Solve ``p`` with at most ``max_names`` nonzero weights, each of them at least ``min_position``.

    ``search`` is the largest number of solves of the local search and ``tolerance`` the gap, in the units of the
    objective, at which it stops. When the limits of ``soft`` cannot all hold with that few names, ``relax`` decides
    between the smallest total violation that the search finds and ``None``; the bound is then ``-inf``. ``None`` is also the
    answer when weight bounds, budget and number of names contradict each other.

    An asset whose upper bound is below ``min_position`` cannot be held, unless its own lower bound requires it: it then
    keeps its own bounds.
    """
    n = len(p.lower)
    k = n if max_names is None else min(int(max_names), n)
    if min_position is not None:
        p = replace(p, upper=np.where((p.lower <= 0.0) & (p.upper > 0.0) & (p.upper < min_position), 0.0, p.upper))
    if int(((p.lower > 0.0) | (p.upper < 0.0)).sum()) > k:
        return None
    floor = p.lower if min_position is None else np.where(p.upper > 0.0, np.maximum(p.lower, np.minimum(min_position, p.upper)), p.lower)
    s = _Search(p, k, floor, int(search), float(tolerance))
    bound, share = s.relaxation()
    if share is None or (not np.isfinite(bound) and not relax):
        return None

    # Holding nothing can beat every smallest position, and can meet a limit that every one of them breaks.
    nothing = np.zeros(n, dtype=bool)
    can_be_empty = min_position is not None and p.total[0] <= 0.0 <= p.total[1] and not s.forced.any()
    cash = s.on(nothing, s.main) if can_be_empty else None

    # With a smallest position every name costs something, so the search starts from as many as the relaxation asks for.
    names = s.first(share, k if min_position is None else min(k, max(1, int(np.ceil(float(share.sum()) - 1e-4)))))
    violation, ruled_out, given_up = np.zeros(s.n_soft), not np.isfinite(bound), False
    found = None if ruled_out or names is None else s.descend(s.main, names, s.by_objective, bound, int(search), s.tolerance)
    if found is None and names is not None and s.least is not None:
        nearest = s.descend(s.least, names, s.by_share(share), 0.0, int(search), _NO_VIOLATION)
        if nearest is not None:
            amount, _, names = nearest
            if can_be_empty and cash is None and amount > _NO_VIOLATION:
                empty = s.on(nothing, s.least)
                if empty is not None and empty[0] < amount:
                    amount, names = empty[0], nothing
            s.on(names, s.least)
            slacks = np.maximum(np.asarray(s.slack.value, dtype=float), 0.0)
            given_up = amount > _NO_VIOLATION
            if given_up:
                violation = np.where(slacks > 1e-7 * p.soft_scales, slacks, 0.0)
            if relax or not given_up:
                s.allowed.value = violation * (1.0 + 1e-4) + 1e-7 * p.soft_scales
                found = s.descend(s.main, names, s.by_objective, bound, 0 if given_up else int(search), s.tolerance)
    if cash is not None and (found is None or given_up or cash[0] < found[0]):
        violation, given_up = np.zeros(s.n_soft), False
        s.allowed.value = np.zeros(max(s.n_soft, 1))
        found = s.descend(s.main, nothing, s.by_objective, bound, int(search), s.tolerance)
    if found is None:
        return None
    if given_up:
        bound = -np.inf                                           # other names could trade a violation against the objective
    value, x, names = found
    last = s.on(names, s.main)                                    # leaves the dual values of the answer in the constraints
    if last is not None:
        value, x = last
    x = np.where(names, np.clip(x, floor, p.upper), 0.0)          # the solver keeps to the bounds up to its tolerance
    return FewNamesSolution(x, names, value, bound, violation, ruled_out, s.solves, s.box[0], s.box[1], s.limits)
