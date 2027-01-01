"""
What the constraints and the trading costs did to an optimized portfolio.

An optimized portfolio is the one the forecasts want, bent by limits: long only, a cap on each name, a tracking error, a
turnover limit, costs. At the optimum the first-order conditions say by how much each of them pulls. For

    max  mu'w - lambda x'Q x - kappa |se x| - costs(w - w_prev)      x = w - benchmark (or w)

under limits ``g_c(w) <= u_c`` with multipliers ``y_c``, and with ``Q`` the covariance,

    2 lambda_e Q x = mu - uncertainty - trading - sum_c y_c grad g_c(w),

where a binding limit on tracking error or volatility does not appear as a pull of its own but as a higher risk
aversion, ``lambda_e = lambda + y / (2 sigma)``. Multiplying by ``Q^-1 / (2 lambda_e)`` writes the portfolio as a sum of
portfolios, one per term: the part ``mu`` wants, and one part per constraint. The sum is exact, so any linear quantity splits
the same way: expected return, exposures, and the realised return of the next month (:meth:`ConstraintAttribution.realized`).

When the budget is fixed (fully invested or dollar neutral), every part is made self-financing by hedging it with the
minimum-variance portfolio. The parts then add up to the difference between the portfolio and the one that would be held
without any forecast or limit (``reference``): the benchmark, or the minimum-variance portfolio when risk is not measured
against a benchmark.

Two summary numbers follow. The *transfer coefficient* (Clarke, de Silva and Thorley 2002) is the correlation, under the
risk model, between the portfolio's deviation from its reference and the deviation the forecasts alone would give. The
expected information ratio is the unconstrained one times this number: 1 means that nothing is lost, 0.3 that a third is
left. *Shadow prices* are the multipliers in units one can read: the expected utility per year that one more unit of a limit
would add, for a small change.

A part is a marginal effect with everything else in place. It is not what the portfolio would gain if the constraint were
removed, because the others would then bind differently; for that, solve again without it.

References
----------
* Clarke, R., de Silva, H. and Thorley, S. (2002). Portfolio Constraints and the Fundamental Law of Active Management.
  Financial Analysts Journal 58(5).
* Stubbs, R. and Vandenbussche, D. (2010). Constraint Attribution. Journal of Portfolio Management 36(4).
* Lo, A. and Zhang, R. (2025). Performance Attribution for Portfolio Constraints. Management Science 71(9).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy.optimize import brentq

__all__ = ["ConstraintAttribution", "attribute_constraints"]

_KINK = 1e-5           # trades and weights smaller than this may be none: their pull is read from the first-order condition
_NO_RISK = 1e-6        # volatility per year, against the reference, below which a portfolio counts as the reference itself
_NEGLIGIBLE = 1e-9     # utility or return per year below which a multiplier counts as zero


@dataclass
class ConstraintAttribution:
    """
    Split of one optimized portfolio by forecast, costs and constraint.

    Attributes
    ----------
    parts : pd.DataFrame
        Assets x parts. Their sum is ``weights - reference``. ``"alpha"`` is what the forecasts want at the risk the portfolio
        ends up with; the other columns are ``"min_weight"``, ``"max_weight"``, ``"min_position"``, ``"max_names"``,
        ``"costs"``, ``"alpha_uncertainty"``, ``"budget"`` (only when it is an upper limit), ``"gross"`` and the names of the
        portfolio-level limits that bind. Terms without effect are left out.
    summary : pd.DataFrame
        One row per part: ``expected_return`` (per year), ``risk_share`` (contribution to the variance of the total, which
        adds up to 1) and ``size`` (half the sum of absolute weights), with a last row ``"total"``.
    shadow_prices : pd.Series
        Expected utility per year gained per unit of each binding portfolio-level limit: per 1.00 of tracking error,
        turnover, group weight or exposure, and per name by which ``min_effective_holdings`` is lowered. Divide by 100 for one
        percentage point of weight, turnover or volatility. For a target (a bound with equal sides) it is the size of the gain
        from moving the target in the better direction.
    transfer_coefficient : float
        Correlation between the portfolio and the forecasts' own portfolio under the risk model; missing, like ``risk_share``,
        when the portfolio is its reference.
    risk_aversion : float
        Effective risk aversion ``lambda_e``: the optimizer's own plus what binding limits on risk add.
    implied_alpha : pd.Series
        The per-bar expected returns for which the portfolio would be optimal without any constraint or cost.
    weights, reference : pd.Series
        The optimized weights and the portfolio the parts are measured from.
    residual : float
        Largest weight left unexplained, a check of the solver's multipliers.
    """

    parts: pd.DataFrame
    summary: pd.DataFrame
    shadow_prices: pd.Series
    transfer_coefficient: float
    risk_aversion: float
    implied_alpha: pd.Series
    weights: pd.Series
    reference: pd.Series
    residual: float

    def realized(self, returns: pd.DataFrame) -> pd.DataFrame:
        """
        Return of each part over the bars of ``returns`` (dates x assets), weights held constant; missing returns are zero.

        The last column, ``"total"``, is the return of the portfolio over its reference.
        """
        r = returns.reindex(columns=self.parts.index).fillna(0.0)
        out = r @ self.parts
        out["total"] = r @ (self.weights - self.reference)
        return out


def _inverse(solution: Dict[str, Any]) -> Any:
    """``v -> Q^-1 v`` for a vector or a matrix, by the Woodbury identity when the covariance has factors."""
    if solution["root"] is None:
        factor = np.linalg.cholesky(solution["cov"])
        return lambda v: np.linalg.solve(factor.T, np.linalg.solve(factor, v))
    load, sd = solution["root"]
    scaled = load / sd[:, None]
    core = np.linalg.cholesky(np.eye(load.shape[1]) + scaled.T @ scaled)

    def apply(v: np.ndarray) -> np.ndarray:
        u = (v.T / sd).T
        u = u - scaled @ np.linalg.solve(core.T, np.linalg.solve(core, scaled.T @ u))
        return (u.T / sd).T

    return apply


def _balance(left: np.ndarray, low: np.ndarray, high: np.ndarray, se: np.ndarray) -> np.ndarray:
    """
    ``lean`` such that what ``clip(left - lean, low, high)`` leaves of ``left`` adds up to zero with the smallest sum of
    ``(rest / se)^2``: a doubt about the forecasts that ignores their common level pulls with no net weight.
    """
    v = se ** 2
    rest = lambda nu: float(np.sum(left - np.clip(left - nu * v, low, high)))
    edges = np.concatenate([(left - low)[v > 0.0] / v[v > 0.0], (left - high)[v > 0.0] / v[v > 0.0]])
    if not len(edges):
        return np.zeros(len(left))
    a, b = float(edges.min()), float(edges.max())
    if rest(a) >= 0.0 or rest(b) <= 0.0:                         # no such split: as close as the ranges allow
        return (a if rest(a) >= 0.0 else b) * v
    return brentq(rest, a, b, xtol=1e-14 * max(abs(a), abs(b)), maxiter=500) * v


def attribute_constraints(solution: Dict[str, Any]) -> ConstraintAttribution:
    """
    :class:`ConstraintAttribution` of the record that ``ConstrainedMeanVarianceOptimizer`` keeps of its last solve.

    Use :meth:`ConstrainedMeanVarianceOptimizer.attribution`.
    """
    assets, x, mu, cov = solution["assets"], solution["weights"], solution["alpha"], solution["cov"]
    n, scale, ann = len(assets), solution["scale"], solution["ann_factor"]
    bench = np.zeros(n) if solution["benchmark"] is None else solution["benchmark"]
    active = x - bench
    pull: Dict[str, np.ndarray] = {"alpha": mu.copy()}
    prices: Dict[str, float] = {}
    turnover_dual = gross_dual = 0.0
    at_nothing = False

    # risk: weight of Q w (total risk) and of Q (w - benchmark) (active risk), with what binding limits on risk add
    total = 0.0 if solution["active_risk"] else 2.0 * solution["risk_aversion"]
    relative = 2.0 * solution["risk_aversion"] if solution["active_risk"] else 0.0
    for name, gradient, price in solution["limits"]:             # price: of one unit of the limit; gradient: its pull on the weights
        y = price * scale
        if name == "min_effective_holdings" and float(np.max(np.abs(x), initial=0.0)) <= _KINK:
            at_nothing = True                                    # |w| <= sum(w) / c has its kink at the empty portfolio
            continue
        if y * ann <= _NEGLIGIBLE:
            continue
        if name in {"tracking_error", "max_volatility"}:
            held = active if name == "tracking_error" else x
            sigma = float(np.sqrt(max(held @ cov @ held, 0.0)))
            if sigma > 0.0:
                extra = y * solution["root_scale"] / sigma
                relative, total = (relative + extra, total) if name == "tracking_error" else (relative, total + extra)
                prices[name] = y * solution["root_scale"] * np.sqrt(ann)
            continue
        prices[name] = y * ann
        if name == "max_turnover":
            turnover_dual = 0.5 * y
        else:
            pull[name] = -scale * np.broadcast_to(np.asarray(gradient, dtype=float), (n,))
    risk_slope = total * (cov @ x) + relative * (cov @ active)

    # bounds of single weights; both bounds hold a name at zero when a limit on names leaves it out
    lower, upper = (np.zeros(n) if y is None else np.asarray(y, dtype=float) * scale for y in solution["bound_duals"])
    both = np.minimum(lower, upper)                              # where the two bounds are one, only the difference is known
    lower, upper = lower - both, upper - both
    names = solution["names"]
    if names is None:
        pull["min_weight"], pull["max_weight"] = lower, -upper
    else:
        at_floor = names & (x > solution["lower"] + _KINK)       # held up by min_position, not by min_weight
        pull["min_weight"] = np.where(names & ~at_floor, lower, 0.0)
        pull["min_position"] = np.where(at_floor, lower, 0.0)
        pull["max_weight"] = np.where(names, -upper, 0.0)
        pull["max_names"] = np.where(names, 0.0, lower - upper)
    budget = float(np.sum(solution["budget_dual"])) * scale
    if not solution["equality"]:
        pull["budget"] = np.full(n, -budget)
        prices["budget"] = budget * ann
    if solution["gross_dual"] is not None:
        gross_dual = float(np.sum(solution["gross_dual"])) * scale
        prices["gross"] = gross_dual * ann
    ball = None
    if solution["uncertainty"] is not None:
        kappa, se, net_zero = solution["uncertainty"]
        held = active if solution["active_risk"] else x
        share = se ** 2 / max(float(se @ se), 1e-300) if net_zero else np.zeros(n)
        u = se * (held - share @ held)
        size = float(np.linalg.norm(u))
        if size > _KINK * float(np.max(se, initial=0.0)):
            g = se * u / size
            pull["alpha_uncertainty"] = -kappa * (g - share * g.sum())
        else:                                                    # it holds the portfolio at the benchmark
            ball = (kappa, se, net_zero)

    if solution.get("market_impact") is not None and solution["previous"] is not None:
        imp = np.asarray(solution["market_impact"], dtype=float)
        move = x - solution["previous"]
        pull["market_impact"] = -1.5 * imp * np.sqrt(np.abs(move)) * np.sign(move)
    if solution.get("cov_uncertainty") is not None:
        gamma_rho, v_raw_t = solution["cov_uncertainty"]
        held_c = active if solution["active_risk"] else x
        z_fac = v_raw_t @ held_c
        s1 = float(np.sum(np.abs(z_fac)))
        if s1 > _KINK:
            pull["cov_uncertainty"] = -2.0 * float(gamma_rho) * s1 * (v_raw_t.T @ np.sign(z_fac))

    # Costs, the turnover limit, short-borrow fee and the gross limit have a kink where nothing is traded or held,
    # the doubt about the forecasts where the portfolio is the benchmark. Elsewhere their pull is known; at the kink
    # it is what the first-order condition leaves, within the range they allow.
    left = risk_slope - sum(pull.values()) + (budget if solution["equality"] else 0.0)
    known = -gross_dual * np.sign(x)
    gross_low = np.where(np.abs(x) > _KINK, known, -gross_dual)
    gross_high = np.where(np.abs(x) > _KINK, known, gross_dual)
    bor_vec = np.asarray(solution["short_borrow"], dtype=float) if solution.get("short_borrow") is not None else np.zeros(n)
    bor_known = np.where(x < -_KINK, bor_vec, 0.0)
    bor_low = np.where(np.abs(x) > _KINK, bor_known, 0.0)
    bor_high = np.where(np.abs(x) > _KINK, bor_known, bor_vec)
    hold_low, hold_high = gross_low + bor_low, gross_high + bor_high

    trade_low = trade_high = buy = sell = np.zeros(n)
    if solution["previous"] is not None:
        buy, sell = solution["costs"] if solution["costs"] is not None else (buy, sell)
        move = x - solution["previous"]
        known = np.where(move > 0.0, -(buy + turnover_dual), sell + turnover_dual)
        trade_low = np.where(np.abs(move) > _KINK, known, -(buy + turnover_dual))
        trade_high = np.where(np.abs(move) > _KINK, known, sell + turnover_dual)
    low, high = trade_low + hold_low, trade_high + hold_high
    lean = _balance(left, low, high, ball[1]) if ball is not None and ball[2] else 0.0
    both = np.clip(left - lean, low, high)
    trade = np.clip(both, np.maximum(trade_low, both - hold_high), np.minimum(trade_high, both - hold_low))
    if solution["previous"] is not None:
        whole = np.where(trade < 0.0, buy, sell) + turnover_dual
        of_costs = np.where(trade < 0.0, buy, sell) / np.where(whole > 0.0, whole, 1.0)
        pull["costs"] = trade * of_costs
        pull["max_turnover"] = trade * np.where(whole > 0.0, 1.0 - of_costs, 0.0)
    hold_pull = both - trade
    if np.any(bor_vec > 0.0):
        bor_part = np.clip(hold_pull, np.maximum(bor_low, hold_pull - gross_high), np.minimum(bor_high, hold_pull - gross_low))
        pull["short_borrow"] = bor_part
        pull["gross"] = hold_pull - bor_part
    else:
        pull["gross"] = hold_pull
    left = left - both
    if ball is not None:
        kappa, se, _ = ball
        reach = float(np.linalg.norm(np.divide(left, se, out=np.zeros(n), where=se > 0.0)))
        pull["alpha_uncertainty"] = left * min(1.0, kappa / reach) if reach > 0.0 else np.zeros(n)
        left = left - pull["alpha_uncertainty"]
    if at_nothing:
        pull["min_effective_holdings"] = left

    curvature = total + relative
    if curvature <= 0.0:
        raise ValueError("The solution has no risk term and no binding limit on risk, so it cannot be split into portfolios.")
    keep = [k for k, v in pull.items() if k == "alpha" or float(np.max(np.abs(v), initial=0.0)) * ann > _NEGLIGIBLE]
    invert = _inverse(solution)
    raw = invert(np.column_stack([pull[k] for k in keep])) / curvature
    wanted = invert(mu)                                          # what the forecasts alone would hold, up to its size
    start = relative / curvature * bench
    if solution["equality"]:                                     # hedge every part with the minimum-variance portfolio
        ones = invert(np.ones(n))
        ones = ones / ones.sum()
        raw = raw - np.outer(ones, raw.sum(axis=0))
        wanted = wanted - ones * wanted.sum()
        start = start + (solution["budget"] - start.sum()) * ones
    away = x - start
    var, best = float(away @ cov @ away), float(wanted @ cov @ wanted)
    if var * ann < _NO_RISK ** 2:                                # the portfolio is its reference: there is nothing to share out
        var = 0.0
    table = pd.DataFrame(
        {
            "expected_return": raw.T @ mu * ann,
            "risk_share": raw.T @ (cov @ away) / var if var > 0.0 else np.nan,
            "size": 0.5 * np.abs(raw).sum(axis=0),
        },
        index=keep,
    )
    table.loc["total"] = [float(away @ mu) * ann, 1.0 if var > 0.0 else np.nan, 0.5 * float(np.abs(away).sum())]
    implied = risk_slope + (budget if solution["equality"] else 0.0)
    return ConstraintAttribution(
        parts=pd.DataFrame(raw, index=assets, columns=keep),
        summary=table,
        shadow_prices=pd.Series({k: v for k, v in prices.items() if v > _NEGLIGIBLE}, dtype=float, name="utility_per_unit"),
        transfer_coefficient=float(away @ cov @ wanted) / np.sqrt(var * best) if var > 0.0 and best > 0.0 else np.nan,
        risk_aversion=0.5 * curvature,
        implied_alpha=pd.Series(implied, index=assets, name="implied_alpha"),
        weights=pd.Series(x, index=assets, name="weight"),
        reference=pd.Series(start, index=assets, name="reference"),
        residual=float(np.max(np.abs(away - raw.sum(axis=1)), initial=0.0)),
    )
