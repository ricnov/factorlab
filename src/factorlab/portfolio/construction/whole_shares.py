"""
Whole-share portfolios in FactorLab:
    src/factorlab/portfolio/construction/whole_shares.py

An optimizer returns weights and an account holds whole shares. For a small account the difference is
not rounding noise: with 5,000 dollars in 20 stocks a position is 250 dollars, one share of a
400-dollar stock is 8% of the account, and every order may cost the broker's minimum commission. The
usual answer rounds each position on its own (down, to the nearest share, or by buying the most
underweight stock until the cash runs out). That ignores what the rounding errors do together: an
error in one bank is offset by the opposite error in another bank and made worse by the same error.

`whole_share_portfolio` chooses the share counts together. With `d = w - w_target` the weights of the
whole-share portfolio less the target (cash is the remainder and has no risk), it minimises

    risk_aversion * horizon * d' S d  +  cost of the orders / capital

over whole shares, subject to the cash the account has: the tracking variance against the target under
the covariance matrix `S`, in the units of the library's optimizers (``mu' w - risk_aversion * w' S w``),
against what the orders cost once. The cost of an order is the broker's commission with its minimum
(the formula of `PerTradeCommissionModel`), half the spread and a purchase tax, so a trade whose gain in
tracking does not pay its minimum commission is not made, and a position the account already holds is
kept when moving it is not worth an order.

The problem is an integer quadratic programme with fixed charges. It is solved by a local search, not
to proven optimality:

  1. coordinate descent in which each stock's share count is set to its exact optimum given the others
     (a quadratic plus a piecewise linear cost: the candidates are the rounded vertices of every linear
     piece of the cost, and "no order"), with a price on cash found by bisection when the account
     cannot pay for the result;
  2. a polish that keeps the cash constraint: the same exact step limited to what the cash allows, and
     the best exchange of one lot of a stock against lots of another, until neither improves;
  3. from several starts (the current holdings, the target rounded down, the target rounded to the
     nearest share), keeping the best;
  4. from the best, moves of several stocks at once: one stock is pushed by a lot or its order is
     dropped, the cash is restored by the sales that cost least, and step 2 runs again.

In the tests it finds the optimum of an exhaustive search in nearly all small problems and is never
worse than rounding. `round_to_whole_shares` gives the three usual rules for comparison.

Limits. Long-only cash accounts (no short positions, no margin). No limit on the number of names: the
portfolio trades the stocks of the target and of the current holdings (`substitutes=True` lets any
stock of the covariance matrix stand in for one that is too expensive). The covariance matrix is
taken as given, and the result is as good as it is.

References
----------
- Kellerer, H., Mansini, R., & Speranza, M. G. (2000). Selecting Portfolios with Fixed Costs and
  Minimum Transaction Lots. Annals of Operations Research 99, 287-304.
- Bonami, P., & Lejeune, M. A. (2009). An Exact Solution Approach for Portfolio Optimization Problems
  Under Stochastic and Integer Constraints. Operations Research 57(3), 650-670.
- Garleanu, N., & Pedersen, L. H. (2013). Dynamic Trading with Predictable Returns and Transaction
  Costs. Journal of Finance 68(6), 2309-2340. (The loss from holding a portfolio other than the target
  is the risk of the difference.)
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

__all__ = [
    "OrderCosts",
    "WholeSharePortfolio",
    "whole_share_portfolio",
    "round_to_whole_shares",
]

_MAX_SWEEPS = 200
_MAX_BISECTIONS = 40


# ---------------------------------------------------------------------------------------------------
# Costs
# ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class OrderCosts:
    """
    What one order costs, in account currency.

        commission = clip(max(rate * value, per_share * shares), min_fee, max_fee_rate * value)
        cost = commission + half_spread * value + buy_tax * value (purchases only)

    `half_spread` and `buy_tax` are fractions of the traded value, one number or one per asset (a
    Series; assets not in it get zero). The commission is that of `PerTradeCommissionModel`.
    """

    min_fee: float = 0.0
    rate: float = 0.0
    per_share: float = 0.0
    max_fee_rate: Optional[float] = None
    half_spread: Union[float, pd.Series] = 0.0
    buy_tax: Union[float, pd.Series] = 0.0

    def __post_init__(self) -> None:
        if min(self.min_fee, self.rate, self.per_share) < 0.0:
            raise ValueError("min_fee, rate and per_share must be >= 0.")
        if self.max_fee_rate is not None and self.max_fee_rate <= 0.0:
            raise ValueError("max_fee_rate must be > 0 when given.")
        for name in ("half_spread", "buy_tax"):
            if (self._values(name) < 0.0).any():
                raise ValueError(f"{name} must be >= 0.")

    def _values(self, name: str) -> np.ndarray:
        value = getattr(self, name)
        values = value.to_numpy(dtype=float) if isinstance(value, pd.Series) else np.array([float(value)])
        return np.nan_to_num(values, nan=0.0)

    @property
    def any(self) -> bool:
        """Whether an order costs anything."""
        return bool(max(self.min_fee, self.rate, self.per_share) > 0.0
                    or (self._values("half_spread") > 0.0).any() or (self._values("buy_tax") > 0.0).any())

    def _per_asset(self, name: str, assets: pd.Index) -> np.ndarray:
        value = getattr(self, name)
        if isinstance(value, pd.Series):
            return value.reindex(assets).fillna(0.0).to_numpy(dtype=float)
        return np.full(len(assets), float(value))

    def order_cost(self, shares: pd.Series, prices: pd.Series) -> pd.Series:
        """Cost of each order of `shares` (signed: purchases positive) at `prices`."""
        assets = shares.index
        px = prices.reindex(assets).to_numpy(dtype=float)
        out = _cost(shares.to_numpy(dtype=float), px, self._per_asset("half_spread", assets),
                    self._per_asset("buy_tax", assets), self)
        return pd.Series(out, index=assets, name="cost")


def _cost(delta: Any, price: Any, spread: Any, tax: Any, c: OrderCosts) -> Any:
    """Cost of trading `delta` shares (signed); every argument broadcasts."""
    delta = np.asarray(delta, dtype=float)
    shares = np.abs(delta)
    value = shares * price
    fee = np.maximum(np.maximum(c.rate * value, c.per_share * shares), c.min_fee)
    if c.max_fee_rate is not None:
        fee = np.minimum(fee, c.max_fee_rate * value)
    out = fee + spread * value + np.where(delta > 0.0, tax * value, 0.0)
    return np.where(shares > 0.0, out, 0.0)


# ---------------------------------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------------------------------
@dataclass
class WholeSharePortfolio:
    """
    Result of `whole_share_portfolio`.

    shares : shares to hold, per asset (whole numbers, or multiples of `lot_size`).
    orders : shares to trade (purchases positive); zero where nothing is done.
    weights : value of each position over the capital. Their sum is below one by the cash share.
    cash : cash left after the orders and their cost.
    cost : cost of the orders, in account currency.
    tracking_error : ``sqrt(d' S d)`` against the target, in the units of the covariance matrix (the
        square root of its period: annual volatility for an annual matrix).
    objective : the minimised quantity, ``risk_aversion * horizon * d' S d + cost / capital``.
    comparison : DataFrame with the same figures for the three rounding rules of
        `round_to_whole_shares` and for this result (`tracking_error`, `cost`, `cash`, `objective`,
        `n_orders`, `feasible`: whether the rule can be paid for with the account's cash).
    """

    shares: pd.Series
    orders: pd.Series
    weights: pd.Series
    cash: float
    cost: float
    tracking_error: float
    objective: float
    comparison: pd.DataFrame


# ---------------------------------------------------------------------------------------------------
# The problem
# ---------------------------------------------------------------------------------------------------
class _Problem:
    """
    Arrays of one allocation problem and the moves of the local search.

    Inside, the objective is divided by ``scale * v`` with ``v`` the mean variance of the assets, so that
    the tracking term is of the order of the squared weight differences whatever the units of the
    covariance matrix: ``d' (S / v) d + cost_weight * cost`` with ``cost_weight = 1 / (capital * scale * v)``.
    Share counts are in lots throughout.
    """

    def __init__(self, target, price, lot, cov, k0, capital, budget, scale, costs, spread, tax, k_max):
        self.n = len(target)
        self.target = target                      # target weights
        self.price = price
        self.lot = lot                            # shares per lot
        self.value = lot * price                  # account currency per lot
        self.unit = self.value / capital          # weight of one lot
        self.raw_cov = cov
        self.scale = scale                        # risk_aversion * horizon
        self.mean_var = float(np.mean(np.diag(cov)))
        self.cov = cov / self.mean_var
        self.diag = np.diag(self.cov).copy()
        self.k0 = k0                              # lots held now
        self.capital = capital
        self.budget = budget                      # what positions plus costs may sum to
        self.cost_weight = 1.0 / (capital * scale * self.mean_var)
        self.costs = costs
        self.spread = spread
        self.tax = tax
        self.k_max = k_max                        # most lots allowed per asset
        # plain floats for the inner loop
        self._k0, self._lot, self._price = k0.tolist(), lot.tolist(), price.tolist()
        self._spread, self._tax, self._unit = spread.tolist(), tax.tolist(), self.unit.tolist()
        self._diag, self._value, self._k_max = self.diag.tolist(), self.value.tolist(), k_max.tolist()
        # trade sizes (in lots) at which the commission changes its slope
        per_share = np.maximum(costs.rate * price, costs.per_share)
        marks = [np.zeros(self.n)]
        if costs.min_fee > 0.0:
            marks.append(np.where(per_share > 0.0, costs.min_fee / np.where(per_share > 0.0, per_share, 1.0), np.inf) / lot)
            if costs.max_fee_rate is not None:
                marks.append(costs.min_fee / (costs.max_fee_rate * price) / lot)
        self._marks = [sorted(set(col)) for col in np.vstack(marks).T.tolist()]

    # ---- quantities of a point
    def weights(self, k: np.ndarray) -> np.ndarray:
        return k * self.unit

    def cost_of(self, k: np.ndarray) -> np.ndarray:
        return _cost((k - self.k0) * self.lot, self.price, self.spread, self.tax, self.costs)

    def spend(self, k: np.ndarray) -> float:
        return float((k * self.value).sum() + self.cost_of(k).sum())

    def affordable(self, k: np.ndarray) -> bool:
        return self.spend(k) <= self.budget * (1.0 + 1e-12)

    def tracking_variance(self, k: np.ndarray) -> float:
        d = self.weights(k) - self.target
        return float(d @ self.raw_cov @ d)

    def objective(self, k: np.ndarray) -> float:
        """In the units of the docstring: ``scale * d' S d + cost / capital``."""
        return self.scale * self.tracking_variance(k) + float(self.cost_of(k).sum()) / self.capital

    def _cost_one(self, i: int, k: float) -> float:
        delta = (k - self._k0[i]) * self._lot[i]
        if delta == 0.0:
            return 0.0
        shares = abs(delta)
        value = shares * self._price[i]
        c = self.costs
        fee = max(c.rate * value, c.per_share * shares, c.min_fee)
        if c.max_fee_rate is not None:
            fee = min(fee, c.max_fee_rate * value)
        return fee + self._spread[i] * value + (self._tax[i] * value if delta > 0.0 else 0.0)

    # ---- one asset at its optimum given the others
    def best_for(self, i: int, k_now: float, grad: float, mu: float, room: Optional[float]) -> float:
        """
        The best number of lots for asset i with the others fixed.

        `grad` is the derivative of the tracking term in the weight of i, `mu` the price of cash, and
        `room` the cash asset i may use for its position and its order (None: no limit).
        """
        k0, u, value = self._k0[i], self._unit[i], self._value[i]
        curve = self._diag[i] * u * u
        cost_rate = self.cost_weight + mu / self.capital            # what one unit of cost weighs
        cap = self._k_max[i]
        if room is not None:
            cap = min(cap, max(math.floor(room / value + 1e-12), 0.0))
        cost_now = self._cost_one(i, k_now)

        cands = set()
        if k0 <= cap:
            cands.add(k0)
        for side, most in ((1.0, cap - k0), (-1.0, k0)):
            if most < 1.0:
                continue
            edges = sorted({min(m, most) for m in self._marks[i]} | {most})
            for lo, hi in zip(edges[:-1], edges[1:]):
                first, last = max(1.0, math.ceil(lo)), float(math.floor(hi))
                if last < first:
                    continue
                c_first = self._cost_one(i, k0 + side * first)
                slope = (self._cost_one(i, k0 + side * last) - c_first) / (last - first) if last > first else 0.0
                # f(k) = curve (k - k_now)^2 + grad u (k - k_now) + cost_rate cost(k) + mu u k, cost linear here
                lin = grad * u + mu * u + side * cost_rate * slope
                if curve > 0.0:
                    x = side * (k_now - lin / (2.0 * curve) - k0)
                    lows = (math.floor(x), math.ceil(x))
                else:
                    lows = (last,) if side * lin < 0.0 else (first,)
                for cand in lows:
                    cands.add(k0 + side * min(max(float(cand), first), last))
        if k_now > cap:
            cands.add(float(cap))                                    # the position has to come down

        forced = k_now > cap or (room is not None and k_now * value + cost_now > room * (1.0 + 1e-12))
        best_k, best_f = k_now, (math.inf if forced else 0.0)
        margin = 1e-9 * curve
        for cand in cands:
            cand = min(cand, cap)
            if cand < 0.0 or cand == k_now:
                continue
            cost = self._cost_one(i, cand)
            if room is not None and cand * value + cost > room * (1.0 + 1e-12):
                continue
            step = cand - k_now
            f = curve * step * step + grad * u * step + cost_rate * (cost - cost_now) + mu * u * step
            if f < best_f - margin:
                best_k, best_f = cand, f
        return best_k

    def descend(self, k: np.ndarray, mu: float, feasible: bool) -> np.ndarray:
        """Coordinate descent to a point no single asset can improve."""
        k = k.astype(float).copy()
        sd = self.cov @ (self.weights(k) - self.target)
        slack = self.budget - self.spend(k) if feasible else None
        for _ in range(_MAX_SWEEPS):
            moved = False
            for i in range(self.n):
                k_now = float(k[i])
                room = None if slack is None else slack + k_now * self._value[i] + self._cost_one(i, k_now)
                new = self.best_for(i, k_now, 2.0 * float(sd[i]), mu, room)
                if new != k_now:
                    if slack is not None:
                        slack -= (new - k_now) * self._value[i] + self._cost_one(i, new) - self._cost_one(i, k_now)
                    sd += self.cov[:, i] * ((new - k_now) * self._unit[i])
                    k[i] = new
                    moved = True
            if not moved:
                break
        return k

    # ---- lots of one asset against lots of another
    def exchange(self, k: np.ndarray) -> np.ndarray:
        """The best exchange of lots of i (more) against lots of j (fewer) that the cash pays for, until none improves."""
        k = k.astype(float).copy()
        n = self.n
        if n < 2:
            return k
        margin = 1e-9 * (self.diag * self.unit ** 2)
        sd = self.cov @ (self.weights(k) - self.target)
        for _ in range(50 * n + 500):
            held = np.flatnonzero(k >= 1.0)                           # only what is held can be sold
            if held.size == 0:
                break
            cost_now = self.cost_of(k)
            slack = self.budget - float((k * self.value).sum() + cost_now.sum())
            ratio = self.value[:, None] / self.value[None, held]      # lots of j worth one lot of i
            one = np.ones_like(ratio)
            off = np.arange(n)[:, None] != held[None, :]
            best_gain, move = 0.0, None
            for up, down in ((one, one), (one, np.floor(ratio)), (one, np.ceil(ratio)),
                             (np.floor(1.0 / ratio), one), (np.ceil(1.0 / ratio), one)):   # (lots of i bought, lots of j sold)
                down = np.minimum(down, k[None, held])
                ok = off & (up >= 1.0) & (down >= 1.0) & (k[:, None] + up <= self.k_max[:, None])
                if not ok.any():
                    continue
                cost_up = _cost((k[:, None] + up - self.k0[:, None]) * self.lot[:, None], self.price[:, None],
                                self.spread[:, None], self.tax[:, None], self.costs) - cost_now[:, None]
                cost_dn = _cost((k[None, held] - down - self.k0[None, held]) * self.lot[None, held], self.price[None, held],
                                self.spread[None, held], self.tax[None, held], self.costs) - cost_now[None, held]
                step_i, step_j = up * self.unit[:, None], down * self.unit[None, held]
                gain = (self.diag[:, None] * step_i ** 2 + 2.0 * sd[:, None] * step_i
                        + self.diag[None, held] * step_j ** 2 - 2.0 * sd[None, held] * step_j
                        - 2.0 * self.cov[:, held] * step_i * step_j
                        + self.cost_weight * (cost_up + cost_dn))
                cash = up * self.value[:, None] - down * self.value[None, held] + cost_up + cost_dn
                gain = np.where(ok & (cash <= slack + 1e-12 * self.capital),
                                gain + margin[:, None] + margin[None, held], np.inf)
                at = int(np.argmin(gain))
                if gain.flat[at] < best_gain:
                    i, col = divmod(at, held.size)
                    best_gain, move = float(gain.flat[at]), (i, int(held[col]), float(up[i, col]), float(down[i, col]))
            if move is None:
                break
            i, j, bought, sold = move
            k[i] += bought
            k[j] -= sold
            sd += self.cov[:, i] * (bought * self.unit[i]) - self.cov[:, j] * (sold * self.unit[j])
        return k

    def polish(self, k: np.ndarray) -> np.ndarray:
        """Local search that keeps the cash constraint: single assets, then exchanges, until neither moves."""
        for _ in range(100):
            before = k.copy()
            k = self.exchange(self.descend(k, 0.0, feasible=True))
            if np.array_equal(k, before):
                break
        return k

    def repair(self, k: np.ndarray, pinned: int) -> Optional[np.ndarray]:
        """Sell single lots, those that cost the objective least per unit of cash first, until the cash pays for the point."""
        k = k.astype(float).copy()
        for _ in range(20 * self.n + 200):
            cost_now = self.cost_of(k)
            short = float((k * self.value).sum() + cost_now.sum()) - self.budget
            if short <= 1e-12 * self.budget:
                return k
            sd = self.cov @ (self.weights(k) - self.target)
            cost_dn = _cost((k - 1.0 - self.k0) * self.lot, self.price, self.spread, self.tax, self.costs) - cost_now
            loss = self.diag * self.unit ** 2 - 2.0 * sd * self.unit + self.cost_weight * cost_dn
            freed = self.value - cost_dn
            ok = (k >= 1.0) & (freed > 0.0)
            ok[pinned] = False
            if not ok.any():
                return None
            k[int(np.argmin(np.where(ok, loss / np.where(ok, freed, 1.0), np.inf)))] -= 1.0
        return None

    def kicks(self, k: np.ndarray, most: int = 20) -> np.ndarray:
        """
        Moves of several assets at once that the steps above cannot see: one asset is pushed (one lot
        more, one lot fewer, or its order dropped), cash is restored by sales of the others, and the
        local search runs again. Kept when the result is better. With more than `most` assets, only
        those furthest from their target in risk are pushed and only the smallest orders are dropped.
        """
        best, best_value = k, self.objective(k)
        for _ in range(5):
            improved = False
            gap = np.abs(self.weights(best) - self.target) * np.sqrt(self.diag)
            pushed = set(np.argsort(-gap, kind="stable")[:most].tolist())
            traded = np.flatnonzero(best != self.k0)
            order_value = np.abs(best - self.k0) * self.value
            dropped = set(traded[np.argsort(order_value[traded], kind="stable")[:most]].tolist())
            for i in sorted(pushed | dropped):
                cands = set()
                if i in pushed:
                    cands |= {best[i] + 1.0, best[i] - 1.0}
                if i in dropped:
                    cands.add(self.k0[i])
                for cand in sorted(cands):
                    if cand < 0.0 or cand > self.k_max[i] or cand == best[i]:
                        continue
                    trial = best.copy()
                    trial[i] = cand
                    trial = self.repair(trial, i)
                    if trial is None:
                        continue
                    trial = self.polish(trial)
                    value = self.objective(trial)
                    if value < best_value * (1.0 - 1e-12) and self.affordable(trial):
                        best, best_value, improved = trial, value, True
            if not improved:
                break
        return best

    def make_feasible(self, k: np.ndarray) -> np.ndarray:
        """From any point to one the cash pays for: a price on cash, found by bisection."""
        k = self.descend(k, 0.0, feasible=False)
        if self.affordable(k):
            return k
        lo, hi, best = 0.0, 1e-3, None
        for _ in range(60):
            trial = self.descend(k, hi, feasible=False)
            if self.affordable(trial):
                best = trial
                break
            lo, hi = hi, hi * 4.0
        if best is None:
            return np.zeros(self.n)                                   # sell everything
        for _ in range(_MAX_BISECTIONS):
            if hi - lo <= 1e-3 * hi:
                break
            mid = 0.5 * (lo + hi)
            trial = self.descend(k, mid, feasible=False)
            if self.affordable(trial):
                hi = mid
                if self.objective(trial) < self.objective(best):
                    best = trial
            else:
                lo = mid
        return best


# ---------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------
def _prepare(target_weights, prices, capital, covariance, current_shares, costs, cash_buffer, max_weight, lot_size,
             substitutes, scale) -> Tuple[_Problem, pd.Index]:
    if not isinstance(target_weights, pd.Series) or not isinstance(prices, pd.Series):
        raise TypeError("target_weights and prices must be pandas Series indexed by asset.")
    if target_weights.index.has_duplicates or prices.index.has_duplicates:
        raise ValueError("target_weights and prices must have unique indexes.")
    capital = float(capital)
    if not np.isfinite(capital) or capital <= 0.0:
        raise ValueError("capital must be a positive number (cash plus the value of the current holdings).")
    if not 0.0 <= cash_buffer < 1.0:
        raise ValueError("cash_buffer must be in [0, 1).")
    target = target_weights.astype(float).fillna(0.0)
    if (target < 0.0).any():
        raise ValueError("target_weights has negative weights: only long-only cash accounts are handled.")
    held = pd.Series(dtype=float) if current_shares is None else current_shares.astype(float).fillna(0.0)
    if held.index.has_duplicates:
        raise ValueError("current_shares must have a unique index.")
    if (held < 0.0).any():
        raise ValueError("current_shares has short positions: only long-only cash accounts are handled.")
    assets = target.index[target > 0.0].union(held.index[held > 0.0], sort=False)
    if substitutes:
        if covariance is None:
            raise ValueError("substitutes=True needs a covariance matrix.")
        assets = assets.union(covariance.index.intersection(prices.index[prices > 0.0]), sort=False)
    if len(assets) == 0:
        raise ValueError("Nothing to allocate: no positive target weight and no current holding.")
    px = prices.reindex(assets).astype(float)
    bad = px.index[~(np.isfinite(px) & (px > 0.0))]
    if len(bad):
        raise ValueError(f"No positive price for: {list(bad[:10])}.")
    if covariance is None:
        cov = np.eye(len(assets))
    else:
        if not isinstance(covariance, pd.DataFrame):
            raise TypeError("covariance must be a DataFrame (assets x assets).")
        missing = assets.difference(covariance.index.intersection(covariance.columns))
        if len(missing):
            raise KeyError(f"covariance has no row and column for: {list(missing[:10])}.")
        cov = covariance.loc[assets, assets].to_numpy(dtype=float)
        if not np.isfinite(cov).all():
            raise ValueError("covariance has missing or infinite values for the assets in play.")
        cov = (cov + cov.T) / 2.0
        if (np.diag(cov) <= 0.0).any():
            raise ValueError("covariance has a non-positive variance.")
    lot = (lot_size.reindex(assets).fillna(1.0) if isinstance(lot_size, pd.Series) else pd.Series(float(lot_size), index=assets))
    lot = lot.to_numpy(dtype=float)
    if not (np.isfinite(lot) & (lot > 0.0)).all():
        raise ValueError("lot_size must be positive.")
    k0 = held.reindex(assets).fillna(0.0).to_numpy() / lot
    if not np.allclose(k0, np.round(k0), atol=1e-6):
        raise ValueError("current_shares must be multiples of lot_size.")
    k0 = np.round(k0)
    p = px.to_numpy()
    k_max = np.floor(capital / (lot * p) + 1e-9)
    if max_weight is not None:
        if not 0.0 < max_weight <= 1.0:
            raise ValueError("max_weight must be in (0, 1].")
        k_max = np.minimum(k_max, np.maximum(np.floor(max_weight * capital / (lot * p) + 1e-9), 0.0))
    costs = costs or OrderCosts()
    problem = _Problem(target.reindex(assets).fillna(0.0).to_numpy(), p, lot, cov, k0, capital,
                       capital * (1.0 - cash_buffer), scale, costs, costs._per_asset("half_spread", assets),
                       costs._per_asset("buy_tax", assets), k_max)
    return problem, assets


def _rounded(problem: _Problem, method: str) -> np.ndarray:
    exact = problem.target / problem.unit
    if method == "floor":
        return np.minimum(np.floor(exact + 1e-9), problem.k_max)
    if method == "nearest":
        return np.minimum(np.round(exact), problem.k_max)
    if method == "greedy":
        # round down, then buy one lot at a time of the stock furthest below its target while cash lasts
        k = np.minimum(np.floor(exact + 1e-9), problem.k_max)
        for _ in range(100_000):
            gap = problem.target - problem.weights(k)
            slack = problem.budget - problem.spend(k)
            trial_cost = _cost((k + 1.0 - problem.k0) * problem.lot, problem.price, problem.spread, problem.tax,
                               problem.costs) - problem.cost_of(k)
            ok = (problem.lot * problem.price + trial_cost <= slack) & (k + 1.0 <= problem.k_max) & (gap > 0.0)
            if not ok.any():
                break
            k[int(np.argmax(np.where(ok, gap, -np.inf)))] += 1.0
        return k
    raise ValueError("method must be 'floor', 'nearest' or 'greedy'.")


def _describe(problem: _Problem, k: np.ndarray) -> Dict[str, Any]:
    cost = float(problem.cost_of(k).sum())
    spend = problem.spend(k)
    return {
        "tracking_error": float(np.sqrt(max(problem.tracking_variance(k), 0.0))),
        "cost": cost,
        "cash": problem.capital - spend,
        "objective": problem.objective(k),
        "n_orders": int((k != problem.k0).sum()),
        "feasible": bool(problem.affordable(k)),
    }


def _shares(problem: _Problem, k: np.ndarray, assets: pd.Index, name: str) -> pd.Series:
    values = k * problem.lot
    if np.allclose(values, np.round(values)):
        return pd.Series(np.round(values).astype(int), index=assets, name=name)
    return pd.Series(values, index=assets, name=name)


# ---------------------------------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------------------------------
def round_to_whole_shares(
    target_weights: pd.Series,
    prices: pd.Series,
    capital: float,
    method: str = "floor",
    current_shares: Optional[pd.Series] = None,
    costs: Optional[OrderCosts] = None,
    cash_buffer: float = 0.0,
    max_weight: Optional[float] = None,
    lot_size: Union[float, pd.Series] = 1.0,
) -> pd.Series:
    """
    The usual rounding rules, each position on its own.

    method : "floor" (round every position down), "nearest" (to the nearest share, which the cash may
        not pay for) or "greedy" (round down, then buy one share at a time of the stock furthest below
        its target weight while the cash lasts).
    """
    problem, assets = _prepare(target_weights, prices, capital, None, current_shares, costs, cash_buffer, max_weight,
                               lot_size, False, 1.0)
    return _shares(problem, _rounded(problem, method), assets, "shares")


def whole_share_portfolio(
    target_weights: pd.Series,
    prices: pd.Series,
    capital: float,
    covariance: Optional[pd.DataFrame] = None,
    current_shares: Optional[pd.Series] = None,
    costs: Optional[OrderCosts] = None,
    risk_aversion: float = 3.0,
    horizon: Optional[float] = None,
    cash_buffer: float = 0.0,
    max_weight: Optional[float] = None,
    lot_size: Union[float, pd.Series] = 1.0,
    substitutes: bool = False,
    starts: Sequence[str] = ("current", "floor", "nearest"),
    thorough: bool = True,
) -> WholeSharePortfolio:
    """
    Whole-share portfolio closest in risk to a target, net of what the orders cost.

    Parameters
    ----------
    target_weights : target weights per asset (non-negative; below one in total leaves cash).
    prices : price per share, in account currency.
    capital : value of the account (cash plus the current holdings at `prices`).
    covariance : covariance matrix of the asset returns (assets x assets), for example
        ``FactorRiskModel.covariance(date)``. None: the identity, which minimises the sum of the
        squared weight differences.
    current_shares : shares held now (default none). Orders are measured from them.
    costs : `OrderCosts`. Default: no costs, and the result is the closest portfolio whatever it trades.
    risk_aversion, horizon : a tracking variance ``d' S d`` is charged
        ``risk_aversion * horizon * d' S d`` against the cost of the orders as a share of the capital.
        `risk_aversion` is the one of the optimizer that made the target, and `horizon` the time the
        position is expected to be kept, in the periods of the covariance matrix: 63 for a daily matrix
        and a position held three months, 0.25 for an annual matrix. They matter only when there are
        costs, and then `horizon` has to be given: a wrong unit would stop every trade or allow all.
    cash_buffer : share of the capital to keep in cash.
    max_weight : upper limit on the weight of one position.
    lot_size : shares per tradable unit, one number or one per asset (1; 0.0001 for a broker with
        fractional shares).
    substitutes : if True, every asset of `covariance` with a price may be held, which lets a cheap
        stock stand in for a correlated one that the account cannot buy.
    starts : starting points of the search, any of "current", "floor", "nearest", "greedy".
    thorough : also try the moves of several assets at once (step 4 of the module's description),
        which takes most of the time: a second with 50 assets.

    Returns
    -------
    WholeSharePortfolio
    """
    if costs is not None and costs.any and horizon is None:
        raise ValueError("horizon is needed when orders cost something: the time a position is expected to be kept, "
                         "in the periods of the covariance matrix (63 for a daily matrix and three months).")
    horizon = 1.0 if horizon is None else float(horizon)
    if not risk_aversion > 0.0 or not horizon > 0.0:
        raise ValueError("risk_aversion and horizon must be positive.")
    problem, assets = _prepare(target_weights, prices, capital, covariance, current_shares, costs, cash_buffer,
                               max_weight, lot_size, substitutes, float(risk_aversion) * horizon)
    points = {"current": problem.k0}
    for name in ("floor", "nearest", "greedy"):
        points[name] = _rounded(problem, name)
    unknown = [s for s in starts if s not in points]
    if unknown or not starts:
        raise ValueError(f"starts must be among {sorted(points)}, got {list(starts)}.")

    best, best_value = None, np.inf
    for name in starts:
        k = problem.polish(problem.make_feasible(points[name]))
        value = problem.objective(k)
        if problem.affordable(k) and value < best_value:
            best, best_value = k, value
    if thorough and best is not None:
        best = problem.kicks(best)
    if best is None:                                  # cannot happen: selling everything is affordable
        best = np.zeros(problem.n)

    rows = {name: _describe(problem, points[name]) for name in ("floor", "nearest", "greedy")}
    rows["whole_share_portfolio"] = _describe(problem, best)
    comparison = pd.DataFrame.from_dict(rows, orient="index")
    comparison.index.name = "rule"
    summary = rows["whole_share_portfolio"]
    shares = _shares(problem, best, assets, "shares")
    orders = _shares(problem, best - problem.k0, assets, "orders")
    weights = pd.Series(problem.weights(best), index=assets, name="weight")
    return WholeSharePortfolio(shares=shares, orders=orders, weights=weights, cash=summary["cash"],
                               cost=summary["cost"], tracking_error=summary["tracking_error"],
                               objective=summary["objective"], comparison=comparison)
