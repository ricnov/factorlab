"""
The best list of whole-share orders for a small private account that pays a fee for every order.

A mean-variance optimizer spreads the money over dozens of small positions, because in its world an order costs a
fraction of its value. In a private account an order costs 19 euro whatever its size, shares come in whole numbers,
and an index fund holds the whole market for one fee. :func:`optimize_account` answers the question such an account
really has: **how much stays in index funds, and which single shares, if any, are worth the fees of buying them now
and selling them later?** It maximises over whole numbers of shares, for a holding period of ``h`` years::

      expected return above the reference portfolio over the period
    - (risk_aversion / 2) x h x (tracking error against the reference portfolio)^2
    - commissions, currency conversion, spreads and purchase taxes of today's orders
    - the same costs of selling every single share at the end of the period

The reference is a mix of index funds, for example 70% US and 30% euro area. The funds have an expected excess
return of zero (a fund that holds only some of the shares has the average of theirs), cash falls short of the
reference by the equity premium, and a share gets its forecast minus what it costs in dividend tax. Without
forecasts, or when fees are too high for the size of the account, the answer is the index funds: that is the right
answer and not a failure.

The selling cost is charged to shares already held as well. It falls due whether they are sold now or later, so it
does not count for or against keeping them; what a sale today really adds is the order that puts the money back to
work.

In an account that keeps foreign currency (``BrokerFees.multicurrency``) only the net amount exchanged on a day costs
the bank's rate, so the orders depend on each other: a sale of one dollar share pays for the purchase of another. The
search is repeated with several prices for a dollar, from "every purchase needs an exchange" to "every sale does", and
the portfolio with the best true cost is taken. Selling later is counted without an exchange, because the dollars stay.

**Top picks.** The column ``tactical`` says which assets are picks: they count for ``max_stocks``, each has a largest
weight, and each will be sold again, so its selling cost is charged from the start. Without the column every share is
a pick and no fund is one. ``min_stock_share`` asks for a least part of the account in picks, and ``exposures`` with
``limits`` caps the weight of a group, for example a sector, also through funds. The risk is always measured against
the reference portfolio: its own risk is paid for by the equity premium, and a charge for the whole variance would
fill the account with whatever moves least.

The search starts from several portfolios (today's, all cash, the funds alone) and takes the best single order or
the best exchange of one holding for another until none improves the account, then tries again without each of its
holdings. It is a local search: tests compare it with the full enumeration of small problems.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.portfolio.account.broker import BrokerFees
from factorlab.portfolio.account.risk import AccountRisk
from factorlab.portfolio.account.switching import SwitchRule

__all__ = ["AccountPlan", "conversions", "optimize_account", "order_costs"]

ANN_DAYS = 252.0

#: Columns of the asset table that :func:`optimize_account` reads, with the value used when a column is missing.
ASSET_DEFAULTS: Mapping[str, Any] = {
    "is_fund": False,
    "currency": "EUR",
    "alpha": 0.0,
    "drag": 0.0,
    "half_spread": 0.0,
    "purchase_tax": 0.0,
    "can_buy": True,
    "avg_cost": np.nan,
    "tactical": None,          # not given: every single share, and no fund
}


@dataclass
class AccountPlan:
    """
    The result of :func:`optimize_account`.

    ``shares`` are the target holdings, ``orders`` one row per order with its costs in the account's currency,
    ``positions`` one row per asset held before or after. ``summary`` has the numbers for a report: cash, invested
    weights, tracking error before and after, expected excess return, costs, and ``utility`` with its parts, all as
    a share of the capital over the holding period.
    """

    shares: pd.Series
    orders: pd.DataFrame
    positions: pd.DataFrame
    cash: float
    summary: Dict[str, Any] = field(default_factory=dict)


def order_costs(
    assets: pd.DataFrame,
    fees: BrokerFees,
    shares: pd.Series,
    spot: Optional[Mapping[str, float]] = None,
) -> pd.DataFrame:
    """
    Costs of orders of these signed share numbers (negative = sale), one row per order.

    Columns: ``side, shares, price, value, commission, fx_cost, tax, spread, total, cash_flow``. ``price`` and every
    amount are in the account's currency; ``cash_flow`` is what the order adds to the cash (negative for a
    purchase), before the tax on gains.
    """
    tab = _asset_table(assets)
    rows = []
    for ticker, n in shares.items():
        q = float(n)
        if q == 0.0 or not math.isfinite(q):
            continue
        a = tab.loc[ticker]
        buy = q > 0.0
        value = abs(q) * float(a["price"])
        ccy = str(a["currency"]).upper()
        rate = _spot_of(ccy, fees.currency, spot)
        com = float(fees.commission(str(ticker), value, spot=_fee_spot(fees, str(ticker), bool(a["is_fund"]), buy, spot), is_etf=bool(a["is_fund"]), buy=buy))
        fx = value * fees.fx_rate(ccy, rate, buy=buy)
        tax = value * float(a["purchase_tax"]) if buy else 0.0
        spread = value * float(a["half_spread"])
        total = com + fx + tax + spread
        rows.append(
            {
                "ticker": ticker, "side": "BUY" if buy else "SELL", "shares": abs(q), "price": float(a["price"]),
                "value": value, "commission": com, "fx_cost": fx, "tax": tax, "spread": spread, "total": total,
                "cash_flow": -(value + total) if buy else value - total,
            }
        )
    cols = ["side", "shares", "price", "value", "commission", "fx_cost", "tax", "spread", "total", "cash_flow"]
    if not rows:
        return pd.DataFrame(columns=cols, index=pd.Index([], name="ticker"))
    return pd.DataFrame(rows).set_index("ticker")[cols]


def conversions(
    flows: Mapping[str, float], home_flow: float, home_cash: float, pockets: Mapping[str, float], rates: Mapping[str, Tuple[float, float]],
) -> Tuple[Dict[str, float], float]:
    """
    What has to be exchanged on one day in an account that keeps foreign currency, and what it costs.

    ``flows`` is the money needed in each foreign currency (negative = received) and ``home_flow`` the money needed in
    the account's currency, before any exchange; ``pockets`` and ``home_cash`` are what is there. ``rates`` has the
    bank's cost of buying and of selling each currency, as a share of the amount. Every amount is in the account's
    currency. Returns currency -> amount bought (negative = sold) and the total cost.
    """
    done: Dict[str, float] = {}
    cost = 0.0
    need_home = float(home_flow)
    for ccy, need in flows.items():
        short = float(need) - float(pockets.get(ccy, 0.0))
        if short > 1e-9:
            done[ccy] = short
            fee = short * float(rates[ccy][0])
            cost += fee
            need_home += short + fee
    missing = need_home - float(home_cash)
    for ccy, need in flows.items():
        if missing <= 1e-9:
            break
        rate = float(rates[ccy][1])
        spare = float(pockets.get(ccy, 0.0)) - float(need)
        if spare > 1e-9:
            sold = min(spare, missing / (1.0 - rate))
            done[ccy] = done.get(ccy, 0.0) - sold
            cost += sold * rate
            missing -= sold * (1.0 - rate)
    return done, cost


def _spot_of(currency: str, home: str, spot: Optional[Mapping[str, float]]) -> float:
    if currency.upper() == home.upper():
        return 1.0
    table = {str(k).upper(): float(v) for k, v in dict(spot or {}).items()}
    if currency.upper() not in table:
        raise KeyError(f"No exchange rate for {currency}: pass spot={{'{currency.upper()}': units per {home}}}.")
    value = table[currency.upper()]
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"The exchange rate of {currency} must be finite and > 0, got {value!r}.")
    return value


def _fee_spot(fees: BrokerFees, ticker: str, is_fund: bool, buy: bool, spot: Optional[Mapping[str, float]]) -> float:
    return _spot_of(fees.fee_for(ticker, is_etf=is_fund, buy=buy).currency, fees.currency, spot)


def _asset_table(assets: pd.DataFrame) -> pd.DataFrame:
    if "price" not in assets.columns:
        raise KeyError("The asset table needs a 'price' column (in the account's currency).")
    if assets.index.has_duplicates:
        raise ValueError("The asset table lists a ticker twice.")
    out = assets.copy()
    for name, value in ASSET_DEFAULTS.items():
        if name not in out.columns:
            out[name] = value if name != "tactical" else ~out["is_fund"].astype(bool)
    return out


class _Problem:
    """Arrays and the utility of a portfolio of whole shares; everything in the account's currency."""

    def __init__(
        self,
        tab: pd.DataFrame,
        risk: AccountRisk,
        cash: float,
        n0: np.ndarray,
        fees: BrokerFees,
        spot: Optional[Mapping[str, float]],
        capital: float,
        reserve: float,
        years: float,
        risk_aversion: float,
        cash_shortfall: float,
        max_stock_weight: float,
        max_stocks: Optional[int],
        gains_rate: float,
        deferral: float,
        pockets: Optional[Mapping[str, float]] = None,
        exchange_price: float = 1.0,
        hurdle: Union[float, SwitchRule] = 1.0,
        groups: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> None:
        self.names = [str(t) for t in tab.index]
        self.p = tab["price"].to_numpy(dtype=float)
        self.is_fund = tab["is_fund"].to_numpy(dtype=bool)
        self.pick = tab["tactical"].to_numpy(dtype=bool)
        self.C = float(capital)
        self.cash0 = float(cash)
        self.reserve = float(reserve)
        self.n0 = n0
        self.lam = float(risk_aversion) * float(years)
        # Return over the period above cash; the constant of cash itself drops out of every comparison
        self.m = (
            tab["alpha"].to_numpy(dtype=float)
            - tab["drag"].to_numpy(dtype=float) * float(years)
            + float(cash_shortfall)
        )
        idx = [str(t) for t in tab.index]
        self.S = risk.covariance.loc[idx, idx].to_numpy(dtype=float)
        self.g = risk.benchmark_cov.loc[idx].to_numpy(dtype=float)
        self.bvar = float(risk.benchmark_var)
        k = len(idx)
        self.buy = np.zeros((4, k))  # rate, minimum, maximum in the account's currency, proportional part
        self.sell = np.zeros((4, k))
        self.exit = np.zeros((4, k))  # the sale at the end of the holding period
        self.multi = bool(fees.multicurrency)
        self.ccy = np.array([str(c).upper() for c in tab["currency"]], dtype=object)
        self.home = fees.currency.upper()
        self.pockets = {str(c).upper(): float(v) for c, v in dict(pockets or {}).items()}
        self.fx_rates = {
            c: (fees.fx_rate(c, _spot_of(c, fees.currency, spot), True), fees.fx_rate(c, _spot_of(c, fees.currency, spot), False))
            for c in sorted({*self.ccy, *self.pockets} - {self.home})
        }
        self.spread = tab["half_spread"].to_numpy(dtype=float)
        for i, t in enumerate(idx):
            row = tab.iloc[i]
            ccy, fund = str(row["currency"]).upper(), bool(row["is_fund"])
            rate = _spot_of(ccy, fees.currency, spot)
            for arr, side in ((self.buy, True), (self.sell, False)):
                fee = fees.fee_for(t, is_etf=fund, buy=side)
                s = _spot_of(fee.currency, fees.currency, spot)
                arr[0, i] = fee.rate
                arr[1, i] = fee.minimum / s
                arr[2, i] = np.inf if fee.maximum is None else fee.maximum / s
                fx = fees.fx_rate(ccy, rate, buy=side)
                if self.multi:
                    fx *= float(exchange_price) if side else -float(exchange_price)
                arr[3, i] = fx + float(row["half_spread"])
            self.exit[:, i] = self.sell[:, i]
            if self.multi:
                self.exit[3, i] = float(row["half_spread"])
            self.buy[3, i] += float(row["purchase_tax"])
        # What today's orders weigh in the utility; ``buy`` and ``sell`` stay what leaves the account
        self.rule = hurdle if isinstance(hurdle, SwitchRule) else None
        self.hurdle = 1.0 if self.rule is not None else float(hurdle)
        self.buy_u, self.sell_u = self.buy * self.hurdle, self.sell * self.hurdle
        # With a rule for switches a purchase also has to bring what the rule asks for beyond the costs: so much for
        # the order, and so much of its value
        net = self.m[self.pick & ((n0 > 0) | tab["can_buy"].to_numpy(dtype=bool))]
        self.reach = float(net.max() - net.min()) if len(net) else 0.0
        self.more = self._beyond_costs(self.buy) if self.rule is not None else np.zeros((2, k))
        self.buy_u[[1, 3]] += self.more
        self.buy_rest = self.spread + tab["purchase_tax"].to_numpy(dtype=float)
        self.can_buy = tab["can_buy"].to_numpy(dtype=bool)
        w0 = n0 * self.p / self.C
        cap = np.where(self.is_fund & ~self.pick, 1.0, float(max_stock_weight))
        cap_shares = np.floor(np.maximum(cap, 0.0) * self.C / self.p + 1e-9)
        cap_shares = np.where(self.can_buy, cap_shares, 0.0)
        self.cap = np.maximum(cap_shares, n0)
        self.w0 = w0
        self.max_stocks = np.inf if max_stocks is None else max(int(max_stocks), int(((n0 > 0) & self.pick).sum()))
        # Weight of each group, also through funds; a group above its limit today may stay there but not grow
        self.G = np.zeros((0, k)) if groups is None else groups[0]
        self.limit = np.zeros(0) if groups is None else np.maximum(groups[1], self.G @ w0)
        avg = tab["avg_cost"].to_numpy(dtype=float)
        gain = np.where(np.isfinite(avg) & (avg > 0.0), np.maximum(self.p - avg, 0.0), 0.0)
        self.gain_tax = float(gains_rate) * gain  # tax due per share sold, in money
        self.deferral = float(deferral)
        self.least = 0.0                          # part of the capital that has to stay in picks

    def _beyond_costs(self, buy: np.ndarray) -> np.ndarray:
        """
        What the rule asks of a purchase of each pick beyond its costs: per order, and as a share of its value.

        ``buy`` has the costs of buying. A small order is dear for its size and has to promise more. The two parts
        are set so that they add up to what the rule says for an order of one place and of a tenth of it.
        """
        i, place = np.arange(len(self.p)), float(self.rule.place)

        def asked(value: float) -> np.ndarray:
            v = np.full(len(i), value)
            cost = np.maximum(self._fee(buy, i, v) + self._fee(self.exit, i, v), 0.0)
            # More than the distance between the best and the worst forecast is never there: asking for it is enough
            # to keep what is held, and still lets free cash be invested
            return np.minimum(self.rule.gain(cost / value) * value - cost, self.reach * value)

        whole, tenth = asked(place), asked(0.1 * place)
        rate = np.clip((whole - tenth) / (0.9 * place), 0.0, whole / place)
        return np.where(self.pick, np.vstack([whole - rate * place, rate]), 0.0)

    def pick_share(self, n: np.ndarray) -> float:
        return float((n * self.p)[self.pick].sum() / self.C)

    # -- costs, for asset numbers ``i`` (array) at share numbers ``n`` (same shape)
    def _fee(self, table: np.ndarray, i: np.ndarray, v: np.ndarray) -> np.ndarray:
        com = np.minimum(np.maximum(table[0][i] * v, table[1][i]), table[2][i])
        return np.where(v > 0.0, com + table[3][i] * v, 0.0)

    def cost(self, i: np.ndarray, n: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(costs counted in the utility, money leaving the account besides the shares themselves)."""
        d = n - self.n0[i]
        v = np.abs(d) * self.p[i]
        buy = np.where(d > 0.0, self._fee(self.buy, i, np.where(d > 0.0, v, 0.0)), 0.0)
        sell = np.where(d < 0.0, self._fee(self.sell, i, np.where(d < 0.0, v, 0.0)), 0.0)
        tax = np.where(d < 0.0, -d * self.gain_tax[i], 0.0)
        now = buy + sell + tax
        later = np.where(self.pick[i], self._fee(self.exit, i, n * self.p[i]), 0.0)
        return self.hurdle * (buy + sell) + np.where(d > 0.0, self.more[0, i] + self.more[1, i] * v, 0.0) + self.deferral * tax + later, now

    def cash(self, n: np.ndarray) -> float:
        i = np.arange(len(n))
        return float(self.cash0 - ((n - self.n0) * self.p).sum() - self.cost(i, n)[1].sum())

    def utility(self, n: np.ndarray) -> float:
        w = n * self.p / self.C
        i = np.arange(len(n))
        risk = float(w @ self.S @ w - 2.0 * (w @ self.g) + self.bvar)
        return float(self.m @ w - 0.5 * self.lam * risk - self.cost(i, n)[0].sum() / self.C)

    def exchange(self, n: np.ndarray) -> Tuple[Dict[str, float], float, float]:
        """
        For an account that keeps foreign currency: the net exchange of these orders, its true cost, and what the
        search charged for it with its price of a dollar.
        """
        d = n - self.n0
        v = np.abs(d) * self.p
        bought, sold = d > 0.0, d < 0.0
        foreign = self.ccy != self.home
        charged = float((v * bought * (self.buy[3] - self.buy_rest)).sum() + (v * sold * (self.sell[3] - self.spread)).sum())
        cost = self.cost(np.arange(len(n)), n)[1]
        flows: Dict[str, float] = {}
        for c in self.fx_rates:
            mine = self.ccy == c
            flows[c] = float((d * self.p + v * self.spread)[mine].sum())
        total_out = float((d * self.p).sum() + cost.sum()) - charged
        home = total_out - sum(flows.values())
        done, paid = conversions(flows, home, self.cash0 - sum(self.pockets.values()), self.pockets, self.fx_rates)
        return done, paid, charged if foreign.any() else 0.0

    def true_cash(self, n: np.ndarray) -> float:
        if not self.multi:
            return self.cash(n)
        _, paid, charged = self.exchange(n)
        return self.cash(n) + charged - paid

    def true_utility(self, n: np.ndarray) -> float:
        if not self.multi:
            return self.utility(n)
        done, paid, charged = self.exchange(n)
        value = self.utility(n) + self.hurdle * (charged - paid) / self.C
        if self.rule is not None:
            # A purchase that is paid with the dollars of a sale costs less, so less is asked of it: at the true cost as well
            v = np.maximum(n - self.n0, 0.0) * self.p
            table = self.buy.copy()
            table[3] = self.buy_rest
            for c, rates in self.fx_rates.items():
                mine = self.ccy == c
                bought = float(v[mine].sum())
                if bought > 0.0:
                    table[3, mine] += rates[0] * min(max(done.get(c, 0.0), 0.0) / bought, 1.0)
            less = self.more - self._beyond_costs(table)
            value += float((np.where(v > 0.0, less[0], 0.0) + less[1] * v).sum()) / self.C
        return value

    def feasible(self, n: np.ndarray, tol: float = 1e-6) -> bool:
        # An account that is short of the reserve today may stay so, but not buy: purchases need room for a worse price
        floor = self.reserve if bool((n > self.n0 + 1e-9).any()) else min(self.reserve, self.cash0)
        return bool(
            (n >= 0.0).all() and (n <= self.cap + 1e-9).all() and self.cash(n) >= floor - tol
            and int(((n > 0) & self.pick).sum()) <= self.max_stocks
            and bool((self.G @ (n * self.p / self.C) <= self.limit + 1e-9).all())
        )

    def _room(self, i: np.ndarray, load: np.ndarray) -> np.ndarray:
        """Weight that can be added to each asset ``i`` before a group reaches its limit; ``load`` is groups x len(i)."""
        if not len(self.limit):
            return np.full(len(i), np.inf)
        g = self.G[:, i]
        with np.errstate(divide="ignore", invalid="ignore"):
            room = np.where(g > 0.0, np.maximum(self.limit[:, None] - load, 0.0) / g, np.inf)
        return room.min(axis=0)

    # -- the search
    def _gain(self, i: np.ndarray, ni: np.ndarray, n: np.ndarray, base: np.ndarray, r: np.ndarray) -> np.ndarray:
        dw = (ni - n[i]) * self.p[i] / self.C
        return self.m[i] * dw - self.lam * (r[i] * dw + 0.5 * self.S[i, i] * dw * dw) - (self.cost(i, ni)[0] - base[i]) / self.C

    def improve(self, n: np.ndarray, frozen: Optional[np.ndarray] = None, max_steps: int = 500) -> np.ndarray:
        n = n.astype(float).copy()
        k = len(n)
        every = np.arange(k)
        diag = np.diag(self.S)
        blocked = np.zeros(k, dtype=bool) if frozen is None else frozen
        cap = np.where(blocked, 0.0, self.cap)
        floor_cash = self.reserve                       # purchases only: a sale is never held back
        for _ in range(int(max_steps)):
            w = n * self.p / self.C
            r = self.S @ w - self.g
            base_u, base_c = self.cost(every, n)
            cash = float(self.cash0 - ((n - self.n0) * self.p).sum() - base_c.sum())
            free = cash - floor_cash
            count = int(((n > 0) & self.pick).sum())
            spare = max(float(w[self.pick].sum()) - self.least, 0.0)     # what can leave the picks
            load = self.G @ w
            top = n + np.floor(np.minimum(self._room(every, load[:, None]) * self.C / self.p, 1e12) + 1e-9)
            best = (1e-10, None)

            # One order against cash
            slope = self.m - self.lam * r
            targets = []
            for table, sign in ((self.buy_u, 1.0), (self.sell_u, -1.0)):
                prop = sign * (table[3] + table[0]) + np.where(self.pick, self.exit[3] + self.exit[0], 0.0)
                x = (slope - prop) / np.maximum(self.lam * diag, 1e-12)
                t = n + x * self.C / self.p
                targets += [np.floor(t), np.ceil(t)]
            spend = np.maximum(free - self.buy[1], 0.0) / (1.0 + self.buy[3] + self.buy[0]) / self.p
            targets += [np.zeros(k), self.n0.copy(), n + np.floor(np.maximum(spend, 0.0)), n + 1.0, n - 1.0]
            for t in targets:
                t = np.clip(t, 0.0, np.maximum(cap, np.minimum(n, cap)))
                t = np.where(t > n, np.minimum(np.minimum(t, n + np.floor(np.maximum(spend, 0.0))), top), t)
                gain = self._gain(every, t, n, base_u, r)
                _, c = self.cost(every, t)
                left = cash - (t - n) * self.p - (c - base_c)
                new = self.pick & (n <= 0) & (t > 0)
                ok = (t != n) & ((left >= floor_cash - 1e-9) | (t < n)) & ~(new & (count + 1 > self.max_stocks))
                ok &= ~self.pick | ((n - t) * self.p / self.C <= spare + 1e-12)
                gain = np.where(ok, gain, -np.inf)
                i = int(np.argmax(gain))
                if gain[i] > best[0]:
                    best = (float(gain[i]), [(i, float(t[i]))])

            # Exchange part or all of one holding for another asset
            move = self._best_exchange(n, w, r, slope, diag, cap, base_u, base_c, free, count, best[0], load, spare)
            if move is not None:
                best = move
            if best[1] is None:
                break
            for i, value in best[1]:
                n[i] = value
        return n

    def _best_exchange(
        self, n: np.ndarray, w: np.ndarray, r: np.ndarray, slope: np.ndarray, diag: np.ndarray, cap: np.ndarray,
        base_u: np.ndarray, base_c: np.ndarray, free: float, count: int, floor: float, load: np.ndarray, spare: float, keep: int = 160,
    ) -> Optional[Tuple[float, List[Tuple[int, float]]]]:
        """
        Best sale of (part of) one holding ``j`` that pays for more of another asset ``i``.

        Every pair gets an upper bound first: its gain with costs proportional to the amount only, plus every fixed
        fee the sale could save. The ``keep`` pairs with the highest bounds are then computed in whole shares.
        """
        held = np.flatnonzero(n > 0)
        room = np.maximum(np.maximum(cap, n) - n, 0.0) * self.p / self.C
        if not len(held) or not (room > 0.0).any():
            return None
        later = np.where(self.pick, self.exit[3] + self.exit[0], 0.0)
        buy, sell = self.buy_u, self.sell_u
        prop_i = np.where(n < self.n0, -(sell[3] + sell[0]), buy[3] + buy[0]) + later
        prop_j = np.where(n > self.n0, -(buy[3] + buy[0]), sell[3] + sell[0])[held] - later[held]
        diff = (slope - prop_i)[None, :] - (slope[held] + prop_j)[:, None]
        curv = np.maximum(self.lam * (diag[None, :] + diag[held][:, None] - 2.0 * self.S[held]), 1e-12)
        limit = np.minimum(w[held][:, None], room[None, :])
        if len(self.limit):
            # What is left in the groups of ``i`` once ``j`` is sold completely
            g = self.G[:, None, :]
            freed = self.limit[:, None] - load[:, None] + self.G[:, held] * w[held][None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                limit = np.minimum(limit, np.where(g > 0.0, np.maximum(freed, 0.0)[:, :, None] / g, np.inf).min(axis=0))
        x = np.clip(diff / curv, 0.0, limit)
        fixed = np.where(n == self.n0, buy[1], 0.0) + np.where((n <= 0) & self.pick, self.sell[1], 0.0)
        saved = buy[1] + 2.0 * sell[1]
        # A minimum commission covers part of the proportional one, so the bound leaves that part out
        slack = buy[0] * w * self.C + sell[0] * w * self.C
        bound = diff * x - 0.5 * curv * x * x + ((saved + slack)[held][:, None] + np.where(n < self.n0, sell[1], 0.0)[None, :] - fixed[None, :]) / self.C
        bound[np.arange(len(held)), held] = -np.inf
        bound = np.where(limit > 0.0, bound, -np.inf)
        flat = bound.ravel()
        top = np.argpartition(-flat, min(keep, flat.size) - 1)[: int(keep)]
        top = top[flat[top] > floor]
        if not len(top):
            return None
        row, i = np.divmod(top, bound.shape[1])
        j = held[row]
        xs = x[row, i]
        most = limit[row, i]
        back_j = np.where(n[j] > self.n0[j], (n[j] - self.n0[j]) * self.p[j] / self.C, xs)
        back_i = np.where(n[i] < self.n0[i], (self.n0[i] - n[i]) * self.p[i] / self.C, xs)
        amounts = np.minimum(np.concatenate([xs, w[j], most, back_j, back_i]), np.tile(most, 5))
        i, j = np.tile(i, 5), np.tile(j, 5)
        down = amounts * self.C / self.p[j]
        nj = np.concatenate([np.maximum(n[j] - np.ceil(down - 1e-9), 0.0), np.maximum(n[j] - np.floor(down + 1e-9), 0.0)])
        want = np.tile(np.rint(amounts * self.C / self.p[i]), 2)
        i, j = np.tile(i, 2), np.tile(j, 2)
        cu, cc = self.cost(j, nj)
        got = free + (n[j] - nj) * self.p[j] - (cc - base_c[j])
        opening = np.where(n[i] == self.n0[i], self.buy[1][i], 0.0)
        room_shares = np.maximum(np.maximum(cap, n) - n, 0.0)[i]
        if len(self.limit):
            after = load[:, None] + self.G[:, j] * ((nj - n[j]) * self.p[j] / self.C)[None, :]
            room_shares = np.minimum(room_shares, np.floor(np.minimum(self._room(i, after) * self.C / self.p[i], 1e12) + 1e-9))
        full = np.floor(np.maximum(got - opening, 0.0) / (1.0 + self.buy[3][i] + self.buy[0][i]) / self.p[i] + 1e-9)
        ups = np.concatenate([np.minimum(np.minimum(want, full + 1.0), room_shares), np.minimum(full + 1.0, room_shares)])
        i, j, nj, cu, got = np.tile(i, 2), np.tile(j, 2), np.tile(nj, 2), np.tile(cu, 2), np.tile(got, 2)
        ni = n[i] + ups
        for _ in range(3):
            _, ci = self.cost(i, ni)
            short = (ni - n[i]) * self.p[i] + (ci - base_c[i]) - got
            ni = np.maximum(np.where(short > 1e-9, ni - np.maximum(np.ceil(short / self.p[i] - 1e-9), 1.0), ni), n[i])
        iu, ci = self.cost(i, ni)
        di = (ni - n[i]) * self.p[i] / self.C
        dj = (nj - n[j]) * self.p[j] / self.C
        gain = (
            self.m[i] * di + self.m[j] * dj
            - self.lam * (r[i] * di + r[j] * dj + 0.5 * (diag[i] * di * di + diag[j] * dj * dj) + self.S[i, j] * di * dj)
            - (iu - base_u[i] + cu - base_u[j]) / self.C
        )
        left = got - (ni - n[i]) * self.p[i] - (ci - base_c[i])
        new = (self.pick[i] & (n[i] <= 0) & (ni > 0)).astype(int)
        gone = ((nj <= 0) & self.pick[j]).astype(int)
        ok = (ni > n[i]) & (nj < n[j]) & (left >= -1e-9) & (count + new - gone <= self.max_stocks)
        ok &= -(np.where(self.pick[i], di, 0.0) + np.where(self.pick[j], dj, 0.0)) <= spare + 1e-12
        gain = np.where(ok, gain, -np.inf)
        k = int(np.argmax(gain))
        if gain[k] <= floor:
            return None
        return float(gain[k]), [(int(i[k]), float(ni[k])), (int(j[k]), float(nj[k]))]


def optimize_account(
    assets: pd.DataFrame,
    risk: AccountRisk,
    fees: BrokerFees,
    cash: float,
    holdings: Optional[Mapping[str, float]] = None,
    spot: Optional[Mapping[str, float]] = None,
    holding_days: float = 126.0,
    risk_aversion: float = 3.0,
    equity_premium: float = 0.045,
    cash_reserve: float = 0.0,
    cash_buffer: float = 0.0,
    max_stock_weight: float = 0.10,
    max_stocks: Optional[int] = None,
    min_stock_share: float = 0.0,
    gains_rate: float = 0.26,
    deferral_years: float = 5.0,
    polish: bool = True,
    pockets: Optional[Mapping[str, float]] = None,
    hurdle: Union[float, SwitchRule] = 1.0,
    exposures: Optional[pd.DataFrame] = None,
    limits: Optional[Mapping[str, float]] = None,
) -> AccountPlan:
    """
    Whole-share orders that serve the account best over the next ``holding_days`` trading days.

    Parameters
    ----------
    assets : pd.DataFrame
        One row per share or fund, indexed by ticker. ``price`` (required) is in the account's currency. Optional:
        ``is_fund``, ``currency`` of the quotation, ``alpha`` (expected return above the reference over the whole
        holding period), ``drag`` (what the asset costs a year in dividend tax, against a fund), ``half_spread``,
        ``purchase_tax``, ``can_buy`` (False for a share that may only be sold), ``avg_cost`` (average purchase cost
        in the account's currency, for the tax on gains), ``tactical`` (True for an asset that is a pick and will be
        sold again; default: every share and no fund).
    risk : AccountRisk
        From :func:`~factorlab.portfolio.account.risk.build_account_risk`; must know every asset of the table.
    fees : BrokerFees
        Price list of the broker.
    cash, holdings
        Cash of the account and shares held now (ticker -> number of shares).
    spot : mapping
        Units of each foreign currency per unit of the account's currency.
    holding_days : float
        Trading days a position is expected to be kept: ``alpha`` must be the forecast for this period.
    risk_aversion : float
        Weight of the squared tracking error. At 3, an extra 1% a year is worth a tracking error of 8% at most.
    equity_premium : float
        Expected yearly return of the reference portfolio above cash.
    cash_reserve : float
        Cash that is not invested.
    cash_buffer : float
        The same as a part of the account: 0.01 keeps 1% in cash, room for orders that fill above the last close.
    max_stock_weight : float
        Largest weight of one share, or of a fund that is a pick, after a purchase, as a part of the invested capital.
        A larger position already held may stay.
    max_stocks : int, optional
        Largest number of picks (``tactical`` assets).
    min_stock_share : float
        Keep at least this part of the capital in picks, and choose the best account that does. An account within 2%
        of it is not pushed further. ``summary["forced_bonus"]`` is the extra return a year at which the search moved
        there on its own; ``summary["min_share_met"]`` is False when the limits do not allow so much.
    gains_rate, deferral_years
        Tax on realised gains. It lowers the cash in full; the utility counts only what paying it ``deferral_years``
        earlier costs.
    pockets : mapping, optional
        The part of ``cash`` that is held in foreign currency (currency -> value in the account's currency). Only with
        ``fees.multicurrency``.
    hurdle : float or SwitchRule
        Number of times today's order costs count in the decision. At 1 an order is placed when it pays for itself
        over the holding period. An account that is looked at every day can also wait: the forecasts change, and an
        order placed at the first small gain is often followed by the next one before it has earned its fees. A
        value above 1 asks for the gain that makes acting now better than waiting. A
        :class:`~factorlab.portfolio.account.switching.SwitchRule` works that gain out for each pick from its costs and from
        how far apart and how lasting the forecasts are: a purchase then has to bring it, and a sale only what it costs.
    exposures, limits
        Table asset x group with the part of an asset that belongs to a group (1 for a share in its sector, the
        sector weights for a fund), and the largest weight of each group in the capital. A group that is above its
        limit today may stay there but not grow.
    """
    tab = _asset_table(assets)
    tab.index = tab.index.astype(str)
    held = pd.Series({str(k): float(v) for k, v in dict(holdings or {}).items()}, dtype=float)
    held = held[held != 0.0]
    unknown = [t for t in held.index if t not in tab.index]
    if unknown:
        raise KeyError(f"No price for the holding(s) {unknown}.")
    if (held < 0.0).any():
        raise ValueError(f"Short positions are not possible in this account: {list(held.index[held < 0.0])}.")
    price = pd.to_numeric(tab["price"], errors="coerce")
    bad = [t for t in tab.index if not (np.isfinite(price[t]) and price[t] > 0.0)]
    if [t for t in bad if t in held.index]:
        raise ValueError(f"No valid price for the holding(s) {[t for t in bad if t in held.index]}.")
    absent = [t for t in tab.index if t not in risk.covariance.index]
    if [t for t in absent if t in held.index]:
        raise KeyError(f"The risk model does not know the holding(s) {[t for t in absent if t in held.index]}.")
    tab = tab.drop(index=list(dict.fromkeys(bad + absent)))
    tab["alpha"] = pd.to_numeric(tab["alpha"], errors="coerce").fillna(0.0)
    tab["drag"] = pd.to_numeric(tab["drag"], errors="coerce").fillna(0.0)
    groups = None
    if limits:
        if exposures is None or [g for g in limits if g not in exposures.columns]:
            raise KeyError("limits needs a column of exposures for each of its groups.")
        table = exposures.reindex(index=tab.index, columns=list(limits)).fillna(0.0).to_numpy(dtype=float)
        if (table < 0.0).any() or not all(math.isfinite(float(v)) and float(v) >= 0.0 for v in limits.values()):
            raise ValueError("exposures and limits must be finite and >= 0.")
        groups = (table.T, np.array([float(v) for v in limits.values()]))
    if tab.empty:
        raise ValueError("The asset table has no asset with a price and a risk estimate.")
    if not math.isfinite(float(cash)) or float(cash) < 0.0:
        raise ValueError(f"cash must be finite and >= 0, got {cash!r}.")
    for name, value, low in (
        ("holding_days", holding_days, 1.0), ("risk_aversion", risk_aversion, 0.0), ("cash_reserve", cash_reserve, 0.0),
        ("max_stock_weight", max_stock_weight, 0.0), ("equity_premium", equity_premium, 0.0),
        ("hurdle", 1.0 if isinstance(hurdle, SwitchRule) else hurdle, 1.0),
    ):
        if not math.isfinite(float(value)) or float(value) < low:
            raise ValueError(f"{name} must be finite and >= {low}, got {value!r}.")
    if not 0.0 <= float(min_stock_share) < 1.0:
        raise ValueError(f"min_stock_share must be in [0, 1), got {min_stock_share!r}.")

    n0 = held.reindex(tab.index).fillna(0.0).to_numpy(dtype=float)
    p = tab["price"].to_numpy(dtype=float)
    total = float(cash) + float(n0 @ p)
    if not 0.0 <= float(cash_buffer) < 1.0:
        raise ValueError(f"cash_buffer must be in [0, 1), got {cash_buffer!r}.")
    cash_reserve = max(float(cash_reserve), float(cash_buffer) * total)
    capital = total - float(cash_reserve)
    if capital <= 0.0:
        raise ValueError(f"Nothing to invest: the account is worth {total:.2f} and {float(cash_reserve):.2f} are kept in cash.")
    pockets = {str(c).upper(): float(v) for c, v in dict(pockets or {}).items() if float(v) != 0.0}
    if pockets and not fees.multicurrency:
        raise ValueError("Foreign cash needs an account that keeps it: fees.with_multicurrency().")
    if any(v < 0.0 for v in pockets.values()) or sum(pockets.values()) > float(cash) + 1e-6:
        raise ValueError("pockets must be positive parts of cash.")
    if pockets:
        # Room for exchanging all of it, which the search does not see
        cash_reserve += 0.005 * sum(pockets.values())
        capital = total - cash_reserve
    years = float(holding_days) / ANN_DAYS
    growth = 0.02 + float(equity_premium)
    common = dict(
        risk=risk, cash=float(cash), n0=n0, fees=fees, spot=spot, capital=capital, reserve=float(cash_reserve),
        years=years, risk_aversion=float(risk_aversion), cash_shortfall=float(equity_premium) * years,
        max_stock_weight=float(max_stock_weight), max_stocks=max_stocks, gains_rate=float(gains_rate),
        deferral=1.0 - (1.0 + growth) ** (-float(deferral_years)), pockets=pockets, hurdle=hurdle, groups=groups,
    )
    prices_of_exchange = (1.0, 0.5, 0.0, -1.0) if fees.multicurrency else (1.0,)

    def solve(bonus: float, starts: Sequence[np.ndarray] = (), least: float = 0.0) -> Tuple[_Problem, np.ndarray]:
        t = tab.copy()
        if bonus:
            t.loc[t["tactical"].astype(bool), "alpha"] += bonus * years
        found: List[Tuple[float, _Problem, np.ndarray]] = []
        for price_of_exchange in prices_of_exchange:
            prob = _Problem(t, **common, exchange_price=price_of_exchange)
            prob.least = least
            first = list(starts) if least else _starts(prob, starts)
            candidates = [prob.improve(s) for s in first]
            candidates = [c for c in candidates if prob.feasible(c)] or [n0.copy()]
            best = max(candidates, key=prob.utility)
            if polish and not least:
                best = _polish(prob, best)
            # The search only knows a price for the exchange: at the true cost another candidate, or no order, can be better
            for x in (best, *candidates, n0.copy()) if prob.multi else (best,):
                if prob.true_cash(x) >= -1e-6 and prob.pick_share(x) >= least - 1e-9:
                    found.append((prob.true_utility(x), prob, x))
        if not found:
            return prob, n0.copy()
        _, prob, best = max(found, key=lambda x: x[0])
        return prob, best

    prob, n = solve(0.0)
    bonus, met = 0.0, True
    # The tax on the gains of the funds that make room leaves the account: it cannot be asked for as picks
    wanted = float(min_stock_share) * max(1.0 - float((n0 * prob.gain_tax)[~prob.pick].sum()) / prob.C, 0.0)
    if wanted > 0.0 and prob.pick_share(n) < wanted and not (prob.pick_share(n) >= wanted - 0.02 and prob.pick_share(n0) >= wanted - 0.02):
        low, high, best_n = 0.0, 0.02, n
        while high <= 5.0:
            _, trial = solve(high, [n])
            if prob.pick_share(trial) > prob.pick_share(best_n):
                best_n = trial
            if prob.pick_share(trial) >= wanted:
                break
            low, high = high, high * 2.0
        met = prob.pick_share(best_n) >= wanted
        if met:
            for _ in range(8):
                mid = 0.5 * (low + high)
                _, trial = solve(mid, [best_n])
                if prob.pick_share(trial) >= wanted:
                    high, best_n = mid, trial
                else:
                    low = mid
        bonus = min(high, 5.0)
        # The bonus moves whole positions and can overshoot by far: go back towards the best account that still has enough
        prob, n = solve(0.0, [best_n], least=min(wanted, prob.pick_share(best_n)))
    plan = _plan(tab, prob, n, fees, spot, risk, total, bonus, years, float(risk_aversion), float(equity_premium), groups, list(limits or ()))
    plan.summary["min_share_met"] = bool(met)
    return plan


def _share_exchange_cost(orders: pd.DataFrame, currency: pd.Series, home: str, exchanged: Mapping[str, float], paid: float) -> pd.DataFrame:
    """Spread the cost of the day's net exchange over the orders that caused it, in proportion to their value."""
    out = orders.copy()
    out["total"] = out["total"] - out["fx_cost"]
    out["cash_flow"] = out["cash_flow"] + out["fx_cost"]
    out["fx_cost"] = 0.0
    if paid <= 0.0 or not len(out):
        return out
    ccy = currency.reindex(out.index)
    inward = {c for c, v in exchanged.items() if v > 0.0}
    cause = (out["side"] == "BUY") & (ccy.isin(inward) if inward else ccy.eq(home))
    if not cause.any():
        cause = pd.Series(True, index=out.index)
    part = out["value"].where(cause, 0.0)
    fx = paid * part / float(part.sum())
    out["fx_cost"] = fx
    out["total"] += fx
    out["cash_flow"] -= fx
    return out


def _starts(prob: _Problem, extra: Sequence[np.ndarray]) -> List[np.ndarray]:
    k = len(prob.n0)
    zero = np.zeros(k)
    keep_funds = np.where(prob.pick, 0.0, prob.n0)
    keep_stocks = np.where(prob.pick, prob.n0, 0.0)
    out = [prob.n0.copy(), zero, *[np.asarray(e, dtype=float).copy() for e in extra]]
    out.append(prob.improve(zero, frozen=prob.pick))
    if keep_funds.any() and keep_stocks.any():
        out += [keep_funds, keep_stocks]
    seen, unique = set(), []
    for s in out:
        key = s.tobytes()
        if key not in seen:
            seen.add(key)
            unique.append(s)
    return unique


def _polish(prob: _Problem, n: np.ndarray, rounds: int = 2) -> np.ndarray:
    """
    Leave out each holding in turn, search again without it and then with it; keep any improvement. With up to six
    holdings, where one expensive share decides what else fits, every pair of them as well.
    """
    best, u = n, prob.utility(n)
    for _ in range(int(rounds)):
        improved = False
        held = np.flatnonzero(best > 0)[:25]
        groups = [[i] for i in held]
        if len(held) <= 6:
            groups += [[i, j] for a, i in enumerate(held) for j in held[a + 1:]]
        for group in groups:
            frozen = np.zeros(len(best), dtype=bool)
            frozen[group] = True
            trial = best.copy()
            trial[group] = 0.0
            trial = prob.improve(trial, frozen=frozen)
            for cand in (trial, prob.improve(trial)):
                if prob.feasible(cand) and prob.utility(cand) > u + 1e-9:
                    best, u, improved = cand, prob.utility(cand), True
        if not improved:
            break
    return best


def _plan(
    tab: pd.DataFrame, prob: _Problem, n: np.ndarray, fees: BrokerFees, spot: Optional[Mapping[str, float]],
    risk: AccountRisk, total: float, bonus: float, years: float, risk_aversion: float, equity_premium: float,
    groups: Optional[Tuple[np.ndarray, np.ndarray]] = None, group_names: Sequence[str] = (),
) -> AccountPlan:
    shares = pd.Series(n, index=tab.index)
    before = pd.Series(prob.n0, index=tab.index)
    delta = shares - before
    orders = order_costs(tab, fees, delta[delta != 0.0], spot=spot)
    exchanged: Dict[str, float] = {}
    if prob.multi:
        exchanged, paid, _ = prob.exchange(n)
        orders = _share_exchange_cost(orders, tab["currency"].astype(str).str.upper(), prob.home, exchanged, paid)
    gains_tax = pd.Series(np.maximum(-delta.to_numpy(dtype=float), 0.0) * prob.gain_tax, index=tab.index)
    if len(orders):
        orders["gains_tax"] = gains_tax.reindex(orders.index).to_numpy(dtype=float)
        orders["cash_flow"] = orders["cash_flow"] - orders["gains_tax"]
        order = pd.DataFrame({"s": (orders["side"] == "BUY").astype(int), "v": -orders["value"]}, index=orders.index)
        orders = orders.loc[order.sort_values(["s", "v"], kind="stable").index]
    else:
        orders["gains_tax"] = pd.Series(dtype=float)
    cash_after = prob.true_cash(n)
    p = prob.p
    keep = (n > 0) | (prob.n0 > 0)
    i = np.arange(len(n))
    sell_later = np.where(prob.pick, prob._fee(prob.exit, i, n * p), 0.0)
    pos = pd.DataFrame(
        {
            "is_fund": prob.is_fund, "tactical": prob.pick, "currency": tab["currency"].astype(str).to_numpy(), "price": p,
            "shares_before": prob.n0, "shares": n, "value": n * p, "weight": n * p / total,
            "weight_before": prob.n0 * p / total,
            "alpha": tab["alpha"].to_numpy(dtype=float), "drag": tab["drag"].to_numpy(dtype=float) * years,
            "exit_cost": sell_later,
        },
        index=tab.index,
    )[keep]
    round_trip = orders["total"].reindex(pos.index).fillna(0.0).where(pos["shares"] > pos["shares_before"], 0.0)
    pos["break_even"] = ((round_trip + pos["exit_cost"]) / pos["value"].where(pos["value"] > 0.0)).fillna(0.0) + pos["drag"]
    pos["net_alpha"] = pos["alpha"] - pos["break_even"]

    w = pd.Series(n * p / prob.C, index=tab.index)
    w0 = pd.Series(prob.w0, index=tab.index)
    alpha_ret = float((pos["alpha"] * pos["value"]).sum() / prob.C)
    drag_ret = float((pos["drag"] * pos["value"]).sum() / prob.C)
    idle = max(1.0 - float(w.sum()), 0.0)
    te = risk.tracking_error(w)
    # The numbers of the plan use the true forecasts, without the bonus of a forced share of single stocks
    parts = {
        "alpha": alpha_ret, "dividend_tax": -drag_ret, "idle_cash": -idle * equity_premium * years,
        "risk": -0.5 * risk_aversion * years * te ** 2, "costs_now": -float(orders["total"].sum()) / prob.C,
        "costs_later": -float(sell_later.sum()) / prob.C,
    }
    summary = {
        "account_value": total, "capital": prob.C, "cash_before": prob.cash0, "cash_after": cash_after,
        "holding_days": years * ANN_DAYS, "hurdle": None if prob.rule is not None else prob.hurdle, "n_orders": int(len(orders)),
        "n_stocks": int(((n > 0) & ~prob.is_fund).sum()), "n_funds": int(((n > 0) & prob.is_fund).sum()),
        "n_picks": int(((n > 0) & prob.pick).sum()), "pick_share": float((n * p)[prob.pick].sum() / prob.C),
        "stock_share": float((n * p)[~prob.is_fund].sum() / prob.C), "fund_share": float((n * p)[prob.is_fund].sum() / prob.C),
        "te_before": risk.tracking_error(w0), "te_after": te,
        "vol_before": risk.volatility(w0), "vol_after": risk.volatility(w), "vol_reference": math.sqrt(max(risk.benchmark_var, 0.0)),
        "costs": float(orders["total"].sum()), "gains_tax": float(orders["gains_tax"].sum()) if len(orders) else 0.0,
        "turnover": float(orders["value"].sum()) / prob.C, "forced_bonus": float(bonus),
        "utility": {**parts, "total": float(sum(parts.values()))}, "currency": fees.currency, "plan": fees.key,
        "exchanged": {c: float(v) for c, v in exchanged.items()}, "risk_aversion": risk_aversion,
        "equity_premium": equity_premium,
        "groups": {},
    }
    if groups is not None:
        weights = groups[0] @ (n * p / prob.C)
        summary["groups"] = {g: {"weight": float(x), "limit": float(l)} for g, x, l in zip(group_names, weights, groups[1])}
    return AccountPlan(shares=shares[shares > 0], orders=orders, positions=pos, cash=cash_after, summary=summary)
