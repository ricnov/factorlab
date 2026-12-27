"""
What the account would have done in the past: the live rules on every rebalance day, with the broker's fees.

On each rebalance day :func:`simulate_account` builds the asset table and the risk model from what was known that
evening, lets the optimizer choose whole-share orders and fills them at the close of the next trading day, with
commission, currency conversion, spread and purchase tax. Dividends arrive after withholding and Italian tax, the
stamp duty is taken every day, and the tax on gains when a gain is realised. The same account that only ever buys
the core funds is simulated beside it: the difference between the two is what the single shares and the partial funds
added after everything.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from factorlab.portfolio.account.broker import BrokerFees
from factorlab.portfolio.account.inputs import AccountData, account_inputs, dividends_per_share
from factorlab.portfolio.account.optimizer import AccountPlan, conversions
from factorlab.portfolio.account.picks import decide
from factorlab.portfolio.account.switching import forecast_half_life
from factorlab.portfolio.account.taxes import ITALIAN_RATE, STAMP_DUTY, GainsTax, dividend_tax

__all__ = ["AccountBook", "AccountPrices", "AccountSimulation", "day_facts", "simulate_account", "compare_accounts"]

ANN = 252.0


@dataclass
class AccountSimulation:
    """
    Result of :func:`simulate_account`.

    ``history`` has one row per day: ``value``, ``cash``, ``stocks``, ``funds``, ``commission``, ``fx_cost``,
    ``tax``, ``spread``, ``gains_tax``, ``dividends``, ``dividend_tax``, ``stamp``. ``trades`` lists every order filled,
    ``plans`` the summary of every rebalance. ``days`` has what every holding gained on each day (:func:`day_facts`), for
    :func:`~factorlab.portfolio.account.attribution.attribute_account`.
    """

    history: pd.DataFrame
    trades: pd.DataFrame
    plans: pd.DataFrame
    settings: Dict[str, Any] = field(default_factory=dict)
    days: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def returns(self) -> pd.Series:
        """Daily returns after all costs and taxes paid so far."""
        return self.history["value"].pct_change().iloc[1:]

    def summary(self) -> Dict[str, float]:
        """Yearly return, volatility, costs and activity."""
        h = self.history
        years = max((h.index[-1] - h.index[0]).days / 365.25, 1e-9)
        r = self.returns
        mean_value = float(h["value"].mean())
        cost = {c: float(h[c].sum()) for c in ("commission", "fx_cost", "tax", "spread", "gains_tax", "stamp")}
        return {
            "years": years,
            "return_ann": float((h["value"].iloc[-1] / h["value"].iloc[0]) ** (1.0 / years) - 1.0),
            "vol_ann": float(r.std(ddof=1) * math.sqrt(ANN)),
            "max_drawdown": float((h["value"] / h["value"].cummax() - 1.0).min()),
            "orders_per_year": float(len(self.trades)) / years,
            "turnover_ann": (float(self.trades["value"].sum()) / mean_value / years) if len(self.trades) else 0.0,
            "stock_share": float((h["stocks"] / h["value"]).mean()),
            "cash_share": float((h["cash"] / h["value"]).mean()),
            "trading_cost_ann": sum(cost[c] for c in ("commission", "fx_cost", "tax", "spread")) / mean_value / years,
            **{f"{k}_total": v for k, v in cost.items()},
        }


class AccountPrices:
    """
    What an account sees on each of ``days``: prices, dividends and tax rates of every share and fund, in its currency.

    ``px`` carries the last price over days without a trade (to value the account), ``traded`` does not (to fill
    orders), ``dividends`` holds the cash per share on ex-dates and ``kept`` the share of it left after the
    withholding of the company's country and the Italian tax.
    """

    def __init__(self, data: AccountData, days: pd.DatetimeIndex, withholding: Optional[Mapping[str, float]] = None, gains_rate: float = ITALIAN_RATE):
        home = data.currency.upper()
        close: List[pd.DataFrame] = []
        traded: List[pd.DataFrame] = []
        payout: List[pd.DataFrame] = []
        country: Dict[str, str] = {}
        for m in data.markets:
            full = m.close.reindex(m.close.index.union(days)).sort_index()
            dv = m.dividends.reindex(full.index).fillna(0.0)
            if m.currency.upper() != home:
                q = data.fx[m.currency.upper()]
                fx = 1.0 / q.reindex(q.index.union(full.index)).ffill().reindex(full.index)
                full, dv = full.mul(fx, axis=0), dv.mul(fx, axis=0)
            traded.append(full.reindex(days))
            close.append(full.ffill().reindex(days))
            payout.append(dv.reindex(days).fillna(0.0))
            default = "United States" if m.currency.upper() == "USD" else ""
            country.update({str(t): str(m.countries.get(t, default)) for t in m.close.columns})
        fund_full = data.fund_close.reindex(data.fund_close.index.union(days)).sort_index()
        fund_div = dividends_per_share(data.fund_close, data.fund_ret).reindex(days).fillna(0.0)
        px = pd.concat([*close, fund_full.ffill().reindex(days)], axis=1)
        px_traded = pd.concat([*traded, fund_full.reindex(days)], axis=1)
        cash_div = pd.concat([*payout, fund_div], axis=1)
        keep = ~px.columns.duplicated()
        self.days = days
        self.px, self.traded, self.dividends = px.loc[:, keep], px_traded.loc[:, keep], cash_div.loc[:, keep]
        funds = set(data.fund_close.columns.astype(str))
        self.is_fund = {str(t): str(t) in funds for t in self.px.columns}
        self.last_trade = {str(t): self.traded[t].last_valid_index() for t in self.traded.columns}
        self.kept = {
            t: 1.0 - (float(gains_rate) if self.is_fund[t] else dividend_tax(country.get(t, ""), withholding, gains_rate))
            for t in map(str, self.px.columns)
        }

    def dividends_since(self, ticker: str, seen: Optional[Any], day: pd.Timestamp) -> float:
        """
        Cash per share on ``day``, with that of the days since ``seen``, when the holding last had a price: the close of an
        ex-date may come a day late, and the dividend is known only with it.
        """
        if ticker not in self.dividends.columns:
            return 0.0
        at = self.dividends.index.get_loc(day)
        if seen is None or at == 0 or self.dividends.index[at - 1] <= pd.Timestamp(seen):
            return float(self.dividends.at[day, ticker])
        if pd.isna(self.traded.at[day, ticker]):
            return 0.0                                  # it counts when the next price is there
        paid = self.dividends[ticker].iloc[: at + 1]
        return float(paid[paid.index > pd.Timestamp(seen)].sum())


def day_facts(row: Mapping[str, Any]) -> Dict[str, Any]:
    """
    What the attribution of an account needs to keep of a day (a row of :meth:`AccountBook.step`), as plain data.

    ``before`` is the value at the close before and ``held`` the holdings of that close: ticker -> value then and gain
    since, both in the account's currency, the gain with dividends before tax. ``cash:USD`` is foreign cash. ``costs`` are
    those of the orders, ``taxes`` the tax on gains and dividends and the stamp duty. The value of the day is
    ``before`` plus the gains less costs and taxes.
    """
    return {
        "before": float(row["before"]),
        "held": {str(t): [round(float(v), 6), round(float(g), 6)] for t, (v, g) in row["held"].items()},
        "costs": float(row["commission"] + row["fx_cost"] + row["tax"] + row["spread"]),
        "taxes": float(row["gains_tax"] + row["dividend_tax"] + row["stamp"]),
    }


class AccountBook:
    """
    Cash, shares, purchase costs and waiting orders of an account, moved forward one trading day at a time.

    The simulation and the paper account both live in this class, so a paper account is filled, taxed and valued by
    the same rules as the past was. :meth:`to_dict` and :meth:`from_dict` store it between two runs.
    """

    def __init__(self, cash: float, gains_rate: float = ITALIAN_RATE, stamp_duty: float = STAMP_DUTY):
        self.cash = float(cash)                       # in the account's currency
        self.pockets: Dict[str, float] = {}           # foreign cash in its own currency (Multicurrency accounts)
        self.shares: Dict[str, float] = {}
        self.pending: List[Dict[str, Any]] = []
        self.stamp_duty = float(stamp_duty)
        self.costs = GainsTax(rate=float(gains_rate))
        self.marks: Dict[str, Tuple[float, str]] = {}  # last price seen of each holding, and its day
        self.worth: Dict[str, float] = {}             # value of each holding and of foreign cash at the last close

    def days_to_see(self, data: AccountData, days: pd.DatetimeIndex) -> pd.DatetimeIndex:
        """``days`` and those before on which a holding had no price yet (at most a month): its dividends may have come since."""
        seen = [pd.Timestamp(self.marks[t][1]) for t in self.shares if t in self.marks]
        first = max(min([*seen, days[0]]), days[0] - pd.Timedelta(days=30))
        calendar = data.calendar()
        return days.union(calendar[(calendar > first) & (calendar < days[0])])

    def queue(self, assets: pd.DataFrame, target: pd.Series, date: Any) -> None:
        """Replace the waiting orders by those that lead from the shares held to ``target``."""
        held = pd.Series({t: n for t, n in self.shares.items() if t in assets.index}, dtype=float)
        delta = target.reindex(target.index.union(held.index)).fillna(0.0).sub(held, fill_value=0.0)
        self.pending = [
            {
                "ticker": str(t), "shares": float(n), "date": pd.Timestamp(date), "currency": str(assets.at[t, "currency"]).upper(),
                "half_spread": float(assets.at[t, "half_spread"]),
            }
            for t, n in delta.items() if n != 0.0
        ]

    def step(
        self, day: pd.Timestamp, prices: AccountPrices, data: AccountData, fees: BrokerFees, pay_out: bool = True
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """One trading day: dividends, orders filled at the close (sales first), stamp duty. Returns the day and its trades.

        The day has the amounts of every kind, the value ``before`` (at the last close) and in ``held`` the value of each
        holding then and its gain since (:func:`day_facts`). A share that has not traded for ten days is paid out at its last
        price; ``pay_out=False`` keeps it, for an account whose holdings are known from elsewhere.
        """
        d = pd.Timestamp(day)
        home = data.currency.upper()
        row: Dict[str, Any] = dict.fromkeys(("commission", "fx_cost", "tax", "spread", "gains_tax", "dividends", "dividend_tax", "stamp"), 0.0)
        px = prices.px.loc[d]
        trades: List[Dict[str, Any]] = []
        seen_on = {t: m[1] for t, m in self.marks.items()}

        def is_fund(t: str) -> bool:
            return bool(prices.is_fund.get(t, t in data.funds))

        def mark(t: str) -> float:
            """Price that values a holding: today's, or the last one seen when the data no longer have it."""
            if t in px.index and pd.notna(px[t]):
                if pd.notna(prices.traded.at[d, t]) or t not in self.marks:
                    self.marks[t] = (float(px[t]), d.strftime("%Y-%m-%d"))
                return float(px[t])
            if t not in self.marks:
                self.marks[t] = (float(self.costs.average_cost(t) or 0.0), d.strftime("%Y-%m-%d"))
            return self.marks[t][0]

        rates: Dict[str, float] = {}

        def spot(currency: str) -> float:
            if currency == home:
                return 1.0
            if currency not in rates:
                rates[currency] = float(data.fx[currency].loc[:d].dropna().iloc[-1])
            return rates[currency]

        # What the holdings of the last close have gained, before anything is paid or traded
        held: Dict[str, Tuple[float, float]] = {}
        for t, n in self.shares.items():
            old = self.worth.get(t, n * self.marks[t][0] if t in self.marks else n * mark(t))
            held[t] = (old, n * mark(t) - old)
        for c, amount in self.pockets.items():
            old = self.worth.get(f"cash:{c}", amount / spot(c))
            held[f"cash:{c}"] = (old, amount / spot(c) - old)
        row["before"] = self.cash + sum(v for v, _ in held.values())

        # Dividends of the shares held overnight, after both taxes
        for t, n in self.shares.items():
            amount = prices.dividends_since(t, seen_on.get(t), d) * n
            if amount > 0.0:
                net = amount * prices.kept[t]
                self.cash += net
                row["dividends"] += net
                row["dividend_tax"] += amount - net
                held[t] = (held[t][0], held[t][1] + amount)
        # A share that stopped trading for good (take-over, bankruptcy) is paid out at its last price
        for t in list(self.shares) if pay_out else []:
            price, seen = mark(t), pd.Timestamp(self.marks[t][1])
            last = prices.last_trade.get(t)
            trades_again = last is not None and last > d
            # without a column in the data it may be today's download that failed: wait longer
            if not trades_again and (d - seen).days > (10 if t in px.index else 30):
                n = self.shares.pop(t)
                got = n * price
                tax = self.costs.sell(t, n, got, d.year, is_fund(t))
                self.cash += got - tax
                row["gains_tax"] += tax
        left = []

        # Sales first, then what is paid in the currency those sales brought in, then the rest
        for o in sorted(self.pending, key=lambda x: (x["shares"] > 0.0, x["currency"] == home, x["shares"])):
            t, n = o["ticker"], float(o["shares"])
            p = float(prices.traded.at[d, t]) if t in prices.traded.columns and pd.notna(prices.traded.at[d, t]) else float("nan")
            if not math.isfinite(p):
                if (d - pd.Timestamp(o["date"])).days <= 7:
                    left.append(o)
                continue
            fund = is_fund(t)
            if n < 0.0:
                n = -min(-n, self.shares.get(t, 0.0))
            ccy = o["currency"]
            s = spot(ccy)
            fee_ccy = fees.fee_for(t, is_etf=fund, buy=n > 0.0).currency.upper()
            fs = spot(fee_ccy)
            tax_rate = data.taxes.rate(t, d) if n > 0.0 else 0.0
            fx_rate = fees.fx_rate(ccy, s, buy=n > 0.0)
            rate = o["half_spread"] + tax_rate
            pocket = {c: amount / spot(c) for c, amount in self.pockets.items()}
            wealth = self.cash + sum(pocket.values())

            def exchange(q: float, gain: float = 0.0) -> Tuple[Dict[str, float], float, Dict[str, float], float]:
                """What an order of ``q`` shares moves in each currency, and what has to be exchanged for it."""
                v = q * p
                need = {**dict.fromkeys(pocket, 0.0), **({ccy: v + abs(v) * o["half_spread"]} if ccy != home else {})}
                at_home = float(fees.commission(t, abs(v), spot=fs, is_etf=fund, buy=q > 0.0)) + abs(v) * tax_rate + gain
                if ccy == home:
                    at_home += v + abs(v) * o["half_spread"]
                table = {c: (fees.fx_rate(c, spot(c), True), fees.fx_rate(c, spot(c), False)) for c in need}
                return (*conversions(need, at_home, self.cash, pocket, table), need, at_home)

            def cost(q: float) -> float:
                v = abs(q) * p
                fx = exchange(q)[1] if fees.multicurrency else v * fx_rate
                return float(fees.commission(t, v, spot=fs, is_etf=fund, buy=q > 0.0)) + v * rate + fx

            if n > 0.0 and not o.get("made"):               # an order known to have been filled needs no check of the money
                while n > 0.0 and n * p + cost(n) > wealth + 1e-9:
                    n = max(min(n - 1.0, math.floor(n * wealth / (n * p + cost(n)))), 0.0)
            if n == 0.0:
                continue
            v = abs(n) * p
            total = cost(n)
            fx_c, tax_c, sp_c = exchange(n)[1] if fees.multicurrency else v * fx_rate, v * tax_rate, v * o["half_spread"]
            gain_tax = 0.0
            if n < 0.0:
                gain_tax = self.costs.sell(t, -n, v - total, d.year, fund)
            if fees.multicurrency:
                done, fx_paid, need, at_home = exchange(n, gain_tax)
                total += fx_paid - fx_c
                fx_c = fx_paid
                self.cash -= at_home + sum(done.values()) + fx_paid
                for c in need:
                    self.pockets[c] = self.pockets.get(c, 0.0) + (done.get(c, 0.0) - need[c]) * spot(c)
                    if abs(self.pockets[c]) < 1e-6:
                        self.pockets.pop(c)
            else:
                self.cash -= n * p + total + gain_tax
            if n > 0.0:
                self.shares[t] = self.shares.get(t, 0.0) + n
                self.costs.buy(t, n, v + total)
            else:
                self.shares[t] = self.shares[t] + n
                if self.shares[t] <= 1e-9:
                    self.shares.pop(t)
            row["commission"] += total - fx_c - tax_c - sp_c
            row["fx_cost"] += fx_c
            row["tax"] += tax_c
            row["spread"] += sp_c
            row["gains_tax"] += gain_tax
            trades.append({"date": d, "ticker": t, "shares": n, "price": p, "value": v, "cost": total, "gains_tax": gain_tax, "is_fund": fund})
        self.pending = left
        value = {t: n * mark(t) for t, n in self.shares.items()}
        self.marks = {t: m for t, m in self.marks.items() if t in self.shares}
        stamp = self.stamp_duty / ANN * sum(value.values())
        self.cash -= stamp
        row["stamp"] = stamp
        stocks = sum(v for t, v in value.items() if not is_fund(t))
        in_funds = sum(v for t, v in value.items() if is_fund(t))
        foreign = {f"cash:{c}": amount / spot(c) for c, amount in self.pockets.items()}
        cash = self.cash + sum(foreign.values())
        self.worth = {**value, **foreign}
        return {"date": d, "value": cash + stocks + in_funds, "cash": cash, "stocks": stocks, "funds": in_funds, **row, "held": held}, trades

    def plan(self, data: AccountData, fees: BrokerFees, day: Any, holding_days: float, stocks: bool, funds: str, **rules: Any) -> Tuple[AccountPlan, Any]:
        """The orders of the live rules for this account on the evening of ``day``; they wait for the next trading day."""
        inp = account_inputs(data, day, holding_days=holding_days, stocks=stocks, funds=funds, keep=list(self.shares), style=str(rules.get("style", "core")))
        known = {t: n for t, n in self.shares.items() if t in inp.assets.index and t in inp.risk.covariance.index}
        table = inp.assets.copy()
        table["avg_cost"] = [self.costs.average_cost(t) or np.nan for t in table.index]
        pockets = {c: amount / inp.spot[c] for c, amount in self.pockets.items() if amount > 0.0}
        if rules.get("hurdle") == "auto" and rules.get("style") == "picks" and "half_life" not in rules:
            rules["half_life"] = forecast_half_life(data, day)
        plan = decide(
            table, inp, fees, max(self.cash, 0.0) + sum(pockets.values()), known, holding_days, gains_rate=self.costs.rate, pockets=pockets, **rules
        )
        self.queue(table, plan.shares, day)
        return plan, inp

    def to_dict(self) -> Dict[str, Any]:
        """Plain data for a JSON file."""
        return {
            "cash": self.cash,
            "pockets": dict(self.pockets),
            "shares": dict(self.shares),
            "pending": [{**o, "date": pd.Timestamp(o["date"]).strftime("%Y-%m-%d")} for o in self.pending],
            "stamp_duty": self.stamp_duty,
            "marks": {t: list(m) for t, m in self.marks.items()},
            "worth": dict(self.worth),
            "costs": self.costs.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AccountBook":
        book = cls(float(data["cash"]), stamp_duty=float(data["stamp_duty"]))
        book.pockets = {str(c): float(v) for c, v in dict(data.get("pockets") or {}).items()}
        book.costs = GainsTax.from_dict(data["costs"])
        book.shares = {str(t): float(n) for t, n in data["shares"].items()}
        book.pending = [{**o, "date": pd.Timestamp(o["date"])} for o in data["pending"]]
        book.marks = {str(t): (float(m[0]), str(m[1])) for t, m in dict(data.get("marks") or {}).items()}
        book.worth = {str(t): float(v) for t, v in dict(data.get("worth") or {}).items()}
        return book

    def split(self, ticker: str, ratio: float) -> None:
        """Account for a share split: ``ratio`` new shares for each old one."""
        if ticker in self.shares:
            self.shares[ticker] *= float(ratio)
        for o in self.pending:
            if o["ticker"] == ticker:
                o["shares"] *= float(ratio)
        if ticker in self.marks:
            self.marks[ticker] = (self.marks[ticker][0] / float(ratio), self.marks[ticker][1])
        self.costs.split(ticker, float(ratio))


def simulate_account(
    data: AccountData,
    fees: BrokerFees,
    capital: float,
    start: Any,
    end: Any = None,
    step: int = 21,
    stocks: bool = True,
    funds: str = "all",
    holding_days: float = 126.0,
    withholding: Optional[Mapping[str, float]] = None,
    gains_rate: float = ITALIAN_RATE,
    stamp_duty: float = STAMP_DUTY,
    on_plan: Optional[Callable[[pd.Timestamp, Any], None]] = None,
    **rules: Any,
) -> AccountSimulation:
    """
    Run the account from ``start`` to ``end`` with ``capital`` in cash on the first day.

    ``step`` is the number of trading days between two rebalances. ``rules`` go to
    :func:`~factorlab.portfolio.account.picks.decide` (``style``, ``risk_aversion``, ``max_stock_weight`` and so on). ``stocks=False`` and ``funds="core"`` give the account that only holds the core funds.
    """
    days = data.calendar()
    days = days[(days >= pd.Timestamp(start)) & (days <= (pd.Timestamp(end) if end is not None else days[-1]))]
    if len(days) < 2:
        raise ValueError("The simulation needs at least two trading days.")
    prices = AccountPrices(data, days, withholding, gains_rate)
    book = AccountBook(capital, gains_rate, stamp_duty)
    rows, trades, plans, facts = [], [], [], []
    rebalance = set(days[:-1][:: int(step)])
    if rules.get("hurdle") == "auto":
        rules.setdefault("look_every", float(step))
    for d in days:
        row, done = book.step(d, prices, data, fees)
        facts.append({"date": d.strftime("%Y-%m-%d"), **day_facts(row)})
        rows.append({k: v for k, v in row.items() if k not in ("held", "before")})
        trades += done
        if d in rebalance:
            plan, _ = book.plan(data, fees, d, holding_days, stocks, funds, **rules)
            plans.append({"date": d, **{k: v for k, v in plan.summary.items() if not isinstance(v, dict)}, **{f"u_{k}": v for k, v in plan.summary["utility"].items()}})
            if on_plan is not None:
                on_plan(d, plan)
    history = pd.DataFrame(rows).set_index("date")
    columns = ["date", "ticker", "shares", "price", "value", "cost", "gains_tax", "is_fund"]
    return AccountSimulation(
        history=history,
        trades=pd.DataFrame(trades, columns=columns),
        plans=pd.DataFrame(plans).set_index("date") if plans else pd.DataFrame(),
        settings={
            "capital": float(capital), "plan": fees.key, "step": int(step), "holding_days": float(holding_days),
            "stocks": bool(stocks), "funds": funds, **rules,
        },
        days=facts,
    )


def compare_accounts(account: AccountSimulation, reference: AccountSimulation) -> Dict[str, float]:
    """
    What one simulated account earned above another, a year: mean, tracking error, information ratio and t statistic.

    The t statistic uses returns over 21 days and is on the small side of reliable for a few years of history.
    """
    both = pd.concat([account.returns.rename("a"), reference.returns.rename("b")], axis=1).dropna()
    diff = both["a"] - both["b"]
    monthly = diff.rolling(21).sum().iloc[20::21]
    te = float(diff.rolling(5).sum().dropna().std(ddof=1) * math.sqrt(ANN / 5.0))
    mean = float(diff.mean() * ANN)
    se = float(monthly.std(ddof=1) / math.sqrt(len(monthly))) if len(monthly) > 2 else float("nan")
    return {
        "active_return_ann": mean,
        "tracking_error": te,
        "information_ratio": mean / te if te > 0.0 else float("nan"),
        "t_stat": float(monthly.mean() / se) if se and math.isfinite(se) and se > 0.0 else float("nan"),
        "end_value": float(account.history["value"].iloc[-1]),
        "end_value_reference": float(reference.history["value"].iloc[-1]),
        "years": float(len(both) / ANN),
    }
