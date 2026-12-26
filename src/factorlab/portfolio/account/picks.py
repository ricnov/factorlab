"""
Top picks: the few shares and funds with the highest expected return after costs, in one ranking for all markets.

An expected return here has four parts: the market (cash rate plus the premium of shares, the same for every
candidate), the view on the market it belongs to, the view on its sector, and what its own signals say about it
against its sector. The first part does not decide anything, so the ranking goes by the other three minus what the
order costs now, what the sale costs later and what the dividends lose in tax: by how much the pick should beat the
index fund of its market. A share with a high beta gets no credit for it: shares with high betas have not earned
the premium that theory gives them, and a ranking with that credit becomes a ranking by beta.

:func:`decide` turns the forecasts into orders, for this style and for the account built around index funds.
:func:`picks_record` asks what the same list would have earned in the past.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from factorlab.portfolio.account.broker import BrokerFees
from factorlab.portfolio.account.inputs import SAME_ISSUER, AccountData, AccountInputs, market_forecast
from factorlab.portfolio.account.optimizer import AccountPlan, optimize_account

__all__ = ["STYLES", "decide", "index_rules", "pick_table", "top_list", "reasons", "picks_record"]

STYLES = ("picks", "core")

#: Name of the group that limits the weight of one market: ``market:us``.
MARKET_GROUP = "market:"
#: Name of the group that limits the weight of all funds that are picks together.
FUND_GROUP = "ETFs"


def decide(
    table: pd.DataFrame,
    inputs: AccountInputs,
    fees: BrokerFees,
    cash: float,
    known: Mapping[str, float],
    holding_days: float,
    style: str = "core",
    max_sector_weight: Optional[float] = None,
    max_market_weight: Optional[float] = None,
    max_fund_share: Optional[float] = None,
    **rules: Any,
) -> AccountPlan:
    """
    The orders for an account: :func:`~factorlab.portfolio.account.optimizer.optimize_account` in one of two styles.

    ``core`` is an account of index funds in which a share has to earn its place. ``picks`` is an account of
    ``max_stocks`` places. Only candidates at the top of today's ranking can be bought (:func:`top_list`, after costs
    and within the limits for sectors, markets and funds), and what is held gives way when a better one earns
    ``hurdle`` times the cost of the switch. ``summary["listed"]`` is the list. The limits also hold for the
    weights, through funds. ``rules`` are the optimizer's.
    """
    common = dict(spot=inputs.spot, holding_days=holding_days, **rules)
    if style == "core":
        plan = optimize_account(table, inputs.risk, fees, cash, known, **common)
        plan.summary.update(style=style, listed=[])
        return plan
    if style != "picks":
        raise ValueError(f"style must be one of {STYLES}, got {style!r}.")
    places = int(rules.get("max_stocks") or 10)
    most = float(rules.get("max_stock_weight", 1.1 / places))
    wealth = float(cash) + sum(float(table.at[t, "price"]) * float(n) for t, n in known.items())
    ranking = pick_table(inputs, fees, max(wealth / places, 1.0))
    fits = ranking[(ranking["price"] <= most * wealth * (1.0 - float(rules.get("cash_buffer", 0.0)))).to_numpy()]

    def names(part: Optional[float], of: int) -> Optional[int]:
        return None if part is None else max(int(math.floor(float(part) * of + 0.5)), 1)

    exposures, limits = [], {}
    kinds = table["is_fund"].astype(bool) & table["tactical"].astype(bool)
    markets = pd.get_dummies(table["market"].astype(str)).astype(float).add_prefix(MARKET_GROUP)
    sectors = inputs.sectors[[c for c in inputs.sectors.columns if c != "other"]].reindex(table.index).fillna(0.0)
    for part, group in ((max_sector_weight, sectors), (max_market_weight, markets), (max_fund_share, kinds.astype(float).rename(FUND_GROUP).to_frame())):
        if part is not None and len(group.columns) > (1 if group is markets else 0):
            exposures.append(group)
            limits.update({c: max(float(part), names(part, places) * most) for c in group.columns})
    extra = {"exposures": pd.concat(exposures, axis=1), "limits": limits} if exposures else {}
    for of in (places, 2 * places, 4 * places):          # expensive shares leave money over: look further down the list
        listed = top_list(
            fits, of, names(max_sector_weight, of), names(max_market_weight, of) if len(markets.columns) > 1 else None, names(max_fund_share, of)
        )
        today = table.copy()
        today["can_buy"] = today["can_buy"].astype(bool) & today.index.isin(listed)
        plan = optimize_account(today, inputs.risk, fees, cash, known, **extra, **common)
        if plan.summary["min_share_met"]:
            break
    plan.summary.update(style=style, listed=listed[:places])
    return plan


def index_rules(rules: Mapping[str, Any]) -> Dict[str, Any]:
    """The rules of the account that only holds index funds, for comparison with one that follows ``rules``."""
    out = {k: v for k, v in rules.items() if k in ("cash_buffer", "cash_reserve", "hurdle", "gains_rate", "deferral_years", "equity_premium")}
    if rules.get("style", "core") == "core" and "risk_aversion" in rules:
        out["risk_aversion"] = rules["risk_aversion"]
    return {**out, "style": "core"}


def _order_cost(fees: BrokerFees, ticker: str, value: float, row: Mapping[str, Any], spot: Mapping[str, float], buy: bool, now: bool) -> float:
    """Commission, exchange, half the spread and purchase tax of one order, in the account's currency."""
    fund, ccy = bool(row["is_fund"]), str(row["currency"]).upper()
    fee_ccy = fees.fee_for(ticker, is_etf=fund, buy=buy).currency.upper()
    fee = float(fees.commission(ticker, value, spot=spot.get(fee_ccy, 1.0), is_etf=fund, buy=buy))
    # An account that keeps dollars does not have to change them back when it sells
    fx = fees.fx_rate(ccy, spot.get(ccy, 1.0), buy=buy) if now or not fees.multicurrency else 0.0
    return fee + value * (fx + float(row["half_spread"]) + (float(row["purchase_tax"]) if buy else 0.0))


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    return np.array([0.5 * math.erfc(-float(v) / math.sqrt(2.0)) if np.isfinite(v) else np.nan for v in np.ravel(x)])


def pick_table(inputs: AccountInputs, fees: BrokerFees, ticket: float, plan: Optional[AccountPlan] = None) -> pd.DataFrame:
    """
    Every candidate as an investment idea for an order of about ``ticket`` in the account's currency, best first.

    The order is the whole number of shares closest to the ticket (at least one). All returns are for the holding
    period: ``forecast`` is the expected return above the market of the asset, made of ``market_part``,
    ``sector_part`` and ``own_part``; ``cost`` is what buying it now and selling it later takes, ``dividend_tax`` what
    its dividends cost against holding the index fund, and ``net`` what is left. ``break_even`` is how much the asset
    has to beat its market by for the idea to pay. ``chance`` is the probability that it beats the index fund of its
    market after costs, if the forecast is right on average: ``net`` against ``active_vol``, its annual volatility
    around that fund.
    """
    a = inputs.assets
    tactical = a["tactical"].astype(bool) if "tactical" in a.columns else ~a["is_fund"].astype(bool)
    years = float(inputs.info.get("years", 0.5))
    held = plan.shares if plan is not None else pd.Series(dtype=float)
    weight = plan.positions["weight"] if plan is not None and len(plan.positions) else pd.Series(dtype=float)
    cov = inputs.risk.covariance
    core = {str(m): t for t, m, f, rule in zip(a.index, a["market"], a["is_fund"], a["rule"]) if bool(f) and rule == "all" and t in cov.index}
    diag = pd.Series(np.diag(cov.to_numpy(dtype=float)), index=cov.index)
    rows = []
    for t, r in a[tactical].iterrows():
        price = float(r["price"])
        n = max(int(round(float(ticket) / price)), 1)
        value = n * price
        cost = (_order_cost(fees, str(t), value, r, inputs.spot, True, True) + _order_cost(fees, str(t), value, r, inputs.spot, False, False)) / value
        drag = float(r["drag"]) * years
        fund = core.get(str(r["market"]))
        active = float("nan")
        if fund is not None and t in cov.index:
            active = math.sqrt(max(float(diag[t]) - 2.0 * float(cov.at[t, fund]) + float(diag[fund]), 0.0))
        ccy = str(r["currency"]).upper()
        rows.append(
            {
                "ticker": t, "name": r["name"], "kind": "ETF" if bool(r["is_fund"]) else "share", "market": r["market"], "sector": r["sector"],
                "country": r["country"], "price": price * inputs.spot.get(ccy, 1.0), "currency": ccy, "shares": n, "value": value,
                "forecast": float(r["alpha"]), "market_part": float(r.get("alpha_market", 0.0)), "sector_part": float(r.get("alpha_sector", 0.0)),
                "own_part": float(r.get("alpha_share", r["alpha"])), "cost": cost, "dividend_tax": drag, "break_even": cost + drag,
                "net": float(r["alpha"]) - cost - drag, "active_vol": active, "dividend_yield": float(r["dividend_yield"]),
                "index_weight": float(r["index_weight"]), "can_buy": bool(r["can_buy"]), "held": float(held.get(t, 0.0)),
                "weight": float(weight.get(t, 0.0)) if t in held.index else 0.0,
            }
        )
    out = pd.DataFrame(rows).set_index("ticker")
    out.insert(out.columns.get_loc("active_vol") + 1, "chance", _normal_cdf((out["net"] / (out["active_vol"] * math.sqrt(years))).to_numpy(dtype=float)))
    return out.sort_values(["net", "forecast"], ascending=False, kind="stable")


def top_list(
    ranking: pd.DataFrame, n: int = 10, max_per_sector: Optional[int] = None, max_per_market: Optional[int] = None, max_funds: Optional[int] = None,
) -> List[str]:
    """
    The first ``n`` tickers of :func:`pick_table` that can be bought, with at most ``max_per_sector`` of one sector,
    ``max_per_market`` of one market and ``max_funds`` funds.
    """
    out: List[str] = []
    count: Dict[str, int] = {}
    for t, r in ranking.iterrows():
        if len(out) >= int(n):
            break
        groups = {MARKET_GROUP + str(r["market"]): max_per_market, str(r["sector"]): max_per_sector if str(r["sector"]) else None}
        groups[FUND_GROUP if r["kind"] == "ETF" else ""] = max_funds if r["kind"] == "ETF" else None
        if not bool(r["can_buy"]) or any(limit is not None and count.get(g, 0) >= int(limit) for g, limit in groups.items()):
            continue
        out.append(str(t))
        for g in groups:
            count[g] = count.get(g, 0) + 1
    return out


def reasons(detail: Optional[pd.DataFrame], tickers: Sequence[str], most: int = 3, level: float = 0.5) -> pd.Series:
    """
    What speaks for and against each ticker, in words: ``momentum, quality; against: value (6 of 8 models)``.

    ``detail`` has one column ``theme:<name>`` per group of factors with standard scores (positive = good), and the
    columns ``models_for`` and ``models``.
    """
    out = {}
    for t in tickers:
        if detail is None or t not in detail.index:
            out[t] = ""
            continue
        row = detail.loc[t]
        z = row[[c for c in detail.columns if str(c).startswith("theme:")]].astype(float).dropna()
        z.index = [str(c).split(":", 1)[1].replace("_", " and ") for c in z.index]
        good = list(z[z >= level].sort_values(ascending=False).index[: int(most)])
        bad = list(z[z <= -level].sort_values().index[:2])
        text = ", ".join(good) if good else "no group of factors stands out"
        text += f"; against: {', '.join(bad)}" if bad else ""
        if "models" in detail.columns and float(row.get("models", 0) or 0) > 0:
            text += f" ({int(row['models_for'])} of {int(row['models'])} models)"
        out[t] = text
    return pd.Series(out, dtype=object)


def picks_record(
    data: AccountData,
    fees: BrokerFees,
    top: int = 10,
    ticket: float = 2500.0,
    max_per_sector: Optional[int] = 3,
    step: int = 21,
    holding_days: float = 126.0,
    hurdle: float = 2.0,
    start: Any = None,
    score: Optional[Callable[[pd.Series], pd.Series]] = None,
) -> Dict[str, Any]:
    """
    What the list would have earned in the past: ``top`` shares in equal parts, reviewed every ``step`` trading days.

    On each review the shares of all markets are ranked by the forecast made on that day. A share on the list is
    replaced when the best one that is not on it is better by ``hurdle`` times the cost of the switch. Returns count
    from the close of the day after the review, each against the index of its own market in the same currency, so that
    neither the market nor the dollar decides the result. Funds are left out: their history is that of the sectors.

    Returns ``daily`` (``gross``, ``net`` of costs), ``lists`` (review day -> tickers), ``picks`` (one row per share
    and review day with the return above its market over the next ``holding_days``) and ``summary``.
    """
    days = data.calendar()
    first = pd.Timestamp(start) if start is not None else days[min(504, len(days) // 2)]
    days = days[days >= first]
    reviews = list(days[:-2][:: int(step)])
    spot = {str(c).upper(): float(data.fx[c].dropna().iloc[-1]) for c in data.fx.columns}
    active, costs, sector = {}, {}, {}
    for m in data.markets:
        active[m.key] = m.ret.sub(m.index_ret, axis=0).reindex(days)
        spread = m.half_spread.median() if m.half_spread is not None else pd.Series(dtype=float)
        for t in m.close.columns:
            row = {"is_fund": False, "currency": m.currency, "half_spread": float(spread.get(t, np.nan)), "purchase_tax": data.taxes.rate(str(t), days[-1])}
            row["half_spread"] = row["half_spread"] if np.isfinite(row["half_spread"]) else 0.0005
            costs[str(t)] = tuple(_order_cost(fees, str(t), float(ticket), row, spot, buy, buy) / float(ticket) for buy in (True, False))
            sector[str(t)] = str(m.sectors.get(t, ""))
    wide = pd.concat(active.values(), axis=1)
    wide = wide.loc[:, ~wide.columns.duplicated()]
    known = wide.notna()
    path = wide.fillna(0.0).to_numpy(dtype=float).cumsum(axis=0)
    column = {str(t): i for i, t in enumerate(wide.columns)}
    current: List[str] = []
    lists: Dict[pd.Timestamp, List[str]] = {}
    rows = []
    paid = pd.Series(0.0, index=days)
    for d in reviews:
        alphas = []
        tilt = dict(data.market_view(d)) if data.market_view is not None else {}
        for m in data.markets:
            f = market_forecast(m, d, "picks", tilt.get(m.key, 0.0))
            a = f["alpha"][f["member"].to_numpy(dtype=bool)]
            alphas.append(a if score is None else score(a))
        a = pd.concat(alphas)
        a = a[~a.index.duplicated()]
        a = a[[SAME_ISSUER.get(str(t)) not in a.index for t in a.index]]
        if not float(a.abs().max()) > 0.0:
            continue                                    # no forecast yet
        trip = pd.Series({t: sum(costs[t]) for t in a.index})
        order = list((a - trip).sort_values(ascending=False, kind="stable").index)
        keep = [t for t in current if t in a.index]
        left = [t for t in current if t not in a.index]
        count: Dict[str, int] = {}
        for t in keep:
            count[sector[t]] = count.get(sector[t], 0) + 1
        for t in order:
            if t in keep:
                continue
            limit = max_per_sector is not None and sector[t] != "" and count.get(sector[t], 0) >= int(max_per_sector)
            if len(keep) < int(top):
                if limit:
                    continue
                out = None
            else:
                pool = [k for k in keep if not limit or sector[k] == sector[t]]
                if not pool:
                    continue
                out = min(pool, key=lambda k: float(a[k]))
                if float(a[t]) - float(hurdle) * (costs[t][0] + costs[out][1]) - costs[t][1] <= float(a[out]) - costs[out][1]:
                    if limit:
                        continue
                    break
            if out is not None:
                keep.remove(out)
                left.append(out)
                count[sector[out]] -= 1
            keep.append(t)
            count[sector[t]] = count.get(sector[t], 0) + 1
        new = [t for t in keep if t not in current]
        at = int(days.get_loc(d))
        paid.iloc[at + 1] += (sum(costs[t][0] for t in new) + sum(costs[t][1] for t in left if t in costs)) / float(top)
        current = keep
        lists[d] = list(current)
        end = at + 1 + int(holding_days)
        for t in current:
            done = end < len(days)
            rows.append({"date": d, "ticker": t, "forecast": float(a[t]), "new": t in new, "active": float(path[end, column[t]] - path[at + 1, column[t]]) if done else np.nan})
    if not lists:
        return {"daily": pd.DataFrame(columns=["gross", "net"]), "lists": {}, "picks": pd.DataFrame(), "summary": {"years": 0.0}}
    dates = sorted(lists)
    gross = pd.Series(np.nan, index=days)
    for d, nxt in zip(dates, [*dates[1:], None]):
        a0 = int(days.get_loc(d)) + 2                   # bought at the close of the next day: earns from the day after
        a1 = int(days.get_loc(nxt)) + 2 if nxt is not None else len(days)
        cols = [column[t] for t in lists[d]]
        part = wide.iloc[a0:a1, cols].where(known.iloc[a0:a1, cols])
        gross.iloc[a0:a1] = part.mean(axis=1).fillna(0.0).to_numpy()
    begin = int(days.get_loc(dates[0])) + 1
    daily = pd.DataFrame({"gross": gross, "net": gross.fillna(0.0) - paid}).iloc[begin:].fillna({"gross": 0.0})
    picks = pd.DataFrame(rows)
    years = len(daily) / 252.0
    monthly = daily["net"].rolling(21).sum().iloc[20::21]
    se = float(monthly.std(ddof=1) / math.sqrt(len(monthly))) if len(monthly) > 5 else float("nan")
    done = picks["active"].dropna()
    te = float(daily["net"].rolling(5).sum().iloc[4:].std(ddof=1) * math.sqrt(252.0 / 5.0)) if len(daily) > 30 else float("nan")
    mean = float(daily["net"].mean() * 252.0)
    summary = {
        "start": daily.index[0], "end": daily.index[-1], "years": years, "names": int(top), "reviews": len(lists),
        "gross_ann": float(daily["gross"].mean() * 252.0), "net_ann": mean, "cost_ann": float(paid.sum() / years) if years else float("nan"),
        "tracking_error": te, "t_stat": float(monthly.mean() / se) if np.isfinite(se) and se > 0.0 else float("nan"),
        "changes_per_year": float((picks["new"].sum() - len(lists[dates[0]])) / years) if years else float("nan"),
        "picks_ahead": float((done > 0.0).mean()) if len(done) else float("nan"), "picks_counted": int(len(done)),
        "median_pick": float(done.median()) if len(done) else float("nan"),
        "years_to_prove": float((2.0 * te / mean) ** 2) if mean > 0.0 and np.isfinite(te) else float("inf"),
    }
    return {"daily": daily, "lists": lists, "picks": picks, "summary": summary}
