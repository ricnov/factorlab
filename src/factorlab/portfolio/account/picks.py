"""
Top picks: the few shares and funds with the highest expected return after costs, in one ranking for all markets.

An expected return here has three parts: the market (cash rate plus the premium of shares, the same for every
candidate), the sector, and what its own signals say about it against its sector. The first part does not decide
anything, so the ranking goes by the other two minus what the order costs now, what the sale costs later and what the
dividends lose in tax: by how much the pick should beat the index fund of its market. A share with a high beta gets no
credit for it: shares with high betas have not earned the premium that theory gives them, and a ranking with that credit
becomes a ranking by beta. A view on whole markets (``AccountData.market_view``) is possible, but none is made here:
on long histories neither countries nor regions could be told apart in advance.

:func:`decide` turns the forecasts into orders, for this style and for the account built around index funds.
:func:`picks_record` asks what the same list would have earned in the past.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.portfolio.account.broker import BrokerFees
from factorlab.portfolio.account.inputs import SAME_ISSUER, AccountData, AccountInputs, dividend_costs, market_forecast
from factorlab.portfolio.account.optimizer import AccountPlan, optimize_account
from factorlab.portfolio.account.switching import DEFAULT_HALF_LIFE, DEFAULT_TRUST, SwitchRule

__all__ = ["STYLES", "decide", "index_rules", "pick_table", "top_list", "reasons", "picks_record"]

STYLES = ("picks", "core")

#: Times an order has to earn its costs when ``hurdle="auto"`` has nothing to work with: in an account of index funds, with
#: places for half of the candidates, and when the forecasts do not tell them apart.
CORE_HURDLE = 3.0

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
    hurdle: Union[str, float] = 1.0,
    half_life: float = DEFAULT_HALF_LIFE,
    look_every: float = 5.0,
    trust: float = DEFAULT_TRUST,
    **rules: Any,
) -> AccountPlan:
    """
    The orders for an account: :func:`~factorlab.portfolio.account.optimizer.optimize_account` in one of two styles.

    ``core`` is an account of index funds in which a share has to earn its place. ``picks`` is an account of
    ``max_stocks`` places. Only candidates at the top of today's ranking can be bought (:func:`top_list`, after costs
    and within the limits for sectors, markets and funds), and what is held gives way when a better one brings enough
    more. With ``hurdle="auto"`` a :class:`~factorlab.portfolio.account.switching.SwitchRule` says how much, from the costs
    of the better one, the forecasts of the day, their ``half_life``, the trading days between two looks (``look_every``) and the
    part of the forecasts that is expected to come true (``trust``); with a number the switch has to earn its costs that many times. ``summary["switch"]`` has the numbers.
    ``summary["listed"]`` is the list, and ``summary["left_out"]`` says why
    others with a better place in the ranking are not on it. The limits also hold for the weights, through funds.
    ``rules`` are the optimizer's.
    """
    auto = isinstance(hurdle, str)
    if auto and hurdle != "auto":
        raise ValueError(f"hurdle must be a number or 'auto', got {hurdle!r}.")
    common = dict(spot=inputs.spot, holding_days=holding_days, hurdle=CORE_HURDLE if auto else float(hurdle), **rules)
    if style == "core":
        plan = optimize_account(table, inputs.risk, fees, cash, known, **common)
        plan.summary.update(style=style, listed=[])
        return plan
    if style != "picks":
        raise ValueError(f"style must be one of {STYLES}, got {style!r}.")
    places = int(rules.get("max_stocks") or 10)
    most = float(rules.get("max_stock_weight", 1.1 / places))
    wealth = float(cash) + sum(float(table.at[t, "price"]) * float(n) for t, n in known.items())
    size = max(wealth / places, 1.0)
    ranking = pick_table(inputs, fees, size)
    switch: Dict[str, Any] = {}
    if auto:
        open_to = ranking[ranking["can_buy"].to_numpy(dtype=bool)]
        told = open_to["forecast"] - open_to["dividend_tax"]
        spread = float(told.std(ddof=0)) if len(told) > 1 else 0.0
    if auto and spread > 1e-9 and 2 * places < len(told):
        rule = SwitchRule(places, len(told), size, spread, half_life, holding_days, look_every, trust)
        common["hurdle"] = rule
        middle = open_to.groupby(["market", "kind"])["cost"].median()
        gains = dict(zip(middle.index, rule.gain(middle.to_numpy(dtype=float))))
        switch = {
            "half_life": float(half_life), "spread": rule.spread, "candidates": rule.candidates, "look_every": float(look_every), "trust": float(trust),
            "groups": [{"market": m, "kind": kind, "cost": float(middle[m, kind]), "gain": float(g)} for (m, kind), g in gains.items()],
        }
    fits = ranking[(ranking["price"] <= most * wealth * (1.0 - float(rules.get("cash_buffer", 0.0)))).to_numpy()]

    exposures, limits = [], {}
    kinds = table["is_fund"].astype(bool) & table["tactical"].astype(bool)
    markets = pd.get_dummies(table["market"].astype(str)).astype(float).add_prefix(MARKET_GROUP)
    sectors = inputs.sectors[[c for c in inputs.sectors.columns if c != "other"]].reindex(table.index).fillna(0.0)
    for part, group in ((max_sector_weight, sectors), (max_market_weight, markets), (max_fund_share, kinds.astype(float).rename(FUND_GROUP).to_frame())):
        if part is not None and len(group.columns) > (1 if group is markets else 0):
            exposures.append(group)
            # A place of whole shares may be a little larger than its part; a larger weight for one pick is no larger limit for a group
            limits.update({c: max(float(part), _places(part, places) * min(most, 1.1 / places)) for c in group.columns})
    extra = {"exposures": pd.concat(exposures, axis=1), "limits": limits} if exposures else {}

    def most_of(of: int) -> Tuple[Optional[int], Optional[int], Optional[int]]:
        return _places(max_sector_weight, of), _places(max_market_weight, of) if len(markets.columns) > 1 else None, _places(max_fund_share, of)

    # Expensive shares leave money over: look further down the list. Only a very small account that still cannot be
    # filled may take a name or two more of a group; the limits by weight hold for it as well
    limits_of, plan = most_of(places), None
    for of, group in ((places, places), (2 * places, places), (4 * places, places), (2 * places, 2 * places), (4 * places, 4 * places)):
        listed = top_list(fits, of, *most_of(group))
        today = table.copy()
        today["can_buy"] = today["can_buy"].astype(bool) & today.index.isin(listed)
        trial = optimize_account(today, inputs.risk, fees, cash, known, **extra, **common)
        if plan is None or trial.summary["min_share_met"] or (group == places and trial.summary["pick_share"] > plan.summary["pick_share"] + 1e-9):
            plan = trial
        if trial.summary["min_share_met"]:
            break
    # What is bought today is on the list, wherever the search had to go for it; the best of the others fill it up
    bought = [str(t) for t in ranking.index if float(plan.shares.get(t, 0.0)) > known.get(str(t), 0.0) + 1e-9]
    rest = top_list(pd.concat([fits[fits.index.isin(bought)], fits[~fits.index.isin(bought)]]), places, *limits_of)
    chosen = {*bought, *[t for t in rest if t not in bought][: max(places - len(bought), 0)]}
    listed = [str(t) for t in ranking.index if str(t) in chosen]
    last = max((ranking.index.get_loc(t) for t in listed), default=-1)
    count: Dict[str, int] = {}
    for t in listed:
        for g in _groups_of(ranking.loc[t], *limits_of):
            count[g] = count.get(g, 0) + 1
    left_out: Dict[str, str] = {}
    for t in ranking.index[: max(last, 0)]:
        full = [g for g, limit in _groups_of(ranking.loc[t], *limits_of).items() if limit is not None and count.get(g, 0) >= limit]
        if t in chosen:
            continue
        if t not in fits.index:
            left_out[str(t)] = "one share costs more than a place"
        elif not bool(ranking.at[t, "can_buy"]):
            left_out[str(t)] = _not_for_sale(str(t), bool(table.at[t, "is_fund"]), inputs)
        else:
            left_out[str(t)] = _why_full(full[-1], count) if full else "whole shares of the others fill the account better"
    plan.summary.update(style=style, place_size=size, listed=listed, left_out=left_out, switch=switch)
    return plan


def _places(part: Optional[float], of: int) -> Optional[int]:
    """How many of ``of`` places a group may take when its part is limited: rounded down, but one place at least unless the part is zero."""
    return None if part is None else max(int(math.floor(float(part) * of + 1e-9)), 1 if float(part) > 0.0 else 0)


def _groups_of(r: Mapping[str, Any], max_per_sector: Optional[int], max_per_market: Optional[int], max_funds: Optional[int]) -> Dict[str, Optional[int]]:
    """The groups that a candidate of the ranking counts in, with the largest number of each."""
    out = {MARKET_GROUP + str(r["market"]): max_per_market, str(r["sector"]): max_per_sector if str(r["sector"]) else None}
    if r["kind"] == "ETF":
        out[FUND_GROUP] = max_funds
    return out


def _why_full(group: str, count: Mapping[str, int]) -> str:
    what = ("ETFs", "ETF") if group == FUND_GROUP else ("of its market",) * 2 if group.startswith(MARKET_GROUP) else ("of its sector",) * 2
    return f"{count[group]} {what[0]} are on the list already" if count.get(group) else f"the limits allow no {'share ' if group != FUND_GROUP else ''}{what[1]}"


def _not_for_sale(ticker: str, fund: bool, inputs: AccountInputs) -> str:
    """Why a candidate of the ranking cannot be bought."""
    if fund:
        return "its price strays too far from the shares it should hold"
    if ticker in set(inputs.info.get("young", ())):
        return "listed for less than half a year"
    if ticker in set(inputs.info.get("wild", ())):
        return "swings more than twice as much as the middle share of its market"
    return "the same company is listed in euro" if ticker in SAME_ISSUER else "no longer in the index"


def index_rules(rules: Mapping[str, Any]) -> Dict[str, Any]:
    """The rules of the account that only holds index funds, for comparison with one that follows ``rules``."""
    out = {k: v for k, v in rules.items() if k in ("cash_buffer", "cash_reserve", "hurdle", "gains_rate", "deferral_years", "equity_premium")}
    if isinstance(out.get("hurdle"), str):
        out["hurdle"] = CORE_HURDLE
    if rules.get("style", "core") == "core" and "risk_aversion" in rules:
        out["risk_aversion"] = max(float(rules["risk_aversion"]), 1.0)     # with less, the cheapest fund alone would be "the index"
    return {**out, "style": "core"}


def _order_cost(fees: BrokerFees, ticker: str, value: float, row: Mapping[str, Any], spot: Mapping[str, float], buy: bool, now: bool) -> float:
    """Commission, exchange, half the spread and purchase tax of one order, in the account's currency."""
    fund, ccy = bool(row["is_fund"]), str(row["currency"]).upper()
    fee_ccy = fees.fee_for(ticker, is_etf=fund, buy=buy).currency.upper()
    fee = float(fees.commission(ticker, value, spot=spot.get(fee_ccy, 1.0), is_etf=fund, buy=buy))
    # An account that keeps dollars does not have to change them back when it sells
    fx = fees.fx_rate(ccy, spot.get(ccy, 1.0), buy=buy) if now or not fees.multicurrency else 0.0
    return fee + value * (fx + float(row["half_spread"]) + (float(row["purchase_tax"]) if buy else 0.0))


def chance_ahead(gain: Any, active_vol: Any, vol: Any, index_vol: Any, years: float) -> np.ndarray:
    """
    Probability of ending above the index after ``years``, when the expected return is ``gain`` more than that of the index.

    ``active_vol`` is the annual volatility of the difference, ``vol`` and ``index_vol`` those of the asset and the
    index. Returns compound, so the typical result lies below the expected one by half the variance: a share that swings
    more than its index ends below it more often than above it, even when the forecast is right.
    """
    g, a, v, i = (np.asarray(x, dtype=float) for x in (gain, active_vol, vol, index_vol))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (g - 0.5 * (v**2 - i**2) * float(years)) / (np.where(a > 1e-9, a, np.nan) * math.sqrt(float(years)))
    return _normal_cdf(z).reshape(z.shape)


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
    market after costs, if the forecast is right on average (:func:`chance_ahead`); ``active_vol`` is its annual volatility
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
        active, swing, base = float("nan"), float("nan"), float("nan")
        if fund is not None and t in cov.index:
            swing, base = math.sqrt(max(float(diag[t]), 0.0)), math.sqrt(max(float(diag[fund]), 0.0))
            active = math.sqrt(max(float(diag[t]) - 2.0 * float(cov.at[t, fund]) + float(diag[fund]), 0.0))
        ccy = str(r["currency"]).upper()
        rows.append(
            {
                "ticker": t, "name": r["name"], "kind": "ETF" if bool(r["is_fund"]) else "share", "market": r["market"], "sector": r["sector"],
                "country": r["country"], "price": price * inputs.spot.get(ccy, 1.0), "currency": ccy, "shares": n, "value": value,
                "forecast": float(r["alpha"]), "market_part": float(r.get("alpha_market", 0.0)), "sector_part": float(r.get("alpha_sector", 0.0)),
                "own_part": float(r.get("alpha_share", r["alpha"])), "cost": cost, "dividend_tax": drag, "break_even": cost + drag,
                "net": float(r["alpha"]) - cost - drag, "active_vol": active, "vol": swing, "index_vol": base, "dividend_yield": float(r["dividend_yield"]),
                "index_weight": float(r["index_weight"]), "can_buy": bool(r["can_buy"]), "held": float(held.get(t, 0.0)),
                "weight": float(weight.get(t, 0.0)) if t in held.index else 0.0,
            }
        )
    out = pd.DataFrame(rows).set_index("ticker")
    out.insert(out.columns.get_loc("active_vol") + 1, "chance", chance_ahead(out["net"], out["active_vol"], out.pop("vol"), out.pop("index_vol"), years))
    return out.sort_values(["net", "forecast"], ascending=False, kind="stable")


def top_list(
    ranking: pd.DataFrame, n: int = 10, max_per_sector: Optional[int] = None, max_per_market: Optional[int] = None, max_funds: Optional[int] = None,
    left_out: Optional[Dict[str, str]] = None,
) -> List[str]:
    """
    The first ``n`` tickers of :func:`pick_table` that can be bought, with at most ``max_per_sector`` of one sector,
    ``max_per_market`` of one market and ``max_funds`` funds. ``left_out`` is filled with the ones that a limit kept
    out, and which.
    """
    out: List[str] = []
    count: Dict[str, int] = {}
    for t, r in ranking.iterrows():
        if len(out) >= int(n):
            break
        groups = _groups_of(r, max_per_sector, max_per_market, max_funds)
        if not bool(r["can_buy"]):
            continue
        full = [g for g, limit in groups.items() if limit is not None and count.get(g, 0) >= int(limit)]
        if full:
            if left_out is not None:
                left_out[str(t)] = _why_full(full[-1], count)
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
    max_sector_weight: Optional[float] = 0.3,
    max_market_weight: Optional[float] = 0.7,
    step: int = 21,
    holding_days: float = 126.0,
    start: Any = None,
    max_volatility: float = 2.0,
    longer: int = 50,
    score: Optional[Callable[[pd.Series], pd.Series]] = None,
    plain: Sequence[str] = ("momentum", "beta"),
) -> Dict[str, Any]:
    """
    What the lists of the past have earned: one every ``step`` trading days, each held for ``holding_days``.

    Every list is made as today's is: the shares of all markets ranked by the forecast of that day after costs and the tax
    on dividends, within the limits for sectors, markets and volatility, in equal parts. It counts from the close of the next day,
    each share against the index of its own market in the same currency, so that neither the market nor the dollar
    decides the result. On any day the result is the average of the lists that are running, which uses every list and
    does not depend on the day an account happened to start. Funds are left out: their history is that of the sectors.

    Beside the list stand a longer one of ``longer`` names and the average share of the same markets: in years in
    which the largest companies lead, any list in equal parts falls behind an index. ``score`` changes the forecasts of
    each market before they are ranked, for tests against chance.

    ``plain`` names lists that need no model, made under the same limits: ``"momentum"``, the shares that rose most from
    twelve months to one month ago, and ``"beta"``, those that move most with their index. In a rising market either
    can look like skill, so the result of a model has to be read beside them.

    Returns ``daily`` (``gross``, ``net`` of costs, ``longer``, ``average`` and the plain lists after costs), ``lists``
    (day -> tickers), ``weights`` (day x share: what the average of the running lists holds, so that ``gross`` is the sum
    of weight times return against the index), ``dividend_tax`` (the part of the daily costs that is tax on dividends, more than
    the index fund pays), ``table`` (one row per list with its return over the holding period) and ``summary``. The means of
    the summary are those of ``daily``, for one holding period, and belong to its ``t_stat``; ``ahead``, ``worst`` and
    ``best`` count the lists whose holding period is over.
    """
    unknown = set(plain) - {"momentum", "beta"}
    if unknown:
        raise ValueError(f"plain may name 'momentum' and 'beta', not {sorted(unknown)}.")
    days = data.calendar()
    first = pd.Timestamp(start) if start is not None else days[min(504, len(days) // 2)]
    days = days[days >= first]
    spot = {str(c).upper(): float(data.fx[c].dropna().iloc[-1]) for c in data.fx.columns}
    active, trip, sector, market, calm, simple = {}, {}, {}, {}, {}, {}
    for m in data.markets:
        x = m.ret.sub(m.index_ret, axis=0).reindex(days)
        closed = x.isna().all(axis=1)
        x.loc[closed] = 0.0                             # a holiday of this market: its shares keep their part of the list
        active[m.key] = x
        swing = m.ret.rolling(252, min_periods=120).std().ffill(limit=5)
        inside = m.member.reindex_like(swing).fillna(False).astype(bool)
        calm[m.key] = swing.le(float(max_volatility) * swing.where(inside).median(axis=1), axis=0)
        simple[m.key] = {k: _plain_score(k, m.ret, m.index_ret) for k in plain}
        spread = m.half_spread.median() if m.half_spread is not None else pd.Series(dtype=float)
        for t in map(str, m.close.columns):
            half = float(spread.get(t, np.nan))
            row = {"is_fund": False, "currency": m.currency, "half_spread": half if np.isfinite(half) else 0.0005, "purchase_tax": data.taxes.rate(t, days[-1])}
            trip[t] = sum(_order_cost(fees, t, float(ticket), row, spot, buy, buy) for buy in (True, False)) / float(ticket)
            sector[t], market[t] = str(m.sectors.get(t, "")), m.key
    wide = pd.concat(active.values(), axis=1)
    wide = wide.loc[:, ~wide.columns.duplicated()]
    values = wide.to_numpy(dtype=float)
    column = {str(t): i for i, t in enumerate(wide.columns)}
    hold, n = int(holding_days), len(days)

    def pick(of: pd.DataFrame, size: int) -> List[str]:
        return top_list(of, size, _places(max_sector_weight, size), _places(max_market_weight, size) if len(data.markets) > 1 else None)

    lists: Dict[pd.Timestamp, List[str]] = {}
    running = {k: [np.zeros(n), np.zeros(n)] for k in ("gross", "longer", "average", *plain)}
    cost_sum, tax_sum = np.zeros(n), np.zeros(n)
    held = np.zeros_like(values)
    rows = []
    for d in days[:-2][:: int(step)]:
        parts: List[pd.Series] = []
        taxes: List[pd.Series] = []
        others: Dict[str, List[pd.Series]] = {k: [] for k in plain}
        tilt = dict(data.market_view(d)) if data.market_view is not None else {}
        for m in data.markets:
            f = market_forecast(m, d, "picks", tilt.get(m.key, 0.0))
            a = f["alpha"][f["member"].to_numpy(dtype=bool)]
            px = m.close.loc[:d].iloc[-5:].ffill().iloc[-1]
            taxes.append(dividend_costs(m, d, px, f["bench"], data.core_fund(m.key))[2] * hold / 252.0)
            quiet = calm[m.key].loc[:d].iloc[-1]
            a = a[[bool(quiet.get(t, False)) for t in a.index]]
            parts.append(a if score is None else score(a))
            for k in plain:
                x = simple[m.key][k].loc[:d].iloc[-1].reindex(a.index).astype(float).rename(k)
                others[k].append((x - x.mean()) / x.std() if int(x.notna().sum()) > 2 else x * np.nan)
        a = pd.concat(parts)
        a = a[~a.index.duplicated()]
        a = a[[SAME_ISSUER.get(str(t)) not in a.index for t in a.index]]
        if not len(a) or not float(a.abs().max()) > 0.0:
            continue                                    # no forecast yet
        drag = pd.concat(taxes)
        load = pd.Series(trip).reindex(a.index) + drag[~drag.index.duplicated()].reindex(a.index)
        table = pd.DataFrame({"net": a - load, "can_buy": True, "kind": "share"})
        table["sector"], table["market"] = [sector[t] for t in a.index], [market[t] for t in a.index]
        table = table.sort_values("net", ascending=False, kind="stable")
        best, more = pick(table, top), pick(table, longer)
        if not best:
            continue                                    # the limits allow no share at all
        begin = int(days.get_loc(d)) + 2                # bought at the close of the next day: earns from the day after
        end = min(begin + hold, n)
        path = {}
        for name, names in (("gross", best), ("longer", more)):
            path[name] = np.nan_to_num(_mean(values[begin:end][:, [column[t] for t in names]]))
        weight = pd.Series([market[t] for t in best]).value_counts(normalize=True)
        path["average"] = sum(
            float(w) * np.nan_to_num(_mean(values[begin:end][:, [column[t] for t in table.index[table["market"] == k]]])) for k, w in weight.items()
        )
        cost = float(load[best].mean())
        for k, x in others.items():
            z = pd.concat(x)
            order = table.assign(net=z[~z.index.duplicated()].reindex(table.index)).dropna(subset=["net"]).sort_values("net", ascending=False, kind="stable")
            names = pick(order, top)
            path[k] = np.nan_to_num(_mean(values[begin:end][:, [column[t] for t in names]])) - (float(load[names].mean()) / hold if names else 0.0)
        own = [column[t] for t in best]
        priced = np.isfinite(values[begin:end][:, own])
        held[begin:end, own] += priced / np.maximum(priced.sum(axis=1, keepdims=True), 1)
        for name, x in path.items():
            running[name][0][begin:end] += x
            running[name][1][begin:end] += 1.0
        cost_sum[begin:end] += cost / hold
        tax_sum[begin:end] += float(drag[~drag.index.duplicated()].reindex(best).mean()) / hold
        lists[d] = best
        done = begin + hold <= n
        rows.append({"date": d, **{k: float(x.sum()) if done else float("nan") for k, x in path.items()}, "cost": cost})
    if not lists:
        empty = pd.DataFrame(columns=["gross", "net", "longer", "average"])
        return {"daily": empty, "lists": {}, "weights": pd.DataFrame(), "dividend_tax": pd.Series(dtype=float), "table": pd.DataFrame(), "summary": {"years": 0.0}}
    count = running["gross"][1]
    on = count > 0
    daily = pd.DataFrame({k: v[0][on] / v[1][on] for k, v in running.items()}, index=days[on])
    daily.insert(1, "net", daily["gross"] - cost_sum[on] / count[on])
    weights = pd.DataFrame(held[on] / count[on][:, None], index=days[on], columns=wide.columns)
    weights = weights.loc[:, (weights != 0.0).any()]
    table = pd.DataFrame(rows).set_index("date")
    done = table.dropna()
    monthly = daily["net"].rolling(21).sum().iloc[20::21]
    se = float(monthly.std(ddof=1) / math.sqrt(len(monthly))) if len(monthly) > 5 else float("nan")
    te = float(daily["net"].rolling(5).sum().iloc[4:].std(ddof=1) * math.sqrt(252.0 / 5.0)) if len(daily) > 30 else float("nan")
    mean = float(daily["net"].mean() * 252.0)
    period = {k: float(daily[k].mean() * hold) for k in daily.columns}
    summary = {
        "start": daily.index[0], "end": daily.index[-1], "years": len(daily) / 252.0, "names": int(top), "longer_names": int(longer), "lists": len(lists),
        "finished": len(done), "tracking_error": te, "net_ann": mean, "t_stat": float(monthly.mean() / se) if np.isfinite(se) and se > 0.0 else float("nan"),
        **{k: period[k] for k in ("gross", "net", "longer", "average")}, "cost": period["gross"] - period["net"],
        "plain": {k: period[k] for k in plain}, "fixed_lists": [m.key for m in data.markets if m.fixed_members],
        "ahead": float((done["gross"] > done["cost"]).mean()) if len(done) else float("nan"),
        "worst": float((done["gross"] - done["cost"]).min()) if len(done) else float("nan"),
        "best": float((done["gross"] - done["cost"]).max()) if len(done) else float("nan"),
        "years_to_prove": float((2.0 * te / mean) ** 2) if mean > 0.0 and np.isfinite(te) else float("inf"),
    }
    tax = pd.Series(tax_sum[on] / count[on], index=days[on], name="dividend_tax")
    return {"daily": daily, "lists": lists, "weights": weights, "dividend_tax": tax, "table": table, "summary": summary}


def _plain_score(kind: str, ret: pd.DataFrame, index_ret: pd.Series) -> pd.DataFrame:
    """Day by share: the return from twelve months to one month ago, or the beta against the index over a year."""
    if kind == "momentum":
        path = np.log1p(ret.fillna(0.0)).cumsum()
        return (path.shift(21) - path.shift(252)).where(ret.notna().rolling(252, min_periods=1).sum() >= 200)
    x = index_ret.reindex(ret.index)

    def mean(v: Any) -> Any:
        return v.rolling(252, min_periods=120).mean()

    return (mean(ret.mul(x, axis=0)) - mean(ret).mul(mean(x), axis=0)).div(x.rolling(252, min_periods=120).var(ddof=0), axis=0)


def _mean(x: np.ndarray) -> np.ndarray:
    """Mean of each row over the columns with a number; NaN where there is none."""
    known = np.isfinite(x)
    n = known.sum(axis=1)
    return np.where(n > 0, np.where(known, x, 0.0).sum(axis=1) / np.maximum(n, 1), np.nan)
