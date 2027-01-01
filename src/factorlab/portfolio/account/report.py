"""
The daily page of a private account: what to buy and sell, what it costs, what is held and why, and whether to act.
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.portfolio.account.attribution import PARTS
from factorlab.portfolio.account.broker import BrokerFees
from factorlab.portfolio.account.inputs import AccountInputs
from factorlab.portfolio.account.optimizer import AccountPlan
from factorlab.portfolio.account.picks import chance_ahead
from factorlab.portfolio.account.sessions import limit_price

__all__ = ["order_sheet", "orders_markdown", "account_html", "to_json", "write_text_atomic"]

_SYMBOL = {"EUR": "€", "USD": "$", "GBP": "£", "CHF": "CHF "}
#: What the page calls the markets.
MARKET_NAMES: Mapping[str, str] = {"us": "US", "eurozone": "euro area"}
#: What the page calls the sectors.
SECTOR_NAMES: Mapping[str, str] = {
    "Tech": "Technology", "HealthCare": "Health care", "ConsDisc": "Consumer discretionary", "ConsStaples": "Consumer staples",
    "CommSvcs": "Communication", "RealEstate": "Real estate",
}


def write_text_atomic(path: Union[str, Path], text: str) -> Path:
    """Write a file so that a reader sees the old one or the new one, never half of it."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
        os.replace(temp, target)
    except BaseException:
        if os.path.exists(temp):
            os.unlink(temp)
        raise
    return target


def _dates(as_of: Mapping[str, str]) -> str:
    """``US and euro area 2026-12-23``, or each market with its own day."""
    days = {str(v) for v in as_of.values()}
    if len(days) == 1:
        return f"{' and '.join(MARKET_NAMES.get(k, k) for k in as_of)} of {days.pop()}"
    return ", ".join(f"{MARKET_NAMES.get(k, k)} of {v}" for k, v in as_of.items())


def _sym(currency: str) -> str:
    return _SYMBOL.get(str(currency).upper(), f"{currency} ")


def order_sheet(plan: AccountPlan, inputs: AccountInputs, limit_buffer: float = 0.01, ranking: Sequence[str] = ()) -> pd.DataFrame:
    """
    The orders of a plan with what the broker's order ticket asks for.

    One row per order, sales first: ``name, side, shares, currency, last_close, limit, value`` (in the account's
    currency), the parts of the cost, ``cost_pct``, ``position_after`` (weight), ``why``. ``ranking`` has the
    candidates of a list of top picks, best first.
    """
    picks = plan.summary.get("style") == "picks"
    ranks = {str(t): i for i, t in enumerate(ranking, start=1)}
    if plan.orders.empty:
        return pd.DataFrame(
            columns=["name", "market", "side", "shares", "currency", "last_close", "price_date", "limit", "value", "commission", "fx_cost",
                     "tax", "spread", "total", "cost_pct", "gains_tax", "position_after", "why"],
            index=pd.Index([], name="ticker"),
        )
    a = inputs.assets
    rows = []
    for ticker, o in plan.orders.iterrows():
        info = a.loc[ticker]
        ccy = str(info["currency"]).upper()
        rate = 1.0 if ccy == plan.summary["currency"] else float(inputs.spot[ccy])
        close = float(o["price"]) * rate
        buy = o["side"] == "BUY"
        after = float(plan.positions.at[ticker, "weight"]) if ticker in plan.positions.index else 0.0
        before = float(plan.positions.at[ticker, "weight_before"]) if ticker in plan.positions.index else 0.0
        months, forecast = plan.summary["holding_days"] / 21.0, float(info["alpha"]) * 100
        net = float(plan.positions.at[ticker, "net_alpha"]) * 100 if ticker in plan.positions.index else float("nan")
        broad = bool(info["is_fund"]) and str(info.get("rule", "")) == "all"
        if picks and broad:
            why = "index fund: its money goes into the picks"
        elif picks:
            why = f"number {ranks[str(ticker)]} of the ranking, " if str(ticker) in ranks else ""
            why += f"{_signed(forecast)} against its market in {months:.0f} months before costs"
            why += "" if buy else ("; smaller position" if after > 0 else "; a better pick takes its place")
        elif bool(info["is_fund"]) and not buy:
            why = "less of this fund: the money does more elsewhere" if after > 0 else "closed: the money does more elsewhere"
        elif broad:
            why = "core fund: the market itself"
        elif bool(info["is_fund"]):
            why = f"fund with a forecast of {forecast:+.1f}% against its market over {plan.summary['holding_days']:.0f} trading days"
        elif buy:
            why = (
                f"forecast {forecast:+.1f}% against its market over {plan.summary['holding_days']:.0f} trading days, "
                f"{net:+.1f}% after buying, selling and dividend tax"
            )
        else:
            why = f"forecast now {forecast:+.1f}%: " + ("smaller position" if after > 0 else "no longer worth its risk")
        rows.append(
            {
                "ticker": ticker, "name": str(info["name"]), "market": str(info["market"]), "side": o["side"],
                "shares": int(round(float(o["shares"]))), "currency": ccy, "last_close": close,
                "price_date": pd.Timestamp(info["price_date"]).strftime("%Y-%m-%d") if "price_date" in info.index and pd.notna(info["price_date"]) else "",
                "limit": limit_price(close, buy, limit_buffer, us="." not in str(ticker)), "value": float(o["value"]),
                "commission": float(o["commission"]), "fx_cost": float(o["fx_cost"]), "tax": float(o["tax"]),
                "spread": float(o["spread"]), "total": float(o["total"]), "cost_pct": float(o["total"]) / float(o["value"]) * 100.0,
                "gains_tax": float(o["gains_tax"]), "position_before": before, "position_after": after, "why": why,
            }
        )
    return pd.DataFrame(rows).set_index("ticker")


def _cell(value: Any) -> str:
    return str(value).replace("|", "/").replace("\n", " ")


def orders_markdown(
    sheet: pd.DataFrame, plan: AccountPlan, fees: BrokerFees, as_of: Mapping[str, str], blocking: Sequence[str] = (),
    warnings: Sequence[str] = (), spot: Optional[Mapping[str, float]] = None, limit_buffer: float = 0.01,
) -> str:
    """The order sheet as a page of Markdown: sales first, each with its costs."""
    s = plan.summary
    home = _sym(s["currency"])
    n_sell, n_buy = int((sheet["side"] == "SELL").sum()), int((sheet["side"] == "BUY").sum())
    lines = [f"# Orders for the account, prices {_dates(as_of)}", ""]
    if blocking:
        lines += ["## DO NOT TRADE ON THIS SHEET", "", *[f"- {_cell(b)}" for b in blocking], ""]
    lines += [
        "| | |", "|---|---:|",
        f"| Account value | {home}{s['account_value']:,.2f} |",
        f"| Cash before | {home}{s['cash_before']:,.2f} |",
        f"| Cash after (estimate) | {home}{s['cash_after']:,.2f} |",
        f"| Orders | {n_sell} sales, {n_buy} purchases |",
        f"| Cost of the orders | {home}{s['costs']:,.2f} ({s['costs'] / s['account_value'] * 100:.2f}% of the account) |",
        *([f"| Tax on realised gains (estimate) | {home}{s['gains_tax']:,.2f} |"] if s["gains_tax"] > 0 else []),
        f"| Price list | {_cell(fees.name)} |",
        *[
            f"| {'Change into' if v > 0 else 'Change back from'} {k} | {home}{abs(v):,.2f} |"
            for k, v in dict(s.get("exchanged") or {}).items() if abs(v) >= 0.5
        ],
        *[f"| Exchange rate used | 1 {s['currency']} = {float(v):.4f} {k} |" for k, v in dict(spot or {}).items()],
        "",
    ]
    if warnings:
        lines += ["## Please read", "", *[f"- {_cell(w)}" for w in warnings], ""]
    if sheet.empty:
        lines += ["## No orders today", "", "What the account holds is the best it can do after costs.", ""]
        return "\n".join(lines) + "\n"
    number = 1
    for side, title in (("SELL", "Sales (enter these first, they pay for the purchases)"), ("BUY", "Purchases")):
        part = sheet[sheet["side"] == side]
        if part.empty:
            continue
        lines += [
            f"## {title}", "",
            f"| # | Ticker | Name | Shares | Limit | Last close | of | Value ({home.strip()}) | Commission | Currency | Tax | Spread | Cost | Why |",
            "|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for t, r in part.iterrows():
            c = _sym(r["currency"])
            lines.append(
                f"| {number} | **{_cell(t)}** | {_cell(r['name'])} | {int(r['shares'])} | {c}{r['limit']:,.10g} | {c}{r['last_close']:,.2f} | {str(r['price_date'])[5:]} | "
                f"{r['value']:,.2f} | {r['commission']:.2f} | {r['fx_cost']:.2f} | {r['tax'] + r['gains_tax']:.2f} | {r['spread']:.2f} | "
                f"{r['cost_pct']:.2f}% | {_cell(r['why'])} |"
            )
            number += 1
        lines.append("")
    lines += [
        "## How to place them", "",
        f"1. Limit orders, valid for the day. The limits allow {limit_buffer * 100:.1f}% beyond the last close; if the price has moved "
        "further, leave the order out and run the script again the next evening.",
        "2. European shares and ETFs trade from 9:00 to 17:30 Italian time, US shares from 15:30 to 22:00. Avoid the first and the "
        "last minutes; an ETF on US shares has the smallest spread after 15:30.",
        "3. Compare commission and exchange rate with the preview of the bank's order ticket before the first order.",
        *(["4. Choose the share's own currency for the settlement of US orders, so that the dollars of a sale stay in the account."]
          if fees.multicurrency else []),
        f"{5 if fees.multicurrency else 4}. Afterwards write what was really bought and sold, and the cash, into the holdings file.",
        "",
    ]
    return "\n".join(lines) + "\n"


def _pct(x: Any, digits: int = 1, sign: bool = False) -> str:
    v = float(x)
    if not math.isfinite(v):
        return "n/a"
    v = round(v * 100.0, digits)
    return f"{v:+.{digits}f}%" if sign and v != 0.0 else f"{abs(v) if v == 0.0 else v:.{digits}f}%"


def _signed(percent: float) -> str:
    """One decimal with its sign, and no sign for zero."""
    return _pct(float(percent) / 100.0, 1, True)


def _short(name: Any) -> str:
    """Name of a fund without the words that every fund has."""
    return re.sub(r" UCITS ETF( (Acc|Dist|1C))?$", "", str(name))


def _sector(label: Any) -> str:
    """Name of a sector for the reader."""
    return SECTOR_NAMES.get(str(label), str(label))


def _switch_words(s: Mapping[str, Any]) -> str:
    """What the better pick has to do before it replaces another one; ends the sentence."""
    rule = s.get("switch")
    if not rule:
        return "is far enough ahead." if s.get("hurdle") is None else f"earns the cost of the switch {s['hurdle']:g} times."
    each = [f"{_pct(g['gain'])} for a {MARKET_NAMES.get(g['market'], g['market']).replace(' ', '-')} {g['kind']}" for g in rule["groups"]]
    return (
        f"is forecast to bring enough more over the {s['holding_days']:.0f} trading days: today {', '.join(each)}, on top of its dividend tax and of any tax on the gain of the one that is sold. That is worked out "
        f"from its costs, from how far the forecasts lie apart and from how long they last (half of one is gone after {rule['half_life']:.0f} trading days), "
        f"and plans with {rule['trust']:.0%} of what they promise."
    )


def _kept_words(s: Mapping[str, Any]) -> str:
    if not s.get("switch") and s.get("hurdle") is not None:
        return f"Exchanging them would not earn the cost of the switch {s.get('hurdle', 1.0):g} times."
    return "No pick on the list is far enough ahead of them to pay for an exchange."


def _checks_section(page: Any, status: Sequence[Tuple[str, str]]) -> None:
    if status:
        page.heading("Checks")
        page.status_list(status)


def _orders_section(page: Any, plan: AccountPlan, sheet: pd.DataFrame, home: str) -> None:
    page.heading("Orders")
    s = plan.summary
    if sheet.empty:
        page.paragraph("No orders today. What the account holds is the best it can do after costs.")
        return
    shown = sheet.assign(name=[_short(x) for x in sheet["name"]])
    shown["limit"] = [f"{_sym(c)}{float(x):,.10g}" for c, x in zip(shown["currency"], shown["limit"])]
    shown["last_close"] = [f"{_sym(c)}{float(x):,.2f} ({str(d)[5:]})" for c, x, d in zip(shown["currency"], shown["last_close"], shown["price_date"])]
    page.table(
        shown[["name", "side", "shares", "limit", "last_close", "value", "total", "why"]],
        formats={"shares": "{:,.0f}", "value": "{:,.2f}", "total": "{:,.2f}"},
        rename={
            "name": "Name", "side": "Side", "shares": "Shares", "limit": "Limit", "last_close": "Last close (day)", "value": f"Value ({home.strip()})",
            "total": f"Cost ({home.strip()})", "why": "Why",
        },
        index_label="Ticker",
        caption="Enter the sales first: they pay for the purchases.",
    )
    page.table(
        shown[["name", "commission", "fx_cost", "tax", "spread", "total", "cost_pct"]],
        formats={**{c: "{:.2f}" for c in ("commission", "fx_cost", "tax", "spread", "total")}, "cost_pct": "{:.2f}%"},
        rename={
            "name": "Name", "commission": "Commission", "fx_cost": "Currency", "tax": "Purchase tax", "spread": "Spread", "total": "Together",
            "cost_pct": "Of the order",
        },
        index_label="Ticker",
        caption=f"Costs in {home.strip()}.", collapsed="Show what each order costs",
    )
    if s["gains_tax"] > 0:
        page.paragraph(f"The sales realise gains: the bank withholds about {home}{s['gains_tax']:,.2f} of tax on them.", muted=True)


def _holdings_section(page: Any, plan: AccountPlan, inputs: AccountInputs, mix: Mapping[str, float], unresearched: Optional[pd.DataFrame], home: str) -> None:
    s = plan.summary
    picks = s.get("style") == "picks"
    page.heading("What the account holds afterwards")
    pos = plan.positions[plan.positions["shares"] > 0].copy()
    if len(pos):
        pos["name"] = [_short(x) for x in inputs.assets["name"].reindex(pos.index)]
        pos = pos.sort_values(["value"] if picks else ["is_fund", "value"], ascending=False)
        pos["what"] = np.where(pos["is_fund"], "fund", "share")
        pos.loc[~pos["tactical"].astype(bool), ["break_even", "net_alpha"]] = np.nan
        for c in ("weight", "alpha", "break_even", "net_alpha"):
            pos[c] = pos[c] * 100.0
        page.table(
            pos[["name", "what", "shares", "value", "weight", "alpha", "break_even", "net_alpha"]],
            formats={"shares": "{:,.0f}", "value": "{:,.0f}", "weight": "{:.1f}%", "alpha": "{:+.2f}%", "break_even": "{:.2f}%", "net_alpha": "{:+.2f}%"},
            rename={
                "name": "Name", "what": "Kind", "shares": "Shares", "value": f"Value ({home.strip()})", "weight": "Weight",
                "alpha": "Forecast", "break_even": "Needs", "net_alpha": "Net",
            },
            index_label="Ticker",
            caption=(
                f"Forecast: expected return above its market over {s['holding_days']:.0f} trading days. Needs: what the share must beat its "
                "market by to pay for the orders of today, its later sale and the dividend tax. Net: the difference."
                + (
                    " A new account buys the best picks even when their forecasts do not cover the costs, because its money is meant for picks. Later a pick is "
                    f"exchanged only when the better one {_switch_words(s)}"
                    if picks else
                    f" An order is placed only when it earns its own costs {s['hurdle']:g} times: forecasts change, and an account that trades at "
                    "the first small gain pays the next fee before it has earned the last."
                    if s.get("hurdle", 1.0) > 1.0 else ""
                )
            ),
        )
    split = inputs.risk.split(pos["value"] / s["capital"]) if len(pos) else {}
    weights = pos.groupby(inputs.assets["market"].reindex(pos.index))["value"].sum() / s["account_value"] if len(pos) else pd.Series(dtype=float)
    total_mix = float(sum(mix.values())) or 1.0
    rows = []
    for key in mix:
        rows.append({"market": MARKET_NAMES.get(key, key), "weight": float(weights.get(key, 0.0)) * 100, "mix": float(mix[key]) / total_mix * 100})
    if rows:
        page.table(
            pd.DataFrame(rows).set_index("market"), formats={"weight": "{:.1f}%", "mix": "{:.1f}%"},
            rename={"weight": "Account", "mix": "Index mix"}, index_label="Market",
            caption="Where the money is, by market of the shares held (also through funds). Funds on US shares carry the dollar like the shares do.",
        )
    if split:
        names = {k: ("own risk of shares and funds" if k == "own" else ("dollar" if k == "FX:USD" else f"{MARKET_NAMES.get(k, k)} market")) for k in split}
        page.paragraph("Where the risk comes from: " + ", ".join(f"{names[k]} {_pct(v, 0)}" for k, v in split.items()) + ".", muted=True)
    if unresearched is not None and len(unresearched):
        page.heading("Held but not researched", level=3)
        page.paragraph("These holdings are outside the researched shares and funds. They are left alone and not counted in the plan.")
        page.table(unresearched)


def _ideas_section(page: Any, s: Mapping[str, Any], ideas: pd.DataFrame, my_ideas: Sequence[str], home: str, own: Optional[pd.DataFrame] = None) -> None:
    picks = s.get("style") == "picks"
    page.heading("The whole ranking" if picks else "Investment ideas after all costs")
    page.paragraph(
        f"Every researched share{' and fund' if picks else ''} for an order of about {home}{float(ideas['value'].median()) if len(ideas) else 0:,.0f}, held for "
        f"{s['holding_days']:.0f} trading days. An idea of your own pays when you expect more than the column 'Needs' above the "
        "market of the share.",
    )

    def table_of(ranking: pd.DataFrame) -> pd.DataFrame:
        show = ranking[["name", "sector", "price", "currency", "forecast", "cost", "dividend_tax", "break_even", "net", "chance", "held"]].copy()
        show["sector"] = [_sector(k) if k == k else "" for k in show["sector"]]
        for c in ("forecast", "cost", "dividend_tax", "break_even", "net", "chance"):
            show[c] = show[c] * 100.0
        return show

    show, priced = table_of(ideas), ideas if own is None else own
    fmt = {
        "price": "{:,.2f}", "forecast": "{:+.2f}%", "cost": "{:.2f}%", "dividend_tax": "{:+.2f}%", "break_even": "{:.2f}%", "net": "{:+.2f}%",
        "chance": "{:.0f}%", "held": "{:,.0f}",
    }
    names = {
        "name": "Name", "sector": "Sector", "price": "Price", "currency": "Quoted in", "forecast": "Forecast", "cost": "Buy and sell",
        "dividend_tax": "Dividend tax", "break_even": "Needs", "net": "Net", "chance": "Chance", "held": "Held",
    }
    mine = [t for t in my_ideas if t in show.index]
    if mine:
        table = table_of(priced.loc[mine])
        table.insert(0, "place", [int(priced.index.get_loc(t)) + 1 for t in mine])
        page.table(table, formats={**fmt, "place": "{:.0f}"}, rename={**names, "place": "Place"}, caption=f"Your ideas for an order of about {home}{float(priced['value'].median()):,.0f}, with their place among {len(priced)}")
    absent = [t for t in my_ideas if t not in show.index]
    if absent:
        page.paragraph(f"Not among the researched shares: {', '.join(absent)}.", muted=True)
    page.table(show.head(30 if picks else 15), formats=fmt, rename=names, index_label="Ticker", caption="Best after costs", collapsed="Show the first thirty" if picks else None)
    page.table(show.tail(10).iloc[::-1], formats=fmt, rename=names, index_label="Ticker", caption="Worst after costs", collapsed="Show the ten worst")


def _picks_section(
    page: Any, plan: AccountPlan, ideas: pd.DataFrame, listed: Sequence[str], why: Optional[pd.Series], views: Optional[pd.DataFrame], cash_rate: float
) -> None:
    """The list that opens the page: each pick, what it should earn and where that comes from."""
    s = plan.summary
    years, months = s["holding_days"] / 252.0, s["holding_days"] / 21.0
    base = (float(cash_rate) + float(s.get("equity_premium", 0.045))) * years
    top = ideas.loc[list(listed)].copy()
    page.heading("Top picks")
    if top.empty:
        page.paragraph("No share or fund can be ranked today.")
        return
    past = {}
    if views is not None and len(views) and "Market" in views.columns:
        past = {(str(m), str(sec)): float(v) for sec, m, v in zip(views.index, views["Market"], views["past"])}

    def reason(t: str) -> str:
        r = top.loc[t]
        led = past.get((MARKET_NAMES.get(str(r["market"]), str(r["market"])), str(r["sector"])), float("nan"))
        if r["kind"] == "ETF" and np.isfinite(led):
            return f"its sector {'led' if led > 0 else 'trailed'} the market by {_pct(abs(led), 0)} over the past year, without the last month"
        if r["kind"] == "ETF":
            return "the forecasts of the shares inside"
        return str(why.get(t, "")) if why is not None else ""

    top["place"] = [int(ideas.index.get_loc(t)) + 1 for t in top.index]
    top["expected"] = base + top["net"]
    top["market_all"] = base + top["market_part"]
    top["costs"] = -(top["cost"] + top["dividend_tax"])
    top["why"] = [reason(str(t)) for t in top.index]
    top["name"] = [_short(x) for x in top["name"]]
    top["where"] = [
        ", ".join(x for x in (MARKET_NAMES.get(m, m), _sector(sec), "ETF" if k == "ETF" else "") if x)
        for k, m, sec in zip(top["kind"], top["market"], top["sector"].fillna("").astype(str))
    ]
    for c in ("expected", "market_all", "sector_part", "own_part", "costs", "net", "chance", "weight"):
        top[c] = top[c] * 100.0
    page.table(
        top[["place", "name", "where", "net", "chance", "expected", "weight"]],
        formats={"place": "{:.0f}", "expected": _signed, "net": _signed, "chance": "{:.0f}%", "weight": "{:.0f}%"},
        rename={
            "place": "Place", "name": "Name", "where": "Market and sector", "net": "Above index fund", "chance": "Chance",
            "expected": "Total return", "weight": "In the account",
        },
        index_label="Ticker",
        caption=(
            f"Expected over {months:.0f} months, best first. Above index fund: against the fund of its own market, after buying, selling and the tax on dividends. "
            "Chance: how likely it ends above that fund. A share that swings more than its index ends below it more often than above, even when the forecast is right. "
            f"The place counts everything that was ranked. Total return adds what the whole market should earn, cash at {float(cash_rate) * 100:.1f}% and "
            f"{float(s.get('equity_premium', 0.045)) * 100:.1f}% a year for owning shares; the 26% tax on a gain, which an index fund pays too, is not taken off."
        ),
    )
    paid = int((top["net"] > 0.0).sum())
    spread = float(s["te_after"]) * math.sqrt(years)
    u = s["utility"]
    gain = float(u["alpha"] + u["dividend_tax"] + u["costs_now"] + u["costs_later"])
    middle = math.log1p(gain) - 0.5 * (float(s["vol_after"]) ** 2 - float(s["vol_reference"]) ** 2) * years
    low, high = math.expm1(middle - spread), math.expm1(middle + spread)
    text = (
        f"{paid} of the {len(top)} should beat the index fund of their market after costs" + ("; the others fill the list. " if paid < len(top) else ". ")
        + f"The account of the picks should end {_pct(gain, 1, True)} against the index funds in {months:.0f} months, and anything between {_pct(low, 0, True)} and "
        f"{_pct(high, 0, True)} is a normal result. "
    )
    market_risk = float(s.get("vol_reference", 0.0))
    if spread > 0.0 and market_risk > 0.0:
        share = (gain / years / float(s["te_after"]) ** 2) / (float(s.get("equity_premium", 0.045)) / market_risk**2)
        text += "The usual rule for mixing picks with an index fund (Treynor and Black) would " + (
            f"put {_pct(min(share, 1.0), 0)} of the money in the picks for these numbers." if share >= 0.005 else "put no money in the picks for these numbers."
        )
    page.paragraph(text)
    page.table(
        top[["name", "market_all", "sector_part", "own_part", "costs", "expected", "why"]],
        formats={c: _signed for c in ("market_all", "sector_part", "own_part", "costs", "expected")},
        rename={
            "name": "Name", "market_all": "Market", "sector_part": "Sector", "own_part": "Own signals", "costs": "Costs and tax", "expected": "Total",
            "why": "What speaks for it",
        },
        index_label="Ticker",
        caption="Where each expected return comes from: from the top down (market, sector) and from the bottom up (the signals of the share itself).",
    )
    unbought = [t for t in top.index if not float(plan.shares.get(t, 0.0)) > 0.0]
    if unbought and s.get("n_picks", 0):
        page.paragraph(
            f"On the list but not bought: {', '.join(unbought)}. The other picks already fill {_pct(s['pick_share'], 0)} of the account, or the limit for a sector or "
            "market leaves too little room for an order that is worth its fee.", muted=True,
        )
    left = dict(s.get("left_out") or {})
    if left:
        shown = [f"{t} ({v})" for t, v in list(left.items())[:12]]
        page.paragraph("Ranked higher, but not on the list: " + "; ".join(shown) + ("." if len(left) <= 12 else f"; and {len(left) - 12} more."), muted=True)
    old = [str(t) for t, n in plan.shares.items() if n > 0 and t not in set(listed) and t in ideas.index]
    if old:
        page.paragraph(
            f"In the account but not on today's list: {', '.join(old)}. {_kept_words(s)}", muted=True,
        )


def _macro_section(page: Any, macro: Mapping[str, Any]) -> None:
    page.heading("What rates, oil and the dollar did to these holdings", level=3)
    page.paragraph(str(macro.get("text", "")))
    table = macro.get("table")
    if isinstance(table, pd.DataFrame) and len(table):
        page.table(
            table,
            formats={"effect": "{:+.2f}%", "error": "{:.2f}%", "expected": "{:+.2f}%", "held": "{:.0f} in 100"},
            rename={
                "move": "A month's usual move", "effect": "The holdings did", "error": "Give or take", "expected": "Expect",
                "reading": "Lean", "held": "Direction held",
            },
            index_label="When this rises",
            caption=str(macro.get("caption", "")),
        )


def _views_section(page: Any, inputs: AccountInputs, plan: AccountPlan, views: Optional[pd.DataFrame]) -> None:
    """Top-down: what is expected of each sector, and how much of the account is in it."""
    page.heading("Sectors, from the top down")
    groups = dict(plan.summary.get("groups") or {})
    if views is not None and len(views):
        table = views.copy()
        for c in ("past", "view"):
            table[c] = table[c] * 100.0
        first = [c for c in ("Market",) if c in table.columns]
        table = table[table["past"].notna()].sort_values([*first, "view"], ascending=[*(False for _ in first), False])
        table.index = [_sector(k) for k in table.index]
        page.table(
            table[[*first, "past", "view"]], formats={"past": "{:+.1f}%", "view": "{:+.2f}%"},
            rename={"past": "Past year against its market", "view": f"View for {plan.summary['holding_days'] / 21.0:.0f} months"}, index_label="Sector",
            caption=(
                "The past year leaves out the last month, in which prices often turn back. Slightly favoured (above zero) or disfavoured sectors: those that led over the past 6 to 12 months tend to lead a little longer. The view is "
                "small because this has not been statistically significant since 2000. It only adds to a pick what the signals of the single shares do not say already."
            ),
        )
    held = plan.positions["value"] / float(plan.summary["capital"])
    share = inputs.sectors.reindex(held.index).fillna(0.0).mul(held, axis=0).sum()
    rows = [
        {"sector": _sector(k), "share": float(v) * 100.0, "limit": float(groups.get(k, {}).get("limit", float("nan"))) * 100.0}
        for k, v in share.sort_values(ascending=False).items() if v > 0.0005
    ]
    if rows:
        page.table(
            pd.DataFrame(rows).set_index("sector"), formats={"share": "{:.1f}%", "limit": "{:.0f}%"},
            rename={"share": "In the account", "limit": "Limit"}, index_label="Sector", caption="Weight of each sector in the account, also through ETFs.",
        )


def _trials_section(page: Any, trials: Mapping[str, Any]) -> None:
    page.heading("Signals on trial, on paper only")
    page.paragraph(
        "These signals were chosen because they did well in the past, so only months that nobody had seen can show whether they work. They are "
        "followed here by a rule fixed beforehand and change no pick, no order and no forecast. The ranking holds every candidate, the good ones "
        "long and the bad ones short; it is a measure, not something to buy. The best fifth is what a large buyer would have had, at 0.15% to "
        "0.40% an order: a broker's fee for each of its several hundred orders a year is not in it."
    )
    page.table(trials["table"])
    page.paragraph(
        "Evidence is what 1 euro would have become that was staked, day after day and at fair odds, on the ranking being better than nothing (or weaker "
        "than in the past). It starts at 1 and is no probability: of five signals without any value one may reach 5, of twenty one may reach 20. "
        "\"None yet\" says nothing for or against a signal."
    )
    for text in trials.get("lists", ()):
        page.paragraph(str(text))
    if trials.get("problems"):
        page.status_list([("info", str(text)) for text in trials["problems"]])


def fixed_lists_text(markets: Sequence[str]) -> str:
    """What is wrong with the past of a market whose members are the list of today, as the start of a sentence."""
    if not len(markets):
        return ""
    names = " and ".join(MARKET_NAMES.get(str(m), str(m)) for m in markets).replace("euro area", "euro-area")
    return f"The {names} shares are the index members of today, a list that already knows who did well"


def _sources_section(page: Any, sources: Sequence[Mapping[str, Any]]) -> None:
    """Where the results come from: one table for all records, a line of text for each, the figure and the details."""
    page.heading("Where the result comes from")
    page.paragraph(
        "Each result is the difference to the index funds, divided so that the parts add up to it. Only the choice of the shares needs a "
        "forecast for each company: markets, industries and styles can be bought with a few funds."
    )
    told = [x for x in sources if x["summary"].get("parts")]
    columns: Dict[str, pd.Series] = {}
    names: Dict[str, str] = {}
    periods = []
    for i, x in enumerate(told):
        s = x["summary"]
        rows = {str(r["part"]): r for r in s["parts"]}
        value = "a_year" if s["annual"] else "total"
        columns[f"value{i}"] = pd.Series({k: _number(r[value]) * 100.0 for k, r in rows.items()}, dtype=float)
        columns[f"t{i}"] = pd.Series({k: _number(r["t_stat"]) for k, r in rows.items()}, dtype=float)
        names[f"value{i}"], names[f"t{i}"] = f"{x['name']}, %" + (" a year" if s["annual"] else ""), "t"
        periods.append(f"{x['name']}: {pd.Timestamp(s['start']).date()} to {pd.Timestamp(s['end']).date()}, " + ("figures a year" if s["annual"] else "figures in total"))
    order = [k for k in (*PARTS, "difference") if any(k in c.index for c in columns.values())]
    table = pd.DataFrame(columns).reindex(order)
    table.index = pd.Index([PARTS[k][0] if k in PARTS else "Difference" for k in order], name="Part")
    if told:
        page.table(
            table, formats={c: "{:+.2f}" if c.startswith("value") else "{:+.1f}" for c in table.columns}, rename=names,
            caption="; ".join(periods) + ". t: the part against its own ups and downs; between -2 and 2 it cannot be told from luck. Costs and taxes have none, and it is left out below 60 days.",
        )
    for x in sources:
        page.paragraph(str(x["text"]))
    for x in sources:
        if x.get("figure") is not None:
            page.figure(*x["figure"])
    if not told:
        return
    meaning = pd.DataFrame({"What it stands for": [PARTS[k][1] for k in order if k in PARTS]}, index=pd.Index([PARTS[k][0] for k in order if k in PARTS], name="Part"))
    page.table(meaning, collapsed="What the parts mean")
    for x in told:
        annual = bool(x["summary"]["annual"])
        factors = x.get("factors")
        if isinstance(factors, pd.DataFrame) and len(factors):
            show = factors.head(12)
            show = pd.DataFrame(
                {"Kind": [str(g).capitalize() for g, _ in show.index], "value": show["a_year" if annual else "total"].to_numpy() * 100.0, "t": show["t_stat"].to_numpy()},
                index=pd.Index([SECTOR_NAMES.get(str(f), str(f).replace("_", " ")) for _, f in show.index], name="Factor"),
            )
            page.table(
                show, formats={"value": "{:+.2f}", "t": "{:+.1f}"}, rename={"value": "%" + (" a year" if annual else "")},
                caption="The industries, countries and styles that brought or cost the most, each after what the groups before it explain.",
                collapsed=f"{x['name']}: the largest industries, countries and styles",
            )
        shares = x.get("shares")
        if isinstance(shares, pd.DataFrame) and len(shares):
            page.table(
                shares.assign(total=shares["total"] * 100.0, weight=shares["weight"] * 100.0), formats={"total": "{:+.2f}", "days": "{:,.0f}", "weight": "{:.1f}"},
                rename={"total": "Own return since the start, % of the account", "days": "Days held", "weight": "Average weight, %"}, index_label="Ticker", max_rows=30,
                caption="What each share brought after market, industry, country and style, on its weight above the index. A single share proves nothing.",
                collapsed=f"{x['name']}: the shares one by one",
            )


def _number(x: Any) -> float:
    """A number read from JSON, where what is missing is null."""
    return float("nan") if x is None else float(x)


def _record_text(record: Mapping[str, Any], months: float) -> str:
    """What the lists of the past have earned, in words."""
    s = record.get("summary") or {}
    if not s or not float(s.get("years", 0.0)) > 0.0 or not int(s.get("finished", 0)):
        return "There is no record of earlier lists yet."
    net, t = s["gross"] - s["cost"], float(s["t_stat"])
    out = (
        f"Since {pd.Timestamp(s['start']).date()} a new list of {s['names']} shares every month, each held for {months:.0f} months in equal "
        f"parts, earned {_pct(s['gross'], 1, True)} per {months:.0f} months against the indices of its markets before costs and {_pct(net, 1, True)} after them. "
        f"{s['ahead'] * 100:.0f}% of the {s['finished']} finished lists were ahead after costs; the worst ended at {_pct(s['worst'], 0, True)}, the best at "
        f"{_pct(s['best'], 0, True)}. Lists of {s['longer_names']} shares earned {_pct(s['longer'], 1, True)} before costs, the average share of the same markets "
        f"{_pct(s['average'], 1, True)}. "
    )
    if np.isfinite(t):
        out += f"The t statistic after costs is {t:+.1f}: " + (
            "above 2, which chance alone seldom gives" if t >= 2.0 else "below -2, so the lists have done worse than chance explains" if t <= -2.0 else
            "between -2 and 2 it cannot be told from luck"
        )
        if 0.0 < t < 2.0 and np.isfinite(s.get("years_to_prove", np.inf)):
            out += f", and with an advantage of this size it would take about {max(s['years_to_prove'], 1.0):,.0f} years to tell"
        out += ". "
    plain = dict(s.get("plain") or {})
    if set(plain) == {"momentum", "beta"} and all(np.isfinite(float(v)) for v in plain.values()):
        out += (
            f"Two lists that need no model, made under the same limits, earned after costs: the shares that rose most over the past year {_pct(plain['momentum'], 1, True)}, "
            f"those that move most with their index {_pct(plain['beta'], 1, True)}. "
            + ("The models did better than both. " if net > max(plain.values()) else "The models still have to show that they are better than such a simple rule. ")
        )
    known = fixed_lists_text(s.get("fixed_lists") or ())
    out += f"{known}, so the true record is lower. " if known else ""
    us = record.get("us")
    if us and int(us.get("finished", 0)):
        out += (
            f"For US shares the members of each past day are known: lists of them alone earned {_pct(us['gross'], 1, True)} before and "
            f"{_pct(us['gross'] - us['cost'], 1, True)} after costs (t statistic {us['t_stat']:+.1f})"
        )
        plain = dict(us.get("plain") or {})
        if set(plain) == {"momentum", "beta"} and all(np.isfinite(float(v)) for v in plain.values()):
            out += f", the two simple lists {_pct(plain['momentum'], 1, True)} and {_pct(plain['beta'], 1, True)}"
        out += "."
    return out.strip()


def account_html(
    plan: AccountPlan,
    inputs: AccountInputs,
    sheet: pd.DataFrame,
    ideas: pd.DataFrame,
    fees: BrokerFees,
    as_of: Mapping[str, str],
    mix: Mapping[str, float],
    status: Sequence[Tuple[str, str]] = (),
    evidence: Optional[pd.DataFrame] = None,
    alternatives: Optional[pd.DataFrame] = None,
    simulation: Optional[Mapping[str, Any]] = None,
    unresearched: Optional[pd.DataFrame] = None,
    my_ideas: Sequence[str] = (),
    paper: Optional[Mapping[str, Any]] = None,
    figures: Sequence[Tuple[Any, str]] = (),
    title: str = "Daily account report",
    listed: Sequence[str] = (),
    why: Optional[pd.Series] = None,
    record: Optional[Mapping[str, Any]] = None,
    views: Optional[pd.DataFrame] = None,
    cash_rate: float = 0.02,
    own: Optional[pd.DataFrame] = None,
    sources: Sequence[Mapping[str, Any]] = (),
    trials: Optional[Mapping[str, Any]] = None,
    macro: Optional[Mapping[str, Any]] = None,
) -> str:
    """
    The report as one self-contained HTML page.

    For an account of top picks (``plan.summary["style"] == "picks"``) the page opens with the list: ``listed`` are
    its tickers, ``why`` the words for each, ``record`` what the list earned in the past
    (:func:`~factorlab.portfolio.account.picks.picks_record`) and ``views`` the forecasts for whole sectors. ``own`` is
    the ranking for another order size, in which ``my_ideas`` are priced. ``sources`` divides results into their parts:
    one mapping per record with ``name``, ``summary`` and ``text``
    (:meth:`~factorlab.portfolio.account.attribution.AccountAttribution.summary`, ``describe``) and, if there are any,
    ``factors``, ``shares`` and ``figure`` (a figure and its caption).
    ``trials`` are signals that are followed on paper only (:meth:`~factorlab.research.signal_trial.SignalTrial.report`).
    ``macro`` is what rates, oil and the currencies did to the holdings (:func:`~factorlab.portfolio.account.macro.macro_block`).
    """
    from factorlab.visualization.report import HtmlReport

    s = plan.summary
    picks = s.get("style") == "picks"
    home = _sym(s["currency"])
    u = s["utility"]
    months = s["holding_days"] / 21.0
    page = HtmlReport(
        title=title,
        subtitle=f"Prices {_dates(as_of)}. {fees.name}. Long only, whole shares.",
        footer=f"Fees: {fees.source}, {fees.as_of}. A model's output, not investment advice.",
    )
    gain = u["alpha"] + u["dividend_tax"] + u["costs_now"] + u["costs_later"]
    figures_of_account = [
        ("Account", f"{home}{s['account_value']:,.0f}", f"cash after the orders {home}{s['cash_after']:,.0f}"),
        ("Orders", f"{int((sheet['side'] == 'SELL').sum())} sell, {int((sheet['side'] == 'BUY').sum())} buy", f"cost {home}{s['costs']:,.2f}"),
    ]
    if picks:
        chance = float(chance_ahead(gain, s["te_after"], s["vol_after"], s["vol_reference"], s["holding_days"] / 252.0))
        figures_of_account += [
            ("In the picks", _pct(s["pick_share"], 0), f"{s['n_picks']} positions, {s['n_stocks']} of them single shares"),
            (
                f"Against index funds, {months:.0f} months", _pct(gain, 1, True),
                f"forecast {_pct(u['alpha'], 1, True)}, costs and tax {_pct(gain - u['alpha'], 1, True)}; chance to beat them {_pct(chance, 0)}",
            ),
            ("Volatility", _pct(s["vol_after"]), f"index mix {_pct(s['vol_reference'])}; distance from it {_pct(s['te_after'])}"),
        ]
    else:
        figures_of_account += [
            ("In index funds", _pct(s["fund_share"], 0), f"single shares {_pct(s['stock_share'], 0)} ({s['n_stocks']})"),
            ("Distance from the index mix", _pct(s["te_after"]), f"tracking error a year; before {_pct(s['te_before'])}"),
            ("Volatility", _pct(s["vol_after"]), f"index mix {_pct(s['vol_reference'])}"),
            (f"Expected gain over the mix, {months:.0f} months", _pct(gain, 2, True), f"forecast {_pct(u['alpha'], 2, True)}, costs and dividend tax {_pct(gain - u['alpha'], 2, True)}"),
        ]
    page.key_figures(figures_of_account)
    if picks:
        stop = [(k, text) for k, text in status if k == "warning"]
        if stop:
            page.status_list(stop)
        _picks_section(page, plan, ideas, listed, why, views, cash_rate)
        if record is not None:
            page.heading("What such lists earned in the past", level=3)
            page.paragraph(_record_text(record, months))
        _orders_section(page, plan, sheet, home)
        _checks_section(page, [(k, text) for k, text in status if k != "warning"])
    else:
        _checks_section(page, status)
        _orders_section(page, plan, sheet, home)
    _holdings_section(page, plan, inputs, mix, unresearched, home)
    if macro:
        _macro_section(page, macro)
    if picks:
        _views_section(page, inputs, plan, views)
    _ideas_section(page, s, ideas, my_ideas, home, own)

    if alternatives is not None and len(alternatives):
        page.heading("The same money in index funds" if picks else "What the fees decide")
        page.table(
            alternatives,
            caption=(
                "The account of the picks beside the same money in index funds and beside other price lists. Tracking error: how far the account can stray "
                "from the index mix in a year, up or down."
                if picks else
                "The same forecasts and the same account under other price lists or with more in single shares. The orders above are the best "
                "after a charge for the distance from the index mix, so a row with a higher gain may only carry more risk."
            ),
        )
    if evidence is not None and len(evidence):
        page.heading("How much the forecasts can be trusted")
        page.table(evidence)
    if trials:
        _trials_section(page, trials)
    if sources:
        _sources_section(page, sources)
    if simulation:
        page.heading("The same rules in the past")
        page.paragraph(str(simulation.get("text", "")))
        if isinstance(simulation.get("table"), pd.DataFrame):
            page.table(simulation["table"])
    if paper:
        page.heading("Paper account")
        page.paragraph(str(paper.get("text", "")))
        if isinstance(paper.get("table"), pd.DataFrame):
            page.table(paper["table"])
    for fig, caption in figures:
        page.figure(fig, caption=caption)
    return page.to_html()


def to_json(data: Any) -> str:
    """JSON with plain numbers; what JSON has no word for (nan, infinity) becomes null."""

    def clean(x: Any) -> Any:
        if isinstance(x, Mapping):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple, set)):
            return [clean(v) for v in x]
        if isinstance(x, (bool, np.bool_)):
            return bool(x)
        if isinstance(x, (int, np.integer)):
            return int(x)
        if isinstance(x, (float, np.floating)):
            return round(float(x), 8) if math.isfinite(float(x)) else None
        if isinstance(x, pd.Timestamp):
            return x.strftime("%Y-%m-%d")
        if isinstance(x, pd.DataFrame):
            return [clean({"ticker": i, **r}) for i, r in x.to_dict(orient="index").items()]
        if isinstance(x, pd.Series):
            return clean(x.to_dict())
        if x is None or isinstance(x, str):
            return x
        return str(x)

    return json.dumps(clean(data), indent=2, allow_nan=False)
