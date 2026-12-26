"""
The daily page of a private account: what to buy and sell, what it costs, what is held and why, and whether to act.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.portfolio.account.broker import BrokerFees
from factorlab.portfolio.account.inputs import AccountInputs
from factorlab.portfolio.account.optimizer import AccountPlan
from factorlab.portfolio.account.sessions import limit_price

__all__ = ["order_sheet", "orders_markdown", "account_html", "to_json", "write_text_atomic"]

_SYMBOL = {"EUR": "€", "USD": "$", "GBP": "£", "CHF": "CHF "}
#: What the page calls the markets.
MARKET_NAMES: Mapping[str, str] = {"us": "US", "eurozone": "euro area"}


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
            why = f"number {ranks[str(ticker)]} of the ranking: " if str(ticker) in ranks else ""
            why += f"expected to beat its market by {forecast:+.1f}% in {months:.0f} months"
            why += f", {net:+.1f}% after all costs" if buy else (", smaller position" if after > 0 else ", a better pick takes its place")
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
    return f"{v * 100:{'+' if sign else ''}.{digits}f}%"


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
    shown = sheet.copy()
    shown["limit"] = [f"{_sym(c)}{float(x):,.10g}" for c, x in zip(shown["currency"], shown["limit"])]
    shown["last_close"] = [f"{_sym(c)}{float(x):,.2f} ({str(d)[5:]})" for c, x, d in zip(shown["currency"], shown["last_close"], shown["price_date"])]
    page.table(
        shown[["name", "side", "shares", "limit", "last_close", "value", "total", "cost_pct", "why"]],
        formats={"shares": "{:,.0f}", "value": "{:,.2f}", "total": "{:,.2f}", "cost_pct": "{:.2f}%"},
        rename={
            "name": "Name", "side": "Side", "shares": "Shares", "limit": "Limit", "last_close": "Last close (day)", "value": f"Value ({home.strip()})",
            "total": f"Cost ({home.strip()})", "cost_pct": "Cost", "why": "Why",
        },
        caption="Enter the sales first: they pay for the purchases.",
    )
    page.table(
        sheet[["name", "commission", "fx_cost", "tax", "spread", "total"]],
        formats={c: "{:.2f}" for c in ("commission", "fx_cost", "tax", "spread", "total")},
        rename={"name": "Name", "commission": "Commission", "fx_cost": "Currency", "tax": "Purchase tax", "spread": "Spread", "total": "Together"},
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
        pos["name"] = inputs.assets["name"].reindex(pos.index)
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
            caption=(
                f"Forecast: expected return above its market over {s['holding_days']:.0f} trading days. Needs: what the share must beat its "
                "market by to pay for the orders of today, its later sale and the dividend tax. Net: the difference."
                + (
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


def _ideas_section(page: Any, s: Mapping[str, Any], ideas: pd.DataFrame, my_ideas: Sequence[str], home: str) -> None:
    picks = s.get("style") == "picks"
    page.heading("The whole ranking" if picks else "Investment ideas after all costs")
    page.paragraph(
        f"Every researched share{' and fund' if picks else ''} for an order of about {home}{float(ideas['value'].median()) if len(ideas) else 0:,.0f}, held for "
        f"{s['holding_days']:.0f} trading days. An idea of your own pays when you expect more than the column 'Needs' above the "
        "market of the share.",
    )
    show = ideas[["name", "sector", "price", "currency", "forecast", "cost", "dividend_tax", "break_even", "net", "chance", "held"]].copy()
    for c in ("forecast", "cost", "dividend_tax", "break_even", "net", "chance"):
        show[c] = show[c] * 100.0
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
        table = show.loc[mine]
        table.insert(0, "place", [int(ideas.index.get_loc(t)) + 1 for t in mine])
        page.table(table, formats={**fmt, "place": "{:.0f}"}, rename={**names, "place": "Place"}, caption=f"Your ideas, with their place among {len(ideas)}")
    absent = [t for t in my_ideas if t not in show.index]
    if absent:
        page.paragraph(f"Not among the researched shares: {', '.join(absent)}.", muted=True)
    page.table(show.head(30 if picks else 15), formats=fmt, rename=names, caption="Best after costs", collapsed="Show the first thirty" if picks else None)
    page.table(show.tail(10).iloc[::-1], formats=fmt, rename=names, caption="Worst after costs", collapsed="Show the ten worst")


def _picks_section(
    page: Any, plan: AccountPlan, ideas: pd.DataFrame, listed: Sequence[str], why: Optional[pd.Series], cash_rate: float, home: str
) -> None:
    """The list that opens the page: each pick with the parts of its expected return."""
    s = plan.summary
    years = s["holding_days"] / 252.0
    base = (float(cash_rate) + float(s.get("equity_premium", 0.045))) * years
    top = ideas.loc[list(listed)].copy()
    page.heading("Top picks")
    if top.empty:
        page.paragraph("No share or fund can be ranked today.")
        return
    top["place"] = [int(ideas.index.get_loc(t)) + 1 for t in top.index]
    top["expected"] = base + top["net"]
    top["market_all"] = base + top["market_part"]
    top["costs"] = -(top["cost"] + top["dividend_tax"])
    top["why"] = [str(why.get(t, "")) if why is not None else "" for t in top.index]
    top["where"] = [
        " ".join(x for x in ("ETF," if k == "ETF" else "", f"{MARKET_NAMES.get(m, m)}" + (f", {sec}" if sec else "")) if x)
        for k, m, sec in zip(top["kind"], top["market"], top["sector"].astype(str))
    ]
    for c in ("expected", "market_all", "sector_part", "own_part", "costs", "net", "chance", "weight"):
        top[c] = top[c] * 100.0
    months = s["holding_days"] / 21.0
    page.table(
        top[["place", "name", "where", "expected", "market_all", "sector_part", "own_part", "costs", "net", "chance", "weight", "why"]],
        formats={
            "place": "{:.0f}", "expected": "{:+.1f}%", "market_all": "{:+.1f}%", "sector_part": "{:+.1f}%", "own_part": "{:+.1f}%", "costs": "{:+.1f}%",
            "net": "{:+.1f}%", "chance": "{:.0f}%", "weight": "{:.0f}%",
        },
        rename={
            "place": "Place", "name": "Name", "where": "Market", "expected": f"Expected in {months:.0f} months", "market_all": "from the market",
            "sector_part": "from its sector", "own_part": "from its own signals", "costs": "costs and tax", "net": "Above its index fund",
            "chance": "Chance to beat it", "weight": "In the account", "why": "What speaks for it",
        },
        caption=(
            f"Sorted by how much each one should beat the index fund of its market after all costs. The market part is the same for everybody: "
            f"cash at {float(cash_rate) * 100:.1f}% and {float(s.get('equity_premium', 0.045)) * 100:.1f}% a year for owning shares. The chance to beat the "
            "index fund counts how far the price of the pick usually strays from it: 50% is a coin."
        ),
    )


def _views_section(page: Any, inputs: AccountInputs, plan: AccountPlan, ideas: pd.DataFrame, views: Optional[pd.DataFrame]) -> None:
    """Top-down: what is expected of each sector and market, and how much of the account is in it."""
    page.heading("Sectors and markets")
    share = {k: float(v["weight"]) for k, v in dict(plan.summary.get("groups") or {}).items()}
    if not share and len(inputs.sectors.columns):
        held = plan.positions["value"] / float(plan.summary["capital"])
        share = (inputs.sectors.reindex(held.index).fillna(0.0).mul(held, axis=0)).sum().to_dict()
    limit = {k: float(v["limit"]) for k, v in dict(plan.summary.get("groups") or {}).items()}
    if views is not None and len(views):
        table = views.copy()
        for c in ("past", "view"):
            table[c] = table[c] * 100.0
        page.table(
            table[["past", "view"]], formats={"past": "{:+.1f}%", "view": "{:+.2f}%"},
            rename={"past": "Past year against its market", "view": "Expected above its market"}, index_label="Sector",
            caption="The top-down part of the forecasts, before the signals of the single shares.",
        )
    rows = [{"sector": k, "share": v * 100.0, "limit": limit.get(k, float("nan")) * 100.0} for k, v in sorted(share.items(), key=lambda x: -x[1]) if v > 0.0005]
    if rows:
        page.table(
            pd.DataFrame(rows).set_index("sector"), formats={"share": "{:.1f}%", "limit": "{:.0f}%"},
            rename={"share": "In the account", "limit": "Limit"}, index_label="Sector", caption="Weight of each sector in the account, also through funds.",
        )


def _record_text(record: Mapping[str, Any], n: int) -> str:
    s = record.get("summary") or {}
    if not s or not float(s.get("years", 0.0)) > 0.0:
        return "There is no record yet: no signal had a forecast in the past."
    out = (
        f"From {pd.Timestamp(s['start']).date()} to {pd.Timestamp(s['end']).date()} the same ranking, {s['names']} shares in equal parts reviewed once a month, "
        f"earned {s['gross_ann'] * 100:+.1f}% a year against the indices of its markets before costs and {s['net_ann'] * 100:+.1f}% after them "
        f"(costs {s['cost_ann'] * 100:.1f}% a year, {s['changes_per_year']:.0f} changes a year). The result strayed {s['tracking_error'] * 100:.0f}% a year from the "
        f"indices, so its t statistic is {s['t_stat']:+.1f}; below 2 it cannot tell skill from luck."
    )
    if np.isfinite(s.get("picks_ahead", np.nan)):
        out += f" Of {s['picks_counted']} picks {s['picks_ahead'] * 100:.0f}% were ahead of their index after the holding period, the middle one by {s['median_pick'] * 100:+.1f}%."
    if np.isfinite(s.get("years_to_prove", np.inf)):
        out += f" With an advantage of this size it takes about {max(s['years_to_prove'], 1.0):,.0f} years to prove it."
    return out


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
) -> str:
    """
    The report as one self-contained HTML page.

    For an account of top picks (``plan.summary["style"] == "picks"``) the page opens with the list: ``listed`` are
    its tickers, ``why`` the words for each, ``record`` what the list earned in the past
    (:func:`~factorlab.portfolio.account.picks.picks_record`) and ``views`` the forecasts for whole sectors.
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
        chance = _chance(gain, s["te_after"] * np.sqrt(s["holding_days"] / 252.0))
        figures_of_account += [
            ("In the picks", _pct(s["pick_share"], 0), f"{s['n_picks']} positions, {s['n_stocks']} of them single shares"),
            (f"Expected above the index funds, {months:.0f} months", _pct(gain, 1, True), f"forecast {_pct(u['alpha'], 1, True)}, costs and tax {_pct(gain - u['alpha'], 1, True)}"),
            ("Chance to beat the index funds", _pct(chance, 0), f"in {months:.0f} months; a coin has 50%"),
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
    _checks_section(page, status)
    if picks:
        _picks_section(page, plan, ideas, listed, why, cash_rate, home)
        if record is not None:
            page.paragraph(_record_text(record, len(listed)))
    _orders_section(page, plan, sheet, home)
    _holdings_section(page, plan, inputs, mix, unresearched, home)
    if picks:
        _views_section(page, inputs, plan, ideas, views)
    _ideas_section(page, s, ideas, my_ideas, home)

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


def _chance(gain: float, spread: float) -> float:
    """Probability that a normal result with this mean and standard deviation is above zero."""
    return 0.5 * math.erfc(-float(gain) / (float(spread) * math.sqrt(2.0))) if float(spread) > 1e-9 else float("nan")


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
