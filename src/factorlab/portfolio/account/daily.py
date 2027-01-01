"""
One day of a private account: check the data, plan the orders, price every idea, keep the paper account, write it down.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.portfolio.account.broker import BrokerFees
from factorlab.portfolio.account.holdings import Holdings, shares_after_split, split_suspects
from factorlab.portfolio.account.inputs import AccountData, AccountInputs, account_inputs
from factorlab.portfolio.account.optimizer import AccountPlan
from factorlab.portfolio.account.picks import decide, index_rules, pick_table
from factorlab.portfolio.account.report import MARKET_NAMES, order_sheet, to_json
from factorlab.portfolio.account.sessions import complete_through, last_completed_session, sessions_between
from factorlab.portfolio.account.simulation import AccountBook, AccountPrices, day_facts
from factorlab.portfolio.account.switching import forecast_half_life

__all__ = ["AccountDay", "check_data", "plan_day", "run_state", "PaperAccount"]

#: From which change of an old price on it is taken for a split, and from which on a wrong number of shares stops the orders.
SMALL_SPLIT, LARGE_SPLIT = 0.025, 0.15


@dataclass
class AccountDay:
    """
    Everything the report of one day needs.

    ``blocking`` lists what makes the orders unsafe to place; it is empty on a good day. ``warnings`` is worth
    reading but stops nothing, ``notes`` says what the data of the day lack. ``splits`` has the share splits the holdings
    file does not show yet, ``listed`` the top picks: the best candidates that fit the limits of the account. ``ideas``
    is the ranking for orders of the account's size, ``own`` the same for the order size asked for.
    """

    date: pd.Timestamp
    plan: AccountPlan
    inputs: AccountInputs
    sheet: pd.DataFrame
    ideas: pd.DataFrame
    alternatives: pd.DataFrame
    unresearched: pd.DataFrame
    blocking: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    good: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    splits: Dict[str, float] = field(default_factory=dict)
    listed: List[str] = field(default_factory=list)
    own: Optional[pd.DataFrame] = None

    @property
    def status(self) -> List[Tuple[str, str]]:
        """Rows for the report's status list, the serious ones first."""
        return [
            *(("warning", f"DO NOT TRADE: {b}") for b in self.blocking), *(("watch", w) for w in self.warnings), *(("good", g) for g in self.good),
            *(("info", n) for n in self.notes),
        ]


def check_data(
    data: AccountData, now: Optional[Any] = None, min_coverage: float = 0.9, simulated: bool = False, max_age: int = 1
) -> Tuple[List[str], List[str], List[str]]:
    """
    Are the prices complete and recent enough to trade on? Returns ``(blocking, warnings, good)``.

    A market blocks when its latest closes are more than ``max_age`` completed sessions old, or when fewer than
    ``min_coverage`` of the shares it should have (``MarketData.expected``) have a price in the last four days. The
    core funds and the exchange rates are checked in the same way. ``simulated`` data always block.
    """
    blocking: List[str] = []
    warnings: List[str] = []
    good: List[str] = []
    if simulated:
        blocking.append("the prices are simulated, not real.")
    for m in data.markets:
        name = MARKET_NAMES.get(m.key, m.key)
        latest = pd.Timestamp(m.close.dropna(how="all").index[-1])
        if not simulated:
            due = last_completed_session(m.key, now)
            age = sessions_between(m.key, latest, due)
            if age > int(max_age):
                blocking.append(f"the latest {name} prices are of {latest.date()}, {age} trading days behind {due.date()}.")
            elif age > 0:
                warnings.append(f"The latest {name} prices are of {latest.date()}; those of {due.date()} were not available yet.")
        member = m.member.loc[:latest].iloc[-1].reindex(m.close.columns).fillna(False).astype(bool)
        expected = [str(t) for t in m.expected] or list(member.index[member.to_numpy()])
        recent = m.close.loc[:latest].iloc[-4:].reindex(columns=expected).notna()
        n = len(expected)
        fresh, known = int(recent.iloc[-1].sum()), int(recent.any().sum())
        absent = list(recent.columns[~recent.any().to_numpy()])
        if n and absent and known >= float(min_coverage) * n:
            warnings.append(f"No recent price for {len(absent)} of the {n} {name} shares: {', '.join(absent[:12])}{' and others' if len(absent) > 12 else ''}.")
        if n == 0 or known < float(min_coverage) * n:
            blocking.append(f"only {known} of {n} {name} shares have a recent price; the download is incomplete.")
        else:
            good.append(f"{fresh} of {n} {name} shares priced on {latest.date()}" + (f", {known - fresh} more in the three days before." if known > fresh else "."))
        core = data.core[m.key]
        s = data.fund_close[core].dropna()
        last = pd.Timestamp(s.index[-1]) if len(s) else None
        end = max(pd.Timestamp(x.close.index[-1]) for x in data.markets)
        if last is None or sessions_between("eurozone", last, end) > 1:
            blocking.append(f"the core fund {core} has no price after {last.date() if last is not None else 'the start'}.")
        if m.currency.upper() != data.currency.upper():
            q = data.fx[m.currency.upper()].dropna()
            q_last = pd.Timestamp(q.index[-1]) if len(q) else None
            late = sessions_between("eurozone", q_last, end) if q_last is not None else 99
            if late > 2:
                blocking.append(f"the exchange rate of the {m.currency} is of {q_last.date() if q_last is not None else 'no day'}.")
            elif late > 0:
                warnings.append(f"The exchange rate of the {m.currency} is of {q_last.date()}, older than the latest prices.")
    return blocking, warnings, good


def _last_closes(data: AccountData, tickers: Sequence[str], day: Any) -> Tuple[Dict[str, float], Dict[str, str]]:
    """Newest close of each ticker up to ``day``, and its date. The markets need not have closed on the same day."""
    prices: Dict[str, float] = {}
    dates: Dict[str, str] = {}
    for frame in [*(m.close for m in data.markets), data.fund_close]:
        for t in (t for t in tickers if t in frame.columns):
            s = frame[t].loc[: pd.Timestamp(day)].dropna()
            if len(s):
                prices[str(t)], dates[str(t)] = float(s.iloc[-1]), pd.Timestamp(s.index[-1]).strftime("%Y-%m-%d")
    return prices, dates


def _old_prices(data: AccountData, inputs: AccountInputs, tickers: Sequence[str]) -> Dict[str, int]:
    """Trading days between the price of each ticker and the latest prices of its market, where that is not zero."""
    out = {}
    for t in tickers:
        row = inputs.assets.loc[t]
        m = next(x for x in data.markets if x.key == row["market"])
        fund = bool(row["is_fund"])
        latest = (data.fund_close if fund else m.close).loc[: inputs.date].dropna(how="all").index[-1]
        if fund:                                        # the exchanges of the funds are those of the euro area
            latest = max(latest, *(x.close.loc[: inputs.date].dropna(how="all").index[-1] for x in data.markets if x.currency.upper() == data.currency.upper()), latest)
        age = sessions_between("eurozone" if fund else m.key, row["price_date"], latest)
        if age > 0:
            out[str(t)] = age
    return out


def _splits_since(
    prices: Mapping[str, float], dates: Mapping[str, str], default: Any, data: AccountData, tolerance: float = SMALL_SPLIT
) -> Dict[str, float]:
    """
    Share splits since an earlier run that saw ``prices`` on ``dates``: what today's data give for the same days. Free shares,
    one for ten or one for twenty held, are small splits.
    """
    now: Dict[str, float] = {}
    for t in prices:
        then = pd.Timestamp(dates.get(t, default))
        for frame in [*(m.close for m in data.markets), data.fund_close]:
            if t in frame.columns and then in frame.index and pd.notna(frame.at[then, t]):
                now[str(t)] = float(frame.at[then, t])
    return split_suspects(prices, now, tolerance)


def _new_days(data: AccountData, day: Any, last: Optional[str]) -> pd.DatetimeIndex:
    """
    The trading days after ``last`` up to ``day`` on which every open market has closed; only the newest without ``last``.

    While one market is still open the days stop at the last one that all of them have closed, so that no close, no
    dividend and no order of the later market is passed over.
    """
    end = pd.Timestamp(day).normalize()
    for m in data.markets:
        known = m.close.loc[:end].dropna(how="all")
        if len(known):
            end = min(end, complete_through(m.key, known.index[-1]))
    calendar = data.calendar()
    calendar = calendar[calendar <= end]
    return calendar[-1:] if last is None else calendar[calendar > pd.Timestamp(last)]


def _alternatives(
    table: pd.DataFrame, inputs: AccountInputs, fees: BrokerFees, cash: float, known: Mapping[str, float], base: AccountPlan,
    rules: Mapping[str, Any], shares: Sequence[float], other_fees: Mapping[str, BrokerFees], pockets: Mapping[str, float],
) -> pd.DataFrame:
    def row(plan: AccountPlan) -> Dict[str, Any]:
        s, u = plan.summary, plan.summary["utility"]
        years = float(s["holding_days"]) / 252.0
        return {
            "Shares held": int(s["n_stocks"]), "In shares": f"{s['stock_share'] * 100:.0f}%", "Orders": len(plan.orders),
            "Cost now": f"{s['costs']:,.2f}",
            "Expected gain a year after costs": f"{(u['alpha'] + u['dividend_tax'] + u['costs_now'] + u['costs_later']) / years * 100:+.2f}%",
            "Tracking error": f"{s['te_after'] * 100:.1f}%", "Volatility": f"{s['vol_after'] * 100:.1f}%",
        }

    rules = {k: v for k, v in rules.items() if k != "polish"}
    picks = rules.get("style") == "picks"
    out: Dict[str, Dict[str, Any]] = {"The orders above": row(base)}
    funds = table.copy()
    funds.loc[~funds["is_fund"].astype(bool), "can_buy"] = False
    core = [t for t in funds.index if bool(funds.at[t, "is_fund"]) and str(funds.at[t, "rule"]) == "all"]
    funds.loc[core, "can_buy"] = True
    funds["tactical"] = ~funds["is_fund"].astype(bool)
    funds.loc[~funds["is_fund"].astype(bool), "can_buy"] = False
    funds.loc[~funds.index.isin(core), "can_buy"] = False
    # The same money in index funds: what is held in shares is sold, so that both rows describe one account
    fresh = {t: n for t, n in known.items() if t in core}
    value = cash + sum(float(table.at[t, "price"]) * n for t, n in known.items() if t not in fresh)
    out["Index funds only"] = row(decide(funds, inputs, fees, value, fresh, polish=False, pockets=pockets, holding_days=rules["holding_days"], **index_rules(rules)))
    if not picks:
        free = {k: v for k, v in rules.items() if k != "min_stock_share"}
        for share in shares:
            if share > float(base.summary["stock_share"]) + 0.02:
                forced = decide(table, inputs, fees, cash, known, polish=False, pockets=pockets, **{**free, "min_stock_share": share})
                if forced.summary["min_share_met"]:
                    out[f"At least {share * 100:.0f}% in single shares"] = row(forced)
    for name, price_list in other_fees.items():
        out[name] = row(decide(table, inputs, price_list, cash, known, polish=False, pockets=pockets if price_list.multicurrency else None, **rules))
    return pd.DataFrame(out).T


def plan_day(
    data: AccountData,
    fees: BrokerFees,
    holdings: Holdings,
    capital: Optional[float] = None,
    date: Any = None,
    now: Optional[Any] = None,
    holding_days: float = 126.0,
    funds: str = "all",
    simulated: bool = False,
    ticket: Optional[float] = None,
    limit_buffer: float = 0.01,
    last_run: Optional[Mapping[str, Any]] = None,
    other_prices: Optional[pd.Series] = None,
    shares_checked: Sequence[str] = (),
    alternative_shares: Sequence[float] = (0.25,),
    alternative_fees: Optional[Mapping[str, BrokerFees]] = None,
    **rules: Any,
) -> AccountDay:
    """
    Orders for the account on the evening of ``date`` (default: the latest day with prices).

    ``holdings`` with no shares and no cash means a new account that starts with ``capital``. ``last_run`` is what
    :func:`run_state` stored the time before: it tells a share split from a crash. The orders are blocked until the
    file shows the new number of shares, or until ``shares_checked`` names the ticker: after a spin-off the number is
    right although old prices have changed. ``other_prices`` values holdings
    outside the researched shares (in the account's currency); they are reported and left alone. ``rules`` go to
    :func:`~factorlab.portfolio.account.picks.decide`; its ``style`` also decides which funds can be bought.
    """
    blocking, warnings, good = check_data(data, now=now, simulated=simulated)
    day = pd.Timestamp(date).normalize() if date is not None else max(pd.Timestamp(m.close.dropna(how="all").index[-1]) for m in data.markets)
    home = data.currency.upper()
    style = str(rules.get("style", "core"))
    inputs = account_inputs(data, day, holding_days=holding_days, stocks=True, funds=funds, keep=list(holdings.shares.index), style=style)
    table = inputs.assets.copy()
    pockets: Dict[str, float] = {}                      # foreign cash, in the account's currency
    if holdings.empty and not holdings.cash:
        if capital is None or not np.isfinite(float(capital)) or float(capital) <= 0.0:
            raise ValueError("Give the capital of a new account, or a holdings file with a CASH row.")
        cash = float(capital)
    else:
        cash = 0.0
        for ccy, amount in holdings.cash.items():
            ccy = str(ccy).upper()
            if ccy == home:
                cash += float(amount)
                continue
            rate = inputs.spot.get(ccy)
            if rate is None:
                blocking.append(f"the holdings file has cash in {ccy}, for which there is no exchange rate.")
                continue
            if fees.multicurrency:
                pockets[ccy] = float(amount) / rate
                cash += pockets[ccy]
            else:                                       # every order is paid in the account's currency: change it first
                cash += float(amount) / rate * (1.0 - fees.fx_rate(ccy, rate, buy=False))
                warnings.append(f"The {ccy} in the holdings file count as changed into {home}; with a Multicurrency account add --multicurrency.")
        if home not in holdings.cash:
            warnings.append(f"The holdings file has no CASH row: the cash of the account counts as {cash:,.2f} {home}.")
    known: Dict[str, float] = {}
    outside = []
    for t, n in holdings.shares.items():
        if t in table.index and t in inputs.risk.covariance.index:
            whole = float(np.floor(float(n) + 1e-9))
            if float(n) - whole > 1e-6:                 # exchanges trade whole shares: never sell more than there are
                warnings.append(f"{float(n) - whole:.4g} of a share of {t} cannot be traded on the exchange and is left out.")
            if whole > 0.0:
                known[str(t)] = whole
        else:
            price = float(other_prices.get(t, np.nan)) if other_prices is not None else float("nan")
            if t in data.funds:
                recent = data.fund_close[t].loc[:day].iloc[-5:].dropna() if t in data.fund_close.columns else pd.Series(dtype=float)
                if not len(recent):                     # planning without it would buy the same market a second time
                    blocking.append(f"no recent price came back for the fund {t}, which the account holds.")
                elif data.funds[t].market in {m.key for m in data.markets}:
                    blocking.append(f"the shares inside the fund {t}, which the account holds, are not known today.")
                price = float(recent.iloc[-1]) if len(recent) else price
            outside.append({"ticker": t, "shares": float(n), "price": price, "value": float(n) * price})
    last_seen = dict((last_run or {}).get("prices") or {})
    for row in outside:
        t = row["ticker"]
        m = next((x for x in data.markets if t in x.close.columns or t in x.expected), None)
        recent = m is not None and t in m.close.columns and m.close[t].loc[:day].iloc[-5:].notna().any()
        if recent:
            warnings.append(f"{t} has a price but not enough history for a risk estimate: it is left alone and not counted.")
        elif m is not None or (t in last_seen and t not in data.funds):
            blocking.append(
                f"no recent price came back for {t}, which the account holds. Run again later; if the company was taken over or no longer trades, "
                "correct the holdings file."
            )
    unresearched = pd.DataFrame(outside, columns=["ticker", "shares", "price", "value"]).set_index("ticker")
    if len(unresearched):
        unknown = list(unresearched.index[unresearched["value"].isna()])
        value = float(unresearched["value"].sum())
        warnings.append(
            f"{len(unresearched)} holding(s) outside the researched shares and funds are left alone and not counted: {', '.join(unresearched.index)}"
            + (f" (worth about {value:,.0f} {home})." if value > 0.0 else ".")
            + (f" No price was found for {', '.join(unknown)}: check the ticker." if unknown else "")
        )
    table["avg_cost"] = holdings.avg_cost.reindex(table.index).to_numpy(dtype=float) if len(holdings.avg_cost) else np.nan
    no_cost = [t for t in known if not np.isfinite(float(table.at[t, "avg_cost"]))]
    if no_cost:
        warnings.append(f"No average cost for {', '.join(no_cost)}: a sale is planned as if it realised no gain.")
    for t in known:
        ratio = float(table.at[t, "avg_cost"]) / float(table.at[t, "price"])
        if np.isfinite(ratio) and not 0.02 < ratio < 50.0:
            warnings.append(f"The average cost of {t} is {float(table.at[t, 'avg_cost']):,.2f} {home} against a price of {float(table.at[t, 'price']):,.2f}: check the holdings file.")

    splits: Dict[str, float] = {}
    if last_run and last_run.get("prices"):
        seen = dict(last_run.get("dates") or {})
        checked = {str(t).upper() for t in shares_checked}
        for t, ratio in _splits_since(last_run["prices"], seen, last_run["as_of"], data).items():
            if t not in holdings.shares.index or t in checked:
                continue
            since, count = pd.Timestamp(seen.get(t, last_run["as_of"])).date(), float(holdings.shares[t])
            if ratio > 1.0 and shares_after_split(count, ratio) == count:
                continue                                # one free share for ten: eight held give none
            if abs(float(last_run.get("shares", {}).get(t, 0.0)) - count) < 1e-9:
                splits[t] = ratio
                if abs(np.log(ratio)) <= np.log(1.0 + LARGE_SPLIT):
                    warnings.append(
                        f"{t} seems to have given out free shares ({ratio:.4g} for each old one) since {since}, but the holdings file still shows "
                        f"{count:g} shares. Correct the file, or if the number is right run once with --shares-checked {t}."
                    )
                    continue
                blocking.append(
                    f"{t} seems to have had a share split ({ratio:.4g} new shares for each old one) since {since}, but the holdings file "
                    f"still shows {count:g} shares. Correct the file and run again. If the number is right (a spin-off also changes old "
                    f"prices), run once with --shares-checked {t}."
                )
            else:
                warnings.append(f"{t} had a share split ({ratio:.4g} new shares for each old one) since {since}: check that the file's {count:g} shares count it.")

    if rules.get("hurdle") == "auto" and style == "picks" and "half_life" not in rules:
        rules["half_life"] = forecast_half_life(data, day)
    plan = decide(table, inputs, fees, cash, known, holding_days, pockets=pockets, **rules)
    if not plan.summary["min_share_met"]:
        warnings.append(
            f"The limits do not allow {float(rules['min_stock_share']) * 100:.0f}% in single picks: the orders bring it to {plan.summary['pick_share'] * 100:.0f}%. "
            "The account may be too small for the prices of the shares, or the limits for one share or for their number too low."
        )
    total = float(plan.summary["account_value"])
    due = float(plan.summary["gains_tax"])
    if due > 0.01 * total:
        funds = [t for t in plan.orders.index[plan.orders["side"].eq("SELL")] if bool(table.at[t, "is_fund"]) and not bool(table.at[t, "tactical"])]
        warnings.append(
            f"The sales realise gains: about {due:,.0f} {fees.currency} of tax ({due / total * 100:.0f}% of the account) is due with them, on top of the costs of the orders."
            + (
                " The tax waits as long as an index fund is kept: a lower --stock-share (0.5 moves half of the account into picks) or only new money for picks avoids most of it."
                if style == "picks" and funds else ""
            )
        )
    own = pick_table(inputs, fees, float(ticket), plan) if ticket is not None else None
    if style == "picks":                                # the page shows the ranking that chose the picks
        ideas = pick_table(inputs, fees, float(plan.summary["place_size"]), plan)
    else:
        ideas = own if own is not None else pick_table(inputs, fees, max(min(0.05 * total, 5000.0), 500.0), plan)
    sheet = order_sheet(plan, inputs, limit_buffer=limit_buffer, ranking=list(ideas.index))
    used = [*sheet.index, *(t for t in plan.positions.index if t not in sheet.index)]
    old = _old_prices(data, inputs, used)
    for t, age in old.items():
        if age > 1 and t in sheet.index:
            blocking.append(f"the price of {t} is of {pd.Timestamp(table.at[t, 'price_date']).date()}, {age} trading days old.")
    late = [f"{t} ({pd.Timestamp(table.at[t, 'price_date']).date()})" for t, age in old.items() if age == 1 or t not in sheet.index]
    if late:
        warnings.append(f"Older prices than the latest of their market: {', '.join(late)}.")
    if float(plan.summary["cash_after"]) < -0.005:
        blocking.append(f"the orders would leave the account {-float(plan.summary['cash_after']):,.2f} {home} short of cash.")
    alternatives = _alternatives(
        table, inputs, fees, cash, known, plan, {**rules, "holding_days": holding_days}, alternative_shares, dict(alternative_fees or {}), pockets
    )
    for country, first, old_rate, new_rate in data.taxes.next_change(day):
        warnings.append(f"The tax on buying shares of {country} goes from {old_rate * 100:.2g}% to {new_rate * 100:.2g}% on {first.date()}.")
    return AccountDay(day, plan, inputs, sheet, ideas, alternatives, unresearched, blocking, warnings, good, [], splits, list(plan.summary["listed"]), own)


def run_state(day: AccountDay, data: AccountData, holdings: Holdings, last_run: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """
    What the next run needs to know about this one: the shares held, their last closes and the dates of those closes.

    A share split that the holdings file does not show yet, and a holding without a price in this run, keep what
    ``last_run`` had: price, date and number of shares belong together. The split is then still seen by the next run
    and every run after it, until the file is corrected.
    """
    prices, dates = _last_closes(data, list(holdings.shares.index), day.date)
    shares = {str(t): float(n) for t, n in holdings.shares.items()}
    for t in shares:
        if last_run and t in last_run.get("prices", {}) and (t in day.splits or t not in prices):
            prices[t] = float(last_run["prices"][t])
            dates[t] = str(dict(last_run.get("dates") or {}).get(t, last_run["as_of"]))
            shares[t] = float(dict(last_run.get("shares") or {}).get(t, shares[t]))
    return {"as_of": day.date.strftime("%Y-%m-%d"), "shares": shares, "prices": prices, "dates": dates}


class PaperAccount:
    """
    A hypothetical account carried from day to day beside one that only holds the core funds.

    Both follow the rules of the live orders, filled at the next close with the broker's fees and taxes. The
    difference between them is the only honest measure of what the forecasts add, and it takes years, not weeks.

    Both only move to days on which every open market has closed: before 22:00 in Rome that is the day before.
    """

    VERSION = 1

    def __init__(self, capital: float, settings: Mapping[str, Any]):
        self.capital = float(capital)
        self.account = AccountBook(float(capital))
        self.reference = AccountBook(float(capital))
        self.settings = dict(settings)
        self.history: List[Dict[str, Any]] = []
        self.last: Optional[str] = None
        self.prices: Dict[str, float] = {}
        self.dates: Dict[str, str] = {}

    @classmethod
    def load(cls, path: Union[str, Path], capital: Optional[float], settings: Mapping[str, Any]) -> "PaperAccount":
        """
        Read the ledger at ``path``, or open a new one. A ledger kept under other settings is an error.

        ``capital`` is the money it starts with; ``None`` takes a ledger with any start, and opens a new one with nothing.
        """
        source = Path(path)
        if not source.exists():
            return cls(0.0 if capital is None else capital, settings)
        raw = json.loads(source.read_text(encoding="utf-8"))
        if raw.get("version") != cls.VERSION:
            raise ValueError(f"{source} was written by another version of the paper account.")
        now = json.loads(to_json(dict(settings)))           # as the file has them: 1.1 / 10 is written as 0.11
        changed = sorted(k for k in {*raw["settings"], *now} if raw["settings"].get(k) != now.get(k))
        if capital is not None and abs(float(raw["capital"]) - float(capital)) > 0.005:
            changed.append("capital")
        if changed:
            raise ValueError(
                f"The paper account in {source} was kept with other settings ({', '.join(changed)}). Run with the old ones, or move the "
                "file away to start again: a record with changing rules proves nothing."
            )
        out = cls(float(raw["capital"]), settings)
        out.account = AccountBook.from_dict(raw["account"])
        out.reference = AccountBook.from_dict(raw["reference"])
        out.history, out.last, out.prices = list(raw["history"]), raw["last"], dict(raw["prices"])
        out.dates = dict(raw.get("dates") or {})
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.VERSION, "capital": self.capital, "settings": self.settings, "last": self.last, "prices": self.prices,
            "dates": self.dates,
            "account": self.account.to_dict(), "reference": self.reference.to_dict(), "history": self.history,
        }

    def advance(self, data: AccountData, fees: BrokerFees, day: Any, holding_days: float, funds: str = "all", **rules: Any) -> List[Dict[str, Any]]:
        """
        Move both accounts to ``day``, fill what was waiting and queue the orders of ``day``. Returns the trades.

        While one market is still open the accounts stop at the last day all of them have closed.
        """
        days = _new_days(data, day, self.last)
        if not len(days):
            return []                                   # a second run on the same day changes nothing
        end = pd.Timestamp(days[-1])
        trades: List[Dict[str, Any]] = []
        if self.last is not None:
            for t, ratio in _splits_since(self.prices, self.dates, self.last, data).items():
                self.account.split(t, ratio)
                self.reference.split(t, ratio)
        prices = AccountPrices(data, self.account.days_to_see(data, days))
        for d in days:
            row, done = self.account.step(d, prices, data, fees)
            ref, _ = self.reference.step(d, prices, data, fees)
            trades += done
            facts = day_facts(row)
            self.history.append(
                {
                    "date": d.strftime("%Y-%m-%d"), "value": row["value"], "reference": ref["value"], "stocks": row["stocks"], "cash": row["cash"],
                    "costs": facts["costs"], "orders": len(done), "facts": {"account": facts, "reference": day_facts(ref)},
                }
            )
        self.account.plan(data, fees, end, holding_days, True, funds, **rules)
        self.reference.plan(data, fees, end, holding_days, False, "core", **index_rules(rules))
        held = {*self.account.shares, *self.reference.shares, *(o["ticker"] for o in self.account.pending)}
        prices_now, dates_now = _last_closes(data, sorted(held), end)
        # a holding that is missing from today's download keeps the price it was last seen at
        self.prices = {**{t: p for t, p in self.prices.items() if t in held}, **prices_now}
        self.dates = {**{t: d for t, d in self.dates.items() if t in held}, **dates_now}
        self.last = end.strftime("%Y-%m-%d")
        return trades

    def paired_days(self) -> List[Dict[str, Any]]:
        """
        What every holding of both accounts gained on each day, for
        :func:`~factorlab.portfolio.account.attribution.attribute_account`. The day it was opened, on which nothing was held,
        and days written before the ledger kept this are left out.
        """
        return [{"date": h["date"], **h["facts"]} for h in self.history[1:] if "facts" in h]

    def holdings_table(self) -> pd.DataFrame:
        """What the account holds, at the last prices it saw, and the orders that wait for the next close."""
        waiting: Dict[str, float] = {}
        for o in self.account.pending:
            waiting[str(o["ticker"])] = waiting.get(str(o["ticker"]), 0.0) + float(o["shares"])
        rows = [
            {
                "Ticker": t, "Shares": f"{float(self.account.shares.get(t, 0.0)):,.0f}", "Average cost": f"{self.account.costs.average_cost(t):,.2f}" if t in self.account.shares else "",
                "Waiting order": f"{waiting[t]:+,.0f}" if t in waiting else "",
            }
            for t in sorted({*self.account.shares, *waiting})
        ]
        return pd.DataFrame(rows, columns=["Ticker", "Shares", "Average cost", "Waiting order"]).set_index("Ticker")

    def scorecard(self) -> Dict[str, Any]:
        """Return of both accounts since the start and what their difference is worth as evidence."""
        h = pd.DataFrame(self.history)
        if h.empty:
            return {"days": 0}
        active = h["value"].pct_change().sub(h["reference"].pct_change()).dropna()
        n = len(active)
        te = float(active.std(ddof=1) * np.sqrt(252.0)) if n > 20 else float("nan")
        gap = float(h["value"].iloc[-1] / h["value"].iloc[0] - h["reference"].iloc[-1] / h["reference"].iloc[0])
        return {
            "start": h["date"].iloc[0], "days": len(h) - 1, "value": float(h["value"].iloc[-1]), "reference": float(h["reference"].iloc[-1]),
            "return": float(h["value"].iloc[-1] / h["value"].iloc[0] - 1.0), "difference": gap, "tracking_error": te,
            "t_stat": float(active.mean() / (active.std(ddof=1) / np.sqrt(n))) if n > 60 and active.std(ddof=1) > 0 else float("nan"),
            "costs": float(h["costs"].sum()), "orders": int(h["orders"].sum()),
        }
