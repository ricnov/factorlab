"""
Where the result of an account comes from: markets, currency, industries, styles, the shares themselves, funds and costs.

An account of ten shares and an index fund ends the year ahead of the index funds or behind them. The difference alone
does not say why. The shares may have risen because they were cheap technology companies in a year in which those rose,
which anybody could have bought in one fund, or because the forecasts knew something about the companies. Only the second
is worth the work and the costs.

:func:`attribute_account` divides the difference to a reference account, day by day and without a rest:

1. Every holding of the close before has gained something. Index funds are looked through to the shares they hold, by
   the weights of that evening, so that the fund in the reference and the shares in the account can be compared.
2. What the shares of a market gained splits into the move of its currency and the return in it.
3. The risk model of the market divides that return: the market itself, then industries, countries and styles, in this
   order, each taking all that its factors explain of what is left (:func:`~factorlab.analytics.split_day`). What no factor
   explains is the own return of the shares: of those held one by one, as far as they weigh more than in the index, and of
   all that is held less than in the index or inside funds.
4. What is left of a fund's gain after its shares are its costs and the hours it closes before New York.
5. Costs of the orders and taxes, as they were booked.

A holding or a day for which the model has no numbers is not guessed at but shown as *not divided*. When only some
exchanges were open, the risk model books the move with the next full day: it is not divided on the first day and taken
back on the second.

The parts of many days are added so that they give the difference in the value of the two accounts, for an account that
started with 1 (:func:`~factorlab.analytics.link_parts`). Every part has a t statistic, because a few years of any part are
mostly luck.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from factorlab.analytics.performance_attribution import _hac_se, link_parts, split_day
from factorlab.portfolio.account.funds import look_through
from factorlab.portfolio.account.inputs import AccountData, MarketData, index_weights

__all__ = ["PARTS", "AccountAttribution", "attribute_account", "attribute_lists", "pair_days"]

ANN = 252.0
#: Days below which a part gets no t statistic: about three months.
MIN_DAYS = 60

#: The parts of the result in the order of the report: key -> name and what it stands for.
PARTS: Mapping[str, Tuple[str, str]] = {
    "markets": ("Markets", "more or less in shares or in one of the markets, and shares that move more than their index"),
    "currency": ("Exchange rates", "more or less in a foreign currency"),
    "industries": ("Industries", "industries that are larger or smaller than in the index"),
    "countries": ("Countries", "countries that are larger or smaller than in the index"),
    "styles": ("Styles", "size, momentum, value, volatility and the like"),
    "other": ("Other factors", "further factors of the risk model"),
    "picks": ("Choice of the shares", "the own return of the single shares, which no factor explains, on what is held of them above the index"),
    "rest_of_index": ("Shares not chosen", "the own return of the shares that are held less than in the index, and of those inside funds"),
    "funds": ("Funds", "costs of the funds, and hours in which they are closed while their shares trade; these even out"),
    "costs": ("Costs of the orders", "commission, currency exchange, spread and purchase tax"),
    "taxes": ("Taxes", "on gains and dividends, and the stamp duty"),
    "not_divided": ("Not divided", "holdings and days without a risk model"),
}
#: The parts in the groups of the figure.
GROUPS: Mapping[str, Tuple[str, ...]] = {
    "Choice of the shares": ("picks",),
    "Industries, countries and styles": ("industries", "countries", "styles", "other"),
    "Markets and exchange rates": ("markets", "currency"),
    "Funds, costs and the rest": ("rest_of_index", "funds", "costs", "taxes", "not_divided"),
}
_KNOWN = ("costs", "taxes")
_STAGES = {"market": "markets", "industry": "industries", "country": "countries", "style": "styles"}


@dataclass
class AccountAttribution:
    """
    Result of :func:`attribute_account` or :func:`attribute_lists`.

    Attributes
    ----------
    parts : DataFrame, days x parts
        The difference to the reference of each day, by the keys of :data:`PARTS`. A row adds up to the difference.
    returns : DataFrame, optional
        Daily returns ``account`` and ``reference``. Without them (the lists of the past are only known against their
        indices) the parts of many days are added up plainly.
    factors : DataFrame, days x (group, factor)
        The parts of the industries, countries and styles by factor, the markets together.
    shares : DataFrame, days x tickers
        The part ``picks`` by share.
    weights : DataFrame, days x tickers
        Weight of each single share at the close before (all of it, not only what is above the index).
    split_error : Series
        Standard error, on each day, of the line between the factors and the own return of the shares. Factor returns are
        estimates, so a part of one can always sit in the other.
    """

    parts: pd.DataFrame
    returns: Optional[pd.DataFrame] = None
    factors: pd.DataFrame = field(default_factory=pd.DataFrame)
    shares: pd.DataFrame = field(default_factory=pd.DataFrame)
    weights: pd.DataFrame = field(default_factory=pd.DataFrame)
    split_error: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))

    @property
    def years(self) -> float:
        """Length of the record in years of 252 trading days."""
        return len(self.parts) / ANN

    @property
    def annual(self) -> bool:
        """Whether the record is long enough for figures a year."""
        return len(self.parts) >= ANN

    def cumulative(self, daily: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """What every part (or every column of ``daily``) has brought up to each day, as a share of the money at the start."""
        x = self.parts if daily is None else daily
        if self.returns is None:
            return x.cumsum()
        return link_parts(x, self.returns["account"], self.returns["reference"])

    def curves(self) -> pd.DataFrame:
        """The cumulative parts in four groups and the difference, for a figure."""
        x = self.cumulative()
        out = pd.DataFrame({name: x[list(parts)].sum(axis=1) for name, parts in GROUPS.items()})
        return out.assign(Difference=x.sum(axis=1))

    def _lines(self, daily: pd.DataFrame) -> pd.DataFrame:
        n = len(daily)
        out = pd.DataFrame({"total": self.cumulative(daily).iloc[-1] if n else 0.0, "a_year": daily.mean() * ANN if n else 0.0}, index=daily.columns)
        se = [(_hac_se(daily[c].to_numpy(dtype=float), None) if n >= MIN_DAYS and c not in _KNOWN else np.nan) for c in daily.columns]
        out["t_stat"] = (daily.mean() / pd.Series(se, index=daily.columns, dtype=float).replace(0.0, np.nan)).astype(float)
        return out

    def table(self) -> pd.DataFrame:
        """
        One line per part and one for the ``difference``: ``total`` since the start, ``a_year`` (mean of the days times 252)
        and ``t_stat`` (Newey-West; empty below 60 days, and for costs and taxes, which are not a matter of luck). Parts
        that never occurred are left out.
        """
        daily = self.parts.loc[:, self.parts.abs().max() > 1e-7]      # below that it is rounding
        return self._lines(daily.assign(difference=self.parts.sum(axis=1)))

    def factor_table(self) -> pd.DataFrame:
        """The industries, countries and styles one by one, with the columns of :meth:`table`, largest first."""
        if self.factors.empty:
            return pd.DataFrame(columns=["total", "a_year", "t_stat"])
        out = self._lines(self.factors)
        return out.loc[out["total"].abs().sort_values(ascending=False, kind="stable").index]

    def share_table(self) -> pd.DataFrame:
        """The own return of each single share since the start, the days it was held and its average weight on them."""
        if self.shares.empty:
            return pd.DataFrame(columns=["total", "days", "weight"])
        held = self.weights != 0.0
        out = pd.DataFrame({"total": self.cumulative(self.shares).iloc[-1], "days": held.sum(), "weight": self.weights.where(held).mean()})
        return out.sort_values("total", ascending=False, kind="stable")

    def summary(self) -> Dict[str, Any]:
        """The table and the length of the record as plain data."""
        if self.parts.empty:
            return {"days": 0}
        error = float(np.sqrt(np.nansum(self.split_error.to_numpy(dtype=float) ** 2)))
        return {
            "start": self.parts.index[0], "end": self.parts.index[-1], "days": len(self.parts), "annual": self.annual,
            "parts": self.table().rename_axis("part").reset_index().to_dict("records"), "split_error": error / (self.years if self.annual else 1.0),
        }

    def describe(self, who: str = "The account", against: str = "the index funds") -> str:
        """The result in a few sentences."""
        if self.parts.empty:
            return f"{who} has no day yet that can be divided."
        t = self.table()
        column, unit = ("a_year", " a year") if self.annual else ("total", "")
        value = t[column] * 100.0
        text = (
            f"{who} from {self.parts.index[0].date()} to {self.parts.index[-1].date()}: {value['difference']:+.1f}%{unit} against {against}"
            + (f" (t statistic {t.at['difference', 't_stat']:+.1f})." if np.isfinite(t.at["difference", "t_stat"]) else ".")
        )
        if "picks" in t.index:
            own, sure = float(value["picks"]), float(t.at["picks", "t_stat"])
            text += f" The choice of the shares brought {own:+.1f}%{unit}"
            if not np.isfinite(sure):
                text += "; a few weeks say nothing about it yet."
            elif abs(sure) >= 2.0:
                text += f" (t statistic {sure:+.1f}): more than chance usually gives."
            else:
                text += f" (t statistic {sure:+.1f}), which chance alone can give."
                if sure > 0.0:
                    more = self.years * ((2.0 / sure) ** 2 - 1.0)
                    text += f" At this pace it would take about {more:,.0f} more years to tell it from chance." if more < 100.0 else ""
        others = value.drop(["difference", "picks"], errors="ignore")
        if len(others) and float(others.abs().max()) > 0.0:
            top = str(others.abs().idxmax())
            text += f" The largest other part is {PARTS[top][0].lower()} with {others[top]:+.1f}%{unit}."
        return text


def pair_days(account: Iterable[Mapping[str, Any]], reference: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Join the ``days`` of two simulated accounts for :func:`attribute_account`."""
    other = {str(r["date"]): r for r in reference}
    return [{"date": str(r["date"]), "account": r, "reference": other[str(r["date"])]} for r in account if str(r["date"]) in other]


class _Tally:
    """Sums of one day over the markets."""

    def __init__(self) -> None:
        self.parts: Dict[str, float] = dict.fromkeys(PARTS, 0.0)
        self.factors: Dict[Tuple[str, str], float] = {}
        self.shares: Dict[str, float] = {}
        self.variance = 0.0

    def add(self, part: str, value: float) -> None:
        self.parts[part] += float(value)

    def model(self, m: MarketData, day: pd.Timestamp, direct: pd.Series, inner: pd.Series, local: pd.Series) -> None:
        """Divide the return in the market's own currency: ``direct`` weights of single shares and ``inner`` ones in funds or the index."""
        total = direct.add(inner, fill_value=0.0)
        now = m.factor_day(day) if m.factor_day is not None else None
        if now is None:
            self.add("not_divided", float((total * local.reindex(total.index)).sum()))
            return
        out = split_day(now, total, local)
        for name, value in out.parts.items():
            if name == "uncovered":
                self.add("not_divided", value)
            elif name != "specific":
                self.add(_STAGES.get(str(name), "other"), value)
        group = {f: g for g, members in now.groups.items() for f in members}
        for f, value in out.factors.items():
            g = str(group.get(f, "other"))
            if g != "market" and value != 0.0:
                self.factors[(g, str(f))] = self.factors.get((g, str(f)), 0.0) + float(value)
        own = out.specific.reindex(total.index)
        less = inner.reindex(direct.index).fillna(0.0).clip(upper=0.0).abs().clip(upper=direct.clip(lower=0.0))     # held as much by the index
        chosen = direct - less
        for t, w in chosen.items():
            if np.isfinite(own[t]):
                self.shares[str(t)] = float(w * own[t])
        picks = float((chosen * own.reindex(chosen.index)).sum())
        self.add("picks", picks)
        self.add("rest_of_index", float((total * own).sum()) - picks)
        self.variance += float(out.error) ** 2                         # NaN when the model does not know it


class _Markets:
    """Which market each holding belongs to, and what its funds hold on each day."""

    def __init__(self, data: AccountData):
        self.data = data
        self.of_share = {str(t): m for m in reversed(list(data.markets)) for t in m.close.columns}
        self.by_key = {m.key: m for m in data.markets}
        self.rate = {
            m.key: None if m.currency.upper() == data.currency.upper() else data.fx[m.currency.upper()].dropna().astype(float) for m in data.markets
        }
        self.core = {str(ticker): key for key, ticker in data.core.items() if key in self.by_key}
        self._index: Dict[Tuple[str, pd.Timestamp], pd.Series] = {}

    def market_of_fund(self, ticker: str) -> Optional[str]:
        """The market a fund is looked through to, None for a fund whose shares are not known."""
        fund = self.data.funds.get(ticker)
        key = fund.market if fund is not None else self.core.get(ticker)
        return key if key in self.by_key else None

    def bar(self, m: MarketData, day: pd.Timestamp) -> Optional[Tuple[pd.Timestamp, pd.Series]]:
        """The bar before ``day`` and the returns of the shares since then, when the market has a full day of prices."""
        at = int(m.ret.index.get_indexer([day])[0])
        if at < 1:
            return None
        local = m.ret.iloc[at].astype(float)
        local = local[np.isfinite(local.to_numpy())]
        return (pd.Timestamp(m.ret.index[at - 1]), local) if len(local) else None

    def currency_move(self, m: MarketData, before: pd.Timestamp, day: pd.Timestamp) -> float:
        """Return of the market's currency in that of the account."""
        s = self.rate[m.key]
        if s is None:
            return 0.0
        old, new = s.loc[:before], s.loc[:day]
        return float(old.iloc[-1] / new.iloc[-1] - 1.0) if len(old) and len(new) else 0.0

    def inside(self, ticker: str, m: MarketData, day: pd.Timestamp) -> pd.Series:
        """Weights of the shares in a fund on the evening of ``day``."""
        if (m.key, day) not in self._index:
            self._index = {k: v for k, v in self._index.items() if k[1] >= day}
            try:
                self._index[(m.key, day)] = index_weights(m, day)
            except ValueError:                          # hardly any share had a price
                self._index[(m.key, day)] = pd.Series(dtype=float)
        fund = self.data.funds.get(ticker) or self.data.core_fund(m.key)
        nasdaq = m.nasdaq100(day) if m.nasdaq100 is not None and str(fund.rule) == "nasdaq100" else None
        return look_through(fund, self._index[(m.key, day)], m.sectors, m.countries, nasdaq)


def attribute_account(days: Sequence[Mapping[str, Any]], data: AccountData) -> AccountAttribution:
    """
    Divide the difference between an account and its reference into the parts of :data:`PARTS`.

    Parameters
    ----------
    days : sequence of mappings
        One per trading day: ``date``, ``account`` and ``reference``, the last two as
        :func:`~factorlab.portfolio.account.simulation.day_facts` gives them. :func:`pair_days` makes them from two
        simulated accounts; a :class:`~factorlab.portfolio.account.daily.PaperAccount` and an
        :class:`~factorlab.portfolio.account.diary.AccountDiary` keep them in their history (``paired_days``).
    data : AccountData
        The markets, whose ``factor_day`` gives the risk model of each day. A market without it is divided into currency
        and return only.
    """
    of = _Markets(data)
    dates, tallies, returns, weights = [], [], [], []
    for row in days:
        a, b = row["account"], row["reference"]
        if not (float(a["before"]) > 0.0 and float(b["before"]) > 0.0):
            continue
        d = pd.Timestamp(row["date"])
        tally = _Tally()
        for name in ("costs", "taxes"):
            tally.add(name, float(b[name]) / float(b["before"]) - float(a[name]) / float(a["before"]))
        w: Dict[str, float] = {}
        g: Dict[str, float] = {}
        for side, sign in ((a, 1.0), (b, -1.0)):
            for t, (value, gain) in side["held"].items():
                w[t] = w.get(t, 0.0) + sign * float(value) / float(side["before"])
                g[t] = g.get(t, 0.0) + sign * float(gain) / float(side["before"])
        shares: Dict[str, List[str]] = {m.key: [] for m in data.markets}
        funds: Dict[str, List[str]] = {m.key: [] for m in data.markets}
        for t in w:
            fund_market = of.market_of_fund(t)
            if t.startswith("cash:"):
                tally.add("currency", g[t])
            elif fund_market is not None:
                funds[fund_market].append(t)
            elif t in of.of_share:
                shares[of.of_share[t].key].append(t)
            else:                                       # not in today's data any more, or a fund nobody can look into
                tally.add("not_divided", g[t])
        for m in data.markets:
            _divide_market(tally, of, m, d, {t: (w[t], g[t]) for t in shares[m.key]}, {t: (w[t], g[t]) for t in funds[m.key]})
        dates.append(d)
        tallies.append(tally)
        returns.append([(sum(float(x[1]) for x in s["held"].values()) - float(s["costs"]) - float(s["taxes"])) / float(s["before"]) for s in (a, b)])
        weights.append({t: float(v[0]) / float(a["before"]) for t, v in a["held"].items() if t in of.of_share and of.market_of_fund(t) is None})
    return _collect(dates, tallies, weights, pd.DataFrame(returns, index=pd.DatetimeIndex(dates), columns=["account", "reference"]))


def _divide_market(
    tally: _Tally, of: _Markets, m: MarketData, day: pd.Timestamp, shares: Mapping[str, Tuple[float, float]], funds: Mapping[str, Tuple[float, float]]
) -> None:
    """Add what the holdings of one market brought on one day: ``shares`` and ``funds`` are ticker -> (weight, gain) against the reference."""
    if not shares and not funds:
        return
    bar = of.bar(m, day)
    if bar is None:                                     # closed: the shares have no new price, the funds may trade elsewhere
        tally.add("funds", sum(g for _, g in funds.values()))
        tally.add("not_divided", sum(g for _, g in shares.values()))
        return
    before, local = bar
    move = of.currency_move(m, before, day)
    known = {t: w for t, (w, _) in shares.items() if t in local.index}
    direct = pd.Series(known, dtype=float)
    tally.add("not_divided", sum(g for _, g in shares.values()))
    tally.add("not_divided", -float((direct * ((1.0 + local.reindex(direct.index)) * (1.0 + move) - 1.0)).sum()))
    inner = pd.Series(dtype=float)
    for t, (w, g) in funds.items():
        inside = of.inside(t, m, before)
        inside = inside[inside.index.isin(local.index)]
        total = float(inside.sum())
        if not total > 0.0:
            tally.add("not_divided", g)
            continue
        inside = inside / total
        tally.add("funds", g - w * ((1.0 + float((inside * local.reindex(inside.index)).sum())) * (1.0 + move) - 1.0))
        inner = inner.add(w * inside, fill_value=0.0)
    for part in (direct, inner):
        tally.add("currency", move * float((part * (1.0 + local.reindex(part.index))).sum()))
    tally.model(m, day, direct, inner, local)


def attribute_lists(record: Mapping[str, Any], data: AccountData) -> AccountAttribution:
    """
    Divide what the lists of the past earned against the indices of their markets (:func:`~factorlab.portfolio.account.picks.picks_record`).

    Every share is compared with its own market in the same currency, so there is no part for the exchange rates, and
    ``markets`` only holds shares that move more or less than their index. The parts add up to ``net`` of the record.
    """
    daily: pd.DataFrame = record["daily"]
    held: pd.DataFrame = record.get("weights", pd.DataFrame())
    of = _Markets(data)
    tickers = {m.key: [t for t in held.columns if of.of_share[str(t)] is m] for m in data.markets}
    tallies, weights = [], []
    for d in daily.index:
        tally, row = _Tally(), held.loc[d]
        tally.add("costs", float(daily.at[d, "net"] - daily.at[d, "gross"] + record["dividend_tax"].at[d]))
        tally.add("taxes", -float(record["dividend_tax"].at[d]))
        for m in data.markets:
            direct = row[tickers[m.key]]
            direct = direct[direct != 0.0].astype(float)
            bar = of.bar(m, d)
            if bar is None or not len(direct):
                continue
            index = -float(direct.sum()) * m.index_ret_weights(d)
            tally.model(m, d, direct, index[index != 0.0], bar[1])
        tallies.append(tally)
        weights.append({str(t): float(v) for t, v in row.items() if v != 0.0})
    return _collect(list(daily.index), tallies, weights, None)


def _collect(dates: Sequence[pd.Timestamp], tallies: Sequence[_Tally], weights: Sequence[Mapping[str, float]], returns: Optional[pd.DataFrame]) -> AccountAttribution:
    index = pd.DatetimeIndex(dates)

    def frame(rows: List[Dict[Any, float]]) -> pd.DataFrame:
        out = pd.DataFrame.from_records([{}] * len(rows), index=index) if not any(rows) else pd.DataFrame(rows, index=index)
        return out.fillna(0.0)

    factors = frame([t.factors for t in tallies])
    if len(factors.columns):
        factors.columns = pd.MultiIndex.from_tuples(factors.columns, names=["group", "factor"])
    held = frame([dict(w) for w in weights])
    return AccountAttribution(
        parts=pd.DataFrame([t.parts for t in tallies], index=index, columns=list(PARTS), dtype=float),
        returns=returns,
        factors=factors,
        shares=frame([t.shares for t in tallies]).reindex(columns=held.columns).fillna(0.0),
        weights=held,
        split_error=pd.Series(np.sqrt([t.variance for t in tallies]), index=index, dtype=float),
    )
