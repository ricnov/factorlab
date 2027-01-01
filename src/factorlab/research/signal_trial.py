"""
Signals on trial: a record of what a signal earns on data nobody had when it was chosen.

A signal that was found on the last ten years cannot be judged on them again. :class:`SignalTrial` follows it on paper
from a fixed month on, by a rule that is written down before the first list counts, and keeps the record in one JSON file.
It places no order and feeds no forecast.

The rule
--------
At the last session of each month the candidates are ranked by the signal, with what was public on that day. The list is
bought at the close of the next session and held for three months; one third of the money is renewed each month (all
three thirds start with the first list). Two things are measured on each day:

* **the ranking**: every candidate weighted by its rank less the mean rank, one unit long and one unit short, without a bet on
  the market (orthogonal to the betas of the year before), before costs
  (:func:`~factorlab.research.paper_portfolio.score_portfolio_weights`). It uses all candidates and therefore needs
  the least time to show whether the signal says anything. It is a measure, not something to buy;
* **the buyer**: the best fifth with equal weights, long only, after costs, less all candidates with equal weights.

The verdicts
------------
Both come from the ranking, as bets at fair odds (:mod:`factorlab.research.anytime`), so reading the record every day does
not raise the chance of a false alarm. The observation of a day is the return of the ranking over its own volatility in
the 63 sessions before.

* ``works``: the stake against "it earns nothing or loses" has reached 20 times its start;
* ``weaker``: the same for the stake against "it is at least as strong as in the past that it was chosen on".

A Sharpe ratio of 1 needs about six years for that, one of 0.5 about 24 (``observations_to_decision``), and so does the
warning about a signal of which nothing is left. That is the price of new data.

What keeps the record honest
----------------------------
* A list is final with the first settled day it is held, and is never changed afterwards. Until then each run makes it again and takes
  the new one if that has all shares of the first and more, or comes from a later session of the month. A month in which nobody ran
  the script is filled in later by the same rule, from data that carry their publication dates, and marked ``late``.
* A day is settled ``SETTLE_SESSIONS`` sessions later, so that a repaired price or a missing one has shown, and then it stays.
* A share has left the market when its prices end, or when two downloads ``SETTLE_SESSIONS`` sessions apart lack it altogether.
  What an earlier run saw of its last days counts, so that a crash does not disappear with the company; a day nobody saw is not
  settled before that. The share is taken out at its last price and its money goes to the others.
* A day or a list for which many shares lack a price or a value points to a failed download: the record waits for a better one,
  for ``WAIT_SESSIONS`` sessions. After that the gap is taken as final: the day counts without those shares, the month without a
  list, and the third that was due keeps its shares. A source that does not answer at all is waited for as long as it takes.
* A record kept under another rule is refused: a changed rule needs a new record.

References
----------
* Jegadeesh, N. and Titman, S. (1993), "Returns to buying winners and selling losers", Journal of Finance 48(1), 65-91
  (overlapping lists).
* McLean, R. D. and Pontiff, J. (2016), "Does academic research destroy stock return predictability?", Journal of Finance
  71(1), 5-32 (returns of published signals are 26% lower out of sample and 58% lower after publication).
* Chan, L., Lakonishok, J. and Sougiannis, T. (2001), "The stock market valuation of research and development
  expenditures", Journal of Finance 56(6), 2431-2456.
* Chen, Y., Da, Z. and Huang, D. (2019), "Arbitrage trading: the long and the short of it", Review of Financial Studies
  32(4), 1608-1646.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Collection, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.data.sources.weights import SHARE_CLASSES
from factorlab.research.anytime import (
    betting_test,
    observations_to_decision,
    online_ebh_discoveries,
    retirement_betting_test,
)
from factorlab.research.paper_portfolio import EVIDENCE_CLIP_SIGMAS, EVIDENCE_VOL_MIN, EVIDENCE_VOL_WINDOW, score_portfolio_weights

__all__ = [
    "TrialData",
    "TrialSignal",
    "SignalTrial",
    "FundHoldingsScore",
    "best_fifth",
    "holdings_quarter",
    "rd_to_market_score",
    "default_signals",
]

SETTLE_SESSIONS = 5
#: How long the record waits for a better download before a gap is taken as final.
WAIT_SESSIONS = 21
THIRDS = 3
MIN_CANDIDATES = 25
#: Largest share of the candidates that may lack a price on a day before the day counts as a failed download.
MAX_MISSING = 0.05
#: Smallest number of candidates with a value, as a share of the list before.
MIN_OF_USUAL = 0.8
BETA_SESSIONS = 252
LEVEL = 0.05
_ANNUAL = float(np.sqrt(252.0))
_BOOKS = ("best", "all", "ranking")


class _Gap(ValueError):
    """The download of the day lacks much of what a list or a day needs."""


# ------------------------------------------------------------------------------------------------------------- inputs
@dataclass
class TrialData:
    """
    What a trial reads, dates x tickers.

    ``ret`` daily total returns; ``cap`` market values of the companies; ``members`` the function date -> candidates on it;
    ``fields`` further tables a signal needs (``rd_expense``; ``close_unadj``, the price as traded, and ``class_cap``, the
    market value of the share class alone). Each row may hold only what was public on its day.
    """

    ret: pd.DataFrame
    cap: pd.DataFrame
    members: Callable[[pd.Timestamp], Iterable[str]]
    fields: Dict[str, pd.DataFrame] = field(default_factory=dict)

    @classmethod
    def from_panel(cls, panel: pd.DataFrame, members: Callable[[pd.Timestamp], Iterable[str]],
                   fields: Sequence[str] = ("rd_expense", "close_unadj")) -> "TrialData":
        """
        From an equity panel indexed by ``(date, ticker)`` with ``ret`` and ``mkt_cap``. ``fields`` it lacks are left out.

        ``mkt_cap`` holds the whole company in each row of a company with two share classes
        (:data:`~factorlab.data.sources.weights.SHARE_CLASSES`). That is right for its research spending; for the shares that
        funds hold of one class it is divided by the number of classes.
        """
        def wide(column: str) -> pd.DataFrame:
            out = pd.to_numeric(panel[column], errors="coerce").astype("float64").unstack(level=1).sort_index()
            return out.rename(columns=str)

        cap = wide("mkt_cap")
        owner = pd.Series([SHARE_CLASSES.get(t, t) for t in cap.columns], index=cap.columns)
        class_cap = cap.copy()
        for _, both in owner[owner.duplicated(keep=False)].groupby(owner):
            class_cap[both.index] = cap[both.index].div(cap[both.index].notna().sum(axis=1).where(lambda n: n > 0), axis=0)
        return cls(wide("ret"), cap, members, {**{c: wide(c) for c in fields if c in panel.columns}, "class_cap": class_cap})

    def candidates(self, day: pd.Timestamp) -> pd.Index:
        """Members on ``day`` that have a return on it."""
        listed = self.ret.columns[self.ret.loc[day].notna().to_numpy()]
        return listed[listed.isin([str(t) for t in self.members(day)])]


@dataclass(frozen=True)
class TrialSignal:
    """
    One signal and what is claimed for it.

    ``score(data, day)`` gives a value for each ticker, high = expected to do well, from what was public on ``day``.
    ``first`` is the month of the first list that counts: the one after the rule was written down. What the rule gave in the years
    the signal was chosen on (``past_years``): ``past_sharpe``, the yearly Sharpe ratio of its ranking; ``past_ranking``, the yearly
    return of the ranking; ``past_buyer``, the yearly gain of its best fifth after costs. ``elsewhere`` says what is known of it from
    years or markets it was not chosen on. ``rule`` names the definition: a record kept under another one is refused.
    """

    key: str
    label: str
    note: str
    score: Callable[[TrialData, pd.Timestamp], pd.Series]
    past_sharpe: float
    past_ranking: float
    past_buyer: float
    past_years: str
    first: str
    rule: str = "1"
    elsewhere: str = ""


def best_fifth(score: pd.Series, share: float = 0.2) -> pd.Series:
    """Equal weights of the best ``share`` of the values, summing to one. A tie at the border shares what is left."""
    s = score.dropna()
    need = share * len(s)
    cut = np.sort(s.to_numpy())[::-1][min(int(np.ceil(need - 1e-9)) - 1, len(s) - 1)]
    above, border = s > cut, s == cut
    w = above.astype(float) + border.astype(float) * (need - above.sum()) / border.sum()
    return (w / w.sum())[w > 0.0]


def _cost(cap: pd.Series) -> pd.Series:
    """Cost of an order as a share of its value: 0.15% from 10 billion of market value, 0.20% from 2 billion, 0.40% below."""
    return pd.Series(np.where(cap >= 1e10, 0.0015, np.where(cap >= 2e9, 0.0020, 0.0040)), index=cap.index)


def _betas(data: TrialData, day: pd.Timestamp, candidates: pd.Index) -> pd.Series:
    """Beta of each candidate to the average candidate over the ``BETA_SESSIONS`` sessions to ``day``; missing with less than half of them."""
    r = data.ret.loc[:day, candidates].iloc[-BETA_SESSIONS:]
    market = r.mean(axis=1)
    known = r.notna()
    m = known.mul(market, axis=0).where(known)
    n = known.sum()
    cov = (r * m).mean() - r.mean() * m.mean()
    var = (m * m).mean() - m.mean() ** 2
    return (cov / var).where((n >= BETA_SESSIONS // 2) & (var > 0.0))


# ------------------------------------------------------------------------------------------------------------- the two signals
def rd_to_market_score(data: TrialData, day: pd.Timestamp) -> pd.Series:
    """Research spending of the last four quarters over the market value of the company; missing for companies that report none."""
    if "rd_expense" not in data.fields:
        raise ValueError("the companies' reports to the SEC are missing (set SEC_USER_AGENT)")
    spend = data.fields["rd_expense"].loc[day]
    return (spend.where(spend > 0.0) / data.cap.loc[day].where(lambda c: c > 0.0)).dropna()


def holdings_quarter(day: Any) -> pd.Timestamp:
    """
    The quarter whose fund holdings a list made at the end of the month of ``day`` uses: the latest that ended three months
    before. The reports are due 45 days after a quarter, and the SEC's file with all of them came 2 to 14 days after the end
    of February, May, August and November in 2024 to 2026: too late for a list of that month, in time for the next.
    """
    month = pd.Period(pd.Timestamp(day), freq="M") - 3
    return pd.offsets.QuarterEnd(startingMonth=12).rollback(month.to_timestamp(how="end").normalize())


class FundHoldingsScore:
    """
    Share of a company held by focused managers, less what the same managers held on average over the four quarters before
    (``abnormal_fund_ownership``, :mod:`factorlab.data.sources.sec_13f`), for the quarter of :func:`holdings_quarter`.

    Only the candidates of the day are read. Which managers are focused depends on what they trade among the stocks that are read,
    so with other stocks in the download the list would be another one.

    Reads five quarters of the SEC's Form 13F files (about 100 MB each, kept in the cache) and the fails-to-deliver files that
    tell which security number belongs to which ticker. ``clients`` can be handed in for tests.
    """

    QUARTERS = 5

    def __init__(self, holdings_client: Any = None, fails_client: Any = None):
        self._clients = (holdings_client, fails_client)

    def __call__(self, data: TrialData, day: pd.Timestamp) -> pd.Series:
        from factorlab.data.sources._http import DataSourceError
        from factorlab.data.sources.sec_13f import Sec13FClient, filing_deadline_13f, fund_books, fund_ownership_table
        from factorlab.data.sources.sec_fails import SecFailsClient, match_cusips

        if "close_unadj" not in data.fields or "class_cap" not in data.fields:
            raise ValueError("the prices as traded or the market values are missing")
        holdings_client, fails_client = self._clients
        holdings_client = holdings_client if holdings_client is not None else Sec13FClient()
        fails_client = fails_client if fails_client is not None else SecFailsClient()
        quarter = holdings_quarter(day)
        deadline = filing_deadline_13f(quarter)
        first = quarter - pd.offsets.QuarterEnd(self.QUARTERS - 1)
        if holdings_client.sets()["end"].max() < deadline:
            raise DataSourceError(f"the SEC has not published the holdings of the quarter to {quarter.date()} yet")
        begin, stocks = first - pd.Timedelta(days=100), data.candidates(day)
        traded = _long(data.fields["close_unadj"].loc[begin:day], stocks).rename("close_unadj")
        numbers = match_cusips(fails_client.fails(begin, deadline), traded)
        filings, positions = holdings_client.reports(first + pd.Timedelta(days=1), deadline, numbers["cusip"].unique())
        panel = traded.to_frame().join(_long(data.fields["class_cap"].loc[begin:day], stocks).rename("mkt_cap"))
        table = fund_ownership_table(fund_books(filings, positions, numbers, panel))
        if quarter not in table.index.get_level_values(0):
            raise DataSourceError(f"no report on the quarter to {quarter.date()} was found")
        now = table.loc[quarter]
        more = (now["fund_ownership"] - now["fund_ownership_usual"]).dropna()
        return pd.Series(more.to_numpy(), index=more.index.astype(str))


def _long(table: pd.DataFrame, stocks: pd.Index) -> pd.Series:
    """The columns ``stocks`` of a table of dates x tickers as one column with two index levels, without gaps."""
    return table.reindex(columns=stocks).rename_axis(index="date", columns="ticker").stack(future_stack=True).dropna()


def default_signals() -> Tuple[TrialSignal, ...]:
    """
    The two signals of the daily script. Their past is this same rule run over the S&P 500 of each day from January 2015 to
    11 December 2026 (``docs/signals_on_trial.md``).
    """
    return (
        TrialSignal(
            "rd_to_market", "Research spending against market value",
            "companies that spend much on research for what the market pays for them",
            rd_to_market_score, past_sharpe=0.68, past_ranking=0.058, past_buyer=0.037, past_years="2015 to 2026", first="2026-12",
            elsewhere="good: outside the United States much research earned 4.6% a year more than little, 1986 to 2025",
        ),
        TrialSignal(
            "abnormal_fund_ownership", "Active funds hold more than usual",
            "companies of which hedge-fund-like managers hold more than they did over the year before",
            FundHoldingsScore(), past_sharpe=0.94, past_ranking=0.030, past_buyer=0.015, past_years="2015 to 2026", first="2026-12",
            elsewhere="bad: the ranking lost 0.5% to 0.9% a year from October 2000 to December 2014",
        ),
    )


# ------------------------------------------------------------------------------------------------------------- the record
class SignalTrial:
    """
    The record of one or more signals from their first list on.

    :meth:`advance` makes the lists that are due and moves the record to the last session of the data; :meth:`report` says where
    each signal stands. ``to_dict`` and :meth:`load` keep it.
    """

    VERSION = 1

    def __init__(self, signals: Sequence[TrialSignal]):
        self.signals = {s.key: s for s in signals}
        self.state: Dict[str, Dict[str, Any]] = {s.key: self._empty(s) for s in signals}
        self.now: Dict[str, Dict[str, Any]] = {}
        self.problems: Dict[str, str] = {}

    @staticmethod
    def _empty(signal: TrialSignal) -> Dict[str, Any]:
        return {"rule": signal.rule, "first": signal.first, "lists": {}, "preview": None, "last": None, "days": [],
                **{book: [{} for _ in range(THIRDS)] for book in _BOOKS}, "seen": {}, "absent": {}, "waits": {}, "left": []}

    @classmethod
    def load(cls, path: Union[str, Path], signals: Sequence[TrialSignal]) -> "SignalTrial":
        """Read the record at ``path``, or open a new one. Signals of the file that are not in ``signals`` are kept as they are."""
        out, source = cls(signals), Path(path)
        if not source.exists():
            return out
        try:
            raw = json.loads(source.read_text(encoding="utf-8"))
            version, states = raw["version"], raw["signals"]
            whole = all(set(cls._empty(s)) <= set(states[s.key]) for s in signals if s.key in states)
        except (ValueError, KeyError, TypeError, AttributeError):
            version, states, whole = None, {}, False
        if not whole:
            raise ValueError(f"The record {source} cannot be read. Put back a copy of it, or move the file away to start again.")
        if version != cls.VERSION:
            raise ValueError(f"{source} was written by another version of the trial. Move the file away to start again.")
        for key, state in states.items():
            if key in out.signals and (state["rule"], state["first"]) != (out.signals[key].rule, out.signals[key].first):
                raise ValueError(f"The record of {key} in {source} was kept under another rule. Move the file away to start again: "
                                 "a record with changing rules proves nothing.")
            out.state[key] = state
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {"version": self.VERSION, "signals": self.state}

    # ---------------------------------------------------------------------------------------------- moving on
    def advance(self, data: TrialData, today: Any = None) -> Dict[str, str]:
        """
        Make the lists that are due and move every signal to the last session of ``data``.

        ``today`` is the day of the run, kept with each list (default: now). Returns what went wrong, by signal; such a signal
        waits where it is, and the next run goes on from there.
        """
        priced = data.ret.notna().sum(axis=1)
        sessions = pd.DatetimeIndex(data.ret.index[(priced > 0.1 * priced.max()).to_numpy()])         # a few prices on a holiday make no session
        today = pd.Timestamp.now().normalize() if today is None else pd.Timestamp(today).normalize()
        self.problems, self.now = {}, {}
        for key, signal in self.signals.items():
            state = copy.deepcopy(self.state[key])
            try:                              # an error in one signal must stop neither the other nor the orders of the day
                problem = self._make_lists(signal, state, data, sessions, today)
                self._note_absent(state, data, sessions)
                waits = self._move(state, data, sessions, len(sessions) - SETTLE_SESSIONS)
                self._keep_seen(state, data, sessions)
                now = copy.deepcopy(state)
                waits_now = self._move(now, data, sessions, len(sessions), settle=False)
            except Exception as exc:
                self.problems[key] = _words(exc)
                continue
            self.state[key], self.now[key] = state, now
            if problem or waits or waits_now:
                self.problems[key] = problem or waits or waits_now
        return dict(self.problems)

    # ............................................................................................... lists
    def _make_lists(self, signal: TrialSignal, state: Dict[str, Any], data: TrialData, sessions: pd.DatetimeIndex, today: pd.Timestamp) -> str:
        """Add the lists that are due, or the preview while none is. Returns why one could not be made, if so."""
        months, lists = sessions.to_period("M"), state["lists"]
        over = months.unique()[:-1]                                       # a month is over when the next one has a session
        begun = pd.Period(max([signal.first, *lists]), freq="M")
        last_day = {str(m): sessions[months == m][-1] for m in over if m >= begun - 1}
        waited: Optional[str] = None                                      # since when, if a month had to be left out in this run
        for month in [str(m) for m in over if m >= begun]:
            held, day = lists.get(month), last_day[month]
            if held is not None and not ("ranks" in held and self._unused(state, month)):
                continue
            if waited is not None:                                        # the same gap: its months do not wait one after the other
                state["waits"].setdefault(f"list {month}", max(waited, f"{sessions[sessions > day][0].date()}"))
            try:
                made = self._list(signal, state, data, day, sessions, today)
            except Exception as exc:
                if held is not None:                                      # only a second look: the first list stands
                    continue
                if not isinstance(exc, _Gap) or self._patient(state, f"list {month}", sessions):
                    return _words(exc)
                lists[month] = {"on": f"{day.date()}", "made": f"{today.date()}", "skipped": f"{exc}"}
                waited = state["waits"].pop(f"list {month}")
                continue
            # a share the first list has and the second lacks may have left since: its last days must not disappear
            if held is None or (set(held["ranks"]) <= set(made["ranks"]) and (held["on"], len(held["ranks"])) < (made["on"], len(made["ranks"]))):
                lists[month] = made
            state["waits"].pop(f"list {month}", None)
            state["preview"] = None
        if not _made(state) and len(over) and (state["preview"] is None or state["preview"]["month"] != str(over[-1])):
            month = str(over[-1])
            day = sessions[months == over[-1]][-1]
            state["preview"] = {"month": month, **self._list(signal, state, data, day, sessions, today)}
        return ""

    @staticmethod
    def _unused(state: Mapping[str, Any], month: str) -> bool:
        """True until a settled day has used the list of ``month``."""
        return state["last"] is None or pd.Period(state["last"], freq="M") <= pd.Period(month, freq="M")

    @staticmethod
    def _patient(state: Dict[str, Any], what: str, sessions: pd.DatetimeIndex) -> bool:
        """True while a gap may still be filled by a better download: for ``WAIT_SESSIONS`` sessions from the first run that met it."""
        since = pd.Timestamp(state["waits"].setdefault(what, f"{sessions[-1].date()}"))
        return int((sessions > since).sum()) < WAIT_SESSIONS

    @staticmethod
    def _list(signal: TrialSignal, state: Mapping[str, Any], data: TrialData, day: pd.Timestamp, sessions: pd.DatetimeIndex, today: pd.Timestamp) -> Dict[str, Any]:
        """The list of ``day``. It is not made from a download that left out much of what it needs."""
        candidates, members = data.candidates(day), {str(t) for t in data.members(day)}
        missing = sorted(members - set(candidates))
        if len(missing) > MAX_MISSING * len(members):
            raise _Gap(f"{len(missing)} of {len(members)} candidates have no price on {day.date()}")
        score = signal.score(data, day)
        score = score.reindex(candidates).dropna()
        made = _made(state)
        earlier = made[max(made)] if made else state["preview"]
        usual = len(earlier["ranks"]) if earlier else 0
        if len(score) < max(MIN_CANDIDATES, MIN_OF_USUAL * usual):
            raise _Gap(f"only {len(score)} candidates have a value on {day.date()}" + (f", {usual} had one in the list before" if usual else ""))
        rank = ((score.rank() - 0.5) / len(score)).sort_values(ascending=False)
        betas = _betas(data, day, candidates)
        return {"on": f"{day.date()}", "made": f"{today.date()}", "late": bool((sessions > day).sum() > SETTLE_SESSIONS), "missing": missing,
                "ranks": {str(t): round(float(v), 5) for t, v in rank.items()},
                "betas": {str(t): round(float(betas[t]), 3) if np.isfinite(betas[t]) else None for t in rank.index}}

    # ............................................................................................... shares that the download lacks
    @staticmethod
    def _followed(state: Mapping[str, Any]) -> Set[str]:
        """The shares of the books and of the lists that are not used up yet."""
        made = _made(state)
        return {t for part in state["all"] for t in part} | {t for m in sorted(made)[-THIRDS:] for t in made[m]["ranks"]}

    @staticmethod
    def _note_absent(state: Dict[str, Any], data: TrialData, sessions: pd.DatetimeIndex) -> None:
        """Remember since which session the downloads lack a share altogether, and forget it when it is back."""
        here = set(data.ret.columns[data.ret.notna().any().to_numpy()])
        since = f"{sessions[-1].date()}"
        state["absent"] = {t: state["absent"].get(t, since) for t in sorted(SignalTrial._followed(state) - here)}

    @staticmethod
    def _keep_seen(state: Dict[str, Any], data: TrialData, sessions: pd.DatetimeIndex) -> None:
        """Keep the returns of the days that are not settled yet: what is known of a share when a later download lacks it."""
        made = _made(state)
        if not made:
            return
        settled, held = state["last"] or made[min(made)]["on"], pd.Index(sorted(SignalTrial._followed(state)))
        seen = {d: row for d, row in state["seen"].items() if d > settled}
        for day in sessions[sessions > pd.Timestamp(settled)]:
            row = data.ret.loc[day].reindex(held).dropna()
            seen[f"{day.date()}"] = {**seen.get(f"{day.date()}", {}), **{str(t): round(float(v), 6) for t, v in row.items()}}
        state["seen"] = seen

    def _returns(self, state: Dict[str, Any], data: TrialData, sessions: pd.DatetimeIndex, p: int, settle: bool) -> Tuple[pd.Series, Collection[str], str]:
        """
        Returns of the followed shares on session ``p``, those that have left the market by then, and why the day has to wait.

        A share without a return is one whose prices end (it has left), one that the whole download lacks (it has left when an
        earlier download, long enough ago, lacked it too), or one with a gap: its next return covers the days of the gap. It has not
        left while an earlier run saw a return of this day or of a later one.
        """
        day = sessions[p]
        held = pd.Index(sorted({t for book in ("all", "ranking") for part in state[book] for t in part}))
        r = data.ret.loc[day].reindex(held)
        lacking = r.index[r.isna()]
        if len(lacking) <= MAX_MISSING * len(held):
            state["waits"].pop("prices", None)
        elif self._patient(state, "prices", sessions):
            return r, (), f"{len(lacking)} of {len(held)} candidates have no price on {day.date()}"
        table = data.ret.reindex(columns=lacking)                          # by date: the table may have rows that are no sessions
        ends, starts = table.loc[day:].isna().all(), table.loc[:day].isna().all()
        seen, later, gone = {}, set(), set()
        for d, row in sorted(state["seen"].items()):
            if d > f"{day.date()}":
                later |= set(row)
            elif d > (state["last"] or ""):                               # also a session that today's download lacks
                seen.update({t: (1.0 + seen.get(t, 0.0)) * (1.0 + v) - 1.0 for t, v in row.items() if t in r.index})
        for t in lacking:
            r[t] = seen.get(t, 0.0) if ends[t] or starts[t] else 0.0      # else its next return covers this day
            if settle and ends[t] and t not in seen and t not in later:
                if t in state["absent"] and int((sessions > pd.Timestamp(state["absent"][t])).sum()) < SETTLE_SESSIONS:
                    return r, (), "wait"                                  # settled once a second download has shown whether it is back
                gone.add(t)
        return r, gone, ""

    # ............................................................................................... days
    def _move(self, state: Dict[str, Any], data: TrialData, sessions: pd.DatetimeIndex, end: int, settle: bool = True) -> str:
        """Move ``state`` over the sessions before position ``end``. Returns why it had to wait, if it did."""
        made = _made(state)
        if not made:
            return ""
        months, first_month = sessions.to_period("M"), pd.Period(min(made), freq="M")
        if state["last"] is None:
            start = int(np.searchsorted(months.asi8, first_month.ordinal, side="right"))       # the first session of the next month
        else:
            if pd.Timestamp(state["last"]) not in sessions and self._patient(state, "session", sessions):
                return f"the session of {state['last']} is missing in today's prices"
            start = int(np.searchsorted(sessions, pd.Timestamp(state["last"]), side="right"))
        for p in range(start, end):
            day = sessions[p]
            before = pd.Period(state["last"], freq="M") if state["last"] is not None else first_month
            renew = months[p] != before
            due = [str(m) for m in pd.period_range(before, months[p] - 1, freq="M")] if renew else []
            if any(m not in state["lists"] for m in due):
                return f"the list of {next(m for m in due if m not in state['lists'])} is missing"
            row: List[Any] = [f"{day.date()}", 0.0, None, 0.0, 0.0]            # the first purchase: costs, no return yet
            if state["last"] is not None:
                r, gone, waits = self._returns(state, data, sessions, p, settle)
                if waits:
                    return "" if waits == "wait" else waits
                state["left"] += [[f"{day.date()}", t] for t in sorted(gone)]
                for part in state["ranking"]:
                    _take_out(part, gone)
                ranking, x = self._ranking(state, data, sessions, p, r)
                row = [f"{day.date()}", ranking, x, float(np.mean([_earn(part, r, gone) for part in state["best"]])),
                       float(np.mean([_earn(part, r, gone) for part in state["all"]]))]
            for month in due:
                if month in made:
                    row[3] -= self._renew(state, made[month], (pd.Period(month, freq="M") - first_month).n, data, sessions[p - 1])
            state["days"].append([v if v is None or isinstance(v, str) else round(float(v), 8) for v in row])
            state["last"] = f"{day.date()}"
            state["waits"].pop("session", None)
        return ""

    @staticmethod
    def _ranking(state: Dict[str, Any], data: TrialData, sessions: pd.DatetimeIndex, p: int, r: pd.Series) -> Tuple[float, Optional[float]]:
        """Return of the ranking on session ``p``, and the same over its volatility in the sessions before, cut at eight of them."""
        w = pd.concat([pd.Series(part, dtype=float) for part in state["ranking"]], axis=1).sum(axis=1).reindex(r.index).fillna(0.0) / THIRDS
        value = float(w @ r)
        past = data.ret.reindex(columns=r.index).loc[sessions[max(p - EVIDENCE_VOL_WINDOW, 0):p]].fillna(0.0).to_numpy() @ w.to_numpy()
        vol = float(np.std(past, ddof=1)) if len(past) >= EVIDENCE_VOL_MIN else 0.0
        return value, float(np.clip(value / vol, -EVIDENCE_CLIP_SIGMAS, EVIDENCE_CLIP_SIGMAS)) if vol > 0.0 else None

    @staticmethod
    def _renew(state: Dict[str, Any], made: Mapping[str, Any], number: int, data: TrialData, day: pd.Timestamp) -> float:
        """Put a list into its third (into all of them the first time, ``number`` 0). Returns the cost over all thirds."""
        ranks = pd.Series(made["ranks"], dtype=float)
        best, everyone = best_fifth(ranks), pd.Series(1.0 / len(ranks), index=ranks.index)
        ranking = score_portfolio_weights(ranks, pd.Series(made["betas"], dtype=float))
        fee = 0.0
        for third in range(THIRDS) if number == 0 else (number % THIRDS,):
            old = pd.Series(state["best"][third], dtype=float)
            names = old.index.union(best.index)
            change = (best.reindex(names).fillna(0.0) - old.reindex(names).fillna(0.0)).abs()
            fee += float(change @ _cost(data.cap.loc[:day].iloc[-WAIT_SESSIONS:].reindex(columns=names).ffill().iloc[-1]))
            for book, w in zip(_BOOKS, (best, everyone, ranking)):
                state[book][third] = {str(t): float(v) for t, v in w.items()}
        return fee / THIRDS

    # ---------------------------------------------------------------------------------------------- reading
    def days(self, key: str, settled: bool = False) -> pd.DataFrame:
        """
        One row for each day of a signal: ``ranking`` (its return), ``x`` (the same over its volatility before), ``best`` (the best
        fifth after costs) and ``all`` (every candidate). ``settled=True`` leaves out the last sessions, which may still change.
        """
        state = self.state[key] if settled or key not in self.now else self.now[key]
        out = pd.DataFrame(state["days"], columns=["date", "ranking", "x", "best", "all"])
        return out.assign(date=pd.to_datetime(out["date"])).set_index("date").astype(float)

    def latest(self, key: str) -> Optional[Dict[str, Any]]:
        """The list in use, or the preview before the first one counts (``counts`` says which)."""
        state, made = self.state[key], _made(self.state[key])
        if made:
            return {**made[max(made)], "month": max(made), "counts": True}
        return {**state["preview"], "counts": False} if state["preview"] else None

    def evidence(self, key: str) -> Dict[str, Any]:
        """
        Where a signal stands, from settled days.

        ``odds`` and ``best_odds`` are what one unit staked against "it earns nothing or loses" is worth now and was worth at its
        highest, ``best_odds_weaker`` the highest of the stake against "at least as strong as in the past". A stake that has once reached
        ``1 / LEVEL`` gives the ``verdict`` ``works``, ``weaker`` or ``works, but weaker``; else it is ``open``. ``sharpe`` is the yearly
        Sharpe ratio of the ranking so far, ``years`` the length of the record, ``years_needed`` how long the first verdict takes from the
        start if the past is right and ``years_if_half`` if the signal is half as strong.
        """
        signal = self.signals[key]
        x = self.days(key, settled=True)["x"].dropna() / EVIDENCE_CLIP_SIGMAS
        claimed = signal.past_sharpe / _ANNUAL / EVIDENCE_CLIP_SIGMAS
        viability = max(0.25 * claimed, 1e-4) if claimed > 0.0 else 0.0
        years = float(observations_to_decision(signal.past_sharpe, 1.0, LEVEL))
        out: Dict[str, Any] = {
            "days": int(len(x)),
            "odds": 1.0,
            "best_odds": 1.0,
            "best_odds_weaker": 1.0,
            "retirement_odds": 1.0,
            "best_odds_retirement": 1.0,
            "retired": False,
            "verdict": "open",
            "sharpe": float("nan"),
            "years": len(x) / 252.0,
            "years_needed": years,
            "years_if_half": 4.0 * years,
        }
        if len(x):
            works = betting_test(x, 0.0, -1.0, 1.0, alternative="greater", alpha=LEVEL)
            weaker = betting_test(x, claimed, -1.0, 1.0, alternative="less", alpha=LEVEL)
            retire = retirement_betting_test(x, viability, -1.0, 1.0, alpha=LEVEL)
            words = [w for w, yes in (("works", works.rejected), ("weaker", weaker.rejected)) if yes]
            out.update(
                odds=float(works.e_value),
                best_odds=float(works.max_e_value),
                best_odds_weaker=float(weaker.max_e_value),
                retirement_odds=float(retire.e_value),
                best_odds_retirement=float(retire.max_e_value),
                retired=bool(retire.rejected),
                verdict=", but ".join(words) or "open",
                sharpe=float(x.mean() * EVIDENCE_CLIP_SIGMAS * _ANNUAL),
            )
        return out

    def discoveries(self, alpha: float = LEVEL, n_slots: Optional[int] = None) -> pd.DataFrame:
        """
        Anytime-valid e-BH false-discovery-rate table across all tracked signals in this trial
        (:func:`~factorlab.research.anytime.online_ebh_discoveries`).
        """
        e_map = {key: float(self.evidence(key)["odds"]) for key in self.signals}
        return online_ebh_discoveries(e_map, alpha=alpha, n_slots=n_slots)

    def places(self, key: str, tickers: Iterable[str]) -> pd.Series:
        """Place of each ticker in the list in use: 1 is the best of all candidates, 0 the worst, missing without a value."""
        now = self.latest(key)
        ranks = pd.Series(now["ranks"], dtype=float) if now else pd.Series(dtype=float)
        return ranks.reindex([str(t) for t in tickers])

    def report(self, picks: Sequence[str] = (), names: Optional[Mapping[str, str]] = None, top: int = 10) -> Dict[str, Any]:
        """
        What a page needs: ``table`` with one column for each signal, ``lists`` with a sentence on the highest ``top`` names of each
        and on where today's ``picks`` stand in it, ``problems`` with what kept a signal from moving on, and ``evidence``.
        """
        names, level = names or {}, f"{1.0 / LEVEL:.0f}"
        words = {"open": "none yet", "works": "works", "weaker": "weaker than in the past", "works, but weaker": "works, but weaker than in the past"}
        columns, lists, evidence = {}, [], {k: self.evidence(k) for k in self.signals}
        for key, signal in self.signals.items():
            now, e, d = self.latest(key), evidence[key], self.days(key)
            start = pd.Period(signal.first, freq="M").strftime("%B %Y")

            def gain(values: pd.Series, past: float) -> str:
                so_far = "" if values.empty else f"{values.sum() * 100:+.1f}% in all, " + (f"{values.mean() * 25200:+.1f}% a year, " if len(values) >= 252 else "")
                return f"{so_far}in the past {past * 100:+.1f}% a year"

            columns[signal.label] = {
                "Followed since": f"{d.index[0].date()}" if len(d) else f"the list of the end of {start}",
                "Ranking, before costs": gain(d["ranking"], signal.past_ranking),
                "Best fifth less average, after costs": gain(d["best"] - d["all"], signal.past_buyer),
                "In other years or markets": signal.elsewhere or "not tested",
                f"Evidence that it works ({level} needed)": f"{e['odds']:.1f}, at its highest {e['best_odds']:.1f}",
                f"Evidence that it is weaker than in the past ({level} needed)": f"at its highest {e['best_odds_weaker']:.1f}",
                "Verdict": words[e["verdict"]],
                "Years until a verdict": f"about {e['years_needed']:.0f} from the start if as good as {signal.past_years}, {e['years_if_half']:.0f} if half as good"
                                         + (f"; {e['years']:.1f} so far" if e["days"] else ""),
            }
            if now is None:
                continue
            best = [f"{names[t]} ({t})" if names.get(t, t) != t else t for t in list(now["ranks"])[:top]]
            text = (f"{signal.label}: {signal.note}. The {len(best)} highest of {len(now['ranks'])} on {now['on']}"
                    f"{'' if not now['counts'] else ' (filled in on ' + now['made'] + ')' if now['late'] else ''}"
                    f"{'' if now['counts'] else ' (a preview that does not count)'}, no advice to buy: {', '.join(best)}.")
            where = self.places(key, picks).dropna()
            if len(where):
                parts = [f"{', '.join(where.index[mask])} in the {part} fifth" for part, mask in (("highest", where > 0.8), ("lowest", where < 0.2)) if mask.any()]
                text += f" Of today's picks: {' and '.join(parts) if parts else 'none in the highest or the lowest fifth'}."
            absent = sorted(self.state[key]["absent"])
            if absent:
                text += f" Without a price in today's download: {', '.join(absent)}."
            state = self.state[key]
            left = [f"{t} ({d})" for d, t in state["left"] if pd.Timestamp(d) > pd.Timestamp(state["last"]) - pd.DateOffset(months=3)]
            if left:
                text += f" Taken out in the last three months because their prices ended: {', '.join(left)}."
            skipped = [f"{pd.Period(m, freq='M').strftime('%B %Y')} ({v['skipped']})" for m, v in state["lists"].items() if "skipped" in v]
            if skipped:
                text += f" Months without a list: {'; '.join(skipped)}."
            lists.append(text)
        problems = [f"{self.signals[k].label}: not moved on today, {text}. The next run goes on from there." for k, text in self.problems.items()]
        return {"table": pd.DataFrame(columns).rename_axis(""), "lists": lists, "problems": problems, "evidence": evidence}


def _made(state: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """The lists of a record without the months that had to be left out."""
    return {m: v for m, v in state["lists"].items() if "ranks" in v}


def _words(exc: BaseException) -> str:
    return f"{exc}" if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"


def _earn(book: Dict[str, float], r: pd.Series, gone: Collection[str]) -> float:
    """One day of a book of weights that drift with the prices. What has left the market goes to the others at its last price."""
    for t in [t for t in book if t in gone]:
        del book[t]
    total = sum(book.values())
    if total <= 0.0:
        return 0.0
    grown = {t: w / total * (1.0 + float(r[t])) for t, w in book.items()}
    gross = sum(grown.values())
    book.update({t: v / gross for t, v in grown.items()})
    return gross - 1.0


def _take_out(ranking: Dict[str, float], gone: Collection[str]) -> None:
    """The same for a long and a short side of one unit each."""
    left = [t for t in ranking if t in gone]
    for t in left:
        del ranking[t]
    if left:
        long, short = (sum(abs(w) for w in ranking.values() if sign * w > 0.0) for sign in (1.0, -1.0))
        ranking.update({t: w / (long if w > 0.0 else short) for t, w in ranking.items() if w != 0.0})
