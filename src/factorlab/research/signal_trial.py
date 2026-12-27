"""
Signals on trial: a record of what a signal earns on data nobody had when it was chosen.

A signal that was found on the last ten years cannot be judged on them again. :class:`SignalTrial` follows it on paper
from a fixed day on, by a rule that is written down before the first list counts, and keeps the record in one JSON file.
It places no order and feeds no forecast.

The rule
--------
At the last session of each month the candidates are ranked by the signal, with what was public on that day. The list is
bought at the close of the next session and held for three months; one third of the money is renewed each month (all
three thirds start with the first list). Two things are measured on each day:

* **the ranking**: every candidate weighted by its rank less the mean rank, one unit long and one unit short, before costs
  (:func:`~factorlab.research.paper_portfolio.score_portfolio_weights`). It uses all candidates and therefore needs
  the least time to show whether the signal says anything. It is a measure, not something to buy;
* **the buyer**: the best fifth with equal weights, long only, after costs, less all candidates with equal weights.

The verdicts
------------
Both come from the ranking, as bets at fair odds (:mod:`factorlab.research.anytime`), so reading the record every day does
not raise the chance of a false alarm. The observation of a day is the return of the ranking over its own volatility in
the 63 sessions before.

* ``works``: odds of 20 to 1 against "it earns nothing or loses";
* ``weaker``: odds of 20 to 1 against "it is at least as strong as in the past that it was chosen on".

A Sharpe ratio of 1 needs about six years for that, one of 0.5 about 24 (``observations_to_decision``). That is the price
of new data.

What keeps the record honest
----------------------------
* A list is never changed once it is made. A month in which nobody ran the script is filled in later by the same rule, from
  data that carry their publication dates, and marked ``late``.
* A day is settled ``SETTLE_SESSIONS`` sessions later, so that a repaired price or a missing one has shown, and then it stays.
* A share without a price until then has left the market: it is taken out at its last price and its money goes to the others. A
  day on which many shares lack a price or a value is a failed download: the record waits for a better one.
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
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.research.anytime import betting_test, observations_to_decision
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
THIRDS = 3
MIN_CANDIDATES = 25
#: Largest share of the candidates that may lack a price on a day before the day counts as a failed download.
MAX_MISSING = 0.05
#: Smallest number of candidates with a value, as a share of the list before.
MIN_OF_USUAL = 0.8
LEVEL = 0.05
_ANNUAL = float(np.sqrt(252.0))


# ------------------------------------------------------------------------------------------------------------- inputs
@dataclass
class TrialData:
    """
    What a trial reads, dates x tickers.

    ``ret`` daily total returns; ``cap`` market values; ``members`` the function date -> candidates on it; ``fields`` further
    tables a signal needs (``rd_expense``, ``close_unadj``). Each row may hold only what was public on its day.
    """

    ret: pd.DataFrame
    cap: pd.DataFrame
    members: Callable[[pd.Timestamp], Iterable[str]]
    fields: Dict[str, pd.DataFrame] = field(default_factory=dict)

    @classmethod
    def from_panel(cls, panel: pd.DataFrame, members: Callable[[pd.Timestamp], Iterable[str]],
                   fields: Sequence[str] = ("rd_expense", "close_unadj")) -> "TrialData":
        """From an equity panel indexed by ``(date, ticker)`` with ``ret`` and ``mkt_cap``. Fields it lacks are left out."""
        def wide(column: str) -> pd.DataFrame:
            out = pd.to_numeric(panel[column], errors="coerce").astype("float64").unstack(level=1).sort_index()
            return out.rename(columns=str)

        return cls(wide("ret"), wide("mkt_cap"), members, {c: wide(c) for c in fields if c in panel.columns})

    def candidates(self, day: pd.Timestamp) -> pd.Index:
        """Members on ``day`` that have a return on it."""
        listed = self.ret.columns[self.ret.loc[day].notna().to_numpy()]
        return listed[listed.isin([str(t) for t in self.members(day)])]


@dataclass(frozen=True)
class TrialSignal:
    """
    One signal and what is claimed for it.

    ``score(data, day)`` gives a value for each ticker, high = expected to do well, from what was public on ``day``.
    ``first`` is the month of the first list that counts: the one after the rule was written down. ``past_sharpe`` is the annual Sharpe ratio of its ranking, and ``past_buyer`` the yearly gain of its best fifth after
    costs, in the years the signal was chosen on. ``rule`` names the definition: a record kept under another one is refused.
    """

    key: str
    label: str
    note: str
    score: Callable[[TrialData, pd.Timestamp], pd.Series]
    past_sharpe: float
    past_buyer: float
    past_years: str
    first: str
    rule: str = "1"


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


# ------------------------------------------------------------------------------------------------------------- the two signals
def rd_to_market_score(data: TrialData, day: pd.Timestamp) -> pd.Series:
    """Research spending of the last four quarters over market value; missing for companies that report none."""
    if "rd_expense" not in data.fields:
        raise ValueError("the companies' reports from the SEC are missing (set SEC_USER_AGENT)")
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

    Reads five quarters of the SEC's Form 13F files (about 100 MB each, kept in the cache) and the fails-to-deliver files that
    tell which security number belongs to which ticker. ``clients`` can be handed in for tests.
    """

    QUARTERS = 5

    def __init__(self, holdings_client: Any = None, fails_client: Any = None):
        self._clients = (holdings_client, fails_client)
        self._done: Dict[pd.Timestamp, pd.Series] = {}

    def __call__(self, data: TrialData, day: pd.Timestamp) -> pd.Series:
        from factorlab.data.sources._http import DataSourceError
        from factorlab.data.sources.sec_13f import Sec13FClient, filing_deadline_13f, fund_books, fund_ownership_table
        from factorlab.data.sources.sec_fails import SecFailsClient, match_cusips

        if "close_unadj" not in data.fields:
            raise ValueError("the prices as traded are missing")
        quarter = holdings_quarter(day)
        if quarter not in self._done:
            holdings_client, fails_client = self._clients
            holdings_client = holdings_client if holdings_client is not None else Sec13FClient()
            fails_client = fails_client if fails_client is not None else SecFailsClient()
            deadline = filing_deadline_13f(quarter)
            first = quarter - pd.offsets.QuarterEnd(self.QUARTERS - 1)
            if holdings_client.sets()["end"].max() < deadline:
                raise DataSourceError(f"the SEC has not published the holdings of the quarter to {quarter.date()} yet")
            begin = first - pd.Timedelta(days=100)
            traded = data.fields["close_unadj"].loc[begin:day].stack().rename("close_unadj")
            numbers = match_cusips(fails_client.fails(begin, deadline), traded)
            filings, positions = holdings_client.reports(first + pd.Timedelta(days=1), deadline, numbers["cusip"].unique())
            panel = traded.to_frame().join(data.cap.loc[begin:day].stack().rename("mkt_cap"))
            books = fund_books(filings, positions, numbers, panel)
            table = fund_ownership_table(books)
            if quarter not in table.index.get_level_values(0):
                raise DataSourceError(f"no report on the quarter to {quarter.date()} was found")
            now = table.loc[quarter]
            more = (now["fund_ownership"] - now["fund_ownership_usual"]).dropna()
            self._done[quarter] = pd.Series(more.to_numpy(), index=more.index.astype(str))
        return self._done[quarter]


def default_signals() -> Tuple[TrialSignal, ...]:
    """
    The two signals of the daily script. Their past is this same rule run over the S&P 500 of each day from January 2015 to
    11 December 2026 (``docs/signals_on_trial.md``).
    """
    return (
        TrialSignal(
            "rd_to_market", "Research spending against market value",
            "companies that spend much on research for what the market pays for them",
            rd_to_market_score, past_sharpe=0.62, past_buyer=0.040, past_years="2015 to 2026", first="2026-12",
        ),
        TrialSignal(
            "abnormal_fund_ownership", "Active funds hold more than usual",
            "companies of which hedge-fund-like managers hold more than they did over the year before",
            FundHoldingsScore(), past_sharpe=0.94, past_buyer=0.016, past_years="2015 to 2026", first="2026-12",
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
                "best": [{} for _ in range(THIRDS)], "all": [{} for _ in range(THIRDS)], "ranking": [{} for _ in range(THIRDS)]}

    @classmethod
    def load(cls, path: Union[str, Path], signals: Sequence[TrialSignal]) -> "SignalTrial":
        """Read the record at ``path``, or open a new one. Signals of the file that are not in ``signals`` are kept as they are."""
        out, source = cls(signals), Path(path)
        if not source.exists():
            return out
        raw = json.loads(source.read_text(encoding="utf-8"))
        if raw.get("version") != cls.VERSION:
            raise ValueError(f"{source} was written by another version of the trial. Move the file away to start again.")
        for key, state in raw["signals"].items():
            if key in out.signals and (state.get("rule"), state.get("first")) != (out.signals[key].rule, out.signals[key].first):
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
        sessions = pd.DatetimeIndex(data.ret.dropna(how="all").index)
        today = pd.Timestamp.now().normalize() if today is None else pd.Timestamp(today).normalize()
        self.problems, self.now = {}, {}
        for key, signal in self.signals.items():
            state = self.state[key]
            try:
                self._make_lists(signal, state, data, sessions, today)
            except Exception as exc:  # a source that does not answer must not stop the other signal or the orders of the day
                self.problems[key] = f"{exc}" if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"
            state, waits = self._move(state, data, sessions, len(sessions) - SETTLE_SESSIONS)
            self.state[key] = state
            self.now[key], waits_now = self._move(copy.deepcopy(state), data, sessions, len(sessions))
            if (waits or waits_now) and key not in self.problems:
                self.problems[key] = waits or waits_now
        return dict(self.problems)

    def _make_lists(self, signal: TrialSignal, state: Dict[str, Any], data: TrialData, sessions: pd.DatetimeIndex, today: pd.Timestamp) -> None:
        months = sessions.to_period("M")
        over = months.unique()[:-1]                                       # a month is over when the next one has a session
        begun = pd.Period(max([signal.first, *state["lists"]]), freq="M")
        due = [m for m in over if m >= begun and str(m) not in state["lists"]]
        for month in due:
            state["lists"][str(month)] = self._list(signal, state, data, sessions[months == month][-1], sessions, today)
            state["preview"] = None
        if not state["lists"] and len(over) and (state["preview"] is None or state["preview"]["month"] != str(over[-1])):
            month = over[-1]
            state["preview"] = {"month": str(month), **self._list(signal, state, data, sessions[months == month][-1], sessions, today)}

    @staticmethod
    def _list(signal: TrialSignal, state: Mapping[str, Any], data: TrialData, day: pd.Timestamp, sessions: pd.DatetimeIndex, today: pd.Timestamp) -> Dict[str, Any]:
        """The list of ``day``. A list is never changed, so it is not made from a download that left out much of what it needs."""
        candidates, members = data.candidates(day), {str(t) for t in data.members(day)}
        if len(members) - len(candidates) > MAX_MISSING * len(members):
            raise ValueError(f"{len(members) - len(candidates)} of {len(members)} candidates have no price on {day.date()}")
        score = signal.score(data, day)
        score = score.reindex(candidates).dropna()
        earlier = state["lists"][max(state["lists"])] if state["lists"] else state["preview"]
        usual = len(earlier["ranks"]) if earlier else 0
        if len(score) < max(MIN_CANDIDATES, MIN_OF_USUAL * usual):
            raise ValueError(f"only {len(score)} candidates have a value on {day.date()}" + (f", {usual} had one in the list before" if usual else ""))
        rank = (score.rank() - 0.5) / len(score)
        return {"on": f"{day.date()}", "made": f"{today.date()}", "late": bool((sessions > day).sum() > SETTLE_SESSIONS),
                "ranks": {str(t): round(float(v), 5) for t, v in rank.sort_values(ascending=False).items()}}

    def _move(self, state: Dict[str, Any], data: TrialData, sessions: pd.DatetimeIndex, end: int) -> Tuple[Dict[str, Any], str]:
        """Move ``state`` over the sessions before position ``end``. Returns it and why it had to wait, if it did."""
        if not state["lists"]:
            return state, ""
        months = sessions.to_period("M")
        opening = int(np.searchsorted(sessions, pd.Timestamp(min(v["on"] for v in state["lists"].values())), side="right"))
        start = opening if state["last"] is None else int(np.searchsorted(sessions, pd.Timestamp(state["last"]), side="right"))
        first_month = pd.Period(min(state["lists"]), freq="M")
        for p in range(start, end):
            day, month = sessions[p], months[p]
            renew = p == 0 or months[p - 1] != month
            before = str(months[p - 1]) if p else ""
            if renew and before not in state["lists"]:
                return state, f"the list of {before} is missing"
            row = data.ret.loc[day]
            row_of_day: Optional[List[Any]] = None
            if state["last"] is not None:
                held = pd.Index(sorted({t for part in (*state["all"], *state["ranking"]) for t in part}))
                r = row.reindex(held)
                lacking = r.index[r.isna()]
                if len(lacking) > MAX_MISSING * len(held):
                    return state, f"{len(lacking)} of {len(held)} candidates have no price on {day.date()}"
                later = data.ret.reindex(columns=lacking).iloc[p:]
                gone = set(lacking[later.isna().all().to_numpy()]) if len(sessions) - p > SETTLE_SESSIONS else set()
                r = r.fillna(0.0)
                ranking, x = self._ranking(state, data, sessions, p, r)
                gross_best = [_earn(book, r, gone) for book in state["best"]]
                gross_all = [_earn(book, r, gone) for book in state["all"]]
                row_of_day = [f"{day.date()}", ranking, x, float(np.mean(gross_best)), float(np.mean(gross_all))]
            if renew:
                fee = self._renew(state, before, first_month, data, sessions[p - 1])
                if row_of_day is None:                                    # the first purchase: costs, no return yet
                    row_of_day = [f"{day.date()}", 0.0, None, 0.0, 0.0]
                row_of_day[3] -= fee
            state["days"].append([v if v is None or isinstance(v, str) else round(float(v), 8) for v in row_of_day])
            state["last"] = f"{day.date()}"
        return state, ""

    @staticmethod
    def _ranking(state: Dict[str, Any], data: TrialData, sessions: pd.DatetimeIndex, p: int, r: pd.Series) -> Tuple[float, Optional[float]]:
        """Return of the ranking on session ``p``, and the same over its volatility in the sessions before, cut at eight of them."""
        w = pd.concat([pd.Series(part, dtype=float) for part in state["ranking"]], axis=1).sum(axis=1).reindex(r.index).fillna(0.0) / THIRDS
        value = float(w @ r)
        past = data.ret.reindex(columns=r.index).loc[sessions[max(p - EVIDENCE_VOL_WINDOW, 0):p]].fillna(0.0).to_numpy() @ w.to_numpy()
        vol = float(np.std(past, ddof=1)) if len(past) >= EVIDENCE_VOL_MIN else 0.0
        return value, float(np.clip(value / vol, -EVIDENCE_CLIP_SIGMAS, EVIDENCE_CLIP_SIGMAS)) if vol > 0.0 else None

    @staticmethod
    def _renew(state: Dict[str, Any], month: str, first: pd.Period, data: TrialData, day: pd.Timestamp) -> float:
        """Put the list of ``month`` into its third (into all of them the first time). Returns the cost over all thirds."""
        ranks = pd.Series(state["lists"][month]["ranks"], dtype=float)
        best, everyone = best_fifth(ranks), pd.Series(1.0 / len(ranks), index=ranks.index)
        ranking = score_portfolio_weights(ranks)
        number = (pd.Period(month, freq="M") - first).n
        fee = 0.0
        for third in range(THIRDS) if number == 0 else (number % THIRDS,):
            old = pd.Series(state["best"][third], dtype=float)
            names = old.index.union(best.index)
            change = (best.reindex(names).fillna(0.0) - old.reindex(names).fillna(0.0)).abs()
            fee += float(change @ _cost(data.cap.loc[day].reindex(names)))
            state["best"][third], state["all"][third], state["ranking"][third] = _plain(best), _plain(everyone), _plain(ranking)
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
        state = self.state[key]
        if state["lists"]:
            return {**state["lists"][max(state["lists"])], "month": max(state["lists"]), "counts": True}
        return {**state["preview"], "counts": False} if state["preview"] else None

    def evidence(self, key: str) -> Dict[str, Any]:
        """
        Where a signal stands, from settled days.

        ``odds`` and ``best_odds`` are today's and the highest odds against "it earns nothing or loses", ``odds_weaker`` the
        highest against "at least as strong as in the past". ``verdict`` is ``works``, ``weaker``, ``works, but weaker`` or ``open``.
        ``sharpe`` is the yearly Sharpe ratio of the ranking so far, ``years_needed`` how long the first verdict takes if the past is
        right and ``years_if_half`` if the signal is half as strong.
        """
        signal = self.signals[key]
        x = self.days(key, settled=True)["x"].dropna() / EVIDENCE_CLIP_SIGMAS
        claimed = signal.past_sharpe / _ANNUAL / EVIDENCE_CLIP_SIGMAS
        years = float(observations_to_decision(signal.past_sharpe, 1.0, LEVEL))
        out: Dict[str, Any] = {"days": int(len(x)), "odds": 1.0, "best_odds": 1.0, "odds_weaker": 1.0, "verdict": "open", "sharpe": float("nan"),
                               "years": len(x) / 252.0, "years_needed": years, "years_if_half": 4.0 * years}
        if len(x):
            works = betting_test(x, 0.0, -1.0, 1.0, alternative="greater", alpha=LEVEL)
            weaker = betting_test(x, claimed, -1.0, 1.0, alternative="less", alpha=LEVEL)
            words = [w for w, yes in (("works", works.rejected), ("weaker", weaker.rejected)) if yes]
            out.update(odds=float(works.e_value), best_odds=float(works.max_e_value), odds_weaker=float(weaker.max_e_value),
                       verdict=", but ".join(words) or "open", sharpe=float(x.mean() * EVIDENCE_CLIP_SIGMAS * _ANNUAL))
        return out

    def places(self, key: str, tickers: Iterable[str]) -> pd.Series:
        """Place of each ticker in the list in use: 1 is the best of all candidates, 0 the worst, missing without a value."""
        now = self.latest(key)
        ranks = pd.Series(now["ranks"], dtype=float) if now else pd.Series(dtype=float)
        return ranks.reindex([str(t) for t in tickers])

    def report(self, picks: Sequence[str] = (), names: Optional[Mapping[str, str]] = None, top: int = 10) -> Dict[str, Any]:
        """
        What a page needs: ``table`` with one row for each signal, ``lists`` with a sentence on the best ``top`` names of each and
        on where today's ``picks`` stand in it, ``problems`` with what kept a signal from moving on, and ``evidence``.
        """
        names = names or {}
        words = {"open": "none yet", "works": "works", "weaker": "weaker than in the past", "works, but weaker": "works, but weaker than in the past"}
        rows, lists, evidence = [], [], {k: self.evidence(k) for k in self.signals}
        for key, signal in self.signals.items():
            now, e, d = self.latest(key), evidence[key], self.days(key)
            row = {"Signal": signal.label, "Followed since": f"{d.index[0].date()}" if len(d) else f"list of the end of {pd.Period(signal.first, freq='M').strftime('%B %Y')}",
                   "Ranking, before costs": "", "Best fifth less average, after costs": f"in the past {signal.past_buyer * 100:+.1f}% a year", f"Evidence ({1.0 / LEVEL:.0f} needed)": "", "Verdict": words[e["verdict"]],
                   "Years to a verdict": f"{e['years_needed']:.0f} if as good as {signal.past_years}, {e['years_if_half']:.0f} if half as good"}
            if len(d):
                row["Ranking, before costs"] = f"{d['ranking'].sum() * 100:+.1f}%"
                row["Best fifth less average, after costs"] = f"{(d['best'] - d['all']).sum() * 100:+.1f}%, " + row["Best fifth less average, after costs"]
                row[f"Evidence ({1.0 / LEVEL:.0f} needed)"] = f"{e['odds']:.1f}"
            rows.append(row)
            if now is None:
                continue
            best = [f"{names[t]} ({t})" if names.get(t, t) != t else t for t in list(now["ranks"])[:top]]
            text = (f"{signal.label}: {signal.note}. The best {len(best)} of {len(now['ranks'])} on {now['on']}"
                    f"{'' if now['counts'] else ' (a preview that does not count)'}: {', '.join(best)}.")
            where = self.places(key, picks).dropna()
            if len(where):
                parts = [f"{', '.join(where.index[mask])} in the {part} fifth" for part, mask in (("best", where > 0.8), ("worst", where < 0.2)) if mask.any()]
                text += f" Of today's picks: {' and '.join(parts) if parts else 'none in the best or the worst fifth'}."
            lists.append(text)
        problems = [f"{self.signals[k].label}: not moved on today, {text}. The next run goes on from there." for k, text in self.problems.items()]
        return {"table": pd.DataFrame(rows).set_index("Signal"), "lists": lists, "problems": problems, "evidence": evidence}


def _earn(book: Dict[str, float], r: pd.Series, gone: Iterable[str]) -> float:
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


def _plain(w: pd.Series) -> Dict[str, float]:
    return {str(t): float(v) for t, v in w.items()}
