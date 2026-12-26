"""
Closing prices of US companies since July 2009, dead ones included, from free files of the SEC.

Free price services keep the companies that still trade. A test on them alone is a test on survivors. The SEC's
fails-to-deliver files are the free way out: for every settlement date they give the CLOSING PRICE of each security with an
open fail, and a security that later goes bankrupt or is taken over stays in the old files. A company of more than 300 million dollars
has a price on about two days in five: enough for monthly tests.

Three steps turn them into a panel:

1. :func:`issuer_symbols` reads which company used which ticker when, from the insiders' forms (each names the company's SEC
   number and its ticker of the day). :func:`companies_of_cusips` joins the two by ticker AND by name, because letters pass from one
   company to another.
2. :func:`company_prices` makes one series per company. A company with several share classes keeps ONE of them; a new security
   number (a reverse split, a new holding company) continues the old one, unless the price says that it is another investment.
3. Splits and cash dividends come from a table with tickers, such as those of ``MassiveClient.splits()`` and ``.dividends()``.

Traps, handled here:

* The file of a settlement date gives the close of the session BEFORE it.
* After a split the files go on showing the old price for up to three sessions, until the trades made before it have settled. The step is
  therefore looked for in the prices around the date, and a split that neither a step nor a new number confirms is left out.
* The shares of a company that leaves bankruptcy belong to its creditors. The old shares went from 0.05 to nothing, not to the 67.70 dollars of the
  new ones (Arch Coal, October 2016): a new series starts.
* A company can go on under another SEC number (Google and Alphabet, BlackRock in 2024). The series goes on too; ``company`` gives the number of the day.
* Many new security numbers open with a price of 1.00 that nobody paid. It is left out, like single prices far from both neighbours.
* Lists of splits and dividends name the ticker of the day, or the latest one, or both. The prices decide which split is true and where it goes.
* Between two companies with one ticker the name decides. 99% of the pairs found on 2013 to 2026 agree in their names.

What the files cannot tell: volume, prices of days without a fail, spin-offs (a spin-off looks like a loss), and what holders were paid
when a company was taken over or wound up: the series ends with the last price. Companies whose insiders file no forms with the SEC are missing
(foreign ones, and banks that report to their own supervisor, such as First Republic and Signature Bank).

Against known closes of S&P 500 members the prices agree to 0.1% on 99.8% of the days (2013 to 2026).

Reference: SEC, "Fails-to-Deliver Data", https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data
"""
from __future__ import annotations

import io
import itertools
import re
import zipfile
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.data.sources.finra import us_exchange_holidays
from factorlab.data.sources.sec_insiders import _sec_dates, _table

__all__ = ["issuer_symbols", "companies_of_cusips", "company_prices"]

_FILLER = frozenset(
    "INC CORP CO COM THE COMPANY CORPORATION LTD PLC LLC LP GROUP HOLDINGS HLDGS HLDG HOLDING NEW CL A B C CLASS STOCK COMMON "
    "SHS SH DEL DE NV SA AND OF TR TRUST ORD NPV PAR REIT INTL INTERNATIONAL GRP".split())
_NOT_COMMON = re.compile(
    r"\b(?:WT|WTS|WARRANTS?|RIGHTS?|RTS|RT|NOTES?|DEP SHS|DEPOSITARY SHS?|PERPETUAL|SR NT|DEBENTURE|ETF|ETN|ISHARES|FUTURES|CUM RED\w*)\b"
    r"|(?:\b|\d)(?:PFD|PRF)\b|\d ?%"                                                  # DU PONT DE NEMOURS $3.50PFD
    r"|(?<=\w )PREF(?:ERRED|D|S)?\b")                                                  # Preferred Bank and Preformed Line Products are companies
_UNIT = re.compile(r"(?<=\w )(?:UNITS?|UTS?|UIT)\b")                                  # Unit Corp is a company
_PARTNERSHIP = re.compile(r"\b(?:L ?P|LLC|TR|TRUST|PARTNERS|PRTNRS|PARTNERSHIP)\b")    # its common stock is called "common units"
_NO_TICKER = frozenset(("", "NONE", "NA", "NOTAPPLICABLE", "NYSE", "NASDAQ", "AMEX", "OTC"))
_NOT_COMMON_TICKER = r"\w{4}[UWR]|\w{3,}(?:WS|PR)[A-Z]|\w{3,}WS"                                 # units, warrants, rights, preferred shares


def _letters(text: pd.Series) -> pd.Series:
    """Capital letters and digits only: BRK.B, BRK-B and BRK/B are one ticker."""
    text = text.astype(object)
    return text.where(text.notna(), "").astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)


def _tickers(field: str) -> List[str]:
    """The tickers in one field of a form, which can name several share classes: ``HEI, HEI.A`` or ``NYSE: MOG.A / MOG.B``."""
    text = re.sub(r"\b(?:NYSE|NASDAQ|AMEX|OTC\w*)\b(?:\s+(?:MKT|AMERICAN|ARCA)\b)?\s*[:/]?|\.(?:OB|PK|BB)\b", " ", str(field).upper())
    found: List[str] = []
    for part in re.split(r"[,;&]|\bAND\b", text):
        words = part.replace("/", " / ").split() if re.search(r"\w{2,}\s*/\s*\w{2,}", part) else part.split()
        for word in words:
            word = re.sub(r"[^A-Z0-9]", "", word)
            if len(word) == 1 and found and len(words) > 1 and word != words[0]:              # BRK B is one ticker
                found[-1] += word
            elif word:
                found.append(word)
    return list(dict.fromkeys(w for w in found if w not in _NO_TICKER))


def _is_common(name: pd.Series) -> pd.Series:
    """Whether the names of securities are those of common stock (or of the units of a partnership)."""
    name = name.str.upper().str.replace(r"\((?:\w\w)\)", " ", regex=True).str.replace(".", "", regex=False)   # PURPLE INNOVATION INC COM (UT)
    unit = name.str.contains(_UNIT) & ~name.str.contains(_PARTNERSHIP)
    return ~(name.str.contains(_NOT_COMMON) | unit)


def _words(name: str) -> List[str]:
    clean = re.sub(r"[^A-Z0-9 ]", " ", str(name).upper().replace("'", ""))
    clean = re.sub(r"\b(?:[A-Z] ){1,}[A-Z]\b", lambda run: run.group().replace(" ", ""), clean)              # F N B CORP is FNB CORP
    return [w for w in clean.split() if w not in _FILLER and not w.isdigit()]


def _names_agree(one: str, other: str) -> bool:
    """Whether two spellings can be one company: ``INTL BUSINESS MACHS CORP`` and ``International Business Machines Corp``."""
    a, b = _words(one), _words(other)
    if not a or not b:
        return bool(re.sub(r"\W", "", str(one).upper())[:5] == re.sub(r"\W", "", str(other).upper())[:5])
    first = a[0][:4] == b[0][:4] or (min(len(a[0]), len(b[0])) <= 3 and a[0][:3] == b[0][:3])
    return first or "".join(a)[:6] == "".join(b)[:6] or any(len(w) > 4 and w in b for w in a)


# ------------------------------------------------------------------------------------------------------- companies
def issuer_symbols(source: Union[bytes, str, Path, BinaryIO]) -> pd.DataFrame:
    """
    Who used which ticker in one quarterly file of the SEC's Insider Transactions Data Sets (``SecInsiderClient``).

    Returns
    -------
    pd.DataFrame
        ``cik``, ``symbol`` (letters and digits), ``name``, ``first`` and ``last`` filing day, ``forms`` (number of forms).
    """
    opened = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    columns = ("FILING_DATE", "ISSUERCIK", "ISSUERNAME", "ISSUERTRADINGSYMBOL")
    with zipfile.ZipFile(opened) as archive:
        forms = _table(archive, "SUBMISSION", columns, columns)
    table = pd.DataFrame({"cik": forms["ISSUERCIK"].astype(str).str.strip().str.zfill(10), "field": forms["ISSUERTRADINGSYMBOL"].fillna("").astype(str),
                          "name": forms["ISSUERNAME"].fillna("").str.strip(), "filed": _sec_dates(forms["FILING_DATE"])})
    read = {field: _tickers(field) for field in table["field"].unique()}
    table = table.assign(symbol=table["field"].map(read)).explode("symbol", ignore_index=True)
    table["symbol"] = table["symbol"].fillna("")
    table = table[~table["symbol"].isin(_NO_TICKER) & table["filed"].notna()].sort_values("filed", kind="stable")
    return table.groupby(["cik", "symbol"]).agg(name=("name", "last"), first=("filed", "min"), last=("filed", "max"),
                                                forms=("filed", "size")).reset_index()


def companies_of_cusips(fails: pd.DataFrame, issuers: pd.DataFrame, quarters: int = 3, min_agreement: float = 0.5,
                        common_only: bool = True) -> pd.DataFrame:
    """
    The company (SEC number) behind each CUSIP, by ticker and name.

    Parameters
    ----------
    fails : pd.DataFrame
        ``date``, ``cusip``, ``symbol``, ``name`` (:meth:`~factorlab.data.sources.sec_fails.SecFailsClient.fails`).
    issuers : pd.DataFrame
        ``SecInsiderClient.issuers(start)``, or tables of :func:`issuer_symbols` one below the other.
    quarters : int
        A form counts for the fails of its quarter and of this many quarters before and after.
    min_agreement : float
        Smallest share of a pair's appearances with agreeing names.
    common_only : bool
        Leave out what is no common stock by its number (issue numbers of bonds hold letters), its ticker (a fifth letter U, W or R) or its name
        (warrants, units, preferred shares, notes, funds).

    Returns
    -------
    pd.DataFrame
        One row per CUSIP: ``cusip``, ``cik``, ``name`` (of the security), ``company`` (of the form), ``symbol`` (the latest), ``agreement``.
    """
    day = fails["date"].dt
    lines = fails[["cusip", "symbol", "name"]].assign(quarter=day.year * 4 + day.quarter - 1)
    lines = lines.groupby(["cusip", "symbol", "quarter"], observed=True).agg(name=("name", "last"), days=("name", "size")).reset_index()
    lines = lines.assign(cusip=lines["cusip"].astype(str), symbol=_letters(lines["symbol"]), name=lines["name"].astype(str))
    if common_only:
        issue = lines["cusip"].str[6:8].str.fullmatch(r"\d\d", na=False)
        ticker = lines["symbol"].str.fullmatch(_NOT_COMMON_TICKER, na=False)
        lines = lines[issue & ~ticker & _is_common(lines["name"])]
    forms = issuers.assign(quarter=issuers["last"].dt.year * 4 + issuers["last"].dt.quarter - 1)
    near = pd.concat([forms.assign(quarter=forms["quarter"] + k) for k in range(-int(quarters), int(quarters) + 1)])
    near = near.sort_values("last", kind="stable").groupby(["symbol", "quarter", "cik"]).agg(company=("name", "last")).reset_index()
    pairs = lines.merge(near, on=["symbol", "quarter"], how="inner").sort_values("quarter", kind="stable")
    if pairs.empty:
        return pd.DataFrame(columns=["cusip", "cik", "name", "company", "symbol", "agreement"])
    known: Dict[Any, bool] = {}
    names = list(zip(pairs["name"], pairs["company"]))
    for pair in set(names):
        known[pair] = _names_agree(*pair)
    pairs["agrees"] = [known[pair] for pair in names]
    table = pairs.groupby(["cusip", "cik"]).agg(name=("name", "last"), company=("company", "last"), symbol=("symbol", "last"),
                                                agreement=("agrees", "mean"), days=("days", "sum")).reset_index()
    table["score"] = table["days"] * table["agreement"]
    table = table.sort_values("score", ascending=False, kind="stable").drop_duplicates("cusip")
    table = table[table["agreement"] >= float(min_agreement)]
    return table.sort_values("cusip").drop(columns=["days", "score"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------- prices
def _apart(one: Any, other: Any) -> Any:
    """Distance of two prices in logs."""
    return np.abs(np.log(np.asarray(one, dtype="float64") / np.asarray(other, dtype="float64")))


def _main_line(quotes: pd.DataFrame, overlap: int, same_class: Callable[[str, str], bool]) -> List[str]:
    """
    The numbers of one share class through time, for a company with several numbers.

    ``quotes`` has a row per CUSIP with ``first``, ``last`` (positions of sessions) and ``size`` (days, or the money held in it). A number
    follows another when it starts after the other ends, or shortly before (longer before when ``same_class`` says so); the line that starts anywhere
    and collects the largest size wins.
    """
    rows = quotes.sort_values(["first", "last"], kind="stable")
    names = list(rows.index)
    first, last, size = (rows[c].to_numpy() for c in ("first", "last", "size"))
    best, back = size.astype(float).copy(), np.full(len(names), -1)
    for i in range(len(names)):
        for j in range(i):
            if last[i] <= last[j] or best[j] + size[i] <= best[i]:
                continue
            both = last[j] - first[i]
            if both <= overlap or (both <= 4 * overlap and same_class(names[j], names[i])):
                best[i], back[i] = best[j] + size[i], j
    line, i = [], int(np.argmax(best))
    while i >= 0:
        line.append(names[i])
        i = int(back[i])
    return line[::-1]


def _without_strays(quotes: pd.DataFrame, gap: int, few: int = 5) -> pd.DataFrame:
    """Without a handful of prices far from all others of the same number: a late line under an old number hides the number that replaced it."""
    while len(quotes):
        by = quotes.groupby("cusip", sort=False)["place"]
        pause = by.diff().fillna(0).to_numpy() > gap
        block = pd.Series(pause).groupby(quotes["cusip"].to_numpy(), sort=False).cumsum().to_numpy()
        size = quotes.groupby(["cusip", block], sort=False)["place"].transform("size").to_numpy()
        days, last = by.transform("size").to_numpy(), pd.Series(block).groupby(quotes["cusip"].to_numpy(), sort=False).transform("max").to_numpy()
        stray = (last > 0) & ((block == 0) | (block == last)) & (size < few) & (size < 0.05 * days)
        if not stray.any():
            break
        quotes = quotes[~stray]
    return quotes


def _one_class(quotes: pd.DataFrame, size: Optional[pd.Series], gap: int) -> Set[str]:
    """The security numbers to keep: one share class per company, common stock before preferred."""
    lives = quotes.groupby("cusip").agg(company=("company", "first"), first=("place", "min"), last=("place", "max"), days=("place", "size"))
    lives["size"] = lives["days"].astype(float) if size is None else size.groupby(level=0).sum().reindex(lives.index).fillna(0.0) + 1e-9 * lives["days"]
    several = lives[lives.groupby("company")["days"].transform("size") > 1]
    kept = set(lives.index) - set(several.index)
    part = quotes[quotes["cusip"].isin(several.index)]
    price = {c: g.set_index("place")["price"] for c, g in part.groupby("cusip", sort=False)}
    keys = {c: set(g) for c, g in part.groupby("cusip", sort=False)["key"]}

    def same_class(old: str, new: str) -> bool:
        common = price[old].index.intersection(price[new].index)
        return bool(keys[old] & keys[new]) or (len(common) >= 3 and float(np.median(_apart(price[old][common], price[new][common]))) < np.log(1.05))

    for _, group in several.groupby("company", sort=False):
        preferred = []
        for c, row in group.iterrows():                                                      # DDPRA next to DD, SQFTP next to SQFT
            days = price[c].index
            beside = set().union(*(keys[o] for o in group.index if o != c and ((days >= group.at[o, "first"]) & (days <= group.at[o, "last"])).mean() > 0.5))
            bases = [re.fullmatch(r"(\w+?)(?:PR[A-Z]?|P)", k) for k in keys[c]]
            preferred.append(all((b and b.group(1) in beside) or re.fullmatch(_NOT_COMMON_TICKER, k) for b, k in zip(bases, keys[c])))
        if not all(preferred):
            group = group[~np.array(preferred)]
        kept.update(_main_line(group, gap // 4, same_class))
    return kept


def _false_prices(name: np.ndarray, cusip: np.ndarray, place: np.ndarray, price: np.ndarray) -> np.ndarray:
    """
    Prices that nobody paid, in series of companies one below the other.

    A single price far from both neighbours that agree with each other, and the first prices of a new number (often 1.00) when the next ones agree
    with each other on something else. About one in five of the single prices is a true jump that was gone at the next price (compared with Yahoo).
    """
    n = len(price)
    false = np.zeros(n, dtype=bool)
    if n < 3:
        return false
    inside = np.r_[False, (name[2:] == name[:-2]), False]
    before, after = np.r_[price[0], price[:-1]], np.r_[price[1:], price[-1]]
    span = np.r_[0, place[2:] - place[:-2], 0]
    away = np.minimum(_apart(price, before), _apart(price, after))
    around = _apart(after, before)
    false |= inside & (((away > np.log(1.4)) & (around < np.log(1.05)) & (span <= 10)) | ((away > np.log(3.0)) & (around < np.log(1.25))))
    false |= inside & (price < before) & (price < after) & (away > np.log(3.0)) & (around < 0.5 * away)
    left = np.flatnonzero(~false)
    start = left[np.r_[True, cusip[left[1:]] != cusip[left[:-1]]]]
    for i in start:
        rows = left[np.searchsorted(left, i):np.searchsorted(left, i) + 9]
        rows = rows[(cusip[rows] == cusip[i]) & (name[rows] == name[i])]
        old = left[np.searchsorted(left, i) - 1] if np.searchsorted(left, i) > 0 else -1
        known = old >= 0 and name[old] == name[i]                                                # the company had another number before
        for k in range(1, min(6, len(rows))):
            lead, then = price[rows[:k]], price[rows[k:k + 3]]
            steady = len(then) >= 2 and then.max() < 1.15 * then.min()
            gap = _apart(then[0], lead[0])
            ones = np.allclose(lead, 1.0)
            if known and ones:
                wrong = gap > np.log(1.2) and _apart(1.0, price[old]) > np.log(1.2)
            elif known:
                wrong = steady and lead.max() < 1.5 * lead.min() and gap > np.log(1.5 if lead.max() == lead.min() else 3.0)
            else:
                wrong = ones and gap > np.log(3.0)
            if wrong:
                false[rows[:k]] = True
                break
    return false


def _is_at(day: Any, before: Any, after: Any) -> Any:
    """Whether an ex-date falls between the last price of an old number and the first of the new one (the files can be late by three sessions)."""
    return (day > before - 3) & (day <= after + 1)


def _place_splits(place: np.ndarray, price: np.ndarray, change: np.ndarray, when: np.ndarray, ratio: np.ndarray, paid: np.ndarray,
                  paid_day: np.ndarray, early: int = 3, late: int = 10, small: float = 1.1) -> np.ndarray:
    """
    The first price after each split of one company (-1: no step confirms it).

    The files can show the old price after the ex-date, so a split goes where it leaves the smallest unexplained moves around that day. Splits close
    to each other are placed together, later ones on what earlier ones have left. A stock dividend of up to 10% is no larger than a day's move and is
    taken at its ex-date. A reverse split brings a new security number and is taken there, unless the old number shows the new price already or the
    new number still shows the old one.

    ``change`` marks the first price under a new number, ``paid`` the dividend per share (as announced) between a price and the one before.
    """
    found = np.full(len(when), -1)
    taken = np.ones(len(place))                                                                  # shares for one, by the splits placed so far
    order = np.argsort(when, kind="stable")
    tiny = np.abs(np.log(ratio)) <= np.log(small) + 1e-6
    for k in order[tiny[order]]:
        i = int(np.searchsorted(place, when[k]))
        if 0 < i < len(place):
            found[k] = i
            taken[i] *= ratio[k]
    groups: List[List[int]] = []
    for k in order[~tiny[order]]:
        if groups and when[k] - when[groups[-1][-1]] <= early + late and len(groups[-1]) < 3:
            groups[-1].append(int(k))
        else:
            groups.append([int(k)])
    for group in groups:
        def left(at: int, chosen: tuple) -> float:
            """Size of the move that the splits placed here (and the dividend) leave unexplained."""
            here = [k for k, s in zip(group, chosen) if s == at]
            shares = float(taken[at] * np.prod([ratio[k] for k in here]))
            earlier = float(np.prod([ratio[k] for k in here if when[k] < paid_day[at]]))
            same_day = float(np.prod([ratio[k] for k in here if when[k] == paid_day[at]]))
            income = paid[at] * earlier * np.array([1.0, same_day])                              # per share before or after the split
            return float(_apart(shares * price[at] + income, price[at - 1]).min())

        choices, sure = [], False
        for g, k in enumerate(group):
            alone = tuple(0 if m == g else -1 for m in range(len(group)))
            lo = max(int(np.searchsorted(place, when[k] - early)), 1)
            hi = max(int(np.searchsorted(place, when[k] + late + 1)), int(np.searchsorted(place, when[k] + early + 1)) + 1)
            if when[k] <= place[0]:                                                              # older than the first price: only if the files are late
                hi = int(np.searchsorted(place, when[k] + early, side="right"))
            new = np.flatnonzero(change[lo:min(hi + 40, len(place))]) + lo                      # an old number can stay open for longer
            at_change = [int(i) for i in new if _is_at(when[k], place[i - 1], place[i])]
            open_long = [int(i) for i in new if place[i] <= when[k] + 60 and place[0] < when[k] and not ((when > when[k]) & (when <= place[i] + 1)).any()]
            spots = sorted({*range(lo, min(hi, len(place))), *at_change, *open_long})
            if ratio[k] < 1.0 and at_change:
                fit = {i: left(i, tuple(i if a == 0 else -1 for a in alone)) for i in spots}
                gain = {i: np.sqrt(left(i, (-1,) * len(group))) - np.sqrt(fit[i]) for i in spots}
                i = min(at_change, key=lambda at: fit[at])
                near = [s for s in spots if place[i] - early <= place[s] <= place[i] + early + 2 and gain[s] > gain[i] + 0.3]
                choices.append([max(near, key=lambda at: gain[at]) if near else i])               # the old number shows the new price, or the new one the old
                sure = True
            else:
                choices.append([-1, *spots])
        places = sorted({s for c in choices for s in c if s >= 0})
        if not places:
            continue
        nothing = {at: np.sqrt(left(at, (-1,) * len(group))) for at in places}
        best, picked = -np.inf if sure else 0.0, (-1,) * len(group)
        for chosen in itertools.product(*choices):
            used = {s for s in chosen if s >= 0}
            if not used or any(a > b >= 0 and when[group[m]] < when[group[m + 1]] for m, (a, b) in enumerate(zip(chosen, chosen[1:]))):
                continue
            # square roots: one clean fit is better than two halves
            gain = sum(nothing[at] - np.sqrt(left(at, chosen)) for at in used)
            needed = 0.1 * sum(np.sqrt(abs(np.log(ratio[k]))) for k, s in zip(group, chosen) if s >= 0)
            if gain - needed > best + 1e-12:
                best, picked = gain - needed, chosen
        for k, s in zip(group, picked):
            if s >= 0:
                found[k] = s
                taken[s] *= ratio[k]
    return found


def _events(table: Optional[pd.DataFrame], value: str, slack: int, calendar: pd.DatetimeIndex, quotes: pd.DataFrame,
            others: Optional[pd.DataFrame]) -> pd.DataFrame:
    """
    Rows of a table by ticker (``day``, ``value``), given to the ``company`` that used the ticker nearest to the day.

    Some lists keep a company's whole history under its LATEST ticker (Ball's split of 2017, then BLL, under BALL). A row whose ticker none of the
    companies used around that day therefore goes to the one that took the ticker later, if it had prices then and no such row of its own within 45
    sessions. ``others`` (``key``, ``cusip``, ``min``, ``max``) are all securities with their tickers: a dividend is not given this way when another
    security had the ticker at the time. A split is, because the prices have to confirm it.
    """
    nothing = pd.DataFrame({"company": pd.Series(dtype=object), "day": pd.Series(dtype="int64"), "value": pd.Series(dtype="float64")})
    if table is None or not len(table) or not len(quotes):
        return nothing
    date = pd.to_datetime(table["date"])
    rows = pd.DataFrame({"day": calendar.searchsorted(date.to_numpy(), side="left"), "key": _letters(table["ticker"]).to_numpy(),
                         "plain": ~table["ticker"].astype(str).str.contains(r"[a-z]").to_numpy(),        # small letters mark preferred shares
                         "value": pd.to_numeric(table[value], errors="coerce").to_numpy(dtype="float64")})
    in_time = (date >= calendar[0] - pd.Timedelta(days=5)).to_numpy() & (rows["day"] < len(calendar)).to_numpy()
    rows = rows[(rows["plain"] & (rows["value"] > 0.0)).to_numpy() & in_time]
    rows = rows.assign(line=np.arange(len(rows)))
    # a ticker counts from the company's price before its first one to the price after its last one
    span = quotes.sort_values(["company", "place"], kind="stable")
    span = span.assign(since=span.groupby("company", sort=False)["place"].shift(), until=span.groupby("company", sort=False)["place"].shift(-1))
    used = span.groupby(["key", "company"], sort=False).agg(first=("place", "min"), last=("place", "max"), since=("since", "first"), until=("until", "last"))
    used = used.reset_index()
    used["since"], used["until"] = used["since"].fillna(used["first"]), used["until"].fillna(used["last"])
    both = rows.merge(used, on="key")
    both["away"] = np.maximum(np.maximum(both["since"] - both["day"], both["day"] - both["until"]), 0)
    direct = both[both["away"] <= slack].sort_values(["line", "away"], kind="stable").drop_duplicates("line")
    born = used.groupby("company", sort=False)["first"].min()
    later = both[~both["line"].isin(direct["line"]) & (both["first"] > both["day"]) & (both["company"].map(born) <= both["day"])]
    later = later.sort_values(["line", "away"], kind="stable").drop_duplicates("line")
    own = {c: (g["day"].to_numpy(), g["value"].to_numpy()) for c, g in direct.groupby("company", sort=False)}
    free = []
    for c, day, amount in zip(later["company"], later["day"], later["value"]):
        near = np.abs(own[c][0] - day) <= 45 if c in own else np.zeros(1, dtype=bool)
        if value == "ratio" and near.any():
            near = near & (_apart(own[c][1], amount) < 0.05)
        free.append(not near.any())
    later = later[np.array(free, dtype=bool)]
    if others is not None and len(later):
        numbers = quotes.groupby("company", sort=False)["cusip"].agg(set)
        rival = later[["line", "key", "day", "company"]].merge(others[others["key"].isin(set(later["key"]))], on="key")
        rival = rival[(rival["min"] - 40 <= rival["day"]) & (rival["day"] <= rival["max"] + 40)]
        taken = {line for line, c, cusip in zip(rival["line"], rival["company"], rival["cusip"]) if cusip not in numbers[c]}
        later = later[~later["line"].isin(taken)]
    out = pd.concat([direct, later], ignore_index=True)
    out = out.assign(about=np.log(out["value"]).round(2)).drop_duplicates(["company", "day", "about"], ignore_index=True)
    return out[["company", "day", "value"]]


def _dividend_factor(place: np.ndarray, price: np.ndarray, so_far: np.ndarray, days: np.ndarray, amounts: np.ndarray, splits: List[Tuple[int, float]],
                     large: float = 0.1) -> Tuple[np.ndarray, int, int]:
    """
    Income of one series: what each price has to be multiplied with for the dividends since the price before; how many were used and left out.

    A dividend goes to the first price from its ex-date on. Lists have typing errors, and a payout can fall due weeks after its listed day. So one of
    more than 10% of the price is moved, by up to three sessions back or 40 ahead, or left out when the prices around its ex-date speak against it:
    when they fit better without it by more than four usual moves of the stock over the same number of sessions.
    """
    income, n, out = np.zeros(len(place)), 0, 0
    basis = price * np.exp(so_far)                                                               # price of the shares that one first share has become
    usual = np.sqrt(np.maximum(np.diff(place, prepend=place[0]), 1.0))
    moves = _apart(basis[1:], basis[:-1]) / usual[1:]
    usual = usual * max(float(np.median(moves)) / 0.6745 if len(moves) else 0.0, 0.01)
    for day, amount in zip(days, amounts):
        at = int(np.searchsorted(place, day))
        if at <= 0 or at >= len(place):
            continue
        earlier = float(np.prod([v for d, v in splits if d < day]))
        same_day = float(np.prod([v for d, v in splits if d == day]))
        cash = amount * earlier * np.array([1.0, same_day])                                      # split and dividend on one day: either share count
        cash = float(cash[int(np.argmin(_apart(basis[at] + cash, basis[at - 1])))])
        if cash > large * basis[at - 1]:
            lo, hi = max(int(np.searchsorted(place, day - 3)), 1), max(int(np.searchsorted(place, day + 40, side="right")), at + 1)
            spots = np.arange(lo, hi)
            better = (_apart(basis[spots], basis[spots - 1]) - _apart(basis[spots] + cash, basis[spots - 1])) / usual[spots]
            if better[at - lo] < -4.0:
                if better.max() < 2.0:
                    out += 1
                    continue
                at = int(spots[int(np.argmax(better))])
        income[at] += cash / basis[at]
        n += 1
    return income, n, out


def company_prices(fails: pd.DataFrame, companies: pd.DataFrame, sessions: Any = None, splits: Optional[pd.DataFrame] = None,
                   dividends: Optional[pd.DataFrame] = None, size: Optional[pd.Series] = None, min_price: float = 0.01,
                   max_gap: int = 60, max_jump: float = 3.0, join_successors: bool = True) -> pd.DataFrame:
    """
    One price series per company, from its first to its last price in the files.

    Parameters
    ----------
    fails : pd.DataFrame
        ``date`` (settlement), ``cusip``, ``symbol``, ``price`` (:meth:`~factorlab.data.sources.sec_fails.SecFailsClient.fails`). Pass ALL securities, also
        those that are not in ``companies``: they show who else used a ticker.
    companies : pd.DataFrame
        ``cusip`` and ``cik`` (:func:`companies_of_cusips`, or a table of your own; any label can stand for the company).
    sessions : sequence of dates, optional
        Trading days (default: those of the US exchanges up to the last settlement date). A price is given to the session before its settlement date;
        prices of days after the last session are left out.
    splits, dividends : pd.DataFrame, optional
        ``date`` (ex-date), ``ticker`` and ``ratio`` (4.0 for four new shares for one) or ``amount`` (dollars per share, as paid):
        ``MassiveClient.splits()`` and ``.dividends()``. A row goes to the company that used the ticker at the time.
    size : pd.Series, optional
        Weight of each CUSIP in the choice among a company's share classes, for example the dollars that Form 13F managers hold of it. Without
        it the class with prices on most days is kept.
    min_price : float
        Prices up to this level are left out.
    max_gap : int
        Longest pause in sessions within which a new security number with another ticker continues the old one at up to ``max_jump`` times its
        price (after a longer one at up to 1.5 times).
    max_jump : float
        A new number whose price is more than this many times higher than the old one's, after the listed splits and dividends, starts a NEW series:
        the shares of a company that comes out of bankruptcy belong to its creditors, not to the old holders. A fall never does: blank-check
        companies often lose more than half on the day of their merger, and their holders with them.
    join_successors : bool
        Continue a company under another SEC number when that one takes over ticker and price within two weeks (Google to Alphabet).

    Returns
    -------
    pd.DataFrame
        Indexed by ``(date, asset)``, only days with a price: ``close_unadj`` (as traded), ``close`` (on the share basis of the last day),
        ``adj_close`` (dividends put back in as well), ``split_factor`` (product of the splits so far), ``cusip``, ``symbol`` and ``company`` (the label in
        ``companies`` on that day, to join accounts by). ``asset`` is the company's label as text; a second series of it is ``"label/2"``.
        ``.attrs["prices"]`` counts what was used and what was left out.
    """
    if max_jump <= 1.0:
        raise ValueError("max_jump must be above 1.")
    if sessions is None and len(fails):
        begin, end = fails["date"].min() - pd.Timedelta(days=7), fails["date"].max() - pd.Timedelta(days=1)
        sessions = pd.bdate_range(begin, end).difference(us_exchange_holidays(begin, end))
    calendar = pd.DatetimeIndex(pd.to_datetime(pd.Index([] if sessions is None else sessions))).unique().sort_values()
    if not len(calendar):
        raise ValueError("sessions is empty.")
    pairs = companies.drop_duplicates("cusip")
    company = pd.Series(pairs["cik"].astype(object).to_numpy(), index=pairs["cusip"].astype(str).to_numpy(), dtype=object).dropna()

    # prices by session, only of the companies
    quotes = fails.loc[fails["price"] > float(min_price), ["date", "cusip", "symbol", "price"]]
    quotes = quotes[quotes["cusip"].isin(company.index)]
    beyond = quotes.loc[quotes["date"] > calendar[-1], "date"]
    if len(beyond):                                                              # the first settlement date after the last session, if it is the next one
        following = beyond.min() if beyond.min() <= calendar[-1] + pd.Timedelta(days=5) else calendar[-1]
        quotes = quotes[quotes["date"] <= following]
    quotes = quotes.assign(cusip=quotes["cusip"].astype(str), symbol=quotes["symbol"].astype(str).str.upper(), price=quotes["price"].astype("float64"))
    quotes["place"] = calendar.searchsorted(quotes["date"].to_numpy(), side="left") - 1
    quotes = quotes[(quotes["place"] >= 0) & ~quotes["symbol"].str.fullmatch(r".*(?:ZZZ|XXX)", na=False)]         # placeholders of a delisting
    quotes = quotes.sort_values(["cusip", "place", "date"], kind="stable").drop_duplicates(["cusip", "place"])
    quotes["company"], quotes["key"] = quotes["cusip"].map(company), _letters(quotes["symbol"])

    # one share class per company
    numbers = quotes.groupby("company")["cusip"].transform("nunique")
    quotes = pd.concat([quotes[numbers == 1], _without_strays(quotes[numbers > 1], int(max_gap))])
    kept = _one_class(quotes, size, int(max_gap))
    counts = {"companies": int(quotes["company"].nunique()), "securities": int(quotes["cusip"].nunique())}
    counts["share classes left out"] = counts["securities"] - len(kept)
    quotes = quotes[quotes["cusip"].isin(kept)]
    # around a change of number both can have a price: the new one counts from its first price on
    quotes["order"] = quotes.groupby("cusip")["place"].transform("min").astype("int64")
    quotes = quotes.sort_values(["company", "place", "order"], kind="stable")
    quotes = quotes[quotes["order"] >= quotes.groupby("company", sort=False)["order"].cummax()] if len(quotes) else quotes
    quotes = quotes.drop_duplicates(["company", "place"], keep="last")
    false = _false_prices(*(quotes[c].to_numpy() for c in ("company", "cusip", "place", "price")))
    counts["false prices left out"] = int(false.sum())
    quotes = quotes[~false].reset_index(drop=True)
    if not len(quotes):
        empty = pd.DataFrame({**{c: pd.Series(dtype="float64") for c in ("close_unadj", "close", "adj_close", "split_factor")},
                              **{c: pd.Series(dtype=object) for c in ("cusip", "symbol", "company")}})
        empty.index = pd.MultiIndex.from_arrays([calendar[:0], pd.Index([], dtype=object)], names=["date", "asset"])
        empty.attrs["prices"] = counts
        return empty

    # splits and dividends of each company
    others = None
    if dividends is not None and len(dividends):
        seen = fails.groupby(["symbol", "cusip"], observed=True)["date"].agg(["min", "max"]).reset_index()
        others = pd.DataFrame({"key": _letters(seen["symbol"]), "cusip": seen["cusip"].astype(str), "min": calendar.searchsorted(seen["min"].to_numpy()),
                               "max": calendar.searchsorted(seen["max"].to_numpy())})
    ratios = _events(splits, "ratio", 15, calendar, quotes, None)
    ratios = ratios[np.abs(np.log(ratios["value"].to_numpy(dtype="float64"))) > 1e-6].reset_index(drop=True)
    cash = _events(dividends, "amount", 40, calendar, quotes, others)
    name, cusip, key, symbol = (quotes[c].to_numpy() for c in ("company", "cusip", "key", "symbol"))
    place, price = quotes["place"].to_numpy(), quotes["price"].to_numpy()
    first = np.flatnonzero(np.r_[True, name[1:] != name[:-1]])
    bounds = dict(zip(name[first], zip(first, np.r_[first[1:], len(name)])))
    same = np.r_[False, name[1:] == name[:-1]]
    change = same & np.r_[False, cusip[1:] != cusip[:-1]]
    factor, paid, paid_day = np.ones(len(quotes)), np.zeros(len(quotes)), np.full(len(quotes), -1)
    for c, group in cash.groupby("company", sort=False):
        a, b = bounds[c]
        at = np.searchsorted(place[a:b], group["day"].to_numpy())
        inside = (at > 0) & (at < b - a)
        np.add.at(paid, a + at[inside], group["value"].to_numpy()[inside])
        paid_day[a + at[inside]] = group["day"].to_numpy()[inside]
    ratios["row"] = -1
    for c, group in ratios.groupby("company", sort=False):
        a, b = bounds[c]
        rows = _place_splits(place[a:b], price[a:b], change[a:b], group["day"].to_numpy(), group["value"].to_numpy(dtype="float64"), paid[a:b], paid_day[a:b])
        ratios.loc[group.index, "row"] = np.where(rows >= 0, a + rows, -1)
    placed = ratios[ratios["row"] >= 0]
    np.multiply.at(factor, placed["row"].to_numpy(dtype="int64"), placed["value"].to_numpy(dtype="float64"))

    # where a new number is a new investment
    fresh = ~same
    for i in np.flatnonzero(change):
        value = factor[i] * price[i]
        rises = [float(np.log((value + d) / price[i - 1])) for d in (0.0, paid[i], paid[i] * factor[i])]
        for r in range(i + 1, min(i + 6, len(name))):                                            # the reverse split can show a few sessions later
            if name[r] == name[i] and place[r] <= place[i] + 5 and factor[r] < 1.0:
                rises.append(float(np.log(np.prod(factor[i:r + 1]) * price[r] / price[i - 1])))
        rise = min(rises, key=abs)
        bankrupt = len(symbol[i - 1]) == 5 and symbol[i - 1].endswith("Q") and not symbol[i].endswith("Q")
        far = place[i] - place[i - 1] > int(max_gap) and key[i] != key[i - 1]
        fresh[i] = rise > np.log(max_jump) or ((bankrupt or far) and rise > np.log(1.5))
    factor[fresh] = 1.0
    piece = np.cumsum(fresh) - 1
    head = np.flatnonzero(fresh)
    tail = np.r_[head[1:], len(quotes)] - 1

    # where a company goes on under another SEC number
    owner = np.arange(len(head))
    gone = {c: (g["day"].to_numpy(), g["value"].to_numpy(dtype="float64")) for c, g in ratios[ratios["row"] < 0].groupby("company", sort=False)}
    bridge: List[Tuple[int, int, float]] = []
    joined = 0
    if join_successors:
        starts: Dict[str, List[int]] = {}
        for s, h in enumerate(head):
            starts.setdefault(key[h], []).append(s)
        for e, i in enumerate(tail):
            for s in starts.get(key[i], []):
                h = head[s]
                if name[h] == name[i] or owner[s] != s or not 0 < place[h] - place[i] <= 10:
                    continue
                open_splits = {(int(d), float(v)) for c in (name[i], name[h]) if c in gone for d, v in zip(*gone[c]) if place[i] - 3 <= d <= place[h] + 3}
                chosen = min([(0, 1.0), *open_splits], key=lambda x: float(_apart(x[1] * price[h], price[i])))
                if _apart(chosen[1] * price[h], price[i]) <= np.log(1.15):
                    owner[s] = e
                    joined += 1
                    if chosen[1] != 1.0:
                        factor[h] = chosen[1]
                        bridge.append((h, *chosen))
                    break
    in_time = np.argsort(place[head], kind="stable")
    for s in in_time:                                                                            # a chain of successors is one series
        owner[s] = owner[owner[s]]
    number = pd.Series(name[head]).groupby(name[head]).cumcount().to_numpy()
    label = np.array([f"{name[h]}" if n == 0 else f"{name[h]}/{n + 1}" for h, n in zip(head, number)], dtype=object)
    latest = {owner[s]: s for s in in_time}
    asset = label[[latest[owner[s]] for s in piece]]
    counts.update({"series": len(latest), "new series after a jump": int((fresh & same).sum()), "joined under another SEC number": joined})
    if splits is not None:
        counts.update({"splits": len(ratios), "splits placed": len(placed) + len(bridge)})

    # put together
    order = np.lexsort((place, asset))
    back = np.empty(len(order), dtype="int64")
    back[order] = np.arange(len(order))
    asset, place, price, factor = asset[order], place[order], price[order], factor[order]
    first = np.flatnonzero(np.r_[True, asset[1:] != asset[:-1]])
    where = dict(zip(asset[first], zip(first, np.r_[first[1:], len(asset)])))
    so_far = pd.Series(np.log(factor)).groupby(asset, sort=False).cumsum().to_numpy()
    income = np.zeros(len(asset))
    if dividends is not None:
        splits_of: Dict[Any, List[Tuple[int, float]]] = {}
        for row, day, value in [*zip(placed["row"], placed["day"], placed["value"]), *bridge]:
            if not fresh[row] or any(row == b[0] for b in bridge):
                splits_of.setdefault(asset[back[row]], []).append((int(day), float(value)))
        series_of = pd.DataFrame({"company": name[order], "asset": asset}).drop_duplicates()
        given = cash.merge(series_of, on="company")
        span = given["asset"].map({k: (place[a], place[b - 1]) for k, (a, b) in where.items()})
        inside = np.array([lo < day <= hi for day, (lo, hi) in zip(given["day"], span)], dtype=bool)
        given = given[inside].drop_duplicates(["asset", "day", "value"]).sort_values("day", kind="stable")
        n = out = 0
        for k, group in given.groupby("asset", sort=False):
            a, b = where[k]
            income[a:b], used, unused = _dividend_factor(place[a:b], price[a:b], so_far[a:b], group["day"].to_numpy(), group["value"].to_numpy(dtype="float64"),
                                                         splits_of.get(k, []))
            n, out = n + used, out + unused
        counts.update({"dividends": n, "large dividends that no fall confirms": out})
    income = pd.Series(np.log1p(income)).groupby(asset, sort=False).cumsum().to_numpy()

    def from_the_end(x: np.ndarray) -> np.ndarray:
        return x - pd.Series(x).groupby(asset, sort=False).transform("last").to_numpy()

    out_frame = pd.DataFrame({
        "close_unadj": price, "close": price * np.exp(from_the_end(so_far)), "adj_close": price * np.exp(from_the_end(so_far) + from_the_end(income)),
        "split_factor": np.exp(so_far), "cusip": cusip[order], "symbol": symbol[order], "company": name[order],
    }, index=pd.MultiIndex.from_arrays([calendar[place], asset], names=["date", "asset"])).sort_index()
    out_frame.attrs["prices"] = counts
    return out_frame
