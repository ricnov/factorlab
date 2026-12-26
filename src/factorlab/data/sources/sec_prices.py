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
* Between two companies with one ticker the name decides. 99% of the pairs found on 2013 to 2026 agree in their names.

What the files cannot tell: volume, prices of days without a fail, spin-offs (a spin-off looks like a loss), and what holders were paid
when a company was taken over or wound up: the series ends with the last price. Companies whose insiders file no forms with the SEC are missing
(foreign ones, and banks that report to their own supervisor, such as First Republic and Signature Bank).

Against known closes of S&P 500 members the prices agree to 0.1% on 99.9% of the days (2013 to 2026).

Reference: SEC, "Fails-to-Deliver Data", https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data
"""
from __future__ import annotations

import io
import itertools
import re
import zipfile
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from factorlab.data.sources.finra import us_exchange_holidays
from factorlab.data.sources.sec_insiders import _sec_dates, _table

__all__ = ["issuer_symbols", "companies_of_cusips", "company_prices"]

_FILLER = frozenset(
    "INC CORP CO COM THE COMPANY CORPORATION LTD PLC LLC LP GROUP HOLDINGS HLDGS HLDG HOLDING NEW CL A B C CLASS STOCK COMMON "
    "SHS SH DEL DE NV SA AND OF TR TRUST ORD NPV PAR REIT INTL INTERNATIONAL GRP".split())
_NOT_COMMON = re.compile(
    r"\b(?:WT|WTS|WARRANTS?|PFD|RIGHTS?|RTS|RT|NOTES?|DEP SHS|DEPOSITARY SHS?|PERPETUAL|SR NT|DEBENTURE|ETF|ETN|ISHARES|FUTURES)\b"
    r"|(?<=\w )PREF(?:ERRED|D|S)?\b")                                                  # Preferred Bank and Preformed Line Products are companies
_UNIT = re.compile(r"(?<=\w )(?:UNITS?|UTS?|UIT)\b")                                  # Unit Corp is a company
_PARTNERSHIP = re.compile(r"\b(?:L ?P|LLC|TR|TRUST|PARTNERS|PRTNRS|PARTNERSHIP)\b")    # its common stock is called "common units"
_NO_TICKER = frozenset(("", "NONE", "NA", "NOTAPPLICABLE", "NYSE", "NASDAQ", "AMEX", "OTC"))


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
        Leave out what is no common stock by its number (issue numbers of bonds hold letters) or by its name (warrants, units, preferred shares,
        notes, funds).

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
        lines = lines[issue & _is_common(lines["name"])]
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
def _main_line(quotes: pd.DataFrame, overlap: int) -> List[str]:
    """
    The numbers of one share class through time, for a company with several numbers.

    ``quotes`` has a row per CUSIP with ``first``, ``last`` (positions of sessions) and ``size`` (days, or the money held in it). A number
    follows another when it starts after the other ends, or shortly before; the line that starts anywhere and collects the largest size wins.
    """
    rows = quotes.sort_values(["first", "last"], kind="stable")
    names = list(rows.index)
    first, last, size = (rows[c].to_numpy() for c in ("first", "last", "size"))
    best, back = size.astype(float).copy(), np.full(len(names), -1)
    for i in range(len(names)):
        for j in range(i):
            if last[i] > last[j] and first[i] - last[j] >= -overlap and best[j] + size[i] > best[i]:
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


def _without_false_prices(quotes: pd.DataFrame, jump: float) -> pd.DataFrame:
    """Without 1.00 in place of a new number's first prices, and without single prices far from both neighbours that agree with each other."""
    price = quotes["price"].to_numpy(dtype="float64")
    by = quotes["cusip"].to_numpy()
    first = np.r_[True, by[1:] != by[:-1]]
    still = np.logical_and.accumulate                                                            # 1.00 from the first price on, without a break
    ones = pd.Series(np.isclose(price, 1.0)).groupby(by, sort=False).transform(lambda x: still(x.to_numpy())).to_numpy(dtype=bool)
    after = pd.Series(np.where(ones, np.nan, price)).groupby(by, sort=False).bfill().to_numpy()
    with np.errstate(invalid="ignore"):
        holder = ones & (np.abs(np.log(after)) > np.log(jump))
        before, following = np.r_[np.nan, price[:-1]], np.r_[price[1:], np.nan]
        last = np.r_[first[1:], True]
        single = ~first & ~last & (np.abs(np.log(price / before)) > np.log(jump)) & (np.abs(np.log(following / before)) < np.log(1.25))
    return quotes[~(holder | single)]


def _place_splits(place: np.ndarray, price: np.ndarray, change: np.ndarray, when: np.ndarray, ratio: np.ndarray, paid: np.ndarray,
                  paid_day: np.ndarray, early: int = 3, late: int = 10, small: float = 0.095) -> np.ndarray:
    """
    The first price after each split of one series (-1: no step confirms it).

    The files can show the old price after the ex-date, so a split goes where it leaves the smallest unexplained moves around that day. Splits close
    to each other are placed together. A stock dividend of up to 10% is no larger than a day's move and is taken at its ex-date.

    ``change`` marks the first price under a new number, ``paid`` the dividend per share (as announced) between a price and the one before.
    """
    found = np.full(len(when), -1)
    order = np.argsort(when, kind="stable")
    groups: List[List[int]] = []
    for k in order:
        if groups and when[k] - when[groups[-1][-1]] <= early + late and len(groups[-1]) < 3:
            groups[-1].append(int(k))
        else:
            groups.append([int(k)])
    for group in groups:
        choices = []
        for k in group:
            lo = max(int(np.searchsorted(place, when[k] - early)), 1)
            hi = max(int(np.searchsorted(place, when[k] + late + 1)), int(np.searchsorted(place, when[k] + early + 1)) + 1)
            new = np.flatnonzero(change[lo:min(hi + 40, len(place))]) + lo                      # an old number can stay open for longer
            new = new[place[new] <= when[k] + 60]
            spots = np.unique(np.r_[np.arange(lo, min(hi, len(place))), new]).astype(int)
            sure = [i for i in new if ratio[k] < 1.0 and _is_at(when[k], place[i - 1], place[i])]
            if sure:                                                                             # a reverse split brings a new number: no need of a step
                choices.append([int(sure[0])])
                continue
            if abs(np.log(ratio[k])) <= small:
                spots = spots[spots == int(np.searchsorted(place, when[k]))]
                found[k] = int(spots[0]) if len(spots) else -1
                spots = spots[:0]
            choices.append([-1, *spots])
        places = sorted({s for c in choices for s in c if s >= 0})
        if not places:
            continue

        def left(at: int, chosen: tuple) -> float:
            """Square root of the move that the splits placed here (and the dividend) leave unexplained: it prefers one clean fit to two halves."""
            shares = float(np.prod([ratio[k] for k, s in zip(group, chosen) if s == at]))
            earlier = [ratio[k] for k, s in zip(group, chosen) if s == at and when[k] < paid_day[at]]
            same_day = [ratio[k] for k, s in zip(group, chosen) if s == at and when[k] == paid_day[at]]
            income = paid[at] * float(np.prod(earlier)) * np.array([1.0, float(np.prod(same_day))])  # per share before or after the split
            return float(np.sqrt(np.abs(np.log((shares * price[at] + income) / price[at - 1])).min()))

        nothing = {at: left(at, (-1,) * len(group)) for at in places}
        best, picked = -np.inf if all(c[0] >= 0 for c in choices) else 0.0, (-1,) * len(group)
        for chosen in itertools.product(*choices):
            used = [s for s in chosen if s >= 0]
            if not used or any(a > b >= 0 for a, b in zip(chosen, chosen[1:])):
                continue
            gain = sum(nothing[at] - left(at, chosen) for at in set(used))
            needed = 0.1 * sum(np.sqrt(abs(np.log(ratio[k]))) for k, s in zip(group, chosen) if s >= 0)
            if gain - needed > best + 1e-12:
                best, picked = gain - needed, chosen
        for k, s in zip(group, picked):
            if s >= 0:
                found[k] = s
    return found


def _nearest_user(table: Optional[pd.DataFrame], value: str, slack: int, calendar: pd.DatetimeIndex, used: pd.DataFrame) -> pd.DataFrame:
    """
    Rows of a table by ticker (``day``, ``value``), given to the ``asset`` that used the ticker nearest to the day.

    Some lists keep a company's whole history under its LATEST ticker (Ball's split of 2017, then BLL, under BALL). A row whose ticker nobody used
    around that day therefore goes to the company that took the ticker later, if it had prices then and no row of its own within 45 sessions.
    """
    if table is None or not len(table):
        return pd.DataFrame({"asset": pd.Series(dtype=object), "day": pd.Series(dtype="int64"), "value": pd.Series(dtype="float64")})
    rows = pd.DataFrame({"day": calendar.searchsorted(pd.to_datetime(table["date"]).to_numpy(), side="left"), "key": _letters(table["ticker"]),
                         "plain": ~table["ticker"].astype(str).str.contains(r"[a-z]").to_numpy(),        # small letters mark preferred shares
                         "value": pd.to_numeric(table[value], errors="coerce").to_numpy()})
    rows = rows[rows["plain"] & (rows["value"] > 0.0) & (rows["day"] > 0) & (rows["day"] < len(calendar))].reset_index(drop=True)
    rows["line"] = np.arange(len(rows))
    both = rows.merge(used, on="key")
    both["away"] = np.maximum(np.maximum(both["min"] - both["day"], both["day"] - both["max"]), 0)
    direct = both[both["away"] <= slack].sort_values(["line", "away"], kind="stable").drop_duplicates("line")
    born = used.groupby("asset", sort=False)["min"].min()
    later = both[~both["line"].isin(direct["line"]) & (both["min"] > both["day"]) & (both["asset"].map(born) <= both["day"])]
    later = later.sort_values(["line", "away"], kind="stable").drop_duplicates("line")
    own = {asset: np.sort(days.to_numpy()) for asset, days in direct.groupby("asset", sort=False)["day"]}
    free = [asset not in own or np.abs(own[asset] - day).min() > 45 for asset, day in zip(later["asset"], later["day"])]
    out = pd.concat([direct, later[np.array(free, dtype=bool)]], ignore_index=True)
    return out.drop_duplicates(["asset", "day", "value"], ignore_index=True)[["asset", "day", "value"]]


def _is_at(day: Any, before: Any, after: Any) -> Any:
    """Whether an ex-date falls between the last price of an old number and the first of the new one (the files can be late by three sessions)."""
    return (day > before - 3) & (day <= after + 1)


def _unexplained(before: float, after: float, ratios: Any, paid: float = 0.0, sure: Any = ()) -> float:
    """
    Size of the log step between two prices after the listed splits and dividends between them, taken or not, whichever explains more. The splits in
    ``sure`` are always taken.
    """
    known = float(np.prod(sure)) if len(sure) else 1.0
    maybe = known * (float(np.prod(ratios)) if len(ratios) else 1.0)
    return min(abs(np.log((s * after + d) / before)) for s in {known, maybe} for d in {0.0, float(paid), float(paid) * known})


def company_prices(fails: pd.DataFrame, companies: pd.DataFrame, sessions: Any = None, splits: Optional[pd.DataFrame] = None,
                   dividends: Optional[pd.DataFrame] = None, size: Optional[pd.Series] = None, min_price: float = 0.01,
                   max_gap: int = 60, max_jump: float = 3.0, join_successors: bool = True) -> pd.DataFrame:
    """
    One price series per company, from its first to its last price in the files.

    Parameters
    ----------
    fails : pd.DataFrame
        ``date`` (settlement), ``cusip``, ``symbol``, ``price`` (:meth:`~factorlab.data.sources.sec_fails.SecFailsClient.fails`).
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
        Longest pause in sessions between a security number and the one that continues it.
    max_jump : float
        A new number whose price is more than this many times higher or lower than the old one's, after the listed splits and dividends, starts a NEW
        series: the shares of a company that comes out of bankruptcy belong to its creditors, not to the old holders.
    join_successors : bool
        Continue a company under another SEC number when that one takes over ticker and price within two weeks (Google to Alphabet).

    Returns
    -------
    pd.DataFrame
        Indexed by ``(date, asset)``, only days with a price: ``close_unadj`` (as traded), ``close`` (on the share basis of the last day),
        ``adj_close`` (dividends put back in as well), ``split_factor`` (product of the splits so far), ``cusip``, ``symbol`` and ``company`` (the label in
        ``companies`` on that day, to join accounts by). ``asset`` is the company's label as text; a second series of it is ``"label/2"``.
        ``.attrs["prices"]`` counts what was used: companies, series, share classes left out, splits with prices around them and those placed.
    """
    if sessions is None and len(fails):
        first, last = fails["date"].min() - pd.Timedelta(days=7), fails["date"].max() - pd.Timedelta(days=1)
        sessions = pd.bdate_range(first, last).difference(us_exchange_holidays(first, last))
    calendar = pd.DatetimeIndex(pd.to_datetime(pd.Index([] if sessions is None else sessions))).unique().sort_values()
    if not len(calendar):
        raise ValueError("sessions is empty.")
    if max_jump <= 1.0:
        raise ValueError("max_jump must be above 1.")
    company = companies.drop_duplicates("cusip").set_index(companies.drop_duplicates("cusip")["cusip"].astype(str))["cik"]
    quotes = fails.loc[fails["price"] > float(min_price), ["date", "cusip", "symbol", "price"]]
    beyond = quotes.loc[quotes["date"] > calendar[-1], "date"]
    if len(beyond):                                                              # the first settlement date after the last session, if it is the next one
        following = beyond.min() if beyond.min() <= calendar[-1] + pd.Timedelta(days=5) else calendar[-1]
        quotes = quotes[quotes["date"] <= following]
    quotes = quotes.assign(cusip=quotes["cusip"].astype(str), symbol=quotes["symbol"].astype(str).str.upper())
    quotes = quotes[quotes["cusip"].isin(company.index)]
    quotes["place"] = calendar.searchsorted(quotes["date"].to_numpy(), side="left") - 1
    quotes = quotes[(quotes["place"] >= 0) & ~quotes["symbol"].str.fullmatch(r".*(?:ZZZ|XXX)", na=False)]         # placeholders of a delisting
    quotes = quotes.sort_values(["cusip", "place", "date"], kind="stable").drop_duplicates(["cusip", "place"])
    before = len(quotes)
    quotes = _without_false_prices(quotes, float(max_jump))
    counts = {"false prices left out": before - len(quotes)}
    quotes["company"] = quotes["cusip"].map(company)

    # one share class per company
    numbers = quotes.groupby("company")["cusip"].transform("nunique")
    quotes = pd.concat([quotes[numbers == 1], _without_strays(quotes[numbers > 1], int(max_gap))])
    lives = quotes.groupby("cusip").agg(company=("company", "first"), first=("place", "min"), last=("place", "max"), days=("place", "size"))
    lives["size"] = lives["days"].astype(float) if size is None else size.groupby(level=0).sum().reindex(lives.index).fillna(0.0) + 1e-9 * lives["days"]
    several = lives[lives.groupby("company")["days"].transform("size") > 1]
    kept = set(lives.index) - set(several.index)
    for _, group in several.groupby("company", sort=False):
        kept.update(_main_line(group, int(max_gap) // 4))
    counts.update({"companies": int(lives["company"].nunique()), "securities": len(lives), "share classes left out": len(lives) - len(kept)})
    quotes = quotes[quotes["cusip"].isin(kept)]
    # around a change of number both can have a price: the new one counts from its first price on
    quotes["order"] = quotes["cusip"].map(lives["first"])
    quotes = quotes.sort_values(["company", "place", "order"], kind="stable")
    quotes = quotes[quotes["order"] >= quotes.groupby("company", sort=False)["order"].cummax()]
    quotes = quotes.drop_duplicates(["company", "place"], keep="last").reset_index(drop=True)
    quotes["key"] = _letters(quotes["symbol"])

    # where a new number is a new investment, and where a company goes on under another SEC number
    def users(of: str) -> pd.DataFrame:
        return quotes.groupby(["key", of], sort=False)["place"].agg(["min", "max"]).reset_index().rename(columns={of: "asset"})

    def between(table: Dict[Any, pd.DataFrame], owners: Any, lo: int, hi: int) -> pd.DataFrame:
        parts = [table[o] for o in dict.fromkeys(owners) if o in table]
        rows = pd.concat(parts).drop_duplicates(["day", "value"]) if parts else pd.DataFrame({"day": [], "value": []})
        return rows[(rows["day"] >= lo) & (rows["day"] <= hi)]

    split_of = dict(tuple(_nearest_user(splits, "ratio", 15, calendar, users("company")).groupby("asset", sort=False)))
    paid_of = dict(tuple(_nearest_user(dividends, "amount", 40, calendar, users("company")).groupby("asset", sort=False)))
    names, place, price = quotes["company"].to_numpy(), quotes["place"].to_numpy(), quotes["price"].to_numpy(dtype="float64")
    symbol, key, cusip = quotes["symbol"].to_numpy(), quotes["key"].to_numpy(), quotes["cusip"].to_numpy()
    same = np.r_[False, names[1:] == names[:-1]]
    change = same & np.r_[False, cusip[1:] != cusip[:-1]]
    fresh = ~same
    false = np.zeros(len(quotes), dtype=bool)

    def jump(i: int, k: int) -> float:
        """What stays unexplained between the last price of the old number and the k-th price from the change on."""
        lo, hi = place[i - 1], place[k]
        listed = between(split_of, names[i:i + 1], lo - 15, hi + 3)
        sure = (listed["value"] < 1.0) & _is_at(listed["day"], lo, hi)
        cash = between(paid_of, names[i:i + 1], lo + 1, hi)["value"].sum()
        return _unexplained(price[i - 1], price[k], listed.loc[~sure, "value"], cash, listed.loc[sure, "value"])

    for i in np.flatnonzero(change):
        step = jump(i, i)
        if step > np.log(max_jump):                                                              # up to five false prices can open a new number
            for k in range(i + 1, min(i + 6, len(quotes))):
                if cusip[k] != cusip[i] or names[k] != names[i]:
                    break
                if abs(np.log(price[k] / price[i])) > np.log(max_jump) and jump(i, k) <= np.log(1.5):
                    false[i:k] = True
                    step = jump(i, k)
                    break
        bankrupt = len(symbol[i - 1]) == 5 and symbol[i - 1].endswith("Q") and not symbol[i].endswith("Q")
        far = place[i] - place[i - 1] > int(max_gap)
        fresh[i] = step > np.log(max_jump) or ((bankrupt or (far and key[i] != key[i - 1])) and step > np.log(1.5))
    counts["false prices left out"] += int(false.sum())
    if false.any():
        fresh = fresh & ~false
        quotes, fresh, same = quotes[~false].reset_index(drop=True), fresh[~false], same[~false]
        names, place, price, key = names[~false], place[~false], price[~false], key[~false]
    piece = np.cumsum(fresh) - 1
    head, tail = np.flatnonzero(fresh), np.r_[np.flatnonzero(fresh)[1:], len(quotes)] - 1
    owner = np.arange(len(head))
    joined = 0
    if join_successors:
        starts: Dict[str, List[int]] = {}
        for s in range(len(head)):
            starts.setdefault(key[head[s]], []).append(s)
        for e in range(len(head)):
            i = tail[e]
            near = [s for s in starts.get(key[i], []) if names[head[s]] != names[i] and 0 < place[head[s]] - place[i] <= 10 and owner[s] == s]
            for s in near:
                ratios = between(split_of, (names[i], names[head[s]]), place[i] - 3, place[head[s]] + 3)
                if _unexplained(price[i], price[head[s]], ratios["value"]) <= np.log(1.15):
                    owner[s] = e
                    joined += 1
                    break
    for s in np.argsort(place[head], kind="stable"):                                             # a chain of successors is one series
        owner[s] = owner[owner[s]]
    number = pd.Series(names[head]).groupby(names[head]).cumcount().to_numpy()
    label = np.array([f"{names[h]}" if n == 0 else f"{names[h]}/{n + 1}" for h, n in zip(head, number)], dtype=object)
    latest = pd.Series(np.arange(len(head))[np.argsort(place[head], kind="stable")]).groupby(owner[np.argsort(place[head], kind="stable")]).last()
    quotes["asset"] = label[latest.reindex(owner[piece]).to_numpy()]
    counts.update({"series": int(quotes["asset"].nunique()), "new series after a jump": int((fresh & same).sum()), "joined under another SEC number": joined})

    quotes = quotes.sort_values(["asset", "place"], kind="stable").reset_index(drop=True)
    names, place, price = quotes["asset"].to_numpy(), quotes["place"].to_numpy(), quotes["price"].to_numpy(dtype="float64")
    change = np.r_[False, (quotes["cusip"].to_numpy()[1:] != quotes["cusip"].to_numpy()[:-1]) & (names[1:] == names[:-1])]
    start = np.flatnonzero(np.r_[True, names[1:] != names[:-1]])
    stop = dict(zip(names[start], np.r_[start[1:], len(names)]))
    begin = dict(zip(names[start], start))
    used = users("asset")
    factor, paid, paid_day = np.ones(len(quotes)), np.zeros(len(quotes)), np.full(len(quotes), -1)
    cash = _nearest_user(dividends, "amount", 40, calendar, used)
    cash["at"] = -1
    for asset, group in cash.groupby("asset", sort=False):
        a, b = begin[asset], stop[asset]
        at = np.searchsorted(place[a:b], group["day"].to_numpy())                                # the first price from the ex-date on
        cash.loc[group.index, "at"] = np.where((at > 0) & (at < b - a), a + at, -1)
    cash = cash[cash["at"] >= 0]
    np.add.at(paid, cash["at"].to_numpy(dtype="int64"), cash["value"].to_numpy())
    paid_day[cash["at"].to_numpy(dtype="int64")] = cash["day"].to_numpy()

    ratios_of = _nearest_user(splits, "ratio", 15, calendar, used)
    ratios_of = ratios_of[np.abs(np.log(ratios_of["value"].to_numpy(dtype="float64"))) > 1e-6].drop_duplicates(["asset", "day"])
    basis: Dict[Any, List[Any]] = {}
    for asset, group in ratios_of.groupby("asset", sort=False):
        a, b = begin[asset], stop[asset]
        when, ratio = group["day"].to_numpy(), group["value"].to_numpy(dtype="float64")
        steps = _place_splits(place[a:b], price[a:b], change[a:b], when, ratio, paid[a:b], paid_day[a:b])
        for step, day, value in zip(steps, when, ratio):
            if step >= 0:
                factor[a + step] *= value
                basis.setdefault(asset, []).append((day, value))
    if splits is not None:
        counts.update({"splits": len(ratios_of), "splits placed": sum(len(v) for v in basis.values())})
    so_far = pd.Series(np.log(factor)).groupby(names, sort=False).cumsum().to_numpy()

    income = np.zeros(len(quotes))
    if len(cash):
        at = cash["at"].to_numpy(dtype="int64")
        shares = np.array([np.prod([v for d, v in basis.get(asset, ()) if d < day]) for asset, day in zip(cash["asset"], cash["day"])])
        same_day = np.array([np.prod([v for d, v in basis.get(asset, ()) if d == day]) for asset, day in zip(cash["asset"], cash["day"])])
        amount = cash["value"].to_numpy() * shares / np.exp(so_far[at])                          # per share of the first price after it
        before = price[at - 1] * np.exp(so_far[at - 1] - so_far[at])
        move = lambda x: np.abs(np.log((price[at] + x) / before))                                # noqa: E731
        amount = np.where(move(amount * same_day) < move(amount), amount * same_day, amount)     # split and dividend on one day: either share count
        fits = amount < 0.985 * before
        np.add.at(income, at[fits], amount[fits] / price[at[fits]])
        counts["dividends"] = int(fits.sum())
    income = pd.Series(np.log1p(income)).groupby(names, sort=False).cumsum().to_numpy()
    at_end = lambda x: pd.Series(x).groupby(names, sort=False).transform("last").to_numpy()      # noqa: E731
    out = pd.DataFrame({
        "close_unadj": price, "close": price * np.exp(so_far - at_end(so_far)),
        "adj_close": price * np.exp(so_far - at_end(so_far) + income - at_end(income)),
        "split_factor": np.exp(so_far), "cusip": quotes["cusip"].to_numpy(), "symbol": quotes["symbol"].to_numpy(), "company": quotes["company"].to_numpy(),
    }, index=pd.MultiIndex.from_arrays([calendar[place], names], names=["date", "asset"])).sort_index()
    out.attrs["prices"] = counts
    return out
