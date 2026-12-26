"""
Closing prices of all US stocks, dead companies included, from free files of the SEC.

Free price services keep the companies that still trade. A test on them alone is a test on survivors. The SEC's
fails-to-deliver files are the free way out: for every settlement date they give the CLOSING PRICE of each security with an
open fail, and a security that later goes bankrupt or is taken over stays in the old files. A company of more than 300 million dollars
has a price on about two days in five: enough for monthly tests.

Three steps turn them into a panel:

1. :func:`issuer_symbols` reads which company used which ticker when, from the insiders' forms (each names the company's SEC
   number and its ticker of the day). :func:`companies_of_cusips` joins the two by ticker AND by name, because letters pass from one
   company to another.
2. :func:`company_prices` makes one series per company. A company with several share classes keeps ONE of them; a new security
   number (a reverse split, a new holding company) continues the old one.
3. Splits and cash dividends come from a table with tickers, such as those of ``MassiveClient.splits()`` and ``.dividends()``.

Traps, handled here:

* The file of a settlement date gives the close of the session BEFORE it.
* After a split the files go on showing the old price for up to three sessions, until the trades made before it have settled. The step is
  therefore looked for in the prices around the date, and a split that no step confirms is left out.
* Between two companies with one ticker the name decides. 99% of the pairs found on 2013 to 2026 agree in their names.

What the files cannot tell: volume, prices of days without a fail, spin-offs (a spin-off looks like a loss), and what holders were paid
when a company was taken over or wound up: the series ends with the last price.

Against known closes of S&P 500 members the prices agree to 0.1% on 99.9% of the days (2013 to 2026).

Reference: SEC, "Fails-to-Deliver Data", https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from factorlab.data.sources.sec_insiders import _sec_dates, _table

__all__ = ["issuer_symbols", "companies_of_cusips", "company_prices"]

_FILLER = frozenset(
    "INC CORP CO COM THE COMPANY CORPORATION LTD PLC LLC LP GROUP HOLDINGS HLDGS HLDG HOLDING NEW CL A B C CLASS STOCK COMMON "
    "SHS SH DEL DE NV SA AND OF TR TRUST ORD NPV PAR REIT INTL INTERNATIONAL GRP".split())
_NOT_COMMON = re.compile(
    r"\b(?:WT|WTS|WARRANTS?|UNITS?|UTS?|UIT|PFD|PREF\w*|RIGHTS?|RTS|RT|NOTES?|DEP SHS|DEPOSITARY SHS?|PERPETUAL|SR NT|DEBENTURE|"
    r"ETF|ETN|ISHARES|FUTURES)\b")
_NO_TICKER = frozenset(("", "NONE", "NA", "NOTAPPLICABLE"))


def _letters(text: pd.Series) -> pd.Series:
    """Capital letters and digits only: BRK.B, BRK-B and BRK/B are one ticker."""
    return text.fillna("").astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)


def _words(name: str) -> List[str]:
    clean = re.sub(r"[^A-Z0-9 ]", " ", str(name).upper().replace("'", ""))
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
    symbol = forms["ISSUERTRADINGSYMBOL"].fillna("").str.upper().str.replace(r"^\s*(?:NYSE|NASDAQ|AMEX|OTC\w*)\s*[:/ ]\s*", "", regex=True)
    table = pd.DataFrame({"cik": forms["ISSUERCIK"].astype(str).str.strip().str.zfill(10), "symbol": _letters(symbol),
                          "name": forms["ISSUERNAME"].fillna("").str.strip(), "filed": _sec_dates(forms["FILING_DATE"])})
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
        lines = lines[issue & ~lines["name"].str.upper().str.contains(_NOT_COMMON)]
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
def _main_line(quotes: pd.DataFrame, gap: int) -> List[str]:
    """
    The numbers of one share class through time, for a company with several numbers.

    ``quotes`` has a row per CUSIP with ``first``, ``last`` (positions of sessions) and ``size`` (days, or the money held in it). A number
    follows another when it starts about when the other ends; the line that starts anywhere and collects the largest size wins.
    """
    rows = quotes.sort_values(["first", "last"], kind="stable")
    names = list(rows.index)
    first, last, size = (rows[c].to_numpy() for c in ("first", "last", "size"))
    best, back = size.astype(float).copy(), np.full(len(names), -1)
    for i in range(len(names)):
        for j in range(i):
            follows = last[i] > last[j] and -gap // 4 <= first[i] - last[j] <= gap
            if follows and best[j] + size[i] > best[i]:
                best[i], back[i] = best[j] + size[i], j
    line, i = [], int(np.argmax(best))
    while i >= 0:
        line.append(names[i])
        i = int(back[i])
    return line[::-1]


def _split_steps(position: np.ndarray, price: np.ndarray, when: np.ndarray, ratio: np.ndarray, early: int, late: int):
    """Places of the prices that are the first ones after each split (-1: no step confirms it)."""
    found = np.full(len(when), -1)
    for k, (day, factor) in enumerate(zip(when, ratio)):
        lo = max(int(np.searchsorted(position, day - early)), 1)
        hi = min(max(int(np.searchsorted(position, day + late + 1)), lo + 1), len(position))
        if lo >= hi:
            continue
        places = np.arange(lo, hi)
        step = np.log(price[places] / price[places - 1])
        gain = np.abs(step) - np.abs(step + np.log(factor))                                     # how much better the split explains it
        if gain.max() > 0.0:
            found[k] = places[int(np.argmax(gain))]
    return found


def company_prices(fails: pd.DataFrame, companies: pd.DataFrame, sessions: Any, splits: Optional[pd.DataFrame] = None,
                   dividends: Optional[pd.DataFrame] = None, size: Optional[pd.Series] = None, min_price: float = 0.01,
                   max_gap: int = 60) -> pd.DataFrame:
    """
    One price series per company, from its first to its last price in the files.

    Parameters
    ----------
    fails : pd.DataFrame
        ``date`` (settlement), ``cusip``, ``symbol``, ``price`` (:meth:`~factorlab.data.sources.sec_fails.SecFailsClient.fails`).
    companies : pd.DataFrame
        ``cusip`` and ``cik`` (:func:`companies_of_cusips`, or a table of your own; any label can stand for the company).
    sessions : sequence of dates
        Trading days. A price is given to the session before its settlement date.
    splits, dividends : pd.DataFrame, optional
        ``date`` (ex-date), ``ticker`` and ``ratio`` (4.0 for four new shares for one) or ``amount`` (dollars per share, as paid):
        ``MassiveClient.splits()`` and ``.dividends()``. A row goes to the company that used the ticker at the time.
    size : pd.Series, optional
        Weight of each CUSIP in the choice among a company's share classes, for example the dollars that Form 13F managers hold of it. Without
        it the class with prices on most days is kept.
    max_gap : int
        Longest pause in sessions between a security number and the one that follows it.

    Returns
    -------
    pd.DataFrame
        Indexed by ``(date, asset)``, only days with a price: ``close_unadj`` (as traded), ``close`` (on the share basis of the last day),
        ``adj_close`` (dividends put back in as well), ``split_factor`` (product of the splits so far), ``cusip`` and ``symbol``.
        ``.attrs["prices"]`` counts what was used: companies, share classes left out, splits with prices around them and those confirmed.
    """
    calendar = pd.DatetimeIndex(pd.to_datetime(pd.Index(sessions))).unique().sort_values()
    if not len(calendar):
        raise ValueError("sessions is empty.")
    company = companies.drop_duplicates("cusip").set_index(companies.drop_duplicates("cusip")["cusip"].astype(str))["cik"]
    quotes = fails.loc[fails["price"] > float(min_price), ["date", "cusip", "symbol", "price"]]
    quotes = quotes.assign(cusip=quotes["cusip"].astype(str), symbol=quotes["symbol"].astype(str).str.upper())
    quotes = quotes[quotes["cusip"].isin(company.index)]
    quotes["place"] = calendar.searchsorted(quotes["date"].to_numpy(), side="left") - 1
    quotes = quotes[(quotes["place"] >= 0) & ~quotes["symbol"].str.fullmatch(r".*(?:ZZZ|XXX)", na=False)]         # placeholders of a delisting
    quotes = quotes.sort_values(["cusip", "place", "date"], kind="stable").drop_duplicates(["cusip", "place"])
    quotes["asset"] = quotes["cusip"].map(company)

    lives = quotes.groupby("cusip").agg(asset=("asset", "first"), first=("place", "min"), last=("place", "max"), days=("place", "size"))
    lives["size"] = lives["days"].astype(float) if size is None else size.groupby(level=0).sum().reindex(lives.index).fillna(0.0) + 1e-9 * lives["days"]
    several = lives[lives.groupby("asset")["days"].transform("size") > 1]
    kept = set(lives.index) - set(several.index)
    for _, group in several.groupby("asset", sort=False):
        kept.update(_main_line(group, int(max_gap)))
    counts = {"companies": int(lives["asset"].nunique()), "securities": len(lives), "share classes left out": len(lives) - len(kept)}
    quotes = quotes[quotes["cusip"].isin(kept)]
    # around a change of number both can have a price: the old one counts until it ends
    order = quotes["cusip"].map(lives["first"])
    quotes = quotes.assign(order=order).sort_values(["asset", "place", "order"], kind="stable").drop_duplicates(["asset", "place"]).reset_index(drop=True)

    key = _letters(quotes["symbol"])
    factor, paid = np.ones(len(quotes)), np.zeros(len(quotes))
    bounds = quotes.groupby("asset", sort=False)["place"].agg(["size"])["size"].cumsum()
    stop = dict(zip(bounds.index, bounds.to_numpy()))
    start = dict(zip(bounds.index, np.r_[0, bounds.to_numpy()[:-1]]))
    place, price = quotes["place"].to_numpy(), quotes["price"].to_numpy(dtype="float64")
    used = quotes.assign(key=key).groupby(["key", "asset"], sort=False)["place"].agg(["min", "max"]).reset_index()

    def of_companies(table: pd.DataFrame, value: str, slack: int) -> pd.DataFrame:
        """Rows of a table by ticker, given to the company that used the ticker nearest to the day."""
        rows = pd.DataFrame({"day": calendar.searchsorted(pd.to_datetime(table["date"]).to_numpy(), side="left"), "key": _letters(table["ticker"]),
                             "plain": ~table["ticker"].astype(str).str.contains(r"[a-z]"), "value": pd.to_numeric(table[value], errors="coerce")})
        rows = rows[rows["plain"] & (rows["value"] > 0.0) & (rows["day"] > 0) & (rows["day"] < len(calendar))].reset_index(drop=True)
        rows["line"] = np.arange(len(rows))                                                      # small letters mark preferred shares
        both = rows.merge(used, on="key")
        both["away"] = np.maximum(np.maximum(both["min"] - both["day"], both["day"] - both["max"]), 0)
        both = both[both["away"] <= slack].sort_values(["line", "away"], kind="stable").drop_duplicates("line")
        return both.drop_duplicates(["asset", "day", "value"])

    if splits is not None and len(splits):
        table = of_companies(splits, "ratio", 15)
        table = table[np.abs(np.log(table["value"])) > 1e-6].drop_duplicates(["asset", "day"])
        confirmed = 0
        for asset, group in table.groupby("asset", sort=False):
            a, b = start[asset], stop[asset]
            steps = _split_steps(place[a:b], price[a:b], group["day"].to_numpy(), group["value"].to_numpy(), 3, 10)
            for step, ratio in zip(steps, group["value"]):
                if step >= 0:
                    factor[a + step] *= ratio
                    confirmed += 1
        counts.update({"splits": len(table), "splits confirmed by a step": confirmed})
    if dividends is not None and len(dividends):
        table = of_companies(dividends, "amount", 40)
        n = 0
        for asset, group in table.groupby("asset", sort=False):
            a, b = start[asset], stop[asset]
            at = np.searchsorted(place[a:b], group["day"].to_numpy())                            # the first price from the ex-date on
            inside = (at > 0) & (at < b - a)
            share = group["value"].to_numpy()[inside] / price[a + at[inside] - 1]
            fits = share < 0.985
            np.add.at(paid, a + at[inside][fits], -np.log1p(-share[fits]))
            n += int(fits.sum())
        counts["dividends"] = n

    by = quotes["asset"].to_numpy()
    so_far = pd.Series(np.log(factor)).groupby(by, sort=False).cumsum()
    income = pd.Series(paid).groupby(by, sort=False).cumsum()
    at_end = lambda x: x.groupby(by, sort=False).transform("last").to_numpy()                    # noqa: E731
    out = pd.DataFrame({
        "close_unadj": price, "close": price * np.exp(so_far.to_numpy() - at_end(so_far)),
        "adj_close": price * np.exp(so_far.to_numpy() - at_end(so_far) + income.to_numpy() - at_end(income)),
        "split_factor": np.exp(so_far.to_numpy()), "cusip": quotes["cusip"].to_numpy(), "symbol": quotes["symbol"].to_numpy(),
    }, index=pd.MultiIndex.from_arrays([calendar[place], by], names=["date", "asset"])).sort_index()
    out.attrs["prices"] = counts
    return out
