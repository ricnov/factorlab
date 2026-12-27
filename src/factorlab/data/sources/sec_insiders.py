"""
Trades of company insiders from the SEC's Forms 3, 4 and 5, and what they say point in time.

Officers, directors and holders of more than 10% must report a trade in their company's shares within two business
days (Form 4; a few small ones once a year on Form 5). The SEC publishes the content of all these forms as one zip file
of tables per quarter, from January 2006, free and without a key ("Insider Transactions Data Sets").

* :class:`SecInsiderClient` downloads the quarterly files and keeps the open-market trades of the companies you ask for.
* :func:`parse_insider_quarter` reads one such file.
* :func:`classify_insider_trades` marks the trades of ROUTINE insiders (Cohen, Malloy and Pomorski 2012).
* :func:`insider_silence_events` finds insiders who traded in a calendar month of two years running and then did not
  (Hong and Li 2019).
* :func:`insider_panel` puts both on the rows of an equity panel, each value on the first row on which it was known.

Point in time
-------------
The data sets give the day a form was filed, not the hour, and EDGAR takes these forms until 10 p.m. Eastern Time. A
trade therefore counts from the first session AFTER the filing date. Whether an insider is "routine" is read from the
filings that were public before the trade was, and a month without a trade is called silent only a few sessions after
it has ended.

What the files hold, and what is left out here
----------------------------------------------
Only the codes P and S (purchases and sales in the open market or in private) are kept: grants, option exercises,
gifts and tax withholdings say little about what an insider thinks. Amended forms (4/A) are left out, because the
data sets do not say which row they replace. Preferred shares, notes and warrants are left out by their title. Since
April 2023 the form has a box for trades under a Rule 10b5-1 plan (a schedule fixed months ahead); before that, plans
are recognised by a footnote or a remark that names the rule, which is common practice but was not required.

A trade that several related filers report, each on a form of their own (a fund, its manager and the director who runs it),
is counted once. A company for which the files hold no form of any kind, or none yet, is missing and not "without news".

References
----------
* Cohen, L., Malloy, C. and Pomorski, L. (2012), "Decoding Inside Information", Journal of Finance 67(3), 1009-1043.
* Hong, C. and Li, F. (2019), "The Information Content of Sudden Insider Silence", Journal of Financial and
  Quantitative Analysis 54(4), 1499-1538.
* SEC, "Insider Transactions Data Sets",
  https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets
"""
from __future__ import annotations

import io
import re
import warnings
import zipfile
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from factorlab.data.sources._http import DataSourceError, HttpClient
from factorlab.data.sources.edgar import EdgarClient, normalize_cik

__all__ = [
    "INSIDER_DATA_PAGE",
    "INSIDER_PANEL_COLUMNS",
    "INSIDER_TRADE_COLUMNS",
    "SecInsiderClient",
    "parse_insider_quarter",
    "join_insider_quarters",
    "classify_insider_trades",
    "insider_silence_events",
    "insider_panel",
]

INSIDER_DATA_PAGE = "https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets"
FIRST_QUARTER = pd.Period("2006Q1", freq="Q")

#: Columns of the table of trades: one row per transaction line of a form.
INSIDER_TRADE_COLUMNS = (
    "accession", "filed", "cik", "symbol", "owner", "officer", "director", "ten_percent_owner", "traded", "code",
    "shares", "price", "held_after", "title", "planned",
)
#: Columns that :func:`insider_panel` adds to a panel.
INSIDER_PANEL_COLUMNS = ("insider_buys", "insider_sales", "insider_silent_sellers", "insider_silent_buyers")

_PLAN = re.compile(r"10b-?5\s*-?\s*1", re.IGNORECASE)
_NOT_COMMON = re.compile(r"prefer|\bpref\b|\bpfd\b|depositary shares|debenture|\bnotes?\b|warrant|\bbonds?\b|convertible|phantom", re.IGNORECASE)
_TRUE = {"1", "true", "y", "yes"}


# ---------------------------------------------------------------------------------------------------------- reading
def _member(archive: zipfile.ZipFile, name: str) -> str:
    """Path of a table inside the archive, whatever folder it sits in."""
    for path in archive.namelist():
        if Path(path).name.upper() == f"{name}.TSV":
            return path
    raise DataSourceError(f"The archive has no table {name}.tsv; it holds {archive.namelist()[:8]}.")


def _table(archive: zipfile.ZipFile, name: str, columns: Sequence[str], required: Sequence[str]) -> pd.DataFrame:
    """One tab-separated table of the archive as text. Quotes are text in these files, not delimiters."""
    with archive.open(_member(archive, name)) as handle:
        table = pd.read_csv(handle, sep="\t", dtype=str, quoting=3, usecols=lambda c: c in columns, on_bad_lines="skip",
                            encoding="utf-8", encoding_errors="replace")
    missing = [c for c in required if c not in table.columns]
    if missing:
        raise DataSourceError(f"{name}.tsv has no column {missing[0]!r}; the SEC may have changed the layout of the file.")
    return table.reindex(columns=list(columns))


def _sec_dates(text: pd.Series) -> pd.Series:
    """Dates written as 31-MAR-2006 (the data sets) or 2006-03-31; a mistyped year (0015) is missing."""
    out = pd.to_datetime(text, format="%d-%b-%Y", errors="coerce")
    rest = out.isna() & text.notna()
    if rest.any():
        out = out.where(~rest, pd.to_datetime(text.where(rest), format="%Y-%m-%d", errors="coerce"))
    return out.where(out.dt.year.between(1900, 2200)).astype("datetime64[ns]")


def parse_insider_quarter(source: Union[bytes, str, Path, BinaryIO], ciks: Optional[Iterable[Any]] = None) -> pd.DataFrame:
    """
    The open-market trades in one quarterly file of the SEC's Insider Transactions Data Sets.

    Parameters
    ----------
    source : bytes, path or file
        The zip archive.
    ciks : iterable, optional
        SEC numbers of the companies to keep (all without it).

    Returns
    -------
    pd.DataFrame
        One row per transaction with the columns :data:`INSIDER_TRADE_COLUMNS`. ``owner`` is the SEC number of the
        first person on the form; ``officer``, ``director`` and ``ten_percent_owner`` are true when any person on it is
        one. ``held_after`` is the number of shares owned after the trade; ``planned`` marks a trade under a Rule 10b5-1 plan
        (the box, or a footnote or remark that names the rule).

        ``.attrs["first_form"]`` gives, by SEC number, the day of the first form of ANY kind filed for each company in the
        file: whether its insiders can be seen at all.
    """
    opened = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    with zipfile.ZipFile(opened) as archive:
        forms = _table(archive, "SUBMISSION", ("ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK",
                                               "ISSUERTRADINGSYMBOL", "AFF10B5ONE", "REMARKS"),
                       ("ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK"))
        forms = forms.assign(cik=forms["ISSUERCIK"].astype(str).str.strip().str.zfill(10))
        if ciks is not None:
            forms = forms[forms["cik"].isin({normalize_cik(c) for c in ciks})]
        first_form = _sec_dates(forms["FILING_DATE"]).groupby(forms["cik"]).min().dropna().to_dict()
        forms = forms[forms["DOCUMENT_TYPE"].astype(str).str.strip().isin(["4", "5"])]
        forms = forms.drop_duplicates("ACCESSION_NUMBER")
        trades = _table(archive, "NONDERIV_TRANS", ("ACCESSION_NUMBER", "SECURITY_TITLE", "TRANS_DATE", "TRANS_CODE",
                                                    "TRANS_SHARES", "TRANS_PRICEPERSHARE", "SHRS_OWND_FOLWNG_TRANS"),
                        ("ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"))
        code = trades["TRANS_CODE"].astype(str).str.strip().str.upper()
        trades = trades[code.isin(["P", "S"]) & trades["ACCESSION_NUMBER"].isin(forms["ACCESSION_NUMBER"])]
        used = set(trades["ACCESSION_NUMBER"])
        owners = _table(archive, "REPORTINGOWNER", ("ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"),
                        ("ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"))
        owners = owners[owners["ACCESSION_NUMBER"].isin(used)]
        notes = _table(archive, "FOOTNOTES", ("ACCESSION_NUMBER", "FOOTNOTE_TXT"), ("ACCESSION_NUMBER", "FOOTNOTE_TXT"))
        notes = notes[notes["ACCESSION_NUMBER"].isin(used)]

    def names_the_rule(text: pd.Series) -> pd.Series:
        return text.map(lambda words: isinstance(words, str) and _PLAN.search(words) is not None).astype(bool)

    with_plan = set(notes["ACCESSION_NUMBER"][names_the_rule(notes["FOOTNOTE_TXT"])])
    with_plan |= set(forms["ACCESSION_NUMBER"][names_the_rule(forms["REMARKS"])])
    role = owners["RPTOWNER_RELATIONSHIP"].fillna("").astype(str).str.lower()
    people = pd.DataFrame({"accession": owners["ACCESSION_NUMBER"], "owner": owners["RPTOWNERCIK"].astype(str).str.strip().str.zfill(10),
                           "officer": role.str.contains("officer"), "director": role.str.contains("director"),
                           "ten_percent_owner": role.str.contains("tenpercent")})
    people = people.groupby("accession", sort=False).agg({"owner": "first", "officer": "max", "director": "max", "ten_percent_owner": "max"})

    out = trades.merge(forms, on="ACCESSION_NUMBER", how="left").merge(people, left_on="ACCESSION_NUMBER", right_index=True, how="left")
    box = out["AFF10B5ONE"].fillna("").astype(str).str.strip().str.lower().isin(_TRUE)
    table = pd.DataFrame({
        "accession": out["ACCESSION_NUMBER"].astype(str), "filed": _sec_dates(out["FILING_DATE"]), "cik": out["cik"].astype(str),
        "symbol": out["ISSUERTRADINGSYMBOL"].fillna("").astype(str).str.strip().str.upper(), "owner": out["owner"].fillna("").astype(str),
        **{role: out[role].fillna(False).astype(bool) for role in ("officer", "director", "ten_percent_owner")},
        "traded": _sec_dates(out["TRANS_DATE"]), "code": out["TRANS_CODE"].astype(str).str.strip().str.upper(),
        "shares": pd.to_numeric(out["TRANS_SHARES"], errors="coerce").astype("float64"),
        "price": pd.to_numeric(out["TRANS_PRICEPERSHARE"], errors="coerce").astype("float64"),
        "held_after": pd.to_numeric(out["SHRS_OWND_FOLWNG_TRANS"], errors="coerce").astype("float64"),
        "title": out["SECURITY_TITLE"].fillna("").astype(str).str.strip(),
        "planned": box | out["ACCESSION_NUMBER"].isin(with_plan),
    })
    table = table[table["filed"].notna() & (table["traded"] <= table["filed"]) & (table["shares"] > 0.0)]
    table = table[~table["title"].map(lambda text: _NOT_COMMON.search(text) is not None).astype(bool)]
    table = table.reset_index(drop=True)[list(INSIDER_TRADE_COLUMNS)]
    table.attrs["first_form"] = first_form
    return table


def join_insider_quarters(tables: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Tables of :func:`parse_insider_quarter` as one, with the day of each company's first form in any of them."""
    first: Dict[str, pd.Timestamp] = {}
    parts = []
    for table in tables:
        for number, day in table.attrs.get("first_form", {}).items():
            first[number] = min(day, first.get(number, day))
        part = table.copy(deep=False)
        part.attrs = {}
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out.attrs["first_form"] = first
    return out


class SecInsiderClient:
    """
    Quarterly files of the SEC's Insider Transactions Data Sets.

    Parameters
    ----------
    user_agent, cache_dir, requests_per_second, http
        As in :class:`~factorlab.data.sources.edgar.EdgarClient`: the SEC wants automated clients to identify themselves
        (``SEC_USER_AGENT``). Each finished quarter is downloaded once (about 10 MB) and kept in the cache.
    """

    def __init__(self, user_agent: Optional[str] = None, cache_dir: Union[str, Path, bool, None] = None,
                 requests_per_second: float = 5.0, http: Optional[HttpClient] = None):
        self.http = http if http is not None else EdgarClient(user_agent, cache_dir, requests_per_second).http
        self._links: Optional[Dict[pd.Period, str]] = None

    def quarters(self) -> List[pd.Period]:
        """The quarters the SEC offers, oldest first (read from its page, once a day)."""
        return sorted(self._addresses())

    def _addresses(self) -> Dict[pd.Period, str]:
        if self._links is None:
            page = self.http.get_text(INSIDER_DATA_PAGE, max_age=86400.0)
            found = re.findall(r'href="([^"]*?(\d{4})q([1-4])_form345\.zip)"', page, flags=re.IGNORECASE)
            if not found:
                raise DataSourceError(f"No quarterly file is linked on {INSIDER_DATA_PAGE}; the page may have changed.")
            self._links = {pd.Period(f"{year}Q{quarter}", freq="Q"): link if link.lower().startswith("http") else f"https://www.sec.gov{link}"
                           for link, year, quarter in found}
        return self._links

    def quarter(self, period: Any, ciks: Optional[Iterable[Any]] = None) -> pd.DataFrame:
        """Trades of the forms filed in one quarter (``"2024Q1"``), as :func:`parse_insider_quarter` returns them."""
        period = pd.Period(period, freq="Q")
        links = self._addresses()
        if period not in links:
            raise DataSourceError(f"The SEC has no insider file for {period}; it offers {min(links)} to {max(links)}.")
        return parse_insider_quarter(self.http.get(links[period]), ciks)

    def trades(self, start: Any, end: Any = None, ciks: Optional[Iterable[Any]] = None) -> pd.DataFrame:
        """
        Trades of all forms filed from the quarter of ``start`` to that of ``end`` (default: the latest offered).

        :func:`classify_insider_trades` needs three years, and :func:`insider_silence_events` two years, before the first
        day you want to use. ``.attrs["first_form"]`` as in :func:`parse_insider_quarter`, over all the files.
        """
        wanted = None if ciks is None else sorted({normalize_cik(c) for c in ciks})
        first = max(pd.Period(pd.Timestamp(start), freq="Q"), FIRST_QUARTER)
        last = pd.Period(pd.Timestamp(end), freq="Q") if end is not None else max(self.quarters())
        periods = [p for p in self.quarters() if first <= p <= last]
        if not periods:
            raise DataSourceError(f"The SEC has no insider file between {first} and {last}.")
        return join_insider_quarters(self.quarter(p, wanted) for p in periods)

    def issuers(self, start: Any, end: Any = None) -> pd.DataFrame:
        """
        Which company used which ticker, from the forms filed from the quarter of ``start`` to that of ``end``
        (:func:`~factorlab.data.sources.sec_prices.issuer_symbols`, one table per quarter, one below the other).
        """
        from factorlab.data.sources.sec_prices import issuer_symbols

        links = self._addresses()
        first = pd.Period(pd.Timestamp(start), freq="Q")
        last = pd.Period(pd.Timestamp(end), freq="Q") if end is not None else max(links)
        periods = [p for p in sorted(links) if first <= p <= last]
        if not periods:
            raise DataSourceError(f"The SEC has no insider file between {first} and {last}.")
        return pd.concat([issuer_symbols(self.http.get(links[p])) for p in periods], ignore_index=True)


# ------------------------------------------------------------------------------------------------- who trades by habit
def _checked(trades: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    missing = [c for c in columns if c not in trades.columns]
    if missing:
        raise KeyError(f"trades has no column {missing[0]!r}; use the table of SecInsiderClient.trades.")
    return trades


def _month_history(trades: pd.DataFrame) -> pd.DataFrame:
    """For every insider, company, calendar month and year with a trade: the day the first of these trades became public."""
    traded = trades["traded"]
    keys = pd.DataFrame({"owner": trades["owner"].to_numpy(), "cik": trades["cik"].to_numpy(), "month": traded.dt.month.to_numpy(),
                         "year": traded.dt.year.to_numpy(), "public": trades["filed"].to_numpy()})
    return keys.groupby(["owner", "cik", "month", "year"], as_index=False, sort=False)["public"].min()


def _in_a_row(history: pd.DataFrame, years: int) -> pd.DataFrame:
    """
    Months traded in each of the last ``years`` years: one row per insider, company, month and the year that follows, with the
    day on which the last of these trades became public.
    """
    out = history.assign(year=history["year"] + 1)
    for k in range(2, years + 1):
        earlier = history.assign(year=history["year"] + k).rename(columns={"public": "earlier"})
        out = out.merge(earlier, on=["owner", "cik", "month", "year"], how="inner")
        out["public"] = out[["public", "earlier"]].max(axis=1)
        out = out.drop(columns="earlier")
    return out


def classify_insider_trades(trades: pd.DataFrame, years: int = 3) -> pd.Series:
    """
    Whether each trade is that of a ROUTINE insider (Cohen, Malloy and Pomorski 2012).

    An insider is routine in a year when there is a calendar month in which they traded the company's shares (bought or
    sold) in each of the ``years`` years before: a bonus sold every March says nothing about the company. Only trades that
    were public before the trade in question was are used.

    The paper classifies insiders with at least one trade in each of the three years before and drops the others. Here the
    others count as not routine, because large companies have few purchases to begin with.

    Returns
    -------
    pd.Series
        Boolean, on the index of ``trades``.
    """
    _checked(trades, ("owner", "cik", "traded", "filed"))
    if years < 1:
        raise ValueError("years must be at least 1.")
    habit = _in_a_row(_month_history(trades), int(years))
    since = habit.groupby(["owner", "cik", "year"])["public"].min().rename("since").reset_index()
    keys = pd.DataFrame({"owner": trades["owner"].to_numpy(), "cik": trades["cik"].to_numpy(), "year": trades["traded"].dt.year.to_numpy()})
    known = keys.merge(since, on=["owner", "cik", "year"], how="left")["since"].to_numpy()
    with np.errstate(invalid="ignore"):
        routine = known < trades["filed"].to_numpy()
    return pd.Series(routine & (trades["owner"].to_numpy() != ""), index=trades.index, name="routine")


def _last_filing_day(trades: pd.DataFrame, through: Any) -> pd.Timestamp:
    """The last filing day a table covers: as told, or the end of the calendar quarter of its last filing."""
    return pd.Timestamp(through) if through is not None else trades["filed"].max() + pd.offsets.QuarterEnd(0)


def _covered_to(sessions: pd.DatetimeIndex, end: pd.Timestamp) -> pd.Timestamp:
    """The last session whose news a table that ends on ``end`` holds: the first one after that day."""
    return sessions[-1] if pd.isna(end) else sessions[min(sessions.searchsorted(end, side="right"), len(sessions) - 1)]


def insider_silence_events(trades: pd.DataFrame, sessions: pd.DatetimeIndex, wait: int = 5, through: Any = None) -> pd.DataFrame:
    """
    Months in which an insider broke a habit: the same trade in this calendar month of the two years before, and none now.

    Following Hong and Li (2019), an insider who SOLD in the same month two years running and does not sell in it in the
    third year has gone silent, which the paper finds to be good news (they hold back a sale because they expect a better
    price or fear to be asked about it); silence after two years of BUYING is bad news, with weaker evidence. As in the paper,
    insiders who left the company are not told apart: of the sellers who went silent in 2018 at S&P 500 companies, about three
    in ten filed no form for that company again until the end of 2019.

    Parameters
    ----------
    trades : pd.DataFrame
        Trades of all insiders (:meth:`SecInsiderClient.trades`), with two years before the first month of interest.
    sessions : pd.DatetimeIndex
        Trading days. A month is judged on the ``wait``-th session after it has ended, when every trade made in it should
        have been filed (the limit is two business days); the forms filed before that day decide.
    through : date-like, optional
        Last filing day the table covers (default: the end of the calendar quarter of its last filing). A month that is judged
        after the first session that follows is left out.

    Returns
    -------
    pd.DataFrame
        One row per silent insider and month: ``known`` (the session on which it is known), ``cik``, ``owner``, ``month`` (its
        last day) and ``code`` (``"S"``: a seller went silent, ``"P"``: a buyer).
    """
    _checked(trades, ("owner", "cik", "traded", "filed", "code"))
    if wait < 1:
        raise ValueError("wait must be at least 1 session.")
    sessions = pd.DatetimeIndex(sessions).unique().sort_values()
    covered_to = _covered_to(sessions, _last_filing_day(trades, through))
    found = []
    for code in ("S", "P"):
        part = trades[(trades["code"] == code) & (trades["owner"] != "")]
        history = _month_history(part)
        habit = _in_a_row(history, 2)
        now = history.rename(columns={"public": "now"})
        habit = habit.merge(now, on=["owner", "cik", "month", "year"], how="left")
        month_end = pd.to_datetime({"year": habit["year"], "month": habit["month"], "day": 1}) + pd.offsets.MonthEnd(0)
        row = sessions.searchsorted(month_end.to_numpy(), side="right") + wait - 1
        inside = (row < len(sessions)) & (month_end.to_numpy() >= sessions[0].to_datetime64())
        known = pd.Series(sessions.to_numpy()[np.clip(row, 0, len(sessions) - 1)], index=habit.index)
        silent = inside & (known <= covered_to) & (habit["public"] < known) & ~(habit["now"] < known)
        found.append(pd.DataFrame({"known": known, "cik": habit["cik"], "owner": habit["owner"], "month": month_end, "code": code})[silent])
    return pd.concat(found, ignore_index=True).sort_values(["known", "cik", "owner"], ignore_index=True)


# ----------------------------------------------------------------------------------------------------------- the panel
def _companies(rows: pd.DataFrame, cik_col: str, former_ciks: Optional[Mapping[Any, Iterable[Any]]]) -> Dict[str, str]:
    """SEC number of the panel's company for every number that files for it: its own, and those of its predecessors."""
    own = {c: c for c in rows[cik_col].dropna().map(normalize_cik).unique()}
    for current, former in (former_ciks or {}).items():
        current = normalize_cik(current)
        for number in ([former] if isinstance(former, (str, int)) else former):
            number = normalize_cik(number)
            if number in own and own[number] != current:
                raise ValueError(f"SEC number {number} is a company of the panel and cannot be the former number of {current}.")
            if current in own:
                own[number] = current
    return own


def insider_panel(
    panel: pd.DataFrame,
    trades: pd.DataFrame,
    cik_col: str = "cik",
    cap_col: str = "mkt_cap",
    price_col: Optional[str] = "close_unadj",
    former_ciks: Optional[Mapping[Any, Iterable[Any]]] = None,
    price_band: float = 2.0,
    wait: int = 5,
    through: Any = None,
    first_form: Optional[Mapping[Any, Any]] = None,
) -> pd.DataFrame:
    """
    What insiders did, on the rows of a ``(date, asset)`` panel, each value on the first row on which it was known.

    Parameters
    ----------
    panel : pd.DataFrame
        Indexed by ``(date, asset)`` with the company's SEC number, its market capitalization and, to check the reported
        prices, the price as traded.
    trades : pd.DataFrame
        Table of :meth:`SecInsiderClient.trades`, from at least three years before the first row.
    former_ciks : mapping, optional
        SEC number of a company of the panel to the numbers under which its insiders filed earlier (a new holding company
        gets a new number: Alphabet, Walt Disney and Cigna among others).
    price_band : float
        A trade whose reported price is not within this factor of the closing price of its day is left out (a price of zero,
        a total in place of a price, another class of shares).
    wait : int
        Sessions after the end of a month at which :func:`insider_silence_events` judges it.
    through : date-like, optional
        Last filing day the table covers. Default: the end of the calendar quarter of its last filing, as the SEC publishes
        whole quarters. Later rows are missing: that nobody is seen trading there is no news.
    first_form : mapping, optional
        SEC number to the day of the first form of any kind in the files (default: ``trades.attrs["first_form"]``, which the
        client fills in). Rows of a company up to that day are missing, and so is a company without any form. Without either,
        every company with an SEC number counts as seen.

    Returns
    -------
    pd.DataFrame
        On the panel's index, for the rows with an SEC number up to the session after ``through`` (missing elsewhere), zero on
        days without news:

        ``insider_buys``, ``insider_sales``
            Value of the purchases and of the sales of officers and directors that became public, as a share of the company's
            market value (all its share classes in the panel), without routine insiders and without plan trades. A trade on
            several forms (same day, code, shares, price and shares owned after it) counts once, from the first of them.
        ``insider_silent_sellers``, ``insider_silent_buyers``
            Number of insiders whose silence became known.

        ``.attrs["insiders"]`` counts what was used and what was left out.
    """
    for column in (cik_col, cap_col, *([price_col] if price_col else [])):
        if column not in panel.columns:
            raise KeyError(f"The panel has no column {column!r}.")
    _checked(trades, INSIDER_TRADE_COLUMNS)
    if not price_band > 1.0:
        raise ValueError("price_band must be larger than 1.")
    rows = panel[[c for c in dict.fromkeys((cik_col, cap_col, price_col)) if c]]
    dates = pd.DatetimeIndex(rows.index.get_level_values(0))
    sessions = dates.unique().sort_values()
    company = _companies(rows, cik_col, former_ciks)
    cik = rows[cik_col].map({c: normalize_cik(c) for c in rows[cik_col].dropna().unique()})
    first_form = trades.attrs.get("first_form") if first_form is None else first_form
    end = _last_filing_day(trades, through)
    trades = trades[trades["cik"].isin(company)]
    trades = trades.assign(cik=trades["cik"].map(company), routine=False)
    trades["routine"] = classify_insider_trades(trades)

    used = trades[(trades["officer"] | trades["director"]) & ~trades["routine"] & ~trades["planned"]]
    counts = {"trades": len(trades), "of officers and directors": int((trades["officer"] | trades["director"]).sum()),
              "routine": int(trades["routine"].sum()), "planned": int(trades["planned"].sum()), "neither": len(used)}
    if price_col:
        # A company's classes trade at different prices: the nearest one counts.
        closes = pd.DataFrame({"traded": dates, "cik": cik.to_numpy(), "close": rows[price_col].to_numpy(dtype="float64")}).dropna()
        closes = closes[closes["cik"].isin(used["cik"].unique())]
        near = used[["traded", "cik", "price"]].assign(line=np.arange(len(used))).merge(closes, on=["traded", "cik"], how="left")
        with np.errstate(divide="ignore", invalid="ignore"):
            near["off"] = np.abs(np.log(near["price"].where(near["price"] > 0.0) / near["close"]))
        off = near.groupby("line")["off"].min().reindex(np.arange(len(used))).to_numpy()
        seen = near.groupby("line")["close"].count().reindex(np.arange(len(used))).to_numpy() > 0
        with np.errstate(invalid="ignore"):
            right = np.where(seen, off <= np.log(price_band), used["price"].to_numpy() > 0.0)
        counts["price not that of the day"] = int((~right).sum())
        used = used[right]
    used = used[used["price"] > 0.0].sort_values("filed", kind="stable")
    line = ["cik", "traded", "code", "shares", "price", "held_after"]                       # twins on ONE form are two trades
    copy = used.groupby(["accession", *line], dropna=False).cumcount()
    again = used.assign(copy=copy).duplicated([*line, "copy"]) & used["held_after"].notna()
    counts["reported on several forms"] = int(again.sum())
    used = used[~again]

    out = pd.DataFrame(np.nan, index=panel.index, columns=list(INSIDER_PANEL_COLUMNS))
    row = sessions.searchsorted(used["filed"].to_numpy(), side="right")                      # the session after the filing
    fits = row < len(sessions)
    news = pd.DataFrame({"date": sessions.to_numpy()[np.clip(row, 0, len(sessions) - 1)], "cik": used["cik"].to_numpy(),
                         "code": used["code"].to_numpy(), "value": (used["shares"] * used["price"]).to_numpy()})[fits]
    news = news[used["filed"].to_numpy()[fits] >= (sessions[0] - pd.Timedelta(days=7)).to_datetime64()]
    traded = news.pivot_table(index=["date", "cik"], columns="code", values="value", aggfunc="sum").reindex(columns=["P", "S"])
    silent = insider_silence_events(trades, sessions, wait=wait, through=end)
    quiet = silent.pivot_table(index=["known", "cik"], columns="code", values="owner", aggfunc="count").reindex(columns=["S", "P"])

    place = pd.MultiIndex.from_arrays([dates, cik.to_numpy()])
    covered = cik.notna().to_numpy() & np.asarray(dates <= _covered_to(sessions, end))
    if first_form is not None:
        seen: Dict[str, pd.Timestamp] = {}
        for number, day in first_form.items():
            number, day = company.get(normalize_cik(number)), pd.Timestamp(day)
            if number is not None:
                seen[number] = min(day, seen.get(number, day))
        covered &= np.asarray(dates > pd.DatetimeIndex(cik.map(seen)))                       # false for a company never seen
        counts["companies without a form"] = len(set(cik.dropna().unique()) - set(seen))
    cap = rows[cap_col].where(rows[cap_col] > 0.0)
    whole = cap.groupby([dates, cik.to_numpy()]).transform("sum", min_count=1).to_numpy()   # all classes of the company
    values = np.nan_to_num(traded.reindex(place).to_numpy(dtype="float64"))
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(values == 0.0, 0.0, values / whole[:, None])
    out[["insider_buys", "insider_sales"]] = np.where(covered[:, None], share, np.nan)
    out[["insider_silent_sellers", "insider_silent_buyers"]] = np.where(
        covered[:, None], np.nan_to_num(quiet.reindex(place).to_numpy(dtype="float64")), np.nan)
    first = trades["filed"].min() if len(trades) else pd.NaT
    if len(trades) == 0:
        warnings.warn("None of the trades belongs to a company of the panel.", stacklevel=2)
    elif first > sessions[0] - pd.Timedelta(days=3 * 365):
        warnings.warn(f"The trades start on {first.date()}, less than three years before the panel's first row: insiders who "
                      "trade by habit are not recognised at the start.", stacklevel=2)
    counts["silent sellers"], counts["silent buyers"] = int((silent["code"] == "S").sum()), int((silent["code"] == "P").sum())
    out.attrs["insiders"] = counts
    return out
