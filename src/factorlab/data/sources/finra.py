"""
FINRA short selling data: the daily short-sale volume file and the twice-monthly short interest file.

FINRA publishes two files per symbol, free and without an API key. They measure different things:

* **Daily short-sale volume** (``CNMSshvolYYYYMMDD.txt``, from 1 August 2018). For every exchange-listed
  symbol: the shares sold short, the short-exempt part of them, and the total shares, in trades reported to a
  FINRA facility (the Nasdaq and NYSE trade reporting facilities and the alternative display facility) during
  regular hours. These are the OFF-EXCHANGE trades only. The file's total is therefore NOT the consolidated
  volume of the day (for Apple on 1 August 2018 it is 27.0 million of about 67.9 million shares; for the
  median S&P 500 stock it was 25% of the day's volume on 1 August 2018 and 37% on 25 November 2026), and
  exchange trades are in neither column. Short volume is a flow, not a position: a market maker that sells
  short to fill a customer's buy order is counted, which is why short volume is close to half of the total
  (0.46 over the whole file of 1 August 2018, 0.49 on 18 December 2026).
* **Short interest** (``shrtYYYYMMDD.csv``, from the settlement date 29 December 2017). For every listed and
  over-the-counter symbol: the shares held short on the books of FINRA members on the settlement date in the
  middle and at the end of each month (FINRA Rule 4560), the previous value, FINRA's average daily volume
  between the two dates and its days to cover.

What this module does:

* :func:`parse_finra_short_volume` and :func:`parse_finra_short_interest` turn the text of one file into a
  table. They are pure functions and know both layouts of the short interest file (see "File layouts").
* :class:`FinraClient` downloads the files politely (one request per file, half a second apart by default,
  each file kept on disk so it is requested once) and assembles ``(date, ticker)`` tables.
* :func:`finra_short_panel` aligns both sources to the rows of an equity panel, point in time.
* :func:`finra_settlement_dates` and :func:`short_interest_available_date` implement FINRA's calendar: which
  days are settlement dates and when the short interest of a settlement date became public.
* :func:`ticker_to_finra_symbol` and :func:`finra_symbol_to_ticker` translate share-class symbols.

Point in time
-------------
The library's convention is that a value dated ``t`` is known at the close of ``t`` and is traded on ``t + 1``.

* FINRA says it posts the daily file by 6:00 p.m. Eastern Time on the trade date (the two recent files that
  were checked are stamped 5:18 p.m.). The file of day ``d`` is put on the row dated ``d``. This is right
  for a signal computed in the evening of ``d`` and traded on ``d + 1``; it is NOT right for a strategy that
  trades at the close of ``d`` itself (the file comes more than an hour later). Use ``short_volume_lag=1``
  for that.
* FINRA says short interest is published on the 7th business day after the settlement date, and Nasdaq
  says it is released after 4:00 p.m. on that day. :func:`short_interest_available_date` counts business
  days with the holidays of the US stock exchanges, which reproduces the 28 publication dates of FINRA's
  schedule for November 2026 to December 2027. The default lag is **8** business days, one more than
  FINRA's rule, because the release is after the close. A lag below 7 is refused. The rule was checked
  against FINRA's schedule for 2026 and 2027; one older case agrees (Nasdaq released the short interest of
  31 December 2020 on 12 January 2021). The settlement dates of 2018 to 2026 are those that FINRA's API lists
  (all 216); the publication dates of 2018 to 2025 were not read.
* The bulk file itself may arrive later than the dissemination date. Of 22 files of 2023 to 2026 whose
  ``Last-Modified`` stamp on FINRA's server was read on 23 December 2026, 19 are stamped 6:00 a.m. Eastern
  on the first Monday after the dissemination date (8 to 12 business days after settlement) and the other
  three 1, 2 and 10 business days after it. Whether a file was first posted then or only rewritten then
  cannot be told from the stamp. ``wait_for_file=True`` takes the cautious reading. FINRA and the exchanges
  publish the figures on the dissemination date, so the default follows that date.
* Short interest files can be corrected after publication (a revision flag marks the rows, and FINRA keeps
  only the latest version). A corrected value is therefore not what was first published. On 30 November 2026
  two of 22,555 rows carried the flag; on 15 June 2021 many did.

File layouts (checked on files downloaded on 23 December 2026)
---------------------------------------------------------------
Daily file: pipe-delimited, ``Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market``, CRLF line ends,
a last line with the number of records. ``ShortVolume`` includes the short-exempt volume. Volumes were whole
numbers in 2018 and carry six decimals in 2026 (fractional-share trades). ``Market`` lists the facilities that
reported the symbol: ``Q`` Nasdaq TRF Carteret, ``N`` NYSE TRF, ``B`` Nasdaq TRF Chicago, ``D`` the alternative
display facility. Share classes are written ``BRK/B``, preferred shares ``BFHpA``, warrants ``AMPX/WS``.

Short interest file: pipe-delimited in spite of its ``.csv`` name, LF line ends, no record count, columns
``accountingYearMonthNumber|symbolCode|issueName|issuerServicesGroupExchangeCode|marketClassCode|
currentShortPositionQuantity|previousShortPositionQuantity|stockSplitFlag|averageDailyVolumeQuantity|
daysToCoverQuantity|revisionFlag|changePercent|changePreviousNumber|settlementDate``. Files up to at least
31 August 2026 have bare fields; the files of 30 October and 30 November 2026 put every field in double
quotes and escape a slash as ``\\/``. Symbols have no separator at all: ``BRKB``, ``BFHPRA``, ``AMPXWS``.
``daysToCoverQuantity`` is floored at 1.00 and is 999.99 when the average volume is zero (read here as
missing). The file of 30 November 2026 has no row with a zero position: a symbol without a reported
position is absent, so an absent symbol is read as unknown.

Splits: both files count shares as they traded on their own date. Around Nvidia's 10-for-1 split of 10 June
2024 the daily file shows 22.6 million shares on 7 June and 169.8 million on 10 June, and the short interest
is 29.2 million shares on 31 May and 315.0 million on 14 June; the later file carries the split flag and
repeats the earlier position unadjusted. Anything that compares FINRA's numbers with a split-adjusted volume
or share count must first put the two on one basis; the factors in
:mod:`factorlab.factors.library.equity.shorting` do.

Ticker changes: both files name a security by the symbol it traded under on the file's own date. A panel that
labels the whole history of a company with its latest ticker finds no FINRA data under it before a ticker
change, and where the letters belonged to another security at the time it finds that security's numbers. On a
panel of S&P 500 members labelled with the tickers of 2026, 31 of the 497 members of 1 August 2018 had no row
in the file of that day (Meta Platforms traded as ``FB``), and for two more the file's total was below 1% of
the panel's volume where the tenth percentile was 17%, which is what a ticker that named another security
looks like. :func:`trace_finra_symbols` finds the symbol of each time from the short interest reports, and
``finra_short_panel(..., follow_symbols=True)`` uses it. Without it the match is by the letters alone.

Terms of use
------------
The files are served from ``cdn.finra.org`` and linked from FINRA's website. Its terms of use
(https://www.finra.org/terms-of-use, last modified 9 November 2023, read on 22 December 2026 through a tool
that summarises the page, so the wording here is a paraphrase) allow use only for one's own non-commercial
personal or professional purposes. Among the things they forbid are copying or
redistributing the content, developing a database from it, bulk copying and the use of robots, repetitive
requests for data, and use in conjunction with machine learning or predictive analytics. Read them before
using this client: whether a given use is compatible with them is for its user to decide, and nothing here
is advice on that. For a history use FINRA's query API, which has terms of its own:
:class:`~factorlab.data.sources.finra_api.FinraApiClient` takes the place of the client here. Never commit downloaded files to a
repository and never redistribute them.

References
----------
* FINRA, "Daily Short Sale Volume Files",
  https://www.finra.org/finra-data/browse-catalog/short-sale-volume-data/daily-short-sale-volume-files
* FINRA, "Daily Short Sale Volume File Layout" (2021),
  https://www.finra.org/sites/default/files/2021-07/DailyShortSaleVolumeFileLayout.pdf
* FINRA, Information Notice of 10 May 2019, "Understanding Short Sale Volume Data on FINRA's Website",
  https://www.finra.org/rules-guidance/notices/information-notice-051019
* FINRA, "Equity Short Interest" and its data glossary,
  https://www.finra.org/finra-data/browse-catalog/equity-short-interest
* FINRA, "Short Interest Reporting Dates",
  https://www.finra.org/filing-reporting/short-interest/short-interest-reporting-due-dates
* Nasdaq Trader, "Short Interest", https://nasdaqtrader.com/asp/short_interest.asp
"""
from __future__ import annotations

import csv
import functools
import gzip
import io
import os
import threading
import time
import warnings
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.data.sources._http import DataNotFoundError, DataSourceError, HttpClient, default_cache_dir
from factorlab.data.universe.point_in_time import _ns_index, _ts

__all__ = [
    "FINRA_CDN_URL",
    "FINRA_SHORT_VOLUME_START",
    "FINRA_SHORT_INTEREST_START",
    "FINRA_DISSEMINATION_LAG",
    "DEFAULT_SHORT_INTEREST_LAG",
    "FINRA_SHORT_PANEL_COLUMNS",
    "FinraClient",
    "finra_short_panel",
    "parse_finra_short_volume",
    "parse_finra_short_interest",
    "finra_settlement_dates",
    "short_interest_available_date",
    "us_exchange_holidays",
    "ticker_to_finra_symbol",
    "finra_symbol_to_ticker",
    "trace_finra_symbols",
    "check_finra_symbols",
]

FINRA_CDN_URL = "https://cdn.finra.org/equity"
#: First trade date with a consolidated daily short-sale volume file (earlier dates answer HTTP 403).
FINRA_SHORT_VOLUME_START = pd.Timestamp("2018-08-01")
#: First settlement date with a short interest file at this address (15 December 2017 answers HTTP 403).
FINRA_SHORT_INTEREST_START = pd.Timestamp("2017-12-29")
#: FINRA publishes short interest on this business day after the settlement date.
FINRA_DISSEMINATION_LAG = 7
#: Default lag used here: one business day more, because the release is after the close.
DEFAULT_SHORT_INTEREST_LAG = 8
#: Columns of :func:`finra_short_panel`.
FINRA_SHORT_PANEL_COLUMNS: Tuple[str, ...] = (
    "short_volume", "short_total_volume", "short_interest", "short_interest_settlement", "short_days_to_cover",
)

_VOLUME_COLUMNS = ["date", "symbol", "short_volume", "short_exempt_volume", "total_volume", "market"]
_INTEREST_COLUMNS = [
    "settlement_date", "symbol", "issue_name", "market", "short_interest", "previous_short_interest",
    "average_daily_volume", "days_to_cover", "split_flag", "revision_flag", "change_percent",
]
#: Days the US exchanges closed outside the yearly rules (days of mourning), since the files start.
_SPECIAL_CLOSURES = ("2018-12-05", "2025-01-09")
_DAYS_TO_COVER_NO_VOLUME = 999.99


# ---------------------------------------------------------------------------------------------- symbols
def _parse_ticker(ticker: Any) -> Tuple[str, str, str]:
    """
    Root, kind and series of a ticker.

    ``kind`` is ``""`` (no suffix), ``"class"``, ``"preferred"``, ``"warrant"``, ``"unit"`` or ``"right"``;
    ``series`` is the class or preferred series letter(s). Read are the library's spelling (``BRK-B``,
    ``BFH-PA``), the same with a dot, slash or space, the exchange spelling of preferred shares
    (``BFH PRA``) and FINRA's daily-file spelling (``BRK/B``, ``BFHpA``, ``AMPX/WS``, ``OTAIr``).
    """
    if not isinstance(ticker, str):
        raise TypeError(f"A ticker must be a string, got {type(ticker).__name__}: {ticker!r}.")
    text = ticker.strip()
    if not text:
        raise ValueError("A ticker must not be empty.")
    for separator in ("/", "-", ".", " "):
        if separator in text:
            root, _, suffix = text.partition(separator)
            root, suffix = root.strip().upper(), suffix.strip().upper()
            if not root:
                raise ValueError(f"Ticker {ticker!r} has no root before the separator.")
            if not suffix:
                return root, "", ""
            if suffix in ("WS", "WT"):
                return root, "warrant", ""
            if suffix in ("U", "UN"):
                return root, "unit", ""
            if suffix in ("RI", "RT"):
                return root, "right", ""
            if suffix == "P":
                return root, "preferred", ""
            if len(suffix) == 2 and suffix[0] == "P":
                return root, "preferred", suffix[1]          # BFH-PA; BFH-PR is series R
            if len(suffix) == 3 and suffix.startswith("PR"):
                return root, "preferred", suffix[2]          # BFH PRA, the exchange spelling
            return root, "class", suffix
    # FINRA's daily file marks preferred shares and rights with a lower-case letter after an upper-case root.
    for position in range(1, len(text)):
        if text[position].islower() and text[:position].isupper():
            tail = text[position:]
            if tail[0] == "p" and (len(tail) == 1 or tail[1:].isupper()):
                return text[:position], "preferred", tail[1:]
            if tail == "r":
                return text[:position], "right", ""
            break
    return text.upper(), "", ""


def ticker_to_finra_symbol(ticker: str, file: str = "daily") -> str:
    """
    The symbol FINRA uses for a ticker of the library.

    The library writes share classes with a dash (``BRK-B``, as Yahoo and the SEC do); a dot, a slash or a
    space is read the same way. FINRA's two files differ from that and from each other:

    =========================  ============  ======================
    library ticker             daily file    short interest file
    =========================  ============  ======================
    ``BRK-B`` (share class)    ``BRK/B``     ``BRKB``
    ``BFH-PA`` (preferred A)   ``BFHpA``     ``BFHPRA``
    ``AMPX-WS`` or ``-WT``     ``AMPX/WS``   ``AMPXWS``
    ``AAPL``                   ``AAPL``      ``AAPL``
    =========================  ============  ======================

    The share-class, preferred and warrant rows were checked against the files of November 2026. Units
    (``/U``) and rights (``r``) follow the same mechanical rule and were not checked in the short interest
    file. A symbol already in FINRA's spelling is returned unchanged.

    Parameters
    ----------
    ticker : str
        Ticker in any of the spellings above.
    file : {"daily", "short_interest"}
        Which FINRA file the symbol is for.
    """
    if file not in ("daily", "short_interest"):
        raise ValueError(f"file must be 'daily' or 'short_interest', got {file!r}.")
    root, kind, series = _parse_ticker(ticker)
    daily = file == "daily"
    if kind == "":
        return root
    if kind == "preferred":
        return f"{root}p{series}" if daily else f"{root}PR{series}"
    if kind == "warrant":
        return f"{root}/WS" if daily else f"{root}WS"
    if kind == "unit":
        return f"{root}/U" if daily else f"{root}U"
    if kind == "right":
        return f"{root}r" if daily else f"{root}R"
    return f"{root}/{series}" if daily else f"{root}{series}"


def finra_symbol_to_ticker(symbol: str) -> str:
    """
    A symbol of the DAILY file in the library's spelling: ``BRK/B`` becomes ``BRK-B``, ``BFHpA`` ``BFH-PA``.

    Warrants become ``-WS``, units ``-U`` and rights ``-RI``. The short interest file cannot be translated
    back: its ``BRKB`` has no separator, so the share class cannot be told from a four-letter ticker. Go
    from your tickers to FINRA's symbols instead (:func:`ticker_to_finra_symbol`), which is what
    :class:`FinraClient` does when ``symbols`` is given.
    """
    root, kind, series = _parse_ticker(symbol)
    suffix = {"": "", "class": series, "preferred": "P" + series, "warrant": "WS", "unit": "U", "right": "RI"}[kind]
    return f"{root}-{suffix}" if suffix else root


def _symbol_map(symbols: Optional[Iterable[str]], file: str) -> Optional[Dict[str, str]]:
    """FINRA symbol -> the caller's ticker; ``None`` when every symbol is wanted."""
    if symbols is None:
        return None
    if isinstance(symbols, str):
        symbols = [symbols]
    wanted: Dict[str, str] = {}
    for ticker in symbols:
        code = ticker_to_finra_symbol(ticker, file)
        if code in wanted and wanted[code] != ticker:
            raise ValueError(f"Tickers {wanted[code]!r} and {ticker!r} are the same FINRA symbol {code!r}; give one of them.")
        wanted[code] = ticker
    if not wanted:
        raise ValueError("symbols is empty; pass None for every symbol of the file.")
    return wanted


# --------------------------------------------------------------------------------------------- calendar
def _easter_sunday(year: int) -> pd.Timestamp:
    """Gregorian Easter (anonymous algorithm of Meeus, Jones and Butcher)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    m = (a + 11 * h) // 319
    r = (2 * e + 2 * i - h - k + m + 32) % 7
    month = (h - m + r + 90) // 25
    day = (h - m + r + month + 19) % 32
    return pd.Timestamp(year=year, month=month, day=day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> pd.Timestamp:
    """The ``n``-th (1-based; -1 for the last) ``weekday`` (Monday 0) of a month."""
    if n > 0:
        first = pd.Timestamp(year=year, month=month, day=1)
        return first + pd.Timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    return last - pd.Timedelta(days=(last.weekday() - weekday) % 7)


@functools.lru_cache(maxsize=32)
def _exchange_holidays(first_year: int, last_year: int) -> Tuple[np.datetime64, ...]:
    days: List[pd.Timestamp] = []
    for year in range(first_year, last_year + 1):
        fixed = [pd.Timestamp(year=year, month=7, day=4), pd.Timestamp(year=year, month=12, day=25)]
        if year >= 2022:
            fixed.append(pd.Timestamp(year=year, month=6, day=19))  # Juneteenth, an exchange holiday from 2022
        for day in fixed:
            if day.weekday() == 5:
                day = day - pd.Timedelta(days=1)
            elif day.weekday() == 6:
                day = day + pd.Timedelta(days=1)
            days.append(day)
        new_year = pd.Timestamp(year=year, month=1, day=1)
        if new_year.weekday() == 6:
            days.append(new_year + pd.Timedelta(days=1))
        elif new_year.weekday() < 5:
            days.append(new_year)  # on a Saturday the exchanges do not close the Friday before
        days += [
            _nth_weekday(year, 1, 0, 3),            # Martin Luther King Jr. Day
            _nth_weekday(year, 2, 0, 3),            # Washington's Birthday
            _easter_sunday(year) - pd.Timedelta(days=2),  # Good Friday
            _nth_weekday(year, 5, 0, -1),           # Memorial Day
            _nth_weekday(year, 9, 0, 1),            # Labor Day
            _nth_weekday(year, 11, 3, 4),           # Thanksgiving
        ]
    days += [pd.Timestamp(d) for d in _SPECIAL_CLOSURES if first_year <= pd.Timestamp(d).year <= last_year]
    return tuple(sorted({np.datetime64(d.strftime("%Y-%m-%d"), "D") for d in days}))


def us_exchange_holidays(start: Any, end: Any) -> pd.DatetimeIndex:
    """
    Weekdays on which the US stock exchanges are closed, from ``start`` to ``end`` (both included).

    The yearly rules of the New York Stock Exchange (New Year's Day, Martin Luther King Jr. Day, Washington's
    Birthday, Good Friday, Memorial Day, Juneteenth from 2022, Independence Day, Labor Day, Thanksgiving,
    Christmas; a holiday on a Saturday is kept the Friday before, except New Year's Day, and one on a Sunday
    the Monday after), plus the two days of mourning since 2018 (5 December 2018, 9 January 2025). Early
    closes are ordinary business days. Closures decided in the future cannot be known by a rule: pass your
    own ``holidays`` to the functions that take them when one occurs.
    """
    first, last = _ts(start), _ts(end)
    if first is pd.NaT or last is pd.NaT:
        raise ValueError("start and end must be dates.")
    if last < first:
        raise ValueError(f"end ({last.date()}) is before start ({first.date()}).")
    days = pd.DatetimeIndex(np.array(_exchange_holidays(first.year, last.year), dtype="datetime64[ns]"))
    return days[(days >= first) & (days <= last)]


def _holiday_days(holidays: Optional[Iterable[Any]], first_year: int, last_year: int) -> np.ndarray:
    if holidays is None:
        return np.array(_exchange_holidays(first_year, last_year), dtype="datetime64[D]")
    return np.unique(_ns_index(list(holidays)).to_numpy().astype("datetime64[D]"))


def finra_settlement_dates(start: Any, end: Any, holidays: Optional[Iterable[Any]] = None) -> pd.DatetimeIndex:
    """
    The short interest settlement dates from ``start`` to ``end`` (both included).

    FINRA's rule: the 15th of the month, or the business day before it when the 15th is not one, and the
    last business day of the month. Checked against FINRA's schedule for November 2026 to December 2027 and
    against the files of 15 February 2019, 31 December 2021, 14 April 2022 and 28 March 2024 (the last two
    precede a Good Friday).

    Parameters
    ----------
    start, end : date-like
    holidays : iterable of dates, optional
        Exchange holidays to use instead of :func:`us_exchange_holidays`.
    """
    first, last = _ts(start), _ts(end)
    if first is pd.NaT or last is pd.NaT:
        raise ValueError("start and end must be dates.")
    if last < first:
        return pd.DatetimeIndex([], name="settlement_date")
    closed = _holiday_days(holidays, first.year - 1, last.year + 1)
    months = pd.period_range(first.to_period("M"), last.to_period("M"), freq="M")
    middle = np.array([f"{p.year:04d}-{p.month:02d}-15" for p in months], dtype="datetime64[D]")
    month_end = np.array([p.end_time.strftime("%Y-%m-%d") for p in months], dtype="datetime64[D]")
    candidates = np.concatenate([middle, month_end])
    settled = np.busday_offset(candidates, 0, roll="backward", holidays=closed)
    out = pd.DatetimeIndex(np.unique(settled).astype("datetime64[ns]"), name="settlement_date")
    return out[(out >= first) & (out <= last)]


def short_interest_available_date(
    settlement: Any,
    lag_business_days: int = DEFAULT_SHORT_INTEREST_LAG,
    holidays: Optional[Iterable[Any]] = None,
    wait_for_file: bool = False,
) -> Any:
    """
    First date on which the short interest of a settlement date may be used.

    Parameters
    ----------
    settlement : date-like or array of them
        Settlement date(s) of the report.
    lag_business_days : int
        Business days after the settlement date. FINRA disseminates on the 7th
        (:data:`FINRA_DISSEMINATION_LAG`); the default 8 allows for the release being after the close.
        Fewer than 7 is refused: the value was not public.
    holidays : iterable of dates, optional
        Exchange holidays to use instead of :func:`us_exchange_holidays`.
    wait_for_file : bool
        Also wait for the first Monday after FINRA's dissemination date, which is when the bulk file is
        stamped on FINRA's server for 19 of the 22 files of 2023 to 2026 that were checked (see the module
        docstring).
        The result is the later of the two dates.

    Returns
    -------
    pd.Timestamp or pd.DatetimeIndex
        Same shape as ``settlement``. A value with this date is on the panel row of that date and later.
    """
    if isinstance(lag_business_days, bool) or int(lag_business_days) != lag_business_days:
        raise TypeError(f"lag_business_days must be an integer, got {lag_business_days!r}.")
    if lag_business_days < FINRA_DISSEMINATION_LAG:
        raise ValueError(
            f"lag_business_days={lag_business_days} is earlier than FINRA's dissemination "
            f"({FINRA_DISSEMINATION_LAG} business days after settlement); that would use a value before it was public."
        )
    scalar = np.ndim(settlement) == 0
    stamps = _ns_index([settlement] if scalar else list(settlement))
    if stamps.isna().any():
        raise ValueError("settlement contains a missing date.")
    if len(stamps) == 0:
        return pd.DatetimeIndex([])
    closed = _holiday_days(holidays, int(stamps.year.min()) - 1, int(stamps.year.max()) + 2)
    days = stamps.to_numpy().astype("datetime64[D]")
    available = np.busday_offset(days, int(lag_business_days), roll="backward", holidays=closed)
    if wait_for_file:
        published = np.busday_offset(days, FINRA_DISSEMINATION_LAG, roll="backward", holidays=closed)
        weekday = (published.astype("int64") + 3) % 7                      # 1 January 1970 was a Thursday
        monday = published + ((7 - weekday - 1) % 7 + 1).astype("timedelta64[D]")
        available = np.maximum(available, monday)
    out = pd.DatetimeIndex(available.astype("datetime64[ns]"))
    return out[0] if scalar else out


# ---------------------------------------------------------------------------------------------- parsers
def _clean_lines(text: Any, what: str) -> List[str]:
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    if not isinstance(text, str):
        raise TypeError(f"{what}: expected the text of the file, got {type(text).__name__}.")
    lines = [line for line in text.lstrip("\ufeff").splitlines() if line.strip()]
    if not lines:
        raise DataSourceError(f"{what}: the file is empty.")
    if lines[0].lstrip().startswith("<"):
        raise DataSourceError(f"{what}: got an XML or HTML page instead of the file "
                              "(FINRA answers so when a file does not exist).")
    return lines


def _to_number(values: Sequence[str]) -> np.ndarray:
    return pd.to_numeric(pd.Series(list(values), dtype=object), errors="coerce").to_numpy(dtype="float64")


def parse_finra_short_volume(text: str, require_trailer: bool = False) -> pd.DataFrame:
    """
    Parse one daily short-sale volume file.

    Parameters
    ----------
    text : str
        Content of a ``CNMSshvolYYYYMMDD.txt`` file (or of one facility's file, which has the same layout).
    require_trailer : bool
        Raise when the last line is not the record count. The client asks for it, so that a download cut
        short is never stored.

    Returns
    -------
    pd.DataFrame
        One row per symbol, in file order: ``date``, ``symbol`` (as FINRA writes it, e.g. ``BRK/B``),
        ``short_volume`` (short-exempt included), ``short_exempt_volume``, ``total_volume`` (all trades
        reported to FINRA's facilities: not the consolidated volume) and ``market`` (the facilities, e.g.
        ``"B,Q,N"``). Volumes are floats: recent files carry fractional shares. A file from before the
        short-exempt column existed (February 2011) gives NaN in it.

    Raises
    ------
    DataSourceError
        Not a short volume file, or the record count of the last line does not match the rows.
    """
    lines = _clean_lines(text, "FINRA short volume")
    names = [name.replace(" ", "").strip().lower() for name in lines[0].split("|")]
    needed = {"date", "symbol", "shortvolume", "totalvolume"}
    if not needed <= set(names):
        raise DataSourceError(f"FINRA short volume: unexpected header {lines[0]!r}; "
                              "expected Date|Symbol|ShortVolume|...|TotalVolume|Market.")
    body = lines[1:]
    count: Optional[int] = None
    if body and "|" not in body[-1] and body[-1].strip().isdigit():
        count = int(body.pop().strip())
    elif require_trailer:
        raise DataSourceError("FINRA short volume: the last line is not the record count; the file is incomplete.")
    if count is not None and count != len(body):
        raise DataSourceError(f"FINRA short volume: the file announces {count} records and has {len(body)}; "
                              "the download is incomplete.")
    width = len(names)
    rows = [line.split("|") for line in body]
    bad = next((line for line, row in zip(body, rows) if len(row) != width), None)
    if bad is not None:
        raise DataSourceError(f"FINRA short volume: a line has not {width} fields: {bad!r}.")
    column = {name: [row[i].strip() for row in rows] for i, name in enumerate(names)}
    dates = pd.to_datetime(pd.Series(column["date"], dtype=object), format="%Y%m%d", errors="coerce")
    out = pd.DataFrame({
        "date": dates.to_numpy().astype("datetime64[ns]") if len(rows) else np.array([], dtype="datetime64[ns]"),
        "symbol": pd.Series(column["symbol"], dtype=object),
        "short_volume": _to_number(column["shortvolume"]),
        "short_exempt_volume": (_to_number(column["shortexemptvolume"]) if "shortexemptvolume" in column
                                else np.full(len(rows), np.nan)),
        "total_volume": _to_number(column["totalvolume"]),
        "market": pd.Series(column["market"] if "market" in column else [""] * len(rows), dtype=object),
    }, columns=_VOLUME_COLUMNS)
    if len(out) and (out["date"].isna().any() or (out["symbol"] == "").any()):
        raise DataSourceError("FINRA short volume: a line has no date or no symbol.")
    return out


def _short_interest_rows(lines: List[str]) -> Tuple[List[str], List[List[str]]]:
    """Header names and rows of either layout: bare fields, or every field in double quotes with backslash escapes."""
    quoted = lines[0].lstrip().startswith('"')
    delimiter = "|" if "|" in lines[0] else ","
    if quoted:
        reader = csv.reader(lines, delimiter=delimiter, quotechar='"', escapechar="\\", doublequote=False)
    else:
        reader = csv.reader(lines, delimiter=delimiter, quoting=csv.QUOTE_NONE)
    table = [row for row in reader if row]
    header = [name.strip() for name in table[0]]
    if not {"symbolCode", "currentShortPositionQuantity", "settlementDate"} <= set(header):
        raise DataSourceError(f"FINRA short interest: unexpected header {lines[0][:120]!r}; "
                              "expected symbolCode, currentShortPositionQuantity, settlementDate among the columns.")
    rows = table[1:]
    width = len(header)
    if "issueName" in header:
        # A delimiter inside an unquoted issue name adds fields: give them back to the name.
        at = header.index("issueName")
        after = width - at - 1
        rows = [row if len(row) <= width else row[:at] + [delimiter.join(row[at:len(row) - after])] + row[len(row) - after:]
                for row in rows]
    bad = next((row for row in rows if len(row) != width), None)
    if bad is not None:
        raise DataSourceError(f"FINRA short interest: a line has not {width} fields: {bad!r}.")
    return header, rows


def parse_finra_short_interest(text: str) -> pd.DataFrame:
    """
    Parse one short interest file, in the bare layout (2018 to August 2026) or the quoted one (from October 2026).

    Returns
    -------
    pd.DataFrame
        One row per symbol, in file order: ``settlement_date``, ``symbol`` (no separator: ``BRKB``),
        ``issue_name``, ``market`` (``NYSE``, ``NNM``, ``ARCA``, ``OTC`` ...), ``short_interest`` and
        ``previous_short_interest`` (shares, as traded on their own settlement date),
        ``average_daily_volume`` (FINRA's, between the two settlement dates), ``days_to_cover`` (FINRA's:
        floored at 1.00; NaN where FINRA writes 999.99 because the average volume is zero), ``split_flag``
        (a split between the two settlement dates: the two positions are not comparable), ``revision_flag``
        (the row was corrected after publication) and ``change_percent``.

    Raises
    ------
    DataSourceError
        Not a short interest file.
    """
    lines = _clean_lines(text, "FINRA short interest")
    header, rows = _short_interest_rows(lines)
    return _interest_table({name: [row[i].strip() for row in rows] for i, name in enumerate(header)}, len(rows))


def _interest_table(fields: Mapping[str, List[str]], n_rows: int) -> pd.DataFrame:
    """The table of :func:`parse_finra_short_interest` from FINRA's fields as text (the file's or the API's)."""
    def text_of(name: str) -> List[str]:
        return fields[name] if name in fields else [""] * n_rows

    def number_of(name: str) -> np.ndarray:
        return _to_number(fields[name]) if name in fields else np.full(n_rows, np.nan)

    settlement = pd.to_datetime(pd.Series(text_of("settlementDate"), dtype=object), errors="coerce")
    volume = number_of("averageDailyVolumeQuantity")
    cover = number_of("daysToCoverQuantity")
    with np.errstate(invalid="ignore"):
        cover = np.where((volume == 0.0) | (cover >= _DAYS_TO_COVER_NO_VOLUME), np.nan, cover)
    out = pd.DataFrame({
        "settlement_date": settlement.to_numpy().astype("datetime64[ns]") if n_rows else np.array([], dtype="datetime64[ns]"),
        "symbol": pd.Series(text_of("symbolCode"), dtype=object),
        "issue_name": pd.Series(text_of("issueName"), dtype=object),
        "market": pd.Series(text_of("marketClassCode"), dtype=object),
        "short_interest": number_of("currentShortPositionQuantity"),
        "previous_short_interest": number_of("previousShortPositionQuantity"),
        "average_daily_volume": volume,
        "days_to_cover": cover,
        "split_flag": np.array([flag.upper() == "S" for flag in text_of("stockSplitFlag")], dtype=bool),
        "revision_flag": np.array([flag.upper() == "R" for flag in text_of("revisionFlag")], dtype=bool),
        "change_percent": number_of("changePercent"),
    }, columns=_INTEREST_COLUMNS)
    if len(out) and (out["settlement_date"].isna().any() or (out["symbol"] == "").any()):
        raise DataSourceError("FINRA short interest: a line has no settlement date or no symbol.")
    return out


# ----------------------------------------------------------------------------------------------- client
def _empty_volume_panel() -> pd.DataFrame:
    index = pd.MultiIndex.from_arrays([pd.DatetimeIndex([]), pd.Index([], dtype=object)], names=["date", "ticker"])
    names = ("short_volume", "short_exempt_volume", "short_total_volume")
    return pd.DataFrame({name: np.array([], dtype="float64") for name in names}, index=index)


_NO_REPORT = "symbolCode|currentShortPositionQuantity|settlementDate\n"          # a report without a row
_INTEREST_PANEL_COLUMNS = ["short_interest", "previous_short_interest", "average_daily_volume", "days_to_cover",
                           "split_flag", "revision_flag", "market"]


def _empty_interest_panel() -> pd.DataFrame:
    index = pd.MultiIndex.from_arrays([pd.DatetimeIndex([]), pd.Index([], dtype=object)], names=["settlement_date", "ticker"])
    frame = pd.DataFrame({name: np.array([], dtype="float64") for name in _INTEREST_PANEL_COLUMNS[:4]}, index=index)
    frame["split_flag"] = np.array([], dtype=bool)
    frame["revision_flag"] = np.array([], dtype=bool)
    frame["market"] = np.array([], dtype=object)
    return frame


def _wanted(symbols: Optional[Iterable[str]], history: Optional[pd.DataFrame], file: str) -> Tuple[Optional[Dict[str, str]], Optional[List[str]]]:
    """FINRA symbol -> ticker for the symbols asked, and the list of FINRA symbols to read (``None``: all)."""
    if history is None:
        wanted = _symbol_map(symbols, file)
        return wanted, None if wanted is None else list(wanted)
    if not isinstance(history, pd.DataFrame) or not set(_SPAN_COLUMNS) <= set(history.columns):
        raise TypeError("symbol_history must be the table that trace_finra_symbols returns.")
    if symbols is not None:
        raise ValueError("Give symbols or symbol_history, not both: the history names its own tickers.")
    if file == "short_interest":
        return None, sorted(set(history["symbol"]))
    return None, sorted({code for symbol, ticker in zip(history["symbol"], history["ticker"]) for code in _daily_codes(symbol, str(ticker))})


def _volume_panel(pieces: List[pd.DataFrame], wanted: Optional[Mapping[str, str]],
                  history: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Parsed days as the ``(date, ticker)`` table of ``short_volume_panel``; ``wanted`` maps symbols to tickers."""
    if not pieces:
        return _empty_volume_panel()
    table = pd.concat(pieces, ignore_index=True)
    if history is not None:
        table = _by_history(table, history, "date", "daily")
        tickers = table["ticker"]
    elif wanted is not None:
        tickers = table["symbol"].map(wanted)
    else:
        tickers = table["symbol"].map({symbol: finra_symbol_to_ticker(symbol) for symbol in table["symbol"].unique()})
    out = pd.DataFrame(
        {"short_volume": table["short_volume"].to_numpy(), "short_exempt_volume": table["short_exempt_volume"].to_numpy(),
         "short_total_volume": table["total_volume"].to_numpy()},
        index=pd.MultiIndex.from_arrays([pd.DatetimeIndex(table["date"]), tickers.to_numpy(dtype=object)],
                                        names=["date", "ticker"]),
    )
    return out[~out.index.duplicated(keep="last")].sort_index()


def _interest_panel(pieces: List[pd.DataFrame], wanted: Optional[Mapping[str, str]],
                    history: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Parsed reports as the ``(settlement_date, ticker)`` table of ``short_interest_panel``."""
    if not pieces:
        return _empty_interest_panel()
    table = pd.concat(pieces, ignore_index=True)
    if history is not None:
        table = _by_history(table, history, "settlement_date", "short_interest")
        tickers = table["ticker"]
    else:
        tickers = table["symbol"].map(wanted) if wanted is not None else table["symbol"]
    out = table[_INTEREST_PANEL_COLUMNS].copy()
    out.index = pd.MultiIndex.from_arrays([pd.DatetimeIndex(table["settlement_date"]), tickers.to_numpy(dtype=object)],
                                          names=["settlement_date", "ticker"])
    return out[~out.index.duplicated(keep="last")].sort_index()


class FinraClient:
    """
    Reader of FINRA's daily short-sale volume and short interest files (no API key).

    A file is downloaded once, stored gzip-compressed under ``<cache_dir>/finra`` and read from there
    afterwards, so a research run downloads each day once. A file is treated as final, and never
    requested again, three days after its trade date (FINRA may post an updated daily file the next day) or
    45 days after its settlement date (short interest files are restamped after publication); a younger
    file is reused for ``recent_max_age_hours`` and then asked for again. When that request is refused or
    fails, the stored copy is used (``stale_`` lists such files, and one warning says so): a blocked host
    does not take away what is on disk. A date FINRA had no file for is not asked again by the same client
    for ``recent_max_age_hours``. Weekends, exchange holidays, days before the first file and days after
    today are skipped without a request. Nothing is printed.

    Read the module docstring for what the two files measure and for FINRA's terms of use.

    Parameters
    ----------
    cache_dir : str, Path, False or None
        Where files are kept. ``None`` uses ``$FACTORLAB_CACHE_DIR`` or ``~/.cache/factorlab``; ``False``
        keeps nothing. A file placed by hand at ``<cache_dir>/finra/regsho/CNMSshvolYYYYMMDD.txt`` or
        ``<cache_dir>/finra/short_interest/shrtYYYYMMDD.csv`` (plain or with ``.gz`` added) is used as is.
        A plain file that cannot be read as that date's file raises :class:`DataSourceError` and is left
        where it is; only the ``.gz`` copies, which the client writes itself, are replaced when damaged.
    http : HttpClient, optional
        Pre-configured transport (its own cache is not used).
    fetch : callable, optional
        ``fetch(url) -> bytes, str or None`` replacing the network altogether; ``None`` or a
        :class:`DataNotFoundError` means that the file does not exist. This is how the tests run offline.
    min_interval : float
        Seconds between two requests (default 0.5).
    recent_max_age_hours : float
        Hours a stored copy of a file that is not yet final is reused.
    today : date-like, optional
        The current date (default: now in New York). Later days are not requested.

    Attributes
    ----------
    n_requests : int
        Files asked from the network (or from ``fetch``) so far.
    missing_ : list of (str, pd.Timestamp)
        ``("short_volume" or "short_interest", date)`` of the requests FINRA had no file for, each once.
    stale_ : list of (str, pd.Timestamp)
        Files that are not yet final and whose refresh was refused or failed: the stored copy was used.
    """

    _FINAL_AFTER_DAYS = {"short_volume": 3, "short_interest": 45}
    _FOLDER = {"short_volume": "regsho", "short_interest": "short_interest"}

    def __init__(
        self,
        cache_dir: Union[str, Path, bool, None] = None,
        http: Optional[HttpClient] = None,
        fetch: Optional[Callable[[str], Any]] = None,
        min_interval: float = 0.5,
        recent_max_age_hours: float = 6.0,
        today: Optional[Any] = None,
    ):
        if min_interval < 0:
            raise ValueError(f"min_interval must be >= 0, got {min_interval!r}.")
        if recent_max_age_hours < 0:
            raise ValueError(f"recent_max_age_hours must be >= 0, got {recent_max_age_hours!r}.")
        if fetch is not None and not callable(fetch):
            raise TypeError("fetch must be a callable fetch(url) -> bytes, str or None.")
        if cache_dir is False:
            self.cache_dir: Optional[Path] = None
        elif cache_dir is None or cache_dir is True:
            self.cache_dir = default_cache_dir() / "finra"
        else:
            self.cache_dir = Path(cache_dir).expanduser() / "finra"
        self.http = http or HttpClient(user_agent="python-factorlab", cache_dir=False, min_interval=float(min_interval),
                                       max_retries=3)
        self._fetch_override = fetch
        self.recent_max_age = float(recent_max_age_hours) * 3600.0
        self._today = _ts(today) if today is not None else None
        if today is not None and self._today is pd.NaT:
            raise ValueError(f"today is not a date: {today!r}.")
        self.n_requests = 0
        self.missing_: List[Tuple[str, pd.Timestamp]] = []
        self.stale_: List[Tuple[str, pd.Timestamp]] = []
        self._no_answer: Dict[Tuple[str, pd.Timestamp], float] = {}     # when a request last came back empty
        self._report_rows: Dict[pd.Timestamp, int] = {}                 # rows of the short interest files read

    # ------------------------------------------------------------------ helpers
    def today(self) -> pd.Timestamp:
        """The date taken as today: the ``today`` argument, else the current date in New York."""
        if self._today is not None:
            return self._today
        try:
            return pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
        except Exception:  # no time-zone database on this machine
            return (pd.Timestamp.now(tz="UTC").tz_localize(None) - pd.Timedelta(hours=5)).normalize()

    @staticmethod
    def file_url(kind: str, date: Any) -> str:
        """Address of the daily file (``kind="short_volume"``) or the short interest file (``"short_interest"``) of a date."""
        stamp = _ts(date)
        if stamp is pd.NaT:
            raise ValueError(f"Not a date: {date!r}.")
        if kind == "short_volume":
            return f"{FINRA_CDN_URL}/regsho/daily/CNMSshvol{stamp:%Y%m%d}.txt"
        if kind == "short_interest":
            return f"{FINRA_CDN_URL}/otcmarket/biweekly/shrt{stamp:%Y%m%d}.csv"
        raise ValueError(f"kind must be 'short_volume' or 'short_interest', got {kind!r}.")

    def cache_path(self, kind: str, date: Any) -> Optional[Path]:
        """File a download is stored in (gzip), or ``None`` when nothing is kept."""
        if self.cache_dir is None:
            return None
        name = self.file_url(kind, date).rsplit("/", 1)[1]
        return self.cache_dir / self._FOLDER[kind] / f"{name}.gz"

    def _stored(self, kind: str, stamp: pd.Timestamp) -> Optional[Tuple[Path, str, bool]]:
        """``(file, text, fresh)`` of the stored copy; ``fresh`` is False for a copy that is due for a refresh."""
        path = self.cache_path(kind, stamp)
        if path is None:
            return None
        final = (self.today() - stamp).days >= self._FINAL_AFTER_DAYS[kind]
        for candidate in (path, path.with_name(path.name[:-3])):
            if not candidate.is_file():
                continue
            fresh = final or (time.time() - candidate.stat().st_mtime) <= self.recent_max_age
            raw = candidate.read_bytes()
            try:
                if candidate.suffix == ".gz":
                    raw = gzip.decompress(raw)
            except (OSError, EOFError, zlib.error):       # zlib.error: a valid header and a damaged body
                candidate.unlink()
                continue
            return candidate, raw.decode("utf-8", errors="replace"), fresh
        return None

    def _store(self, kind: str, stamp: pd.Timestamp, text: str) -> None:
        path = self.cache_path(kind, stamp)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_bytes(gzip.compress(text.encode("utf-8")))
        os.replace(tmp, path)  # atomic, so a crash never leaves half a file

    def _download(self, kind: str, stamp: pd.Timestamp) -> Optional[str]:
        url = self.file_url(kind, stamp)
        self.n_requests += 1
        try:
            payload = self._fetch_override(url) if self._fetch_override is not None else self.http.get(url, cache=False)
        except DataSourceError as exc:
            # FINRA's server answers 403 "Access Denied" (not 404) for a file that does not exist.
            if isinstance(exc, DataNotFoundError) or exc.status in (403, 404):
                return None
            raise
        if payload is None:
            return None
        text = payload.decode("utf-8", errors="replace") if isinstance(payload, (bytes, bytearray)) else str(payload)
        return None if text.lstrip().startswith("<") else text

    def _table(self, kind: str, stamp: pd.Timestamp) -> Optional[pd.DataFrame]:
        """The parsed file of one date, from the store or the network; ``None`` when FINRA has no such file."""
        date_column = "date" if kind == "short_volume" else "settlement_date"

        def parse(text: str) -> pd.DataFrame:
            if kind == "short_volume":
                table = parse_finra_short_volume(text, require_trailer=True)
            else:
                table = parse_finra_short_interest(text)
            if len(table) and not (table[date_column] == stamp).all():
                found = sorted({d.strftime("%Y-%m-%d") for d in pd.DatetimeIndex(table[date_column].unique())})[:3]
                raise DataSourceError(f"FINRA {kind} file of {stamp.date()} holds rows dated {found}.")
            return table

        key = (kind, stamp)
        stored = self._stored(kind, stamp)
        fallback: Optional[pd.DataFrame] = None
        if stored is not None:
            path, text, fresh = stored
            try:
                table = parse(text)
            except DataSourceError as exc:
                if path.suffix != ".gz":
                    raise DataSourceError(
                        f"The file placed by hand at {path} cannot be read as FINRA's {kind} file of {stamp.date()} "
                        f"({exc}). It was left as it is: correct it or remove it."
                    ) from exc
                path.unlink()  # do not keep serving a damaged copy of our own; fall through to a download
            else:
                if kind == "short_interest":
                    self._report_rows[stamp] = len(table)
                if fresh:
                    return table
                fallback = table  # due for a refresh, and still the best there is if the refresh fails
        asked_at = self._no_answer.get(key)
        if asked_at is not None and (time.time() - asked_at) <= self.recent_max_age:
            return fallback
        try:
            text = self._download(kind, stamp)
        except DataSourceError:
            if fallback is None:
                raise
            text = None
        if text is None:
            first_time = key not in self._no_answer
            self._no_answer[key] = time.time()
            if fallback is not None:
                if key not in self.stale_:
                    self.stale_.append(key)
                if len(self.stale_) == 1 and first_time:
                    warnings.warn(
                        f"FINRA did not answer the refresh of the {kind} file of {stamp.date()}, which is not final "
                        "yet (its server answers HTTP 403 for a missing file and for a blocked host alike). The stored "
                        "copy is used, here and for any other such file of this client; `stale_` lists them.",
                        RuntimeWarning, stacklevel=3,
                    )
                return fallback
            if first_time:
                self.missing_.append(key)
            return None
        self._no_answer.pop(key, None)
        table = parse(text)
        if kind == "short_interest":
            self._check_complete(stamp, text, len(table))
            self._report_rows[stamp] = len(table)
        self._store(kind, stamp, text)
        return table

    def _check_complete(self, stamp: pd.Timestamp, text: str, n_rows: int) -> None:
        """
        Refuse a short interest download that looks cut. The file has no record count (the daily file
        has one), so two signs are used: FINRA's files end with a line break, and a report has about as
        many rows as the reports around it.
        """
        if not text.endswith("\n"):
            raise DataSourceError(
                f"The short interest file of {stamp.date()} ends in the middle of a line: the download was cut. "
                "Nothing was stored; ask again."
            )
        near = [rows for date, rows in self._report_rows.items() if date != stamp and abs((date - stamp).days) <= 100]
        if near and n_rows < 0.5 * float(np.median(near)):
            raise DataSourceError(
                f"The short interest file of {stamp.date()} has {n_rows} rows where the reports around it have "
                f"about {int(np.median(near))}: the download looks cut. Nothing was stored; ask again."
            )

    def _check_refused(self, kind: str, asked: int, found: int, first: pd.Timestamp, last: pd.Timestamp) -> None:
        if asked >= 5 and found == 0:
            raise DataSourceError(
                f"FINRA had no {kind} file for any of the {asked} dates asked between {first.date()} and {last.date()}. "
                "cdn.finra.org answers HTTP 403 both for a missing file and for a blocked host: check the network."
            )

    # ------------------------------------------------------------------ daily short-sale volume
    def short_volume(self, date: Any) -> pd.DataFrame:
        """
        The daily short-sale volume file of one trade date, every symbol.

        Returns
        -------
        pd.DataFrame
            The columns of :func:`parse_finra_short_volume` plus ``ticker`` (the symbol in the library's
            spelling, ``BRK-B``). Empty when there is no file: a weekend, a holiday, a date before
            1 August 2018, or a day whose file is not posted yet (FINRA posts by 6 p.m. Eastern).
        """
        stamp = _ts(date)
        if stamp is pd.NaT:
            raise ValueError(f"Not a date: {date!r}.")
        table = None
        if self._is_session(stamp) and FINRA_SHORT_VOLUME_START <= stamp <= self.today():
            table = self._table("short_volume", stamp)
        if table is None:
            table = parse_finra_short_volume("Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n")
        table = table.copy()
        table["ticker"] = [finra_symbol_to_ticker(symbol) for symbol in table["symbol"]]
        return table

    @staticmethod
    def _is_session(stamp: pd.Timestamp) -> bool:
        closed = np.array(_exchange_holidays(stamp.year, stamp.year), dtype="datetime64[D]")
        return bool(np.is_busday(np.datetime64(stamp.strftime("%Y-%m-%d"), "D"), holidays=closed))

    def short_volume_panel(
        self,
        start: Any,
        end: Any,
        symbols: Optional[Iterable[str]] = None,
        progress: Optional[Callable[[int, int], None]] = None,
        symbol_history: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Daily short-sale volume of many days as a ``(date, ticker)`` table.

        Parameters
        ----------
        start, end : date-like
            First and last trade date, both included. Dates before 1 August 2018 or after today are left out.
        symbols : iterable of str, optional
            Tickers to keep, in the library's spelling (``BRK-B``; ``BRK.B`` and ``BRK/B`` also work). The
            result names them as given. ``None`` keeps every symbol of the files (about 12,000 a day).
        progress : callable, optional
            ``progress(done, total)`` after each day. Nothing is printed otherwise.
        symbol_history : pd.DataFrame, optional
            The table of :func:`trace_finra_symbols`: each ticker is read under the symbol it had on the day.
            It replaces ``symbols``.

        Returns
        -------
        pd.DataFrame
            Indexed by ``(date, ticker)``, sorted: ``short_volume`` (short-exempt included),
            ``short_exempt_volume`` and ``short_total_volume`` (the total of the trades reported to FINRA,
            NOT the consolidated volume), in shares as traded that day. A symbol without a reported trade
            on a day has no row. ``attrs["missing_days"]`` lists the business days without a file.

        Warns
        -----
        RuntimeWarning
            When a business day more than two days old has no file (the result has a gap).

        Raises
        ------
        DataSourceError
            When five or more days were asked and none had a file, which is what a blocked host looks like.
        """
        first, last = _ts(start), _ts(end)
        if first is pd.NaT or last is pd.NaT:
            raise ValueError("start and end must be dates.")
        if last < first:
            raise ValueError(f"end ({last.date()}) is before start ({first.date()}).")
        wanted, codes = _wanted(symbols, symbol_history, "daily")
        today = self.today()
        first, last = max(first, FINRA_SHORT_VOLUME_START), min(last, today)
        days = pd.DatetimeIndex([])
        if first <= last:
            closed = pd.DatetimeIndex(np.array(_exchange_holidays(first.year, last.year), dtype="datetime64[ns]"))
            days = pd.bdate_range(first, last).difference(closed)
        pieces: List[pd.DataFrame] = []
        missing: List[pd.Timestamp] = []
        for done, day in enumerate(days, start=1):
            table = self._table("short_volume", day)
            if table is None:
                missing.append(day)
            else:
                if codes is not None:
                    table = table[table["symbol"].isin(codes)]
                pieces.append(table[["date", "symbol", "short_volume", "short_exempt_volume", "total_volume"]])
            if progress is not None:
                progress(done, len(days))
        self._check_refused("short_volume", len(days), len(days) - len(missing), first, last)
        old_gaps = [day for day in missing if (today - day).days > 2]
        if old_gaps:
            shown = ", ".join(str(day.date()) for day in old_gaps[:5])
            warnings.warn(f"FINRA has no short volume file for {len(old_gaps)} business day(s): {shown}"
                          f"{' ...' if len(old_gaps) > 5 else ''}. Those days are missing from the result.",
                          RuntimeWarning, stacklevel=2)
        out = _volume_panel(pieces, wanted, symbol_history)
        out.attrs["missing_days"] = missing
        return out

    # ------------------------------------------------------------------ short interest
    def short_interest(self, settlement_date: Any) -> pd.DataFrame:
        """
        The short interest file of one settlement date, every symbol.

        Returns
        -------
        pd.DataFrame
            The columns of :func:`parse_finra_short_interest`. Empty when FINRA has no file for that date:
            not a settlement date (see :func:`finra_settlement_dates`), before 29 December 2017, or not
            published yet (FINRA publishes on the 7th business day after settlement).
        """
        stamp = _ts(settlement_date)
        if stamp is pd.NaT:
            raise ValueError(f"Not a date: {settlement_date!r}.")
        table = None
        if FINRA_SHORT_INTEREST_START <= stamp and self._published(stamp):
            table = self._table("short_interest", stamp)
        if table is None:
            table = parse_finra_short_interest(_NO_REPORT)
        return table

    def _published(self, stamp: pd.Timestamp) -> bool:
        return bool(short_interest_available_date(stamp, FINRA_DISSEMINATION_LAG) <= self.today())

    def short_interest_panel(
        self,
        start: Any,
        end: Any,
        symbols: Optional[Iterable[str]] = None,
        progress: Optional[Callable[[int, int], None]] = None,
        symbol_history: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Short interest of every settlement date in a window as a ``(settlement_date, ticker)`` table.

        Parameters
        ----------
        start, end : date-like
            First and last SETTLEMENT date, both included. To know the short interest on a panel that
            starts on day ``d``, start about 45 days before ``d``.
        symbols : iterable of str, optional
            Tickers to keep, in the library's spelling (``BRK-B`` is looked up as FINRA's ``BRKB``); the
            result names them as given. ``None`` keeps every symbol under FINRA's own code, which has no
            share-class separator.
        progress : callable, optional
            ``progress(done, total)`` after each file.
        symbol_history : pd.DataFrame, optional
            The table of :func:`trace_finra_symbols`: each ticker is read under the symbol it had at the time.
            It replaces ``symbols``.

        Returns
        -------
        pd.DataFrame
            Indexed by ``(settlement_date, ticker)``, sorted: ``short_interest`` and
            ``previous_short_interest`` (shares, as traded on their settlement date),
            ``average_daily_volume`` and ``days_to_cover`` (FINRA's), ``split_flag``, ``revision_flag`` and
            ``market``. The index date is the settlement date, NOT the date the value became known: use
            :func:`short_interest_available_date` or :func:`finra_short_panel` for that. A symbol absent
            from a report has no row. ``attrs["missing_dates"]`` lists settlement dates without a file.
        """
        first, last = _ts(start), _ts(end)
        if first is pd.NaT or last is pd.NaT:
            raise ValueError("start and end must be dates.")
        if last < first:
            raise ValueError(f"end ({last.date()}) is before start ({first.date()}).")
        wanted, codes = _wanted(symbols, symbol_history, "short_interest")
        dates = self._report_dates(first, last)
        pieces: List[pd.DataFrame] = []
        missing: List[pd.Timestamp] = []
        for done, day in enumerate(dates, start=1):
            table = self._table("short_interest", day)
            if table is None:
                missing.append(day)
            else:
                pieces.append(table[table["symbol"].isin(codes)] if codes is not None else table)
            if progress is not None:
                progress(done, len(dates))
        self._check_refused("short_interest", len(dates), len(dates) - len(missing), first, last)
        # the newest file can come up to a week after its dissemination date: only an older gap is worth a warning
        today = self.today()
        late = [day for day in missing if (today - short_interest_available_date(day, FINRA_DISSEMINATION_LAG)).days > 10]
        if late:
            shown = ", ".join(str(day.date()) for day in late[:5])
            warnings.warn(f"FINRA has no short interest file for {len(late)} settlement date(s): {shown}"
                          f"{' ...' if len(late) > 5 else ''}. Those reports are missing from the result.",
                          RuntimeWarning, stacklevel=2)
        out = _interest_panel(pieces, wanted, symbol_history)
        out.attrs["missing_dates"] = missing
        return out

    def _report_dates(self, first: pd.Timestamp, last: pd.Timestamp) -> List[pd.Timestamp]:
        """The published settlement dates of a window."""
        if last < max(first, FINRA_SHORT_INTEREST_START):
            return []
        return [day for day in finra_settlement_dates(max(first, FINRA_SHORT_INTEREST_START), last) if self._published(day)]

    def _interest_rows(self, first: pd.Timestamp, last: pd.Timestamp, codes: Sequence[str]) -> Tuple[pd.DataFrame, pd.DatetimeIndex]:
        """For :func:`trace_finra_symbols`: the parsed rows of some symbols, and the settlement dates that have a file."""
        found = [(day, self._table("short_interest", day)) for day in self._report_dates(first, last)]
        tables = [table[table["symbol"].isin(codes)] for _, table in found if table is not None]
        rows = pd.concat(tables, ignore_index=True) if tables else parse_finra_short_interest(_NO_REPORT)
        return rows, pd.DatetimeIndex([day for day, table in found if table is not None])

    def _interest_holders(self, asked: Sequence[Tuple[pd.Timestamp, float]]) -> List[List[str]]:
        """For :func:`trace_finra_symbols`: the symbols whose position in the report of a date is exactly this number."""
        out = []
        for day, position in asked:
            table = self._table("short_interest", day)
            out.append([] if table is None else table.loc[table["short_interest"] == position, "symbol"].tolist())
        return out

    def short_panel(self, index: Any, **kwargs: Any) -> pd.DataFrame:
        """:func:`finra_short_panel` with this client: the point-in-time columns on the rows of an equity panel."""
        return finra_short_panel(index, client=self, **kwargs)


# ------------------------------------------------------------------------------------------- symbol history
#: Columns of :func:`trace_finra_symbols`.
_SPAN_COLUMNS = ["ticker", "symbol", "first_settlement", "last_settlement", "begins", "days_from", "days_to", "takes_over"]
_MISSED_REPORTS = 3        # reports in a row a security may be absent from and still be taken for the same one
_FAR_PAST, _FAR_FUTURE = pd.Timestamp("1900-01-01"), pd.Timestamp("2200-01-01")


def _same_name(a: str, b: str) -> bool:
    """Whether two issue names start with the same two words ("Apple Inc. Common Stock", "APPLE INC")."""
    def words(name: str) -> List[str]:
        cleaned = "".join(ch if ch.isalnum() else " " for ch in str(name).upper()).split()
        return [word for word in cleaned if word != "THE"][:2]
    return bool(words(a)) and words(a) == words(b)


def _dates_to_try(given: Any) -> List[pd.Timestamp]:
    """The last dates of a ticker, best first; ``[NaT]`` when there is no limit. An empty place in a list is no date."""
    many = given if isinstance(given, (list, tuple, pd.Index, np.ndarray)) else [given]
    return [day for day in dict.fromkeys(_ts(day) for day in many) if day is not pd.NaT] or [pd.NaT]


def trace_finra_symbols(
    client: Any,
    tickers: Iterable[str],
    start: Any,
    end: Any,
    last_dates: Optional[Mapping[str, Any]] = None,
    former_symbols: Optional[Mapping[str, Iterable[Tuple[str, Any]]]] = None,
) -> pd.DataFrame:
    """
    Which symbol FINRA used for each security at each time, found from the short interest reports themselves.

    A panel names the whole history of a company with one ticker, usually the latest (``META``). FINRA names a
    security by the symbol of the day (``FB`` until June 2022), and the same letters may have belonged to another
    security before (``META`` was an exchange-traded fund; ``IR`` was Trane until March 2020 and the former Gardner
    Denver since). Matching by the ticker alone therefore loses the years before a change or, worse, fills them with
    somebody else's numbers.

    The reports hold the answer. Each row carries the position of the security in the PREVIOUS report, and FINRA
    carries that number over a symbol change. Going back from the last report of a ticker, one report at a time:

    1. the earlier report shows exactly the previous position for the same symbol, or shows the symbol with the
       same name (its first two words) and the later row is flagged as a revision of that number: same security;
    2. otherwise, if exactly one other symbol showed that position and does not go on under its own letters, that
       is the security before it was renamed, and the trace continues with that symbol (if several match, the name
       has to decide);
    3. otherwise, if the earlier report has the symbol with the same name, or the later row is flagged as a
       revision of a position above zero: same security, corrected number (a previous position of zero under a new
       name is a new company under old letters: Fox Corporation in March 2019);
    4. otherwise, if the symbol was in one of the reports just before (up to three may be missing) under the same
       name: same security, missing reports;
    5. otherwise the trace ends: the security is new, or its earlier symbol cannot be found. Earlier rows under the
       same letters are another security and are not used.

    Positions of listed companies have six to eight digits, so an exact match by accident is very unlikely. A
    company that replaced another in a merger is followed only where FINRA itself carried the position over, and
    where FINRA carried on the position of the letters although they changed hands (``DOC`` passed from Physicians
    Realty to Healthpeak in March 2024) the trace follows the wrong company. Compare the result with the volume of
    your panel (:func:`check_finra_symbols`) and name what is wrong or missing in ``former_symbols``.
    Later reports serve to decide WHO a row belongs to, never to change a value.

    Parameters
    ----------
    client : FinraClient or FinraApiClient
    tickers : iterable of str
        Tickers in the library's spelling.
    start, end : date-like
        First and last settlement date to cover.
    last_dates : mapping, optional
        ``{ticker: last date}`` on which the ticker names the company you mean (``None`` or ``NaT``: no limit).
        The trace starts at the last report on or before it, or at one of the two after it when only those list the
        ticker (a change since the last report), so that a later owner of the letters is not taken for a departed
        company. Let ``end`` be about a month after the latest of these dates. A list of dates is tried in its
        order: prices that go on over the counter after a delisting (``FRC``, traded as ``FRCB`` since May 2023) end
        on a day on which FINRA no longer knows the letters, and the last day in an index is the next best answer.
        Empty places in a list are skipped.
    former_symbols : mapping, optional
        Changes you know, ``{ticker: [(former symbol, last date of its use), ...]}``, the symbol in the spelling of
        the short interest data. At that date the trace moves to the former symbol, whatever the reports say, and
        goes on from there (``{"DOC": [("PEAK", "2024-03-01")]}``; Healthpeak's earlier ``HCP`` is then found). It also
        does so when the reports of the newer symbol begin later than that (``CHK`` was not listed for seven months of
        2020 and 2021), and a ``last_dates`` before the change starts with the symbol of that time.

    Returns
    -------
    pd.DataFrame
        One row per ticker and symbol, oldest first:

        ``ticker``, ``symbol``
            The symbol is spelled as the short interest data writes it.
        ``first_settlement``, ``last_settlement``
            Reports that belong to the security under that symbol (``NaT`` when there is none yet).
        ``begins``
            ``"window"`` (at the first report of the window), ``"renamed"`` (it continues the row above),
            ``"given"`` (the same, on the word of ``former_symbols``), ``"listing"`` (no earlier position: a new
            security), ``"unlinked"`` (there was an earlier position and no symbol matches it) or ``"no report"``
            (the letters are in no report of the window).
        ``days_from``, ``days_to``, ``takes_over``
            Trading days on which the symbol may stand for the security in the daily data. The day of a change is
            known to half a month only, so the days between two reports are offered to both symbols;
            ``takes_over`` says that the newer one wins where both traded (its letters were free before).

    Warns
    -----
    RuntimeWarning
        Naming the tickers that FINRA lists in the window but not around their last date: nothing says that those
        rows are the same security, so they are left out.
    """
    first, last = _ts(start), _ts(end)
    if first is pd.NaT or last is pd.NaT:
        raise ValueError("start and end must be dates.")
    if isinstance(tickers, str):
        tickers = [tickers]
    tickers = list(dict.fromkeys(str(ticker) for ticker in tickers))
    wanted = _symbol_map(tickers, "short_interest") if tickers else {}
    limits: Dict[str, pd.Timestamp] = {}                                 # the last date the trace of a ticker started from
    moves: Dict[str, List[Tuple[pd.Timestamp, str]]] = {}
    for ticker, changes in (former_symbols or {}).items():
        moves[str(ticker)] = sorted(((_ts(day), str(symbol)) for symbol, day in changes), reverse=True)
        if any(day is pd.NaT for day, _ in moves[str(ticker)]):
            raise ValueError(f"former_symbols of {ticker!r}: every former symbol needs the last date of its use.")
    book: Dict[str, Dict[int, Tuple[float, float, bool, str]]] = {}       # symbol -> report -> position, previous, revised, name
    dates = pd.DatetimeIndex([])                                         # the reports, in the order that `book` counts them

    def load(codes: Iterable[str]) -> None:
        nonlocal dates
        new = sorted(set(codes) - set(book))
        if not new:
            return
        table, found = client._interest_rows(first, last, new)
        if len(dates) == 0:
            dates = found
        for code in new:
            book[code] = {}
        report = dates.get_indexer(pd.DatetimeIndex(table["settlement_date"]))
        for k, code, now, before, revised, name in zip(report, table["symbol"], table["short_interest"],
                                                       table["previous_short_interest"], table["revision_flag"], table["issue_name"]):
            if k >= 0:
                book[code][int(k)] = (float(now), float(before), bool(revised), str(name))

    def last_report(symbol: str, day: pd.Timestamp) -> int:
        """The last report up to a day that lists a symbol, or -1 when the last few do not."""
        k = int(np.searchsorted(dates.to_numpy(), day.to_datetime64(), side="right")) - 1
        return next((j for j in range(k, max(k - 1 - _MISSED_REPORTS, -1), -1) if j in book[symbol]), -1)

    load([*(wanted or {}), *(symbol for ticker in tickers for _, symbol in moves.get(ticker, []))])
    ends: Dict[str, pd.Timestamp] = {}                                   # a former symbol is the last one FINRA has: until when
    spans: Dict[str, List[Tuple[str, int, int, str]]] = {ticker: [] for ticker in tickers}    # newest first
    walks: List[Tuple[str, str, int, int]] = []                          # ticker, symbol, last report of its span, report reached
    unclear: List[str] = []
    for code, ticker in (wanted or {}).items():
        reports = book[code]
        if not reports and ticker not in moves:
            continue
        begin, newest = -1, False                                        # newest: a date on which the ticker itself was in use
        for limit in _dates_to_try((last_dates or {}).get(ticker)):
            if limit is pd.NaT:
                begin, newest = max(reports, default=-1), True
                break
            then = [(day, former) for day, former in moves.get(ticker, []) if limit <= day]
            if then:                                                     # the company had a former symbol on that day
                begin = last_report(then[-1][1], limit)
                if begin >= 0:
                    (ends[ticker], code), limits[ticker] = then[-1], limit
                    break
                continue
            newest = True
            known = int(np.searchsorted(dates.to_numpy(), limit.to_datetime64(), side="right")) - 1
            begin = next((k for k in (known, known + 1, known + 2) if k in reports), -1) if known >= 0 else -1
            if begin >= 0:
                limits[ticker] = limit
                break
        if begin < 0 and ticker in moves and newest:                     # FINRA has no report of the newest symbol
            ends[ticker], code = moves[ticker][0]
            begin = last_report(code, ends[ticker])
        if begin < 0:                                                    # another owner of the letters, before or after
            unclear.append(ticker)
        else:
            walks.append((ticker, code, begin, begin))

    holders: Dict[Tuple[int, float], List[Tuple[str, str]]] = {}        # report, previous position -> who may be meant
    while walks:
        waiting: List[Tuple[str, str, int, int]] = []
        while walks:
            ticker, code, stop, k = walks.pop()
            rows, begins, at_its_start = book[code], "window", False
            while k > 0:
                move = next(((day, former) for day, former in moves.get(ticker, []) if day < dates[k]), None)
                near = max(k - 1 - _MISSED_REPORTS, 0)                   # the change lies between this report and the one before
                due = move is not None and move[0] >= dates[near] and not any(dates[j] > move[0] for j in range(near, k) if j in rows)
                if due or (move is not None and at_its_start):
                    at_its_start = False
                    before_move = last_report(move[1], move[0])
                    if before_move < 0:
                        begins = "unlinked"
                        break
                    spans[ticker].append((code, k, stop, "given"))
                    code, stop, k = move[1], before_move, before_move
                    rows = book[code]
                    continue
                _, before, revised, name = rows[k]
                carried = np.isfinite(before) and before > 0.0
                earlier = rows.get(k - 1)
                if earlier is not None and (earlier[0] == before or (revised and _same_name(earlier[3], name))):
                    k -= 1
                    continue
                if carried:
                    if (k, before) not in holders:
                        begins = "wait"
                        break
                    candidates = [(symbol, former) for symbol, former in holders[(k, before)] if symbol != code]
                    if len(candidates) > 1:
                        candidates = [(symbol, former) for symbol, former in candidates if _same_name(former, name)]
                    if len(candidates) == 1:
                        spans[ticker].append((code, k, stop, "renamed"))
                        code, stop, k = candidates[0][0], k - 1, k - 1
                        if code not in book:                             # read with those of the other companies, below
                            begins = "wait"
                            break
                        rows = book[code]
                        continue
                if earlier is not None and ((revised and carried) or _same_name(earlier[3], name)):
                    k -= 1
                    continue
                gap = next((j for j in range(k - 2, max(k - 2 - _MISSED_REPORTS, -1), -1) if j in rows), None)
                if earlier is None and gap is not None and _same_name(rows[gap][3], name):
                    k = gap
                    continue
                if move is not None:                                     # nothing before it in the reports, but you know better
                    at_its_start = True
                    continue
                begins = "unlinked" if carried else "listing"
                break
            if begins == "wait":
                waiting.append((ticker, code, stop, k))
            else:
                spans[ticker].append((code, k, stop, begins))
        asked = sorted({(k, book[code][k][1]) for _, code, _, k in waiting if code in book})
        load({code for _, code, _, _ in waiting})
        for (k, before), found in zip(asked, client._interest_holders([(dates[k - 1], before) for k, before in asked])):
            holders[(k, before)] = []
            if found:                                                    # those that do not go on under their own letters
                pair, _ = client._interest_rows(dates[k - 1], dates[k], sorted(found))
                goes_on = set(pair.loc[(pair["settlement_date"] == dates[k]) & (pair["previous_short_interest"] == before), "symbol"])
                held = pair[(pair["settlement_date"] == dates[k - 1]) & (pair["short_interest"] == before)]
                holders[(k, before)] = [(str(symbol), str(former)) for symbol, former in zip(held["symbol"], held["issue_name"])
                                        if symbol not in goes_on]
        walks = waiting

    if unclear:
        warnings.warn(f"FINRA lists {len(unclear)} ticker(s) in the window but not around their last date, so their rows may be "
                      f"another security's and are left out: {', '.join(sorted(unclear)[:15])}{' ...' if len(unclear) > 15 else ''}.",
                      RuntimeWarning, stacklevel=2)

    day = pd.Timedelta(days=1)
    rows_out: List[Tuple[Any, ...]] = []
    for ticker in tickers:
        parts = spans[ticker][::-1]
        first_try = _dates_to_try((last_dates or {}).get(ticker))[0]
        until = limits.get(ticker, _FAR_FUTURE if parts or first_try is pd.NaT else first_try)
        if not parts:
            if ticker not in unclear:
                rows_out.append((ticker, ticker_to_finra_symbol(ticker, "short_interest"), pd.NaT, pd.NaT, "no report", _FAR_PAST, until, False))
            continue
        lines = []
        for i, (code, low, high, begins) in enumerate(parts):
            fresh = low == 0 or low - 1 not in book[code]                # the letters were free at the report before
            start_day = dates[low]
            if i == 0 and low == 0:
                start_day = _FAR_PAST
            elif fresh:
                start_day = dates[low - 1] + day
            lines.append([ticker, code, dates[low], dates[high], begins, start_day, min(until, ends.get(ticker, until)), i > 0 and fresh and begins != "given"])
            if begins == "given":                                        # the day is known
                changed = next(moved for moved, _ in moves[ticker] if moved < dates[low])
                lines[i - 1][6], lines[i][5] = min(changed, until), changed + day
            elif i > 0:                                                  # until when the older symbol may be read
                old_code, old_high = parts[i - 1][0], parts[i - 1][2]
                gone = low not in book[old_code]                         # its letters are not another security's at the next report
                lines[i - 1][6] = min(dates[low] - day if fresh or gone else dates[old_high], until)
                if not fresh and gone:                                   # the newer letters were another security's until the change
                    lines[i][5] = dates[old_high] + day
        rows_out += [tuple(line) for line in lines]
    out = pd.DataFrame(rows_out, columns=_SPAN_COLUMNS)
    for column in ("first_settlement", "last_settlement", "days_from", "days_to"):
        out[column] = pd.to_datetime(out[column]).astype("datetime64[ns]")
    out["takes_over"] = out["takes_over"].astype(bool)
    return out


def check_finra_symbols(history: pd.DataFrame, short_interest: pd.DataFrame, volume: pd.Series, tolerance: float = 0.35) -> pd.DataFrame:
    """
    Is each traced security the one of the panel? FINRA's average volume against the panel's own.

    Each short interest row carries FINRA's average daily volume since the report before. For the right company it is
    the mean of the panel's daily volume over the same days; for another company it is not (on the S&P 500 members of
    2018 to 2026 the median ratio is 1.00 and nine in ten are between 0.89 and 1.00).

    Parameters
    ----------
    history : pd.DataFrame
        The table of :func:`trace_finra_symbols`.
    short_interest : pd.DataFrame
        ``client.short_interest_panel(..., symbol_history=history)``.
    volume : pd.Series
        ``(date, ticker)`` consolidated volume AS TRADED: ``panel["volume"] / panel["split_factor"]`` for a panel
        whose volume is restated for splits. Rows left out or missing are not compared, nor is a report with less
        than four fifths of its days. Give the rows you will use (the days in the index), since over-the-counter
        prices after a delisting often carry another volume, and the half month before them: the days before a stock
        joins an index are its busiest, and without them its first report looks like another company's.
    tolerance : float
        A report agrees when its ratio is between ``1 / (1 + tolerance)`` and ``1 + tolerance``. A span fits when at
        least four fifths of its reports agree (a symbol that changed hands inside a span spoils a part of it), or when
        one report alone does not (the first one after a merger often covers other days than the panel). The
        default leaves room for a price source that restates volume for a spin-off without listing it (Howmet
        before April 2020: 0.77 in every report); other companies are usually far outside.

    Returns
    -------
    pd.DataFrame
        ``history`` with ``compared`` (reports with both numbers), ``volume_ratio`` (their median ratio), ``agree``
        (the share of them that agree) and ``fits`` (``True`` also where nothing could be compared).
        ``history[checked["fits"]]`` leaves out what is wrong: a missing value does less harm than another company's.
    """
    if not tolerance > 0.0:
        raise ValueError(f"tolerance must be > 0, got {tolerance!r}.")
    out = history.copy()
    traded = volume.unstack()
    traded.index = _ns_index(traded.index)
    traded = traded.sort_index()
    total = np.vstack([np.zeros(traded.shape[1]), np.nancumsum(traded.to_numpy(dtype="float64"), axis=0)])
    count = np.vstack([np.zeros(traded.shape[1]), np.cumsum(np.isfinite(traded.to_numpy(dtype="float64")), axis=0)])
    settled = pd.DatetimeIndex(short_interest.index.get_level_values(0))
    names = short_interest.index.get_level_values(1).astype(str)
    calendar = finra_settlement_dates(settled.min() - pd.Timedelta(days=40), settled.max()) if len(settled) else settled
    earlier = calendar[np.maximum(np.searchsorted(calendar.to_numpy(), settled.to_numpy(), side="left") - 1, 0)]
    column = traded.columns.astype(str).get_indexer(names)
    low = np.searchsorted(traded.index.to_numpy(), earlier.to_numpy(), side="right")
    high = np.searchsorted(traded.index.to_numpy(), settled.to_numpy(), side="right")
    with np.errstate(invalid="ignore", divide="ignore"):
        seen = count[high, column] - count[low, column]
        ratio = short_interest["average_daily_volume"].to_numpy(dtype="float64") / ((total[high, column] - total[low, column]) / seen)
        weekdays = np.busday_count(earlier.to_numpy().astype("datetime64[D]"), settled.to_numpy().astype("datetime64[D]"))
        ratio = np.where(seen >= 0.8 * weekdays, ratio, np.nan)          # a mean over a part of the days proves nothing
    usable = pd.Series(np.where((column >= 0) & np.isfinite(ratio) & (ratio > 0.0), ratio, np.nan), index=settled).groupby(names)
    usable = {ticker: values.dropna().sort_index() for ticker, values in usable}
    compared, median, agree = [], [], []
    for ticker, first, last in zip(out["ticker"], out["first_settlement"], out["last_settlement"]):
        values = usable.get(str(ticker), pd.Series(dtype="float64", index=pd.DatetimeIndex([])))
        values = values[(values.index >= first) & (values.index <= last)] if first is not pd.NaT else values.iloc[:0]
        compared.append(len(values))
        median.append(float(values.median()) if len(values) else np.nan)
        agree.append(float(values.between(1.0 / (1.0 + tolerance), 1.0 + tolerance).mean()) if len(values) else np.nan)
    out["compared"], out["volume_ratio"], out["agree"] = compared, median, agree
    out["fits"] = ~((out["agree"] < 0.8) & (out["compared"] * (1.0 - out["agree"]) > 1.5))
    return out


def _by_history(table: pd.DataFrame, history: pd.DataFrame, date_column: str, file: str) -> pd.DataFrame:
    """Rows of a parsed table under the tickers of ``history`` (added as column ``ticker``), each symbol in its own time."""
    dates = table[date_column].to_numpy()
    at = {symbol: np.asarray(rows) for symbol, rows in table.groupby("symbol", sort=False).indices.items()}
    low, high = ("days_from", "days_to") if file == "daily" else ("first_settlement", "last_settlement")
    chosen: List[np.ndarray] = []
    names: List[str] = []
    for ticker, spans in history.groupby("ticker", sort=False):
        taken: Dict[Any, int] = {}                                      # date -> row
        for symbol, since, until, wins in zip(spans["symbol"], spans[low].to_numpy(), spans[high].to_numpy(), spans["takes_over"]):
            codes = _daily_codes(symbol, str(ticker)) if file == "daily" else [symbol]
            rows = next((at[code] for code in codes if code in at), None)
            if rows is None:
                continue
            for row in rows[(dates[rows] >= since) & (dates[rows] <= until)]:
                if wins or dates[row] not in taken:
                    taken[dates[row]] = int(row)
        chosen.append(np.fromiter(taken.values(), dtype=np.int64, count=len(taken)))
        names += [str(ticker)] * len(taken)
    rows = np.concatenate(chosen) if chosen else np.array([], dtype=np.int64)
    out = table.iloc[rows].reset_index(drop=True)
    out["ticker"] = pd.Series(names, dtype=object, index=out.index)
    return out


def _daily_codes(symbol: str, ticker: str) -> List[str]:
    """
    Spellings the daily file may use for a short interest symbol, the likeliest first.

    The ticker's own symbol has one (``BRKB`` is ``BRK/B`` because the ticker is ``BRK-B``). An earlier symbol of
    another company name carries no sign of a share class: ``RDSA`` was ``RDS/A``, so both forms are tried.
    """
    if symbol == ticker_to_finra_symbol(ticker, "short_interest"):
        return [ticker_to_finra_symbol(ticker, "daily")]
    split = [f"{symbol[:-1]}/{symbol[-1]}"] if len(symbol) > 2 and symbol[-1].isalpha() else []
    return split + [symbol] if _parse_ticker(ticker)[1] == "class" else [symbol] + split


# -------------------------------------------------------------------------------------- point-in-time panel
def _panel_index(index: Any) -> pd.MultiIndex:
    if isinstance(index, (pd.DataFrame, pd.Series)):
        index = index.index
    if isinstance(index, pd.MultiIndex):
        if index.nlevels != 2:
            raise ValueError("index must be a two-level (date, ticker) MultiIndex.")
        out = pd.MultiIndex.from_arrays([_ns_index(index.get_level_values(0)), index.get_level_values(1).astype(str)],
                                        names=[index.names[0] or "date", index.names[1] or "ticker"])
    elif isinstance(index, tuple) and len(index) == 2:
        dates = _ns_index(list(index[0])).unique().sort_values()
        tickers = list(dict.fromkeys(str(t) for t in ([index[1]] if isinstance(index[1], str) else index[1])))
        out = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    else:
        raise TypeError("index must be a (date, ticker) MultiIndex, a panel carrying one, or a tuple (dates, tickers).")
    if len(out) == 0:
        raise ValueError("index has no rows.")
    if out.get_level_values(0).isna().any():
        raise ValueError("index has a missing date.")
    if out.has_duplicates:
        raise ValueError("index has duplicate (date, ticker) rows.")
    return out


def _frame_codes(frame: pd.DataFrame, name: str, needed: Sequence[str], file: str) -> Tuple[pd.DatetimeIndex, np.ndarray]:
    if not isinstance(frame, pd.DataFrame) or not isinstance(frame.index, pd.MultiIndex) or frame.index.nlevels != 2:
        raise TypeError(f"{name} must be a DataFrame indexed by (date, ticker), as FinraClient returns it.")
    lacking = [column for column in needed if column not in frame.columns]
    if lacking:
        raise ValueError(f"{name} lacks column(s) {lacking}.")
    spelled = {ticker: ticker_to_finra_symbol(str(ticker), file) for ticker in frame.index.get_level_values(1).unique()}
    codes = frame.index.get_level_values(1).map(spelled).to_numpy(dtype=object)
    return _ns_index(frame.index.get_level_values(0)), codes


def _default_client() -> Any:
    from factorlab.data.sources.finra_api import FinraApiClient     # imported here: that module builds on this one

    client = FinraApiClient()
    return client if client.has_credential else FinraClient()


def finra_short_panel(
    index: Any,
    client: Optional[FinraClient] = None,
    short_volume: Optional[pd.DataFrame] = None,
    short_interest: Optional[pd.DataFrame] = None,
    lag_business_days: int = DEFAULT_SHORT_INTEREST_LAG,
    wait_for_file: bool = False,
    max_stale_days: int = 45,
    short_volume_lag: int = 0,
    holidays: Optional[Iterable[Any]] = None,
    follow_symbols: Union[bool, Mapping[str, Any]] = False,
    former_symbols: Optional[Mapping[str, Iterable[Tuple[str, Any]]]] = None,
) -> pd.DataFrame:
    """
    FINRA's short selling columns on the rows of an equity panel, each value on the first row it was known.

    Parameters
    ----------
    index : pd.MultiIndex, panel, or tuple (dates, tickers)
        The ``(date, ticker)`` rows wanted: an index, a frame or series carrying one, or a pair of dates and
        tickers (every combination). Tickers are in the library's spelling (``BRK-B``) and are matched to
        the symbol FINRA used on the row's date (see "Ticker changes" in the module docstring and
        ``follow_symbols``).
    client : FinraClient or FinraApiClient, optional
        Used to download what ``short_volume`` and ``short_interest`` do not provide. Default: FINRA's API
        (:class:`~factorlab.data.sources.finra_api.FinraApiClient`) when its two environment variables are set,
        else the files (:class:`FinraClient`). The API holds the daily volume for one rolling year only.
    short_volume, short_interest : pd.DataFrame, optional
        Tables already loaded with :meth:`FinraClient.short_volume_panel` and
        :meth:`FinraClient.short_interest_panel`. The short interest table should start about 45 days
        before the first panel date.
    lag_business_days : int
        Business days between a settlement date and the first row that shows its short interest (default 8;
        FINRA's own rule is 7 and fewer is refused). See :func:`short_interest_available_date`.
    wait_for_file : bool
        Also wait for the first Monday after the dissemination date (see the module docstring).
    max_stale_days : int
        A short interest value is dropped once its settlement date is more than this many calendar days
        old. With the default 45 a value survives one missed report (reports are about 15 days apart and
        arrive about 12 days late) and not two: a stock that left FINRA's file does not keep its last value.
    short_volume_lag : int
        Panel sessions by which the daily file is delayed. 0 (default) puts the file of day ``d`` on the row
        of ``d``: right for a signal traded on ``d + 1``, since FINRA posts by 6 p.m. Eastern. Use 1 if the
        row of ``d`` is traded at the close of ``d``.
    holidays : iterable of dates, optional
        Exchange holidays to use instead of :func:`us_exchange_holidays` in the business-day count.
    follow_symbols : bool or mapping
        Read each ticker under the symbol it had at the time, as :func:`trace_finra_symbols` finds it, going
        back from the ticker's last row in ``index``. For a panel that names a company's whole history with one
        ticker. A mapping ``{ticker: date}`` does the same and gives a second date to start from where FINRA does
        not list the ticker around its last row: a panel can hold over-the-counter prices of a delisted company
        whose symbol has changed by then, and the date is, say, its last day in the index (``None`` or ``NaT``:
        no second date). It applies to what this function downloads; ``attrs["symbol_history"]`` holds the table,
        which :func:`check_finra_symbols` compares with the panel's volume.
    former_symbols : mapping, optional
        With ``follow_symbols``: the symbol changes you know, see :func:`trace_finra_symbols`.

    Returns
    -------
    pd.DataFrame
        On the rows of ``index`` and, when a MultiIndex or a panel was given, with that very index (dates
        with a time zone or a time of day are matched by their calendar date, tickers by their text),
        the columns :data:`FINRA_SHORT_PANEL_COLUMNS`:

        ``short_volume``, ``short_total_volume``
            Shares sold short and all shares in the trades reported to FINRA's facilities that day. The
            total is NOT the consolidated volume. NaN when the symbol is not in the day's file.
        ``short_interest``
            Shares held short, from the latest report known on the row's date that lists the ticker, in
            shares as traded on its settlement date (a later split is not applied).
        ``short_interest_settlement``
            The settlement date that value refers to (datetime).
        ``short_days_to_cover``
            FINRA's days to cover from the same report (floored at 1.00 by FINRA; NaN where FINRA's average
            volume is zero).

        All NaN (NaT) where nothing is known. No value is filled backwards.
    """
    if not isinstance(follow_symbols, (bool, np.bool_, Mapping)):
        raise TypeError(f"follow_symbols must be True, False or a mapping of tickers to dates, got {type(follow_symbols).__name__}.")
    follow = bool(follow_symbols) or isinstance(follow_symbols, Mapping)
    target = _panel_index(index)
    given = index.index if isinstance(index, (pd.DataFrame, pd.Series)) else index
    for name, value in (("max_stale_days", max_stale_days), ("short_volume_lag", short_volume_lag)):
        if isinstance(value, bool) or int(value) != value:
            raise TypeError(f"{name} must be an integer, got {value!r}.")
    if max_stale_days < 1:
        raise ValueError(f"max_stale_days must be >= 1, got {max_stale_days}.")
    if short_volume_lag < 0:
        raise ValueError(f"short_volume_lag must be >= 0, got {short_volume_lag}; a negative lag would look into the future.")
    short_interest_available_date(pd.Timestamp("2020-01-15"), lag_business_days)  # validates the lag before any download

    row_dates = target.get_level_values(0)
    row_tickers = target.get_level_values(1)
    sessions = row_dates.unique().sort_values()
    tickers = list(dict.fromkeys(row_tickers))
    history: Optional[pd.DataFrame] = None
    first_report = sessions[0] - pd.Timedelta(days=max_stale_days + 30)
    if short_volume is None or short_interest is None:
        client = client or _default_client()
        if follow:
            last_rows = pd.Series(row_dates, index=row_tickers).groupby(level=0).max()
            second = {str(ticker): _ts(day) for ticker, day in follow_symbols.items()} if isinstance(follow_symbols, Mapping) else {}
            starts = {ticker: [day] + ([second[ticker]] if second.get(ticker, pd.NaT) is not pd.NaT else []) for ticker, day in last_rows.items()}
            # A month of later reports, where they exist: they tell who a ticker was, no value of theirs is used.
            history = trace_finra_symbols(client, tickers, first_report, sessions[-1] + pd.Timedelta(days=40), last_dates=starts,
                                          former_symbols=former_symbols)
    asked_for = {"symbols": tickers} if history is None else {"symbol_history": history}
    if short_volume is None:
        short_volume = client.short_volume_panel(sessions[0], sessions[-1], **asked_for)
    if short_interest is None:
        short_interest = client.short_interest_panel(first_report, sessions[-1], **asked_for)

    out = pd.DataFrame(index=target)
    position = sessions.get_indexer(row_dates)

    # ---- daily file: the file of session i - lag on the row of session i
    file_dates, file_codes = _frame_codes(short_volume, "short_volume", ("short_volume", "short_total_volume"), "daily")
    source = pd.MultiIndex.from_arrays([file_dates, file_codes])
    keep = ~source.duplicated(keep="last")
    source = source[keep]
    code_of = {ticker: ticker_to_finra_symbol(ticker, "daily") for ticker in tickers}
    shifted = position - int(short_volume_lag)
    known = shifted >= 0
    asked_dates = sessions[np.where(known, shifted, 0)]
    asked = pd.MultiIndex.from_arrays([asked_dates, row_tickers.map(code_of).to_numpy(dtype=object)])
    at = source.get_indexer(asked)
    found = known & (at >= 0)
    for column in ("short_volume", "short_total_volume"):
        values = short_volume[column].to_numpy(dtype="float64")[keep]
        out[column] = np.where(found, values[np.where(found, at, 0)], np.nan) if len(values) else np.nan

    # ---- short interest: the latest report available on the row's date that lists the ticker
    report_dates, report_codes = _frame_codes(short_interest, "short_interest", ("short_interest",), "short_interest")
    code_of = {ticker: ticker_to_finra_symbol(ticker, "short_interest") for ticker in tickers}
    columns = pd.Index(list(dict.fromkeys(code_of.values())))
    settlements = report_dates.unique().sort_values()
    interest = np.full(len(target), np.nan)
    cover = np.full(len(target), np.nan)
    settled = np.full(len(target), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    if len(settlements):
        available = short_interest_available_date(settlements, lag_business_days, holidays=holidays, wait_for_file=wait_for_file)
        if not available.is_monotonic_increasing:
            raise DataSourceError("Short interest availability dates are not increasing with the settlement dates.")
        n_reports = len(settlements)
        value = np.full((n_reports, len(columns)), np.nan)
        days = np.full((n_reports, len(columns)), np.nan)
        row_of, col_of = settlements.get_indexer(report_dates), columns.get_indexer(report_codes)
        inside = (col_of >= 0) & np.isfinite(short_interest["short_interest"].to_numpy(dtype="float64"))
        value[row_of[inside], col_of[inside]] = short_interest["short_interest"].to_numpy(dtype="float64")[inside]
        if "days_to_cover" in short_interest.columns:
            days[row_of[inside], col_of[inside]] = short_interest["days_to_cover"].to_numpy(dtype="float64")[inside]
        # the last report, up to each one, that lists the ticker
        listed = np.where(np.isfinite(value), np.arange(n_reports)[:, None], -1)
        last_listed = np.maximum.accumulate(listed, axis=0)
        report = np.searchsorted(available.to_numpy(), row_dates.to_numpy(), side="right") - 1   # latest report known on each row
        ticker_col = columns.get_indexer(row_tickers.map(code_of))
        has_report = report >= 0
        source_row = np.where(has_report, last_listed[np.where(has_report, report, 0), ticker_col], -1)
        ok = source_row >= 0
        safe = np.where(ok, source_row, 0)
        settled_all = settlements.to_numpy()[safe]
        age = (row_dates.to_numpy() - settled_all) / np.timedelta64(1, "D")
        ok &= age <= float(max_stale_days)
        interest = np.where(ok, value[safe, ticker_col], np.nan)
        cover = np.where(ok, days[safe, ticker_col], np.nan)
        settled = np.where(ok, settled_all.astype("datetime64[ns]"), np.datetime64("NaT", "ns"))
    out["short_interest"] = interest
    out["short_interest_settlement"] = settled
    out["short_days_to_cover"] = cover
    out.attrs["finra"] = {
        "lag_business_days": int(lag_business_days), "wait_for_file": bool(wait_for_file),
        "max_stale_days": int(max_stale_days), "short_volume_lag": int(short_volume_lag),
        "follow_symbols": history is not None,
    }
    if history is not None:
        out.attrs["symbol_history"] = history.to_dict("list")       # plain lists: attrs with a table break pd.concat
    out = out[list(FINRA_SHORT_PANEL_COLUMNS)]
    if isinstance(given, pd.MultiIndex):
        # Rows are matched by calendar date and ticker text; the caller's own index goes back on, so
        # that `panel.join(result)` finds every row also when its dates carry a time zone or a time of day.
        out.index = given
    return out
