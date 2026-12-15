"""
Tiingo end-of-day prices, including stocks that no longer trade.

Tiingo keeps the history of a delisted stock (Twitter to its last day in
October 2022, Silicon Valley Bank through its collapse and onto the OTC
market), which Yahoo Finance drops. A free account is enough; set the key in
the ``TIINGO_API_KEY`` environment variable.

Know its limits (measured on 12 December 2026 with a free key):

* **A reused ticker hides the old company.** Tiingo answers by ticker, and
  when a symbol has passed to another company it serves only the latest
  holder. ``MON`` returns a 2021 blank-cheque company, not Monsanto. Such
  tickers are reported in ``attrs["recycled_tickers"]`` and left without
  prices rather than filled with the wrong company.
* **Coverage thins out before about 2010.** Lehman Brothers, Bear Stearns
  and Enron have no prices.
* **A bankrupt company often continues under a new ticker** with a ``Q``
  added (``SIVB`` became ``SIVBQ``). Tiingo files the whole history under the
  new symbol. :meth:`TiingoClient.availability` finds these when the old
  symbol is unknown; other renames need ``aliases={"FRC": "FRCB"}``.
* **Free allowance:** 50 requests an hour (counted by the clock hour), 1,000
  a day and 500 different symbols a month. One request fetches the full
  history of one ticker and is cached, for good once the ticker has stopped
  trading, so a ticker costs one request ever. When the allowance runs out
  the tickers not yet fetched are listed in ``attrs["not_fetched"]``; running
  again later continues from the cache.
* **Some histories are short.** A few delisted stocks start in January 2016
  whatever their age (Linear Technology, Harman). The survivorship audit's
  per-date coverage shows such holes.
* **Licence:** Tiingo's data is for your own internal use. Keep it in the
  local cache and do not commit it to a public repository.

The list of tickers Tiingo supports is a public file (no key, no allowance),
so what can be served is worked out before any request is spent.
"""
from __future__ import annotations

import datetime as _dt
import io
import json
import os
import time
import urllib.parse
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union

import pandas as pd

from factorlab.data.sources._http import DataNotFoundError, DataQuotaError, DataSourceError, HttpClient
from factorlab.data.sources._meta import SharedDict, SharedList
from factorlab.data.sources._prices import (
    clean_symbols,
    drop_untraded_tail,
    is_cik_id,
    keep_needed_security,
    names_agree,
    need_windows,
    raw_bars_to_panel,
    set_split_events,
    unbroken_until,
)
from factorlab.data.sources.yahoo import PRICE_COLUMNS, _empty_panel
from factorlab.data.universe.point_in_time import PointInTimeUniverse, _ns_index, _ts
from factorlab.data.universe.survivorship import audit_survivorship

__all__ = [
    "TIINGO_API_KEY_ENV",
    "TIINGO_API_URL",
    "TIINGO_TICKER_LIST_URL",
    "TiingoClient",
    "parse_tiingo_prices",
    "parse_tiingo_ticker_list",
    "fetch_tiingo_prices",
]

TIINGO_API_KEY_ENV = "TIINGO_API_KEY"
TIINGO_API_URL = "https://api.tiingo.com"
#: Every ticker Tiingo has end-of-day prices for, with first and last price date. Public, refreshed daily.
TIINGO_TICKER_LIST_URL = "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"

_PRICE_FIELDS = {"open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume",
                 "adjClose": "adj_close", "divCash": "dividend", "splitFactor": "split_ratio"}
_LIST_COLUMNS = ["ticker", "exchange", "asset_type", "currency", "start", "end"]
# Exchange labels Tiingo gives to listings on the main US exchanges. A "Q" bankruptcy ticker trades elsewhere.
_MAIN_EXCHANGES = frozenset({"NYSE", "NASDAQ", "NYSE ARCA", "NYSE MKT", "NYSE NAT", "AMEX", "BATS"})
_QUOTA_WORDS = ("request allocation", "run over", "symbol requests", "rate limit")
#: Seconds the description of a ticker that still trades is reused (30 days).
_DESCRIPTION_MAX_AGE = 30 * 86400.0


def parse_tiingo_ticker_list(payload: bytes) -> pd.DataFrame:
    """
    Parse Tiingo's ``supported_tickers`` file (the ZIP, or the CSV inside it).

    Returns one row per listing with columns ``ticker``, ``exchange``,
    ``asset_type``, ``currency``, ``start`` and ``end`` (first and last price
    date). A ticker that has been used by several securities has several rows.
    """
    data = payload
    if payload[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
            if not names:
                raise DataSourceError("Tiingo's ticker list archive holds no CSV file.")
            data = archive.read(names[0])
    table = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    expected = ["ticker", "exchange", "assetType", "priceCurrency", "startDate", "endDate"]
    if list(table.columns[:6]) != expected:
        raise DataSourceError(f"Unexpected layout of Tiingo's ticker list: columns {list(table.columns)}.")
    table = table[expected]
    table.columns = _LIST_COLUMNS
    table["ticker"] = table["ticker"].str.strip().str.upper()
    for column in ("start", "end"):
        table[column] = pd.to_datetime(table[column], errors="coerce").dt.as_unit("ns")
    table = table[table["ticker"] != ""]
    return table.sort_values(["ticker", "start"], kind="mergesort", na_position="first").reset_index(drop=True)


def parse_tiingo_prices(text: str) -> pd.DataFrame:
    """
    Parse a Tiingo daily-price response (CSV or JSON) into a raw daily frame.

    Columns: ``open``, ``high``, ``low``, ``close`` and ``volume`` as traded,
    ``adj_close`` (adjusted for splits and dividends), ``dividend`` (cash per
    share on the ex-date) and ``split_ratio`` (1.0 except on split days).
    """
    body = text.strip()
    columns = list(_PRICE_FIELDS.values())
    empty = pd.DataFrame(columns=columns, index=pd.DatetimeIndex([], name="date"), dtype=float)
    if not body or body == "[]":
        return empty
    if body[0] in "[{":
        try:
            rows = json.loads(body)
        except json.JSONDecodeError as exc:
            raise DataSourceError("Tiingo returned a price response that is not valid JSON.") from exc
        if isinstance(rows, dict):
            raise DataSourceError(f"Tiingo answered: {str(rows.get('detail', rows))[:300]}")
        table = pd.DataFrame(rows)
    else:
        if not body.lower().startswith("date"):
            raise DataSourceError(f"Tiingo answered: {body[:300]}")
        table = pd.read_csv(io.StringIO(body))
    if table.empty:
        return empty
    missing = [c for c in ("date", "close") if c not in table.columns]
    if missing:
        raise DataSourceError(f"Tiingo's price response has no {missing} column(s).")
    index = _ns_index(pd.to_datetime(table["date"], errors="coerce", utc=True))
    frame = pd.DataFrame(
        {new: pd.to_numeric(table[old], errors="coerce").to_numpy(dtype=float) for old, new in _PRICE_FIELDS.items() if old in table.columns},
        index=index,
    )
    frame.index.name = "date"
    frame = frame[frame.index.notna()]
    return frame[~frame.index.duplicated(keep="last")].sort_index().reindex(columns=columns)


class TiingoClient:
    """
    Reader for Tiingo's end-of-day prices.

    Parameters
    ----------
    api_key : str, optional
        Defaults to the ``TIINGO_API_KEY`` environment variable. It is sent in
        a request header, never in a URL, so it does not reach the cache or
        an error message. The ticker list needs no key.
    cache_dir : str, Path, False or None
        Response cache location (``None``: ``~/.cache/factorlab``).
    max_age_days : float
        Days a cached history of a ticker that still trades is reused. The
        history of a ticker that has stopped trading is kept for good.
    ticker_list_max_age_days : float
        Days the cached ticker list is reused.
    history_start : date-like
        First date requested. One request always fetches a ticker's history
        from here to its latest price, so that any later window is served
        from the cache.
    dead_after_days : int
        A ticker whose latest price is older than this is taken to have
        stopped trading.
    http : HttpClient, optional
        Pre-configured transport (tests inject one that reads fixtures).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        cache_dir: Union[str, Path, bool, None] = None,
        max_age_days: float = 1.0,
        ticker_list_max_age_days: float = 7.0,
        history_start: Any = "1962-01-01",
        dead_after_days: int = 30,
        http: Optional[HttpClient] = None,
    ):
        self.api_key = api_key if api_key is not None else os.environ.get(TIINGO_API_KEY_ENV)
        # Two attempts only: Tiingo's allowance is counted per hour, so waiting a few seconds does not help.
        self.http = http or HttpClient(user_agent="python-factorlab", cache_dir=cache_dir, min_interval=0.25,
                                       max_retries=2, backoff=2.0)
        self.max_age = float(max_age_days) * 86400.0
        self.ticker_list_max_age = float(ticker_list_max_age_days) * 86400.0
        self.history_start = _ts(history_start)
        self.dead_after_days = int(dead_after_days)
        self._tickers: Optional[pd.DataFrame] = None
        self._by_ticker: Optional[Dict[str, pd.DataFrame]] = None

    # ------------------------------------------------------------- transport
    def _headers(self) -> Dict[str, str]:
        if not self.api_key:
            raise DataSourceError(
                f"Tiingo needs an API key (a free account gives one). Set the {TIINGO_API_KEY_ENV} environment "
                "variable or pass api_key=."
            )
        return {"Authorization": f"Token {self.api_key}", "Content-Type": "application/json"}

    def _get_text(self, url: str, max_age: Optional[float], refresh: bool = False) -> str:
        try:
            return self.http.get_text(url, headers=self._headers(), max_age=max_age, refresh=refresh)
        except DataNotFoundError:
            raise
        except DataSourceError as exc:
            if exc.status == 429:
                raise DataQuotaError(
                    "Tiingo's allowance is used up (HTTP 429). A free key allows 50 requests an hour, 1,000 a day "
                    "and 500 different symbols a month."
                ) from exc
            if exc.status in (401, 403):
                raise DataSourceError(
                    f"Tiingo rejected the API key (HTTP {exc.status}). Check the {TIINGO_API_KEY_ENV} variable."
                ) from exc
            raise

    def _discard(self, url: str) -> None:
        path = self.http.cache_path(url)
        if path is not None and path.is_file():
            path.unlink()

    # ------------------------------------------------------------ ticker list
    def supported_tickers(self, refresh: bool = False) -> pd.DataFrame:
        """
        Every listing Tiingo has prices for: ``ticker``, ``exchange``, ``asset_type``, ``currency``, ``start``, ``end``.

        Read from a public file, so it costs none of the key's allowance. A
        ticker used by several securities over time has one row per security.
        The dates of a reused ticker are not always exact.
        """
        if self._tickers is None or refresh:
            payload = self.http.get(TIINGO_TICKER_LIST_URL, max_age=self.ticker_list_max_age, refresh=refresh)
            try:
                self._tickers = parse_tiingo_ticker_list(payload)
            except Exception:
                self._discard(TIINGO_TICKER_LIST_URL)
                raise
            self._by_ticker = None
        return self._tickers

    def listings(self, ticker: str) -> pd.DataFrame:
        """The rows of :meth:`supported_tickers` for one ticker, oldest first (empty when unknown)."""
        table = self.supported_tickers()
        if self._by_ticker is None:
            self._by_ticker = {key: rows for key, rows in table.groupby("ticker", sort=False)}
        rows = self._by_ticker.get(str(ticker).strip().upper())
        return rows if rows is not None else table.iloc[0:0]

    def availability(
        self,
        tickers: Iterable[str],
        start: Any = None,
        end: Any = None,
        universe: Optional[PointInTimeUniverse] = None,
        aliases: Optional[Mapping[str, str]] = None,
        bankruptcy_suffix: bool = True,
    ) -> pd.DataFrame:
        """
        What Tiingo can serve for each ticker, worked out from its public ticker list (no request spent).

        Parameters
        ----------
        tickers : iterable of str
        start, end : date-like, optional
            Window the prices are wanted for (default: any date).
        universe : PointInTimeUniverse, optional
            Narrows each ticker's window to the dates it was a member, which
            is what tells a dead company from a later holder of its ticker.
        aliases : mapping, optional
            ``{ticker in your universe: ticker at Tiingo}`` for renamed
            companies, e.g. ``{"FRC": "FRCB"}``.
        bankruptcy_suffix : bool
            When a ticker has nothing usable, look for the same ticker with a
            ``Q`` added, listed off the main exchanges and with prices in the
            window. That is how a bankrupt company is usually renamed, and
            Tiingo files its whole history under the new symbol. The match is
            by symbol only: check the names it reports.

        Returns
        -------
        pd.DataFrame
            Indexed by ticker, with columns

            ``status``
                ``"listed"`` (prices in the window), ``"alias"`` (served under
                ``request_as``), ``"recycled"`` (the ticker now belongs to a
                later security and Tiingo cannot serve the earlier one),
                ``"outside"`` (known, but no prices in the window) or
                ``"unknown"`` (not in Tiingo's list).
            ``request_as``
                Ticker to ask Tiingo for (empty unless listed or alias).
            ``listing_start``, ``listing_end``
                Price dates of the listing that would be served.
            ``need_start``, ``need_end``
                The window the prices are needed for.
        """
        symbols = clean_symbols(tickers)
        first = _ts(start) if start is not None else pd.Timestamp("1900-01-01")
        last = _ts(end) if end is not None else pd.Timestamp(_dt.date.today())
        windows = need_windows(symbols, first, last, universe)
        aliases = {str(k).strip(): str(v).strip().upper() for k, v in (aliases or {}).items()}
        records = []
        for symbol in symbols:
            need = windows[symbol]
            record = {"ticker": symbol, "status": "outside", "request_as": "", "listing_start": pd.NaT,
                      "listing_end": pd.NaT, "need_start": need[0], "need_end": need[1]}
            records.append(record)
            status, served = self._lookup(aliases.get(symbol, symbol), need)
            via = aliases.get(symbol)
            if status != "listed" and via is None and bankruptcy_suffix and not is_cik_id(symbol):
                q_status, q_served = self._lookup(symbol.upper() + "Q", need)
                if q_status == "listed" and q_served["asset_type"] == "Stock" and q_served["exchange"] not in _MAIN_EXCHANGES:
                    status, served, via = q_status, q_served, symbol.upper() + "Q"
            record["status"] = status if (status != "listed" or via is None) else "alias"
            if status == "listed":
                record["request_as"] = via or symbol.upper()
            if served is not None:
                record["listing_start"], record["listing_end"] = served["start"], served["end"]
        table = pd.DataFrame.from_records(records, columns=["ticker", "status", "request_as", "listing_start",
                                                            "listing_end", "need_start", "need_end"])
        return table.set_index("ticker")

    def _lookup(self, ticker: str, need: Any) -> Any:
        """Status of one Tiingo ticker for a window, and the listing the API would serve."""
        rows = self.listings(ticker)
        if rows.empty:
            return "unknown", None
        served = rows.iloc[-1]  # by ticker Tiingo serves the security that holds it now: the latest listing

        def overlaps(row: Any) -> bool:
            lo_ok = pd.isna(row["start"]) or row["start"] <= need[1]
            hi_ok = pd.isna(row["end"]) or row["end"] >= need[0]
            return bool(lo_ok and hi_ok)

        if overlaps(served):
            return "listed", served
        if any(overlaps(row) for _, row in rows.iloc[:-1].iterrows()):
            return "recycled", served
        return "outside", served

    # ----------------------------------------------------------------- prices
    def _metadata_url(self, ticker: str) -> str:
        return f"{TIINGO_API_URL}/tiingo/daily/{urllib.parse.quote(str(ticker).strip().upper())}"

    def _cached_metadata(self, ticker: str) -> Optional[Dict[str, Any]]:
        """The stored description of a ticker that had stopped trading when it was downloaded, else ``None``."""
        path = self.http.cache_path(self._metadata_url(ticker))
        if path is None or not path.is_file():
            return None
        try:
            record = dict(json.loads(path.read_text(encoding="utf-8", errors="replace")))
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
        last_utc = pd.to_datetime(record.get("endDate"), errors="coerce", utc=True)
        last = last_utc.tz_localize(None) if pd.notna(last_utc) else pd.NaT
        downloaded = pd.Timestamp(path.stat().st_mtime, unit="s")
        if "ticker" in record and pd.notna(last) and last < downloaded - pd.Timedelta(days=self.dead_after_days):
            return record
        return None

    def _has_description(self, ticker: str) -> bool:
        """True when :meth:`metadata` would answer from the cache, without a request."""
        if self._cached_metadata(ticker) is not None:
            return True
        path = self.http.cache_path(self._metadata_url(ticker))
        return path is not None and path.is_file() and time.time() - path.stat().st_mtime < _DESCRIPTION_MAX_AGE

    def metadata(self, ticker: str) -> Dict[str, Any]:
        """
        Name, exchange and price dates Tiingo reports for a ticker.

        One request. The answer is cached for 30 days, and for good once the
        ticker has stopped trading. The name is that of the security the
        price endpoint serves, which is how a reused ticker is recognised.
        """
        cached = self._cached_metadata(ticker)
        if cached is not None:
            return cached
        url = self._metadata_url(ticker)
        text = self._get_text(url, max_age=_DESCRIPTION_MAX_AGE)
        try:
            record = dict(json.loads(text))
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            self._discard(url)
            if any(word in text.lower() for word in _QUOTA_WORDS):
                raise DataQuotaError(f"Tiingo answered: {text.strip()[:300]}") from exc
            raise DataSourceError(f"Tiingo returned no usable description of {ticker!r}.") from exc
        if "ticker" not in record:
            self._discard(url)  # an error message, not a description
            detail = str(record.get("detail", record))[:300]
            if any(word in detail.lower() for word in _QUOTA_WORDS):
                raise DataQuotaError(f"Tiingo answered: {detail}")
            raise DataSourceError(f"Tiingo returned no usable description of {ticker!r}: {detail}")
        return record

    def _price_url(self, ticker: str) -> str:
        query = urllib.parse.urlencode({"startDate": self.history_start.strftime("%Y-%m-%d"), "format": "csv",
                                        "resampleFreq": "daily"})
        return f"{TIINGO_API_URL}/tiingo/daily/{urllib.parse.quote(str(ticker).strip().upper())}/prices?{query}"

    def is_cached(self, ticker: str) -> bool:
        """True when the ticker's history is in the cache, so that fetching it spends no request."""
        path = self.http.cache_path(self._price_url(ticker))
        return path is not None and path.is_file()

    def daily(self, ticker: str, start: Any = None, end: Any = None, refresh: bool = False) -> pd.DataFrame:
        """
        Daily bars of one ticker as traded, with dividends and split ratios.

        The whole history is fetched in one request and cached; ``start`` and
        ``end`` only cut the result. An unknown ticker gives an empty frame.
        Rows after the last day with a trade are cut: Tiingo goes on repeating
        the last price of some delisted stocks with a volume of zero, for a
        few days and sometimes for months.
        Columns: see :func:`parse_tiingo_prices`.
        """
        url = self._price_url(ticker)
        path = self.http.cache_path(url)
        frame: Optional[pd.DataFrame] = None
        if not refresh and path is not None and path.is_file():
            # The history of a ticker that had already stopped trading when it was downloaded cannot change.
            try:
                cached = drop_untraded_tail(parse_tiingo_prices(path.read_text(encoding="utf-8", errors="replace")))
            except DataSourceError:
                cached = None
            if cached is not None and len(cached):
                downloaded = pd.Timestamp(path.stat().st_mtime, unit="s")
                if cached.index[-1] < downloaded - pd.Timedelta(days=self.dead_after_days):
                    frame = cached
        if frame is None:
            try:
                text = self._get_text(url, max_age=self.max_age, refresh=refresh)
            except DataNotFoundError:
                text = ""
            try:
                frame = drop_untraded_tail(parse_tiingo_prices(text))
            except DataSourceError as exc:
                self._discard(url)  # never keep serving an error message from the cache
                if any(word in str(exc).lower() for word in _QUOTA_WORDS):
                    raise DataQuotaError(str(exc)) from exc
                raise
        if start is not None:
            frame = frame[frame.index >= _ts(start)]
        if end is not None:
            frame = frame[frame.index <= _ts(end)]
        return frame

    def _verify_names(
        self,
        frames: Mapping[str, pd.DataFrame],
        request_as: pd.Series,
        universe: Optional[PointInTimeUniverse],
        first: pd.Timestamp,
        trusted: set,
        max_gap_days: int,
        budget: Optional[int],
        on_quota: str,
    ) -> Tuple[Dict[str, Tuple[str, str]], List[str], int]:
        """
        Compare names for the tickers whose dates leave the company in doubt (see ``fetch_prices``).

        Returns the mismatches ``{ticker: (wanted, served)}``, the tickers
        that could not be checked because the allowance ran out, and the
        number of requests spent.
        """
        names = getattr(universe, "metadata", None)
        if names is None or "name" not in names.columns:
            return {}, [], 0
        wanted = names["name"].dropna().astype(str).to_dict()
        today = pd.Timestamp(_dt.date.today())
        member_until = need_windows(list(frames), min(first, today), today, universe)
        grace = pd.Timedelta(days=int(max_gap_days))
        doubtful = []
        for symbol, frame in frames.items():
            if frame is None or frame.empty or symbol in trusted or not wanted.get(symbol, "").strip():
                continue
            left = member_until[symbol][1]
            run_end = unbroken_until(frame.index, left, max_gap_days)
            goes_on = run_end is not None and run_end > left + grace
            guessed = str(request_as[symbol]) != symbol.upper()
            if goes_on or guessed:
                doubtful.append(symbol)

        mismatches: Dict[str, Tuple[str, str]] = {}
        unverified: List[str] = []
        spent = 0
        for position, symbol in enumerate(doubtful):
            ticker = str(request_as[symbol])
            if budget is not None and spent >= budget and not self._has_description(ticker):
                unverified.append(symbol)
                continue
            before = self.http.n_requests
            try:
                served = self.metadata(ticker).get("name")
            except DataNotFoundError:
                served = None
            except DataQuotaError as exc:
                if on_quota == "raise":
                    raise DataQuotaError(
                        f"{exc} The prices are fetched and cached; {len(doubtful) - position} company name(s) are "
                        "left to check. Run again once the allowance is back, or pass on_quota='warn'."
                    ) from exc
                unverified.extend(doubtful[position:])
                break
            spent += self.http.n_requests - before
            if not names_agree(wanted[symbol], served, ticker=symbol):
                mismatches[symbol] = (wanted[symbol], str(served))
        return mismatches, unverified, spent

    def fetch_prices(
        self,
        tickers: Iterable[str],
        start: Any,
        end: Optional[Any] = None,
        universe: Optional[PointInTimeUniverse] = None,
        on_bias: str = "warn",
        aliases: Optional[Mapping[str, str]] = None,
        bankruptcy_suffix: bool = True,
        on_quota: str = "raise",
        max_requests: Optional[int] = None,
        max_gap_days: int = 45,
        refresh: bool = False,
        verify_names: bool = True,
    ) -> pd.DataFrame:
        """
        Daily prices from Tiingo as a ``(date, ticker)`` panel, delisted stocks included.

        Parameters
        ----------
        tickers : iterable of str
            Symbols wanted, as named in your universe.
        start, end : date-like
            First and last date wanted (``end`` inclusive, default today).
        universe : PointInTimeUniverse, optional
            Membership history. It narrows each ticker to the dates it was a
            member, so that a later holder of a reused ticker is not mistaken
            for the company you asked for, and the result is audited against
            it.
        on_bias : {"warn", "raise", "ignore"}
            Reaction to the survivorship audit.
        aliases, bankruptcy_suffix
            See :meth:`availability`.
        on_quota : {"raise", "warn"}
            What to do when Tiingo's allowance runs out part-way. ``"warn"``
            returns the tickers fetched so far and lists the others in
            ``attrs["not_fetched"]``; either way everything fetched stays in
            the cache, so running again later continues where this run
            stopped.
        max_requests : int, optional
            Stop after this many network requests (cached tickers are free),
            to stay inside the hourly allowance on purpose.
        max_gap_days : int
            A pause in a ticker's prices longer than this many calendar days
            is read as a change of holder (see
            :func:`factorlab.data.sources._prices.keep_needed_security`).
        refresh : bool
            Download again even when cached.
        verify_names : bool
            Compare company names where the dates cannot tell whether Tiingo
            serves the company you asked for. Tiingo files a ticker under its
            latest holder, with that holder's whole history, so a company
            renamed into a dead company's ticker shows an unbroken series
            across the dead company's years. The check runs for a ticker whose
            prices go on, without a pause, for more than ``max_gap_days``
            after it left the universe, and for one found under a guessed
            bankruptcy symbol. It needs ``universe.metadata["name"]`` (the
            S&P 500 universe has it), costs one request per ticker checked
            (cached for good once the ticker is dead), and drops the ticker
            when :func:`factorlab.data.sources._prices.names_agree` says no.
            A ticker you list in ``aliases`` is taken at your word, also when
            mapped to itself (``{"X": "X"}``).

        Returns
        -------
        pd.DataFrame
            Columns :data:`factorlab.data.sources.yahoo.PRICE_COLUMNS`, on the
            same conventions as :func:`fetch_yfinance_prices`. ``attrs`` holds
            ``missing_tickers`` (requested, no prices), ``recycled_tickers``
            (ticker reused, old company not served), ``name_mismatches``
            (``{ticker: (name in the universe, name at Tiingo)}``, dropped by
            the name check), ``ticker_aliases`` (served under another
            symbol), ``not_fetched`` (allowance ran out), ``availability``
            counts, ``split_events`` and the ``survivorship`` report.
        """
        if on_quota not in ("raise", "warn"):
            raise ValueError("on_quota must be 'raise' or 'warn'.")
        symbols = clean_symbols(tickers)
        if not symbols:
            raise ValueError("tickers is empty.")
        first = _ts(start)
        last = _ts(end) if end is not None else pd.Timestamp(_dt.date.today())
        if first > last:
            raise ValueError("start must not be after end.")

        plan = self.availability(symbols, first, last, universe=universe, aliases=aliases,
                                 bankruptcy_suffix=bankruptcy_suffix)
        to_fetch = plan[plan["request_as"] != ""]
        frames: Dict[str, pd.DataFrame] = {}
        not_fetched: List[str] = []
        spent = 0  # price requests that went to the network; the public ticker list is not counted
        for position, (symbol, request_as) in enumerate(to_fetch["request_as"].items()):
            if max_requests is not None and spent >= max_requests and not self.is_cached(request_as):
                not_fetched.append(symbol)
                continue
            before = self.http.n_requests
            try:
                frames[symbol] = self.daily(request_as, refresh=refresh)
                spent += self.http.n_requests - before
            except DataQuotaError as exc:
                if on_quota == "raise":
                    rest = len(to_fetch) - position
                    raise DataQuotaError(
                        f"{exc} {len(frames)} ticker(s) are fetched and cached, {rest} are left. Run again once "
                        "the allowance is back to continue, or pass on_quota='warn' for a partial panel."
                    ) from exc
                not_fetched.extend(to_fetch.index[position:])
                break

        mismatches: Dict[str, Tuple[str, str]] = {}
        if verify_names and frames:
            mismatches, unverified, spent = self._verify_names(
                frames, to_fetch["request_as"], universe, first, {str(k).strip() for k in (aliases or {})}, max_gap_days,
                None if max_requests is None else max_requests - spent, on_quota,
            )
            for symbol in list(mismatches) + unverified:
                frames.pop(symbol, None)
            not_fetched.extend(unverified)

        from factorlab.data.sources.yahoo import split_event_table

        panel = raw_bars_to_panel(frames)
        full_splits = split_event_table(panel)
        dates = panel.index.get_level_values(0)
        panel = panel[(dates >= first) & (dates <= last)]
        windows = need_windows(symbols, first, last, universe)
        panel, wrong_security = keep_needed_security(panel, windows, max_gap_days=max_gap_days)
        panel = panel.reindex(columns=PRICE_COLUMNS) if len(panel) else _empty_panel()

        found = set(panel.index.get_level_values(1))
        recycled = sorted(set(plan.index[plan["status"] == "recycled"]) | (set(wrong_security) - found) | set(mismatches))
        alias_rows = plan[plan["status"] == "alias"]
        kept_splits = full_splits[full_splits["ticker"].isin(found)]
        panel.attrs["split_events"] = SharedList(
            (d.strftime("%Y-%m-%d"), t, float(r)) for d, t, r in kept_splits.itertuples(index=False, name=None)
        )
        panel.attrs["source"] = "tiingo"
        panel.attrs["missing_tickers"] = SharedList(s for s in symbols if s not in found)
        panel.attrs["recycled_tickers"] = SharedList(recycled)
        panel.attrs["name_mismatches"] = SharedDict(mismatches)
        panel.attrs["ticker_aliases"] = SharedDict(
            {symbol: request_as for symbol, request_as in alias_rows["request_as"].items() if symbol in found}
        )
        panel.attrs["not_fetched"] = SharedList(not_fetched)
        panel.attrs["availability"] = SharedDict(plan["status"].value_counts().to_dict())
        if not_fetched:
            warnings.warn(
                f"Tiingo: {len(not_fetched)} of {len(to_fetch)} ticker(s) were not fetched because the allowance "
                f"ran out or max_requests was reached ({', '.join(not_fetched[:10])}"
                f"{', ...' if len(not_fetched) > 10 else ''}). What was fetched is cached; run again later to continue.",
                UserWarning,
                stacklevel=2,
            )
        if mismatches:
            shown = "; ".join(f"{t}: wanted {a!r}, Tiingo has {b!r}" for t, (a, b) in list(mismatches.items())[:5])
            warnings.warn(
                f"Tiingo: {len(mismatches)} ticker(s) were dropped because the company Tiingo files under the "
                f"ticker is not the one in the universe ({shown}{'; ...' if len(mismatches) > 5 else ''}). The "
                "full list is in attrs['name_mismatches']. Where the names are one company after all, pass "
                "aliases={ticker: ticker}.",
                UserWarning,
                stacklevel=2,
            )
        if panel.empty:
            if on_bias != "ignore" and not not_fetched:
                warnings.warn("Tiingo has no prices for any requested ticker in this window.", UserWarning, stacklevel=2)
            return panel
        panel.attrs["survivorship"] = audit_survivorship(panel, universe, on_bias=on_bias)
        return panel


def fetch_tiingo_prices(
    tickers: Iterable[str],
    start: Any,
    end: Optional[Any] = None,
    universe: Optional[PointInTimeUniverse] = None,
    on_bias: str = "warn",
    client: Optional[TiingoClient] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Daily prices from Tiingo, delisted stocks included: :meth:`TiingoClient.fetch_prices` with a default client.

    The API key is read from the ``TIINGO_API_KEY`` environment variable.
    """
    return (client or TiingoClient()).fetch_prices(tickers, start, end, universe=universe, on_bias=on_bias, **kwargs)
