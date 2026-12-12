"""
Massive (formerly Polygon.io): recent daily bars for every US stock, delisted ones included.

A delisted ticker keeps its history at Massive and stays reachable by the
symbol it traded under. A free "Stocks Basic" key is enough; set it in the
``MASSIVE_API_KEY`` environment variable.

Know its limits (measured on 12 December 2026 with a free key):

* **Two years of prices.** The free plan serves daily bars for the last two
  years only. A request that starts earlier is cut to that window, and one
  that lies entirely before it is refused. Longer history is paid.
* **Five requests a minute.** The client paces itself. One ticker costs one
  request, plus two per call for splits and dividends.
* **A ticker is whoever traded under it that day.** ``ANSS`` is Ansys until
  July 2025 and an unrelated fund from November 2026. Pass the universe so
  that only the company you asked for is kept.
* **No dividend-adjusted prices.** Bars come as traded (or adjusted for
  splits only). ``adj_close`` is computed here from the dividend records.
* **Licence:** the free plan is for personal, non-professional use. Keep the
  data in the local cache and do not commit it to a public repository.

What it adds to Tiingo: stocks whose ticker has since been reused (within the
two years), a second opinion on a price, the list of delisted tickers with
their last trading day, and one request that returns the whole market for a
day (:meth:`MassiveClient.grouped_daily`), which lets you keep your own
complete, delisting-proof history from now on.
"""
from __future__ import annotations

import datetime as _dt
import os
import urllib.parse
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from factorlab.data.sources._http import DataNotFoundError, DataQuotaError, DataSourceError, HttpClient
from factorlab.data.sources._meta import SharedList
from factorlab.data.sources._prices import (
    clean_symbols,
    is_cik_id,
    keep_needed_security,
    need_windows,
    raw_bars_to_panel,
    set_split_events,
)
from factorlab.data.sources.yahoo import PRICE_COLUMNS, _empty_panel
from factorlab.data.universe.point_in_time import PointInTimeUniverse, _ns_index, _ts
from factorlab.data.universe.survivorship import audit_survivorship

__all__ = [
    "MASSIVE_API_KEY_ENV",
    "MASSIVE_API_URL",
    "MassiveClient",
    "massive_symbol",
    "parse_massive_bars",
    "fetch_massive_prices",
]

MASSIVE_API_KEY_ENV = "MASSIVE_API_KEY"
#: Keys issued under the old brand keep working, and so does the old variable name.
_LEGACY_KEY_ENV = "POLYGON_API_KEY"
MASSIVE_API_URL = "https://api.massive.com"

_BAR_FIELDS = {"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
_MAX_PAGES = 200


def massive_symbol(ticker: str) -> str:
    """Share classes are written with a dot at Massive: ``BRK-B`` (Yahoo, Tiingo, the SEC) is ``BRK.B``."""
    return str(ticker).strip().upper().replace("-", ".")


def _bar_dates(stamps: Any) -> pd.DatetimeIndex:
    """
    Trading date of each bar from its millisecond timestamp.

    Massive stamps a daily bar with midnight in New York, or since December
    2026 with 9 pm the evening before. Both fall on the trading date in UTC,
    and so does the 4 pm close used by the whole-market endpoint.
    """
    return _ns_index(pd.to_datetime(np.asarray(stamps, dtype="int64"), unit="ms", utc=True))


def parse_massive_bars(results: Optional[Sequence[Mapping[str, Any]]]) -> pd.DataFrame:
    """Daily bars of one ticker (the ``results`` of an aggregates response) as a frame indexed by date."""
    columns = list(_BAR_FIELDS.values())
    if not results:
        return pd.DataFrame(columns=columns, index=pd.DatetimeIndex([], name="date"), dtype=float)
    table = pd.DataFrame(list(results))
    if "t" not in table.columns or "c" not in table.columns:
        raise DataSourceError("Massive's bars have no 't' (time) or 'c' (close) field; unexpected layout.")
    frame = pd.DataFrame(
        {new: pd.to_numeric(table[old], errors="coerce").to_numpy(dtype=float) for old, new in _BAR_FIELDS.items() if old in table.columns},
        index=_bar_dates(table["t"].to_numpy()),
    )
    frame.index.name = "date"
    return frame[~frame.index.duplicated(keep="last")].sort_index().reindex(columns=columns)


class MassiveClient:
    """
    Reader for Massive's stock endpoints.

    Parameters
    ----------
    api_key : str, optional
        Defaults to the ``MASSIVE_API_KEY`` environment variable (then
        ``POLYGON_API_KEY``). It is sent in a request header, never in a URL,
        so it does not reach the cache or an error message.
    cache_dir : str, Path, False or None
        Response cache location (``None``: ``~/.cache/factorlab``).
    calls_per_minute : int, optional
        Request allowance; 5 on the free plan. ``None`` removes the pacing
        (paid plans are not limited).
    history_years : float, optional
        Years of price history the plan serves; 2 on the free plan. Windows
        that end before it are not requested. ``None`` for plans with full
        history.
    max_age_days : float
        Days a cached response that can still change is reused. Bars of a
        window that ended more than a week ago are kept for good.
    http : HttpClient, optional
        Pre-configured transport (tests inject one that reads fixtures).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        cache_dir: Union[str, Path, bool, None] = None,
        calls_per_minute: Optional[int] = 5,
        history_years: Optional[float] = 2.0,
        max_age_days: float = 1.0,
        http: Optional[HttpClient] = None,
    ):
        self.api_key = api_key if api_key is not None else (
            os.environ.get(MASSIVE_API_KEY_ENV) or os.environ.get(_LEGACY_KEY_ENV)
        )
        limit = (int(calls_per_minute), 61.0) if calls_per_minute else None  # 61 s: a margin on the minute
        # A refused request (HTTP 429) is tried again after 15, 30 and 60 seconds: the allowance is per minute.
        self.http = http or HttpClient(user_agent="python-factorlab", cache_dir=cache_dir, rate_limit=limit,
                                       max_retries=4, backoff=15.0)
        self.history_years = None if history_years is None else float(history_years)
        self.max_age = float(max_age_days) * 86400.0

    # ------------------------------------------------------------- transport
    @property
    def first_date(self) -> Optional[pd.Timestamp]:
        """Earliest bar date the plan serves today (``None`` when the plan has full history)."""
        if self.history_years is None:
            return None
        return pd.Timestamp(_dt.date.today()) - pd.DateOffset(days=int(round(self.history_years * 365.25)))

    def _headers(self) -> Dict[str, str]:
        if not self.api_key:
            raise DataSourceError(
                f"Massive needs an API key (a free account gives one). Set the {MASSIVE_API_KEY_ENV} environment "
                "variable or pass api_key=."
            )
        return {"Authorization": f"Bearer {self.api_key}"}

    def _get(self, url: str, max_age: Optional[float], refresh: bool = False) -> Dict[str, Any]:
        try:
            payload = self.http.get_json(url, headers=self._headers(), max_age=max_age, refresh=refresh)
        except DataNotFoundError:
            raise
        except DataSourceError as exc:
            if exc.status == 429:
                raise DataQuotaError(
                    "Massive's allowance is used up (HTTP 429); the free plan allows 5 requests a minute."
                ) from exc
            if exc.status == 401:
                raise DataSourceError(
                    f"Massive rejected the API key (HTTP 401). Check the {MASSIVE_API_KEY_ENV} variable."
                ) from exc
            if exc.status == 403:
                raise _with_plan_status(DataSourceError(
                    "Massive refused the request (HTTP 403): the key's plan does not include this data or this "
                    "date range. The free plan serves the last two years of daily prices."
                )) from exc
            raise
        if not isinstance(payload, dict):
            raise DataSourceError("Massive returned something that is not a JSON object.")
        return payload

    def _url(self, path: str, query: Optional[Mapping[str, Any]] = None) -> str:
        url = f"{MASSIVE_API_URL}{path}"
        if query:
            url += "?" + urllib.parse.urlencode({k: v for k, v in query.items() if v is not None})
        return url

    def _pages(self, url: str, max_age: Optional[float], refresh: bool = False,
               max_pages: Optional[int] = None) -> List[Dict[str, Any]]:
        """All ``results`` of a paged list endpoint, following ``next_url``."""
        rows: List[Dict[str, Any]] = []
        for _ in range(max_pages or _MAX_PAGES):
            payload = self._get(url, max_age=max_age, refresh=refresh)
            rows.extend(payload.get("results") or [])
            url = payload.get("next_url") or ""
            if not url:
                break
            if not url.startswith(MASSIVE_API_URL):
                raise DataSourceError("Massive's next page points to another host; refusing to follow it.")
        return rows

    # -------------------------------------------------------------- reference
    def tickers(
        self,
        active: Optional[bool] = True,
        market: Optional[str] = "stocks",
        asset_type: Optional[str] = None,
        date: Optional[Any] = None,
        ticker: Optional[str] = None,
        max_pages: Optional[int] = None,
        refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Massive's ticker reference: one row per ticker with name, exchange, type, CIK and FIGI.

        Parameters
        ----------
        active : bool, optional
            ``True`` (default): tickers trading now, or on ``date``.
            ``False``: delisted tickers, with ``delisted`` their last trading
            day. The list of delisted tickers reaches back further than the
            two years of prices.
        market : str
            ``"stocks"`` (exchange-listed) or ``"otc"``.
        asset_type : str, optional
            Massive's type code, e.g. ``"CS"`` for common stock, ``"ETF"``.
        date : date-like, optional
            Tickers as of this day instead of today.
        ticker : str, optional
            One ticker only.
        max_pages : int, optional
            Stop after this many pages of 1,000 tickers. Each page is a
            request, and the full list of delisted common stocks runs to
            dozens of pages.
        """
        query = {
            "active": None if active is None else str(bool(active)).lower(),
            "market": market,
            "type": asset_type,
            "date": _ts(date).strftime("%Y-%m-%d") if date is not None else None,
            "ticker": massive_symbol(ticker) if ticker else None,
            "limit": 1000,
            "sort": "ticker",
            "order": "asc",
        }
        rows = self._pages(self._url("/v3/reference/tickers", query), max_age=self.max_age, refresh=refresh,
                           max_pages=max_pages)
        table = pd.DataFrame(rows)
        if table.empty:
            return pd.DataFrame(columns=["ticker", "name", "market", "primary_exchange", "type", "active", "cik",
                                         "composite_figi", "delisted"])
        table["delisted"] = (
            pd.to_datetime(table["delisted_utc"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
            if "delisted_utc" in table.columns else pd.NaT
        )
        return table.drop(columns=[c for c in ("delisted_utc",) if c in table.columns])

    def splits(self, tickers: Optional[Iterable[str]] = None, start: Any = None, end: Any = None,
               refresh: bool = False) -> pd.DataFrame:
        """
        Share splits as a ``date``, ``ticker``, ``ratio`` table (``ratio`` 4.0 for a 4-for-1 split).

        ``tickers`` are named as in your universe (``BRK-B``); ``None`` returns every split in the window.
        """
        rows = self._corporate_actions("/stocks/v1/splits", "execution_date", tickers, start, end, refresh)
        table = pd.DataFrame(rows, columns=["ticker", "execution_date", "split_from", "split_to"]) if rows else pd.DataFrame(
            columns=["ticker", "execution_date", "split_from", "split_to"])
        ratio = pd.to_numeric(table["split_to"], errors="coerce") / pd.to_numeric(table["split_from"], errors="coerce")
        out = pd.DataFrame({
            "date": pd.to_datetime(table["execution_date"], errors="coerce").dt.as_unit("ns") if len(table) else pd.Series(dtype="datetime64[ns]"),
            "ticker": table["ticker"].astype(str),
            "ratio": ratio.astype(float),
        })
        out = out[out["date"].notna() & np.isfinite(out["ratio"]) & (out["ratio"] > 0.0)]
        return out.drop_duplicates(["date", "ticker"]).sort_values(["ticker", "date"]).reset_index(drop=True)

    def dividends(self, tickers: Optional[Iterable[str]] = None, start: Any = None, end: Any = None,
                  refresh: bool = False) -> pd.DataFrame:
        """
        Cash dividends in US dollars as a ``date`` (ex-date), ``ticker``, ``amount`` table.

        ``amount`` is per share as paid, not restated for later splits.
        Several payments going ex on one day are added up.
        """
        rows = self._corporate_actions("/stocks/v1/dividends", "ex_dividend_date", tickers, start, end, refresh)
        columns = ["ticker", "ex_dividend_date", "cash_amount", "currency"]
        table = pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)
        currency = table["currency"].fillna("USD").astype(str).str.upper()
        out = pd.DataFrame({
            "date": pd.to_datetime(table["ex_dividend_date"], errors="coerce").dt.as_unit("ns") if len(table) else pd.Series(dtype="datetime64[ns]"),
            "ticker": table["ticker"].astype(str),
            "amount": pd.to_numeric(table["cash_amount"], errors="coerce").astype(float),
        })
        out = out[out["date"].notna() & (out["amount"] > 0.0) & currency.isin(["USD", ""])]
        return out.groupby(["ticker", "date"], as_index=False)["amount"].sum()[["date", "ticker", "amount"]]

    def _corporate_actions(self, path: str, date_field: str, tickers: Optional[Iterable[str]], start: Any, end: Any,
                           refresh: bool) -> List[Dict[str, Any]]:
        symbols = sorted({massive_symbol(t) for t in tickers}) if tickers is not None else [None]
        if tickers is not None and not symbols:
            return []
        rows: List[Dict[str, Any]] = []
        # Tickers go into the query string, so they are sent in groups that keep the URL short.
        groups = [symbols[k:k + 100] for k in range(0, len(symbols), 100)] if tickers is not None else [None]
        for group in groups:
            query = {
                "ticker.any_of": ",".join(group) if group else None,
                f"{date_field}.gte": _ts(start).strftime("%Y-%m-%d") if start is not None else None,
                f"{date_field}.lte": _ts(end).strftime("%Y-%m-%d") if end is not None else None,
                "limit": 5000,
            }
            found = self._pages(self._url(path, query), max_age=self.max_age, refresh=refresh)
            for row in found:
                row = dict(row)
                row["ticker"] = str(row.get("ticker", "")).replace(".", "-")
                rows.append(row)
        return rows

    # ----------------------------------------------------------------- prices
    def daily_bars(self, ticker: str, start: Any, end: Optional[Any] = None, adjusted: bool = False,
                   refresh: bool = False) -> pd.DataFrame:
        """
        Daily bars of one ticker: ``open``, ``high``, ``low``, ``close``, ``volume``.

        Parameters
        ----------
        adjusted : bool
            ``False`` (default) returns the bars as traded; ``True`` restates
            them for splits (never for dividends).

        Bars before the plan's history are missing without notice; a window
        that lies entirely before it gives an empty frame.
        """
        first = _ts(start)
        last = _ts(end) if end is not None else pd.Timestamp(_dt.date.today())
        floor = self.first_date
        if floor is not None and last < floor:
            return parse_massive_bars(None)
        path = (f"/v2/aggs/ticker/{urllib.parse.quote(massive_symbol(ticker))}/range/1/day/"
                f"{first.strftime('%Y-%m-%d')}/{last.strftime('%Y-%m-%d')}")
        url = self._url(path, {"adjusted": str(bool(adjusted)).lower(), "sort": "asc", "limit": 50000})
        settled = last < pd.Timestamp(_dt.date.today()) - pd.Timedelta(days=7)
        try:
            rows = self._pages(url, max_age=None if settled else self.max_age, refresh=refresh)
        except DataNotFoundError:
            rows = []
        except DataSourceError as exc:
            if getattr(exc, "outside_plan", False):
                return parse_massive_bars(None)
            raise
        return parse_massive_bars(rows)

    def grouped_daily(self, date: Any, adjusted: bool = False, include_otc: bool = False,
                      refresh: bool = False) -> pd.DataFrame:
        """
        Every US stock that traded on one day, in a single request.

        Returns a frame indexed by ticker (``BRK-B`` style) with ``open``,
        ``high``, ``low``, ``close``, ``volume``, ``vwap`` and ``trades``;
        empty on a day without trading. A finished day is cached for good, so
        calling this once per trading day builds a price history that keeps
        every stock, whatever happens to it later. On the free plan the day
        must lie within the last two years.
        """
        day = _ts(date)
        url = self._url(f"/v2/aggs/grouped/locale/us/market/stocks/{day.strftime('%Y-%m-%d')}",
                        {"adjusted": str(bool(adjusted)).lower(), "include_otc": str(bool(include_otc)).lower()})
        settled = day < pd.Timestamp(_dt.date.today()) - pd.Timedelta(days=2)
        payload = self._get(url, max_age=None if settled else self.max_age, refresh=refresh)
        rows = payload.get("results") or []
        columns = ["open", "high", "low", "close", "volume", "vwap", "trades"]
        if not rows:
            return pd.DataFrame(columns=columns, index=pd.Index([], name="ticker"), dtype=float)
        table = pd.DataFrame(rows)
        names = {"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "vw": "vwap", "n": "trades"}
        frame = pd.DataFrame(
            {new: pd.to_numeric(table[old], errors="coerce").to_numpy(dtype=float) for old, new in names.items() if old in table.columns},
            index=pd.Index(table["T"].astype(str).str.replace(".", "-", regex=False), name="ticker"),
        )
        return frame[~frame.index.duplicated(keep="last")].reindex(columns=columns)

    def fetch_prices(
        self,
        tickers: Iterable[str],
        start: Any,
        end: Optional[Any] = None,
        universe: Optional[PointInTimeUniverse] = None,
        on_bias: str = "warn",
        max_gap_days: int = 45,
        refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Daily prices from Massive as a ``(date, ticker)`` panel, delisted stocks included.

        Parameters
        ----------
        tickers : iterable of str
            Symbols wanted, as named in your universe (``BRK-B``).
        start, end : date-like
            First and last date wanted (``end`` inclusive, default today).
            On the free plan only the last two years are served, and tickers
            needed only before that are not requested.
        universe : PointInTimeUniverse, optional
            Membership history. It narrows each ticker to the dates it was a
            member, so that a later holder of a reused ticker is dropped, and
            the result is audited against it.
        on_bias : {"warn", "raise", "ignore"}
            Reaction to the survivorship audit.
        max_gap_days : int
            A pause in a ticker's prices longer than this many calendar days
            is read as a change of holder.

        Returns
        -------
        pd.DataFrame
            Columns :data:`factorlab.data.sources.yahoo.PRICE_COLUMNS`, on the
            same conventions as :func:`fetch_yfinance_prices`; ``adj_close``
            is computed from Massive's dividend records. ``attrs`` holds
            ``missing_tickers``, ``outside_history`` (needed only before the
            plan's history), ``recycled_tickers`` (only a later holder of the
            ticker has prices), ``split_events`` and the ``survivorship``
            report. With a fixed ``end`` in the past the bars are cached for
            good; with ``end`` today they are downloaded again each day.
        """
        symbols = [s for s in clean_symbols(tickers) if not is_cik_id(s)]
        if not symbols:
            raise ValueError("tickers is empty.")
        first = _ts(start)
        last = _ts(end) if end is not None else pd.Timestamp(_dt.date.today())
        if first > last:
            raise ValueError("start must not be after end.")
        windows = need_windows(symbols, first, last, universe)
        floor = self.first_date
        outside = [s for s in symbols if floor is not None and windows[s][1] < floor]
        wanted = [s for s in symbols if s not in set(outside)]

        bars: Dict[str, pd.DataFrame] = {}
        for symbol in wanted:
            frame = self.daily_bars(symbol, first, last, adjusted=False, refresh=refresh)
            if len(frame):
                bars[symbol] = frame
        if bars:
            # Corporate actions from the first bar on. Their dates are the days the bars are restated from.
            since = min(frame.index[0] for frame in bars.values())
            splits = self.splits(bars, since, last, refresh=refresh)
            dividends = self.dividends(bars, since, last, refresh=refresh)
            for symbol, frame in bars.items():
                frame["split_ratio"] = _on_dates(splits, symbol, "ratio", frame.index, fill=1.0)
                frame["dividend"] = _on_dates(dividends, symbol, "amount", frame.index, fill=0.0)

        panel = raw_bars_to_panel(bars)
        panel, wrong_security = keep_needed_security(panel, windows, max_gap_days=max_gap_days)
        panel = panel.reindex(columns=PRICE_COLUMNS) if len(panel) else _empty_panel()
        found = set(panel.index.get_level_values(1))
        set_split_events(panel)
        panel.attrs["source"] = "massive"
        panel.attrs["missing_tickers"] = SharedList(s for s in symbols if s not in found)
        panel.attrs["outside_history"] = SharedList(outside)
        panel.attrs["recycled_tickers"] = SharedList(sorted(set(wrong_security) - found))
        if panel.empty:
            if on_bias != "ignore":
                warnings.warn(
                    "Massive has no prices for any requested ticker in this window"
                    + (f" (its history starts on {floor.date()})." if floor is not None else "."),
                    UserWarning,
                    stacklevel=2,
                )
            return panel
        panel.attrs["survivorship"] = audit_survivorship(panel, universe, on_bias=on_bias)
        return panel


def _with_plan_status(error: DataSourceError) -> DataSourceError:
    error.status = 403
    error.outside_plan = True  # type: ignore[attr-defined]
    return error


def _on_dates(events: pd.DataFrame, ticker: str, column: str, index: pd.DatetimeIndex, fill: float) -> np.ndarray:
    """Values of one ticker's events placed on the bar dates (an event on a day without a bar moves to the next bar)."""
    out = np.full(len(index), fill, dtype=float)
    rows = events[events["ticker"] == ticker]
    if rows.empty or not len(index):
        return out
    positions = index.searchsorted(rows["date"].to_numpy(), side="left")
    for position, value in zip(positions, rows[column].to_numpy(dtype=float)):
        if position >= len(index):
            continue  # after the last bar: nothing left to restate
        out[position] = out[position] * value if fill == 1.0 else out[position] + value
    return out


def fetch_massive_prices(
    tickers: Iterable[str],
    start: Any,
    end: Optional[Any] = None,
    universe: Optional[PointInTimeUniverse] = None,
    on_bias: str = "warn",
    client: Optional[MassiveClient] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Daily prices from Massive, delisted stocks included: :meth:`MassiveClient.fetch_prices` with a default client.

    The API key is read from the ``MASSIVE_API_KEY`` environment variable.
    """
    return (client or MassiveClient()).fetch_prices(tickers, start, end, universe=universe, on_bias=on_bias, **kwargs)
