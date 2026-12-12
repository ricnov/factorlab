"""
Yahoo Finance prices (through ``yfinance``) in the library's ``(date, ticker)`` panel.

Read this before trusting a backtest built on it: **Yahoo only serves assets
that still trade.** A delisted company returns nothing. Every panel loaded
here is therefore audited with
:func:`factorlab.data.universe.survivorship.audit_survivorship`, and a
:class:`SurvivorshipBiasWarning` is raised whenever the result is survivor-only
(no membership history, or no departed member has prices). The audit is stored
in ``panel.attrs["survivorship"]``.

Price conventions of the returned panel:

``close``
    Split-adjusted, not dividend-adjusted (Yahoo's "Close").
``adj_close``
    Adjusted for splits and dividends: use it for returns.
``split_factor``
    Product of all split ratios after that date, as of the download.
    ``close * split_factor`` is the price that actually traded, which is what
    point-in-time market capitalisation needs.
"""
from __future__ import annotations

import datetime as _dt
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from factorlab.data.sources._http import DataSourceError, default_cache_dir
from factorlab.data.sources._meta import SharedList
from factorlab.data.universe.point_in_time import PointInTimeUniverse, _ns_index, _ts
from factorlab.data.universe.survivorship import audit_survivorship

__all__ = ["PRICE_COLUMNS", "yfinance_to_panel", "add_split_factor", "split_event_table", "fetch_yfinance_prices",
           "fetch_yfinance_names"]

_FIELD_NAMES = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
    "Dividends": "dividends",
    "Stock Splits": "splits",
}
#: Columns of a price panel, in order.
PRICE_COLUMNS: List[str] = ["open", "high", "low", "close", "adj_close", "volume", "dividends", "splits", "split_factor"]


def _empty_panel() -> pd.DataFrame:
    index = pd.MultiIndex.from_arrays([pd.DatetimeIndex([]), pd.Index([], dtype=object)], names=["date", "ticker"])
    return pd.DataFrame(index=index, columns=PRICE_COLUMNS, dtype=float)


def yfinance_to_panel(raw: Optional[pd.DataFrame], tickers: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """
    Reshape the wide frame returned by ``yfinance.download`` into a ``(date, ticker)`` panel.

    Handles both column layouts (``(field, ticker)`` and ``(ticker, field)``)
    and the flat single-ticker layout of older ``yfinance`` versions, for
    which ``tickers`` must name the one ticker. Rows without any OHLC value
    are dropped, so a ticker Yahoo knows nothing about simply does not appear.
    """
    if raw is None or raw.empty:
        return _empty_panel()
    data = raw.copy()
    data.index = _ns_index(data.index)
    data = data[~data.index.duplicated(keep="last")].sort_index()

    if not isinstance(data.columns, pd.MultiIndex):
        if tickers is None or len(tickers) != 1:
            raise ValueError("A flat (single-ticker) yfinance frame needs tickers=[that ticker].")
        data.columns = pd.MultiIndex.from_product([data.columns, [str(tickers[0])]])
    elif not set(data.columns.get_level_values(0)) & set(_FIELD_NAMES):
        data = data.swaplevel(axis=1)
    fields = [f for f in _FIELD_NAMES if f in set(data.columns.get_level_values(0))]
    if "Close" not in fields:
        raise DataSourceError("The yfinance frame has no 'Close' column; unexpected layout.")

    symbols = list(dict.fromkeys(str(t) for t in data.columns.get_level_values(1)))
    index = pd.MultiIndex.from_product([data.index, symbols], names=["date", "ticker"])
    columns = {}
    for name in fields:
        block = data[name]
        block.columns = [str(c) for c in block.columns]
        columns[_FIELD_NAMES[name]] = block.reindex(columns=symbols).to_numpy(dtype=float).ravel(order="C")
    panel = pd.DataFrame(columns, index=index)
    for name in ("adj_close",):
        if name not in panel:
            panel[name] = panel["close"]
    for name in ("dividends", "splits"):
        panel[name] = panel[name].fillna(0.0) if name in panel else 0.0
    ohlc = [c for c in ("open", "high", "low", "close") if c in panel]
    panel = panel.dropna(how="all", subset=ohlc)
    return panel.reindex(columns=[c for c in PRICE_COLUMNS if c in panel.columns])


def add_split_factor(panel: pd.DataFrame, splits_col: str = "splits") -> pd.DataFrame:
    """
    Add ``split_factor``: the product of all split ratios strictly after each date.

    Multiplying Yahoo's split-adjusted ``close`` by it recovers the price that
    traded that day. The factor is only right when the panel runs up to the
    download date, because Yahoo adjusts for every split up to "now".
    """
    out = panel.copy()
    if splits_col not in out.columns or out.empty:
        out["split_factor"] = 1.0
        return out
    ratio = out[splits_col].astype(float).where(out[splits_col] > 0.0, 1.0)
    log_ratio = np.log(ratio)
    by_ticker = log_ratio.groupby(level=1, sort=False)
    after = by_ticker.transform("sum") - by_ticker.cumsum()
    out["split_factor"] = np.exp(after)
    return out


def split_event_table(panel: pd.DataFrame, splits_col: str = "splits") -> pd.DataFrame:
    """Splits recorded in a price panel as a ``date``, ``ticker``, ``ratio`` table."""
    if splits_col not in panel.columns or panel.empty:
        return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "ticker": pd.Series(dtype=object),
                             "ratio": pd.Series(dtype=float)})
    events = panel.loc[panel[splits_col] > 0.0, splits_col].astype(float)
    return pd.DataFrame(
        {
            "date": _ns_index(events.index.get_level_values(0)),
            "ticker": events.index.get_level_values(1).astype(str),
            "ratio": events.to_numpy(),
        }
    )


def fetch_yfinance_prices(
    tickers: Iterable[str],
    start: Any,
    end: Optional[Any] = None,
    universe: Optional[PointInTimeUniverse] = None,
    on_bias: str = "warn",
    batch_size: int = 200,
    warmup_days: int = 120,
    retry_missing: bool = True,
    **download_kwargs: Any,
) -> pd.DataFrame:
    """
    Daily OHLCV, dividends and splits from Yahoo Finance as a ``(date, ticker)`` panel.

    Parameters
    ----------
    tickers : iterable of str
        Symbols to request. To avoid survivorship bias this should be every
        asset that was *ever* in the universe, e.g.
        ``universe.ever_members(start, end)``, not today's members.
    start, end : date-like
        First and last date wanted (``end`` inclusive, default today).
    universe : PointInTimeUniverse, optional
        Membership history to audit the result against. Without it the panel
        is reported as survivor-only.
    on_bias : {"warn", "raise", "ignore"}
        Reaction to a survivorship finding. Use ``"ignore"`` for benchmark
        or ETF series where the question does not arise.
    batch_size : int
        Tickers per Yahoo request.
    warmup_days : int
        Extra calendar days downloaded before ``start`` (and then dropped) so
        that splits just before the window are known when share counts are
        put on a common basis.
    retry_missing : bool
        Ask once more, one ticker at a time, for symbols that came back
        without prices. ``yfinance`` downloads in parallel and now and then
        drops a live ticker ("database is locked", a rate limit), which
        would otherwise look like a delisting. Set False to save the extra
        requests when the list holds many names Yahoo no longer has.
    **download_kwargs
        Passed to ``yfinance.download``.

    Returns
    -------
    pd.DataFrame
        Columns :data:`PRICE_COLUMNS`. ``attrs["missing_tickers"]`` lists
        requested symbols Yahoo had nothing for (typically delisted),
        ``attrs["survivorship"]`` holds the audit report and
        ``attrs["split_events"]`` every split seen, as ``(date, ticker,
        ratio)`` tuples.

    Notes
    -----
    Yahoo re-adjusts history after every split and dividend, so two downloads
    made on different days need not agree. Keep the downloaded panel with your
    results if they must be reproducible.
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - yfinance is a declared dependency
        raise DataSourceError("yfinance is not installed (pip install yfinance).") from exc

    symbols = list(dict.fromkeys(str(t).strip() for t in tickers if str(t).strip()))
    if not symbols:
        raise ValueError("tickers is empty.")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    first = _ts(start)
    last = _ts(end) if end is not None else pd.Timestamp(_dt.date.today())
    if first > last:
        raise ValueError("start must not be after end.")

    options = dict(auto_adjust=False, actions=True, progress=False, threads=True, group_by="column")
    options.update(download_kwargs)
    # Start earlier and stop at "today" on purpose: split factors need every split up to the download
    # date, and share counts reported shortly before `start` need the splits in between.
    download_from = (first - pd.Timedelta(days=int(warmup_days))).strftime("%Y-%m-%d")
    pieces = []
    for k in range(0, len(symbols), batch_size):
        batch = symbols[k:k + batch_size]
        raw = yf.download(batch, start=download_from, **options)
        pieces.append(yfinance_to_panel(raw, tickers=batch))
    if retry_missing:
        got = set().union(*(piece.index.get_level_values(1) for piece in pieces)) if pieces else set()
        retry_options = dict(options, threads=False)
        for symbol in [s for s in symbols if s not in got]:
            try:
                raw = yf.download([symbol], start=download_from, **retry_options)
            except Exception:  # still unavailable: it stays in missing_tickers
                continue
            pieces.append(yfinance_to_panel(raw, tickers=[symbol]))
    panel = pd.concat(pieces).sort_index() if pieces else _empty_panel()
    panel = add_split_factor(panel)
    split_events = split_event_table(panel)
    dates = panel.index.get_level_values(0)
    panel = panel[(dates >= first) & (dates <= last)]
    panel = panel.reindex(columns=PRICE_COLUMNS)
    # Plain tuples rather than a DataFrame: pandas compares attrs with == when panels are combined.
    # A SharedList because pandas deep-copies attrs on every operation (see SharedList).
    panel.attrs["split_events"] = SharedList(
        (d.strftime("%Y-%m-%d"), t, float(r)) for d, t, r in split_events.itertuples(index=False, name=None)
    )

    found = set(panel.index.get_level_values(1))
    panel.attrs["missing_tickers"] = SharedList(s for s in symbols if s not in found)
    if panel.empty:
        raise DataSourceError(
            "Yahoo Finance returned no prices for any requested ticker. Check the network and the symbols."
        )
    panel.attrs["survivorship"] = audit_survivorship(panel, universe, on_bias=on_bias)
    return panel


def fetch_yfinance_names(
    tickers: Iterable[str],
    cache_dir: Union[str, Path, bool, None] = None,
    max_age_days: float = 30.0,
    pause: float = 0.25,
) -> Dict[str, Optional[str]]:
    """
    The company name Yahoo Finance shows for each ticker today.

    Yahoo files a ticker under whoever holds it now, with that holder's whole
    history: ``KG`` was King Pharmaceuticals until 2011 and returns Kestrel
    Group today, prices from 2010 included. The name is what tells the two
    apart (see :func:`factorlab.data.sources._prices.names_agree`).

    Parameters
    ----------
    tickers : iterable of str
    cache_dir : str, Path, False or None
        The names are kept in ``<cache_dir>/finance.yahoo.com/company_names.json``
        (``None``: the default cache directory, ``False``: no cache).
    max_age_days : float
        Days a stored name is reused.
    pause : float
        Seconds between requests. Each ticker costs one.

    Returns
    -------
    dict
        ``{ticker: name}``; ``None`` where Yahoo gave no name or the request failed.
    """
    symbols = list(dict.fromkeys(str(t).strip() for t in tickers if str(t).strip()))
    path: Optional[Path] = None
    if cache_dir is not False:
        root = default_cache_dir() if cache_dir is None or cache_dir is True else Path(cache_dir).expanduser()
        path = root / "finance.yahoo.com" / "company_names.json"
    stored: Dict[str, Any] = {}
    if path is not None and path.is_file():
        try:
            stored = dict(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, TypeError, ValueError):
            stored = {}
    now = time.time()
    fresh = {t: entry[0] for t, entry in stored.items()
             if isinstance(entry, list) and len(entry) == 2 and now - float(entry[1]) < float(max_age_days) * 86400.0}
    out: Dict[str, Optional[str]] = {t: fresh[t] for t in symbols if t in fresh}
    todo = [t for t in symbols if t not in fresh]
    if not todo:
        return out
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - yfinance is a declared dependency
        raise DataSourceError("yfinance is not installed (pip install yfinance).") from exc
    learned = False
    for position, symbol in enumerate(todo):
        if position and pause > 0:
            time.sleep(pause)
        try:
            info = yf.Ticker(symbol).info or {}
            name = info.get("longName") or info.get("shortName")
        except Exception:  # yfinance raises many things for an unknown or delisted symbol
            out[symbol] = None
            continue
        out[symbol] = str(name).strip() if name else None
        if out[symbol]:
            stored[symbol] = [out[symbol], now]
            learned = True
    if path is not None and learned:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(stored, indent=0, sort_keys=True), encoding="utf-8")
        except OSError:
            pass  # a read-only cache directory only costs the requests again
    return out
