"""
Prices that include delisted stocks, pieced together from free sources.

Yahoo Finance serves the stocks that still trade and has no allowance to
speak of. Tiingo and Massive keep stocks that have stopped trading, but
ration requests. :func:`fetch_delisting_aware_prices` therefore asks Yahoo
first and spends the rationed sources only on what Yahoo lacks:

1. Yahoo Finance for every ticker.
2. Tiingo for the tickers that have no Yahoo price on the dates they were
   needed (decades of history; cannot serve a ticker that was later reused).
3. Massive for what is still missing (two years of history on the free plan;
   can serve a reused ticker).

The result is audited like every other price panel, so what remains missing
is counted and named. Read the limits in :mod:`factorlab.data.sources.tiingo`
and :mod:`factorlab.data.sources.massive`: free sources narrow the
survivorship gap, they do not close it.

A stock's prices simply stop on its last trading day. No free source says
what a holder received after that (the delisting return): close to nothing
for a bankruptcy, the offer price for a takeover. The backtest engine's
``max_stale_bars`` and ``delisting_return`` settings decide how a position in
a stock whose prices have stopped is closed.
"""
from __future__ import annotations

import datetime as _dt
import os
import warnings
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import pandas as pd

from factorlab.data.sources._http import DataQuotaError, DataSourceError
from factorlab.data.sources._meta import SharedDict, SharedList
from factorlab.data.sources._prices import (
    clean_symbols,
    is_cik_id,
    keep_needed_security,
    names_agree,
    need_windows,
    set_split_events,
)
from factorlab.data.sources.massive import MASSIVE_API_KEY_ENV, _LEGACY_KEY_ENV, MassiveClient
from factorlab.data.sources.tiingo import TIINGO_API_KEY_ENV, TiingoClient
from factorlab.data.sources.yahoo import PRICE_COLUMNS, _empty_panel, fetch_yfinance_names, fetch_yfinance_prices
from factorlab.data.universe.point_in_time import PointInTimeUniverse, _ts
from factorlab.data.universe.survivorship import audit_survivorship

__all__ = ["fetch_delisting_aware_prices", "delisting_aware_price_loader"]

PriceLoader = Callable[[Sequence[str], Any, Any], pd.DataFrame]


def _found(panel: pd.DataFrame) -> set:
    return set(panel.index.get_level_values(1).astype(str)) if len(panel) else set()


def _span_share(lo: Any, hi: Any, window: Tuple[pd.Timestamp, pd.Timestamp], days: pd.DatetimeIndex) -> float:
    """Share of the business days of ``window`` that fall between ``lo`` and ``hi`` (either may be missing)."""
    need = int(days.searchsorted(window[1], side="right") - days.searchsorted(window[0], side="left"))
    if need <= 0:
        return 1.0
    lo = window[0] if pd.isna(lo) else max(pd.Timestamp(lo), window[0])
    hi = window[1] if pd.isna(hi) else min(pd.Timestamp(hi), window[1])
    return max(int(days.searchsorted(hi, side="right") - days.searchsorted(lo, side="left")), 0) / need


def _needed_day_share(panel: pd.DataFrame, windows: Mapping[str, Tuple[pd.Timestamp, pd.Timestamp]],
                      days: pd.DatetimeIndex) -> Dict[str, float]:
    """For each ticker of ``panel``, the share of the business days it is needed on which it has a price."""
    if not len(panel):
        return {}
    priced = panel["close"].notna().to_numpy()
    table = pd.DataFrame({"date": panel.index.get_level_values(0)[priced],
                          "ticker": panel.index.get_level_values(1)[priced].astype(str)})
    out: Dict[str, float] = {}
    for ticker, dates in table.groupby("ticker", sort=False)["date"]:
        lo, hi = windows.get(ticker, (days[0], days[-1]))
        need = int(days.searchsorted(hi, side="right") - days.searchsorted(lo, side="left"))
        have = int(((dates >= lo) & (dates <= hi)).sum())
        out[ticker] = min(have / need, 1.0) if need > 0 else 1.0
    return out


def fetch_delisting_aware_prices(
    tickers: Iterable[str],
    start: Any,
    end: Optional[Any] = None,
    universe: Optional[PointInTimeUniverse] = None,
    tiingo: Union[TiingoClient, bool, None] = None,
    massive: Union[MassiveClient, bool, None] = None,
    primary: Optional[PriceLoader] = None,
    on_bias: str = "warn",
    on_quota: str = "warn",
    aliases: Optional[Mapping[str, str]] = None,
    max_tiingo_requests: Optional[int] = None,
    max_gap_days: int = 45,
    verify_names: bool = True,
    min_coverage: float = 0.9,
) -> pd.DataFrame:
    """
    Daily prices from Yahoo Finance, with Tiingo and Massive filling in the stocks Yahoo no longer has.

    Parameters
    ----------
    tickers : iterable of str
        Symbols wanted: every asset that was ever in the universe, e.g.
        ``universe.ever_members(start, end)``.
    start, end : date-like
        First and last date wanted (``end`` inclusive, default today).
    universe : PointInTimeUniverse, optional
        Membership history. Strongly recommended: a ticker is then judged on
        the dates it was a member, and prices of a later company that took
        over the ticker are dropped. Without it every ticker is judged on
        the whole window.
    tiingo, massive : client, False or None
        ``None`` (default) uses the source when its API key is set in the
        environment (``TIINGO_API_KEY``, ``MASSIVE_API_KEY``). ``False``
        leaves it out. Pass a client to configure it yourself.
    primary : callable, optional
        ``loader(tickers, start, end) -> (date, ticker) panel`` used instead
        of Yahoo Finance for the first pass. Its answers get the date check
        only: a loader of your own has no company names to compare.
    on_bias : {"warn", "raise", "ignore"}
        Reaction to the survivorship audit of the combined panel.
    on_quota : {"warn", "raise"}
        What to do when Tiingo's allowance runs out part-way: continue with
        what was fetched (default; the rest is in ``attrs["not_fetched"]``
        and the next run continues from the cache), or raise.
    aliases : mapping, optional
        ``{ticker in your universe: ticker at Tiingo}`` for renamed companies.
    max_tiingo_requests : int, optional
        Cap on Tiingo requests in this call (cached tickers are free). The
        free plan allows 50 an hour.
    max_gap_days : int
        A pause in a ticker's prices longer than this many calendar days is
        read as a change of holder.
    verify_names : bool
        Let the company name settle what the dates cannot. Yahoo and Tiingo
        file a ticker under its holder of today, with that holder's whole
        history, so a company renamed into a dead company's ticker shows an
        unbroken series across the dead company's years. For every ticker
        that has left the universe and still has prices, the name the source
        gives is compared with ``universe.metadata["name"]`` (the S&P 500
        universe has it) and the ticker is dropped from that source when
        they disagree (:func:`factorlab.data.sources._prices.names_agree`).
        It costs one request per ticker checked, cached. A ticker you list
        in ``aliases`` is taken at your word, also when mapped to itself
        (``{"AIV": "AIV"}``).

    min_coverage : float
        A ticker with prices on less than this share of the business days it
        is needed is looked up at the next source as well, and the source
        with the most of those days is kept. Yahoo keeps a single stale row
        for a stock delisted in the last months, which would otherwise pass
        for covered. ``0`` passes a ticker on only when it has no price at
        all.

    Returns
    -------
    pd.DataFrame
        Columns :data:`factorlab.data.sources.yahoo.PRICE_COLUMNS`. ``attrs``:

        ``price_sources``
            ``{ticker: "yahoo" | "tiingo" | "massive"}``.
        ``source_counts``
            Tickers per source, and ``"missing"``.
        ``missing_tickers``
            Requested, no price from any source.
        ``recycled_tickers``
            The ticker was reused and no source could serve the old company.
        ``name_mismatches``
            ``{ticker: (name in the universe, name at the source)}``: left
            out because every source that has the ticker files it under
            another company.
        ``ticker_aliases``
            Served by Tiingo under another symbol (``{"SIVB": "SIVBQ"}``).
        ``not_fetched``
            Left out, or left with partial prices, because Tiingo's allowance
            ran out; run again later.
        ``partial_tickers``
            ``{ticker: share}`` for the tickers that have prices on less than
            ``min_coverage`` of the business days they are needed, whatever
            the source.
        ``split_events``, ``survivorship``
            As for :func:`fetch_yfinance_prices`.

    Notes
    -----
    The three sources agree on prices to within rounding but restate
    dividends slightly differently, so ``adj_close`` of one ticker should
    come from one source, as it does here. Each ticker comes from a single
    source for the whole window.
    """
    symbols = [s for s in clean_symbols(tickers) if not is_cik_id(s)]
    if not symbols:
        raise ValueError("tickers holds no ticker symbol.")
    first = _ts(start)
    last = _ts(end) if end is not None else pd.Timestamp(_dt.date.today())
    if first > last:
        raise ValueError("start must not be after end.")
    if tiingo is None or tiingo is True:
        tiingo = TiingoClient() if (os.environ.get(TIINGO_API_KEY_ENV) or tiingo is True) else None
    if massive is None or massive is True:
        has_key = os.environ.get(MASSIVE_API_KEY_ENV) or os.environ.get(_LEGACY_KEY_ENV)
        massive = MassiveClient() if (has_key or massive is True) else None
    windows = need_windows(symbols, first, last, universe)

    # ------------------------------------------------------------- first pass
    try:
        if primary is not None:
            base = primary(symbols, first, last)
            first_source = "primary"
        else:
            base = fetch_yfinance_prices(symbols, first, last, universe=universe, on_bias="ignore")
            first_source = "yahoo"
    except DataSourceError as exc:
        if not tiingo and not massive:
            raise
        warnings.warn(f"The first price source returned nothing ({exc}); continuing with the fallback sources.",
                      UserWarning, stacklevel=2)
        base, first_source = _empty_panel(), "yahoo" if primary is None else "primary"
    base_splits = list(base.attrs.get("split_events") or ())
    base = base.reindex(columns=PRICE_COLUMNS)
    base, _ = keep_needed_security(base, windows, max_gap_days=max_gap_days)
    mismatches: Dict[str, Any] = {}
    if verify_names and primary is None and len(base):
        mismatches = _wrong_company_at_yahoo(_found(base), universe, first, aliases, max_gap_days)
        if mismatches:
            base = base[~base.index.get_level_values(1).isin(set(mismatches))]
    pieces: List[Tuple[str, pd.DataFrame]] = [(first_source, base)] if len(base) else []
    source_splits: Dict[str, list] = {first_source: base_splits} if base_splits else {}
    sources: Dict[str, str] = {t: first_source for t in _found(base)}
    days = pd.bdate_range(first, last)
    share = _needed_day_share(base, windows, days)
    recycled: set = set(mismatches)
    aliases_used: Dict[str, str] = {}
    not_fetched: List[str] = []

    def _gaps() -> List[str]:
        return [s for s in symbols if s not in sources]

    def _thin() -> List[str]:
        return [s for s in symbols if s in sources and share.get(s, 0.0) < min_coverage]

    def _adopt(name: str, extra: pd.DataFrame) -> None:
        """Take from ``extra`` the tickers no source had yet, and those it covers on more of their needed days."""
        offered = _needed_day_share(extra, windows, days)
        taken = {t for t in _found(extra) if t not in sources or offered.get(t, 0.0) > share.get(t, 0.0)}
        if taken:
            extra_splits = list(extra.attrs.get("split_events") or ())
            if extra_splits:
                source_splits.setdefault(name, []).extend(extra_splits)
            pieces.append((name, extra[extra.index.get_level_values(1).isin(taken)]))
            sources.update({t: name for t in taken})
            share.update({t: offered.get(t, 0.0) for t in taken})

    # ----------------------------------------------------------------- Tiingo
    ask = _gaps()
    if tiingo and _thin():
        # A second look costs a request, so it is asked only where Tiingo's public list promises more days.
        try:
            listed = tiingo.availability(_thin(), first, last, universe=universe, aliases=aliases)
        except DataSourceError:
            listed = None
        if listed is not None:
            for ticker, row in listed[listed["request_as"] != ""].iterrows():
                promised = _span_share(row["listing_start"], row["listing_end"], windows[ticker], days)
                if promised > share.get(ticker, 0.0) + 0.02:
                    ask.append(ticker)
    if tiingo and ask:
        ask = [s for s in symbols if s in set(ask)]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # reported once, below, for the combined panel
                extra = tiingo.fetch_prices(
                    ask, first, last, universe=universe, on_bias="ignore", aliases=aliases, on_quota=on_quota,
                    max_requests=max_tiingo_requests, max_gap_days=max_gap_days, verify_names=verify_names,
                )
        except DataQuotaError:
            raise  # only reached with on_quota="raise"
        except DataSourceError as exc:
            warnings.warn(f"Tiingo could not be used ({exc}); continuing without it.", UserWarning, stacklevel=2)
        else:
            _adopt("tiingo", extra)
            recycled.update(extra.attrs.get("recycled_tickers", []))
            aliases_used.update(extra.attrs.get("ticker_aliases", {}))
            mismatches.update(extra.attrs.get("name_mismatches", {}))
            not_fetched = list(extra.attrs.get("not_fetched", []))

    # ---------------------------------------------------------------- Massive
    ask = _gaps()
    if massive:
        reach = getattr(massive, "first_date", None)
        ask += [t for t in _thin() if _span_share(reach, None, windows[t], days) > share.get(t, 0.0) + 0.02]
    if massive and ask:
        ask = [s for s in symbols if s in set(ask)]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                extra = massive.fetch_prices(ask, first, last, universe=universe, on_bias="ignore",
                                             max_gap_days=max_gap_days)
        except DataSourceError as exc:
            warnings.warn(f"Massive could not be used ({exc}); continuing without it.", UserWarning, stacklevel=2)
        else:
            _adopt("massive", extra)
            recycled.update(extra.attrs.get("recycled_tickers", []))

    # A ticker first found at one source and then, more fully, at another is taken from the fuller one only.
    kept = [piece[piece.index.get_level_values(1).map(sources.get) == name] for name, piece in pieces]
    kept = [piece for piece in kept if len(piece)]
    if not kept:
        raise DataSourceError("No source returned a price for any requested ticker. Check the network and the symbols.")
    panel = pd.concat(kept).sort_index() if len(kept) > 1 else kept[0].sort_index()
    panel = panel.reindex(columns=PRICE_COLUMNS)

    counts = pd.Series(sources).value_counts().to_dict()
    missing = _gaps()
    counts["missing"] = len(missing)
    panel.attrs = {}
    set_split_events(panel)
    merged_splits = list(panel.attrs.get("split_events") or ())
    for src_name, ev_list in source_splits.items():
        for ev in ev_list:
            if len(ev) == 3 and sources.get(str(ev[1])) == src_name:
                merged_splits.append((str(ev[0]), str(ev[1]), float(ev[2])))
    if merged_splits:
        deduped = sorted({(d, t, r) for d, t, r in merged_splits})
        panel.attrs["split_events"] = SharedList(deduped)
    panel.attrs["price_sources"] = SharedDict(sources)
    panel.attrs["source_counts"] = SharedDict(counts)
    panel.attrs["missing_tickers"] = SharedList(missing)
    panel.attrs["recycled_tickers"] = SharedList(sorted(recycled - set(sources)))
    panel.attrs["name_mismatches"] = SharedDict({k: v for k, v in mismatches.items() if k not in sources})
    panel.attrs["ticker_aliases"] = SharedDict({k: v for k, v in aliases_used.items() if sources.get(k) == "tiingo"})
    panel.attrs["not_fetched"] = SharedList(s for s in not_fetched if sources.get(s) != "tiingo")
    panel.attrs["partial_tickers"] = SharedDict({s: round(share.get(s, 0.0), 4) for s in _thin()})
    if panel.attrs["not_fetched"]:
        left = list(panel.attrs["not_fetched"])
        warnings.warn(
            f"{len(left)} ticker(s) are missing or partial because Tiingo's allowance ran out "
            f"({', '.join(left[:10])}{', ...' if len(left) > 10 else ''}). What was fetched is cached; run again "
            "later to continue.",
            UserWarning,
            stacklevel=2,
        )
    if panel.attrs["name_mismatches"]:
        wrong = dict(panel.attrs["name_mismatches"])
        shown = "; ".join(f"{t}: wanted {a!r}, found {b!r}" for t, (a, b) in list(wrong.items())[:5])
        warnings.warn(
            f"{len(wrong)} ticker(s) were left out because the sources file the ticker under another company "
            f"({shown}{'; ...' if len(wrong) > 5 else ''}). See attrs['name_mismatches']; where the names are one "
            "company after all, pass aliases={ticker: ticker}.",
            UserWarning,
            stacklevel=2,
        )
    panel.attrs["survivorship"] = audit_survivorship(panel, universe, on_bias=on_bias)
    return panel


def _wrong_company_at_yahoo(
    found: Iterable[str],
    universe: Optional[PointInTimeUniverse],
    first: pd.Timestamp,
    aliases: Optional[Mapping[str, str]],
    max_gap_days: int,
) -> Dict[str, Any]:
    """
    Tickers that have left the universe and that Yahoo serves under another company's name.

    Returns ``{ticker: (name in the universe, name at Yahoo)}``. Nothing is
    checked without names in ``universe.metadata``, and a failed lookup
    counts as no verdict.
    """
    names = getattr(universe, "metadata", None)
    if names is None or "name" not in names.columns:
        return {}
    wanted = names["name"].dropna().astype(str).to_dict()
    trusted = {str(k).strip() for k in (aliases or {})}
    today = pd.Timestamp(_dt.date.today())
    found = list(found)
    member_until = need_windows(found, min(first, today), today, universe)
    cutoff = today - pd.Timedelta(days=int(max_gap_days))
    departed = [t for t in found if member_until[t][1] < cutoff and t not in trusted and wanted.get(t, "").strip()]
    if not departed:
        return {}
    try:
        served = fetch_yfinance_names(departed)
    except DataSourceError as exc:
        warnings.warn(f"Company names could not be read from Yahoo ({exc}); its tickers are not checked.",
                      UserWarning, stacklevel=3)
        return {}
    return {t: (wanted[t], str(served[t])) for t in departed
            if served.get(t) and not names_agree(wanted[t], served[t], ticker=t)}


def delisting_aware_price_loader(universe: Optional[PointInTimeUniverse] = None, **kwargs: Any) -> PriceLoader:
    """
    A ``price_loader`` for :func:`load_us_equity_panel` that includes delisted stocks.

    >>> universe = fetch_sp500_universe(start="2015-01-01")                      # doctest: +SKIP
    >>> panel = load_us_equity_panel(universe, "2015-01-01",
    ...                              price_loader=delisting_aware_price_loader(universe))  # doctest: +SKIP

    ``kwargs`` are passed to :func:`fetch_delisting_aware_prices`. The
    survivorship audit is left to ``load_us_equity_panel``, which runs it on
    the finished panel.
    """
    options = dict(kwargs)
    options.setdefault("on_bias", "ignore")

    def loader(tickers: Sequence[str], start: Any, end: Any) -> pd.DataFrame:
        return fetch_delisting_aware_prices(tickers, start, end, universe=universe, **options)

    return loader
