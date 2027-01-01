"""
Assemble the free sources into one research panel.

:func:`build_equity_panel` joins prices, point-in-time fundamentals, industry
codes, universe membership and the risk-free rate into the ``(date, ticker)``
panel the rest of FactorLab consumes. :func:`load_us_equity_panel` does the
downloading as well.

Both always finish with a survivorship audit. A panel whose prices cover only
survivors is returned, because it is still useful, but never silently: a
:class:`SurvivorshipBiasWarning` spells out what is missing (or an error is
raised with ``on_bias="raise"``), and the report travels with the panel in
``panel.attrs["survivorship"]``.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable, Optional, Sequence, Union

import numpy as np
import pandas as pd

from factorlab.data.share_basis import (
    calendar_days,
    add_share_factor,
    filed_share_counts,
    listed_split_events,
    reported_split_product,
    share_split_events,
    spin_off_product_after,
)
from factorlab.data.sources.edgar import EdgarClient
from factorlab.data.sources.industries import sic_to_industry
from factorlab.data.sources.yahoo import fetch_yfinance_prices
from factorlab.data.universe.point_in_time import PointInTimeUniverse, _ns_index, _ts
from factorlab.data.universe.survivorship import audit_survivorship

__all__ = ["DEFAULT_PANEL_FIELDS", "market_cap", "build_equity_panel", "load_us_equity_panel"]

#: Fundamentals fetched by :func:`load_us_equity_panel` unless told otherwise.
DEFAULT_PANEL_FIELDS = (
    "shares_outstanding",
    "weighted_shares",
    "book_equity",
    "total_assets",
    "total_liabilities",
    "revenue",
    "gross_profit",
    "operating_income",
    "net_income",
    "operating_cash_flow",
    "capex",
)

PriceLoader = Callable[[Sequence[str], Any, Any], pd.DataFrame]


def _check_panel(panel: pd.DataFrame, what: str) -> None:
    if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
        raise ValueError(f"{what} must be indexed by a two-level (date, ticker) MultiIndex.")


def market_cap(
    panel: pd.DataFrame,
    split_events: Optional[Any] = None,
    price_col: str = "close",
    shares_col: str = "shares_outstanding",
    fallback_shares_col: Optional[str] = "weighted_shares",
) -> pd.Series:
    """
    Point-in-time market capitalisation: traded price times shares outstanding.

    The subtlety is share splits. Yahoo's ``close`` is restated for every
    split up to today, while a share count from a filing is as reported.
    Multiplying the two is wrong by the split ratio for every date before a
    split. Here the reported share count is first restated for the splits that
    it *does not hold yet*, which puts price and shares on the same basis and
    gives exactly ``price traded x shares outstanding``.

    Which splits a count holds depends on when it was reported, not only on
    the date it is a count of: accounts released after a split state all their
    share counts on the new basis. Alphabet split 20 for 1 on 18 July 2022 and
    filed the count of 30 June on 26 July. Restated for that split once more,
    it made the company 20 times too large until the next filing.
    :func:`~factorlab.data.share_basis.reported_split_product` has the rules.

    Yahoo lists the price adjustment for a spin-off in the same column, and a
    spin-off changes no share count. Such ratios are taken out of the price
    instead of being put into the count: otherwise the value of the parent
    would include the company it no longer owns until the next filing, by 25%
    for General Electric from 2 April to 23 July 2024.
    :func:`~factorlab.data.share_basis.share_split_events` tells the two
    apart. The kind of event is public on its day; only where the listed ratio
    leaves it open is it read from the next share count that is filed.

    Parameters
    ----------
    panel : pd.DataFrame
        ``(date, ticker)`` panel with a split-adjusted ``price_col`` (not
        dividend-adjusted), ``shares_col`` and, ideally,
        ``<shares_col>_period_end`` (the date of the share count) and
        ``<shares_col>_filed`` (the date it was published). Without the second
        a count is taken as published on the first row that shows it, and on
        a stock's first row as of its own date. Without both the share count
        is taken to be as of each row's date.
    split_events : pd.DataFrame or list of tuples, optional
        ``date``, ``ticker``, ``ratio`` and optionally ``share_ratio`` (what
        one share became: 1 for a spin-off), which is then not worked out
        here. Defaults to the splits found in the panel's ``splits`` column,
        and without one to the steps of its ``split_factor``.
    fallback_shares_col : str, optional
        Used where ``shares_col`` is missing. Companies with several share
        classes often report no single cover-page share count; the weighted
        average share count of the latest period is the usual stand-in.
    """
    _check_panel(panel, "panel")
    for column in (price_col, shares_col):
        if column not in panel.columns:
            raise ValueError(f"panel has no '{column}' column.")
    if split_events is None:
        split_events = listed_split_events(panel)
    tickers = panel.index.get_level_values(1).astype(str).to_numpy()
    row_dates = _ns_index(panel.index.get_level_values(0)).to_numpy()
    events = share_split_events(split_events, counts=filed_share_counts(panel, shares_col, fallback_shares_col), warn=True)

    def _restated(column: str) -> pd.Series:
        shares = panel[column].astype(float)
        counted, filed = (panel.get(f"{column}_{what}") for what in ("period_end", "filed"))
        return shares * reported_split_product(events, tickers, row_dates, shares, counted=counted, filed=filed)

    shares = _restated(shares_col)
    if fallback_shares_col and fallback_shares_col in panel.columns:
        shares = shares.where(shares.notna() & (shares > 0.0), _restated(fallback_shares_col))
    # the price restated for share splits alone, the basis the share counts are on
    price = panel[price_col].astype(float) * spin_off_product_after(events, tickers, row_dates)
    cap = price * shares.where(shares > 0.0)
    return cap.rename("mkt_cap")


def build_equity_panel(
    prices: pd.DataFrame,
    fundamentals: Optional[pd.DataFrame] = None,
    universe: Optional[PointInTimeUniverse] = None,
    sic: Optional[pd.Series] = None,
    industry_scheme: str = "ff12",
    industry_definitions: Optional[pd.DataFrame] = None,
    risk_free: Optional[pd.Series] = None,
    split_events: Optional[Any] = None,
    adjust_prices: bool = True,
    on_bias: str = "warn",
) -> pd.DataFrame:
    """
    Join prices, fundamentals, industries, membership and the risk-free rate.

    Parameters
    ----------
    prices : pd.DataFrame
        ``(date, ticker)`` price panel as returned by
        :func:`fetch_yfinance_prices` (``close`` split-adjusted, ``adj_close``
        split- and dividend-adjusted).
    fundamentals : pd.DataFrame, optional
        ``(date, ticker)`` point-in-time fundamentals from
        :meth:`EdgarClient.fundamentals`. Left-joined on the price rows, so
        nothing is filled forward or backward here.
    universe : PointInTimeUniverse, optional
        Adds the boolean ``in_universe`` column. Rows outside membership are
        kept (signals often need the history from before a stock joined);
        filter on the flag, or use :class:`UniverseFilter`, when forming
        portfolios.
    sic : pd.Series, optional
        SIC code per ticker; adds ``sic`` and ``industry``.
    industry_scheme, industry_definitions
        See :func:`factorlab.data.sources.industries.sic_to_industry`.
    risk_free : pd.Series, optional
        Per-period risk-free return indexed by date; adds ``rf``. Each trading
        day takes the latest value on or before it.
    split_events : pd.DataFrame or list of tuples, optional
        Split history for :func:`market_cap`, optionally with a
        ``share_ratio`` column. Defaults to ``prices.attrs["split_events"]``,
        then to the ``splits`` column, then to the steps of ``split_factor``.
    adjust_prices : bool
        When True (default) ``open``, ``high``, ``low`` and ``close`` are put
        on a total-return basis (scaled by ``adj_close / close``), which is
        what return, momentum and volatility transforms expect. The price
        that actually traded stays available as ``close_unadj``.
    on_bias : {"warn", "raise", "ignore"}
        Reaction to the survivorship audit.

    Returns
    -------
    pd.DataFrame
        Price columns, ``close_unadj``, ``share_factor`` (when the prices have
        a ``split_factor``: the same product without the spin-offs, for share
        counts), ``dollar_volume``, the fundamentals, ``mkt_cap`` (when a share
        count is present), ``in_universe``, ``sic``, ``industry`` and ``rf`` as
        requested. The audit is in ``attrs["survivorship"]``.
    """
    _check_panel(prices, "prices")
    if "close" not in prices.columns:
        raise ValueError("prices has no 'close' column.")
    if split_events is None:
        split_events = prices.attrs.get("split_events")

    panel = prices.copy()
    panel.index = pd.MultiIndex.from_arrays(
        [_ns_index(panel.index.get_level_values(0)), panel.index.get_level_values(1).astype(str)],
        names=["date", "ticker"],
    )
    panel = panel[~panel.index.duplicated(keep="last")].sort_index()
    if split_events is None:
        split_events = listed_split_events(panel)
    report = audit_survivorship(panel, universe, price_col="close", on_bias="ignore")

    split_close = panel["close"].astype(float)
    factor = panel["split_factor"].astype(float) if "split_factor" in panel.columns else 1.0
    panel["close_unadj"] = split_close * factor
    if "volume" in panel.columns:
        panel["dollar_volume"] = split_close * panel["volume"].astype(float)

    if fundamentals is not None and len(fundamentals.columns):
        _check_panel(fundamentals, "fundamentals")
        extra = fundamentals.copy()
        extra.index = pd.MultiIndex.from_arrays(
            [_ns_index(extra.index.get_level_values(0)), extra.index.get_level_values(1).astype(str)],
            names=["date", "ticker"],
        )
        clash = [c for c in extra.columns if c in panel.columns]
        if clash:
            raise ValueError(f"fundamentals and prices share column name(s): {clash}")
        panel = panel.join(extra[~extra.index.duplicated(keep="last")], how="left")
        # settled once, with the share counts filed around each event, for the capitalization and share_factor alike
        split_events = share_split_events(split_events, counts=filed_share_counts(panel), warn=True)
        if "shares_outstanding" in panel.columns:
            working = panel.assign(close=split_close)
            panel["mkt_cap"] = market_cap(working, split_events=split_events)
        elif "weighted_shares" in panel.columns:
            working = panel.assign(close=split_close)
            panel["mkt_cap"] = market_cap(
                working, split_events=split_events, shares_col="weighted_shares", fallback_shares_col=None
            )
        panel = panel.drop(columns=[c for c in panel.columns if c.endswith("_period_end")
                                    or c in ("shares_outstanding_filed", "weighted_shares_filed")])
    if "split_factor" in panel.columns:
        panel["share_factor"] = add_share_factor(panel[["split_factor"]], split_events)["share_factor"]

    if adjust_prices and "adj_close" in panel.columns:
        ratio = (panel["adj_close"].astype(float) / split_close.where(split_close > 0.0)).replace([np.inf, -np.inf], np.nan)
        ratio = ratio.fillna(1.0)
        for column in ("open", "high", "low", "close"):
            if column in panel.columns:
                panel[column] = panel[column].astype(float) * ratio

    tickers = panel.index.get_level_values(1)
    if universe is not None:
        panel["in_universe"] = universe.mask(panel.index).to_numpy()
    if sic is not None:
        codes = pd.to_numeric(pd.Series(sic), errors="coerce")
        codes.index = codes.index.astype(str)
        codes = codes[~codes.index.duplicated(keep="last")]
        panel["sic"] = codes.reindex(tickers).to_numpy(dtype=float)
        industry = sic_to_industry(codes, scheme=industry_scheme, definitions=industry_definitions)
        panel["industry"] = industry.reindex(tickers).to_numpy(dtype=object)
    if risk_free is not None:
        rate = pd.Series(risk_free).dropna()
        rate.index = _ns_index(rate.index)
        rate = rate[~rate.index.duplicated(keep="last")].sort_index()
        days = panel.index.get_level_values(0).unique().sort_values()
        aligned = rate.reindex(rate.index.union(days)).ffill().reindex(days)
        panel["rf"] = aligned.reindex(panel.index.get_level_values(0)).to_numpy(dtype=float)

    panel.attrs = {k: v for k, v in prices.attrs.items() if k != "survivorship"}
    panel.attrs["survivorship"] = report
    report.emit(on_bias, stacklevel=2)
    return panel


def load_us_equity_panel(
    universe: Union[PointInTimeUniverse, Iterable[str]],
    start: Any,
    end: Optional[Any] = None,
    edgar: Optional[EdgarClient] = None,
    fields: Optional[Sequence[str]] = DEFAULT_PANEL_FIELDS,
    industry_scheme: Optional[str] = "ff12",
    industry_definitions: Optional[pd.DataFrame] = None,
    risk_free: Optional[pd.Series] = None,
    price_loader: Optional[PriceLoader] = None,
    adjust_prices: bool = True,
    on_bias: str = "warn",
    progress: bool = False,
) -> pd.DataFrame:
    """
    Download and assemble a US equity research panel from free sources.

    Parameters
    ----------
    universe : PointInTimeUniverse or iterable of str
        Who was investable when. A plain list of tickers is accepted but is
        treated for what it is, a survivor-only list, and triggers the
        warning. Prices are requested for *every* asset that was ever a
        member between ``start`` and ``end``, including those that left.
    start, end : date-like
        Panel window (``end`` defaults to today).
    edgar : EdgarClient, optional
        Needed for fundamentals and SIC industries. Without it the panel has
        prices only.
    fields : sequence of str, optional
        Fundamental fields (see ``DEFAULT_CONCEPTS``). ``None`` skips them.
    industry_scheme : str, optional
        ``"ff12"``, ``"division"`` or, with ``industry_definitions``, any
        Fama-French scheme. ``None`` skips industries.
    risk_free : pd.Series, optional
        Per-period risk-free return, e.g. ``FredClient().risk_free_rate()`` or
        ``KenFrenchLibrary().risk_free()``.
    price_loader : callable, optional
        ``loader(tickers, start, end) -> (date, ticker) panel`` with at least
        ``close``. Plug in a source that keeps delisted stocks here; the
        default is Yahoo Finance, which does not.
    on_bias : {"warn", "raise", "ignore"}
        Reaction to the survivorship audit.

    Returns
    -------
    pd.DataFrame
        See :func:`build_equity_panel`.
    """
    if not isinstance(universe, PointInTimeUniverse):
        universe = PointInTimeUniverse.static(universe, name="static ticker list")
    last = _ts(end) if end is not None else pd.Timestamp.today().normalize()
    ids = universe.ever_members(start=start, end=last)
    if not ids:
        raise ValueError("The universe has no member between start and end.")

    if price_loader is None:
        # Ids that are bare CIK numbers are companies with no ticker today: Yahoo cannot have them,
        # so they are not requested. The audit below still counts them as missing.
        symbols = [i for i in ids if not (i.isdigit() and len(i) == 10)]
        if not symbols:
            raise ValueError("None of the universe's ids is a ticker; rename CIK ids to tickers or pass price_loader.")
        prices = fetch_yfinance_prices(symbols, start, last, universe=universe, on_bias="ignore")
    else:
        prices = price_loader(ids, start, last)
    _check_panel(prices, "The price loader's result")
    trading_days = _ns_index(prices.index.get_level_values(0)).unique().sort_values()

    fundamentals = None
    sic = None
    if edgar is not None:
        if fields:
            counts = [f for f in ("shares_outstanding", "weighted_shares") if f in fields]
            fundamentals = edgar.fundamentals(
                ids, trading_days, fields=list(fields),
                period_end_for=counts, filed_for=counts,
                progress=progress,
                universe=universe,
            )
        if industry_scheme is not None:
            sic = edgar.sic_codes(ids, universe=universe)

    return build_equity_panel(
        prices,
        fundamentals=fundamentals,
        universe=universe,
        sic=sic,
        industry_scheme=industry_scheme or "ff12",
        industry_definitions=industry_definitions,
        risk_free=risk_free,
        adjust_prices=adjust_prices,
        on_bias=on_bias,
    )
