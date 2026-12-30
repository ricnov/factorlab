"""
Which CUSIP belongs to which ticker, found with the SEC's fails-to-deliver files.

Form 13F names a security by its CUSIP, and lists that translate CUSIPs into tickers are sold, not given away. The
SEC's fails-to-deliver files are the free bridge: twice a month they list, for each settlement date, the CUSIP, the symbol of the
day and THE CLOSING PRICE OF THE DAY BEFORE of every security with an open fail.

:func:`match_cusips` does not trust the symbol, because a panel gives a company's whole history its latest ticker and
letters pass from one company to another. It compares prices: a CUSIP belongs to the asset whose closing price of the
day before is the listed one, to the cent, day after day. On the S&P 500 panel of 2013 to 2026 this finds the numbers of 730 of 732
tickers, former names included.

Reference: SEC, "Fails-to-Deliver Data", https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from typing import Any, BinaryIO, Dict, Optional, Union

import numpy as np
import pandas as pd

from factorlab.data.sources._http import DataSourceError, HttpClient
from factorlab.data.sources.edgar import EdgarClient

__all__ = [
    "FAILS_DATA_PAGE",
    "FTD_PANEL_COLUMNS",
    "DEFAULT_FTD_DISSEMINATION_LAG_DAYS",
    "SecFailsClient",
    "parse_fails_file",
    "match_cusips",
    "ftd_available_date",
    "estimate_ftd_borrow_bps",
    "sec_fails_panel",
]

FAILS_DATA_PAGE = "https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data"
_COLUMNS = ("date", "cusip", "symbol", "fails", "name", "price")


def parse_fails_file(source: Union[bytes, str, Path, BinaryIO]) -> pd.DataFrame:
    """
    One fails-to-deliver file: ``date`` (settlement), ``cusip``, ``symbol``, ``fails`` (shares), ``name`` and ``price`` (the close of
    the day before, as traded; missing where the file has a dot).
    """
    opened = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    with zipfile.ZipFile(opened) as archive:
        raw = archive.read(archive.namelist()[0])
    table = pd.read_csv(io.BytesIO(raw), sep="|", dtype=str, quoting=3, on_bad_lines="skip", encoding="latin-1", header=0)
    if table.shape[1] < len(_COLUMNS):
        raise DataSourceError("The fails-to-deliver file has fewer than six columns; the SEC may have changed its layout.")
    table = table.iloc[:, :len(_COLUMNS)]
    table.columns = list(_COLUMNS)
    table = table[table["date"].str.fullmatch(r"\d{8}", na=False)]                                 # the last lines are totals
    out = pd.DataFrame({
        "date": pd.to_datetime(table["date"], format="%Y%m%d", errors="coerce").astype("datetime64[ns]"),
        "cusip": table["cusip"].fillna("").str.strip().str.upper().str.zfill(9), "symbol": table["symbol"].fillna("").str.strip().str.upper(),
        "fails": pd.to_numeric(table["fails"], errors="coerce"), "name": table["name"].fillna("").str.strip(),
        "price": pd.to_numeric(table["price"], errors="coerce"),
    })
    return out[out["date"].notna()].reset_index(drop=True)


class SecFailsClient:
    """Fails-to-deliver files of the SEC (two a month, about 1 MB each). Parameters as in ``EdgarClient``."""

    def __init__(self, user_agent: Optional[str] = None, cache_dir: Union[str, Path, bool, None] = None,
                 requests_per_second: float = 5.0, http: Optional[HttpClient] = None):
        self.http = http if http is not None else EdgarClient(user_agent, cache_dir, requests_per_second).http
        self._links: Optional[Dict[str, str]] = None

    def files(self) -> Dict[str, str]:
        """Half-months the SEC offers (``"202611a"``: first half of November 2026) and their addresses, oldest first."""
        if self._links is None:
            page = self.http.get_text(FAILS_DATA_PAGE, max_age=86400.0)
            found = re.findall(r'href="([^"]*?cnsfails(\d{6}[ab])[^"/]*?\.zip)"', page, flags=re.IGNORECASE)
            if not found:
                raise DataSourceError(f"No file is linked on {FAILS_DATA_PAGE}; the page may have changed.")
            self._links = {half.lower(): link if link.lower().startswith("http") else f"https://www.sec.gov{link}"
                           for link, half in sorted(found, key=lambda item: item[1].lower())}
        return self._links

    def fails(self, start: Any, end: Any = None) -> pd.DataFrame:
        """All files from the month of ``start`` to that of ``end`` (default: the latest)."""
        first = pd.Timestamp(start).strftime("%Y%m")
        last = pd.Timestamp(end).strftime("%Y%m") if end is not None else "999999"
        chosen = [link for half, link in self.files().items() if first <= half[:6] <= last]
        if not chosen:
            raise DataSourceError(f"The SEC has no fails-to-deliver file from {first} to {last}.")
        return pd.concat([parse_fails_file(self.http.get(link)) for link in chosen], ignore_index=True)


def match_cusips(
    fails: pd.DataFrame,
    close: pd.Series,
    min_hits: int = 5,
    min_share: float = 0.7,
    min_price: float = 3.0,
    tolerance: float = 0.0101,
) -> pd.DataFrame:
    """
    The CUSIPs of a panel's assets, from prices.

    Parameters
    ----------
    fails : pd.DataFrame
        ``date``, ``cusip``, ``symbol``, ``price`` (:meth:`SecFailsClient.fails`).
    close : pd.Series
        Closing price AS TRADED (not adjusted for splits), indexed by ``(date, asset)``.
    min_hits : int
        Fewest DIFFERENT prices of at least ``min_price`` on which the two agree. (Thousands of securities close at 0.05, and
        one that never trades keeps its last price for months.)
    min_share : float
        Smallest share of agreeing days between the first and the last agreement.
    tolerance : float
        Largest difference that counts as agreement.

    Returns
    -------
    pd.DataFrame
        One row per pair: ``cusip``, ``asset``, ``first``, ``last`` (dates of the first and last agreement), ``hits``, ``share`` and
        ``symbols`` (the symbols the file gave, most frequent first). An asset has several rows when its number changed (a
        reverse split, a new holding company), and a number has two when the panel follows the company under two names.
    """
    if not 0.0 < min_share <= 1.0:
        raise ValueError("min_share must be in (0, 1].")
    if min_hits < 1:
        raise ValueError("min_hits must be at least 1.")
    priced = fails.loc[fails["price"].notna(), ["date", "cusip", "symbol", "price"]]
    wide = close[close > 0.0].unstack().sort_index()
    before = wide.shift(1)                                                                       # the close the file gives
    priced = priced[priced["date"].isin(before.index)]
    priced = priced.assign(cusip=priced["cusip"].astype(str), symbol=priced["symbol"].astype(str), cents=(priced["price"] * 100.0).round())
    long = before.stack().rename("close").reset_index()
    long.columns = ["date", "asset", "close"]
    long["cents"] = (long["close"] * 100.0).round()
    pairs = priced[["date", "cusip", "cents"]].merge(long[["date", "asset", "cents"]], on=["date", "cents"])
    count = pairs.groupby(["cusip", "asset"]).size()
    candidates = count[count >= min_hits].index
    by_cusip = dict(tuple(priced[priced["cusip"].isin(candidates.get_level_values(0).unique())].groupby("cusip")))
    values, column, place = before.to_numpy(), {a: i for i, a in enumerate(before.columns)}, before.index
    rows = []
    for cusip, asset in candidates:
        part = by_cusip[cusip]
        ours = values[place.get_indexer(part["date"]), column[asset]]
        theirs = part["price"].to_numpy()
        with np.errstate(invalid="ignore"):
            hit = np.abs(ours - theirs) <= tolerance
        if not hit.any():
            continue
        days = part["date"].to_numpy()
        first, last = days[hit].min(), days[hit].max()
        within = (days >= first) & (days <= last) & np.isfinite(ours)
        share = hit[within].mean()
        if len(np.unique(theirs[hit & (ours >= min_price)])) < min_hits or share < min_share:
            continue
        rows.append({"cusip": cusip, "asset": asset, "first": first, "last": last, "hits": int(hit.sum()), "share": float(share),
                     "symbols": "/".join(part["symbol"][hit].value_counts().index[:4])})
    out = pd.DataFrame(rows, columns=["cusip", "asset", "first", "last", "hits", "share", "symbols"])
    return out.sort_values(["asset", "first"], ignore_index=True)


FTD_PANEL_COLUMNS = ("ftd_shares", "ftd_settlement")
DEFAULT_FTD_DISSEMINATION_LAG_DAYS = 17


def ftd_available_date(
    settlement_dates: Union[pd.Series, pd.DatetimeIndex, np.ndarray],
    dissemination_lag_days: int = DEFAULT_FTD_DISSEMINATION_LAG_DAYS,
) -> pd.DatetimeIndex:
    """
    First trading calendar date on which an SEC Fails-to-Deliver settlement record is public.

    The SEC releases ``cnsfailsYYYYMMa.zip`` (settlement days 1..15) near the end of month ``MM``
    and ``cnsfailsYYYYMMb.zip`` (settlement days 16..MonthEnd) near the 15th of month ``MM + 1``.
    Each record's availability date is therefore ``half_month_end(settlement_date) + dissemination_lag_days``
    (default 17 calendar days after the half-month closes).
    """
    if int(dissemination_lag_days) < 1:
        raise ValueError("dissemination_lag_days must be >= 1.")
    dt = pd.DatetimeIndex(pd.to_datetime(settlement_dates))
    first_half_end = pd.to_datetime({"year": dt.year, "month": dt.month, "day": 15})
    month_end = dt + pd.offsets.MonthEnd(0)
    batch_end = pd.DatetimeIndex(np.where(dt.day <= 15, first_half_end, month_end))
    return batch_end + pd.Timedelta(days=int(dissemination_lag_days))


def estimate_ftd_borrow_bps(
    ftd_ratio: Union[pd.Series, np.ndarray],
    gc_bps: float = 35.0,
    special_scale_bps: float = 1800.0,
    max_borrow_bps: float = 2500.0,
) -> Union[pd.Series, np.ndarray]:
    """
    Offline historical backtest stock-borrow cost proxy (in basis points/year) calibrated from open
    fails-to-deliver share of float/shares outstanding (Fotak, Raman & Yadav 2014 *JFE*;
    Evans, Geczy, Musto & Reed 2009 *RFS*).

    General-collateral stocks (``ftd_ratio == 0``) pay ``gc_bps`` (default 35 bps/yr); persistent
    settlement fails scale concavely as ``gc_bps + special_scale_bps * sqrt(ftd_ratio / 0.005)``
    capped at ``max_borrow_bps`` (25%/yr hard-to-borrow ceiling).

    Warning
    -------
    SEC Fails-to-Deliver archives are released twice monthly with an ~17 calendar-day dissemination
    lag (:func:`ftd_available_date`). Use this function strictly as a free *historical backtest*
    funding-cost proxy when commercial securities-lending feeds (Markit / Astec) are unavailable—never
    as a real-time short-squeeze borrow guard in live execution.
    """
    if float(gc_bps) < 0.0 or float(max_borrow_bps) < float(gc_bps):
        raise ValueError("0 <= gc_bps <= max_borrow_bps is required.")
    is_ser = isinstance(ftd_ratio, pd.Series)
    r_arr = np.asarray(ftd_ratio, dtype=float)
    r_pos = np.where(np.isfinite(r_arr) & (r_arr > 0.0), r_arr, 0.0)
    bps = float(gc_bps) + float(special_scale_bps) * np.sqrt(r_pos / 0.005)
    bps = np.clip(bps, float(gc_bps), float(max_borrow_bps))
    out = np.where(np.isfinite(r_arr), bps, np.nan)
    return pd.Series(out, index=ftd_ratio.index, name="ftd_implied_borrow_bps") if is_ser else out


def sec_fails_panel(
    panel_index: pd.MultiIndex,
    fails: pd.DataFrame,
    cusip_map: Optional[pd.DataFrame] = None,
    dissemination_lag_days: int = DEFAULT_FTD_DISSEMINATION_LAG_DAYS,
    max_age_days: int = 45,
) -> pd.DataFrame:
    """
    Project SEC Fails-to-Deliver files point-in-time onto a ``(date, asset)`` equity panel.

    Parameters
    ----------
    panel_index : pd.MultiIndex
        Target ``(date, asset)`` MultiIndex.
    fails : pd.DataFrame
        Parsed SEC FTD records from :func:`parse_fails_file` or :meth:`SecFailsClient.fails`.
    cusip_map : pd.DataFrame, optional
        Output of :func:`match_cusips` with columns ``["cusip", "asset"]`` (and optional
        ``["first", "last"]``). When ``None``, matches directly on ``symbol == asset``.
    dissemination_lag_days : int, default 17
        Calendar days after each half-month batch ends before its records become visible.
    max_age_days : int, default 45
        Maximum staleness in calendar days since the batch availability date.

    Returns
    -------
    pd.DataFrame
        Indexed by ``panel_index`` with ``ftd_shares`` (latest published open fails shares, 0.0 on
        covered zero-fail settlement days within an active batch) and ``ftd_settlement`` (days since
        1970-01-01 as float64, matching ``short_interest_settlement`` for split-basis alignment).
    """
    if not isinstance(panel_index, pd.MultiIndex) or panel_index.nlevels != 2:
        raise TypeError("panel_index must be a 2-level (date, asset) MultiIndex.")
    out = pd.DataFrame(np.nan, index=panel_index, columns=list(FTD_PANEL_COLUMNS), dtype=float)
    if fails is None or fails.empty or len(panel_index) == 0:
        return out

    dates = pd.DatetimeIndex(panel_index.get_level_values(0))
    sessions = dates.unique().sort_values()
    panel_assets = pd.Index(panel_index.get_level_values(1).unique())

    f_tbl = fails.dropna(subset=["date", "fails"]).copy()
    f_tbl["date"] = pd.to_datetime(f_tbl["date"])
    if cusip_map is not None and not cusip_map.empty:
        cm = cusip_map[["cusip", "asset", *([c for c in ("first", "last") if c in cusip_map.columns])]].copy()
        cm = cm[cm["asset"].isin(panel_assets)]
        merged = f_tbl.merge(cm, on="cusip", how="inner")
        if "first" in merged.columns:
            merged = merged[merged["date"] >= pd.to_datetime(merged["first"])]
        if "last" in merged.columns:
            merged = merged[merged["date"] <= pd.to_datetime(merged["last"])]
        tracked_assets = set(cm["asset"].unique())
    else:
        merged = f_tbl.rename(columns={"symbol": "asset"}).copy()
        merged = merged[merged["asset"].isin(panel_assets)]
        tracked_assets = set(merged["asset"].unique())

    if merged.empty:
        return out

    # Aggregate multiple CUSIP lines on same (date, asset) if any
    agg = merged.groupby(["date", "asset"], as_index=False)["fails"].sum()
    agg["avail"] = ftd_available_date(agg["date"], dissemination_lag_days=dissemination_lag_days)

    # Identify all published half-month batches and their latest settlement date
    batches = (
        pd.DataFrame({"date": f_tbl["date"].unique()})
        .assign(avail=lambda d: ftd_available_date(d["date"], dissemination_lag_days=dissemination_lag_days))
        .groupby("avail", as_index=False)["date"]
        .max()
        .sort_values("avail")
    )
    batch_avails = pd.DatetimeIndex(batches["avail"])
    batch_max_settle = pd.DatetimeIndex(batches["date"])

    # For each tracked asset and each published batch, take the latest open fail in that batch
    # (or 0.0 on batch_max_settle if the asset had no open fail on the final settlement day of the batch!)
    agg["batch_avail"] = agg["avail"]
    last_in_batch = agg.sort_values("date").groupby(["batch_avail", "asset"], as_index=False).last()
    # Note: if an asset had a fail on day 8 of the half-month and cleared by day 15 (batch_max_settle),
    # SEC omits day 15 -> open fails at end of half-month is 0.0!
    b_max_map = dict(zip(batch_avails, batch_max_settle))
    b_end_dt = last_in_batch["batch_avail"].map(b_max_map)
    cleared = last_in_batch["date"] < b_end_dt
    last_in_batch.loc[cleared, "fails"] = 0.0
    last_in_batch.loc[cleared, "date"] = b_end_dt[cleared]

    # Map each trading session to the most recent batch available on or before that session
    b_idx = batch_avails.searchsorted(sessions, side="right") - 1
    fresh = (b_idx >= 0) & ((sessions - batch_avails[np.clip(b_idx, 0, None)]).days <= int(max_age_days))

    wide_sh = last_in_batch.pivot(index="batch_avail", columns="asset", values="fails").reindex(
        index=batch_avails, columns=sorted(tracked_assets)
    )
    wide_dt = last_in_batch.pivot(index="batch_avail", columns="asset", values="date").reindex(
        index=batch_avails, columns=sorted(tracked_assets)
    )
    # Within tracked assets' active span, a published batch with no fail row means 0.0 open fails on batch_max_settle
    asset_first_b = wide_sh.apply(lambda s: s.first_valid_index())
    for col in wide_sh.columns:
        fb = asset_first_b[col]
        if fb is not None:
            active_b = wide_sh.index >= fb
            miss_b = active_b & wide_sh[col].isna()
            wide_sh.loc[miss_b, col] = 0.0
            wide_dt.loc[miss_b, col] = batch_max_settle[miss_b]

    dt_days = wide_dt.apply(lambda s: pd.to_datetime(s).values.astype("datetime64[D]").astype("float64"))

    sess_sh = pd.DataFrame(np.nan, index=sessions, columns=wide_sh.columns, dtype=float)
    sess_dt = pd.DataFrame(np.nan, index=sessions, columns=wide_sh.columns, dtype=float)
    valid_s = np.flatnonzero(fresh)
    if len(valid_s):
        chosen_b = b_idx[valid_s]
        sess_sh.iloc[valid_s] = wide_sh.iloc[chosen_b].to_numpy(dtype=float)
        sess_dt.iloc[valid_s] = dt_days.iloc[chosen_b].to_numpy(dtype=float)

    stacked_sh = sess_sh.stack(future_stack=True)
    stacked_dt = sess_dt.stack(future_stack=True)
    out["ftd_shares"] = stacked_sh.reindex(panel_index).to_numpy(dtype=float)
    out["ftd_settlement"] = stacked_dt.reindex(panel_index).to_numpy(dtype=float)
    return out
