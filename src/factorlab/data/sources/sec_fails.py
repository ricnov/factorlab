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

__all__ = ["FAILS_DATA_PAGE", "SecFailsClient", "parse_fails_file", "match_cusips"]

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
