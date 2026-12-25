"""
ECB Data Portal: euro interest rates and other euro-area series.

The portal's REST service needs no API key and serves CSV. It is the euro-area
counterpart of :mod:`factorlab.data.sources.fred`: where a US study takes the
3-month Treasury bill from FRED or Yahoo, a euro study takes the euro
short-term rate from here.

Three series matter for equity research in euro:

* **the euro short-term rate (€STR)**, the overnight risk-free rate of the
  euro, published since 1 October 2019. Before that date
  :meth:`EcbClient.euro_short_term_rate` uses EONIA minus 8.5 basis points,
  which is the fixed spread the ECB set between the two rates when EONIA was
  redefined on 2 October 2019;
* **the AAA government spot yield** for a given maturity (from 6 September
  2004), the closest euro counterpart of a Treasury bill or bond yield;
* **the euro reference exchange rates**.

Two differences from the dollar are easy to get wrong:

* euro rates were **negative** from 2014 to 2022. Never clip them at zero;
* the rate for day ``T`` is **published on the morning of the next business
  day**. :meth:`EcbClient.risk_free_rate` therefore shows a trading day the
  latest rate that had been published by then, which is also the rate that
  cash earned overnight into that day.

Market rates are never revised, so the latest vintage served by the portal is
the history as it was seen.
"""
from __future__ import annotations

import io
import urllib.parse
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.data.sources._http import DataSourceError, HttpClient
from factorlab.data.sources.fred import yield_to_period_return
from factorlab.data.universe.point_in_time import _ns_index, _ts

__all__ = [
    "ECB_DATA_URL",
    "ESTR_SERIES",
    "EONIA_SERIES",
    "ESTR_EONIA_SPREAD",
    "ESTR_START",
    "EURO_MACRO_SERIES",
    "EcbClient",
]

ECB_DATA_URL = "https://data-api.ecb.europa.eu/service/data"

#: (dataset, series key) of the euro short-term rate, volume-weighted trimmed mean, percent a year.
ESTR_SERIES = ("EST", "B.EU000A2X2A25.WT")
#: (dataset, series key) of EONIA, the overnight rate the euro short-term rate replaced (ends 2021).
EONIA_SERIES = ("EON", "D.EONIA_TO.RATE")
#: EONIA minus the euro short-term rate, in percentage points, fixed by the ECB from 2 October 2019.
ESTR_EONIA_SPREAD = 0.085
#: First day the euro short-term rate was published for.
ESTR_START = pd.Timestamp("2019-10-01")
#: (dataset, series key) of the daily series behind the macro sensitivities of the risk model for euro-area
#: equities (:func:`~factorlab.risk.characteristics.macro_sensitivities`): the 10-year AAA government spot yield
#: in percent, and the dollars one euro buys (the ECB's reference rate).
EURO_MACRO_SERIES: Dict[str, Tuple[str, str]] = {
    "rate": ("YC", "B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y"),
    "euro": ("EXR", "D.USD.EUR.SP00.A"),
}


class EcbClient:
    """
    Reader for the ECB Data Portal (no API key).

    Parameters
    ----------
    cache_dir : str, Path, False or None
        Response cache location (``None``: ``~/.cache/factorlab``).
    max_age_days : float
        Days a cached download is reused.
    http : HttpClient, optional
        Pre-configured transport.
    """

    def __init__(
        self,
        cache_dir: Union[str, Path, bool, None] = None,
        max_age_days: float = 1.0,
        http: Optional[HttpClient] = None,
    ):
        # The portal sometimes stalls: three attempts of a minute each, then the caller falls back.
        self.http = http or HttpClient(user_agent="python-factorlab", cache_dir=cache_dir, min_interval=0.2, max_retries=3)
        self.max_age = float(max_age_days) * 86400.0

    def series(
        self,
        dataset: str,
        key: str,
        start: Optional[Any] = None,
        end: Optional[Any] = None,
        publication_lag: int = 0,
    ) -> pd.Series:
        """
        One series of the portal, indexed by observation date.

        Parameters
        ----------
        dataset, key : str
            The two parts of a series identifier. ``EST.B.EU000A2X2A25.WT`` on the portal is
            dataset ``"EST"`` and key ``"B.EU000A2X2A25.WT"``. Other examples:
            ``("YC", "B.U2.EUR.4F.G_N_A.SV_C_YM.SR_3M")`` is the 3-month AAA government spot yield
            and ``("EXR", "D.USD.EUR.SP00.A")`` the dollars one euro buys.
        start, end : date-like, optional
            Observation window, both ends included.
        publication_lag : int
            Calendar days added to every date, so that an observation is only visible once it
            had been published. Daily rates are published the next business day: use 1.
        """
        if publication_lag < 0:
            raise ValueError("publication_lag must be >= 0; a negative lag would look into the future.")
        # "dataonly" drops the twenty-odd attribute columns of every row: the answer is eight times smaller.
        query = {"format": "csvdata", "detail": "dataonly"}
        if start is not None:
            query["startPeriod"] = _ts(start).strftime("%Y-%m-%d")
        if end is not None:
            query["endPeriod"] = _ts(end).strftime("%Y-%m-%d")
        url = f"{ECB_DATA_URL}/{urllib.parse.quote(dataset)}/{urllib.parse.quote(key)}?{urllib.parse.urlencode(query)}"
        text = self.http.get_text(url, max_age=self.max_age)
        return _parse_ecb_csv(text, f"{dataset}.{key}", publication_lag)

    def macro_levels(
        self,
        start: Optional[Any] = None,
        end: Optional[Any] = None,
        series: Optional[Mapping[str, Tuple[str, str]]] = None,
    ) -> pd.DataFrame:
        """
        Levels of the euro-area series the risk model's macro sensitivities are measured on.

        Parameters
        ----------
        start, end : date-like, optional
            Observation window. Start a year before the first date the sensitivities are needed
            for: they are estimated on a year of returns.
        series : mapping, optional
            Column name to ``(dataset, key)``. Default :data:`EURO_MACRO_SERIES`: ``rate`` (10-year
            AAA government spot yield, percent) and ``euro`` (dollars per euro).

        Returns
        -------
        pd.DataFrame
            Indexed by the day each value is for, one column per name, as published (no filling).
            Give it to :func:`~factorlab.risk.characteristics.macro_shocks` with the dates of the
            panel; ``euro`` is one of the names that function reads as a price. The price of oil
            is not an ECB series: join ``FredClient().macro_levels(series={"oil": "DCOILBRENTEU"})``
            (Brent, in dollars) for it.

        Notes
        -----
        The yield of a day is published the next morning. The frame dates it on the day it is
        for, so that it lines up with that day's stock returns; used live, the latest bar has no
        yield yet and :func:`~factorlab.risk.characteristics.macro_shocks` leaves its shock out.
        """
        chosen = dict(EURO_MACRO_SERIES if series is None else series)
        if not chosen:
            raise ValueError("series is empty.")
        columns = [self.series(dataset, key, start, end).rename(name) for name, (dataset, key) in chosen.items()]
        frame = pd.concat(columns, axis=1).sort_index()
        frame.index.name = "date"
        return frame

    def euro_short_term_rate(
        self,
        start: Optional[Any] = None,
        end: Optional[Any] = None,
        backfill_with_eonia: bool = True,
    ) -> pd.Series:
        """
        The euro short-term rate in percent a year, indexed by the day the rate was fixed for.

        Days before 1 October 2019 are EONIA minus 8.5 basis points when ``backfill_with_eonia``
        (the default) and absent otherwise. The value can be negative.
        """
        start_ts = _ts(start) if start is not None else None
        end_ts = _ts(end) if end is not None else None
        parts = []
        if end_ts is None or end_ts >= ESTR_START:
            parts.append(self.series(*ESTR_SERIES, start=max(start_ts, ESTR_START) if start_ts is not None else None, end=end_ts))
        if backfill_with_eonia and (start_ts is None or start_ts < ESTR_START):
            before = ESTR_START - pd.Timedelta(days=1)
            eonia = self.series(*EONIA_SERIES, start=start_ts, end=min(end_ts, before) if end_ts is not None else before)
            parts.insert(0, eonia[eonia.index < ESTR_START] - ESTR_EONIA_SPREAD)
        parts = [p.dropna() for p in parts if len(p)]
        if not parts:
            return pd.Series(dtype=float, name="euro_short_term_rate", index=pd.DatetimeIndex([], name="date"))
        rate = pd.concat(parts).sort_index()
        rate = rate[~rate.index.duplicated(keep="last")].rename("euro_short_term_rate")
        rate.index.name = "date"
        return rate

    def risk_free_rate(
        self,
        start: Optional[Any] = None,
        end: Optional[Any] = None,
        periods_per_year: int = 252,
        calendar: Optional[Iterable[Any]] = None,
        publication_lag: int = 1,
        annual: bool = False,
    ) -> pd.Series:
        """
        Euro risk-free return per period, from the euro short-term rate.

        Parameters
        ----------
        periods_per_year : int
            252 for daily bars, 12 for monthly.
        calendar : iterable of dates, optional
            Dates to align to, e.g. the trading days of a price panel. Each date takes the
            latest rate published on or before it; dates before the first observation stay NaN.
        publication_lag : int
            Calendar days between the day a rate is fixed for and its publication (1: the next
            morning). With the default, a Monday takes Friday's rate, which is both the latest
            one published by Monday's close and the rate cash earned from Friday to Monday.
        annual : bool
            Return the annual rate as a decimal (0.024 for 2.4%) instead of the per-period return.
        """
        if publication_lag < 0:
            raise ValueError("publication_lag must be >= 0; a negative lag would look into the future.")
        # Reach back far enough for the first calendar date to find a published rate.
        fetch_from = _ts(start) - pd.Timedelta(days=10 + int(publication_lag)) if start is not None else None
        percent = self.euro_short_term_rate(fetch_from, end)
        rate = (percent / 100.0) if annual else yield_to_period_return(percent, periods_per_year)
        rate = rate.rename("rf_annual" if annual else "rf")
        if publication_lag:
            rate.index = rate.index + pd.Timedelta(days=int(publication_lag))
        if calendar is None:
            return rate[rate.index >= _ts(start)] if start is not None else rate
        index = _ns_index(list(calendar) if not isinstance(calendar, (pd.Index, pd.Series, np.ndarray)) else calendar)
        index = index.unique().sort_values()
        aligned = rate.reindex(rate.index.union(index)).ffill().reindex(index)
        aligned.index.name = "date"
        return aligned


def _parse_ecb_csv(text: str, series_id: str, publication_lag: int = 0) -> pd.Series:
    """Turn the portal's ``csvdata`` answer into a Series. An empty answer is an empty window."""
    empty = pd.Series(dtype=float, name=series_id, index=pd.DatetimeIndex([], name="date"))
    if not text.strip():
        return empty
    head = text.lstrip()[:200]
    if head.startswith("<") or head.startswith("{") or "," not in text.split("\n", 1)[0]:
        raise DataSourceError(f"The ECB Data Portal did not return CSV data for series {series_id!r} (unknown series key?).")
    table = pd.read_csv(io.StringIO(text))
    if "TIME_PERIOD" not in table.columns or "OBS_VALUE" not in table.columns:
        raise DataSourceError(f"Unexpected ECB CSV layout for series {series_id!r}: no TIME_PERIOD/OBS_VALUE columns.")
    if "KEY" in table.columns and table["KEY"].nunique() > 1:
        raise DataSourceError(
            f"The key {series_id!r} matches {table['KEY'].nunique()} series; give every dimension of the key."
        )
    dates = _ns_index(pd.to_datetime(table["TIME_PERIOD"], errors="coerce"))
    values = pd.to_numeric(table["OBS_VALUE"], errors="coerce").to_numpy(dtype=float)
    keep = ~dates.isna()
    series = pd.Series(values[keep], index=dates[keep], name=series_id).sort_index()
    if publication_lag:
        series.index = series.index + pd.Timedelta(days=int(publication_lag))
    series.index.name = "date"
    return series
