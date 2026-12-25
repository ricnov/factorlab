"""
FRED (Federal Reserve Bank of St. Louis): interest rates and macro series.

The public CSV download needs no API key. It always serves the **latest
vintage** of a series. That is exact for market rates (Treasury yields, the
fed funds rate), which are never revised. Series that are revised after first
publication (GDP, CPI, payrolls, PMIs) are a different matter: the value shown
for last year is not the one investors saw last year, so using them as
signals needs first-release data (ALFRED), not this module. A
``publication_lag`` is offered to at least respect the release delay.

With an API key (free, from the FRED website) in the ``FRED_API_KEY``
environment variable the same series are read from FRED's API instead. Some
networks, cloud machines among them, reach the API host and not the host of
the CSV download.
"""
from __future__ import annotations

import io
import json
import os
import urllib.parse
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Union

import numpy as np
import pandas as pd

from factorlab.data.sources._http import DataSourceError, HttpClient
from factorlab.data.universe.point_in_time import _ns_index, _ts

__all__ = ["FRED_CSV_URL", "FRED_API_URL", "FRED_API_KEY_ENV", "US_MACRO_SERIES", "FredClient", "yield_to_period_return"]

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_API_KEY_ENV = "FRED_API_KEY"

#: Daily series behind the macro sensitivities of the risk model for US equities
#: (:func:`~factorlab.risk.characteristics.macro_sensitivities`): the 10-year Treasury yield in percent, the
#: spot price of West Texas Intermediate crude and the Federal Reserve's broad dollar index. None is revised.
US_MACRO_SERIES: Dict[str, str] = {"rate": "DGS10", "oil": "DCOILWTICO", "dollar": "DTWEXBGS"}


def yield_to_period_return(annual_yield_pct: pd.Series, periods_per_year: int = 252) -> pd.Series:
    """
    Convert an annualised yield in percent into a per-period simple return.

    ``(1 + y / 100) ** (1 / periods_per_year) - 1``: a 5.00% yield is 0.0194%
    per trading day with 252 periods.
    """
    if periods_per_year < 1:
        raise ValueError("periods_per_year must be >= 1.")
    rate = pd.to_numeric(annual_yield_pct, errors="coerce") / 100.0
    return (1.0 + rate) ** (1.0 / periods_per_year) - 1.0


class FredClient:
    """
    Reader for FRED series: the key-free CSV endpoint, or the API when there is a key.

    Parameters
    ----------
    cache_dir : str, Path, False or None
        Response cache location (``None``: ``~/.cache/factorlab``).
    max_age_days : float
        Days a cached download is reused.
    http : HttpClient, optional
        Pre-configured transport.
    api_key : str, optional
        FRED API key. Defaults to the ``FRED_API_KEY`` environment variable;
        pass ``""`` to use the CSV endpoint even when the variable is set.
        FRED takes the key in the address of the request only, so the client
        keeps it out of what it stores and reports: the cache file is named
        after the address without the key, and an error names that address.
    """

    def __init__(
        self,
        cache_dir: Union[str, Path, bool, None] = None,
        max_age_days: float = 1.0,
        http: Optional[HttpClient] = None,
        api_key: Optional[str] = None,
    ):
        self.http = http or HttpClient(user_agent="python-factorlab", cache_dir=cache_dir, min_interval=0.2)
        self.max_age = float(max_age_days) * 86400.0
        self._api_key = (api_key if api_key is not None else os.environ.get(FRED_API_KEY_ENV, "")).strip()

    @property
    def uses_api(self) -> bool:
        """True when series are read from the API (there is a key), False for the CSV endpoint."""
        return bool(self._api_key)

    def _api_text(self, query: Mapping[str, str]) -> str:
        """Answer of the API for ``query``, cached and reported under the address without the key."""
        public = f"{FRED_API_URL}?{urllib.parse.urlencode(query)}"
        path = self.http.cache_path(public)
        if path is not None and self.http._is_fresh(path, self.max_age):
            return path.read_text(encoding="utf-8")
        payload, failure = b"", None
        try:
            payload = self.http.get(f"{public}&api_key={urllib.parse.quote(self._api_key, safe='')}", cache=False)
        except DataSourceError as exc:
            failure = (type(exc), getattr(exc, "status", None))
        if failure is not None:
            # raised outside the handler: the original error names the address with the key, and must not be chained
            kind, status = failure
            hint = f" Check the {FRED_API_KEY_ENV} variable." if status in (400, 401, 403) else ""
            error = kind(f"FRED's API did not answer {public} ({'HTTP ' + str(status) if status else 'no connection'}).{hint}")
            error.status = status
            raise error
        text = payload.decode("utf-8", errors="replace")
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
        return text

    def series(
        self,
        series_id: str,
        start: Optional[Any] = None,
        end: Optional[Any] = None,
        publication_lag: int = 0,
    ) -> pd.Series:
        """
        One FRED series, indexed by observation date.

        Parameters
        ----------
        series_id : str
            FRED identifier, e.g. ``"DGS3MO"`` (3-month Treasury yield),
            ``"DFF"`` (effective fed funds rate), ``"DGS10"``.
        start, end : date-like, optional
            Observation window.
        publication_lag : int
            Calendar days added to every date, so that an observation is only
            visible once it had been published. Leave at 0 for daily market
            rates; use the release delay for monthly or quarterly statistics.
        """
        if publication_lag < 0:
            raise ValueError("publication_lag must be >= 0; a negative lag would look into the future.")
        if self._api_key:
            query = {"series_id": series_id, "file_type": "json"}
            if start is not None:
                query["observation_start"] = _ts(start).strftime("%Y-%m-%d")
            if end is not None:
                query["observation_end"] = _ts(end).strftime("%Y-%m-%d")
            return _parse_fred_json(self._api_text(query), series_id, publication_lag)
        query = {"id": series_id}
        if start is not None:
            query["cosd"] = _ts(start).strftime("%Y-%m-%d")
        if end is not None:
            query["coed"] = _ts(end).strftime("%Y-%m-%d")
        text = self.http.get_text(f"{FRED_CSV_URL}?{urllib.parse.urlencode(query)}", max_age=self.max_age)
        return _parse_fred_csv(text, series_id, publication_lag)

    def frame(self, series_ids: Iterable[str], start: Optional[Any] = None, end: Optional[Any] = None) -> pd.DataFrame:
        """Several series side by side (outer-joined on date, no filling)."""
        columns = [self.series(s, start, end) for s in series_ids]
        return pd.concat(columns, axis=1).sort_index() if columns else pd.DataFrame()

    def macro_levels(
        self,
        start: Optional[Any] = None,
        end: Optional[Any] = None,
        series: Optional[Mapping[str, str]] = None,
    ) -> pd.DataFrame:
        """
        Levels of the macro series the risk model's sensitivities are measured on.

        Parameters
        ----------
        start, end : date-like, optional
            Observation window. Start a year before the first date the
            sensitivities are needed for: they are estimated on a year of
            returns.
        series : mapping, optional
            Column name to FRED identifier. Default :data:`US_MACRO_SERIES`:
            ``rate`` (10-year Treasury yield, percent), ``oil`` (West Texas
            Intermediate, dollars a barrel) and ``dollar`` (broad dollar
            index). Other daily series work the same way, for example
            ``{"inflation": "T10YIE", "credit": "BAA10Y"}``; FRED keeps only
            three years of the ICE BofA credit spreads.

        Returns
        -------
        pd.DataFrame
            Indexed by observation date, one column per name, as published
            (no filling). Give it to
            :func:`~factorlab.risk.characteristics.macro_shocks` with the
            dates of the panel.
        """
        chosen = dict(US_MACRO_SERIES if series is None else series)
        if not chosen:
            raise ValueError("series is empty.")
        columns = [self.series(series_id, start, end).rename(name) for name, series_id in chosen.items()]
        frame = pd.concat(columns, axis=1).sort_index()
        frame.index.name = "date"
        return frame

    def risk_free_rate(
        self,
        start: Optional[Any] = None,
        end: Optional[Any] = None,
        series_id: str = "DGS3MO",
        periods_per_year: int = 252,
        calendar: Optional[Iterable[Any]] = None,
    ) -> pd.Series:
        """
        Per-period risk-free return from a Treasury yield.

        Parameters
        ----------
        series_id : str
            An annualised yield in percent. ``"DGS3MO"`` (3-month constant
            maturity, from 1981) by default; ``"DTB3"`` goes back to 1954.
        periods_per_year : int
            252 for daily bars, 12 for monthly.
        calendar : iterable of dates, optional
            Dates to align to, e.g. the trading days of a price panel. Each
            date takes the latest yield published on or before it (bond-market
            holidays inherit the previous day's yield); dates before the first
            observation stay NaN.
        """
        yields = self.series(series_id, start, end).dropna()
        rate = yield_to_period_return(yields, periods_per_year).rename("rf")
        if calendar is None:
            return rate
        index = _ns_index(list(calendar) if not isinstance(calendar, (pd.Index, pd.Series, np.ndarray)) else calendar)
        index = index.unique().sort_values()
        aligned = rate.reindex(rate.index.union(index)).ffill().reindex(index)
        aligned.index.name = "date"
        return aligned


def _parse_fred_json(text: str, series_id: str, publication_lag: int = 0) -> pd.Series:
    try:
        observations = json.loads(text)["observations"]
    except (ValueError, KeyError, TypeError) as exc:
        raise DataSourceError(f"FRED's API did not return observations for series {series_id!r} (unknown series id?).") from exc
    dates = _ns_index(pd.to_datetime([row.get("date") for row in observations], errors="coerce"))
    values = pd.to_numeric(pd.Series([row.get("value") for row in observations], dtype=object), errors="coerce").to_numpy(dtype=float)
    keep = ~dates.isna()
    series = pd.Series(values[keep], index=dates[keep], name=series_id).sort_index()
    if publication_lag:
        series.index = series.index + pd.Timedelta(days=int(publication_lag))
    series.index.name = "date"
    return series


def _parse_fred_csv(text: str, series_id: str, publication_lag: int = 0) -> pd.Series:
    head = text.lstrip()[:200].lower()
    if not text.strip() or head.startswith("<") or "," not in text.split("\n", 1)[0]:
        raise DataSourceError(f"FRED did not return CSV data for series {series_id!r} (unknown series id?).")
    table = pd.read_csv(io.StringIO(text), na_values=[".", ""], keep_default_na=True)
    if table.shape[1] < 2:
        raise DataSourceError(f"Unexpected FRED CSV layout for series {series_id!r}.")
    # The date column has been called DATE and observation_date; take it by position.
    dates = _ns_index(pd.to_datetime(table.iloc[:, 0], errors="coerce"))
    value_column = series_id if series_id in table.columns else table.columns[1]
    values = pd.to_numeric(table[value_column], errors="coerce").to_numpy(dtype=float)
    keep = ~dates.isna()
    series = pd.Series(values[keep], index=dates[keep], name=series_id).sort_index()
    if publication_lag:
        series.index = series.index + pd.Timedelta(days=int(publication_lag))
    series.index.name = "date"
    return series
