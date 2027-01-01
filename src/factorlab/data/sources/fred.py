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

__all__ = [
    "FRED_CSV_URL",
    "FRED_API_URL",
    "FRED_API_KEY_ENV",
    "US_MACRO_SERIES",
    "ALFRED_MACRO_SURPRISE_SERIES",
    "FredClient",
    "yield_to_period_return",
    "parse_alfred_vintages",
]

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_API_KEY_ENV = "FRED_API_KEY"

#: Daily series behind the macro sensitivities of the risk model for US equities
#: (:func:`~factorlab.risk.characteristics.macro_sensitivities`): the 10-year Treasury yield in percent, the
#: spot price of West Texas Intermediate crude and the Federal Reserve's broad dollar index. None is revised.
US_MACRO_SERIES: Dict[str, str] = {"rate": "DGS10", "oil": "DCOILWTICO", "dollar": "DTWEXBGS"}

#: Canonical monthly revised US macro indicators for ALFRED first-release MacroFMP surprises:
#: headline CPI, industrial production, nonfarm payrolls, and retail sales.
ALFRED_MACRO_SURPRISE_SERIES: Dict[str, str] = {
    "cpi": "CPIAUCSL",
    "indpro": "INDPRO",
    "payrolls": "PAYEMS",
    "retail_sales": "RSAFS",
}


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
    Reader for FRED and ALFRED archival point-in-time series: the key-free CSV endpoint, or the
    official FRED/ALFRED JSON API when ``FRED_API_KEY`` is configured.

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
        as_of: Optional[Any] = None,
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
        as_of : date-like, optional
            When ``FRED_API_KEY`` is configured, queries ALFRED with
            ``realtime_start = realtime_end = as_of`` so values reflect the exact
            vintage known on ``as_of`` (excluding observations not yet released on ``as_of``).
        """
        if publication_lag < 0:
            raise ValueError("publication_lag must be >= 0; a negative lag would look into the future.")
        if as_of is not None and not self._api_key:
            raise DataSourceError(f"Point-in-time ALFRED vintage queries (as_of=...) require {FRED_API_KEY_ENV}.")
        if self._api_key:
            query: Dict[str, str] = {"series_id": series_id, "file_type": "json"}
            if start is not None:
                query["observation_start"] = _ts(start).strftime("%Y-%m-%d")
            if end is not None:
                query["observation_end"] = _ts(end).strftime("%Y-%m-%d")
            if as_of is not None:
                as_of_str = _ts(as_of).strftime("%Y-%m-%d")
                query["realtime_start"] = as_of_str
                query["realtime_end"] = as_of_str
            return _parse_fred_json(self._api_text(query), series_id, publication_lag)
        query = {"id": series_id}
        if start is not None:
            query["cosd"] = _ts(start).strftime("%Y-%m-%d")
        if end is not None:
            query["coed"] = _ts(end).strftime("%Y-%m-%d")
        text = self.http.get_text(f"{FRED_CSV_URL}?{urllib.parse.urlencode(query)}", max_age=self.max_age)
        return _parse_fred_csv(text, series_id, publication_lag)

    def vintages(
        self,
        series_id: str,
        start: Optional[Any] = None,
        end: Optional[Any] = None,
        realtime_start: Any = "1960-01-01",
        realtime_end: Any = "9999-12-31",
    ) -> pd.DataFrame:
        """
        Retrieve full ALFRED archival point-in-time revision history for ``series_id``
        (requires ``FRED_API_KEY``).

        Returns a DataFrame with columns ``["date", "realtime_start", "realtime_end", "value"]``
        sorted by ``(date, realtime_start)``.
        """
        if not self._api_key:
            raise DataSourceError(f"ALFRED archival vintages require {FRED_API_KEY_ENV}.")
        rt_start = "1776-07-04" if realtime_start is None else (
            realtime_start if isinstance(realtime_start, str) and realtime_start in ("1776-07-04", "9999-12-31")
            else _ts(realtime_start).strftime("%Y-%m-%d")
        )
        rt_end = "9999-12-31" if realtime_end is None else (
            realtime_end if isinstance(realtime_end, str) and realtime_end in ("1776-07-04", "9999-12-31")
            else _ts(realtime_end).strftime("%Y-%m-%d")
        )
        query: Dict[str, str] = {
            "series_id": series_id,
            "file_type": "json",
            "realtime_start": rt_start,
            "realtime_end": rt_end,
        }
        if start is not None:
            query["observation_start"] = _ts(start).strftime("%Y-%m-%d")
        if end is not None:
            query["observation_end"] = _ts(end).strftime("%Y-%m-%d")
        return parse_alfred_vintages(self._api_text(query), series_id)

    def first_release_table(
        self,
        series_id: str,
        start: Optional[Any] = None,
        end: Optional[Any] = None,
        realtime_start: Any = "1960-01-01",
    ) -> pd.DataFrame:
        """
        Build a strictly unrevised first-release vs latest-vintage summary per observation date:
        ``["date", "release_date", "first_value", "latest_value", "revision"]``.
        """
        vint = self.vintages(series_id, start=start, end=end, realtime_start=realtime_start)
        return _summarize_first_releases(vint)

    def first_release_series(
        self,
        series_id: str,
        start: Optional[Any] = None,
        end: Optional[Any] = None,
        lag_days: int = 0,
        index_by: str = "release_date",
    ) -> pd.Series:
        """
        Unrevised first-print series from ALFRED.

        When ``index_by="release_date"`` (default, strictly causal), each observation is stamped on
        its actual initial publication date ``realtime_start + lag_days`` (keep latest period when an
        initial archival backfill date contains multiple historical periods). When
        ``index_by="observation_date"``, stamps on the reference ``date``.
        """
        if lag_days < 0:
            raise ValueError("lag_days must be >= 0.")
        if index_by not in {"release_date", "observation_date"}:
            raise ValueError("index_by must be 'release_date' or 'observation_date'.")
        tbl = self.first_release_table(series_id, start=start, end=end)
        if tbl.empty:
            return pd.Series(dtype=float, name=series_id)
        if index_by == "observation_date":
            idx = _ns_index(tbl["date"]) + pd.Timedelta(days=int(lag_days))
            s = pd.Series(tbl["first_value"].to_numpy(dtype=float), index=idx, name=series_id).sort_index()
        else:
            eff_rel = np.maximum(tbl["release_date"], tbl["date"])
            idx = _ns_index(eff_rel) + pd.Timedelta(days=int(lag_days))
            s = pd.Series(tbl["first_value"].to_numpy(dtype=float), index=idx, name=series_id)
            s = s.groupby(level=0).last().sort_index()
        s.index.name = "date"
        return s

    def alfred_macro_surprises(
        self,
        series: Optional[Mapping[str, str]] = None,
        start: Optional[Any] = None,
        end: Optional[Any] = None,
        growth_lag: int = 1,
        z_window: int = 36,
        min_periods: int = 12,
        lag_days: int = 0,
    ) -> pd.DataFrame:
        """
        Compute strictly point-in-time standardized first-release macro surprises from ALFRED
        archival vintages (Orphanides 2001; Jurczenko & Teiletche 2020/2023 ``MacroFMP`` input).

        On each initial release date ``r_t`` of period ``t``, percentage change
        ``(first_value_t / vintage_as_of(r_t, t - growth_lag) - 1)`` uses ONLY the denominator
        vintage of ``t - growth_lag`` that was actually public on ``r_t`` (eliminating both
        numerator AND denominator benchmark-revision look-ahead), then standardizes against the
        trailing ``z_window`` causal releases.
        """
        chosen = dict(ALFRED_MACRO_SURPRISE_SERIES if series is None else series)
        if not chosen:
            raise ValueError("series mapping is empty.")
        if int(growth_lag) < 1 or int(z_window) < 3 or int(min_periods) < 2:
            raise ValueError("growth_lag >= 1, z_window >= 3, and min_periods >= 2 are required.")

        cols: Dict[str, pd.Series] = {}
        for name, sid in chosen.items():
            vint = self.vintages(sid, start=start, end=end)
            cols[str(name)] = _compute_pit_vintage_surprise(
                vint,
                name=str(name),
                growth_lag=int(growth_lag),
                z_window=int(z_window),
                min_periods=int(min_periods),
                lag_days=int(lag_days),
            )
        out = pd.concat(cols.values(), axis=1).sort_index() if cols else pd.DataFrame()
        out.index.name = "date"
        return out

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


def parse_alfred_vintages(text: str, series_id: str = "series") -> pd.DataFrame:
    """Parse FRED/ALFRED JSON observations into a ``(date, realtime_start, realtime_end, value)`` table."""
    cols = ["date", "realtime_start", "realtime_end", "value"]
    try:
        observations = json.loads(text)["observations"]
    except (ValueError, KeyError, TypeError) as exc:
        raise DataSourceError(f"ALFRED API did not return observations for series {series_id!r}.") from exc
    if not observations:
        return pd.DataFrame(columns=cols)
    obs_dt = pd.to_datetime([r.get("date") for r in observations], errors="coerce")
    rt_s = pd.to_datetime([r.get("realtime_start") for r in observations], errors="coerce")
    # 9999-12-31 overflows nanosecond datetime64; map open-ended active vintages to 2260-12-31
    raw_end = [("2260-12-31" if str(r.get("realtime_end", "")).startswith("9999") else r.get("realtime_end")) for r in observations]
    rt_e = pd.to_datetime(raw_end, errors="coerce")
    vals = pd.to_numeric(pd.Series([r.get("value") for r in observations], dtype=object), errors="coerce").to_numpy(dtype=float)

    df = pd.DataFrame(
        {
            "date": obs_dt,
            "realtime_start": rt_s,
            "realtime_end": rt_e,
            "value": vals,
        }
    )
    df = df.dropna(subset=["date", "realtime_start", "value"]).sort_values(
        ["date", "realtime_start"], kind="mergesort"
    ).reset_index(drop=True)
    return df


def _summarize_first_releases(vint: pd.DataFrame) -> pd.DataFrame:
    cols = ["date", "release_date", "first_value", "latest_value", "revision"]
    if vint is None or vint.empty:
        return pd.DataFrame(columns=cols)
    ordered = vint.dropna(subset=["date", "realtime_start", "value"]).sort_values(
        ["date", "realtime_start"], kind="mergesort"
    )
    first = ordered.groupby("date", sort=True).first()
    last = ordered.groupby("date", sort=True).last()
    out = pd.DataFrame(
        {
            "date": first.index,
            "release_date": first["realtime_start"].to_numpy(),
            "first_value": first["value"].to_numpy(dtype=float),
            "latest_value": last["value"].to_numpy(dtype=float),
            "revision": last["value"].to_numpy(dtype=float) - first["value"].to_numpy(dtype=float),
        }
    )
    return out.reset_index(drop=True)


def _compute_pit_vintage_surprise(
    vint: pd.DataFrame,
    name: str,
    growth_lag: int = 1,
    z_window: int = 36,
    min_periods: int = 12,
    lag_days: int = 0,
) -> pd.Series:
    """
    Point-in-time release-day macro surprise z-score from an ALFRED vintage DataFrame.
    """
    if vint is None or vint.empty:
        return pd.Series(dtype=float, name=name)
    tbl = _summarize_first_releases(vint)
    if len(tbl) <= growth_lag:
        return pd.Series(dtype=float, name=name)

    by_date = {d: sub.sort_values("realtime_start") for d, sub in vint.groupby("date", sort=False)}
    dates = tbl["date"].to_numpy()
    rel_dates = tbl["release_date"].to_numpy()
    first_vals = tbl["first_value"].to_numpy(dtype=float)

    changes = np.full(len(tbl), np.nan, dtype=float)
    stamps = []
    for i in range(growth_lag, len(tbl)):
        r_dt = pd.Timestamp(max(rel_dates[i], dates[i]))
        prev_obs_dt = pd.Timestamp(dates[i - growth_lag])
        prev_vints = by_date.get(prev_obs_dt)
        if prev_vints is None or prev_vints.empty:
            stamps.append(r_dt)
            continue
        known_prev = prev_vints[prev_vints["realtime_start"] <= r_dt]
        if known_prev.empty:
            stamps.append(r_dt)
            continue
        denom_val = float(known_prev["value"].iloc[-1])
        cur_val = float(first_vals[i])
        if np.isfinite(denom_val) and np.isfinite(cur_val):
            if abs(denom_val) > 1e-12 and denom_val > 0.0 and cur_val > 0.0:
                changes[i] = (cur_val / denom_val) - 1.0
            else:
                changes[i] = cur_val - denom_val
        stamps.append(r_dt)

    chg_s = pd.Series(
        changes[growth_lag:],
        index=_ns_index(stamps) + pd.Timedelta(days=int(lag_days)),
        name=name,
    )
    chg_s = chg_s.dropna()
    if chg_s.empty:
        return pd.Series(dtype=float, name=name)
    # Deduplicate any bulk-backfill release timestamps by taking the latest observation released on that day
    chg_s = chg_s.groupby(level=0).last().sort_index()
    # Strictly causal trailing mean/std using PRIOR releases (shift(1)) so current shock is never in its own mean/std
    prior_mean = chg_s.shift(1).rolling(int(z_window), min_periods=int(min_periods)).mean()
    prior_std = chg_s.shift(1).rolling(int(z_window), min_periods=int(min_periods)).std(ddof=1)
    z = (chg_s - prior_mean) / prior_std.where(prior_std > 1e-12)
    z = z.clip(-5.0, 5.0).dropna()
    z.name = name
    z.index.name = "date"
    return z


def _parse_fred_json(text: str, series_id: str, publication_lag: int = 0) -> pd.Series:
    try:
        observations = json.loads(text)["observations"]
    except (ValueError, KeyError, TypeError) as exc:
        raise DataSourceError(f"FRED's API did not return observations for series {series_id!r} (unknown series id?).") from exc
    dates = _ns_index(pd.to_datetime([row.get("date") for row in observations], errors="coerce"))
    values = pd.to_numeric(pd.Series([row.get("value") for row in observations], dtype=object), errors="coerce").to_numpy(dtype=float)
    keep = ~dates.isna()
    series = pd.Series(values[keep], index=dates[keep], name=series_id).sort_index()
    if series.index.has_duplicates:
        series = series.groupby(level=0).last()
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
