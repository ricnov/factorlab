"""
Finnhub Stock API (https://finnhub.io): free-tier consensus EPS surprises,
analyst recommendation trends, SEC Form 4 insider sentiment (MSPR), and live quotes.

Why Finnhub is integrated in FactorLab's free-tier data layer:

* **Generous free-tier rate limit:** 60 API calls per minute (``min_interval=1.05s``),
  capable of refreshing a 50-stock universe in under a minute.
* **Orthogonal non-price / non-statement alpha channels (free tier, US equities):**
  1. ``/stock/insider-sentiment`` — Monthly Share Purchase Ratio (``mspr`` in
     ``[-100, 100]``) and net insider share ``change`` aggregated from SEC Form 4
     filings across up to 10 years of monthly history (Lakonishok and Lee 2001,
     *RFS*; Cohen, Malloy and Pomorski 2012, *JF*).
  2. ``/stock/earnings`` — Quarterly actual EPS versus Wall Street consensus
     estimate (``actual``, ``estimate``, ``surprise``, ``surprisePercent``,
     ``period``).
  3. ``/stock/recommendation`` — Monthly analyst rating distribution
     (``strongBuy``, ``buy``, ``hold``, ``sell``, ``strongSell``).
  4. ``/quote`` — Real-time / latest session quote (``c``, ``pc``, ``h``, ``l``,
     ``o``, ``t``) for cross-source bad-tick verification alongside Tiingo and Massive.

Point-in-time & local snapshot archive discipline
-------------------------------------------------
* Authentication uses the ``X-Finnhub-Token`` HTTP header exclusively so the
  ``FINNHUB_API_KEY`` secret never enters URLs, cache filenames, or error strings.
* Because free-tier ``/stock/earnings`` and ``/stock/recommendation`` return
  rolling trailing windows (typically 4 quarters / recent months), :class:`FinnhubClient`
  maintains an optional append-only local point-in-time snapshot archive under
  ``cache_dir / "pit_archive"`` so daily practitioner runs accumulate deep
  point-in-time history automatically without ever back-filling future snapshots
  onto historical dates:
  - Monthly insider ``mspr`` for ``(year, month)`` becomes available on
    ``MonthEnd(year, month) + insider_lag_bdays`` (default ``10`` business days,
    covering the 2-business-day SEC Form 4 filing window with a conservative margin).
  - Monthly recommendation buckets ``period`` (stamped ``YYYY-MM-01`` by Finnhub
    for the whole month) become available on ``MonthEnd(period) + recommendation_lag_bdays``
    (default ``3`` business days after month-end, never on the 1st of that month).
  - Quarterly consensus EPS surprises for fiscal ``period`` become available on the
    first ``earnings_announcement == 1`` session in ``[period + 12d, period + 120d]``
    (plus ``earnings_lag_bdays``), or conservatively ``period + fallback_earnings_lag_days``
    (default ``90`` calendar days, covering the SEC Form 10-K Q4 deadline) when exact
    announcement flags are absent.
"""
from __future__ import annotations

import json
import os
import urllib.parse
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.data.sources._http import DataQuotaError, DataSourceError, HttpClient
from factorlab.data.universe.point_in_time import _ns_index, _ts

__all__ = [
    "FINNHUB_API_KEY_ENV",
    "FINNHUB_API_URL",
    "FINNHUB_PANEL_COLUMNS",
    "FinnhubClient",
    "parse_finnhub_earnings",
    "parse_finnhub_recommendations",
    "parse_finnhub_insider_sentiment",
    "finnhub_pit_panel",
]

FINNHUB_API_KEY_ENV = "FINNHUB_API_KEY"
FINNHUB_API_URL = "https://finnhub.io/api/v1"

FINNHUB_PANEL_COLUMNS: Tuple[str, ...] = (
    "finnhub_insider_mspr",
    "finnhub_analyst_consensus",
    "finnhub_analyst_revision",
    "finnhub_analyst_dispersion",
    "finnhub_analyst_breadth",
    "finnhub_eps_surprise_pct",
)


def parse_finnhub_earnings(payload: Any) -> pd.DataFrame:
    """
    Parse ``/stock/earnings`` JSON list into a sorted quarterly EPS surprise frame.

    Columns: ``period``, ``year``, ``quarter``, ``actual``, ``estimate``,
    ``surprise``, ``surprise_pct``.
    """
    cols = ["period", "year", "quarter", "actual", "estimate", "surprise", "surprise_pct"]
    empty = pd.DataFrame(columns=cols)
    if payload is None:
        return empty
    if isinstance(payload, (str, bytes)):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise DataSourceError("Finnhub earnings response is not valid JSON.") from exc
    if isinstance(payload, dict):
        if "error" in payload:
            raise DataSourceError(f"Finnhub answered: {str(payload['error'])[:240]}")
        payload = payload.get("data", [])
    if not isinstance(payload, list) or len(payload) == 0:
        return empty
    raw = pd.DataFrame(payload)
    if "period" not in raw.columns:
        raise DataSourceError(f"Finnhub earnings response lacks 'period' column (got {list(raw.columns)}).")
    actual = pd.to_numeric(raw.get("actual"), errors="coerce").astype(float)
    estimate = pd.to_numeric(raw.get("estimate"), errors="coerce").astype(float)
    surprise_raw = pd.to_numeric(raw.get("surprise"), errors="coerce").astype(float)
    surprise_pct_raw = pd.to_numeric(raw.get("surprisePercent"), errors="coerce").astype(float)
    both_fin = actual.notna() & estimate.notna()
    surprise = np.where(both_fin, actual - estimate, surprise_raw)
    denom = np.maximum(estimate.abs(), 0.05)
    # Use |estimate| denominator (floored at $0.05) whenever actual & estimate are finite so beats on
    # negative or zero consensus EPS estimates never invert sign (Finnhub's raw surprisePercent divides by signed estimate).
    calc_pct = ((actual - estimate) / denom) * 100.0
    use_raw_pct = both_fin & (estimate >= 0.05) & surprise_pct_raw.notna() & (np.sign(surprise_pct_raw) == np.sign(actual - estimate))
    surprise_pct = np.where(use_raw_pct, surprise_pct_raw, np.where(both_fin, calc_pct, surprise_pct_raw))
    out = pd.DataFrame(
        {
            "period": pd.to_datetime(raw["period"], errors="coerce").dt.tz_localize(None),
            "year": pd.to_numeric(raw.get("year"), errors="coerce"),
            "quarter": pd.to_numeric(raw.get("quarter"), errors="coerce"),
            "actual": actual,
            "estimate": estimate,
            "surprise": surprise,
            "surprise_pct": surprise_pct,
        }
    )
    out = out.dropna(subset=["period"]).sort_values("period", kind="mergesort")
    out = out.drop_duplicates(subset=["period"], keep="last").reset_index(drop=True)
    return out[cols]


def _compute_rec_dispersion_and_breadth(
    sb: np.ndarray,
    b: np.ndarray,
    h: np.ndarray,
    s: np.ndarray,
    ss: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(total_analysts, consensus_score, rating_dispersion, bull_breadth)`` from 5-tier counts."""
    tot = sb + b + h + s + ss
    safe_tot = np.where(tot > 0.0, tot, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        score = np.where(tot > 0.0, (2.0 * sb + b - s - 2.0 * ss) / safe_tot, np.nan)
        e_r2 = np.where(tot > 0.0, (4.0 * sb + b + s + 4.0 * ss) / safe_tot, np.nan)
        var_r = np.maximum(e_r2 - score * score, 0.0)
        # Require >= 3 covering analysts so single/dual-analyst counts do not fabricate zero/binary dispersion
        dispersion = np.where(tot >= 3.0, np.sqrt(var_r), np.nan)
        bull_breadth = np.where(tot > 0.0, (sb + b - s - ss) / safe_tot, np.nan)
    return tot, score, dispersion, bull_breadth


def parse_finnhub_recommendations(payload: Any) -> pd.DataFrame:
    """
    Parse ``/stock/recommendation`` JSON list into a monthly analyst consensus & dispersion table.

    Computes ``total_analysts``, ``consensus_score`` in ``[-2.0, +2.0]``,
    ``rating_dispersion`` (cross-analyst rating standard deviation in ``[0.0, 2.0]`` when
    ``total_analysts >= 3``, after Diether, Malloy & Scherbina 2002, *JF*), and
    ``bull_breadth`` ``(strong_buy + buy - sell - strong_sell) / total_analysts`` in ``[-1.0, +1.0]``.
    """
    cols = [
        "period",
        "strong_buy",
        "buy",
        "hold",
        "sell",
        "strong_sell",
        "total_analysts",
        "consensus_score",
        "rating_dispersion",
        "bull_breadth",
    ]
    empty = pd.DataFrame(columns=cols)
    if payload is None:
        return empty
    if isinstance(payload, (str, bytes)):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise DataSourceError("Finnhub recommendation response is not valid JSON.") from exc
    if isinstance(payload, dict):
        if "error" in payload:
            raise DataSourceError(f"Finnhub answered: {str(payload['error'])[:240]}")
        payload = payload.get("data", [])
    if not isinstance(payload, list) or len(payload) == 0:
        return empty
    raw = pd.DataFrame(payload)
    if "period" not in raw.columns:
        raise DataSourceError(f"Finnhub recommendation response lacks 'period' column (got {list(raw.columns)}).")
    sb = pd.to_numeric(raw.get("strongBuy", 0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    b = pd.to_numeric(raw.get("buy", 0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    h = pd.to_numeric(raw.get("hold", 0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    s = pd.to_numeric(raw.get("sell", 0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    ss = pd.to_numeric(raw.get("strongSell", 0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    tot, score, disp, breadth = _compute_rec_dispersion_and_breadth(sb, b, h, s, ss)
    out = pd.DataFrame(
        {
            "period": pd.to_datetime(raw["period"], errors="coerce").dt.tz_localize(None),
            "strong_buy": sb,
            "buy": b,
            "hold": h,
            "sell": s,
            "strong_sell": ss,
            "total_analysts": tot,
            "consensus_score": score,
            "rating_dispersion": disp,
            "bull_breadth": breadth,
        }
    )
    out = out.dropna(subset=["period"]).sort_values("period", kind="mergesort")
    out = out.drop_duplicates(subset=["period"], keep="last").reset_index(drop=True)
    return out[cols]


def parse_finnhub_insider_sentiment(payload: Any) -> pd.DataFrame:
    """
    Parse ``/stock/insider-sentiment`` JSON payload into a monthly Form 4 MSPR table.

    Columns: ``month_end``, ``year``, ``month``, ``change``, ``mspr``.
    """
    cols = ["month_end", "year", "month", "change", "mspr"]
    empty = pd.DataFrame(columns=cols)
    if payload is None:
        return empty
    if isinstance(payload, (str, bytes)):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise DataSourceError("Finnhub insider-sentiment response is not valid JSON.") from exc
    if isinstance(payload, dict):
        if "error" in payload:
            raise DataSourceError(f"Finnhub answered: {str(payload['error'])[:240]}")
        rows = payload.get("data", [])
    elif isinstance(payload, list):
        rows = payload
    else:
        return empty
    if not isinstance(rows, list) or len(rows) == 0:
        return empty
    raw = pd.DataFrame(rows)
    if not {"year", "month"}.issubset(raw.columns):
        raise DataSourceError(f"Finnhub insider-sentiment lacks 'year'/'month' columns (got {list(raw.columns)}).")
    years = pd.to_numeric(raw["year"], errors="coerce")
    months = pd.to_numeric(raw["month"], errors="coerce")
    valid = years.notna() & months.notna() & (months >= 1) & (months <= 12)
    if not valid.any():
        return empty
    raw = raw.loc[valid].copy()
    ym_str = [f"{int(y):04d}-{int(m):02d}-01" for y, m in zip(years[valid], months[valid])]
    month_end = pd.to_datetime(ym_str) + pd.offsets.MonthEnd(0)
    out = pd.DataFrame(
        {
            "month_end": month_end,
            "year": years[valid].astype(int).to_numpy(),
            "month": months[valid].astype(int).to_numpy(),
            "change": pd.to_numeric(raw.get("change"), errors="coerce").astype(float).to_numpy(),
            "mspr": pd.to_numeric(raw.get("mspr"), errors="coerce").astype(float).to_numpy(),
        }
    )
    out = out.sort_values("month_end", kind="mergesort").drop_duplicates(subset=["month_end"], keep="last").reset_index(drop=True)
    return out[cols]


class FinnhubClient:
    """
    Free-tier Finnhub API client (60 calls/min) with header auth and append-only PIT archiving.

    Parameters
    ----------
    api_key : str, optional
        Defaults to the ``FINNHUB_API_KEY`` environment variable. Passed strictly via
        the ``X-Finnhub-Token`` HTTP header (never in URLs).
    cache_dir : str, Path, False or None
        Cache directory (``None`` -> ``~/.cache/factorlab/finnhub``).
    max_age_days : float
        Days cached responses are reused (default ``1.0``).
    calls_per_minute : int, optional
        Sliding 60-second request cap (default ``55``, safely inside Finnhub's 60 req/min free allowance).
    min_interval : float
        Minimum seconds between live requests (default ``0.05``).
    http : HttpClient, optional
        Injected HTTP transport for offline tests.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        cache_dir: Union[str, Path, bool, None] = None,
        max_age_days: float = 1.0,
        calls_per_minute: Optional[int] = 55,
        min_interval: float = 0.05,
        http: Optional[HttpClient] = None,
    ) -> None:
        key = (api_key if api_key is not None else os.environ.get(FINNHUB_API_KEY_ENV, "")).strip()
        if not key and http is None:
            raise DataSourceError(
                f"Finnhub requires an API key: set {FINNHUB_API_KEY_ENV} (free account at https://finnhub.io/register) "
                "or pass api_key=..."
            )
        from factorlab.data.sources._http import default_cache_dir

        self._api_key = key
        if cache_dir is None:
            self._cache_root: Optional[Path] = default_cache_dir() / "finnhub"
            resolved_cache: Union[str, Path, bool, None] = self._cache_root
        elif cache_dir is False:
            self._cache_root = None
            resolved_cache = False
        else:
            self._cache_root = Path(cache_dir)
            resolved_cache = self._cache_root
        self.max_age = float(max_age_days) * 86400.0
        rl = (int(calls_per_minute), 60.0) if calls_per_minute is not None else None
        self.http = http or HttpClient(
            user_agent="python-factorlab",
            cache_dir=resolved_cache,
            min_interval=float(min_interval),
            rate_limit=rl,
            timeout=20.0,
        )

    def _headers(self) -> Dict[str, str]:
        return {"X-Finnhub-Token": self._api_key} if self._api_key else {}

    def _get_json(self, endpoint: str, params: Mapping[str, Any], max_age: Optional[float] = None) -> Any:
        url = f"{FINNHUB_API_URL}/{endpoint.lstrip('/')}?{urllib.parse.urlencode(params)}"
        try:
            payload = self.http.get_json(url, headers=self._headers(), max_age=self.max_age if max_age is None else max_age)
        except DataSourceError as exc:
            msg = str(exc).lower()
            if "429" in msg or "API limit" in str(exc) or "rate limit" in msg:
                raise DataQuotaError(f"Finnhub rate limit reached: {exc}") from exc
            raise
        if isinstance(payload, dict) and "error" in payload:
            err = str(payload["error"])
            if "limit" in err.lower() or "429" in err:
                raise DataQuotaError(f"Finnhub rate limit reached: {err}")
            raise DataSourceError(f"Finnhub error on {endpoint}: {err}")
        return payload

    def _merge_pit_archive(self, kind: str, symbol: str, fresh: pd.DataFrame, key_col: str) -> pd.DataFrame:
        """
        Append newly observed records into local ``pit_archive`` while preserving first-observed
        finite historical snapshots (so retroactive vendor revisions never overwrite prior PIT observations).
        """
        if self._cache_root is None:
            return fresh
        clean_sym = "".join(ch for ch in str(symbol).upper() if ch.isalnum() or ch in ("_", "-", "."))
        if not clean_sym:
            return fresh
        arch_dir = self._cache_root / "pit_archive" / kind
        arch_file = arch_dir / f"{clean_sym}.csv"
        old = pd.DataFrame()
        if arch_file.exists():
            try:
                old = pd.read_csv(arch_file)
                if key_col in old.columns:
                    old[key_col] = pd.to_datetime(old[key_col], errors="coerce").dt.tz_localize(None)
            except Exception:
                old = pd.DataFrame()

        today_utc = pd.Timestamp.now("UTC").strftime("%Y-%m-%d")
        out_cols = list(fresh.columns) if not fresh.empty else [c for c in old.columns if c != "observed_date"]
        val_cols = [c for c in out_cols if c not in (key_col, "year", "month", "quarter", "observed_date")]

        if fresh.empty and not old.empty:
            clean_old = old.dropna(subset=[key_col]).sort_values(key_col, kind="mergesort").reset_index(drop=True)
            return clean_old[[c for c in out_cols if c in clean_old.columns]]

        fresh_stamped = fresh.copy()
        if not fresh_stamped.empty and "observed_date" not in fresh_stamped.columns:
            fresh_stamped["observed_date"] = today_utc

        if not old.empty and not fresh_stamped.empty:
            old_stamped = old.dropna(subset=[key_col]).copy()
            if "observed_date" not in old_stamped.columns:
                old_stamped["observed_date"] = today_utc
            # Keep first-observed rows wherever old already carries at least one finite value column;
            # only allow fresh to replace rows whose value columns were previously all-NaN.
            if val_cols and all(c in old_stamped.columns for c in val_cols):
                old_finite = old_stamped[val_cols].apply(pd.to_numeric, errors="coerce").notna().any(axis=1)
                old_keep = old_stamped.loc[old_finite]
                old_nan = old_stamped.loc[~old_finite]
                merged = pd.concat([old_keep, fresh_stamped, old_nan], ignore_index=True)
            else:
                merged = pd.concat([old_stamped, fresh_stamped], ignore_index=True)
            merged[key_col] = pd.to_datetime(merged[key_col], errors="coerce").dt.tz_localize(None)
            merged = (
                merged.dropna(subset=[key_col])
                .drop_duplicates(subset=[key_col], keep="first")
                .sort_values(key_col, kind="mergesort")
                .reset_index(drop=True)
            )
        else:
            merged = fresh_stamped

        if not merged.empty:
            try:
                arch_dir.mkdir(parents=True, exist_ok=True)
                merged.to_csv(arch_file, index=False)
            except OSError:
                pass
        ret = merged[[c for c in out_cols if c in merged.columns]].copy()
        if "observed_date" in merged.columns:
            ret.attrs["observed_dates"] = dict(zip(merged[key_col], merged["observed_date"]))
        return ret

    def earnings_surprises(self, symbol: str, limit: Optional[int] = None) -> pd.DataFrame:
        """Quarterly actual vs consensus EPS surprises for ``symbol`` (merged with local PIT archive)."""
        sym = str(symbol).strip().upper()
        params: Dict[str, Any] = {"symbol": sym}
        if limit is not None:
            params["limit"] = int(limit)
        fresh = parse_finnhub_earnings(self._get_json("stock/earnings", params))
        return self._merge_pit_archive("earnings", sym, fresh, key_col="period")

    def recommendation_trends(self, symbol: str) -> pd.DataFrame:
        """Monthly analyst recommendation counts and consensus score for ``symbol`` (merged with PIT archive)."""
        sym = str(symbol).strip().upper()
        fresh = parse_finnhub_recommendations(self._get_json("stock/recommendation", {"symbol": sym}))
        return self._merge_pit_archive("recommendations", sym, fresh, key_col="period")

    def insider_sentiment(
        self,
        symbol: str,
        start: Any = "2015-01-01",
        end: Optional[Any] = None,
    ) -> pd.DataFrame:
        """Monthly SEC Form 4 Share Purchase Ratio (``mspr``) and net share ``change`` for ``symbol``."""
        sym = str(symbol).strip().upper()
        start_str = _ts(start).strftime("%Y-%m-%d")
        end_str = (_ts(end) if end is not None else pd.Timestamp.today().normalize()).strftime("%Y-%m-%d")
        payload = self._get_json("stock/insider-sentiment", {"symbol": sym, "from": start_str, "to": end_str})
        fresh = parse_finnhub_insider_sentiment(payload)
        return self._merge_pit_archive("insider_sentiment", sym, fresh, key_col="month_end")

    def quote(self, symbol: str, max_age: float = 300.0) -> Dict[str, Any]:
        """
        Latest Finnhub quote for ``symbol``.

        Returns normalized keys ``symbol``, ``close`` (``c``), ``prev_close`` (``pc``),
        ``open`` (``o``), ``high`` (``h``), ``low`` (``l``), and ``date`` (US market
        session ``pd.Timestamp`` converted in ``America/New_York`` from UNIX ``t`` so
        post-close 16:00–20:00 ET quotes never roll forward to the next UTC calendar day).
        """
        sym = str(symbol).strip().upper()
        raw = self._get_json("quote", {"symbol": sym}, max_age=float(max_age))
        if not isinstance(raw, dict):
            raise DataSourceError(f"Unexpected Finnhub quote payload for {sym!r}.")
        ts_unix = pd.to_numeric(raw.get("t"), errors="coerce")
        dt = (
            pd.to_datetime(float(ts_unix), unit="s", utc=True)
            .tz_convert("America/New_York")
            .tz_localize(None)
            .normalize()
            if pd.notna(ts_unix) and float(ts_unix) > 0
            else pd.NaT
        )
        return {
            "symbol": sym,
            "close": float(pd.to_numeric(raw.get("c"), errors="coerce")),
            "prev_close": float(pd.to_numeric(raw.get("pc"), errors="coerce")),
            "open": float(pd.to_numeric(raw.get("o"), errors="coerce")),
            "high": float(pd.to_numeric(raw.get("h"), errors="coerce")),
            "low": float(pd.to_numeric(raw.get("l"), errors="coerce")),
            "date": dt,
        }


def _step_series_on_sessions(
    sessions: pd.DatetimeIndex,
    avail_dates: pd.DatetimeIndex,
    values: np.ndarray,
    max_stale_bdays: int,
) -> np.ndarray:
    """
    Place ``values`` onto ``sessions`` strictly on or after ``avail_dates``, expiring after ``max_stale_bdays``.
    """
    out = np.full(len(sessions), np.nan, dtype=float)
    if len(sessions) == 0 or len(avail_dates) == 0:
        return out
    finite = np.isfinite(values) & avail_dates.notna()
    if not finite.any():
        return out
    ad = pd.DatetimeIndex(avail_dates[finite])
    vals = np.asarray(values[finite], dtype=float)
    order = np.argsort(ad.asi8, kind="mergesort")
    ad = ad[order]
    vals = vals[order]
    # Deduplicate same availability date keeping latest record
    keep_last = np.r_[ad.asi8[1:] != ad.asi8[:-1], True]
    ad = ad[keep_last]
    vals = vals[keep_last]

    starts = sessions.searchsorted(ad, side="left")
    for k, pos in enumerate(starts):
        if pos >= len(sessions):
            continue
        stop = min(pos + int(max_stale_bdays), len(sessions))
        if k + 1 < len(starts):
            stop = min(stop, int(starts[k + 1]))
        if stop > pos:
            out[pos:stop] = vals[k]
    return out


def finnhub_pit_panel(
    client: FinnhubClient,
    tickers: Iterable[str],
    sessions: Iterable[Any],
    earnings_announcements: Optional[pd.Series] = None,
    insider_lag_bdays: int = 10,
    recommendation_lag_bdays: int = 3,
    earnings_lag_bdays: int = 1,
    fallback_earnings_lag_days: int = 90,
    max_requests: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Build a strictly point-in-time ``(date, ticker)`` panel of Finnhub signals.

    Parameters
    ----------
    client : FinnhubClient
        Configured Finnhub client.
    tickers : iterable of str
        Equities to query.
    sessions : iterable of date-like
        Sorted trading dates of the equity panel.
    earnings_announcements : pd.Series, optional
        Optional ``(date, ticker)`` 0/1 earnings reaction-session flags (from SEC 8-K
        Item 2.02). When provided, a quarterly consensus EPS surprise for fiscal period
        ``P`` becomes active on ``announcement_session + earnings_lag_bdays`` for the
        first announcement in ``[P + 12d, P + 120d]``; when unmatched (e.g. an ``--as-of``
        evaluation date prior to the 8-K release), ``P + max(fallback_earnings_lag_days, 90)``
        is required so pre-announcement leakage is impossible.
    insider_lag_bdays : int
        Business days after month-end before Form 4 monthly MSPR is usable (default ``10``).
    recommendation_lag_bdays : int
        Business days after month-end before a monthly recommendation bucket is usable (default ``3``).
    earnings_lag_bdays : int
        Extra business-day lag after announcement date (default ``1``).
    fallback_earnings_lag_days : int
        Conservative calendar-day lag after fiscal period end when exact announcement date is unknown
        (default ``90``, covering the SEC Form 10-K Q4 deadline).
    max_requests : int, optional
        Optional cap on live HTTP requests spent across the universe.

    Returns
    -------
    (panel_df, info_dict)
        ``panel_df`` is indexed by ``(date, ticker)`` with :data:`FINNHUB_PANEL_COLUMNS`.
    """
    if insider_lag_bdays < 0 or recommendation_lag_bdays < 0 or earnings_lag_bdays < 0 or fallback_earnings_lag_days < 1:
        raise ValueError("Publication lags must be non-negative (and fallback_earnings_lag_days >= 1).")

    sess = _ns_index(pd.DatetimeIndex(pd.to_datetime(list(sessions))).tz_localize(None)).unique().sort_values()
    clean_tickers = [str(t).strip().upper() for t in dict.fromkeys(tickers) if str(t).strip()]
    full_idx = pd.MultiIndex.from_product([sess, clean_tickers], names=["date", "ticker"])
    empty = pd.DataFrame(np.nan, index=full_idx, columns=list(FINNHUB_PANEL_COLUMNS), dtype=float)
    info: Dict[str, Any] = {
        "tickers_queried": 0,
        "tickers_with_insider": 0,
        "tickers_with_recommendations": 0,
        "tickers_with_earnings": 0,
        "requests_spent": 0,
        "quota_stopped": False,
        "errors": [],
    }
    if len(sess) == 0 or len(clean_tickers) == 0:
        return empty, info

    ann_by_ticker: Dict[str, pd.DatetimeIndex] = {}
    if earnings_announcements is not None and not earnings_announcements.empty:
        pos_ann = earnings_announcements[earnings_announcements.fillna(0.0) > 0.0]
        for sym, grp in pos_ann.groupby(level=1):
            ann_by_ticker[str(sym).upper()] = _ns_index(pd.DatetimeIndex(grp.index.get_level_values(0))).sort_values()

    start_dt = sess[0] - pd.Timedelta(days=400)
    end_dt = sess[-1]
    before_reqs = int(getattr(client.http, "n_requests", 0) or 0)

    mspr_blocks: Dict[str, np.ndarray] = {}
    cons_blocks: Dict[str, np.ndarray] = {}
    rev_blocks: Dict[str, np.ndarray] = {}
    disp_blocks: Dict[str, np.ndarray] = {}
    breadth_blocks: Dict[str, np.ndarray] = {}
    eps_blocks: Dict[str, np.ndarray] = {}

    for sym in clean_tickers:
        spent = max(int(getattr(client.http, "n_requests", 0) or 0) - before_reqs, 0)
        if max_requests is not None and spent >= int(max_requests):
            info["quota_stopped"] = True
            break
        info["tickers_queried"] += 1

        # 1. Insider Sentiment (10-year monthly history on free tier; omits zero-filing months!)
        try:
            ins = client.insider_sentiment(sym, start=start_dt, end=end_dt)
            if not ins.empty:
                ins_me = pd.DatetimeIndex(ins["month_end"])
                avail_ins = ins_me + pd.offsets.BDay(int(insider_lag_bdays))
                # Trailing 3-calendar-month smoothed MSPR (Lakonishok & Lee 2001 quarterly insider window;
                # computed on calendar year*12+month rather than row offsets because Finnhub omits inactive months)
                ins_ym = (ins_me.year * 12 + ins_me.month).to_numpy(dtype=int)
                raw_mspr = ins["mspr"].to_numpy(dtype=float)
                mspr_3m = np.full(len(raw_mspr), np.nan, dtype=float)
                for i_m in range(len(raw_mspr)):
                    in_3m = (ins_ym <= ins_ym[i_m]) & (ins_ym >= ins_ym[i_m] - 2) & np.isfinite(raw_mspr)
                    if in_3m.any():
                        mspr_3m[i_m] = float(np.mean(raw_mspr[in_3m]))
                arr = _step_series_on_sessions(sess, avail_ins, mspr_3m, max_stale_bdays=126)
                if np.isfinite(arr).any():
                    mspr_blocks[sym] = arr
                    info["tickers_with_insider"] += 1
        except DataQuotaError as exc:
            info["quota_stopped"] = True
            info["errors"].append(f"insider {sym}: {exc}")
            break
        except Exception as exc:
            info["errors"].append(f"insider {sym}: {type(exc).__name__}: {str(exc)[:120]}")

        # 2. Analyst Recommendation Trends (consensus, dispersion, breadth & calendar-month revisions)
        spent = max(int(getattr(client.http, "n_requests", 0) or 0) - before_reqs, 0)
        if max_requests is not None and spent >= int(max_requests):
            info["quota_stopped"] = True
            break
        try:
            rec = client.recommendation_trends(sym)
            if not rec.empty:
                rec_per = pd.DatetimeIndex(rec["period"])
                # Bucket `YYYY-MM-01` represents recommendations through the end of that month
                avail_rec = (rec_per + pd.offsets.MonthEnd(0)) + pd.offsets.BDay(
                    int(recommendation_lag_bdays)
                )
                c_scores = rec["consensus_score"].to_numpy(dtype=float)
                arr_c = _step_series_on_sessions(sess, avail_rec, c_scores, max_stale_bdays=90)
                if np.isfinite(arr_c).any():
                    cons_blocks[sym] = arr_c
                    info["tickers_with_recommendations"] += 1

                # Derive rating_dispersion and bull_breadth on-the-fly for any legacy pit_archive or mock rows
                has_counts = {"strong_buy", "buy", "hold", "sell", "strong_sell"}.issubset(rec.columns)
                if has_counts:
                    _, _, calc_d, calc_b = _compute_rec_dispersion_and_breadth(
                        pd.to_numeric(rec["strong_buy"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
                        pd.to_numeric(rec["buy"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
                        pd.to_numeric(rec["hold"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
                        pd.to_numeric(rec["sell"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
                        pd.to_numeric(rec["strong_sell"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
                    )
                else:
                    calc_d = np.full(len(c_scores), np.nan, dtype=float)
                    calc_b = np.full(len(c_scores), np.nan, dtype=float)
                if "rating_dispersion" in rec.columns:
                    raw_d = pd.to_numeric(rec["rating_dispersion"], errors="coerce").to_numpy(dtype=float)
                    d_scores = np.where(np.isfinite(raw_d), raw_d, calc_d)
                else:
                    d_scores = calc_d
                if "bull_breadth" in rec.columns:
                    raw_b = pd.to_numeric(rec["bull_breadth"], errors="coerce").to_numpy(dtype=float)
                    b_scores = np.where(np.isfinite(raw_b), raw_b, calc_b)
                else:
                    b_scores = calc_b

                arr_d = _step_series_on_sessions(sess, avail_rec, d_scores, max_stale_bdays=90)
                if np.isfinite(arr_d).any():
                    disp_blocks[sym] = arr_d

                rec_ym = (rec_per.year * 12 + rec_per.month).to_numpy(dtype=int)
                if len(c_scores) >= 2:
                    # Strictly 1-to-3 calendar-month revision (NaN if nearest prior snapshot is > 3 calendar months old)
                    ym_to_score = {
                        int(ym_k): float(sc_k)
                        for ym_k, sc_k in zip(rec_ym, c_scores)
                        if np.isfinite(sc_k)
                    }
                    rev = np.full(len(c_scores), np.nan, dtype=float)
                    for i_r, (ym_cur, sc_cur) in enumerate(zip(rec_ym, c_scores)):
                        if not np.isfinite(sc_cur):
                            continue
                        for lag_m in (3, 2, 1):
                            prev_sc = ym_to_score.get(int(ym_cur) - lag_m)
                            if prev_sc is not None:
                                rev[i_r] = float(sc_cur) - prev_sc
                                break
                    arr_r = _step_series_on_sessions(sess, avail_rec, rev, max_stale_bdays=90)
                    if np.isfinite(arr_r).any():
                        rev_blocks[sym] = arr_r

                # Net bullish analyst breadth & 3-month breadth acceleration: 0.5 * bull_breadth + 0.5 * Delta_{1..3m}(bull_breadth)
                if np.isfinite(b_scores).any():
                    ym_to_b = {
                        int(ym_k): float(bk)
                        for ym_k, bk in zip(rec_ym, b_scores)
                        if np.isfinite(bk)
                    }
                    b_sig = np.full(len(b_scores), np.nan, dtype=float)
                    for i_b, (ym_cur, b_cur) in enumerate(zip(rec_ym, b_scores)):
                        if not np.isfinite(b_cur):
                            continue
                        b_delta = 0.0
                        for lag_m in (3, 2, 1):
                            prev_b = ym_to_b.get(int(ym_cur) - lag_m)
                            if prev_b is not None:
                                b_delta = float(b_cur) - prev_b
                                break
                        b_sig[i_b] = 0.5 * float(b_cur) + 0.5 * b_delta
                    arr_b = _step_series_on_sessions(sess, avail_rec, b_sig, max_stale_bdays=90)
                    if np.isfinite(arr_b).any():
                        breadth_blocks[sym] = arr_b
        except DataQuotaError as exc:
            info["quota_stopped"] = True
            info["errors"].append(f"recommendation {sym}: {exc}")
            break
        except Exception as exc:
            info["errors"].append(f"recommendation {sym}: {type(exc).__name__}: {str(exc)[:120]}")

        # 3. Consensus EPS Surprises
        spent = max(int(getattr(client.http, "n_requests", 0) or 0) - before_reqs, 0)
        if max_requests is not None and spent >= int(max_requests):
            info["quota_stopped"] = True
            break
        try:
            earn = client.earnings_surprises(sym)
            if not earn.empty:
                ann_dates = ann_by_ticker.get(sym, pd.DatetimeIndex([]))
                unmatched_lag = (
                    max(int(fallback_earnings_lag_days), 90)
                    if earnings_announcements is not None
                    else int(fallback_earnings_lag_days)
                )
                avail_list: List[pd.Timestamp] = []
                for per in pd.DatetimeIndex(earn["period"]):
                    matched = ann_dates[
                        (ann_dates >= per + pd.Timedelta(days=12))
                        & (ann_dates <= per + pd.Timedelta(days=120))
                    ]
                    if len(matched) > 0:
                        av = matched[0] + pd.offsets.BDay(int(earnings_lag_bdays))
                    else:
                        av = per + pd.Timedelta(days=unmatched_lag)
                    avail_list.append(pd.Timestamp(av))
                avail_eps = pd.DatetimeIndex(avail_list)
                # Winsorize extreme small-denominator percentage surprises at +/-200%
                sp_pct = np.clip(earn["surprise_pct"].to_numpy(dtype=float), -200.0, 200.0)
                arr_e = _step_series_on_sessions(sess, avail_eps, sp_pct, max_stale_bdays=85)
                if np.isfinite(arr_e).any():
                    eps_blocks[sym] = arr_e
                    info["tickers_with_earnings"] += 1
        except DataQuotaError as exc:
            info["quota_stopped"] = True
            info["errors"].append(f"earnings {sym}: {exc}")
            break
        except Exception as exc:
            info["errors"].append(f"earnings {sym}: {type(exc).__name__}: {str(exc)[:120]}")

    info["requests_spent"] = max(int(getattr(client.http, "n_requests", 0) or 0) - before_reqs, 0)
    info["errors"] = info["errors"][:10]

    n_dates, n_tickers = len(sess), len(clean_tickers)
    t_pos = {sym: j for j, sym in enumerate(clean_tickers)}
    mat_mspr = np.full((n_dates, n_tickers), np.nan, dtype=float)
    mat_cons = np.full((n_dates, n_tickers), np.nan, dtype=float)
    mat_rev = np.full((n_dates, n_tickers), np.nan, dtype=float)
    mat_disp = np.full((n_dates, n_tickers), np.nan, dtype=float)
    mat_breadth = np.full((n_dates, n_tickers), np.nan, dtype=float)
    mat_eps = np.full((n_dates, n_tickers), np.nan, dtype=float)
    for sym, arr in mspr_blocks.items():
        mat_mspr[:, t_pos[sym]] = arr
    for sym, arr in cons_blocks.items():
        mat_cons[:, t_pos[sym]] = arr
    for sym, arr in rev_blocks.items():
        mat_rev[:, t_pos[sym]] = arr
    for sym, arr in disp_blocks.items():
        mat_disp[:, t_pos[sym]] = arr
    for sym, arr in breadth_blocks.items():
        mat_breadth[:, t_pos[sym]] = arr
    for sym, arr in eps_blocks.items():
        mat_eps[:, t_pos[sym]] = arr

    out = pd.DataFrame(
        {
            "finnhub_insider_mspr": mat_mspr.reshape(-1),
            "finnhub_analyst_consensus": mat_cons.reshape(-1),
            "finnhub_analyst_revision": mat_rev.reshape(-1),
            "finnhub_analyst_dispersion": mat_disp.reshape(-1),
            "finnhub_analyst_breadth": mat_breadth.reshape(-1),
            "finnhub_eps_surprise_pct": mat_eps.reshape(-1),
        },
        index=full_idx,
    )
    return out, info
