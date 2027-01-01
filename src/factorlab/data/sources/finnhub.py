"""
Finnhub Stock API (https://finnhub.io): free-tier consensus EPS surprises,
analyst recommendation trends, SEC Form 4 insider sentiment (MSPR), and live quotes.

Why Finnhub is integrated in FactorLab's free-tier data layer:

* **Generous free-tier rate limit:** 60 API calls per minute. The client keeps to 55, and a
  stock takes three calls, so a 50-stock universe refreshes in two to three minutes.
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
  maintains an optional local point-in-time snapshot archive under
  ``cache_dir / "pit_archive"`` so daily runs accumulate history. Each record carries the
  day it was first seen (``observed_date``). A record seen after its period closed is kept
  as first seen, whatever the vendor serves later. A record seen while its month was still
  open (the recommendation bucket of the running month, an insider month whose filings can
  still arrive) is provisional: the next run replaces it, and the panel does not use it. The
  file is written to a temporary name and renamed, so a run that is interrupted or overlaps
  another one leaves a complete file, and a file that cannot be read is set aside, not
  written over. What the first run downloads is today's vintage of the past, not what was
  known then: :func:`finnhub_pit_panel` counts those records (``records_backfilled``) and
  ``first_seen_only=True`` leaves them out of the history.
  Availability dates:
  - Monthly insider ``mspr`` for ``(year, month)`` becomes available on
    ``MonthEnd(year, month) + insider_lag_bdays`` (default ``10`` business days,
    covering the 2-business-day SEC Form 4 filing window with a conservative margin).
  - Monthly recommendation buckets ``period`` (stamped ``YYYY-MM-01`` by Finnhub
    for the whole month) become available on ``MonthEnd(period) + recommendation_lag_bdays``
    (default ``3`` business days after month-end, never on the 1st of that month).
  - Quarterly consensus EPS surprises become available on the announcement session of
    their quarter (plus ``earnings_lag_bdays``), or conservatively
    ``period + fallback_earnings_lag_days`` (default ``90`` calendar days, covering the SEC
    Form 10-K Q4 deadline) when no announcement is matched. Finnhub's ``period`` is the end
    of the calendar quarter in which the fiscal quarter ends, not the fiscal quarter end: a
    quarter that NVIDIA closes in late October and reports in November is labelled 31
    December. The announcement is therefore looked for after the true quarter end, taken
    from ``fiscal_period_ends`` when given and otherwise worked out from the announcement
    dates (see :func:`finnhub_pit_panel`).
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


def _archive_closes(kind: str, keys: Any) -> pd.DatetimeIndex:
    """
    Day after which the vendor no longer changes a record of ``kind`` (NaT: final when first seen).

    A recommendation bucket ``YYYY-MM-01`` collects the whole month. Insider filings (Form 4) are due two
    business days after the trade, so a month is complete three business days after it ends. A quarterly
    surprise only appears once the quarter is reported.
    """
    keys = pd.DatetimeIndex(keys)
    if kind == "recommendations":
        return keys + pd.offsets.MonthEnd(0)
    if kind == "insider_sentiment":
        return (keys + pd.offsets.MonthEnd(0)) + pd.offsets.BDay(3)
    return pd.DatetimeIndex([pd.NaT] * len(keys))


class FinnhubClient:
    """
    Free-tier Finnhub API client (60 calls/min) with header auth and a first-seen PIT archive.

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
        #: ``True``: ask nothing and answer from the archive, however old it is (see :func:`finnhub_pit_panel`).
        self.archive_only = False
        #: What went wrong with the archive files in this session (unreadable file set aside, failed write).
        self.archive_issues: List[str] = []
        rl = (int(calls_per_minute), 60.0) if calls_per_minute is not None else None
        self.http = http or HttpClient(
            user_agent="python-factorlab",
            cache_dir=resolved_cache,
            min_interval=float(min_interval),
            rate_limit=rl,
            timeout=20.0,
        )

    @staticmethod
    def _today() -> pd.Timestamp:
        """Today's date (UTC), the day a record downloaded now is stamped with."""
        return pd.Timestamp.now("UTC").tz_localize(None).normalize()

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

    def last_asked(self, symbol: str) -> float:
        """When this stock was last downloaded (seconds since 1970; 0 when never, or without a cache)."""
        path = self.http.cache_path(f"{FINNHUB_API_URL}/stock/recommendation?{urllib.parse.urlencode({'symbol': str(symbol).strip().upper()})}")
        return path.stat().st_mtime if path is not None and path.is_file() else 0.0

    def _merge_pit_archive(self, kind: str, symbol: str, fresh: pd.DataFrame, key_col: str) -> pd.DataFrame:
        """
        Merge what was just downloaded into the local ``pit_archive`` and return the merged records.

        A record that was seen after its period closed keeps its first value: a later revision by the
        vendor does not replace it. A record seen while its period was still open (see
        :func:`_archive_closes`), or one without any value, is replaced by the new download. The file is
        written under a temporary name and renamed, and a file that cannot be read is renamed
        ``<name>.unreadable-<date>`` instead of being written over. ``attrs["observed_dates"]`` of the
        result maps each record to the day it was first seen.
        """
        today_utc = self._today().strftime("%Y-%m-%d")
        clean_sym = "".join(ch for ch in str(symbol).upper() if ch.isalnum() or ch in ("_", "-", "."))
        if self._cache_root is None or not clean_sym:
            out = fresh.copy()
            if not out.empty:
                out.attrs["observed_dates"] = {key: today_utc for key in out[key_col]}
            return out
        arch_dir = self._cache_root / "pit_archive" / kind
        arch_file = arch_dir / f"{clean_sym}.csv"
        old = pd.DataFrame()
        if arch_file.exists():
            try:
                old = pd.read_csv(arch_file)
                if key_col not in old.columns:
                    raise ValueError(f"no {key_col!r} column")
                old[key_col] = pd.to_datetime(old[key_col], errors="coerce").dt.tz_localize(None)
            except Exception as exc:
                aside = arch_file.with_name(f"{arch_file.name}.unreadable-{today_utc.replace('-', '')}")
                try:
                    os.replace(arch_file, aside)
                    kept = f"kept as {aside.name}"
                except OSError:
                    kept = "and could not be set aside"
                self.archive_issues.append(f"{kind}/{clean_sym}: the archive could not be read ({type(exc).__name__}), {kept}")
                old = pd.DataFrame()

        out_cols = list(fresh.columns) if not fresh.empty else [c for c in old.columns if c != "observed_date"]
        val_cols = [c for c in out_cols if c not in (key_col, "year", "month", "quarter", "observed_date")]

        old_stamped = pd.DataFrame()
        if not old.empty:
            old_stamped = old.dropna(subset=[key_col]).copy()
            if "observed_date" not in old_stamped.columns:
                old_stamped["observed_date"] = today_utc
            old_stamped["observed_date"] = old_stamped["observed_date"].fillna(today_utc)
        fresh_stamped = fresh.copy()
        if not fresh_stamped.empty:
            fresh_stamped["observed_date"] = today_utc

        if fresh_stamped.empty:
            merged = old_stamped.sort_values(key_col, kind="mergesort").reset_index(drop=True) if not old_stamped.empty else old_stamped
        elif old_stamped.empty:
            merged = fresh_stamped
        else:
            # Final: seen after the period closed, with at least one value. Those rows keep their first
            # value; every other row of the archive gives way to the new download.
            seen = pd.to_datetime(old_stamped["observed_date"], errors="coerce").to_numpy()
            closes = (_archive_closes(kind, old_stamped[key_col]) + pd.Timedelta(seconds=self.max_age)).to_numpy()
            with np.errstate(invalid="ignore"):
                provisional = seen <= closes          # False where the kind has no closing day (NaT)
            if val_cols and all(c in old_stamped.columns for c in val_cols):
                has_value = old_stamped[val_cols].apply(pd.to_numeric, errors="coerce").notna().any(axis=1).to_numpy()
            else:
                has_value = np.ones(len(old_stamped), dtype=bool)
            if kind == "earnings" and "actual" in old_stamped.columns:
                # a quarter listed with its estimate only is not reported yet: the figure is still to come
                has_value = has_value & pd.to_numeric(old_stamped["actual"], errors="coerce").notna().to_numpy()
            final = has_value & ~provisional
            merged = pd.concat([old_stamped.loc[final], fresh_stamped, old_stamped.loc[~final]], ignore_index=True)
            merged[key_col] = pd.to_datetime(merged[key_col], errors="coerce").dt.tz_localize(None)
            merged = (
                merged.dropna(subset=[key_col])
                .drop_duplicates(subset=[key_col], keep="first")
                .sort_values(key_col, kind="mergesort")
                .reset_index(drop=True)
            )

        if not merged.empty and not fresh_stamped.empty:
            temporary = arch_dir / f".{clean_sym}.{os.getpid()}.tmp"
            try:
                arch_dir.mkdir(parents=True, exist_ok=True)
                merged.to_csv(temporary, index=False)
                os.replace(temporary, arch_file)      # atomic: a reader sees the old file or the new one
            except OSError as exc:
                self.archive_issues.append(f"{kind}/{clean_sym}: the archive could not be written ({type(exc).__name__})")
                try:
                    temporary.unlink()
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
        fresh = parse_finnhub_earnings([] if self.archive_only else self._get_json("stock/earnings", params))
        return self._merge_pit_archive("earnings", sym, fresh, key_col="period")

    def recommendation_trends(self, symbol: str) -> pd.DataFrame:
        """Monthly analyst recommendation counts and consensus score for ``symbol`` (merged with PIT archive)."""
        sym = str(symbol).strip().upper()
        fresh = parse_finnhub_recommendations([] if self.archive_only else self._get_json("stock/recommendation", {"symbol": sym}))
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
        payload = {} if self.archive_only else self._get_json("stock/insider-sentiment", {"symbol": sym, "from": start_str, "to": end_str})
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


def _final_records(client: Any, kind: str, frame: pd.DataFrame, key_col: str) -> Tuple[pd.DataFrame, pd.DatetimeIndex]:
    """
    The records of ``frame`` that were seen after their period closed, and the day each was first seen.

    A record seen while its month was still open holds part of the month. It is left out until a later
    run has replaced it (NaT in the second result: the day is not known, the record is kept).
    """
    stamps = getattr(frame, "attrs", {}).get("observed_dates") or {}
    keys = pd.DatetimeIndex(frame[key_col])
    seen = pd.DatetimeIndex([pd.to_datetime(stamps.get(key), errors="coerce") for key in keys])
    closes = _archive_closes(kind, keys) + pd.Timedelta(seconds=float(getattr(client, "max_age", 0.0) or 0.0))
    with np.errstate(invalid="ignore"):
        provisional = seen.to_numpy() <= closes.to_numpy()
    keep = ~provisional
    return frame.loc[keep].reset_index(drop=True), seen[keep]


def _seen_on_session(sessions: pd.DatetimeIndex, seen: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """
    The session from which a record first seen on ``seen`` may be used: the last session on or before that
    day when it is at most a week earlier (the run that saw the record produces that session's signal),
    otherwise the day itself. NaT (day unknown) puts no limit.
    """
    out = []
    for day in seen:
        if pd.isna(day):
            out.append(pd.Timestamp.min)
            continue
        pos = int(sessions.searchsorted(day, side="right")) - 1
        out.append(sessions[pos] if pos >= 0 and (day - sessions[pos]) <= pd.Timedelta(days=7) else day)
    return pd.DatetimeIndex(out)


def _match_announcements(period_ends: pd.DatetimeIndex, announcements: pd.DatetimeIndex) -> List[pd.Timestamp]:
    """
    The announcement session of each quarter (NaT: none found).

    The announcement is looked for from 5 days after the quarter end, up to 100 days after it and never
    into the next quarter's own window. When several flagged sessions follow each other within 30 days (a
    pre-announcement and then the release), the last one is taken: the surprise against the final figure
    is not known before the release.
    """
    out: List[pd.Timestamp] = []
    for i, end in enumerate(period_ends):
        if pd.isna(end):
            out.append(pd.NaT)
            continue
        low = end + pd.Timedelta(days=5)
        high = end + pd.Timedelta(days=100)
        if i + 1 < len(period_ends) and not pd.isna(period_ends[i + 1]):
            high = min(high, period_ends[i + 1] + pd.Timedelta(days=5))
        found = announcements[(announcements >= low) & (announcements < high)]
        if len(found) == 0:
            out.append(pd.NaT)
            continue
        cluster = found[found <= found[0] + pd.Timedelta(days=30)]
        out.append(pd.Timestamp(cluster[-1]))
    return out


def _fiscal_period_ends(
    labels: pd.DatetimeIndex,
    known_ends: Optional[Iterable[Any]],
    announcements: pd.DatetimeIndex,
    seen: pd.DatetimeIndex,
) -> Tuple[pd.DatetimeIndex, int, str]:
    """
    The quarter ends behind Finnhub's ``period`` labels: ``(ends, months shifted, source)``.

    Finnhub labels a quarter with the end of the calendar quarter in which it ends. With ``known_ends``
    (the fiscal quarter ends of the company's own filings) the true end is the one in the 84 days before
    the label (up to 7 days after it, for 52-week years). Without them the company's quarter is assumed
    to end 0, 1 or 2 months before the label, the same for every quarter: a shift is ruled out when it
    puts a quarter end on or after the day its reported figures were first seen, and among the others the
    one under which the most quarters have an announcement wins (an announcement later than the day the
    figures were first seen does not count), the smaller shift on a tie. This is a best effort: it can
    keep the label for a shifted company on the first run when the flags are a quarter ahead of the
    vendor, which delays the surprise and never brings it forward.
    """
    labels = pd.DatetimeIndex(labels)
    if known_ends is not None:
        known = pd.DatetimeIndex(pd.to_datetime(list(known_ends), errors="coerce")).dropna().unique().sort_values()
        ends: List[Any] = []
        for label in labels:
            inside = known[(known > label - pd.Timedelta(days=84)) & (known <= label + pd.Timedelta(days=7))]
            ends.append(inside[-1] if len(inside) else pd.NaT)
        shifts = [(lab.year * 12 + lab.month) - (end.year * 12 + end.month) for lab, end in zip(labels, ends) if not pd.isna(end)]
        if shifts:
            shift = int(np.clip(round(float(np.median(shifts))), 0, 2))
            filled = [end if not pd.isna(end) else (lab - pd.DateOffset(months=shift)) + pd.offsets.MonthEnd(0)
                      for lab, end in zip(labels, ends)]
            return pd.DatetimeIndex(filled), shift, "filings"

    def shifted(months: int) -> pd.DatetimeIndex:
        if months == 0:
            return labels
        return pd.DatetimeIndex([(lab - pd.DateOffset(months=months)) + pd.offsets.MonthEnd(0) for lab in labels])

    possible = [k for k in (0, 1, 2)
                if not any((not pd.isna(day)) and end >= day for end, day in zip(shifted(k), seen))]
    if not possible:
        possible = [2]
    best, best_hits = possible[0], -1
    if len(announcements):
        slack = pd.Timedelta(days=3)
        for k in possible:
            matches = _match_announcements(shifted(k), announcements)
            hits = sum((not pd.isna(a)) and (pd.isna(day) or a <= day + slack) for a, day in zip(matches, seen))
            if hits > best_hits:
                best, best_hits = k, hits
    return shifted(best), best, "inferred" if best else "label"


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
    fiscal_period_ends: Optional[Mapping[str, Iterable[Any]]] = None,
    first_seen_only: bool = False,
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
        Item 2.02). When provided, a quarterly consensus EPS surprise becomes active on
        ``announcement_session + earnings_lag_bdays``, the announcement being the flagged
        session between 5 and 100 days after the quarter end (the last one when several follow
        each other within 30 days, so a pre-announcement does not release the final surprise).
        When unmatched (e.g. an ``--as-of`` evaluation date prior to the 8-K release),
        ``P + max(fallback_earnings_lag_days, 90)`` is required, ``P`` being Finnhub's label
        (or the true quarter end when ``fiscal_period_ends`` gives it).
        The series may hold flags on dates before ``sessions``, and should when the vendor's history
        reaches back past the first session: flags built on the panel's own calendar have none for a
        quarter released before it, so that quarter waits for ``P + 90`` days and the surprise of the
        quarter before stays in its place until then (40 sessions in a test, 58 at most). Build the
        flags on a calendar that starts about 100 days before the panel to avoid it. A flag on the
        first session for every earlier release, as the flag functions gave before January 2027, is
        no remedy: it dated such a quarter to the first session, six weeks early in a test.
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
        Optional cap on live HTTP requests spent across the universe. The stocks that were asked for
        longest ago come first; once the requests are used up the others are read from the local
        archive as they are. The records are monthly and quarterly, so a run a day that goes through a
        large universe in turn loses little.
    fiscal_period_ends : mapping ticker -> dates, optional
        The fiscal quarter ends of each company's own filings (for instance the fiscal period
        column of the SEC fundamentals). Finnhub labels a quarter with the end of the calendar
        quarter it ends in, so for a company whose year does not follow the calendar (NVDA,
        ORCL) the label is one or two months after the quarter end and after its announcement.
        Without this mapping the shift is worked out from the announcement dates, which needs
        ``earnings_announcements`` and can fail when flags are missing.
    first_seen_only : bool
        ``False`` (default): a record is placed on the date its publication rule gives, also
        when the archive first saw it long after (the first run downloads today's version of
        the past). ``True``: a record is not used before the session of the run that first saw
        it, so the history only holds what the archive collected run after run.

    Returns
    -------
    (panel_df, info_dict)
        ``panel_df`` is indexed by ``(date, ticker)`` with :data:`FINNHUB_PANEL_COLUMNS`.
        ``info_dict`` also holds ``tickers_queried`` and ``tickers_from_archive`` (not asked for in this run
        because of ``max_requests``), ``records_backfilled`` (per feed, the records first seen more
        than a week after their publication rule: today's vintage standing in for history),
        ``earnings_period_shift`` (tickers whose quarters end before Finnhub's label, with the
        months), ``auth_failed`` and ``archive_issues``.
    """
    if insider_lag_bdays < 0 or recommendation_lag_bdays < 0 or earnings_lag_bdays < 0 or fallback_earnings_lag_days < 1:
        raise ValueError("Publication lags must be non-negative (and fallback_earnings_lag_days >= 1).")

    sess = _ns_index(pd.DatetimeIndex(pd.to_datetime(list(sessions))).tz_localize(None)).unique().sort_values()
    clean_tickers = [str(t).strip().upper() for t in dict.fromkeys(tickers) if str(t).strip()]
    full_idx = pd.MultiIndex.from_product([sess, clean_tickers], names=["date", "ticker"])
    empty = pd.DataFrame(np.nan, index=full_idx, columns=list(FINNHUB_PANEL_COLUMNS), dtype=float)
    info: Dict[str, Any] = {
        "tickers_queried": 0,
        "tickers_from_archive": 0,
        "tickers_with_insider": 0,
        "tickers_with_recommendations": 0,
        "tickers_with_earnings": 0,
        "requests_spent": 0,
        "quota_stopped": False,
        "auth_failed": False,
        "records_backfilled": {"insider": 0, "recommendations": 0, "earnings": 0},
        "earnings_period_shift": {},
        "archive_issues": [],
        "errors": [],
    }
    late = pd.Timedelta(days=7)

    def refused(exc: BaseException) -> bool:
        # an invalid key is refused on every call: stop instead of spending three calls per stock
        return getattr(exc, "status", None) == 401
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

    can_wait = hasattr(client, "archive_only") and hasattr(client, "last_asked")
    was_archive_only = bool(getattr(client, "archive_only", False))

    def stored_only() -> bool:
        """Whether the requests of this run are used up: the archive answers for the stocks that are left."""
        if can_wait and client.archive_only:
            return True
        spent = max(int(getattr(client.http, "n_requests", 0) or 0) - before_reqs, 0)
        if max_requests is None or spent < int(max_requests):
            return False
        if not can_wait:
            info["quota_stopped"] = True
            return True
        client.archive_only = True
        return True

    order = list(clean_tickers)
    if max_requests is not None and can_wait:
        # The stocks that have waited longest come first, so a run a day goes through all of a large universe in turn
        order.sort(key=client.last_asked)
    for sym in order:
        if stored_only() and not can_wait:
            break
        asked_now = not (can_wait and client.archive_only)
        info["tickers_queried" if asked_now else "tickers_from_archive"] += 1

        # 1. Insider Sentiment (10-year monthly history on free tier; omits zero-filing months!)
        try:
            ins, seen_ins = _final_records(client, "insider_sentiment", client.insider_sentiment(sym, start=start_dt, end=end_dt), "month_end")
            if not ins.empty:
                ins_me = pd.DatetimeIndex(ins["month_end"])
                avail_ins = ins_me + pd.offsets.BDay(int(insider_lag_bdays))
                info["records_backfilled"]["insider"] += int((seen_ins > avail_ins + late).sum())
                if first_seen_only:
                    avail_ins = pd.DatetimeIndex(np.maximum(avail_ins.to_numpy(), _seen_on_session(sess, seen_ins).to_numpy()))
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
            if not can_wait:
                break
            client.archive_only = True
        except Exception as exc:
            info["errors"].append(f"insider {sym}: {type(exc).__name__}: {str(exc)[:120]}")
            if refused(exc):
                info["auth_failed"] = True
                break

        # 2. Analyst Recommendation Trends (consensus, dispersion, breadth & calendar-month revisions)
        if stored_only() and not can_wait:
            break
        try:
            rec, seen_rec = _final_records(client, "recommendations", client.recommendation_trends(sym), "period")
            if not rec.empty:
                rec_per = pd.DatetimeIndex(rec["period"])
                # Bucket `YYYY-MM-01` represents recommendations through the end of that month
                avail_rec = (rec_per + pd.offsets.MonthEnd(0)) + pd.offsets.BDay(
                    int(recommendation_lag_bdays)
                )
                info["records_backfilled"]["recommendations"] += int((seen_rec > avail_rec + late).sum())
                if first_seen_only:
                    avail_rec = pd.DatetimeIndex(np.maximum(avail_rec.to_numpy(), _seen_on_session(sess, seen_rec).to_numpy()))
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
            if not can_wait:
                break
            client.archive_only = True
        except Exception as exc:
            info["errors"].append(f"recommendation {sym}: {type(exc).__name__}: {str(exc)[:120]}")
            if refused(exc):
                info["auth_failed"] = True
                break

        # 3. Consensus EPS Surprises
        if stored_only() and not can_wait:
            break
        try:
            earn, seen_eps = _final_records(client, "earnings", client.earnings_surprises(sym), "period")
            if not earn.empty:
                ann_dates = ann_by_ticker.get(sym, pd.DatetimeIndex([]))
                unmatched_lag = (
                    max(int(fallback_earnings_lag_days), 90)
                    if earnings_announcements is not None
                    else int(fallback_earnings_lag_days)
                )
                labels = pd.DatetimeIndex(earn["period"])
                reported = np.isfinite(earn["actual"].to_numpy(dtype=float)) if "actual" in earn.columns else np.ones(len(earn), dtype=bool)
                known_ends = None if fiscal_period_ends is None else fiscal_period_ends.get(sym)
                ends, shift, source = _fiscal_period_ends(
                    labels, known_ends, ann_dates, pd.DatetimeIndex([day if ok else pd.NaT for day, ok in zip(seen_eps, reported)])
                )
                if shift:
                    info["earnings_period_shift"][sym] = int(shift)
                # without the filings' own dates the fallback counts from the label, which is never early
                fallback_base = ends if source == "filings" else labels
                avail_list: List[pd.Timestamp] = []
                for matched, base in zip(_match_announcements(ends, ann_dates), fallback_base):
                    if not pd.isna(matched):
                        av = matched + pd.offsets.BDay(int(earnings_lag_bdays))
                    else:
                        av = base + pd.Timedelta(days=unmatched_lag)
                    avail_list.append(pd.Timestamp(av))
                avail_eps = pd.DatetimeIndex(avail_list)
                info["records_backfilled"]["earnings"] += int((seen_eps > avail_eps + late).sum())
                if first_seen_only:
                    avail_eps = pd.DatetimeIndex(np.maximum(avail_eps.to_numpy(), _seen_on_session(sess, seen_eps).to_numpy()))
                # Winsorize extreme small-denominator percentage surprises at +/-200%
                sp_pct = np.clip(earn["surprise_pct"].to_numpy(dtype=float), -200.0, 200.0)
                arr_e = _step_series_on_sessions(sess, avail_eps, sp_pct, max_stale_bdays=85)
                if np.isfinite(arr_e).any():
                    eps_blocks[sym] = arr_e
                    info["tickers_with_earnings"] += 1
        except DataQuotaError as exc:
            info["quota_stopped"] = True
            info["errors"].append(f"earnings {sym}: {exc}")
            if not can_wait:
                break
            client.archive_only = True
        except Exception as exc:
            info["errors"].append(f"earnings {sym}: {type(exc).__name__}: {str(exc)[:120]}")
            if refused(exc):
                info["auth_failed"] = True
                break

    if can_wait:
        client.archive_only = was_archive_only
    info["requests_spent"] = max(int(getattr(client.http, "n_requests", 0) or 0) - before_reqs, 0)
    info["errors"] = info["errors"][:10]
    info["archive_issues"] = list(getattr(client, "archive_issues", []) or [])[:10]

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
