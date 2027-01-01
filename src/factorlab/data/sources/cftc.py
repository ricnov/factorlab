"""
CFTC Commitments of Traders — Traders in Financial Futures (TFF) Public Positioning Client.

Provides keyless point-in-time institutional positioning metrics (Asset Manager / Institutional
vs. Leveraged Funds net positioning shares of open interest) from the Commodity Futures Trading
Commission's public historical TFF zip archives (`https://www.cftc.gov/files/dea/history/fut_fin_txt_{year}.zip`).

Point-in-time dissemination discipline
--------------------------------------
CFTC weekly positioning snapshots are measured as of **Tuesday's close** and released to the
public on **Friday at 15:30 ET** (3 calendar days later), or the following Monday when a federal
holiday delays publication. Every observation is therefore shifted forward by ``publication_lag_days``
(default ``4`` calendar days: Tuesday + 4 days = Saturday, becoming visible on **Monday's session**
so Friday intraday 15:30 ET ambiguity can never leak into Friday's close!).

Three times the reports came out weeks late, after a lapse in federal appropriations closed the agency: in October
2013, from December 2018 to March 2019, and from October to December 2025. The report of 28 October 2025 was published
on 5 December 2025. :data:`DELAYED_TFF_RELEASES` holds the day each of those reports was published, and a delayed
report becomes available the day after it.

Contracts
---------
A contract is named by the exact market names the CFTC has used for it (:data:`DEFAULT_TFF_CONTRACTS`). The names
changed on 8 February 2022 (``10-YEAR U.S. TREASURY NOTES`` became ``UST 10Y NOTE``), so a contract lists both. A name
is not matched as a part of a longer one: ``EURO FX`` does not take in ``EURO FX/BRITISH POUND XRATE``, and the E-mini
S&P 500 does not take in the Micro E-mini, a tenth of its size, as if a contract of each were the same position.

References
----------
* Kang, W., Rouwenhorst, K. G., & Tang, K. (2020). "A Tale of Two Premiums: The Role of Hedgers
  and Speculators in Commodity Futures Markets." *Journal of Finance*, 75(1), 377-417.
* Bessembinder, H., & Chan, K. (1992). "Time-varying risk premia and forecastable returns in
  futures markets." *Journal of Financial Economics*, 32(2), 169-193.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.data.sources._http import DataSourceError, HttpClient

__all__ = [
    "CFTC_TFF_URL_TEMPLATE",
    "DEFAULT_TFF_CONTRACTS",
    "DELAYED_TFF_RELEASES",
    "CftcCotClient",
    "parse_cftc_tff_table",
    "cftc_positioning_features",
]

CFTC_TFF_URL_TEMPLATE = "https://www.cftc.gov/files/dea/history/fut_fin_txt_{year}.zip"

#: Major CME/CBT/CFE financial futures in CFTC TFF reports: the exact market names of each, old and new (the part
#: of ``market_name`` before `` - `` and the exchange). Read from the annual files of 2010 to 2025.
DEFAULT_TFF_CONTRACTS: Dict[str, Tuple[str, ...]] = {
    "sp500": ("E-MINI S&P 500", "E-MINI S&P 500 STOCK INDEX"),
    "nasdaq100": ("NASDAQ-100 CONSOLIDATED",),
    "ust10y": ("UST 10Y NOTE", "10-YEAR U.S. TREASURY NOTES"),
    "eur_fx": ("EURO FX",),
    "vix": ("VIX FUTURES",),
}

#: Reports published late after a lapse in appropriations: report date -> day of publication (at 15:30 ET).
#:
#: * 2013: CFTC release 6745-13 of 23 October 2013. The first delayed report came out on 25 October, two more in the
#:   week of 28 October and two in the week of 4 November; the day inside those weeks is not given, so the Friday
#:   stands. The normal schedule resumed with the release of 8 November.
#: * 2018-19: CFTC release 7864-19 of 29 January 2019. The report of 24 December 2018 came out on 1 February 2019,
#:   "one report on Tuesday and another on Friday of each week" after it, until the report of 5 March 2019 came out on
#:   its own Friday. The dates after the first follow from that rule.
#: * 2025: the CFTC's accelerated schedule of 9 December 2025, which replaced the one of 18 November. The report of
#:   23 December is dated by the agency's notice of 31 December that it was available.
DELAYED_TFF_RELEASES: Dict[str, str] = {
    "2013-10-01": "2013-10-25", "2013-10-08": "2013-11-01", "2013-10-15": "2013-11-01",
    "2013-10-22": "2013-11-08", "2013-10-29": "2013-11-08",
    "2018-12-24": "2019-02-01", "2018-12-31": "2019-02-05", "2019-01-08": "2019-02-08", "2019-01-15": "2019-02-12",
    "2019-01-22": "2019-02-15", "2019-01-29": "2019-02-19", "2019-02-05": "2019-02-22", "2019-02-12": "2019-02-26",
    "2019-02-19": "2019-03-01", "2019-02-26": "2019-03-05",
    "2025-09-30": "2025-11-19", "2025-10-07": "2025-11-21", "2025-10-14": "2025-11-25", "2025-10-21": "2025-12-02",
    "2025-10-28": "2025-12-05", "2025-11-04": "2025-12-09", "2025-11-10": "2025-12-10", "2025-11-18": "2025-12-12",
    "2025-11-25": "2025-12-15", "2025-12-02": "2025-12-17", "2025-12-09": "2025-12-19", "2025-12-16": "2025-12-23",
    "2025-12-23": "2025-12-31",
}


def _delayed_availability(report_dates: pd.Series, delayed: Mapping[Any, Any]) -> pd.Series:
    """The day after publication for the reports named in ``delayed``, ``NaT`` for the others."""
    if not delayed:
        return pd.Series(pd.NaT, index=report_dates.index, dtype="datetime64[ns]")
    table = pd.Series({pd.Timestamp(k).normalize(): pd.Timestamp(v).normalize() for k, v in dict(delayed).items()})
    published = pd.to_datetime(report_dates.dt.normalize().map(table), errors="coerce")
    return published + pd.Timedelta(days=1)


def parse_cftc_tff_table(
    source: Union[bytes, str, Path],
    publication_lag_days: int = 4,
    delayed_releases: Optional[Mapping[Any, Any]] = None,
) -> pd.DataFrame:
    """
    Parse a CFTC Traders in Financial Futures (TFF) text/CSV or zip archive into normalized columns:
    ``["report_date", "available_date", "market_name", "open_interest", "asset_mgr_long",
    "asset_mgr_short", "lev_money_long", "lev_money_short", "dealer_long", "dealer_short"]``.

    ``available_date`` is the report date plus ``publication_lag_days``, or the day after the publication of a report
    named in ``delayed_releases`` (report date -> day of publication) when that is later. ``None`` uses
    :data:`DELAYED_TFF_RELEASES`; an empty mapping dates every report by the fixed lag alone.
    """
    if int(publication_lag_days) < 3:
        raise ValueError("publication_lag_days must be >= 3 (Tuesday report is published Friday 15:30 ET).")

    raw_bytes: bytes
    if isinstance(source, Path):
        raw_bytes = source.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
    else:
        raw_bytes = str(source).encode("utf-8")

    if raw_bytes[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith((".txt", ".csv"))]
            if not names:
                raise DataSourceError("CFTC TFF zip archive contains no .txt or .csv file.")
            text = zf.read(names[0]).decode("latin-1", errors="replace")
    else:
        text = raw_bytes.decode("latin-1", errors="replace")

    df = pd.read_csv(io.StringIO(text), low_memory=False)
    col_map = {str(c).strip().lower(): c for c in df.columns}

    def _pick(*candidates: str) -> Optional[str]:
        for cand in candidates:
            if cand in col_map:
                return col_map[cand]
        return None

    dt_col = _pick("report_date_as_yyyy-mm-dd", "report_date_as_mm_dd_yyyy", "as_of_date_in_form_yyymmdd")
    mkt_col = _pick("market_and_exchange_names", "market_name")
    oi_col = _pick("open_interest_all", "open_interest")
    am_l = _pick("asset_mgr_positions_long_all", "asset_mgr_long")
    am_s = _pick("asset_mgr_positions_short_all", "asset_mgr_short")
    lm_l = _pick("lev_money_positions_long_all", "lev_money_long")
    lm_s = _pick("lev_money_positions_short_all", "lev_money_short")
    dl_l = _pick("dealer_positions_long_all", "dealer_long")
    dl_s = _pick("dealer_positions_short_all", "dealer_short")

    if dt_col is None or mkt_col is None or oi_col is None or am_l is None or am_s is None or lm_l is None or lm_s is None:
        raise DataSourceError("CFTC TFF file is missing required positioning columns.")

    rep_dt = pd.to_datetime(df[dt_col], errors="coerce")
    available = rep_dt + pd.Timedelta(days=int(publication_lag_days))
    late = _delayed_availability(rep_dt, DELAYED_TFF_RELEASES if delayed_releases is None else delayed_releases)
    available = available.where(late.isna() | (late <= available), late)
    out = pd.DataFrame(
        {
            "report_date": rep_dt,
            "available_date": available,
            "market_name": df[mkt_col].astype(str).str.strip().str.upper(),
            "open_interest": pd.to_numeric(df[oi_col], errors="coerce"),
            "asset_mgr_long": pd.to_numeric(df[am_l], errors="coerce"),
            "asset_mgr_short": pd.to_numeric(df[am_s], errors="coerce"),
            "lev_money_long": pd.to_numeric(df[lm_l], errors="coerce"),
            "lev_money_short": pd.to_numeric(df[lm_s], errors="coerce"),
            "dealer_long": pd.to_numeric(df[dl_l], errors="coerce") if dl_l is not None else np.nan,
            "dealer_short": pd.to_numeric(df[dl_s], errors="coerce") if dl_s is not None else np.nan,
        }
    )
    out = out.dropna(subset=["report_date", "open_interest"]).sort_values(
        ["available_date", "market_name"], kind="mergesort"
    ).reset_index(drop=True)
    return out


def cftc_positioning_features(
    tff_table: pd.DataFrame,
    contracts: Optional[Mapping[str, Union[str, Sequence[str]]]] = None,
    z_window: int = 52,
    min_periods: int = 16,
    calendar: Optional[Iterable[Any]] = None,
) -> pd.DataFrame:
    """
    Compute causal institutional Asset-Manager net share ``(L - S) / OI``, Leveraged-Fund net share,
    institutional-vs-leveraged divergence, and rolling ``z_window``-week z-scores indexed by
    ``available_date`` (or aligned forward onto ``calendar``).

    Parameters
    ----------
    contracts : mapping, optional
        Feature prefix -> the market names of the contract. A tuple or list holds exact names (the part of
        ``market_name`` before `` - `` and the exchange), as in :data:`DEFAULT_TFF_CONTRACTS`; give every name the
        contract has had. A plain string is matched as a part of the name and every line that contains it is
        summed, contract for contract: use it only where the lines are the same contract.

    Two reports that become available on the same day (the CFTC published two a week while it caught up after a
    lapse in appropriations, and some dates are known only to the week) give one row, the later report.
    """
    chosen = dict(DEFAULT_TFF_CONTRACTS if contracts is None else contracts)
    if tff_table is None or tff_table.empty or not chosen:
        return pd.DataFrame()

    frames: List[pd.DataFrame] = []
    mkt_upper = tff_table["market_name"].astype(str).str.upper()
    label = mkt_upper.str.rsplit(" - ", n=1).str[0].str.strip()
    columns = ["open_interest", "asset_mgr_long", "asset_mgr_short", "lev_money_long", "lev_money_short"]
    for key, pattern in chosen.items():
        if isinstance(pattern, str):
            rows = mkt_upper.str.contains(pattern.upper(), regex=False, na=False)
        else:
            rows = label.isin({str(name).strip().upper() for name in pattern})
        sub = tff_table[rows]
        if sub.empty:
            continue
        # One row per report (the lines of one report are summed), then one row per day of availability.
        by_report = sub.groupby(["available_date", "report_date"], sort=True)[columns].sum()
        grp = by_report.groupby(level="available_date").last()
        oi = grp["open_interest"].where(grp["open_interest"] > 0.0, np.nan)
        am_net = (grp["asset_mgr_long"] - grp["asset_mgr_short"]) / oi
        lm_net = (grp["lev_money_long"] - grp["lev_money_short"]) / oi
        div = am_net - lm_net
        am_z = (am_net - am_net.shift(1).rolling(int(z_window), min_periods=int(min_periods)).mean()) / (
            am_net.shift(1).rolling(int(z_window), min_periods=int(min_periods)).std(ddof=1).replace(0.0, np.nan)
        )
        lm_z = (lm_net - lm_net.shift(1).rolling(int(z_window), min_periods=int(min_periods)).mean()) / (
            lm_net.shift(1).rolling(int(z_window), min_periods=int(min_periods)).std(ddof=1).replace(0.0, np.nan)
        )
        part = pd.DataFrame(
            {
                f"{key}_asset_mgr_net": am_net,
                f"{key}_lev_money_net": lm_net,
                f"{key}_inst_divergence": div,
                f"{key}_asset_mgr_z": am_z.clip(-5.0, 5.0),
                f"{key}_lev_money_z": lm_z.clip(-5.0, 5.0),
            }
        )
        frames.append(part)

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, axis=1).sort_index()
    out.index.name = "date"
    if calendar is not None:
        cal_idx = pd.DatetimeIndex(pd.to_datetime(list(calendar))).unique().sort_values()
        out = out.reindex(out.index.union(cal_idx)).ffill().reindex(cal_idx)
        out.index.name = "date"
    return out


class CftcCotClient:
    """Keyless downloader for annual CFTC Traders in Financial Futures (TFF) archives."""

    def __init__(
        self,
        cache_dir: Union[str, Path, bool, None] = None,
        max_age_days: float = 3.0,
        http: Optional[HttpClient] = None,
    ):
        self.http = http or HttpClient(user_agent="python-factorlab", cache_dir=cache_dir, min_interval=0.25)
        self.max_age = float(max_age_days) * 86400.0

    def fetch_years(
        self,
        start_year: int,
        end_year: Optional[int] = None,
        publication_lag_days: int = 4,
        delayed_releases: Optional[Mapping[Any, Any]] = None,
    ) -> pd.DataFrame:
        first_y = int(start_year)
        last_y = int(pd.Timestamp.today().year if end_year is None else end_year)
        if last_y < first_y:
            raise ValueError("end_year must be >= start_year.")
        tables = []
        for yr in range(first_y, last_y + 1):
            url = CFTC_TFF_URL_TEMPLATE.format(year=yr)
            age = self.max_age if yr >= last_y - 1 else 365.0 * 86400.0
            payload = self.http.get(url, max_age=age)
            tables.append(parse_cftc_tff_table(payload, publication_lag_days=publication_lag_days,
                                               delayed_releases=delayed_releases))
        return pd.concat(tables, ignore_index=True).sort_values(
            ["available_date", "market_name"], kind="mergesort"
        ).reset_index(drop=True)
