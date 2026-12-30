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
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from factorlab.data.sources._http import DataSourceError, HttpClient

__all__ = [
    "CFTC_TFF_URL_TEMPLATE",
    "DEFAULT_TFF_CONTRACTS",
    "CftcCotClient",
    "parse_cftc_tff_table",
    "cftc_positioning_features",
]

CFTC_TFF_URL_TEMPLATE = "https://www.cftc.gov/files/dea/history/fut_fin_txt_{year}.zip"

#: Substring patterns matching major CME/CBT/ICE financial futures in CFTC TFF reports.
DEFAULT_TFF_CONTRACTS: Dict[str, str] = {
    "sp500": "E-MINI S&P 500",
    "nasdaq100": "NASDAQ-100 CONSOLIDATED",
    "ust10y": "UST 10Y NOTE",
    "eur_fx": "EURO FX",
    "vix": "VIX FUTURES",
}


def parse_cftc_tff_table(
    source: Union[bytes, str, Path],
    publication_lag_days: int = 4,
) -> pd.DataFrame:
    """
    Parse a CFTC Traders in Financial Futures (TFF) text/CSV or zip archive into normalized columns:
    ``["report_date", "available_date", "market_name", "open_interest", "asset_mgr_long",
    "asset_mgr_short", "lev_money_long", "lev_money_short", "dealer_long", "dealer_short"]``.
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
    out = pd.DataFrame(
        {
            "report_date": rep_dt,
            "available_date": rep_dt + pd.Timedelta(days=int(publication_lag_days)),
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
    contracts: Optional[Mapping[str, str]] = None,
    z_window: int = 52,
    min_periods: int = 16,
    calendar: Optional[Iterable[Any]] = None,
) -> pd.DataFrame:
    """
    Compute causal institutional Asset-Manager net share ``(L - S) / OI``, Leveraged-Fund net share,
    institutional-vs-leveraged divergence, and rolling ``z_window``-week z-scores indexed by
    ``available_date`` (or aligned forward onto ``calendar``).
    """
    chosen = dict(DEFAULT_TFF_CONTRACTS if contracts is None else contracts)
    if tff_table is None or tff_table.empty or not chosen:
        return pd.DataFrame()

    frames: List[pd.DataFrame] = []
    mkt_upper = tff_table["market_name"].astype(str).str.upper()
    for key, pattern in chosen.items():
        pat = str(pattern).upper()
        sub = tff_table[mkt_upper.str.contains(pat, regex=False, na=False)].copy()
        if sub.empty:
            continue
        # Aggregate if multiple exchange lines match on same available_date
        grp = sub.groupby("available_date", sort=True)[
            ["open_interest", "asset_mgr_long", "asset_mgr_short", "lev_money_long", "lev_money_short"]
        ].sum()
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
            tables.append(parse_cftc_tff_table(payload, publication_lag_days=publication_lag_days))
        return pd.concat(tables, ignore_index=True).sort_values(
            ["available_date", "market_name"], kind="mergesort"
        ).reset_index(drop=True)
