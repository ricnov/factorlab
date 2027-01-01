"""
CFTC Commitments of Traders — Traders in Financial Futures (TFF) Public Positioning Client.

Provides keyless point-in-time institutional positioning metrics (Asset Manager / Institutional
vs. Leveraged Funds net positioning shares of open interest) from the Commodity Futures Trading
Commission's public historical TFF zip archives (`https://www.cftc.gov/files/dea/history/fut_fin_txt_{year}.zip`).

Point-in-time dissemination discipline
--------------------------------------
A weekly snapshot is measured at **Tuesday's close** and published at **15:30 ET on the third federal working day
after it**: Friday in an ordinary week, Monday or Tuesday when a federal holiday falls in between (three or four
reports a year: Thanksgiving, Christmas, New Year, Independence Day, Juneteenth, Veterans Day). Since the report of
14 December 2026 there are two reports a week, Monday's data published on Wednesday and Wednesday's on Friday: the
second working day. :func:`tff_publication_dates` gives the day for every report.

``available_date`` is the day of publication plus ``publication_lag_days - 3`` calendar days. With the default of
``4`` a report is available the day after it is published (Tuesday + 4 days = Saturday in an ordinary week, so it
is first seen on **Monday's session** and the 15:30 ET release can never leak into the close of the day it comes out).
With ``3`` it is available on the day of publication itself, which is right only for a user who trades after 15:30 ET.

Some reports came out weeks late: after a lapse in federal appropriations closed the agency (October 2013, December
2018 to March 2019, October to December 2025: the report of 28 October 2025 was published on 5 December 2025) and
after the cyber incident at ION in February and March 2023. :data:`DELAYED_TFF_RELEASES` holds the day each of those
reports was published. A closure of the government by order of the President that is not in
:data:`FEDERAL_CLOSURES` yet (the day before or after Christmas, a day of mourning) moves a publication by a day
that the rule cannot know: such a report is then seen on the day it is published, until the day is added.

The yearly files hold each report as it was last revised, not as it first came out: the report of 26 March 2019 was
revised on 3 April 2019 and that of 15 October 2019 on 24 October. The CFTC keeps no archive of first prints, so a
revised figure is read here from the first day of publication. Revisions are rare and the agency lists them among
its special announcements.

Contracts
---------
A contract is named by the exact market names the CFTC has used for it (:data:`DEFAULT_TFF_CONTRACTS`). The names
changed on 8 February 2022 (``10-YEAR U.S. TREASURY NOTES`` became ``UST 10Y NOTE``), so a contract lists both. A name
is not matched as a part of a longer one: ``EURO FX`` does not take in ``EURO FX/BRITISH POUND XRATE``.

The two equity indices use the line the CFTC consolidates itself over the contract sizes of an index (full size
until 2021 and 2015, E-mini, Micro E-mini), in units of one contract. Adding the lines up here would count a Micro
contract, a tenth of the E-mini, as a whole one. The E-mini alone is ``("E-MINI S&P 500", "E-MINI S&P 500 STOCK
INDEX")`` and ``("NASDAQ MINI", "NASDAQ-100 STOCK INDEX (MINI)")``; its shares of open interest are 0.96 to 0.99
correlated with the consolidated ones.

References
----------
* Kang, W., Rouwenhorst, K. G., & Tang, K. (2020). "A Tale of Two Premiums: The Role of Hedgers
  and Speculators in Commodity Futures Markets." *Journal of Finance*, 75(1), 377-417.
* Bessembinder, H., & Chan, K. (1992). "Time-varying risk premia and forecastable returns in
  futures markets." *Journal of Financial Economics*, 32(2), 169-193.
"""
from __future__ import annotations

import io
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.data.sources._http import DataNotFoundError, DataSourceError, HttpClient

__all__ = [
    "CFTC_TFF_URL_TEMPLATE",
    "DEFAULT_TFF_CONTRACTS",
    "DELAYED_TFF_RELEASES",
    "FEDERAL_CLOSURES",
    "CftcCotClient",
    "parse_cftc_tff_table",
    "tff_publication_dates",
    "cftc_positioning_features",
]

CFTC_TFF_URL_TEMPLATE = "https://www.cftc.gov/files/dea/history/fut_fin_txt_{year}.zip"

#: Major CME/CBT/CFE financial futures in CFTC TFF reports: the exact market names of each, old and new (the part
#: of ``market_name`` before `` - `` and the exchange). Read from the annual files of 2010 to 2026, where each
#: contract has one line in every report.
DEFAULT_TFF_CONTRACTS: Dict[str, Tuple[str, ...]] = {
    "sp500": ("S&P 500 CONSOLIDATED",),
    "nasdaq100": ("NASDAQ-100 CONSOLIDATED",),
    "ust10y": ("UST 10Y NOTE", "10-YEAR U.S. TREASURY NOTES"),
    "eur_fx": ("EURO FX",),
    "vix": ("VIX FUTURES",),
}

#: Reports published late: report date -> day of publication (at 15:30 ET).
#:
#: * 2013, lapse in appropriations: CFTC release 6745-13 of 23 October 2013. The first delayed report came out on
#:   25 October, two more in the week of 28 October and two in the week of 4 November; the day inside those weeks is
#:   not given, so the Friday stands. The normal schedule resumed with the release of 8 November.
#: * 2018-19, lapse in appropriations: CFTC release 7864-19 of 29 January 2019. The report of 24 December 2018 came
#:   out on 1 February 2019, "one report on Tuesday and another on Friday of each week" after it, until the report of
#:   5 March 2019 came out on its own Friday. The dates after the first follow from that rule.
#: * 2023, cyber incident at ION: CFTC release 8662-23 and the agency's notices of 24 February to 21 March 2023
#:   ("Historical Special Announcements"), each of which names the report it issues by its original Friday.
#: * 2025, lapse in appropriations: the CFTC's accelerated schedule of 9 December 2025, which replaced the one of
#:   18 November. The report of 23 December is dated by the agency's notice of 31 December that it was available.
DELAYED_TFF_RELEASES: Dict[str, str] = {
    "2013-10-01": "2013-10-25", "2013-10-08": "2013-11-01", "2013-10-15": "2013-11-01",
    "2013-10-22": "2013-11-08", "2013-10-29": "2013-11-08",
    "2018-12-24": "2019-02-01", "2018-12-31": "2019-02-05", "2019-01-08": "2019-02-08", "2019-01-15": "2019-02-12",
    "2019-01-22": "2019-02-15", "2019-01-29": "2019-02-19", "2019-02-05": "2019-02-22", "2019-02-12": "2019-02-26",
    "2019-02-19": "2019-03-01", "2019-02-26": "2019-03-05",
    "2023-01-31": "2023-02-24", "2023-02-07": "2023-03-03", "2023-02-14": "2023-03-08", "2023-02-21": "2023-03-10",
    "2023-02-28": "2023-03-14", "2023-03-07": "2023-03-16", "2023-03-14": "2023-03-21",
    "2025-09-30": "2025-11-19", "2025-10-07": "2025-11-21", "2025-10-14": "2025-11-25", "2025-10-21": "2025-12-02",
    "2025-10-28": "2025-12-05", "2025-11-04": "2025-12-09", "2025-11-10": "2025-12-10", "2025-11-18": "2025-12-12",
    "2025-11-25": "2025-12-15", "2025-12-02": "2025-12-17", "2025-12-09": "2025-12-19", "2025-12-16": "2025-12-23",
    "2025-12-23": "2025-12-31",
}

#: Days on which the federal government was closed by order of the President, beyond the holidays in law, and which
#: moved a publication: the days after Christmas 2008 and 2014, the days of mourning of 5 December 2018 and 9 January
#: 2025, Christmas Eve 2020, and the days before and after Christmas 2025. Inauguration Day does not delay a report
#: (the report of 19 January 2021 came out on Friday the 22nd).
FEDERAL_CLOSURES: Tuple[str, ...] = (
    "2008-12-26", "2014-12-26", "2018-12-05", "2020-12-24", "2025-01-09", "2025-12-24", "2025-12-26",
)

#: The first report of the schedule of two reports a week, published on the second working day after its data.
TWICE_WEEKLY_FROM = "2026-12-14"


def tff_publication_dates(
    report_dates: Any,
    delayed_releases: Optional[Mapping[Any, Any]] = None,
    closures: Optional[Iterable[Any]] = None,
) -> pd.Series:
    """
    The day on which the CFTC published the report of each date (at 15:30 ET), by the agency's rule.

    A report is published on the third federal working day after the date of its data, and on the second since the
    report of 14 December 2026 (two reports a week). Working days leave out weekends, the federal holidays as they
    are observed (``pandas.tseries.holiday.USFederalHolidayCalendar``) and ``closures`` (``None`` uses
    :data:`FEDERAL_CLOSURES`). A report named in ``delayed_releases`` (report date -> day of publication; ``None``
    uses :data:`DELAYED_TFF_RELEASES`, an empty mapping none) takes that day when it is later.

    The rule gives the day the CFTC states itself in each of the twelve notices of a holiday week from 2008 to 2025
    and in the starred dates of its schedule for 2027. Of the 409 weekly pages the agency has archived since March
    2019, none carries a server date earlier than the day the rule gives.

    Returns a Series of days on the index of ``report_dates`` (``NaT`` where the date is missing).
    """
    from pandas.tseries.holiday import USFederalHolidayCalendar

    dates = report_dates if isinstance(report_dates, pd.Series) else pd.Series(pd.DatetimeIndex(pd.to_datetime(report_dates)))
    dates = pd.to_datetime(dates, errors="coerce").dt.normalize()
    out = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    known = dates.notna().to_numpy()
    if not known.any():
        return out
    days = dates[known].to_numpy().astype("datetime64[D]")
    span = USFederalHolidayCalendar().holidays(start=dates[known].min() - pd.Timedelta(days=7), end=dates[known].max() + pd.Timedelta(days=45))
    extra = pd.DatetimeIndex(pd.to_datetime(list(FEDERAL_CLOSURES if closures is None else closures)))
    closed = np.unique(np.concatenate([span.to_numpy().astype("datetime64[D]"), extra.to_numpy().astype("datetime64[D]")]))
    # The n-th working day after the data: the first working day after it, then n - 1 more. The date of the data may
    # itself be a federal holiday on which the markets traded (Columbus Day, Veterans Day).
    steps = np.where(days >= np.datetime64(TWICE_WEEKLY_FROM), 1, 2)
    published = np.busday_offset(days + np.timedelta64(1, "D"), steps, roll="forward", holidays=closed)
    published = pd.Series(published.astype("datetime64[ns]"), index=dates.index[known])
    table = dict(DELAYED_TFF_RELEASES if delayed_releases is None else delayed_releases)
    if table:
        lookup = pd.Series({pd.Timestamp(k).normalize(): pd.Timestamp(v).normalize() for k, v in table.items()})
        late = pd.to_datetime(dates[known].map(lookup), errors="coerce")
        published = published.where(late.isna() | (late <= published), late)
    out.loc[published.index] = published
    return out


def parse_cftc_tff_table(
    source: Union[bytes, str, Path],
    publication_lag_days: int = 4,
    delayed_releases: Optional[Mapping[Any, Any]] = None,
) -> pd.DataFrame:
    """
    Parse a CFTC Traders in Financial Futures (TFF) text/CSV or zip archive into normalized columns:
    ``["report_date", "available_date", "market_name", "open_interest", "asset_mgr_long",
    "asset_mgr_short", "lev_money_long", "lev_money_short", "dealer_long", "dealer_short"]``.

    ``available_date`` is the day of publication (:func:`tff_publication_dates`) plus ``publication_lag_days - 3``
    calendar days: the day after publication by default, which is the report date plus 4 days in a week without a
    federal holiday. ``delayed_releases`` names the reports that were published late (report date -> day of
    publication). ``None`` uses :data:`DELAYED_TFF_RELEASES`; an empty mapping dates every report by the rule alone.
    """
    if int(publication_lag_days) < 3:
        raise ValueError("publication_lag_days must be >= 3: 3 is the day of publication (15:30 ET), 4 the day after.")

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
    available = tff_publication_dates(rep_dt, delayed_releases) + pd.Timedelta(days=int(publication_lag_days) - 3)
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
    tff_table : pd.DataFrame
        The output of :func:`parse_cftc_tff_table`: ``report_date``, ``available_date``, ``market_name`` and the
        position columns are needed.
    contracts : mapping, optional
        Feature prefix -> the market names of the contract. A tuple or list holds exact names (the part of
        ``market_name`` before the last `` - `` and the exchange), as in :data:`DEFAULT_TFF_CONTRACTS`; give every
        name the contract has had. A name may also be written in full with its exchange, which is the way to name a
        market whose exchange holds `` - `` itself. A plain string is matched as a part of the name and every line
        that contains it is summed, contract for contract: use it only where the lines are the same contract. A key
        that matches no line gives no columns, with a warning.
    z_window : int
        Length of the z-score history in weeks: each report is compared with the mean and standard deviation of
        the reports of the ``7 * z_window + 3`` days before it. That is the ``z_window`` reports before it on the
        weekly schedule (the three days allow for a report dated a day early or late around a holiday) and twice
        as many on the schedule of two reports a week that began on 14 December 2026.
    min_periods : int
        Fewest earlier reports for a z-score.
    calendar : iterable of dates, optional
        Each of its days takes the last report available on or before it. A time zone on it is dropped for the
        comparison and kept on the result.

    The shares and z-scores are computed on every report in the order of the reports, and then each gets its day of
    availability. Two reports that become available on the same day (the CFTC published two a week while it caught up
    after a delay, and some dates are known only to the week) give one row, the later report; both are in the history
    of the z-scores. A report is never shown before an older one it would be compared with: where a table of delayed
    releases dates an older report after a newer one, the newer one waits for it.
    """
    chosen = dict(DEFAULT_TFF_CONTRACTS if contracts is None else contracts)
    if tff_table is None or tff_table.empty or not chosen:
        return pd.DataFrame()
    columns = ["open_interest", "asset_mgr_long", "asset_mgr_short", "lev_money_long", "lev_money_short"]
    missing = [c for c in ("report_date", "available_date", "market_name", *columns) if c not in tff_table.columns]
    if missing:
        raise ValueError(f"tff_table lacks the columns {missing}: pass the output of parse_cftc_tff_table.")

    frames: List[pd.DataFrame] = []
    unmatched: List[str] = []
    mkt_upper = tff_table["market_name"].astype(str).str.strip().str.upper()
    label = mkt_upper.str.rsplit(" - ", n=1).str[0].str.strip()
    span = pd.Timedelta(days=7 * int(z_window) + 3)

    def _z(series: pd.Series) -> pd.Series:
        # ``closed="left"`` leaves the report itself out of its own history.
        prior = series.rolling(span, closed="left", min_periods=int(min_periods))
        return ((series - prior.mean()) / prior.std(ddof=1).replace(0.0, np.nan)).clip(-5.0, 5.0)

    for key, pattern in chosen.items():
        if isinstance(pattern, str):
            rows = mkt_upper.str.contains(pattern.upper(), regex=False, na=False)
        else:
            names = {str(name).strip().upper() for name in pattern}
            rows = label.isin(names) | mkt_upper.isin(names)
        sub = tff_table[rows & tff_table["report_date"].notna() & tff_table["available_date"].notna()]
        if sub.empty:
            unmatched.append(str(key))
            continue
        # One row per report (the lines of one report are summed), in the order of the reports.
        grouped = sub.groupby("report_date", sort=True)
        grp = grouped[columns].sum()
        oi = grp["open_interest"].where(grp["open_interest"] > 0.0, np.nan)
        am_net = (grp["asset_mgr_long"] - grp["asset_mgr_short"]) / oi
        lm_net = (grp["lev_money_long"] - grp["lev_money_short"]) / oi
        part = pd.DataFrame(
            {
                f"{key}_asset_mgr_net": am_net,
                f"{key}_lev_money_net": lm_net,
                f"{key}_inst_divergence": am_net - lm_net,
                f"{key}_asset_mgr_z": _z(am_net),
                f"{key}_lev_money_z": _z(lm_net),
            }
        )
        # Then one row per day of availability, the later report. The running maximum keeps a report behind every
        # older one that is in its history.
        part.index = pd.DatetimeIndex(grouped["available_date"].max().cummax())
        frames.append(part[~part.index.duplicated(keep="last")])

    if unmatched:
        warnings.warn(
            f"No market of the CFTC table matches the contract(s) {unmatched}: exact names are compared with the part "
            "of market_name before the last ' - ', or with the whole of it.",
            stacklevel=2,
        )
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, axis=1).sort_index()
    out.index.name = "date"
    if calendar is not None:
        cal_idx = pd.DatetimeIndex(pd.to_datetime(list(calendar))).unique().sort_values()
        # Compared without its time zone: mixed with the days of availability, an aware calendar does not sort in
        # time and every session took the last report of the table.
        cal_days = cal_idx.tz_localize(None) if cal_idx.tz is not None else cal_idx
        out = out.reindex(out.index.union(cal_days)).ffill().reindex(cal_days)
        out.index = cal_idx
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
        """
        The annual files of ``start_year`` to ``end_year``, parsed and joined. ``end_year`` defaults to the current
        year; the CFTC opens a year's file with its first report, so in the first days of January the current year is
        left out when its file is not there yet.
        """
        first_y = int(start_year)
        last_y = int(pd.Timestamp.today().year if end_year is None else end_year)
        if last_y < first_y:
            raise ValueError("end_year must be >= start_year.")
        tables = []
        for yr in range(first_y, last_y + 1):
            url = CFTC_TFF_URL_TEMPLATE.format(year=yr)
            age = self.max_age if yr >= last_y - 1 else 365.0 * 86400.0
            try:
                payload = self.http.get(url, max_age=age)
            except DataNotFoundError:
                if end_year is None and yr == last_y and tables:
                    break
                raise
            tables.append(parse_cftc_tff_table(payload, publication_lag_days=publication_lag_days,
                                               delayed_releases=delayed_releases))
        return pd.concat(tables, ignore_index=True).sort_values(
            ["available_date", "market_name"], kind="mergesort"
        ).reset_index(drop=True)
