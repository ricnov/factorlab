"""
Jensen-Kelly-Pedersen Global Factor Data (https://jkpfactors.com).

Jensen, Kelly and Pedersen (2023, *Journal of Finance*, "Is There a Replication
Crisis in Finance?") publish long-short returns of 153 characteristics and of
the 13 themes ("clusters") they group them into, for 93 countries and for
regions (world, world ex-US, developed, emerging, frontier), at monthly and
daily frequency, with capped value (``vw_cap``), value (``vw``) and equal
(``ew``) weights. No account or key is needed. The data is licensed CC BY-NC
4.0: cite the paper, non-commercial use only.

Download layout (discovered from the site's own download page, which reads
``https://data.jkpfactors.com/public/availability.json``)::

    https://data.jkpfactors.com/public/[{location}]_[{name}]_[{frequency}]_[{weighting}].{zip|parquet}

with the brackets percent-encoded (``%5B`` / ``%5D``). ``location`` is an ISO3
code in lower case (``usa``, ``fra``, ...) or a region; ``name`` is a factor
(``be_me``), a theme (``value``), ``mkt``, ``all_themes`` or ``all_factors``.
Each zip holds one CSV in long format::

    location,name,freq,weighting,n_factors,date,ret          (theme files)
    location,name,freq,weighting,direction,n_stocks,n_stocks_min,date,ret   (factor files)
    location,name,freq,weighting,n_countries,date,ret        (region theme files)

``ret`` is a decimal USD return of a zero-cost long-short portfolio signed the
JKP way (long the side the literature found to earn more), so it is already an
excess return; ``mkt`` is the market return in excess of the US T-bill.

Point in time. The files are not updated month by month. The whole history
is rebuilt and published in one release: the files online in December 2026
were built on 14 April 2026, announced on 16 April 2026 and end in December
2025. So in December 2026 the newest month anyone could read was twelve months
old. :func:`jkp_available_from` stamps each row with the first day it may be
used, and every reader takes an ``as_of`` date and drops rows not yet
available. By default the stamp is the release (:data:`JKP_RELEASES`), and for
a year with no release on record the end of April of the following year, which
is an assumption taken from the one release on record. A number of business
days (``publication_lag_bdays``) replaces the releases with "month end plus n
business days": the old default of 1 let a factor momentum signal read up to
eleven months that were not public, and 70 business days still up to eight.
Each download is also a revised vintage, not the series as first published.
"""
from __future__ import annotations

import io
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from factorlab.data.sources._http import DataNotFoundError, DataSourceError, HttpClient
from factorlab.data.universe.point_in_time import _ts

__all__ = [
    "JKP_BASE_URL",
    "JKP_THEMES",
    "JKP_REGIONS",
    "JKP_EUROZONE_COUNTRIES",
    "JKP_RELEASES",
    "FACTORLAB_THEME_TO_JKP",
    "JkpClient",
    "jkp_file_url",
    "parse_jkp_csv",
    "jkp_available_from",
    "jkp_factor_momentum_prior",
    "jkp_long_run_premia",
]

JKP_BASE_URL = "https://data.jkpfactors.com/public"

#: The 13 themes (clusters) of Jensen, Kelly and Pedersen (2023), as named in the files.
JKP_THEMES: tuple = (
    "accruals",
    "debt_issuance",
    "investment",
    "low_leverage",
    "low_risk",
    "momentum",
    "profit_growth",
    "profitability",
    "quality",
    "seasonality",
    "size",
    "short_term_reversal",
    "value",
)

#: Region files (one aggregated series per region). ``all_regions`` / ``all_countries``
#: files stack several locations and are only served by :meth:`JkpClient.long_returns`.
JKP_REGIONS: tuple = ("world", "world_ex_us", "developed", "emerging", "frontier")

#: The euro-area markets used by the Eurozone runner, as JKP location codes.
JKP_EUROZONE_COUNTRIES: tuple = ("fra", "deu", "nld", "ita", "esp", "bel", "fin", "irl", "prt", "aut")

_MULTI_LOCATIONS = ("all_regions", "all_countries")
_FREQUENCIES = ("monthly", "daily")
_WEIGHTINGS = ("vw_cap", "vw", "ew")

# ISO2 conveniences for the markets FactorLab uses; anything else is passed through lower-cased.
_ISO2_TO_ISO3: Dict[str, str] = {
    "us": "usa", "fr": "fra", "de": "deu", "nl": "nld", "it": "ita", "es": "esp", "be": "bel",
    "fi": "fin", "ie": "irl", "pt": "prt", "at": "aut", "gb": "gbr", "uk": "gbr", "jp": "jpn",
    "ch": "che", "ca": "can", "au": "aus", "se": "swe", "dk": "dnk", "no": "nor",
}

#: FactorLab equity themes (``EquityFactorSpec.theme``) to the closest JKP theme, ``None`` when
#: JKP has no counterpart. Based on JKP's cluster membership (``Cluster Labels.csv`` in
#: bkelly-lab/ReplicationCrisis). JKP themes are signed "long the anomaly side" (``low_risk`` is
#: long low beta / low volatility), so a FactorLab factor signed the other way gets a flipped prior.
FACTORLAB_THEME_TO_JKP: Dict[str, Optional[str]] = {
    "momentum": "momentum",            # ret_12_1, ret_6_1, resff3_12_1, prc_highprc_252d
    "value": "value",                  # be_me, ni_me, ocf_me, fcf_me, ebitda_mev, sale_me
    "profitability": "profitability",  # ebit_bev, ni_be, ope_be, ocf_at (gross profitability sits in quality)
    "quality": "quality",              # qmj, gp_at, op_at, cop_at, mispricing_perf
    "accruals": "accruals",            # oaccruals_at, taccruals_at, cowc_gr1a
    "investment": "investment",        # at_gr1, capx_gr1, sale_gr1, noa_gr1a
    "issuance": "value",               # JKP put net equity issuance and payout (chcsho_12m, netis_at,
                                       # eqnpo_12m, eqnetis_at) in the value cluster; debt_issuance is debt growth
    "risk": "low_risk",                # beta_60m, ivol_*, rmax1_21d, rvol_21d, betadown_252d
    "size": "size",                    # market_equity, ami_126d, dolvol_126d, prc
    "volume": None,                    # split by JKP: turnover/zero trades in low_risk, Amihud/dollar volume in size
    "reversal": "short_term_reversal", # ret_1_0, rskew_21d, iskew_*_21d
    "peers": None,                     # no peer / network signals in JKP
    "earnings": "profit_growth",       # niq_su, saleq_su (standardised surprises), niq_at_chg1
    "seasonality": "seasonality",      # seas_*an (same-calendar-month returns)
    "intangibles": "quality",          # organizational_capital (Eisfeldt-Papanikolaou SG&A stock / assets)
    "filings": None,                   # no text / filing-behaviour signals in JKP
    "ownership": None,                 # neither insiders' trades nor managers' holdings in JKP
    "shorting": None,                  # no short-selling cluster in JKP
}

def _norm_location(location: str) -> str:
    loc = str(location).strip().lower().replace("-", "_").replace(" ", "_")
    return _ISO2_TO_ISO3.get(loc, loc)


def jkp_file_url(location: str, name: str, frequency: str = "monthly", weighting: str = "vw_cap", fmt: str = "zip") -> str:
    """URL of one JKP file (brackets percent-encoded, as the site's download button does)."""
    if frequency not in _FREQUENCIES:
        raise ValueError(f"frequency must be one of {_FREQUENCIES}, got {frequency!r}.")
    if weighting not in _WEIGHTINGS:
        raise ValueError(f"weighting must be one of {_WEIGHTINGS}, got {weighting!r}.")
    if fmt not in ("zip", "parquet"):
        raise ValueError("fmt must be 'zip' or 'parquet'.")
    stem = "_".join(f"%5B{part}%5D" for part in (_norm_location(location), str(name).strip().lower(), frequency, weighting))
    return f"{JKP_BASE_URL}/{stem}.{fmt}"


def parse_jkp_csv(data: Union[str, bytes]) -> pd.DataFrame:
    """
    Parse one JKP CSV (the member of a downloaded zip) into a long frame.

    Returns the file's columns with ``date`` as ``datetime64`` (monthly dates are
    month ends) and ``ret`` as float decimals. Extra columns (``n_factors``,
    ``n_countries``, ``direction``, ``n_stocks``, ...) are kept as they are.
    """
    buffer = io.BytesIO(data) if isinstance(data, bytes) else io.StringIO(data)
    try:
        frame = pd.read_csv(buffer, na_values=["na", "NA", ""], keep_default_na=True)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise DataSourceError("Not a JKP factor CSV: it could not be parsed.") from exc
    missing = [c for c in ("location", "name", "date", "ret") if c not in frame.columns]
    if missing:
        raise DataSourceError(f"Not a JKP factor CSV: columns {missing} are missing (got {list(frame.columns)}).")
    try:
        frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d")
    except (ValueError, TypeError) as exc:
        raise DataSourceError("Not a JKP factor CSV: 'date' column is not YYYY-MM-DD.") from exc
    frame["ret"] = pd.to_numeric(frame["ret"], errors="coerce").astype(float)
    if "freq" in frame.columns and (frame["freq"] == "monthly").all():
        frame["date"] = frame["date"] + pd.offsets.MonthEnd(0)
    frame["location"] = frame["location"].astype(str)
    frame["name"] = frame["name"].astype(str)
    return frame.sort_values(["location", "name", "date"], kind="stable").reset_index(drop=True)


#: Releases on record: (day the release was announced, last month it holds). One release rebuilds the
#: whole history. Add a line when a new one comes out (the site's news and
#: https://github.com/bkelly-lab/jkp-data/discussions list them).
JKP_RELEASES: tuple = (
    ("2026-04-16", "2025-12"),
)


def jkp_available_from(
    dates: Iterable[Any],
    frequency: str = "monthly",
    publication_lag_bdays: Optional[int] = None,
    releases: Sequence[Sequence[str]] = JKP_RELEASES,
    file_date: Optional[Any] = None,
) -> pd.DatetimeIndex:
    """
    First date each observation may be used without look-ahead.

    Default (``publication_lag_bdays=None``): the release that first held the observation. An
    observation of a year with a release on record is public from the day of that release (2025:
    16 April 2026). For any other year it is public from 30 April of the following year, the
    schedule the one release on record supports; before 2021 the site did not exist, so a backtest
    there shows what the rule would have given, not what could be downloaded.

    With a number, the releases are ignored: the month end of the return month (daily: the return
    date) plus that many business days. That is the caller's own assumption about the delay.

    ``file_date`` (the build date of the downloaded file, ``attrs["file_date"]`` of the readers)
    caps the default: what the file holds was public when the file was built, also when the release
    is not on record yet. It is not used with an explicit lag.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(list(dates) if not isinstance(dates, pd.Index) else dates))
    if frequency == "monthly":
        idx = idx + pd.offsets.MonthEnd(0)
    elif frequency != "daily":
        raise ValueError(f"frequency must be one of {_FREQUENCIES}, got {frequency!r}.")
    if publication_lag_bdays is not None:
        if publication_lag_bdays < 0:
            raise ValueError("publication_lag_bdays must be >= 0.")
        if publication_lag_bdays:
            idx = idx + pd.offsets.BDay(int(publication_lag_bdays))
        return pd.DatetimeIndex(idx)
    if len(idx) == 0:
        return idx
    by_year = {}
    for announced, last_month in releases:
        last = pd.Period(last_month, freq="M")
        by_year[int(last.year)] = (pd.Timestamp(announced).normalize(), last.to_timestamp(how="end").normalize())
    built = None if file_date is None or pd.isna(file_date) else pd.Timestamp(file_date).normalize()
    out = []
    for stamp in idx:
        if pd.isna(stamp):
            out.append(pd.NaT)
            continue
        release = by_year.get(int(stamp.year))
        if release is not None and stamp.normalize() <= release[1]:
            out.append(release[0])
            continue
        # no release on record that holds this observation: the yearly schedule, or the build date
        # of the file that holds it when that is earlier
        scheduled = pd.Timestamp(year=int(stamp.year) + 1, month=4, day=30)
        out.append(built if built is not None and stamp.normalize() <= built < scheduled else scheduled)
    return pd.DatetimeIndex(out)


def _clip(frame: pd.DataFrame, start: Optional[Any], end: Optional[Any]) -> pd.DataFrame:
    if start is not None:
        frame = frame[frame.index >= _ts(start)]
    if end is not None:
        frame = frame[frame.index <= _ts(end)]
    return frame


def _as_list(value: Union[None, str, Sequence[str]]) -> Optional[List[str]]:
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


class JkpClient:
    """
    Reader for the JKP Global Factor Data (CSV zips; no key, CC BY-NC 4.0).

    Parameters
    ----------
    cache_dir : str, Path, False or None
        Response cache (``None``: ``~/.cache/factorlab``).
    http : HttpClient, optional
        Pre-configured transport (tests inject a fake one).
    max_age_days : float
        Days a cached file is reused before checking for a new vintage.
    """

    def __init__(
        self,
        cache_dir: Union[str, Path, bool, None] = None,
        http: Optional[HttpClient] = None,
        max_age_days: float = 7.0,
    ):
        self.http = http or HttpClient(user_agent="python-factorlab", cache_dir=cache_dir)
        self.max_age = float(max_age_days) * 86400.0

    # ----------------------------------------------------------------- catalogue
    def availability(self) -> Dict[str, Any]:
        """The site's manifest: ``{"factors": {location: [names]}, "dropdown_options": ..., ...}``."""
        return self.http.get_json(f"{JKP_BASE_URL}/availability.json", max_age=self.max_age)

    def available_locations(self) -> List[str]:
        """Countries (ISO3, lower case) and regions with factor files."""
        return sorted(self.availability().get("factors", {}))

    def available_names(self, location: str) -> List[str]:
        """Factors, themes, ``mkt``, ``all_themes`` and ``all_factors`` published for ``location``."""
        return list(self.availability().get("factors", {}).get(_norm_location(location), []))

    # ---------------------------------------------------------------- raw files
    def long_returns(self, location: str, name: str, frequency: str = "monthly", weighting: str = "vw_cap") -> pd.DataFrame:
        """
        One JKP file as a long frame (see :func:`parse_jkp_csv`).

        ``attrs`` carries ``url`` and ``file_date`` (the build date stamped in the zip,
        i.e. the vintage). Raises :class:`DataNotFoundError` (a ``DataSourceError``)
        when the combination is not published.
        """
        url = jkp_file_url(location, name, frequency, weighting, "zip")
        try:
            payload = self.http.get(url, max_age=self.max_age)
        except DataNotFoundError as exc:
            raise DataNotFoundError(
                f"JKP publishes no {frequency} {weighting} file for location={_norm_location(location)!r}, "
                f"name={name!r} ({url}). See JkpClient().available_locations() / available_names(location); "
                "daily files do not exist for every factor and frontier markets have gaps."
            ) from exc
        try:
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                members = [
                    m
                    for m in archive.infolist()
                    if m.filename.lower().endswith(".csv")
                    and not m.filename.startswith("__MACOSX/")
                    and not Path(m.filename).name.startswith("._")
                ]
                if not members:
                    raise DataSourceError(f"{url} holds no CSV file.")
                member = members[0]
                text = archive.read(member)
                file_date = pd.Timestamp(datetime(*member.date_time))
        except zipfile.BadZipFile as exc:
            path = self.http.cache_path(url)
            if path is not None and path.is_file():
                path.unlink()  # do not keep serving a corrupt body
            raise DataSourceError(f"{url} is not a zip archive.") from exc
        frame = parse_jkp_csv(text)
        frame.attrs.update({"url": url, "file_date": file_date, "frequency": frequency, "weighting": weighting})
        return frame

    def _wide(
        self,
        location: str,
        file_name: str,
        keep: Optional[List[str]],
        frequency: str,
        weighting: str,
        start: Optional[Any],
        end: Optional[Any],
        as_of: Optional[Any],
        publication_lag_bdays: Optional[int],
    ) -> pd.DataFrame:
        loc = _norm_location(location)
        if loc in _MULTI_LOCATIONS:
            raise ValueError(f"{loc!r} files stack several locations; use long_returns() for them.")
        long = self.long_returns(loc, file_name, frequency, weighting)
        if keep is not None:
            unknown = sorted(set(keep) - set(long["name"]))
            if unknown:
                raise DataNotFoundError(
                    f"{unknown} not in the JKP {loc} {frequency} {weighting} file '{file_name}' "
                    f"(it has: {sorted(long['name'].unique())[:20]}...)."
                )
            long = long[long["name"].isin(keep)]
        wide = long.pivot_table(index="date", columns="name", values="ret", aggfunc="first", dropna=False)
        if keep is not None:
            wide = wide[[k for k in keep]]
        wide = wide.sort_index().astype(float)
        wide.index.name = "date"
        wide.columns.name = None
        if as_of is not None:
            available = jkp_available_from(wide.index, frequency, publication_lag_bdays, file_date=long.attrs.get("file_date"))
            wide = wide[available <= _ts(as_of)]
        wide = _clip(wide, start, end)
        wide.attrs.update({
            "source": "jkp", "location": loc, "frequency": frequency, "weighting": weighting,
            "url": long.attrs.get("url"), "file_date": long.attrs.get("file_date"),
            "publication_lag_bdays": None if publication_lag_bdays is None else int(publication_lag_bdays),
            "last_date": wide.index.max() if len(wide) else pd.NaT,
        })
        return wide

    # ------------------------------------------------------------------- public
    def factor_returns(
        self,
        country: str = "usa",
        factors: Union[None, str, Sequence[str]] = None,
        theme_level: Union[bool, str, Sequence[str]] = False,
        frequency: str = "monthly",
        weighting: str = "vw_cap",
        start: Optional[Any] = None,
        end: Optional[Any] = None,
        as_of: Optional[Any] = None,
        publication_lag_bdays: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        JKP long-short returns as a wide frame (date index, one column per factor).

        Parameters
        ----------
        country : str
            ISO3 country code (``"usa"``, ``"fra"``, ``"deu"`` ...; ISO2 also accepted for
            common markets) or a region (``"world"``, ``"world_ex_us"``, ``"developed"``,
            ``"emerging"``, ``"frontier"``).
        factors : str or list, optional
            Characteristic names (``"be_me"``, ``"ret_12_1"``...). One name downloads that
            factor's small file; several or ``None`` read the ``all_factors`` file (about
            2.7 MB zipped for the US monthly, about 50 MB daily). Ignored when ``theme_level``.
        theme_level : bool, str or list
            ``True`` returns the 13 theme portfolios instead of factors; a theme name or list
            of them returns only those themes.
        frequency : {"monthly", "daily"}
        weighting : {"vw_cap", "vw", "ew"}
            Capped value weights (JKP's default; caps at the NYSE 80th size percentile), value
            or equal weights.
        start, end : date-like, optional
            Return-date window.
        as_of : date-like, optional
            Keep only rows already available on that date (see :func:`jkp_available_from`).
        publication_lag_bdays : int, optional
            ``None`` (default): a row counts as available from the release that held it (see
            :func:`jkp_available_from`), and at the latest from the build date of the file read.
            A number: that many business days after the period end instead.

        Returns
        -------
        pd.DataFrame
            Decimal excess USD returns. Monthly dates are month ends. ``attrs`` holds the
            ``url``, ``file_date`` (vintage), ``last_date`` and the PIT settings.
        """
        if theme_level is not False and theme_level is not None:
            keep = None if theme_level is True else _as_list(theme_level)
            if keep is not None:
                bad = sorted(set(keep) - set(JKP_THEMES))
                if bad:
                    raise ValueError(f"Unknown JKP theme(s) {bad}; themes are {JKP_THEMES}.")
            return self._wide(country, "all_themes", keep, frequency, weighting, start, end, as_of, publication_lag_bdays)
        keep = _as_list(factors)
        file_name = keep[0] if keep is not None and len(keep) == 1 else "all_factors"
        return self._wide(country, file_name, keep, frequency, weighting, start, end, as_of, publication_lag_bdays)

    def theme_returns(
        self,
        country: str = "usa",
        themes: Union[None, str, Sequence[str]] = None,
        frequency: str = "monthly",
        weighting: str = "vw_cap",
        start: Optional[Any] = None,
        end: Optional[Any] = None,
        as_of: Optional[Any] = None,
        publication_lag_bdays: Optional[int] = None,
    ) -> pd.DataFrame:
        """Returns of the 13 JKP themes (or the ``themes`` asked for); see :meth:`factor_returns`."""
        return self.factor_returns(
            country, theme_level=True if themes is None else themes, frequency=frequency, weighting=weighting,
            start=start, end=end, as_of=as_of, publication_lag_bdays=publication_lag_bdays,
        )

    def market_returns(
        self,
        country: str = "usa",
        frequency: str = "monthly",
        weighting: str = "vw_cap",
        start: Optional[Any] = None,
        end: Optional[Any] = None,
        as_of: Optional[Any] = None,
        publication_lag_bdays: Optional[int] = None,
    ) -> pd.Series:
        """The JKP market return in excess of the US T-bill, in USD (``mkt`` file)."""
        wide = self._wide(country, "mkt", ["mkt"], frequency, weighting, start, end, as_of, publication_lag_bdays)
        out = wide["mkt"].rename("mkt")
        out.attrs.update(wide.attrs)
        return out


# ------------------------------------------------------------------ signals


def _to_monthly(returns: pd.DataFrame) -> pd.DataFrame:
    """Month-end indexed monthly returns; daily input is compounded within each complete calendar month."""
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("theme_returns must be a DataFrame (date index, one column per theme).")
    frame = returns.sort_index().astype(float)
    frame.index = pd.DatetimeIndex(frame.index)
    if len(frame) > 1 and pd.Series(frame.index).diff().dt.days.median() < 20:
        month = frame.index + pd.offsets.MonthEnd(0)
        counts = frame.notna().groupby(month).sum()
        last_obs = pd.Series(frame.index, index=frame.index).groupby(month).max()
        compounded = (1.0 + frame).groupby(month).prod(min_count=15) - 1.0
        full_month = (last_obs >= (compounded.index - pd.Timedelta(days=6))) & (counts.max(axis=1) >= 15)
        frame = compounded.loc[full_month]
    else:
        frame.index = frame.index + pd.offsets.MonthEnd(0)
        frame = frame.groupby(level=0).last()
    frame.index.name = "date"
    return frame


def _published(monthly: pd.DataFrame, as_of: Any, publication_lag_bdays: Optional[int], file_date: Optional[Any] = None) -> pd.DataFrame:
    return monthly[jkp_available_from(monthly.index, "monthly", publication_lag_bdays, file_date=file_date) <= _ts(as_of)]


def jkp_factor_momentum_prior(
    theme_returns: pd.DataFrame,
    as_of: Any,
    lookback_months: int = 12,
    min_months: int = 6,
    method: str = "sign",
    publication_lag_bdays: Optional[int] = None,
    max_stale_months: Optional[int] = 6,
) -> pd.Series:
    """
    Time-series factor momentum per theme (Ehsani and Linnainmaa, 2022, JF).

    A factor whose trailing-year return is positive tends to keep earning its premium;
    one whose return is negative tends not to. Only months published by ``as_of`` are used (see
    :func:`jkp_available_from`: by release unless ``publication_lag_bdays`` is given). The window
    is the ``lookback_months`` months ending at the latest published month.

    The timing decides the result. On the files of April 2026 the sign rule on the 13 US themes
    (1965 to 2025) earns a Sharpe ratio of 0.54 when every month counts as known one business day
    after it ends, 0.28 with 70 business days and 0.16 (t 1.2) when the data arrives once a year;
    for the developed markets 0.66, 0.30 and 0.30 (t 1.8). So the signal is switched off when the
    newest published month is older than ``max_stale_months``.

    Parameters
    ----------
    theme_returns : pd.DataFrame
        Monthly (or daily, compounded to months here) theme or factor returns.
    method : {"sign", "vol_scaled", "mean"}
        ``"sign"``: +1 / -1 by the sign of the trailing mean (Ehsani-Linnainmaa's
        time-series rule). ``"vol_scaled"``: trailing mean over trailing standard deviation
        (a monthly Sharpe ratio). ``"mean"``: trailing mean monthly return.
    min_months : int
        Themes with fewer non-missing months in the window get NaN.
    max_stale_months : int, optional
        If the latest published month is more than this many months before ``as_of``'s
        month, every theme gets NaN. Default 6: with one release a year the signal is on from the
        release until June and off for the rest of the year. ``None`` switches the guard off.

    Returns
    -------
    pd.Series
        One value per theme; ``attrs`` holds ``window_start``, ``window_end``, ``n_months``
        (per theme) and ``as_of``.
    """
    if lookback_months < 1 or min_months < 1:
        raise ValueError("lookback_months and min_months must be >= 1.")
    if method not in ("sign", "vol_scaled", "mean"):
        raise ValueError("method must be 'sign', 'vol_scaled' or 'mean'.")
    monthly = _to_monthly(theme_returns)
    published = _published(monthly, as_of, publication_lag_bdays, getattr(theme_returns, "attrs", {}).get("file_date"))
    result = pd.Series(np.nan, index=list(monthly.columns), dtype=float, name="factor_momentum")
    result.attrs.update({"as_of": _ts(as_of), "method": method, "window_start": pd.NaT, "window_end": pd.NaT})
    if published.empty:
        return result
    window_end = published.index[-1]
    if max_stale_months is not None:
        as_of_month = _ts(as_of) + pd.offsets.MonthEnd(0)
        stale = (as_of_month.year - window_end.year) * 12 + (as_of_month.month - window_end.month)
        if stale > max_stale_months:
            result.attrs["window_end"] = window_end
            return result
    window = published[published.index > window_end - pd.offsets.MonthEnd(lookback_months)]
    counts = window.notna().sum()
    mean = window.mean()
    if method == "sign":
        value = np.sign(mean)
    elif method == "mean":
        value = mean
    else:
        std = window.std(ddof=1)
        value = mean / std.where(std > 0)
    value = value.where(counts >= min_months)
    result.loc[:] = value.reindex(result.index).to_numpy(dtype=float)
    result.attrs.update({"window_start": window.index[0], "window_end": window_end, "n_months": counts.to_dict()})
    return result


def jkp_long_run_premia(
    theme_returns: pd.DataFrame,
    as_of: Any,
    shrink: Union[str, float] = "auto",
    min_months: int = 36,
    publication_lag_bdays: Optional[int] = None,
    periods_per_year: int = 12,
    target: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Long-run mean and Sharpe ratio per theme, shrunk toward the cross-theme average.

    In the spirit of JKP's hierarchical Bayesian model (themes share a common prior, and
    a theme's own history pulls it away in proportion to its precision), each statistic
    ``theta_i`` with sampling variance ``s_i^2`` is shrunk as

        ``shrunk_i = B_i * prior + (1 - B_i) * theta_i``,  ``B_i = s_i^2 / (s_i^2 + tau^2)``

    where ``prior`` is the cross-theme mean and ``tau^2 = max(var_i(theta_i) - mean_i(s_i^2), 0)``
    is the method-of-moments dispersion of the true premia (empirical Bayes / James-Stein).
    ``s_i^2`` is ``vol_i^2 / n_i`` for the mean and ``(1 + SR_i^2 / 2) / n_i`` for the Sharpe
    ratio (Lo, 2002). Only months published by ``as_of`` are used.

    With ``target`` (for instance the output of this function for ``"developed"`` or
    ``"world"``), each theme is shrunk toward the target's ``shrunk_*`` value for that theme
    instead (country -> region, as in JKP's hierarchy), and
    ``tau^2 = max(mean_i((theta_i - prior_i)^2) - mean_i(s_i^2), 0)``. Themes the target lacks
    fall back to the cross-theme mean.

    Parameters
    ----------
    shrink : "auto" or float in [0, 1]
        ``"auto"``: the empirical-Bayes weights above. A number fixes ``B_i`` for every theme
        (0 = sample estimates, 1 = everyone gets the prior).
    min_months : int
        Themes with fewer published months get NaN and do not enter the prior.
    target : pd.DataFrame, optional
        Per-theme prior: a frame with ``shrunk_mean`` / ``shrunk_sharpe`` columns, annualised
        with the same ``periods_per_year`` (the output of another call). Computed by the
        caller with the same ``as_of`` to stay point in time.

    Returns
    -------
    pd.DataFrame
        Index: themes. Columns ``n_months``, ``mean``, ``vol``, ``sharpe`` (annualised sample
        values), ``shrinkage_mean``, ``shrinkage_sharpe`` (the ``B_i``), ``shrunk_mean``,
        ``shrunk_sharpe`` (annualised). ``attrs`` holds the priors (annualised; the average
        prior when ``target`` is given) and ``tau2`` values.
    """
    if not (shrink == "auto" or (isinstance(shrink, (int, float)) and 0.0 <= float(shrink) <= 1.0)):
        raise ValueError("shrink must be 'auto' or a number in [0, 1].")
    if target is not None and not {"shrunk_mean", "shrunk_sharpe"} <= set(getattr(target, "columns", ())):
        raise ValueError("target must be a frame with 'shrunk_mean' and 'shrunk_sharpe' columns.")
    monthly = _published(_to_monthly(theme_returns), as_of, publication_lag_bdays, getattr(theme_returns, "attrs", {}).get("file_date"))
    n = monthly.notna().sum().astype(float)
    mean = monthly.mean()
    std = monthly.std(ddof=1)
    valid = (n >= min_months) & std.gt(0)
    sharpe = (mean / std).where(valid)
    mean = mean.where(valid)
    std = std.where(valid)
    se2 = {"mean": (std ** 2) / n, "sharpe": (1.0 + 0.5 * sharpe ** 2) / n}
    theta = {"mean": mean, "sharpe": sharpe}
    out = pd.DataFrame({"n_months": n.astype(int), "mean": mean * periods_per_year,
                        "vol": std * np.sqrt(periods_per_year), "sharpe": sharpe * np.sqrt(periods_per_year)})
    scale = {"mean": float(periods_per_year), "sharpe": float(np.sqrt(periods_per_year))}
    attrs: Dict[str, Any] = {"as_of": _ts(as_of), "shrink": shrink, "target": target is not None,
                             "window_end": monthly.index[-1] if len(monthly) else pd.NaT}
    for stat in ("mean", "sharpe"):
        t, s2 = theta[stat][valid], se2[stat][valid]
        if t.empty:
            prior, tau2 = np.nan, np.nan
            weight = pd.Series(np.nan, index=out.index)
        else:
            if target is None:
                prior = pd.Series(float(t.mean()), index=t.index)
                dispersion = float(t.var(ddof=1)) if len(t) > 1 else 0.0
            else:
                prior = (target[f"shrunk_{stat}"].astype(float) / scale[stat]).reindex(t.index).fillna(float(t.mean()))
                dispersion = float(((t - prior) ** 2).mean())
            tau2 = max(dispersion - float(s2.mean()), 0.0)
            if shrink == "auto":
                weight = (s2 / (s2 + tau2)) if tau2 > 0 else pd.Series(1.0, index=t.index)
            else:
                weight = pd.Series(float(shrink), index=t.index)
            weight = weight.reindex(out.index)
            prior = prior.reindex(out.index)
        shrunk = weight * prior + (1.0 - weight) * theta[stat]
        out[f"shrinkage_{stat}"] = weight.where(valid)
        out[f"shrunk_{stat}"] = (shrunk * scale[stat]).where(valid)
        avg_prior = float(np.nanmean(prior)) if isinstance(prior, pd.Series) and prior.notna().any() else np.nan
        attrs[f"prior_{stat}"] = avg_prior * scale[stat] if np.isfinite(avg_prior) else np.nan
        attrs[f"tau2_{stat}"] = tau2
    out = out[["n_months", "mean", "vol", "sharpe", "shrinkage_mean", "shrinkage_sharpe", "shrunk_mean", "shrunk_sharpe"]]
    out.attrs.update(attrs)
    return out
