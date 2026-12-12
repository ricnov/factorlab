"""
Kenneth R. French data library: factor returns, industry portfolios and
industry definitions.

Why it matters for survivorship: these series are built from CRSP, which keeps
every stock that ever traded on NYSE, AMEX and NASDAQ, delisting returns
included. They are therefore the one free, survivorship-free yardstick
available. Benchmark a strategy against them and compare a homemade universe's
market return with ``Mkt-RF + RF`` to see how far a survivor-only sample drifts.

Two things to keep in mind:

* The library is refreshed about once a month and lags the market by one to
  two months.
* Historical values are revised when CRSP data or portfolio breakpoints
  change, so a download is a *vintage*, not a frozen record.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.data.sources._http import DataSourceError, HttpClient
from factorlab.data.sources.industries import parse_sic_definitions
from factorlab.data.universe.point_in_time import _ts

__all__ = ["FRENCH_BASE_URL", "KenFrenchLibrary", "parse_french_csv"]

FRENCH_BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"

_FACTOR_FILES: Dict[Tuple[str, str], str] = {
    ("ff3", "monthly"): "F-F_Research_Data_Factors",
    ("ff3", "weekly"): "F-F_Research_Data_Factors_weekly",
    ("ff3", "daily"): "F-F_Research_Data_Factors_daily",
    ("ff5", "monthly"): "F-F_Research_Data_5_Factors_2x3",
    ("ff5", "daily"): "F-F_Research_Data_5_Factors_2x3_daily",
    ("mom", "monthly"): "F-F_Momentum_Factor",
    ("mom", "daily"): "F-F_Momentum_Factor_daily",
    ("st_rev", "monthly"): "F-F_ST_Reversal_Factor",
    ("st_rev", "daily"): "F-F_ST_Reversal_Factor_daily",
    ("lt_rev", "monthly"): "F-F_LT_Reversal_Factor",
    ("lt_rev", "daily"): "F-F_LT_Reversal_Factor_daily",
}
_INDUSTRY_COUNTS = (5, 10, 12, 17, 30, 38, 48, 49)
_RENAME = {"Mom": "MOM"}
_MISSING_BELOW = -99.0  # the library marks missing data with -99.99 or -999


def _is_data_line(line: str) -> bool:
    head, sep, _ = line.partition(",")
    head = head.strip()
    return bool(sep) and head.isdigit() and len(head) in (4, 6, 8)


def _parse_dates(labels: List[str]) -> Tuple[pd.DatetimeIndex, str]:
    width = len(labels[0])
    if any(len(x) != width for x in labels):
        raise DataSourceError("Mixed date formats inside one Ken French table.")
    if width == 8:
        return pd.DatetimeIndex(pd.to_datetime(labels, format="%Y%m%d")), "daily"
    if width == 6:
        return pd.DatetimeIndex(pd.to_datetime(labels, format="%Y%m") + pd.offsets.MonthEnd(0)), "monthly"
    return pd.DatetimeIndex(pd.to_datetime([f"{x}1231" for x in labels], format="%Y%m%d")), "annual"


def parse_french_csv(text: str) -> Dict[str, pd.DataFrame]:
    """
    Split a Ken French CSV file into its tables.

    A file holds one or more tables (monthly then annual factors; value- and
    equal-weighted returns, firm counts and sizes for portfolios). Each starts
    with a header line beginning with a comma, optionally preceded by a title
    line, and runs until the first line that is not a dated row.

    Returns
    -------
    dict
        ``title -> table``. An untitled table (the main one in factor files)
        is keyed ``""``. Values are the raw numbers of the file (returns are in
        percent) with the missing-data codes replaced by NaN. Each table has
        ``attrs["frequency"]`` set to ``"daily"``, ``"monthly"`` or ``"annual"``;
        monthly dates are month ends, annual dates December 31.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    tables: Dict[str, pd.DataFrame] = {}
    i, n = 0, len(lines)
    while i < n:
        stripped = lines[i].strip()
        if stripped.startswith(",") and i + 1 < n and _is_data_line(lines[i + 1]):
            columns = [c.strip() for c in stripped.split(",")[1:]]
            title = lines[i - 1].strip() if i > 0 and lines[i - 1].strip() and not _is_data_line(lines[i - 1]) else ""
            j = i + 1
            labels: List[str] = []
            rows: List[List[float]] = []
            while j < n and _is_data_line(lines[j]):
                cells = [c.strip() for c in lines[j].split(",")]
                labels.append(cells[0])
                values = [float(c) if c not in ("", ".") else np.nan for c in cells[1:1 + len(columns)]]
                rows.append(values + [np.nan] * (len(columns) - len(values)))
                j += 1
            index, frequency = _parse_dates(labels)
            table = pd.DataFrame(rows, index=index, columns=columns, dtype=float)
            table = table.where(table > _MISSING_BELOW)
            table.index.name = "date"
            table.attrs["frequency"] = frequency
            key, k = title, 2
            while key in tables:
                key, k = f"{title} ({k})", k + 1
            tables[key] = table
            i = j
        else:
            i += 1
    if not tables:
        raise DataSourceError("No data table found: this does not look like a Ken French CSV file.")
    return tables


class KenFrenchLibrary:
    """
    Reader for the Kenneth R. French data library.

    Parameters
    ----------
    cache_dir : str, Path, False or None
        Response cache location (``None``: ``~/.cache/factorlab``).
    max_age_days : float
        Days a cached file is reused. The library updates monthly.
    http : HttpClient, optional
        Pre-configured transport.
    """

    def __init__(
        self,
        cache_dir: Union[str, Path, bool, None] = None,
        max_age_days: float = 7.0,
        http: Optional[HttpClient] = None,
    ):
        self.http = http or HttpClient(user_agent="python-factorlab", cache_dir=cache_dir)
        self.max_age = float(max_age_days) * 86400.0

    def _zip_member(self, filename: str) -> str:
        payload = self.http.get(f"{FRENCH_BASE_URL}/{filename}", max_age=self.max_age)
        try:
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                members = [m for m in archive.namelist() if not m.endswith("/")]
                if not members:
                    raise DataSourceError(f"{filename} is an empty archive.")
                return archive.read(members[0]).decode("latin-1")
        except zipfile.BadZipFile as exc:
            raise DataSourceError(f"{filename} from the Ken French library is not a zip archive.") from exc

    def dataset(self, name: str) -> Dict[str, pd.DataFrame]:
        """
        Every table of a library file, unscaled.

        ``name`` is the file name without ``_CSV.zip``, exactly as it appears
        in the download links of the data library page, for example
        ``"F-F_Research_Data_Factors_daily"`` or ``"25_Portfolios_5x5"``.
        """
        return parse_french_csv(self._zip_member(f"{name}_CSV.zip"))

    def factors(
        self,
        model: str = "ff3",
        frequency: str = "daily",
        start: Optional[Any] = None,
        end: Optional[Any] = None,
    ) -> pd.DataFrame:
        """
        Factor returns as decimals (0.01 = 1%).

        Parameters
        ----------
        model : str
            ``"ff3"`` (Mkt-RF, SMB, HML, RF), ``"ff5"`` (adds RMW, CMA),
            ``"mom"``, ``"st_rev"``, ``"lt_rev"``, or several joined with
            ``+`` such as ``"ff3+mom"`` (Carhart) and ``"ff5+mom"``.
        frequency : {"daily", "weekly", "monthly", "annual"}
            Weekly exists for ``ff3`` only. Annual comes from the monthly file.

        Returns
        -------
        pd.DataFrame
            ``RF`` is the one-month Treasury bill return for the period, so
            ``Mkt-RF + RF`` is the return of the whole CRSP market.
        """
        parts = [p.strip().lower() for p in model.split("+") if p.strip()]
        if not parts:
            raise ValueError("model is empty.")
        source_frequency = "monthly" if frequency == "annual" else frequency
        frames: List[pd.DataFrame] = []
        for part in parts:
            filename = _FACTOR_FILES.get((part, source_frequency))
            if filename is None:
                known = sorted({m for m, f in _FACTOR_FILES if f == source_frequency})
                raise ValueError(f"No {frequency} file for factor set {part!r}. Available at this frequency: {known}")
            tables = self.dataset(filename)
            wanted = "annual" if frequency == "annual" else ("daily" if source_frequency in ("daily", "weekly") else "monthly")
            table = next((t for t in tables.values() if t.attrs["frequency"] == wanted), None)
            if table is None:
                raise DataSourceError(f"{filename} has no {frequency} table.")
            frames.append((table / 100.0).rename(columns=_RENAME))
        out = frames[0]
        for extra in frames[1:]:
            out = out.join(extra[[c for c in extra.columns if c not in out.columns]], how="inner")
        if "RF" in out.columns:
            out = out[[c for c in out.columns if c != "RF"] + ["RF"]]
        return _clip(out, start, end)

    def risk_free(self, frequency: str = "daily", start: Optional[Any] = None, end: Optional[Any] = None) -> pd.Series:
        """One-month T-bill return per period (decimal), the ``RF`` column of the factor file."""
        return self.factors("ff3", frequency, start, end)["RF"].rename("rf")

    def industry_portfolios(
        self,
        n_industries: int = 12,
        frequency: str = "monthly",
        weighting: str = "value",
        start: Optional[Any] = None,
        end: Optional[Any] = None,
    ) -> pd.DataFrame:
        """
        Returns of the Fama-French industry portfolios as decimals.

        Parameters
        ----------
        n_industries : {5, 10, 12, 17, 30, 38, 48, 49}
        frequency : {"daily", "monthly", "annual"}
        weighting : {"value", "equal"}
        """
        if n_industries not in _INDUSTRY_COUNTS:
            raise ValueError(f"n_industries must be one of {_INDUSTRY_COUNTS}.")
        if weighting not in ("value", "equal"):
            raise ValueError("weighting must be 'value' or 'equal'.")
        if frequency not in ("daily", "monthly", "annual"):
            raise ValueError("frequency must be 'daily', 'monthly' or 'annual'.")
        suffix = "_daily" if frequency == "daily" else ""
        tables = self.dataset(f"{n_industries}_Industry_Portfolios{suffix}")
        label = "value weight" if weighting == "value" else "equal weight"
        for title, table in tables.items():
            lowered = title.lower()
            if label in lowered and "return" in lowered and table.attrs["frequency"] == frequency:
                return _clip(table / 100.0, start, end)
        raise DataSourceError(
            f"No {weighting}-weighted {frequency} return table among: {[t for t in tables]}"
        )

    def industry_definitions(self, n_industries: int = 49) -> pd.DataFrame:
        """
        SIC ranges behind an industry scheme, for :func:`sic_to_industry`.

        Columns ``industry_id``, ``code``, ``name``, ``sic_start``, ``sic_end``.
        """
        if n_industries not in _INDUSTRY_COUNTS:
            raise ValueError(f"n_industries must be one of {_INDUSTRY_COUNTS}.")
        return parse_sic_definitions(self._zip_member(f"Siccodes{n_industries}.zip"))


def _clip(frame: pd.DataFrame, start: Optional[Any], end: Optional[Any]) -> pd.DataFrame:
    if start is not None:
        frame = frame[frame.index >= _ts(start)]
    if end is not None:
        frame = frame[frame.index <= _ts(end)]
    return frame
