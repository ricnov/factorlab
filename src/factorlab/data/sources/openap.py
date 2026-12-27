"""
Open Source Asset Pricing (Chen and Zimmermann, https://www.openassetpricing.com).

Chen and Zimmermann (2022, *Critical Finance Review*, "Open Source Cross-Sectional
Asset Pricing") publish replicated monthly and daily long-short portfolio returns
and documentation for 212 published US cross-sectional equity predictors (plus
119 placebos), updated through the CRSP v2 (CIZ) release on Hugging Face
(``https://huggingface.co/datasets/OpenSourceAP/CrossSection``). No account or API
key is required.

Key files served by :class:`OpenAssetPricingClient`:

* ``SignalDoc.csv`` — 331 predictors and placebos with authors, publication year,
  journal, original-paper sign, t-statistic, sample window, and economic category
  (``Cat.Economic``).
* ``Portfolios/Full Sets OP/PredictorLSretWide.parquet`` — monthly long-short
  returns of the 212 predictors, already oriented in the original-paper anomaly
  direction, converted here from percentage points into decimal returns.
* ``Portfolios/Full Sets OP/PredictorSummary.xlsx`` — replication quality,
  in-sample vs post-sample decay, and portfolio construction metadata.

Point-in-time discipline
------------------------
The data comes out about once a year, and each release recomputes the whole history. The
releases read in December 2026 (:data:`OPENAP_RELEASES`) are those of April 2021, March
2022, August 2023, August 2024, October 2025 and October 2026; each ends in the previous
December, so a month became public 2 to 20 months after it ended.

:func:`openap_available_from` therefore stamps a monthly return with the release that
first carried it (the end of the release's month, because the day is not recorded). A
month after the last recorded release is taken as public on 31 October of the following
year, the pattern of the last releases. Every reader accepts ``as_of`` and drops the
months not yet public on that date. ``publication_lag_bdays`` replaces the calendar with
"month end plus so many business days" for a caller who knows better; a short lag there
reads months that nobody had (the timing value of theme momentum is in those months: its
t-statistic is 3.3 one month after the window, 0.9 nine months after and -0.9 at twelve).
The file itself is always the latest vintage, not the series as first published.
"""
from __future__ import annotations

import io
import urllib.parse
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.data.sources._http import DataSourceError, HttpClient
from factorlab.data.universe.point_in_time import _ts

__all__ = [
    "OPENAP_BASE_URL",
    "FACTORLAB_THEME_TO_OPENAP",
    "OpenAssetPricingClient",
    "openap_file_url",
    "parse_openap_signal_doc",
    "parse_openap_ls_wide",
    "OPENAP_RELEASES",
    "openap_available_from",
    "openap_long_run_premia",
    "openap_factor_momentum_prior",
]

OPENAP_BASE_URL = "https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve"

#: The releases whose return file was read in December 2026: ``(label, taken as public from, last return
#: month)``. The label names the month of the release; its day is not recorded, so the end of that month is
#: used, which is never too early. Add a line when a release appears.
OPENAP_RELEASES: Tuple[Tuple[str, str, str], ...] = (
    ("2021.04", "2021-04-30", "2020-12-31"),
    ("2022.03", "2022-03-31", "2021-12-31"),
    ("2023.08", "2023-08-31", "2022-12-31"),
    ("2024.08", "2024-08-31", "2023-12-31"),
    ("2025.10", "2025-10-31", "2024-12-31"),
    ("2026.10", "2026-10-31", "2025-12-31"),
)

#: Mapping from FactorLab equity catalogue themes (``EquityFactorSpec.theme``) to
#: Chen-Zimmermann ``Cat.Economic`` labels in ``SignalDoc.csv``.
FACTORLAB_THEME_TO_OPENAP: Dict[str, Tuple[str, ...]] = {
    "value": ("valuation",),
    "profitability": ("profitability", "profitability alt"),
    "quality": ("composite accounting", "cash"),
    "investment": ("investment", "investment alt", "sales growth"),
    "accruals": ("accruals",),
    "issuance": ("external financing", "leverage"),
    "momentum": ("momentum",),
    "reversal": ("short-term reversal",),
    "risk": ("risk", "volatility", "beta"),
    "volume": ("liquidity", "volume"),
    "size": ("size",),
    "peers": ("lead lag", "customer/supplier"),
    "earnings": ("earnings forecast", "earnings event"),
    "intangibles": ("R&D", "asset composition"),
    "seasonality": ("seasonality", "other"),
    "filings": (),
    "ownership": ("ownership",),
    "shorting": ("short sale constraints",),
}


def openap_file_url(relative_path: str, revision: str = "main") -> str:
    """Build the direct Hugging Face download URL for an OpenAP dataset file."""
    rel = str(relative_path).strip().lstrip("/")
    if not rel:
        raise ValueError("relative_path must be non-empty.")
    rev = urllib.parse.quote(str(revision).strip() or "main", safe="")
    quoted_path = "/".join(urllib.parse.quote(part, safe="") for part in rel.split("/"))
    return f"{OPENAP_BASE_URL}/{rev}/{quoted_path}"


def openap_available_from(
    dates: Iterable[Any],
    publication_lag_bdays: Optional[int] = None,
    releases: Sequence[Tuple[str, Any, Any]] = OPENAP_RELEASES,
) -> pd.DatetimeIndex:
    """
    First date on which each monthly OpenAP observation was public.

    By default the date of the release that first carried the month (:data:`OPENAP_RELEASES`; months before
    the first recorded release count as public with it, months after the last one on 31 October of the
    following year). With ``publication_lag_bdays`` (``>= 0``) the calendar is not used: the month end is
    shifted forward by that many business days, which is the caller's assumption about the release schedule.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(list(dates))).tz_localize(None)
    month_ends = pd.DatetimeIndex(idx + pd.offsets.MonthEnd(0))
    if publication_lag_bdays is not None:
        lag = int(publication_lag_bdays)
        if lag < 0:
            raise ValueError("publication_lag_bdays must be >= 0; negative lags look into the future.")
        return month_ends if lag == 0 else pd.DatetimeIndex(month_ends + pd.offsets.BDay(lag))
    table = sorted((pd.Timestamp(last) + pd.offsets.MonthEnd(0), pd.Timestamp(public)) for _, public, last in releases)
    last_months = np.array([last for last, _ in table], dtype="datetime64[ns]")
    public_from = np.array([public for _, public in table], dtype="datetime64[ns]")
    later = pd.DatetimeIndex([pd.Timestamp(year=int(y) + 1, month=10, day=31) for y in month_ends.year])
    if len(table) == 0:
        return later
    slot = np.searchsorted(last_months, month_ends.to_numpy(dtype="datetime64[ns]"), side="left")
    known = slot < len(table)
    out = later.to_numpy(dtype="datetime64[ns]").copy()
    out[known] = public_from[slot[known]]
    return pd.DatetimeIndex(out)


def parse_openap_signal_doc(data: Union[str, bytes]) -> pd.DataFrame:
    """
    Parse Chen-Zimmermann ``SignalDoc.csv`` into a clean metadata DataFrame indexed by ``Acronym``.
    """
    buf = io.BytesIO(data) if isinstance(data, bytes) else io.StringIO(data)
    try:
        df = pd.read_csv(buf, keep_default_na=True)
    except Exception as exc:
        raise DataSourceError("Could not parse OpenAP SignalDoc CSV.") from exc
    if "Acronym" not in df.columns:
        raise DataSourceError(f"OpenAP SignalDoc CSV lacks 'Acronym' column (got {list(df.columns[:8])}).")
    df = df.dropna(subset=["Acronym"]).copy()
    df["Acronym"] = df["Acronym"].astype(str).str.strip()
    df = df[df["Acronym"] != ""]
    for num_col in ("Year", "Sign", "Return", "T-Stat", "SampleStartYear", "SampleEndYear"):
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
    return df.drop_duplicates(subset=["Acronym"], keep="first").set_index("Acronym").sort_index()


def parse_openap_ls_wide(frame: pd.DataFrame, in_percent: bool = True) -> pd.DataFrame:
    """
    Normalize a raw ``PredictorLSretWide`` DataFrame into a ``date``-indexed decimal return matrix.

    OpenAP stores ``PredictorLSretWide.parquet`` in monthly percentage points (e.g. ``0.50`` for
    ``+0.50%``), already oriented in the original-paper anomaly direction; ``in_percent=True``
    converts to decimal returns (``0.0050``) matching ``KenFrenchLibrary`` and ``JkpClient``.
    """
    if frame is None or frame.empty:
        raise DataSourceError("OpenAP PredictorLSretWide table is empty.")
    df = frame.copy()
    if "date" in df.columns or str(df.columns[0]).lower() == "date":
        date_col = "date" if "date" in df.columns else df.columns[0]
        dates = pd.to_datetime(df[date_col], errors="coerce")
        if dates.isna().all():
            raise DataSourceError("OpenAP PredictorLSretWide 'date' column could not be parsed as dates.")
        df = df.loc[dates.notna()].drop(columns=[date_col])
        idx = pd.DatetimeIndex(dates[dates.notna()]).tz_localize(None) + pd.offsets.MonthEnd(0)
    elif isinstance(df.index, pd.DatetimeIndex):
        idx = pd.DatetimeIndex(df.index).tz_localize(None) + pd.offsets.MonthEnd(0)
    else:
        raise DataSourceError(f"OpenAP PredictorLSretWide has no 'date' column or DatetimeIndex (got {list(df.columns[:5])}).")
    idx.name = "date"
    out = df.apply(pd.to_numeric, errors="coerce").astype(float)
    if in_percent:
        out = out / 100.0
    out.index = idx
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


class OpenAssetPricingClient:
    """
    Keyless reader for Chen and Zimmermann's Open Source Asset Pricing dataset on Hugging Face.

    Parameters
    ----------
    revision : str
        Hugging Face branch or release tag (default ``"main"``; e.g. ``"Data-Release-2026.10"``).
    cache_dir : str, Path, False or None
        Local HTTP cache directory (default ``~/.cache/factorlab/openap``).
    max_age_days : float
        Days a cached file is reused before re-checking (default ``14.0``; releases are periodic).
    http : HttpClient, optional
        Custom HTTP transport (used in offline tests).
    """

    def __init__(
        self,
        revision: str = "main",
        cache_dir: Union[str, Path, bool, None] = None,
        max_age_days: float = 14.0,
        http: Optional[HttpClient] = None,
    ) -> None:
        from factorlab.data.sources._http import default_cache_dir

        if cache_dir is None:
            resolved_cache: Union[str, Path, bool, None] = default_cache_dir() / "openap"
        else:
            resolved_cache = cache_dir
        self.revision = str(revision).strip() or "main"
        self.max_age = float(max_age_days) * 86400.0
        self.http = http or HttpClient(
            user_agent="python-factorlab",
            cache_dir=resolved_cache,
            min_interval=0.1,
            timeout=45.0,
        )

    def signal_doc(self, predictors_only: bool = False) -> pd.DataFrame:
        """
        Return ``SignalDoc.csv`` indexed by ``Acronym``.

        When ``predictors_only=True``, keeps only rows with ``Cat.Signal == 'Predictor'``
        (excluding placebos).
        """
        raw = self.http.get(openap_file_url("SignalDoc.csv", self.revision), max_age=self.max_age)
        doc = parse_openap_signal_doc(raw)
        if predictors_only and "Cat.Signal" in doc.columns:
            doc = doc[doc["Cat.Signal"].astype(str).str.strip().str.lower() == "predictor"].copy()
        return doc

    def predictor_summary(self, sheet: str = "short") -> pd.DataFrame:
        """
        Return ``Portfolios/Full Sets OP/PredictorSummary.xlsx`` (``sheet='short'`` or ``'full'``).

        Note: ``PredictorSummary.xlsx`` contains full-release descriptive replication statistics
        (not point-in-time dated series); never use its post-sample columns as historical inputs.
        """
        if sheet not in ("short", "full"):
            raise ValueError("sheet must be 'short' or 'full'.")
        url = openap_file_url("Portfolios/Full Sets OP/PredictorSummary.xlsx", self.revision)
        raw = self.http.get(url, max_age=self.max_age)
        try:
            df = pd.read_excel(io.BytesIO(raw), sheet_name=sheet)
        except Exception as exc:
            raise DataSourceError(f"Could not parse OpenAP PredictorSummary.xlsx ({sheet!r}).") from exc
        if "signalname" in df.columns and sheet == "short":
            df = df.set_index("signalname").sort_index()
        return df

    def long_short_returns(
        self,
        predictors: Optional[Sequence[str]] = None,
        start: Optional[Any] = None,
        end: Optional[Any] = None,
        as_of: Optional[Any] = None,
        publication_lag_bdays: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Monthly original-paper-signed long-short returns (decimal) of the 212 OpenAP predictors.

        Parameters
        ----------
        predictors : sequence of str, optional
            Subset of predictor acronyms to return (default: all 212).
        start, end : date-like, optional
            Calendar return-month slice.
        as_of : date-like, optional
            Point-in-time cutoff: drops any month whose ``openap_available_from(..., publication_lag_bdays)``
            exceeds ``as_of``.
        publication_lag_bdays : int, optional
            Default: a month counts as public with the release that first carried it
            (:func:`openap_available_from`). A number replaces that with "month end plus so many business days".
        """
        url = openap_file_url("Portfolios/Full Sets OP/PredictorLSretWide.parquet", self.revision)
        raw = self.http.get(url, max_age=self.max_age)
        try:
            raw_df = pd.read_parquet(io.BytesIO(raw))
        except ImportError as exc:
            raise DataSourceError(
                "Reading OpenAP Parquet files requires 'pyarrow' or 'fastparquet' (pip install \"factorlab[openap]\" or pip install pyarrow)."
            ) from exc
        except Exception as exc:
            raise DataSourceError("Could not parse OpenAP PredictorLSretWide.parquet.") from exc
        wide = parse_openap_ls_wide(raw_df, in_percent=True)
        avail = openap_available_from(wide.index, publication_lag_bdays=publication_lag_bdays)
        if as_of is not None:
            cutoff = _ts(as_of)
            wide = wide.loc[avail <= cutoff]
        if start is not None:
            wide = wide.loc[wide.index >= _ts(start)]
        if end is not None:
            wide = wide.loc[wide.index <= _ts(end)]
        if predictors is not None:
            wanted = [str(p) for p in predictors if str(p) in wide.columns]
            missing = [str(p) for p in predictors if str(p) not in wide.columns]
            if missing:
                raise DataSourceError(f"Unknown OpenAP predictor(s): {missing[:10]}.")
            wide = wide[wanted]
        return wide

    def theme_returns(
        self,
        as_of: Optional[Any] = None,
        publication_lag_bdays: Optional[int] = None,
        start: Optional[Any] = None,
        end: Optional[Any] = None,
    ) -> pd.DataFrame:
        """
        Equal-weighted monthly return series per FactorLab theme across the 212 OpenAP predictors.

        Groups predictors using ``SignalDoc.csv`` ``Cat.Economic`` via :data:`FACTORLAB_THEME_TO_OPENAP`,
        providing an empirical-Bayes US academic theme benchmark.
        """
        doc = self.signal_doc(predictors_only=True)
        ls = self.long_short_returns(
            start=start,
            end=end,
            as_of=as_of,
            publication_lag_bdays=publication_lag_bdays,
        )
        if ls.empty or "Cat.Economic" not in doc.columns:
            return pd.DataFrame(index=ls.index)
        econ = doc["Cat.Economic"].reindex(ls.columns).dropna().astype(str).str.strip().str.lower()
        out: Dict[str, pd.Series] = {}
        for fl_theme, cats in FACTORLAB_THEME_TO_OPENAP.items():
            if not cats:
                continue
            low_cats = {c.lower() for c in cats}
            cols = [col for col, cat in econ.items() if cat in low_cats and col in ls.columns]
            if cols:
                out[fl_theme] = ls[cols].mean(axis=1)
        return pd.DataFrame(out, index=ls.index)


def openap_long_run_premia(
    returns: pd.DataFrame,
    as_of: Optional[Any] = None,
    min_months: int = 36,
    prior_sharpe: float = 0.25,
    prior_years: float = 10.0,
    publication_lag_bdays: Optional[int] = None,
) -> pd.DataFrame:
    """
    Empirical-Bayes shrunk annualized Sharpe ratios and premia from monthly OpenAP returns.

    Shrinks each series' sample annualized Sharpe toward ``prior_sharpe`` with precision
    weight ``T_years / (T_years + prior_years)``. Series with ``< min_months`` observations
    receive ``np.nan`` for ``shrunk_sharpe`` so callers never mistake missing history for a valid tilt.
    """
    if min_months < 2:
        raise ValueError("min_months must be >= 2.")
    df = returns.copy().sort_index()
    if as_of is not None:
        avail = openap_available_from(df.index, publication_lag_bdays=publication_lag_bdays)
        df = df.loc[avail <= _ts(as_of)]
    rows = []
    for col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        n = len(s)
        if n < int(min_months):
            rows.append(
                {
                    "name": col,
                    "n_months": n,
                    "ann_mean": np.nan,
                    "ann_vol": np.nan,
                    "raw_sharpe": np.nan,
                    "shrunk_sharpe": np.nan,
                }
            )
            continue
        mu_a = float(s.mean()) * 12.0
        vol_a = float(s.std(ddof=1)) * np.sqrt(12.0)
        raw_sr = mu_a / vol_a if vol_a > 1e-12 else 0.0
        years = n / 12.0
        w = years / (years + max(float(prior_years), 1e-6))
        shrunk_sr = w * raw_sr + (1.0 - w) * float(prior_sharpe)
        rows.append(
            {
                "name": col,
                "n_months": n,
                "ann_mean": mu_a,
                "ann_vol": vol_a,
                "raw_sharpe": raw_sr,
                "shrunk_sharpe": float(shrunk_sr),
            }
        )
    return pd.DataFrame(rows).set_index("name") if rows else pd.DataFrame()


def openap_factor_momentum_prior(
    returns: pd.DataFrame,
    as_of: Optional[Any] = None,
    lookback_months: int = 12,
    min_months: int = 6,
    publication_lag_bdays: Optional[int] = None,
    max_stale_months: Optional[int] = 6,
) -> pd.Series:
    """
    Volatility-scaled trailing ``lookback_months`` calendar-month factor-momentum t-score
    clipped to ``[-1, 1]`` (Gupta and Kelly 2019; Ehsani and Linnainmaa 2022).

    When ``as_of`` and ``max_stale_months`` are set, returns ``NaN`` if the latest month public on ``as_of``
    is older than ``max_stale_months`` calendar months. The default of six months is where the momentum of
    the themes stops carrying information (t-statistic 3.3 one month after the window, 0.9 at nine months,
    -0.9 at twelve, 15 themes, 1965 to 2025). With the yearly releases that leaves the prior switched on for a
    few months after an early release and off otherwise: it was last on in June 2022.
    """
    if int(lookback_months) < 2 or int(min_months) < 2:
        raise ValueError("lookback_months and min_months must be >= 2.")
    df = returns.copy().sort_index()
    if df.empty:
        return pd.Series(dtype=float, name="openap_factor_momentum")
    if as_of is not None:
        cutoff = _ts(as_of)
        avail = openap_available_from(df.index, publication_lag_bdays=publication_lag_bdays)
        df = df.loc[avail <= cutoff]
        if df.empty:
            return pd.Series({c: np.nan for c in returns.columns}, name="openap_factor_momentum", dtype=float)
        if max_stale_months is not None:
            latest_m = pd.Timestamp(df.index[-1])
            age_months = (cutoff.year - latest_m.year) * 12 + (cutoff.month - latest_m.month)
            if age_months > int(max_stale_months):
                return pd.Series({c: np.nan for c in returns.columns}, name="openap_factor_momentum", dtype=float)

    if isinstance(df.index, pd.DatetimeIndex) and len(df.index) > 0:
        last_dt = pd.Timestamp(df.index[-1])
        win_start = (last_dt - pd.DateOffset(months=int(lookback_months) - 1)).replace(day=1)
        tail = df.loc[df.index >= win_start]
    else:
        tail = df.tail(int(lookback_months))

    out: Dict[str, float] = {}
    for col in returns.columns:
        s = pd.to_numeric(tail[col], errors="coerce").dropna() if col in tail.columns else pd.Series(dtype=float)
        if len(s) < int(min_months):
            out[col] = np.nan
            continue
        vol = float(s.std(ddof=1))
        if vol <= 1e-12:
            out[col] = 0.0
            continue
        t_like = float(s.mean()) / (vol / np.sqrt(len(s)))
        out[col] = float(np.clip(np.tanh(0.5 * t_like), -1.0, 1.0))
    return pd.Series(out, name="openap_factor_momentum", dtype=float)
