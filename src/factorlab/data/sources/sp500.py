"""
S&P 500 membership through time, rebuilt from Wikipedia.

The article "List of S&P 500 companies" carries today's constituents and a log
of additions and removals. Rolling the current list back through that log
gives the index as it stood on any past date, with the companies that were
later removed (bankruptcies, takeovers, demotions) put back in.

Know its limits:

* It is a volunteer-maintained page. The change log is fairly complete from
  about 2000 on and thin before that; ``start`` defaults accordingly.
* Tickers are the ones used at the time. A company that has since changed
  ticker appears under its old symbol unless you pass ``aliases``.
* Removed companies that no longer trade have no prices on Yahoo Finance. The
  survivorship audit will tell you how many.
* The GICS sector on the page is today's sector, not a historical one.

Reading the page needs ``lxml`` (``pip install lxml``).
"""
from __future__ import annotations

import datetime as _dt
import io
from typing import Any, List, Mapping, Optional, Tuple

import pandas as pd

from factorlab.data.sources._http import DataSourceError, HttpClient
from factorlab.data.universe.point_in_time import PointInTimeUniverse, _ts

__all__ = ["SP500_WIKIPEDIA_URL", "read_sp500_tables", "sp500_universe", "fetch_sp500_universe"]

SP500_WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def _clean_symbol(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and value != value):
        return None
    text = str(value).strip().upper()
    if not text or text in {"NAN", "NONE", "—", "-"}:
        return None
    return text.replace(".", "-")  # BRK.B -> BRK-B, the form Yahoo and the SEC use


def _clean_dates(values: pd.Series) -> pd.Series:
    """Parse the page's dates, ignoring footnote markers and trailing remarks."""
    text = values.astype(str).str.replace(r"\[[^\]]*\]", "", regex=True).str.strip()
    iso = text.str.extract(r"(\d{4}-\d{2}-\d{2})", expand=False)
    return pd.to_datetime(iso.where(iso.notna(), text), errors="coerce")


def _flatten(columns: pd.Index) -> List[str]:
    if isinstance(columns, pd.MultiIndex):
        return [" ".join(dict.fromkeys(str(p).strip() for p in col if "Unnamed" not in str(p))).lower() for col in columns]
    return [str(c).strip().lower() for c in columns]


def read_sp500_tables(html: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extract the two tables of the Wikipedia article.

    Returns
    -------
    constituents : pd.DataFrame
        ``ticker``, ``name``, ``date_added``, ``cik``, ``gics_sector`` (today's).
    changes : pd.DataFrame
        ``date``, ``added``, ``removed``, ``reason``.
    """
    try:
        tables = pd.read_html(io.StringIO(html))
    except ImportError as exc:
        raise DataSourceError("Reading the Wikipedia tables needs lxml (pip install lxml).") from exc
    except ValueError as exc:
        raise DataSourceError("No table found in the S&P 500 page.") from exc

    constituents = changes = None
    for table in tables:
        names = _flatten(table.columns)
        if constituents is None and "symbol" in names and any("security" in n for n in names):
            frame = table.copy()
            frame.columns = names
            added = next((n for n in names if "date" in n and "added" in n), None)
            sector = next((n for n in names if "gics sector" in n), None)
            constituents = pd.DataFrame(
                {
                    "ticker": frame["symbol"].map(_clean_symbol),
                    "name": frame[next(n for n in names if "security" in n)],
                    "date_added": _clean_dates(frame[added]) if added else pd.NaT,
                    "cik": frame["cik"] if "cik" in names else None,
                    "gics_sector": frame[sector] if sector else None,
                }
            ).dropna(subset=["ticker"])
        elif changes is None and any("added" in n for n in names) and any("removed" in n for n in names):
            frame = table.copy()
            frame.columns = names
            date_col = next((n for n in names if "date" in n), names[0])
            added = next((n for n in names if "added" in n and ("ticker" in n or "symbol" in n)), None)
            removed = next((n for n in names if "removed" in n and ("ticker" in n or "symbol" in n)), None)
            if added is None or removed is None:
                continue
            reason = next((n for n in names if "reason" in n), None)
            changes = pd.DataFrame(
                {
                    "date": _clean_dates(frame[date_col]),
                    "added": frame[added].map(_clean_symbol),
                    "removed": frame[removed].map(_clean_symbol),
                    "reason": frame[reason] if reason else None,
                }
            ).dropna(subset=["date"])
    if constituents is None or changes is None:
        raise DataSourceError(
            "The S&P 500 page no longer has the expected constituents and changes tables; its layout has changed."
        )
    return constituents.reset_index(drop=True), changes.reset_index(drop=True)


def sp500_universe(
    constituents: pd.DataFrame,
    changes: pd.DataFrame,
    as_of: Any,
    start: Any = "2000-01-01",
    aliases: Optional[Mapping[str, str]] = None,
) -> PointInTimeUniverse:
    """
    Build the point-in-time S&P 500 from the two tables of :func:`read_sp500_tables`.

    Parameters
    ----------
    as_of : date-like
        Date the constituents table was read.
    start : date-like
        Earliest date to reconstruct. Queries before it are refused.
    aliases : mapping, optional
        ``old ticker -> current ticker`` for renamed companies (for example
        ``{"FB": "META"}``), so that a change logged under the old symbol is
        matched to today's member.
    """
    joined = constituents.dropna(subset=["date_added"]).set_index("ticker")["date_added"].to_dict()
    universe = PointInTimeUniverse.from_changes(
        current_members=constituents["ticker"].tolist(),
        changes=changes,
        as_of=as_of,
        start=start,
        current_start=joined,
        aliases=aliases,
        name="S&P 500 (Wikipedia)",
        source="Wikipedia: List of S&P 500 companies, current members rolled back through the change log",
    )
    meta = constituents.drop_duplicates("ticker").set_index("ticker")[["name", "cik", "gics_sector"]]
    removed_reason = changes.dropna(subset=["removed"]).sort_values("date").drop_duplicates("removed", keep="last")
    reasons = removed_reason.set_index("removed")["reason"].rename("removal_reason")
    universe.metadata = meta.join(reasons, how="outer")
    universe.notes.insert(0, "Tickers are as used at the time; gics_sector is today's sector, not a historical one.")
    return universe


def fetch_sp500_universe(
    start: Any = "2000-01-01",
    aliases: Optional[Mapping[str, str]] = None,
    http: Optional[HttpClient] = None,
    max_age_days: float = 1.0,
) -> PointInTimeUniverse:
    """
    Download the Wikipedia article and return the point-in-time S&P 500.

    The universe includes every company that was in the index at some point
    since ``start``. Request prices for ``universe.ever_members(...)`` and let
    the survivorship audit report which removed companies have none.

    Wikipedia may turn away clients that do not identify themselves; in that
    case pass ``http=HttpClient(user_agent="your-app/1.0 (contact)")``.
    """
    client = http or HttpClient(user_agent="python-factorlab")
    html = client.get_text(SP500_WIKIPEDIA_URL, max_age=float(max_age_days) * 86400.0)
    constituents, changes = read_sp500_tables(html)
    return sp500_universe(constituents, changes, as_of=pd.Timestamp(_dt.date.today()), start=_ts(start), aliases=aliases)
