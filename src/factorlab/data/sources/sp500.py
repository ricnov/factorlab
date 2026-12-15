"""
S&P 500 membership through time, rebuilt from Wikipedia.

The article "List of S&P 500 companies" carries today's constituents, and the
article "Historical components of the S&P 500" carries the log of additions
and removals. The log used to be a second table of the list article; both
layouts are read. Rolling the current list back through that log gives the
index as it stood on any past date, with the companies that were later removed
(bankruptcies, takeovers, demotions) put back in.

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
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

import pandas as pd

from factorlab.data.sources._http import DataNotFoundError, DataSourceError, HttpClient
from factorlab.data.universe.point_in_time import PointInTimeUniverse, _ts

__all__ = [
    "SP500_WIKIPEDIA_URL",
    "SP500_CHANGES_WIKIPEDIA_URL",
    "SP500_TICKER_ALIASES",
    "read_sp500_tables",
    "sp500_universe",
    "fetch_sp500_universe",
]

SP500_WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
#: The log of additions and removals, which Wikipedia moved out of the list article.
SP500_CHANGES_WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500"

#: Major corporate ticker renames of S&P 500 companies (old ticker -> current ticker).
SP500_TICKER_ALIASES: Dict[str, str] = {
    "FB": "META",
    "ANTM": "ELV",
    "FLT": "CPAY",
    "PKI": "RVTY",
    "RE": "EG",
    "TMK": "GL",
    "ABC": "COR",
    "BLL": "BALL",
    "WLTW": "WTW",
    "CDAY": "DAY",
    "COG": "CTRA",
    "HFC": "DINO",
    "VIAC": "PARA",
    "CBS": "PARA",
    "CTL": "LUMN",
}


_SYMBOL = re.compile(r"[A-Z0-9]+(?:[.\-][A-Z0-9]+)*")


def _clean_symbol(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and value != value):
        return None
    text = str(value).strip().upper()
    if not text or text in {"NAN", "NONE", "—", "-"}:
        return None
    match = _SYMBOL.match(text)  # the page has stray characters after some symbols ("ITT |", "GOOG[5]")
    if match is None:
        return None
    return match.group(0).replace(".", "-")  # BRK.B -> BRK-B, the form Yahoo and the SEC use


def _clean_name(value: Any) -> Optional[str]:
    """A company name from the page, without footnote markers; ``None`` for an empty cell."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = re.sub(r"\[[^\]]*\]", "", str(value)).strip()
    return text or None


def _clean_dates(values: pd.Series) -> pd.Series:
    """Parse the page's dates, ignoring footnote markers and trailing remarks."""
    text = values.astype(str).str.replace(r"\[[^\]]*\]", "", regex=True).str.strip()
    iso = text.str.extract(r"(\d{4}-\d{2}-\d{2})", expand=False)
    return pd.to_datetime(iso.where(iso.notna(), text), errors="coerce")


def _flatten(columns: pd.Index) -> List[str]:
    if isinstance(columns, pd.MultiIndex):
        return [" ".join(dict.fromkeys(str(p).strip() for p in col if "Unnamed" not in str(p))).lower() for col in columns]
    return [str(c).strip().lower() for c in columns]


def _html_tables(html: str) -> List[pd.DataFrame]:
    try:
        return pd.read_html(io.StringIO(html))
    except ImportError as exc:
        raise DataSourceError("Reading the Wikipedia tables needs lxml (pip install lxml).") from exc
    except ValueError:
        return []  # a page without any table


def _find_constituents(tables: List[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Today's members: the table with a ``Symbol`` and a ``Security`` column."""
    for table in tables:
        names = _flatten(table.columns)
        if "symbol" not in names or not any("security" in n for n in names):
            continue
        frame = table.copy()
        frame.columns = names
        added = next((n for n in names if "date" in n and "added" in n), None)
        sector = next((n for n in names if "gics sector" in n), None)
        return pd.DataFrame(
            {
                "ticker": frame["symbol"].map(_clean_symbol),
                "name": frame[next(n for n in names if "security" in n)],
                "date_added": _clean_dates(frame[added]) if added else pd.NaT,
                "cik": frame["cik"] if "cik" in names else None,
                "gics_sector": frame[sector] if sector else None,
            }
        ).dropna(subset=["ticker"]).reset_index(drop=True)
    return None


def _find_changes(tables: List[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """The change log: a table with a ticker column under ``Added`` and one under ``Removed``."""
    for table in tables:
        names = _flatten(table.columns)
        added = next((n for n in names if "added" in n and ("ticker" in n or "symbol" in n)), None)
        removed = next((n for n in names if "removed" in n and ("ticker" in n or "symbol" in n)), None)
        if added is None or removed is None:
            continue
        frame = table.copy()
        frame.columns = names
        date_col = next((n for n in names if "date" in n), names[0])
        reason = next((n for n in names if "reason" in n), None)
        added_name = next((n for n in names if "added" in n and "security" in n), None)
        removed_name = next((n for n in names if "removed" in n and "security" in n), None)
        return pd.DataFrame(
            {
                "date": _clean_dates(frame[date_col]),
                "added": frame[added].map(_clean_symbol),
                "removed": frame[removed].map(_clean_symbol),
                "reason": frame[reason] if reason else None,
                "added_name": frame[added_name].map(_clean_name) if added_name else None,
                "removed_name": frame[removed_name].map(_clean_name) if removed_name else None,
            }
        ).dropna(subset=["date"]).reset_index(drop=True)
    return None


def read_sp500_tables(html: str, changes_html: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extract today's constituents and the change log from the Wikipedia pages.

    Parameters
    ----------
    html : str
        The article "List of S&P 500 companies" (:data:`SP500_WIKIPEDIA_URL`).
    changes_html : str, optional
        The article "Historical components of the S&P 500"
        (:data:`SP500_CHANGES_WIKIPEDIA_URL`), where the change log now lives.
        Leave it out for a copy of the list article saved before the split,
        which still holds both tables.

    Returns
    -------
    constituents : pd.DataFrame
        ``ticker``, ``name``, ``date_added``, ``cik``, ``gics_sector`` (today's).
    changes : pd.DataFrame
        ``date``, ``added``, ``removed``, ``reason``, ``added_name``, ``removed_name``
        (the company names the log gives beside each ticker).
    """
    tables = _html_tables(html)
    constituents = _find_constituents(tables)
    if constituents is None:
        raise DataSourceError(
            "The S&P 500 page no longer has the expected constituents table (Symbol, Security, ...); "
            "its layout has changed."
        )
    if changes_html is not None:
        changes = _find_changes(_html_tables(changes_html))
        if changes is None:
            raise DataSourceError(
                "The page given as `changes_html` has no table of additions and removals "
                "(a ticker column under 'Added' and one under 'Removed'); its layout has changed."
            )
        return constituents, changes
    changes = _find_changes(tables)
    if changes is None:
        raise DataSourceError(
            "The S&P 500 page has no table of additions and removals. Wikipedia moved that log to the article "
            f"'Historical components of the S&P 500' ({SP500_CHANGES_WIKIPEDIA_URL}): pass that page as "
            "`changes_html`, or call fetch_sp500_universe, which downloads both."
        )
    return constituents, changes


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
    meta = meta.join(reasons, how="outer")
    # Former members are not in today's table: their name is the one the change log gives beside the ticker.
    logged: Dict[str, str] = {}
    for ticker_col, name_col in (("added", "added_name"), ("removed", "removed_name")):
        if name_col in changes.columns:
            rows = changes.dropna(subset=[ticker_col, name_col]).sort_values("date")
            logged.update(dict(zip(rows[ticker_col], rows[name_col])))
    if logged:
        meta["name"] = meta["name"].where(meta["name"].notna(), pd.Series(meta.index.map(logged.get), index=meta.index))
    universe.metadata = meta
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

    Two articles are read: the list of today's members, and the change log,
    which Wikipedia moved to "Historical components of the S&P 500". The
    second download is skipped when the list article carries the log itself.
    Without a change log the function raises rather than return today's
    members as if they had always been in the index.

    Wikipedia may turn away clients that do not identify themselves; in that
    case pass ``http=HttpClient(user_agent="your-app/1.0 (contact)")``.
    """
    client = http or HttpClient(user_agent="python-factorlab")
    max_age = float(max_age_days) * 86400.0
    tables = _html_tables(client.get_text(SP500_WIKIPEDIA_URL, max_age=max_age))
    constituents = _find_constituents(tables)
    if constituents is None:
        raise DataSourceError(
            f"{SP500_WIKIPEDIA_URL} no longer has the expected constituents table (Symbol, Security, ...); "
            "its layout has changed."
        )
    changes = _find_changes(tables)
    if changes is None:
        try:
            changes_html = client.get_text(SP500_CHANGES_WIKIPEDIA_URL, max_age=max_age)
        except DataNotFoundError as exc:
            raise DataSourceError(
                f"The S&P 500 list has no change log and the article that held it ({SP500_CHANGES_WIKIPEDIA_URL}) "
                "is gone; Wikipedia has moved the log of additions and removals again."
            ) from exc
        changes = _find_changes(_html_tables(changes_html))
        if changes is None:
            raise DataSourceError(
                f"Neither {SP500_WIKIPEDIA_URL} nor {SP500_CHANGES_WIKIPEDIA_URL} has a table of additions and "
                "removals (a ticker column under 'Added' and one under 'Removed'); the layout has changed."
            )
    return sp500_universe(constituents, changes, as_of=pd.Timestamp(_dt.date.today()), start=_ts(start), aliases=aliases)
