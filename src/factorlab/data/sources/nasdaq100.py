"""
Nasdaq-100 membership through time, from a pinned member list and Wikipedia's change log.

The article "Historical components of the Nasdaq-100" carries the log of additions and removals since 2007. The
article on the index no longer has a table of today's members, so the list is pinned in this file
(:data:`NASDAQ100_MEMBERS`, after the changes of 21 December 2026) and the log does the rest: changes after that day
are applied to it, and the past is rebuilt by undoing the log backwards.

About a sixth of the members are not in the S&P 500 (foreign companies such as ARM or PDD, and companies that joined
the market recently). :func:`fetch_us_large_universe` joins both indices into one universe.

The limits are those of :mod:`factorlab.data.sources.sp500`: a volunteer-maintained log, tickers as used at the time,
and no free prices for some companies that were taken over.
"""
from __future__ import annotations

import datetime as _dt
from types import MappingProxyType
from typing import Any, Iterable, List, Mapping, Optional

import pandas as pd

from factorlab.data.sources._http import DataSourceError, HttpClient
from factorlab.data.sources.sp500 import _find_changes, _html_tables, fetch_sp500_universe
from factorlab.data.universe.point_in_time import PointInTimeUniverse, _ts

__all__ = [
    "NASDAQ100_CHANGES_WIKIPEDIA_URL",
    "NASDAQ100_MEMBERS",
    "NASDAQ100_MEMBERS_AS_OF",
    "NASDAQ100_SECTORS",
    "nasdaq100_universe",
    "fetch_nasdaq100_universe",
    "fetch_us_large_universe",
]

NASDAQ100_CHANGES_WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/Historical_components_of_the_Nasdaq-100"

#: Members after the reconstitution of 21 December 2026 (101 tickers: Alphabet has two share classes).
NASDAQ100_MEMBERS_AS_OF = "2026-12-24"
NASDAQ100_MEMBERS = tuple(
    """
    ADBE AMD ABNB GOOGL GOOG AMZN AEP AMGN ADI ANT AAPL AMAT APP ARM ASML ALAB ADSK ADP AXON BKR BKNG AVGO CDNS CTAS
    CSCO CCEP CMCSA CEG CPRT COST CRWD CSX DDOG FANG DASH EXC FAST FER FTNT GEHC GM GILD HLT HONA HON IDXX INTC INTU
    ISRG KDP KMB KLAC LRCX LIN LITE MAR MRVL MDLN MELI META MU MSFT MRNA MDLZ MPWR MNST NBIS NFLX NVDA NXPI ORLY PCAR
    PLTR PANW PAYX PYPL PDD PEP QCOM REGN RKLB ROP ROST SNDK STX SHOP SPCX SBUX MSTR SNPS TMUS TTWO TER TSLA TXN TRI
    VRTX WMT WDC WDAY XEL
    """.split()
)

#: GICS sector of members (since 2021) that are or were not in the S&P 500, whose sector its table does not give.
NASDAQ100_SECTORS: Mapping[str, str] = MappingProxyType(
    {
        "ANT": "Information Technology",
        "ARM": "Information Technology",
        "ASML": "Information Technology",
        "ALAB": "Information Technology",
        "AZN": "Health Care",
        "ALNY": "Health Care",
        "BIDU": "Communication Services",
        "CCEP": "Consumer Staples",
        "CHKP": "Information Technology",
        "CRWV": "Information Technology",
        "DOCU": "Information Technology",
        "FER": "Industrials",
        "GFS": "Information Technology",
        "INSM": "Health Care",
        "JD": "Consumer Discretionary",
        "LCID": "Consumer Discretionary",
        "MDB": "Information Technology",
        "MDLN": "Health Care",
        "MELI": "Consumer Discretionary",
        "MSTR": "Information Technology",
        "NBIS": "Information Technology",
        "NTES": "Communication Services",
        "OKTA": "Information Technology",
        "PDD": "Consumer Discretionary",
        "PTON": "Consumer Discretionary",
        "RIVN": "Consumer Discretionary",
        "RKLB": "Industrials",
        "SGEN": "Health Care",
        "SHOP": "Information Technology",
        "SIRI": "Communication Services",
        "SPCX": "Industrials",
        "SPLK": "Information Technology",
        "TCOM": "Consumer Discretionary",
        "TEAM": "Information Technology",
        "TRI": "Industrials",
        "TTD": "Communication Services",
        "ZM": "Information Technology",
        "ZS": "Information Technology",
    }
)


def nasdaq100_universe(
    changes: pd.DataFrame,
    as_of: Any,
    start: Any = "2007-02-01",
    members: Iterable[str] = NASDAQ100_MEMBERS,
    members_as_of: Any = NASDAQ100_MEMBERS_AS_OF,
    aliases: Optional[Mapping[str, str]] = None,
) -> PointInTimeUniverse:
    """
    Build the point-in-time Nasdaq-100 from a member list and a change log.

    ``changes`` has the columns ``date``, ``added``, ``removed`` (and, for the names, ``added_name`` and
    ``removed_name``). Changes dated after ``members_as_of`` are applied to ``members`` first.
    """
    alias = {str(k): str(v) for k, v in dict(aliases or {}).items()}
    current: List[str] = [alias.get(str(m), str(m)) for m in members]
    pinned, now = _ts(members_as_of), _ts(as_of)
    log = changes.dropna(subset=["date"]).sort_values("date", kind="mergesort").reset_index(drop=True)
    later = log[(log["date"] > pinned) & (log["date"] <= now)]
    missed: List[str] = []
    for i, row in later.iterrows():
        gone, new = (None if pd.isna(row[c]) else alias.get(str(row[c]), str(row[c])) for c in ("removed", "added"))
        if gone is not None:
            if gone in current:
                current.remove(gone)
            elif gone != new:
                missed.append(f"{row['date'].date()}: '{gone}' was removed but is not in the pinned list; skipped.")
                log.loc[i, "removed"] = None
        if new is not None and new not in current:
            current.append(new)
    if now < pinned:
        # Asked for a day before the list was taken: undo what happened in between
        undo = log[(log["date"] > now) & (log["date"] <= pinned)]
        for _, row in undo.iloc[::-1].iterrows():
            gone, new = (None if pd.isna(row[c]) else alias.get(str(row[c]), str(row[c])) for c in ("removed", "added"))
            if new is not None and new in current and new != gone:
                current.remove(new)
            if gone is not None and gone not in current:
                current.append(gone)
    universe = PointInTimeUniverse.from_changes(
        current_members=current,
        changes=log,
        as_of=now,
        start=start,
        aliases=alias or None,
        name="Nasdaq-100 (Wikipedia)",
        source="Member list of December 2026 rolled through Wikipedia's log of changes",
        notes=missed,
    )
    names = {}
    for ticker_col, name_col in (("added", "added_name"), ("removed", "removed_name")):
        if name_col in log.columns:
            rows = log.dropna(subset=[ticker_col, name_col])
            names.update({alias.get(str(t), str(t)): str(n) for t, n in zip(rows[ticker_col], rows[name_col])})
    meta = pd.DataFrame(index=pd.Index(universe.ids, name="ticker"))
    meta["name"] = [names.get(t) for t in meta.index]
    meta["gics_sector"] = [NASDAQ100_SECTORS.get(t) for t in meta.index]
    universe.metadata = meta
    return universe


def fetch_nasdaq100_universe(
    start: Any = "2007-02-01",
    aliases: Optional[Mapping[str, str]] = None,
    http: Optional[HttpClient] = None,
    max_age_days: float = 1.0,
) -> PointInTimeUniverse:
    """Download Wikipedia's change log and return the point-in-time Nasdaq-100."""
    client = http or HttpClient(user_agent="python-factorlab")
    html = client.get_text(NASDAQ100_CHANGES_WIKIPEDIA_URL, max_age=float(max_age_days) * 86400.0)
    changes = _find_changes(_html_tables(html))
    if changes is None:
        raise DataSourceError(
            f"{NASDAQ100_CHANGES_WIKIPEDIA_URL} has no table of additions and removals (a ticker column under 'Added' "
            "and one under 'Removed'); its layout has changed."
        )
    return nasdaq100_universe(changes, as_of=pd.Timestamp(_dt.date.today()), start=_ts(start), aliases=aliases)


def fetch_us_large_universe(
    start: Any = "2007-02-01",
    aliases: Optional[Mapping[str, str]] = None,
    http: Optional[HttpClient] = None,
    max_age_days: float = 1.0,
) -> PointInTimeUniverse:
    """
    S&P 500 and Nasdaq-100 through time as one universe: a member of either index on a day is a member that day.

    ``metadata`` has ``name``, ``cik`` and ``gics_sector`` where a source gives them, and ``in_nasdaq100`` (today).
    """
    start_ts = max(_ts(start), _ts("2007-02-01"))
    sp500 = fetch_sp500_universe(start=start_ts, aliases=aliases, http=http, max_age_days=max_age_days)
    nasdaq = fetch_nasdaq100_universe(start=start_ts, aliases=aliases, http=http, max_age_days=max_age_days)
    out = sp500.union(nasdaq, name="S&P 500 and Nasdaq-100 (Wikipedia)")
    meta = out.metadata if out.metadata is not None else pd.DataFrame(index=pd.Index(out.ids, name="ticker"))
    today = set(nasdaq.members(nasdaq.known_through))
    meta["in_nasdaq100"] = [t in today for t in meta.index]
    out.metadata = meta
    return out
