"""Weights by capitalisation when free share counts are only partly known."""
from __future__ import annotations

from types import MappingProxyType
from typing import Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd

__all__ = ["SHARE_CLASSES", "cap_weight_basis"]

#: Second listed share class of a company -> its first one. ``mkt_cap`` holds the whole company in both rows.
SHARE_CLASSES: Mapping[str, str] = MappingProxyType(
    {
        "GOOG": "GOOGL",
        "FOX": "FOXA",
        "NWS": "NWSA",
        "UA": "UAA",
        "DISCK": "DISCA",
        "CMCSK": "CMCSA",
        "LBTYK": "LBTYA",
        "LILAK": "LILA",
        "LMCK": "LMCA",
        "VIA": "VIAB",
        "BRK-A": "BRK-B",
        "BF-A": "BF-B",
        "HEI-A": "HEI",
        "LEN-B": "LEN",
    }
)


def cap_weight_basis(
    panel: pd.DataFrame,
    cap_col: str = "mkt_cap",
    universe_col: Optional[str] = "in_universe",
    min_share: float = 0.5,
    min_names: int = 3,
    return_coverage: bool = False,
    companies: Optional[Mapping[str, str]] = None,
) -> Union[pd.Series, Tuple[pd.Series, pd.Series]]:
    """
    A size to weight each stock by on every date, also where capitalisations are only partly known.

    Free share counts start late and come one company at a time: a history
    can have no capitalisation for two years, then one stock with a value,
    then five. Weights that are the capitalisation where it is known and
    nothing elsewhere turn such a stretch into an index of one stock, and a
    regression on it into a regression on five. This function gives every
    row a positive number to weight by:

    * on a date on which at least ``min_names`` stocks of the universe and at
      least the share ``min_share`` of them have a positive capitalisation,
      a stock keeps its own and a stock without one gets the median of the
      known ones (it is neither dropped nor made the smallest);
    * on any other date every stock gets 1.0, which is equal weights.

    A company with two share classes in the universe (GOOGL and GOOG) has its
    whole capitalization in both rows and would count twice, so it is divided
    by the number of its classes that are members on the date.

    The numbers of one date are comparable with each other only. Normalize
    them within the date for index weights, or pass the column as the
    ``weight_col`` of :class:`~factorlab.risk.FactorRiskModel`. For factors
    that need the capitalisation itself (size, valuation ratios) keep
    ``cap_col``: a median is no measurement.

    Parameters
    ----------
    panel : pd.DataFrame
        ``(date, ticker)`` panel with ``cap_col``.
    universe_col : str, optional
        Boolean column; coverage is counted and the median taken among its
        members. Absent or ``None``: every row counts.
    return_coverage : bool
        Also return a boolean Series indexed by date: True where the date is
        weighted by capitalisation, False where by equal weights.
    companies : mapping, optional
        Ticker of a share class -> name of the company (or its first ticker);
        default :data:`SHARE_CLASSES`. An empty mapping divides nothing.
    """
    if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
        raise ValueError("panel must have a (date, ticker) MultiIndex.")
    if cap_col not in panel.columns:
        raise ValueError(f"panel has no '{cap_col}' column.")
    if not 0.0 < float(min_share) <= 1.0:
        raise ValueError("min_share must lie in (0, 1].")
    cap = pd.to_numeric(panel[cap_col], errors="coerce").astype(float)
    cap = cap.where(np.isfinite(cap) & (cap > 0.0))
    if universe_col is not None and universe_col in panel.columns:
        flag = panel[universe_col]
        member = flag.where(flag.notna(), False).astype(bool)
    else:
        member = pd.Series(True, index=panel.index)
    day = panel.index.get_level_values(0)
    known = (cap.notna() & member).groupby(day).sum()
    members = member.groupby(day).sum()
    covered = (known >= max(int(min_names), 1)) & (known >= float(min_share) * members)
    median = cap.where(member).groupby(day).median()
    row_covered = covered.reindex(day).to_numpy(dtype=bool)
    filled = cap.fillna(pd.Series(median.reindex(day).to_numpy(dtype=float), index=panel.index))
    same = SHARE_CLASSES if companies is None else dict(companies)
    ticker = panel.index.get_level_values(1)
    if same and ticker.isin(list(same)).any():
        owner = pd.Series(np.asarray([same.get(t, t) for t in ticker], dtype=object), index=panel.index)
        shared = owner.isin(set(owner[ticker.isin(list(same))])) & member
        classes = shared[shared].groupby([day[shared.to_numpy()], owner[shared]]).transform("sum")
        filled.loc[classes.index] = filled.loc[classes.index] / classes.astype(float)
    basis = pd.Series(np.where(row_covered, filled.to_numpy(dtype=float), 1.0), index=panel.index, name="cap_weight_basis")
    if return_coverage:
        return basis, covered.rename("cap_weighted")
    return basis
