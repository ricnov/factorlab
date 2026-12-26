"""
The top-down half of an expected return: what is expected of a whole sector.

:func:`sector_view` uses the one signal for sectors that has some support: those that did well over the past six to
twelve months tend to do well for another half a year (industry momentum, Moskowitz and Grinblatt 1999). The view is
small on purpose. Measured in December 2026 on the US industries of Ken French since 1926 and on sector ETFs of both
regions, the rank correlation with the next half-year was about 0.10 before the paper appeared and 0.04 to 0.06 since
2000, which is no longer statistically significant (t of 1.0 to 1.6; 0.04 in the ETFs one can buy).

Not used, because the same data gave them no support: the last month's return, long-term reversal, low volatility,
valuation, larger views when sectors move apart more, momentum of countries inside the euro area and of the US against
the euro area.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

__all__ = ["SECTOR_VIEW", "group_returns", "sector_view"]

#: Expected return of a sector against its market over 126 days for one standard deviation of momentum: a rank
#: correlation of 0.03 times the usual spread of 8% between the half-year returns of sectors.
SECTOR_VIEW = 0.0025


def group_returns(
    returns: pd.DataFrame, size: pd.DataFrame, member: pd.DataFrame, labels: Mapping[str, str], min_names: int = 3
) -> pd.DataFrame:
    """
    Daily return of each group of shares, weighted by the market values of the day before.

    ``labels`` maps a share to its group. A day on which fewer than ``min_names`` shares of a group have a return is
    missing.
    """
    names = [t for t in returns.columns if str(labels.get(t, "") or "") not in ("", "nan", "None")]
    r = returns[names]
    w = size.reindex(index=r.index, columns=names).where(member.reindex(index=r.index, columns=names).fillna(False).astype(bool))
    w = w.shift(1).where(r.notna())
    group = pd.Index([str(labels[t]) for t in names])
    out = {}
    for g in sorted(set(group)):
        mine = np.asarray(group == g)
        ww, rr = w.loc[:, mine], r.loc[:, mine]
        total = ww.sum(axis=1)
        ok = (ww.notna().sum(axis=1) >= int(min_names)) & (total > 0.0)
        out[g] = ((ww * rr).sum(axis=1) / total.where(total > 0.0)).where(ok)
    return pd.DataFrame(out, index=r.index)


def sector_view(groups: pd.DataFrame, market: pd.Series, day: Any, holding_days: float = 126.0, size: float = SECTOR_VIEW) -> pd.DataFrame:
    """
    Expected return of each sector above its market over ``holding_days``, from the momentum of the sectors.

    The signal is the average of two standard scores across the sectors: the return from 12 months to one month ago
    and the return from 6 months to one month ago, both against the market. The forecast is ``size`` for each standard
    deviation of the signal, which counts up to two. Nothing after ``day`` is used.

    Returns one row per sector with ``past`` (12-month return against the market, without the last month), ``score``
    and ``view``.
    """
    past = groups.loc[: pd.Timestamp(day)]
    active = past.sub(market.reindex(past.index).fillna(0.0), axis=0)
    known = active.notna()
    total = active.fillna(0.0).cumsum()
    n = len(active)
    out = pd.DataFrame({"past": np.nan, "score": 0.0, "view": 0.0}, index=pd.Index(groups.columns, name="sector"))
    if n < 253:
        return out
    scores = []
    for start in (252, 126):
        move = total.iloc[n - 22] - total.iloc[n - 1 - start]
        move = move.where(known.iloc[n - start : n - 21].mean() >= 0.9)
        if start == 252:
            out["past"] = move
        spread = float(move.std(ddof=0)) if int(move.notna().sum()) >= 3 else 0.0
        scores.append((move - move.mean()) / spread if spread > 0.0 else move * np.nan)
    z = (scores[0] + scores[1]) / 2.0
    if int(z.notna().sum()) < 3 or not float(z.std(ddof=0)) > 0.0:
        return out
    z = ((z - z.mean()) / float(z.std(ddof=0))).clip(-2.0, 2.0)
    out["score"] = z.fillna(0.0)
    out["view"] = float(size) * np.sqrt(float(holding_days) / 126.0) * out["score"]
    return out
