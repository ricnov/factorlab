"""
How crowded a stock is among hedge-fund-like managers, as a style exposure for the factor risk model.

Managers who follow similar ideas own the same stocks, and when some of them have to sell, those stocks fall together
whatever their size, value or momentum. Brown, Howard and Lundblad (2022) measure the crowding of a stock by the days of
trading its hedge fund holders would need to sell everything. They find that the return of crowded over uncrowded stocks is
distinct from the usual risk factors, and that the funds most exposed to it lose more when the industry is in distress.
:func:`fund_crowding` computes this measure from Form 13F, with the managers that behave like hedge funds in place of a
commercial list (:mod:`factorlab.data.sources.sec_13f`).

It is not one of the default styles. Join it to the panel and name it::

    panel = panel.join(fund_ownership_panel(panel.index, fund_ownership_table(books)))      # from the SEC, see the module above
    panel = panel.join(fund_crowding(panel))
    model = FactorRiskModel(style_factors=styles + ["fund_crowding"], **settings).fit(panel)

References
----------
* Brown, G., Howard, P. and Lundblad, C. (2022), "Crowded Trades and Tail Risk", Review of Financial Studies 35(7),
  3231-3271.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from factorlab.risk.characteristics import _Grid, _window_sum

__all__ = ["fund_crowding"]


def fund_crowding(
    panel: pd.DataFrame,
    ownership_col: str = "fund_ownership",
    cap_col: str = "mkt_cap",
    dollar_volume_col: str = "dollar_volume",
    window: int = 63,
    min_periods: Optional[int] = None,
) -> pd.Series:
    """
    Log of the days of trading that the focused managers' holdings amount to.

    ``log(ownership * capitalization / mean dollar volume of the last window bars)``: 0 is one day of the stock's whole volume.

    Parameters
    ----------
    panel : pd.DataFrame
        Indexed by ``(date, asset)``.
    ownership_col : str
        Share of the company the managers hold, as known on the day
        (:func:`~factorlab.data.sources.sec_13f.fund_ownership_panel`).
    cap_col, dollar_volume_col : str
        Market capitalization, and value traded on the day in the same currency.
    window, min_periods : int
        Bars of the mean volume, and fewest of them with a volume (default: two thirds).

    Returns
    -------
    pd.Series
        ``"fund_crowding"`` on the panel's index. Missing where nobody holds the stock, where one of the inputs is missing, and
        before ``min_periods`` bars. Each value uses data up to its own day only.

    Notes
    -----
    On the S&P 500 from 2016 to 2026, against a model with twelve industries and eighteen styles, this was the only one of four
    candidates (with short interest, and exposures to artificial intelligence and to China read from annual reports) that did
    better than every one of its placebos: see ``docs/ownership_factors.md``, section 5.
    """
    if not isinstance(panel, pd.DataFrame) or not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
        raise TypeError("panel must be a DataFrame indexed by (date, asset).")
    if panel.index.has_duplicates:
        raise ValueError("panel has duplicate (date, asset) rows.")
    for column in (ownership_col, cap_col, dollar_volume_col):
        if column not in panel.columns:
            raise ValueError(f"panel has no '{column}' column.")
    window = int(window)
    need = -(-2 * window // 3) if min_periods is None else int(min_periods)
    if window < 1 or not 1 <= need <= window:
        raise ValueError("window must be >= 1 and min_periods between 1 and window.")

    grid = _Grid(panel.index)
    held, cap, traded = (grid.wide(panel[c]) for c in (ownership_col, cap_col, dollar_volume_col))
    seen = np.isfinite(traded) & (traded >= 0.0)
    count = _window_sum(seen.astype(float), window)
    with np.errstate(divide="ignore", invalid="ignore"):
        usual = np.where(count >= need, _window_sum(np.where(seen, traded, 0.0), window) / count, np.nan)
        days = held * cap / usual
        out = np.where(np.isfinite(days) & (days > 0.0), np.log(np.where(days > 0.0, days, 1.0)), np.nan)
    return pd.Series(out[grid.di, grid.ai], index=panel.index, name="fund_crowding")
