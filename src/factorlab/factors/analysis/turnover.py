from typing import Union
import numpy as np
import pandas as pd


def factor_autocorrelation(
    factor: Union[pd.Series, pd.DataFrame],
    lag: int = 1,
    method: str = "spearman",
) -> pd.Series:
    """Computes cross-sectional rank/linear autocorrelation of a factor at `lag` periods."""
    if lag < 1:
        raise ValueError("lag must be >= 1.")
    f_s = factor.iloc[:, 0] if isinstance(factor, pd.DataFrame) else factor.copy()
    if not isinstance(f_s.index, pd.MultiIndex):
        raise ValueError("factor_autocorrelation requires a MultiIndex (date, ticker) input.")

    wide = f_s.sort_index().astype("float64").unstack()
    wide_lag = wide.shift(lag)

    ac = {}
    for dt in wide.index:
        cur = wide.loc[dt]
        prv = wide_lag.loc[dt]
        valid = cur.notna() & prv.notna()
        if valid.sum() < 3 or cur[valid].nunique() < 2 or prv[valid].nunique() < 2:
            ac[dt] = np.nan
        else:
            ac[dt] = float(cur[valid].corr(prv[valid], method=method))
    return pd.Series(ac, name=f"autocorr_lag_{lag}", dtype="float64")


def quantile_turnover(
    factor: Union[pd.Series, pd.DataFrame],
    quantiles: int = 5,
    lag: int = 1,
) -> pd.DataFrame:
    """Computes fraction of assets leaving each cross-sectional quantile bucket over `lag` periods."""
    if int(quantiles) < 2 or int(lag) < 1:
        raise ValueError("quantiles must be >= 2 and lag must be >= 1.")
    q = int(quantiles)
    f_s = factor.iloc[:, 0] if isinstance(factor, pd.DataFrame) else factor.copy()
    if not isinstance(f_s.index, pd.MultiIndex):
        raise ValueError("quantile_turnover requires a MultiIndex (date, ticker) input.")

    s_sorted = f_s.astype("float64").dropna().sort_index()
    if s_sorted.empty:
        return pd.DataFrame(columns=list(range(1, q + 1)), dtype="float64")
    all_dates = s_sorted.index.get_level_values(0).unique()
    counts = s_sorted.groupby(level=0).transform("count")
    nuniq = s_sorted.groupby(level=0).transform("nunique")
    s_sorted = s_sorted[(counts >= q) & (nuniq >= 2)]
    if s_sorted.empty:
        return pd.DataFrame(index=all_dates, columns=list(range(1, q + 1)), dtype="float64")

    pct = s_sorted.groupby(level=0).rank(pct=True, method="average")
    bins = np.ceil(pct * q).clip(1.0, float(q)).astype(int)
    wide_bins = bins.unstack().reindex(all_dates)
    prev_bins = wide_bins.shift(lag)

    rows = {}
    for dt in wide_bins.index:
        cur_row = wide_bins.loc[dt]
        prv_row = prev_bins.loc[dt]
        row_to = {}
        for b in range(1, q + 1):
            cur_set = set(cur_row.index[cur_row == b])
            prv_set = set(prv_row.index[prv_row == b])
            if not cur_set or not prv_set:
                row_to[b] = np.nan
            else:
                row_to[b] = 1.0 - (len(cur_set & prv_set) / float(len(cur_set)))
        rows[dt] = row_to

    return pd.DataFrame.from_dict(rows, orient="index").reindex(columns=list(range(1, q + 1)))
