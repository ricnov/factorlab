from typing import Union
import numpy as np
import pandas as pd

from factorlab.factors.analysis.quantiles import _assign_cs_quantiles


def factor_autocorrelation(
    factor: Union[pd.Series, pd.DataFrame],
    lag: int = 1,
    method: str = "spearman",
) -> pd.Series:
    """Computes cross-sectional rank/linear autocorrelation of a factor at `lag` active trading periods per asset."""
    if lag < 1:
        raise ValueError("lag must be >= 1.")
    if method not in {"spearman", "pearson", "kendall"}:
        raise ValueError(f"Unsupported correlation method '{method}'.")
    f_s = factor.iloc[:, 0] if isinstance(factor, pd.DataFrame) else factor.copy()
    if not isinstance(f_s.index, pd.MultiIndex):
        raise ValueError("factor_autocorrelation requires a MultiIndex (date, ticker) input.")

    s_clean = f_s.astype("float64").dropna().sort_index()
    all_dates = f_s.sort_index().index.get_level_values(0).unique()
    if s_clean.empty:
        return pd.Series(np.nan, index=all_dates, name=f"autocorr_lag_{lag}", dtype="float64")

    s_lag = s_clean.groupby(level=1).shift(int(lag))
    pair = pd.DataFrame({"cur": s_clean, "prv": s_lag})

    ac = {}
    for dt, grp in pair.groupby(level=0):
        v = grp.dropna()
        if len(v) < 3 or v["cur"].nunique() < 2 or v["prv"].nunique() < 2:
            ac[dt] = np.nan
        else:
            ac[dt] = float(v["cur"].corr(v["prv"], method=method))
    return pd.Series(ac, name=f"autocorr_lag_{lag}", dtype="float64").reindex(all_dates)


def quantile_turnover(
    factor: Union[pd.Series, pd.DataFrame],
    quantiles: int = 5,
    lag: int = 1,
) -> pd.DataFrame:
    """Computes fraction of assets turning over in each cross-sectional quantile bucket over `lag` periods."""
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

    bins = _assign_cs_quantiles(s_sorted, q)
    prev_bins = bins.groupby(level=1).shift(int(lag))
    pair = pd.DataFrame({"cur": bins, "prv": prev_bins})

    rows = {dt: {b: np.nan for b in range(1, q + 1)} for dt in all_dates}
    for dt, grp in pair.groupby(level=0):
        tickers = grp.index.get_level_values(1)
        cur_vals = grp["cur"].to_numpy()
        prv_vals = grp["prv"].to_numpy()
        has_any_prev = bool(np.any(np.isfinite(prv_vals)))
        row_to = {}
        for b in range(1, q + 1):
            if not has_any_prev:
                row_to[b] = np.nan
                continue
            cur_set = set(tickers[cur_vals == b])
            prv_set = set(tickers[prv_vals == b])
            denom = float(max(len(cur_set), len(prv_set)))
            if denom == 0.0 or not prv_set:
                row_to[b] = np.nan
            else:
                row_to[b] = float(np.clip(1.0 - (len(cur_set & prv_set) / denom), 0.0, 1.0))
        rows[dt] = row_to

    return pd.DataFrame.from_dict(rows, orient="index").reindex(index=all_dates, columns=list(range(1, q + 1)))
