from typing import Dict, Union
import numpy as np
import pandas as pd

from factorlab.factors.analysis.ic import _newey_west_se_mean


def _assign_cs_quantiles(s: pd.Series, q: int) -> pd.Series:
    """
    Assign cross-sectional quantile buckets {1..q} per date.
    Uses average rank by default; if ties/zero-inflation collapse outer buckets so fewer than `q`
    buckets are populated despite `count >= q` and `nunique >= 2`, breaks ties deterministically
    on those dates so top-minus-bottom quantile spreads remain well-defined.
    """
    pct = s.groupby(level=0).rank(pct=True, method="average")
    bins = np.ceil(pct * q).clip(1.0, float(q)).astype(int)
    bucket_counts = bins.groupby(level=0).transform("nunique")
    collapsed = bucket_counts < q
    if bool(collapsed.any()):
        pct_first = s[collapsed].groupby(level=0).rank(pct=True, method="first")
        bins.loc[collapsed] = np.ceil(pct_first * q).clip(1.0, float(q)).astype(int)
    return bins


def compute_quantile_returns(
    factor: Union[pd.Series, pd.DataFrame],
    forward_returns: Union[pd.Series, pd.DataFrame],
    quantiles: int = 5,
    ret_type: str = "simple",
) -> pd.DataFrame:
    """
    Assigns cross-sectional quantile bins {1..quantiles} at each timestamp and computes
    equal-weighted simple forward returns per quantile bucket.
    """
    if int(quantiles) < 2:
        raise ValueError("quantiles must be >= 2.")
    if ret_type not in {"simple", "log"}:
        raise ValueError("ret_type must be 'simple' or 'log'.")
    q = int(quantiles)

    f_s = factor.iloc[:, 0] if isinstance(factor, pd.DataFrame) else factor.copy()
    r_s = forward_returns.iloc[:, 0] if isinstance(forward_returns, pd.DataFrame) else forward_returns.copy()

    if not isinstance(f_s.index, pd.MultiIndex):
        raise ValueError("compute_quantile_returns requires MultiIndex (date, ticker) inputs.")

    panel = pd.DataFrame({"f": f_s.astype("float64"), "r": r_s.reindex(f_s.index).astype("float64")}).dropna().sort_index()
    if panel.empty:
        return pd.DataFrame(columns=list(range(1, q + 1)), dtype="float64")

    if ret_type == "log":
        panel["r"] = np.expm1(panel["r"])

    all_dates = panel.index.get_level_values(0).unique()
    counts = panel.groupby(level=0)["f"].transform("count")
    nuniq = panel.groupby(level=0)["f"].transform("nunique")
    panel = panel[(counts >= q) & (nuniq >= 2)]
    if panel.empty:
        return pd.DataFrame(index=all_dates, columns=list(range(1, q + 1)), dtype="float64")

    panel["quantile"] = _assign_cs_quantiles(panel["f"], q)

    q_rets = panel.groupby([panel.index.get_level_values(0), "quantile"])["r"].mean().unstack("quantile")
    return q_rets.reindex(index=all_dates, columns=list(range(1, q + 1)))


def quantile_spread(
    quantile_returns: pd.DataFrame,
    ann_factor: int = 252,
    horizon: int = 1,
) -> Dict[str, Union[pd.Series, float]]:
    """Computes top-minus-bottom quantile return spread, annualized Sharpe, HAC t-stat, and rank monotonicity."""
    if int(horizon) < 1:
        raise ValueError("horizon must be >= 1.")
    h = int(horizon)
    if quantile_returns.empty or quantile_returns.shape[1] < 2:
        return {
            "spread_series": pd.Series(dtype="float64"),
            "mean_spread": np.nan,
            "spread_sharpe": np.nan,
            "spread_t_stat": np.nan,
            "monotonicity": np.nan,
        }

    cols = sorted(quantile_returns.columns)
    spread = (quantile_returns[cols[-1]] - quantile_returns[cols[0]]).dropna()
    mean_sp = float(spread.mean()) if len(spread) > 0 else np.nan
    std_sp = float(spread.std(ddof=1)) if len(spread) > 1 else np.nan
    sharpe = float((mean_sp / std_sp) * np.sqrt(float(ann_factor) / float(h))) if (len(spread) > 1 and std_sp > 0.0) else np.nan
    se_mean = _newey_west_se_mean(spread.to_numpy(dtype="float64"), max_lags=h - 1) if (len(spread) > 1 and std_sp > 0.0) else np.nan
    t_stat = float(mean_sp / se_mean) if (np.isfinite(se_mean) and se_mean > 0.0) else np.nan

    q_means = quantile_returns[cols].mean()
    mono = float(pd.Series(cols, dtype="float64").corr(pd.Series(q_means.values, dtype="float64"), method="spearman"))
    return {
        "spread_series": spread,
        "mean_spread": mean_sp,
        "spread_sharpe": sharpe,
        "spread_t_stat": t_stat,
        "monotonicity": mono,
    }
