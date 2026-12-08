from typing import Dict, Union
import numpy as np
import pandas as pd


def compute_ic(
    factor: Union[pd.Series, pd.DataFrame],
    forward_returns: Union[pd.Series, pd.DataFrame],
    method: str = "spearman",
) -> Union[pd.Series, pd.DataFrame]:
    """
    Computes cross-sectional Information Coefficient (IC) per timestamp between factor values
    and forward asset returns on a MultiIndex (date, ticker) panel.
    """
    if method not in {"spearman", "pearson", "kendall"}:
        raise ValueError(f"Unsupported correlation method '{method}'.")

    f_df = factor.to_frame("factor") if isinstance(factor, pd.Series) else factor.copy()
    r_s = forward_returns.iloc[:, 0] if isinstance(forward_returns, pd.DataFrame) else forward_returns.copy()

    if not isinstance(f_df.index, pd.MultiIndex) or not isinstance(r_s.index, pd.MultiIndex):
        raise ValueError("compute_ic requires MultiIndex (date, ticker) inputs.")

    aligned_r = r_s.reindex(f_df.index).astype("float64")
    out = {}
    for col in f_df.columns:
        pair = pd.DataFrame({"f": f_df[col].astype("float64"), "r": aligned_r}).dropna()
        if pair.empty:
            out[col] = pd.Series(dtype="float64")
            continue

        def _corr_grp(g: pd.DataFrame) -> float:
            if len(g) < 3 or g["f"].nunique() < 2 or g["r"].nunique() < 2:
                return np.nan
            return float(g["f"].corr(g["r"], method=method))

        out[col] = pair.groupby(level=0).apply(_corr_grp)

    res_df = pd.DataFrame(out)
    return res_df.iloc[:, 0] if isinstance(factor, pd.Series) else res_df


def _newey_west_se_mean(arr: np.ndarray, max_lags: int) -> float:
    """Newey-West (1987) Bartlett-kernel HAC standard error of the sample mean."""
    n = len(arr)
    if n <= 1:
        return np.nan
    if max_lags <= 0:
        s = float(np.std(arr, ddof=1))
        return (s / np.sqrt(n)) if s > 0.0 else np.nan
    u = arr - float(np.mean(arr))
    gamma0 = float(np.dot(u, u)) / float(n)
    if gamma0 <= 0.0:
        return np.nan
    L = min(int(max_lags), n - 1)
    hac_cov = gamma0
    for k in range(1, L + 1):
        weight = 1.0 - (float(k) / float(L + 1))
        gammak = float(np.dot(u[k:], u[:-k])) / float(n)
        hac_cov += 2.0 * weight * gammak
    # Finite-sample Bartlett variance is PSD; guard floating precision edge cases
    hac_var_mean = max(hac_cov, 1e-18 * gamma0) / float(n)
    return float(np.sqrt(hac_var_mean))


def ic_summary(
    ic: Union[pd.Series, pd.DataFrame],
    ann_factor: int = 252,
    horizon: int = 1,
) -> Union[Dict[str, float], pd.DataFrame]:
    """
    Computes summary statistics (mean IC, std IC, annualized ICIR, t-stat, hit rate) from an IC series.

    When `horizon > 1`, overlapping `h`-period forward returns induce MA(h-1) autocorrelation in IC_t;
    `t_stat` uses Newey-West Bartlett HAC standard errors (`max_lags = horizon - 1`) and `icir` scales by
    `sqrt(ann_factor / horizon)`.
    """
    if int(horizon) < 1:
        raise ValueError("horizon must be >= 1.")
    h = int(horizon)

    def _summarize_1d(s: pd.Series) -> Dict[str, float]:
        clean = s.dropna().astype("float64")
        n = len(clean)
        if n == 0:
            return {"mean_ic": np.nan, "std_ic": np.nan, "icir": np.nan, "t_stat": np.nan, "hit_rate": np.nan, "n_obs": 0}
        mean_v = float(clean.mean())
        std_v = float(clean.std(ddof=1)) if n > 1 else np.nan
        icir = float((mean_v / std_v) * np.sqrt(float(ann_factor) / float(h))) if (n > 1 and std_v > 0.0) else np.nan
        se_mean = _newey_west_se_mean(clean.to_numpy(dtype="float64"), max_lags=h - 1) if (n > 1 and std_v > 0.0) else np.nan
        t_stat = float(mean_v / se_mean) if (np.isfinite(se_mean) and se_mean > 0.0) else np.nan
        hit_rate = float((clean > 0.0).mean())
        return {
            "mean_ic": mean_v,
            "std_ic": std_v,
            "icir": icir,
            "t_stat": t_stat,
            "hit_rate": hit_rate,
            "n_obs": n,
        }

    if isinstance(ic, pd.Series):
        return _summarize_1d(ic)
    return pd.DataFrame({col: _summarize_1d(ic[col]) for col in ic.columns}).T
