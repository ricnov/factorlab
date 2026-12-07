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


def ic_summary(ic: Union[pd.Series, pd.DataFrame], ann_factor: int = 252) -> Union[Dict[str, float], pd.DataFrame]:
    """Computes summary statistics (mean IC, std IC, annualized ICIR, t-stat, hit rate) from an IC series."""
    def _summarize_1d(s: pd.Series) -> Dict[str, float]:
        clean = s.dropna().astype("float64")
        n = len(clean)
        if n == 0:
            return {"mean_ic": np.nan, "std_ic": np.nan, "icir": np.nan, "t_stat": np.nan, "hit_rate": np.nan, "n_obs": 0}
        mean_v = float(clean.mean())
        std_v = float(clean.std(ddof=1)) if n > 1 else np.nan
        icir = float((mean_v / std_v) * np.sqrt(ann_factor)) if (n > 1 and std_v > 0.0) else np.nan
        t_stat = float((mean_v / std_v) * np.sqrt(n)) if (n > 1 and std_v > 0.0) else np.nan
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
