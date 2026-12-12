from typing import Dict, Union
import numpy as np
import pandas as pd


def _ic_by_date(frame: pd.DataFrame, target: np.ndarray, method: str, min_names: int):
    """
    Cross-sectional correlation per date for every column of `frame`, without a Python loop over dates.

    Returns the sorted dates and, per column, the IC and the number of valid pairs on each date.
    Spearman is the Pearson correlation of average ranks, which is what `Series.corr(method="spearman")` computes.
    """
    codes, dates = pd.factorize(frame.index.get_level_values(0), sort=True)
    n_dates = len(dates)
    out = {}
    for column in frame.columns:
        values = frame[column].astype("float64").to_numpy()
        ok = ~(np.isnan(values) | np.isnan(target))
        group, x, y = codes[ok], values[ok], target[ok]
        # A date where the factor or the return is the same for every name has no correlation.
        flat = np.ones(n_dates, dtype=bool)
        if len(group):
            spread = pd.DataFrame({"x": x, "y": y}).groupby(group).agg(["min", "max"])
            flat[spread.index.to_numpy()] = (spread[("x", "min")] == spread[("x", "max")]).to_numpy() | (
                spread[("y", "min")] == spread[("y", "max")]
            ).to_numpy()
            if method == "spearman":
                x = pd.Series(x).groupby(group).rank().to_numpy()
                y = pd.Series(y).groupby(group).rank().to_numpy()
        count = np.bincount(group, minlength=n_dates).astype("float64")
        with np.errstate(divide="ignore", invalid="ignore"):
            x = x - (np.bincount(group, weights=x, minlength=n_dates) / count)[group]
            y = y - (np.bincount(group, weights=y, minlength=n_dates) / count)[group]
            sxx = np.bincount(group, weights=x * x, minlength=n_dates)
            syy = np.bincount(group, weights=y * y, minlength=n_dates)
            sxy = np.bincount(group, weights=x * y, minlength=n_dates)
            ic = sxy / np.sqrt(sxx * syy)
        ic[(count < int(min_names)) | flat | ~np.isfinite(ic)] = np.nan
        out[column] = (np.clip(ic, -1.0, 1.0), count)
    return dates, out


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
    if method in {"spearman", "pearson"}:
        # Same numbers as the per-date `Series.corr`, computed for all dates at once.
        dates, by_col = _ic_by_date(f_df, aligned_r.to_numpy(dtype="float64"), method=method, min_names=3)
        level_name = f_df.index.names[0]
        for col, (ic, count) in by_col.items():
            seen = count > 0
            out[col] = pd.Series(ic[seen], index=pd.Index(dates[seen], name=level_name), dtype="float64")
        res_df = pd.DataFrame(out)
        return res_df.iloc[:, 0] if isinstance(factor, pd.Series) else res_df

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


def ic_decay(
    factor: Union[pd.Series, pd.DataFrame],
    returns: Union[pd.Series, pd.DataFrame],
    horizons=(1, 5, 10, 21, 63),
    method: str = "spearman",
    ann_factor: int = 252,
) -> pd.DataFrame:
    """
    Information Coefficient by forecast horizon.

    Parameters
    ----------
    factor : pd.Series or pd.DataFrame
        Factor values on a MultiIndex (date, ticker) panel. The value at date t must use data <= t.
    returns : pd.Series or pd.DataFrame
        One-period simple returns on the same panel; the value at date t is the return earned over (t-1, t].
    horizons : iterable of int
        Forecast horizons in bars.

    Returns
    -------
    pd.DataFrame indexed by horizon with columns:
        mean_ic, icir, t_stat, hit_rate, n_obs : IC of the factor at t against the cumulative return over
            (t, t+h], with Newey-West HAC t-statistics using h-1 lags (overlapping horizons).
        marginal_ic, marginal_t_stat : IC against the single-period return of bar t+h only. This is the
            decay profile of the signal: how much information is left for a trade delayed by h-1 bars.
    """
    from factorlab.targets.forward_returns import ForwardReturns

    hs = sorted({int(h) for h in horizons})
    if not hs or hs[0] < 1:
        raise ValueError("horizons must be positive integers.")
    f_s = factor.iloc[:, 0] if isinstance(factor, pd.DataFrame) else factor.copy()
    r_s = returns.iloc[:, 0] if isinstance(returns, pd.DataFrame) else returns.copy()
    if not isinstance(f_s.index, pd.MultiIndex) or not isinstance(r_s.index, pd.MultiIndex):
        raise ValueError("ic_decay requires MultiIndex (date, ticker) inputs.")

    r_df = r_s.astype("float64").replace([np.inf, -np.inf], np.nan).sort_index().to_frame("ret")
    r_df = r_df.loc[~r_df.index.duplicated(keep="last")]
    wide_r = r_df["ret"].unstack(level=1).sort_index()

    rows = {}
    for h in hs:
        fwd = ForwardReturns(input_col="ret", horizon=h, ret_type="simple", is_price=False).fit_transform(r_df)[f"fwd_ret_{h}"]
        cum_stats = ic_summary(compute_ic(f_s, fwd, method=method), ann_factor=ann_factor, horizon=h)
        marg = wide_r.shift(-h).stack(future_stack=True)
        marg_stats = ic_summary(compute_ic(f_s, marg, method=method), ann_factor=ann_factor, horizon=1)
        rows[h] = {
            "mean_ic": cum_stats["mean_ic"],
            "icir": cum_stats["icir"],
            "t_stat": cum_stats["t_stat"],
            "hit_rate": cum_stats["hit_rate"],
            "n_obs": cum_stats["n_obs"],
            "marginal_ic": marg_stats["mean_ic"],
            "marginal_t_stat": marg_stats["t_stat"],
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "horizon"
    return out
