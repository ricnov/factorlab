"""
Modernized V2 Portfolio Sort Module for FactorLab:
    src/factorlab/portfolio/construction/sorts.py

Audit Passes 2 & 5 Fixes:
  - Pass 2: Explicit non-grouping columns in `groupby.apply` (pandas 2.2/3.0 clean).
  - Pass 5: Chronological `sort_index()` on returns, factors, and weights before
    causal lagging; non-negative compound product guard in fallback `annualized_return`.
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from factorlab.core.utils.utils import infer_freq_str

try:
    from factorlab.analytics.metrics import Metrics
except ImportError:
    Metrics = None


def _infer_sort_ann_factor(unique_dates: pd.DatetimeIndex) -> int:
    if not isinstance(unique_dates, pd.DatetimeIndex) or len(unique_dates) <= 1:
        return 252
    med_sec = float(np.median((unique_dates[1:] - unique_dates[:-1]).total_seconds()))
    if med_sec <= 0.0:
        return 252
    if med_sec < 86400.0 * 0.9:
        return max(1, int(round((365.25 * 86400.0) / med_sec)))
    if med_sec <= 86400.0 * 1.5:
        return 365 if bool((unique_dates.day_of_week >= 5).any()) else 252
    if med_sec <= 86400.0 * 10.0:
        return 52
    if med_sec <= 86400.0 * 45.0:
        return 12
    if med_sec <= 86400.0 * 120.0:
        return 4
    return 1


class PortfolioSort:
    """Single, double, and triple unconditional or conditional portfolio sorting engine."""

    VALID_AGG = {"mean", "median", "quantile", "weighted_mean"}

    def __init__(
        self,
        returns: Union[pd.Series, pd.DataFrame],
        factors: Union[pd.Series, pd.DataFrame],
        factor_bins: Dict[str, Tuple[str, int]],
        lags: int = 1,
        as_conditional: bool = False,
        central_tendency: str = "mean",
        perc: float = 0.5,
        weights: Optional[Union[pd.Series, pd.DataFrame]] = None,
        ls_portfolio: bool = True,
        fill_na: bool = False,
        window_type: str = "expanding",
        window_size: int = 365,
        min_periods: int = 10,
        ret_type: str = "simple",
        ann_factor: Optional[int] = None,
    ):
        if central_tendency not in self.VALID_AGG:
            raise ValueError(f"Invalid central_tendency '{central_tendency}'.")
        if central_tendency == "weighted_mean" and weights is None:
            raise ValueError("central_tendency='weighted_mean' requires `weights`.")
        if ret_type not in {"simple", "log"}:
            raise ValueError("ret_type must be 'simple' or 'log'.")
        if window_type not in {"expanding", "rolling", "fixed"}:
            raise ValueError("window_type must be 'expanding', 'rolling', or 'fixed'.")
        if isinstance(lags, bool) or int(lags) < 0:
            raise ValueError(f"lags must be a non-negative integer, got {lags}.")

        self.returns = returns
        self.factors = factors
        self.factor_bins = factor_bins
        self.lags = int(lags)
        self.as_conditional = bool(as_conditional)
        self.central_tendency = central_tendency
        self.perc = float(perc)
        self.weights = weights
        self.ls_portfolio = bool(ls_portfolio)
        self.fill_na = bool(fill_na)
        self.window_type = window_type
        self.window_size = int(window_size)
        self.min_periods = int(min_periods)
        self.ret_type = ret_type
        self.ann_factor = ann_factor

        self.factor_names: List[str] = []
        self.factor_quantiles: Optional[pd.DataFrame] = None
        self.portfolio_rets: Optional[pd.DataFrame] = None
        self.ls_rets: Optional[pd.Series] = None
        self.metric_df: Optional[pd.DataFrame] = None
        self.freq: Optional[str] = None
        self.index = None

        self._preprocess_data()
        self._validate_factor_bins()

    def _preprocess_data(self) -> None:
        self.factors = self.factors.to_frame(name=self.factors.name or "factor") if isinstance(self.factors, pd.Series) else self.factors.copy()
        self.returns = self.returns.to_frame(name=self.returns.name or "ret") if isinstance(self.returns, pd.Series) else self.returns.iloc[:, [0]].copy()

        if self.weights is not None:
            self.weights = (
                self.weights.to_frame(name="_weight")
                if isinstance(self.weights, pd.Series)
                else self.weights.iloc[:, [0]].rename(columns={self.weights.columns[0]: "_weight"}).copy()
            )

        if isinstance(self.returns.index, pd.MultiIndex):
            if not isinstance(self.returns.index.levels[0], pd.DatetimeIndex):
                self.returns.index = self.returns.index.set_levels(pd.to_datetime(self.returns.index.levels[0]), level=0)
            if isinstance(self.factors.index, pd.MultiIndex) and not isinstance(self.factors.index.levels[0], pd.DatetimeIndex):
                self.factors.index = self.factors.index.set_levels(pd.to_datetime(self.factors.index.levels[0]), level=0)
            if self.weights is not None and isinstance(self.weights.index, pd.MultiIndex) and not isinstance(self.weights.index.levels[0], pd.DatetimeIndex):
                self.weights.index = self.weights.index.set_levels(pd.to_datetime(self.weights.index.levels[0]), level=0)
            unique_dates = self.returns.index.get_level_values(0).unique().sort_values()
        else:
            self.returns.index = pd.to_datetime(self.returns.index)
            self.factors.index = pd.to_datetime(self.factors.index)
            if self.weights is not None:
                self.weights.index = pd.to_datetime(self.weights.index)
            unique_dates = self.returns.index.unique().sort_values()

        # Chronological sort guarantees causal lags & rolling windows
        self.returns = self.returns.sort_index()
        self.factors = self.factors.sort_index()
        if self.weights is not None:
            self.weights = self.weights.sort_index()

        self.index = self.returns.index
        if self.ann_factor is None:
            self.ann_factor = _infer_sort_ann_factor(unique_dates)
        inferred = infer_freq_str(unique_dates) if len(unique_dates) >= 3 else None
        self.freq = inferred or ("D" if self.ann_factor > 52 else "W")
        self.factor_names = list(self.factor_bins.keys())

    def _validate_factor_bins(self) -> None:
        if not isinstance(self.factor_bins, dict) or not (1 <= len(self.factor_bins) <= 3):
            raise ValueError("factor_bins must map 1 to 3 factor names to (axis, n_bins).")
        missing = [k for k in self.factor_bins if k not in self.factors.columns]
        if missing:
            raise ValueError(f"Factors not found in `factors`: {missing}")
        for name, spec in self.factor_bins.items():
            strat, n_bins = spec
            if strat not in {"cs", "ts"} or int(n_bins) < 2:
                raise ValueError(f"Invalid factor_bins entry for '{name}': {spec}")
            if strat == "cs" and not isinstance(self.factors.index, pd.MultiIndex):
                raise ValueError("Cross-sectional ('cs') sorting requires a MultiIndex (date, ticker).")

    @staticmethod
    def _rank_to_bins(pct_rank: pd.Series, n_bins: int) -> pd.Series:
        return np.ceil(pct_rank * n_bins).clip(lower=1.0, upper=float(n_bins)).where(pct_rank.notna(), np.nan)

    def _quantize_series(self, series: pd.Series, strategy: str, n_bins: int) -> pd.Series:
        s = series.astype(float)
        if strategy == "cs":
            return self._rank_to_bins(s.groupby(level=0).rank(pct=True, method="average"), n_bins)

        def _ts_pct(x: pd.Series) -> pd.Series:
            if self.window_type == "rolling":
                return x.rolling(window=self.window_size, min_periods=self.min_periods).rank(pct=True)
            if self.window_type == "expanding":
                return x.expanding(min_periods=self.min_periods).rank(pct=True)
            return x.rank(pct=True, method="average")

        pct = s.groupby(level=1, group_keys=False).apply(_ts_pct) if isinstance(s.index, pd.MultiIndex) else _ts_pct(s)
        return self._rank_to_bins(pct, n_bins)

    def quantize_factors(self) -> pd.DataFrame:
        q_df = pd.DataFrame(index=self.factors.index, dtype=float)
        names = self.factor_names
        if not self.as_conditional or len(names) == 1:
            for name in names:
                strat, n_bins = self.factor_bins[name]
                q_df[name] = self._quantize_series(self.factors[name], strat, int(n_bins))
            self.factor_quantiles = q_df
            return self.factor_quantiles

        f1 = names[0]
        s1, b1 = self.factor_bins[f1]
        q_df[f1] = self._quantize_series(self.factors[f1], s1, int(b1))

        f2 = names[1]
        s2, b2 = self.factor_bins[f2]
        if s2 == "ts":
            q_df[f2] = self._quantize_series(self.factors[f2], s2, int(b2)).where(q_df[f1].notna(), np.nan)
        else:
            q2_parts = [self._quantize_series(self.factors.loc[q_df[f1] == q1, f2], s2, int(b2)) for q1 in range(1, int(b1) + 1) if (q_df[f1] == q1).any()]
            q_df[f2] = pd.concat(q2_parts).reindex(self.factors.index) if q2_parts else np.nan

        if len(names) == 3:
            f3 = names[2]
            s3, b3 = self.factor_bins[f3]
            if s3 == "ts":
                q_df[f3] = self._quantize_series(self.factors[f3], s3, int(b3)).where(q_df[f1].notna() & q_df[f2].notna(), np.nan)
            else:
                q3_parts = []
                for q1 in range(1, int(b1) + 1):
                    for q2 in range(1, int(b2) + 1):
                        mask = (q_df[f1] == q1) & (q_df[f2] == q2)
                        if mask.any():
                            q3_parts.append(self._quantize_series(self.factors.loc[mask, f3], s3, int(b3)))
                q_df[f3] = pd.concat(q3_parts).reindex(self.factors.index) if q3_parts else np.nan

        self.factor_quantiles = q_df
        return self.factor_quantiles

    def _aggregate_group(self, grp: pd.DataFrame, ret_col: str) -> float:
        r = grp[ret_col].dropna()
        if r.empty:
            return np.nan
        w = grp.loc[r.index, "_weight"].clip(lower=0.0).fillna(0.0)
        w_sum = float(w.sum())
        return float((r * w).sum() / w_sum) if w_sum > 1e-12 else float(r.mean())

    def compute_quantile_portfolios(self) -> pd.DataFrame:
        q_df = self.quantize_factors()
        if self.lags > 0:
            q_lag = q_df.groupby(level=1).shift(self.lags) if isinstance(q_df.index, pd.MultiIndex) else q_df.shift(self.lags)
        else:
            q_lag = q_df.copy()

        ret_col = self.returns.columns[0]
        parts = [q_lag, self.returns]
        if self.weights is not None:
            w_lag = (
                self.weights.groupby(level=1).shift(self.lags)
                if (self.lags > 0 and isinstance(self.weights.index, pd.MultiIndex))
                else self.weights.shift(self.lags)
                if self.lags > 0
                else self.weights
            )
            parts.append(w_lag)

        joined = pd.concat(parts, axis=1, join="inner").dropna(subset=self.factor_names + [ret_col]).copy()
        if self.ret_type == "log":
            joined[ret_col] = np.expm1(joined[ret_col].astype(float))
        joined["_date"] = joined.index.get_level_values(0) if isinstance(joined.index, pd.MultiIndex) else joined.index
        for fn in self.factor_names:
            joined[fn] = joined[fn].astype(int)

        group_cols = ["_date"] + self.factor_names
        if self.central_tendency == "mean":
            port = joined.groupby(group_cols)[ret_col].mean()
        elif self.central_tendency == "median":
            port = joined.groupby(group_cols)[ret_col].median()
        elif self.central_tendency == "quantile":
            port = joined.groupby(group_cols)[ret_col].quantile(self.perc)
        else:
            w_clean = joined["_weight"].clip(lower=0.0).fillna(0.0)
            joined["_wr"] = joined[ret_col] * w_clean
            joined["_w"] = w_clean
            agg = joined.groupby(group_cols)[["_wr", "_w"]].sum()
            fb_mean = joined.groupby(group_cols)[ret_col].mean()
            port = pd.Series(np.where(agg["_w"] > 1e-12, agg["_wr"] / agg["_w"].replace(0.0, np.nan), fb_mean), index=agg.index)

        port_df = port.unstack(level=list(range(1, len(self.factor_names) + 1))).sort_index()
        port_df.index.name = "date"
        if self.fill_na:
            port_df = port_df.fillna(0.0)

        if self.ls_portfolio:
            if len(self.factor_names) == 1:
                b1 = int(self.factor_bins[self.factor_names[0]][1])
                if b1 in port_df.columns and 1 in port_df.columns:
                    self.ls_rets = (port_df[b1] - port_df[1]).rename("HML")
                    port_df["HML"] = self.ls_rets
            else:
                last_bins = int(self.factor_bins[self.factor_names[-1]][1])
                hi_cols = [c for c in port_df.columns if c[-1] == last_bins]
                lo_cols = [c for c in port_df.columns if c[-1] == 1]
                if hi_cols and lo_cols:
                    self.ls_rets = (port_df[hi_cols].mean(axis=1) - port_df[lo_cols].mean(axis=1)).rename("HML")

        self.portfolio_rets = port_df
        return self.portfolio_rets

    @staticmethod
    def newey_west_tstat(series: pd.Series, max_lags: Optional[int] = None) -> float:
        r = series.astype(float).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        t = len(r)
        if t < 4:
            return np.nan
        mu = float(np.mean(r))
        e = r - mu
        lags = max_lags if max_lags is not None else int(np.floor(4.0 * ((t / 100.0) ** (2.0 / 9.0))))
        var0 = float(np.dot(e, e) / t)
        if var0 <= 1e-30:
            return np.nan
        lrv = var0
        for lag in range(1, min(lags, t - 1) + 1):
            lrv += 2.0 * (1.0 - lag / (lags + 1.0)) * float(np.dot(e[lag:], e[:-lag]) / t)
        if lrv <= 1e-30:
            return np.nan
        return float(mu / np.sqrt(lrv / t))

    def _eval_metric(self, series: pd.Series, metric: str) -> float:
        s = series.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        if len(s) < 2:
            return np.nan
        if Metrics is not None:
            # `portfolio_rets` and `ls_rets` are already converted to simple portfolio returns when self.ret_type == 'log'
            val = getattr(Metrics(s, ret_type="simple", ann_factor=self.ann_factor), metric)()
            if isinstance(val, (pd.Series, pd.DataFrame)):
                val = val.iloc[-1] if metric == "cumulative_returns" else val.iloc[0]
                if isinstance(val, pd.Series):
                    val = val.iloc[0]
            return float(np.round(val, 4))
        if metric == "sharpe_ratio":
            sd = float(s.std(ddof=1))
            return round(float((s.mean() / sd) * np.sqrt(self.ann_factor)), 4) if sd > 1e-12 else np.nan
        if metric == "annualized_return":
            return round(float(max(float((1.0 + s).prod()), 0.0) ** (self.ann_factor / len(s)) - 1.0), 4)
        return round(float(s.std(ddof=1) * np.sqrt(self.ann_factor)), 4)

    def performance(self, metric: str = "sharpe_ratio") -> pd.DataFrame:
        port_df = self.compute_quantile_portfolios()
        n_factors = len(self.factor_names)
        if n_factors == 1:
            f1 = self.factor_names[0]
            self.metric_df = pd.DataFrame({f1: {str(col): self._eval_metric(port_df[col], metric) for col in port_df.columns}})
            return self.metric_df
        if n_factors == 2:
            f1, f2 = self.factor_names
            b1, b2 = int(self.factor_bins[f1][1]), int(self.factor_bins[f2][1])
            idx = pd.MultiIndex.from_product([[f1], [str(i) for i in range(1, b1 + 1)]])
            cols = pd.MultiIndex.from_product([[f2], [str(j) for j in range(1, b2 + 1)]])
            res = pd.DataFrame(np.nan, index=idx, columns=cols, dtype=float)
            for i in range(1, b1 + 1):
                for j in range(1, b2 + 1):
                    if (i, j) in port_df.columns:
                        res.loc[(f1, str(i)), (f2, str(j))] = self._eval_metric(port_df[(i, j)], metric)
            self.metric_df = res
            return self.metric_df

        f1, f2, f3 = self.factor_names
        b1, b2, b3 = (int(self.factor_bins[f][1]) for f in self.factor_names)
        idx = pd.MultiIndex.from_product(
            [[f"{f1}_{i}" for i in range(1, b1 + 1)], [f"{f2}_{j}" for j in range(1, b2 + 1)], [f"{f3}_{k}" for k in range(1, b3 + 1)]]
        )
        res = pd.DataFrame(np.nan, index=idx, columns=[metric], dtype=float)
        for i in range(1, b1 + 1):
            for j in range(1, b2 + 1):
                for k in range(1, b3 + 1):
                    if (i, j, k) in port_df.columns:
                        res.loc[(f"{f1}_{i}", f"{f2}_{j}", f"{f3}_{k}"), metric] = self._eval_metric(port_df[(i, j, k)], metric)
        self.metric_df = res
        return self.metric_df

    def monotonicity_diagnostics(self) -> Dict[str, float]:
        port_df = self.portfolio_rets if self.portfolio_rets is not None else self.compute_quantile_portfolios()
        out: Dict[str, float] = {}
        if len(self.factor_names) == 1:
            b1 = int(self.factor_bins[self.factor_names[0]][1])
            q_cols = [i for i in range(1, b1 + 1) if i in port_df.columns]
            means = [float(port_df[i].mean()) for i in q_cols]
            if len(q_cols) >= 3 and np.all(np.isfinite(means)) and float(np.std(means)) > 1e-12:
                corr, pval = spearmanr(q_cols, means)
            else:
                corr, pval = (np.nan, np.nan)
            out["monotonicity_spearman"] = float(corr) if np.isfinite(corr) else np.nan
            out["monotonicity_pvalue"] = float(pval) if np.isfinite(pval) else np.nan
        if self.ls_rets is not None:
            out["hml_ann_return"] = self._eval_metric(self.ls_rets, "annualized_return")
            out["hml_sharpe"] = self._eval_metric(self.ls_rets, "sharpe_ratio")
            out["hml_nw_tstat"] = round(self.newey_west_tstat(self.ls_rets), 4)
        return out
