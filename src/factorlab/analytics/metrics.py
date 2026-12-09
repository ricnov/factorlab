"""
Fixed & Complete Performance Metrics for FactorLab:
    src/factorlab/analytics/metrics.py

Audit Passes 1-6 Fixes:
  - Restored CAPM `stability`, `beta`, `alpha`, `beta_returns`, `alpha_returns`,
    `appraisal_ratio` via closed-form vectorized OLS (zero V1 imports).
  - Added Bailey & Lopez de Prado (2014) `probabilistic_sharpe_ratio` & `deflated_sharpe_ratio`.
  - Pass 4: Trailing-NaN-safe CAGR in `annualized_return()` + pandas 2.x/3.0 `_safe_stack()`.
  - Pass 6 P0 Math & Crash Fixes:
      * `sortino_ratio()`: Exact Sortino & Price (1994) Lower Partial Moment downside
        deviation `sqrt(mean(min(r - mar, 0)^2))` (eliminates `NaN` on constant losses
        and fixes denominator/centering bias of `where(r < 0).std()`).
      * `drawdown()` & rolling `max_drawdown()`: Prepends initial wealth `100.0` so Day-0
        losses are never missed, and uses exact vectorized `sliding_window_view` window-local
        drawdown in `window_type='rolling'` (no ancient-peak leak!).
      * `risk_free_rate`: Safely aligns unnamed/colliding Series via `.reindex(..., method='ffill')`
        and consistently de-annualizes BOTH scalar floats and Series/DataFrames using
        `ret_type`-exact conversion (`log(1+rf)/ann` vs `(1+rf)**(1/ann) - 1`).
"""

import inspect
import warnings
from typing import List, Optional, Tuple, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
from scipy.stats import norm, t as student_t


from factorlab.core.utils.utils import infer_freq_str


def _exact_lower_es(arr: np.ndarray, alpha: float) -> float:
    """Exact Acerbi & Tasche (2002) finite-sample lower-tail Expected Shortfall (tie-exact)."""
    v = arr[np.isfinite(arr)]
    n = len(v)
    if n == 0:
        return np.nan
    k = float(alpha) * n
    if k <= 0.0:
        return float(np.min(v))
    s = np.sort(v)
    m = int(np.floor(k))
    rem = k - m
    total = float(np.sum(s[:m]))
    if m < n and rem > 0.0:
        total += rem * float(s[m])
    return total / k


def _safe_stack(df: pd.DataFrame) -> pd.Series:
    try:
        return df.stack(future_stack=True)
    except TypeError:
        return df.stack()


class Metrics:
    """Performance metrics for asset or strategy returns."""

    def __init__(
        self,
        returns: Union[pd.Series, pd.DataFrame],
        risk_free_rate: Optional[Union[pd.DataFrame, pd.Series, float]] = None,
        as_excess_returns: bool = False,
        factor_returns: Optional[Union[pd.Series, pd.DataFrame]] = None,
        ret_type: str = "log",
        window_type: str = "fixed",
        window_size: Optional[int] = None,
        ann_factor: Optional[int] = None,
    ):
        if ret_type not in {"log", "simple"}:
            raise ValueError(f"ret_type must be 'log' or 'simple', got {ret_type!r}.")
        if window_type not in {"fixed", "rolling", "expanding"}:
            raise ValueError(f"window_type must be 'fixed', 'rolling', or 'expanding', got {window_type!r}.")
        self.returns = returns
        self.risk_free_rate = risk_free_rate
        self.as_excess_returns = as_excess_returns
        self.factor_returns = factor_returns
        self.ret_type = ret_type
        self.window_type = window_type
        self.window_size = window_size
        self.ann_factor = ann_factor
        self.freq = None
        self._preprocess_data()

    @staticmethod
    def available_methods() -> List[str]:
        return [
            name for name, _ in inspect.getmembers(Metrics, predicate=inspect.isfunction)
            if not name.startswith("_") and name not in {"available_methods"}
        ]

    def _deannualize_rf(self, rf_ann: Union[float, pd.Series]) -> Union[float, pd.Series]:
        if self.ret_type == "log":
            return np.log(1.0 + rf_ann) / float(self.ann_factor)
        return (1.0 + rf_ann) ** (1.0 / float(self.ann_factor)) - 1.0

    @staticmethod
    def _causal_align_series(src: pd.Series, target_idx: pd.Index) -> pd.Series:
        """Causally forward-fills `src` onto `target_idx` without backfilling future rates."""
        if src.empty:
            return pd.Series(0.0, index=target_idx, dtype=float)
        src_clean = src[~src.index.duplicated(keep="last")].sort_index()
        combined = src_clean.reindex(src_clean.index.union(target_idx)).sort_index().ffill()
        return combined.reindex(target_idx).fillna(0.0)

    @staticmethod
    def _infer_ann_factor(idx: pd.DatetimeIndex, freq: Optional[str]) -> int:
        if freq is not None:
            f_up = str(freq).upper().lstrip("0123456789")
            if f_up.startswith(("BM", "BMS", "BME")):
                return 12
            if f_up.startswith(("BQ", "BQS", "BQE")):
                return 4
            if f_up.startswith(("BY", "BA", "BYS", "BYE", "BAS", "BAE")):
                return 1
            if f_up.startswith(("B", "C")):
                return 252
            if f_up.startswith("D"):
                return 365
            if f_up.startswith("W"):
                return 52
            if f_up.startswith(("M", "SM")):
                return 12
            if f_up.startswith("Q"):
                return 4
            if f_up.startswith(("Y", "A")):
                return 1
            if f_up.startswith("H"):
                return 8760

        u_idx = idx.unique().sort_values()
        if len(u_idx) >= 2:
            diffs_sec = (u_idx[1:] - u_idx[:-1]).total_seconds().to_numpy(dtype=float)
            if len(diffs_sec) > 0:
                dt_days = float(np.median(diffs_sec)) / 86_400.0
                if 0.8 <= dt_days <= 1.5:
                    has_weekend = bool(np.any(u_idx.day_of_week >= 5))
                    return 365 if has_weekend else 252
                if 5.0 <= dt_days <= 9.0:
                    return 52
                if 25.0 <= dt_days <= 35.0:
                    return 12
                if 80.0 <= dt_days <= 100.0:
                    return 4
                if dt_days >= 350.0:
                    return 1
                if (u_idx[-1] - u_idx[0]).days >= 330:
                    yr_max = pd.Series(1, index=u_idx).groupby(u_idx.year).count().max()
                    if np.isfinite(yr_max) and yr_max > 0:
                        return int(yr_max)
                if dt_days > 0.0:
                    return max(1, int(round(365.25 / dt_days)))
        return 252

    def _preprocess_data(self) -> None:
        if isinstance(self.returns.index, pd.MultiIndex):
            raise ValueError("MultiIndex not supported. Convert to single index.")
        if not isinstance(self.returns, (pd.DataFrame, pd.Series)):
            raise ValueError("returns must be a pd.DataFrame or pd.Series")
        self.returns = self.returns.to_frame() if isinstance(self.returns, pd.Series) else self.returns.copy()
        self.returns.index = pd.to_datetime(self.returns.index)
        raw_sorted_idx = self.returns.index.sort_values()
        self.returns = self.returns.sort_index().astype(float).dropna(how="all")
        ref_idx = self.returns.index if len(self.returns.index) >= 2 else raw_sorted_idx
        self.freq = infer_freq_str(ref_idx) if len(ref_idx) >= 3 else None

        if self.ann_factor is None:
            self.ann_factor = self._infer_ann_factor(ref_idx, self.freq)

        if self.risk_free_rate is None:
            self.risk_free_rate = 0.0
        elif isinstance(self.risk_free_rate, (pd.Series, pd.DataFrame)):
            rf_s = self.risk_free_rate.iloc[:, 0] if isinstance(self.risk_free_rate, pd.DataFrame) else self.risk_free_rate
            rf_s = rf_s.copy()
            rf_s.index = pd.to_datetime(rf_s.index)
            rf_s = rf_s.sort_index().astype(float).replace([np.inf, -np.inf], np.nan)
            rf_aligned = self._causal_align_series(rf_s, self.returns.index)
            self.risk_free_rate = self._deannualize_rf(rf_aligned)
        else:
            rf_val = float(self.risk_free_rate)
            self.risk_free_rate = float(self._deannualize_rf(rf_val if np.isfinite(rf_val) else 0.0))

        if self.factor_returns is None:
            self.factor_returns = self.returns.mean(axis=1)
            self._default_factor = True
        else:
            fr = self.factor_returns.iloc[:, 0] if isinstance(self.factor_returns, pd.DataFrame) else self.factor_returns
            fr = fr.copy()
            fr.index = pd.to_datetime(fr.index)
            self.factor_returns = fr.sort_index().astype(float)
            self._default_factor = False

        if self.window_size is None:
            self.window_size = self.ann_factor

        self._excess_applied = False
        self.excess_returns()

    def excess_returns(self) -> None:
        if self.as_excess_returns and not getattr(self, "_excess_applied", False):
            self.returns = self.returns.sub(self.risk_free_rate, axis=0)
            if getattr(self, "_default_factor", False):
                self.factor_returns = self.returns.mean(axis=1)
            elif isinstance(self.risk_free_rate, pd.Series):
                rf_fac = self._causal_align_series(self.risk_free_rate, self.factor_returns.index)
                self.factor_returns = self.factor_returns - rf_fac
            else:
                self.factor_returns = self.factor_returns - float(self.risk_free_rate)
            self._excess_applied = True

    def _get_excess_returns(self) -> pd.DataFrame:
        if getattr(self, "_excess_applied", False):
            return self.returns
        return self.returns.sub(self.risk_free_rate, axis=0)

    def _get_excess_factor_returns(self) -> pd.Series:
        if getattr(self, "_excess_applied", False):
            return self.factor_returns
        if getattr(self, "_default_factor", False):
            return self._get_excess_returns().mean(axis=1)
        if isinstance(self.risk_free_rate, pd.Series):
            rf_fac = self._causal_align_series(self.risk_free_rate, self.factor_returns.index)
            return self.factor_returns - rf_fac
        return self.factor_returns - float(self.risk_free_rate)

    def _wealth_index(self, start_val: float = 100.0) -> pd.DataFrame:
        """Full-path wealth index used internally for drawdown, CAGR, and stability calculations."""
        if self.ret_type == "simple":
            cum_ret = (1.0 + self.returns).clip(lower=0.0).cumprod()
        else:
            cum_ret = np.exp(self.returns.cumsum())
        return (cum_ret - 1.0) if start_val == 0 else (cum_ret * start_val)

    def cumulative_returns(self, start_val: Optional[int] = 0) -> Union[pd.Series, pd.DataFrame]:
        if self.window_type == "rolling":
            if self.ret_type == "simple":
                def _roll_prod(x: np.ndarray) -> float:
                    v = x[np.isfinite(x)]
                    return float(np.prod(np.maximum(1.0 + v, 0.0))) if len(v) > 0 else np.nan
                cum_ret = self.returns.rolling(window=self.window_size).apply(_roll_prod, raw=True)
            else:
                cum_ret = np.exp(self.returns.rolling(window=self.window_size).sum())
            return (cum_ret - 1.0) if start_val == 0 else (cum_ret * start_val)
        return self._wealth_index(start_val=0 if start_val == 0 else float(start_val))

    def annualized_return(self) -> Union[pd.DataFrame, pd.Series, float]:
        def _simple_cagr(x: np.ndarray) -> float:
            v = x[np.isfinite(x)]
            if len(v) == 0:
                return np.nan
            return float(float(np.prod(np.maximum(1.0 + v, 0.0))) ** (self.ann_factor / len(v)) - 1.0)

        if self.window_type == "rolling":
            if self.ret_type == "log":
                return np.expm1(self.returns.rolling(window=self.window_size).mean() * self.ann_factor)
            return self.returns.rolling(window=self.window_size).apply(_simple_cagr, raw=True)
        if self.window_type == "expanding":
            if self.ret_type == "log":
                return np.expm1(self.returns.expanding().mean() * self.ann_factor)
            return self.returns.expanding().apply(_simple_cagr, raw=True)
        if self.returns.empty:
            return pd.Series(np.nan, index=self.returns.columns, dtype=float)
        if self.ret_type == "log":
            return np.expm1(self.returns.mean() * self.ann_factor)
        cum_last = self._wealth_index(start_val=1.0).ffill().iloc[-1].clip(lower=0.0)
        counts = self.returns.count().replace(0, np.nan)
        return cum_last ** (self.ann_factor / counts) - 1.0

    def winning_percentage(self) -> Union[pd.Series, pd.DataFrame]:
        def _win_pct(x: np.ndarray) -> float:
            v = x[np.isfinite(x)]
            return float(np.mean(v > 0.0)) if len(v) > 0 else np.nan

        if self.window_type == "rolling":
            return self.returns.rolling(window=self.window_size).apply(_win_pct, raw=True)
        if self.window_type == "expanding":
            return self.returns.expanding().apply(_win_pct, raw=True)
        return pd.Series({c: _win_pct(self.returns[c].to_numpy(dtype=float)) for c in self.returns.columns})

    def drawdown(self) -> Union[pd.Series, pd.DataFrame]:
        """Exact drawdown series including Day-0 initial wealth 100.0."""
        cum_ret = self._wealth_index(start_val=100.0)
        running_peak = cum_ret.expanding().max().clip(lower=100.0)
        return (cum_ret / running_peak) - 1.0

    def _rolling_window_max_dd(self, wealth_col: pd.Series) -> pd.Series:
        w_arr = wealth_col.to_numpy(dtype=float)
        n = len(w_arr)
        W = int(self.window_size)
        out = np.full(n, np.nan, dtype=float)
        if n < W or W < 1:
            return pd.Series(out, index=wealth_col.index, dtype=float)
        # Forward-fill ONLY the prepended entry-equity reference so an internal NaN never erases prior peaks
        w_ffill = pd.Series(w_arr).ffill().fillna(100.0).to_numpy(dtype=float)
        entry_ref = np.concatenate([[100.0], w_ffill[:-1]])
        wins_body = sliding_window_view(w_arr, W)
        wins = np.column_stack([entry_ref[: len(wins_body)], wins_body])
        valid = np.isfinite(wins) & (wins >= 0.0)
        wins_safe = np.where(valid, wins, -np.inf)
        rmax = np.maximum.accumulate(wins_safe, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            dd_win = np.where(valid & (rmax > 0.0), (wins / rmax) - 1.0, np.nan)
        # Exclude the prepended entry-equity column (index 0 of each window) when taking min
        dd_body = dd_win[:, 1:]
        has_any = np.any(np.isfinite(dd_body), axis=1)
        tail = np.full(len(wins), np.nan, dtype=float)
        if has_any.any():
            tail[has_any] = np.nanmin(dd_body[has_any], axis=1)
        out[W - 1 :] = tail
        return pd.Series(out, index=wealth_col.index, dtype=float)

    def max_drawdown(self) -> Union[float, pd.Series, pd.DataFrame]:
        if self.window_type == "rolling":
            wealth = self._wealth_index(start_val=100.0)
            return pd.DataFrame({col: self._rolling_window_max_dd(wealth[col]) for col in wealth.columns}, index=wealth.index)
        dd = self.drawdown()
        if self.window_type == "expanding":
            return dd.expanding().min()
        return dd.min()

    def _rolling_window_cdar(self, wealth_col: pd.Series, alpha: float) -> pd.Series:
        w_arr = wealth_col.to_numpy(dtype=float)
        n = len(w_arr)
        W = int(self.window_size)
        out = np.full(n, np.nan, dtype=float)
        if n < W or W < 1:
            return pd.Series(out, index=wealth_col.index, dtype=float)
        w_ffill = pd.Series(w_arr).ffill().fillna(100.0).to_numpy(dtype=float)
        entry_ref = np.concatenate([[100.0], w_ffill[:-1]])
        wins_body = sliding_window_view(w_arr, W)
        wins = np.column_stack([entry_ref[: len(wins_body)], wins_body])
        valid = np.isfinite(wins) & (wins >= 0.0)
        wins_safe = np.where(valid, wins, -np.inf)
        rmax = np.maximum.accumulate(wins_safe, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            dd_body = np.where(valid & (rmax > 0.0), (wins / rmax) - 1.0, np.nan)[:, 1:]
        for idx_w in range(len(dd_body)):
            out[W - 1 + idx_w] = _exact_lower_es(dd_body[idx_w], alpha)
        return pd.Series(out, index=wealth_col.index, dtype=float)

    def conditional_drawdown_risk(self, alpha: float = 0.05) -> Union[float, pd.Series, pd.DataFrame]:
        """Exact tie-safe Conditional Drawdown at Risk (window-local in rolling mode)."""
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}.")
        if self.window_type == "rolling":
            wealth = self._wealth_index(start_val=100.0)
            return pd.DataFrame({col: self._rolling_window_cdar(wealth[col], alpha) for col in wealth.columns}, index=wealth.index)
        dd = self.drawdown()
        if self.window_type == "expanding":
            return dd.expanding(min_periods=2).apply(lambda x: _exact_lower_es(x, alpha), raw=True)
        return pd.Series({col: _exact_lower_es(dd[col].to_numpy(dtype=float), alpha) for col in dd.columns})

    def annualized_vol(self) -> Union[float, pd.Series, pd.DataFrame]:
        if self.window_type == "rolling": return self.returns.rolling(window=self.window_size).std() * np.sqrt(self.ann_factor)
        if self.window_type == "expanding": return self.returns.expanding().std() * np.sqrt(self.ann_factor)
        return self.returns.std() * np.sqrt(self.ann_factor)

    def skewness(self) -> Union[float, pd.Series, pd.DataFrame]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if self.window_type == "rolling": return self.returns.rolling(window=self.window_size).skew()
            if self.window_type == "expanding": return self.returns.expanding().skew()
            return self.returns.skew()

    def kurtosis(self) -> Union[float, pd.Series, pd.DataFrame]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if self.window_type == "rolling": return self.returns.rolling(window=self.window_size).kurt()
            if self.window_type == "expanding": return self.returns.expanding().kurt()
            return self.returns.kurt()

    def value_at_risk(self, alpha: float = 0.05) -> Union[float, pd.Series, pd.DataFrame]:
        if self.window_type == "rolling": return self.returns.rolling(window=self.window_size).quantile(alpha)
        if self.window_type == "expanding": return self.returns.expanding().quantile(alpha)
        return self.returns.quantile(alpha)

    def expected_shortfall(self, alpha: float = 0.05) -> Union[float, pd.Series, pd.DataFrame]:
        """Exact Acerbi & Tasche (2002) tie-safe Expected Shortfall (CVaR)."""
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}.")
        if self.window_type == "rolling":
            return self.returns.rolling(window=self.window_size).apply(lambda x: _exact_lower_es(x, alpha), raw=True)
        if self.window_type == "expanding":
            return self.returns.expanding(min_periods=2).apply(lambda x: _exact_lower_es(x, alpha), raw=True)
        return pd.Series({col: _exact_lower_es(self.returns[col].to_numpy(dtype=float), alpha) for col in self.returns.columns})

    def tail_ratio(self, alpha: float = 0.05) -> Union[float, pd.Series, pd.DataFrame]:
        if self.window_type == "rolling":
            hi, lo = self.returns.rolling(self.window_size).quantile(1.0 - alpha), self.returns.rolling(self.window_size).quantile(alpha)
            return np.abs(hi) / np.abs(lo).replace(0.0, np.nan)
        if self.window_type == "expanding":
            hi, lo = self.returns.expanding().quantile(1.0 - alpha), self.returns.expanding().quantile(alpha)
            return np.abs(hi) / np.abs(lo).replace(0.0, np.nan)
        return np.abs(self.returns.quantile(1.0 - alpha)) / np.abs(self.returns.quantile(alpha)).replace(0.0, np.nan)

    def sharpe_ratio(self) -> Union[float, pd.Series, pd.DataFrame]:
        ex_ret = self._get_excess_returns()
        if self.window_type == "rolling":
            return (ex_ret.rolling(self.window_size).mean() / ex_ret.rolling(self.window_size).std().replace(0.0, np.nan)) * np.sqrt(self.ann_factor)
        if self.window_type == "expanding":
            return (ex_ret.expanding().mean() / ex_ret.expanding().std().replace(0.0, np.nan)) * np.sqrt(self.ann_factor)
        return (ex_ret.mean() / ex_ret.std().replace(0.0, np.nan)) * np.sqrt(self.ann_factor)

    def probabilistic_sharpe_ratio(self, benchmark_sr: float = 0.0) -> pd.Series:
        ex_ret = self._get_excess_returns()
        sr_star = float(benchmark_sr) / np.sqrt(self.ann_factor)
        results = {}
        for col in ex_ret.columns:
            r = ex_ret[col].dropna()
            t_obs, std = len(r), float(r.std(ddof=1))
            if t_obs < 3 or std <= 1e-12:
                results[col] = np.nan
                continue
            sr_hat = float(r.mean()) / std
            g3 = float(r.skew()) if t_obs >= 3 else 0.0
            g4 = (float(r.kurt()) + 3.0) if t_obs >= 4 else 3.0
            denom_sq = 1.0 - g3 * sr_hat + ((g4 - 1.0) / 4.0) * (sr_hat ** 2)
            results[col] = float(norm.cdf((sr_hat - sr_star) * np.sqrt(t_obs - 1.0) / np.sqrt(denom_sq))) if denom_sq > 1e-12 else np.nan
        return pd.Series(results, name="psr")

    def deflated_sharpe_ratio(self, n_trials: int = 1, sr_std: Optional[float] = None) -> pd.Series:
        if n_trials < 1:
            raise ValueError("n_trials must be >= 1.")
        if sr_std is not None and (isinstance(sr_std, bool) or not np.isfinite(float(sr_std)) or float(sr_std) <= 0.0):
            raise ValueError(f"sr_std must be a finite positive float when specified, got {sr_std!r}.")
        if n_trials == 1:
            return self.probabilistic_sharpe_ratio(benchmark_sr=0.0).rename("dsr")
        euler_gamma = 0.5772156649015329
        ex_ret = self._get_excess_returns()
        t_counts = ex_ret.notna().sum(axis=0)
        t_eff = max(int(t_counts.median()) if len(t_counts) > 0 else 2, 2)
        null_sr_std = float(np.sqrt(float(self.ann_factor) / float(max(t_eff - 1, 1))))
        if sr_std is None:
            if ex_ret.shape[1] >= 2:
                ann_srs = (ex_ret.mean() / ex_ret.std(ddof=1).replace(0.0, np.nan)) * np.sqrt(self.ann_factor)
                sr_std_ann = float(ann_srs.std(ddof=1))
                if not np.isfinite(sr_std_ann) or sr_std_ann <= 1e-12:
                    sr_std_ann = null_sr_std
            else:
                sr_std_ann = null_sr_std
        else:
            sr_std_ann = float(sr_std)
        p1 = np.clip(1.0 - 1.0 / float(n_trials), 1e-12, 1.0 - 1e-12)
        p2 = np.clip(1.0 - 1.0 / (float(n_trials) * np.e), 1e-12, 1.0 - 1e-12)
        exp_max_sr = sr_std_ann * ((1.0 - euler_gamma) * norm.ppf(p1) + euler_gamma * norm.ppf(p2))
        return self.probabilistic_sharpe_ratio(benchmark_sr=exp_max_sr).rename("dsr")

    def sortino_ratio(self, mar: Optional[float] = None) -> Union[float, pd.Series, pd.DataFrame]:
        """Exact Sortino & Price (1994) ratio using Lower Partial Moment downside deviation."""
        if mar is None:
            excess = self._get_excess_returns()
        else:
            mar_p = float(self._deannualize_rf(float(mar))) if float(mar) != 0.0 else 0.0
            excess = self.returns - mar_p
        down_sq = np.minimum(excess, 0.0) ** 2
        if self.window_type == "rolling":
            dd = np.sqrt(down_sq.rolling(self.window_size).mean()).replace(0.0, np.nan)
            return (excess.rolling(self.window_size).mean() / dd) * np.sqrt(self.ann_factor)
        if self.window_type == "expanding":
            dd = np.sqrt(down_sq.expanding(min_periods=2).mean()).replace(0.0, np.nan)
            return (excess.expanding(min_periods=2).mean() / dd) * np.sqrt(self.ann_factor)
        dd = np.sqrt(down_sq.mean()).replace(0.0, np.nan)
        return (excess.mean() / dd) * np.sqrt(self.ann_factor)

    def calmar_ratio(self) -> Union[float, pd.Series, pd.DataFrame]:
        return self.annualized_return() / (self.max_drawdown() * -1.0).replace(0.0, np.nan)

    def omega_ratio(self, threshold: Optional[float] = None) -> Union[float, pd.Series, pd.DataFrame]:
        if threshold is None:
            excess = self._get_excess_returns()
        else:
            thresh_p = float(self._deannualize_rf(float(threshold))) if float(threshold) != 0.0 else 0.0
            excess = self.returns - thresh_p
        pos, neg = excess.clip(lower=0.0), (-excess.clip(upper=0.0))
        if self.window_type == "rolling":
            return pos.rolling(self.window_size).sum() / neg.rolling(self.window_size).sum().replace(0.0, np.nan)
        if self.window_type == "expanding":
            return pos.expanding().sum() / neg.expanding().sum().replace(0.0, np.nan)
        return pos.sum() / neg.sum().replace(0.0, np.nan)

    def profit_factor(self) -> Union[float, pd.Series, pd.DataFrame]:
        """Gross profits divided by gross absolute losses (sum(gains) / sum(|losses|))."""
        pos = self.returns.where(self.returns > 0.0, 0.0).where(self.returns.notna())
        neg = (-self.returns.where(self.returns < 0.0, 0.0)).where(self.returns.notna())
        if self.window_type == "rolling":
            return pos.rolling(self.window_size, min_periods=1).sum() / neg.rolling(self.window_size, min_periods=1).sum().replace(0.0, np.nan)
        if self.window_type == "expanding":
            return pos.expanding(min_periods=1).sum() / neg.expanding(min_periods=1).sum().replace(0.0, np.nan)
        return pos.sum() / neg.sum().replace(0.0, np.nan)

    def payoff_ratio(self) -> Union[float, pd.Series, pd.DataFrame]:
        """Average winning return divided by average absolute losing return."""
        pos, neg = self.returns.where(self.returns > 0.0), self.returns.where(self.returns < 0.0)
        if self.window_type == "rolling":
            return pos.rolling(self.window_size, min_periods=1).mean() / (neg.rolling(self.window_size, min_periods=1).mean() * -1.0).replace(0.0, np.nan)
        if self.window_type == "expanding":
            return pos.expanding(min_periods=1).mean() / (neg.expanding(min_periods=1).mean() * -1.0).replace(0.0, np.nan)
        return pos.mean() / (neg.mean() * -1.0).replace(0.0, np.nan)

    @staticmethod
    def _ols_1d(y: np.ndarray, x: np.ndarray) -> Tuple[float, float, float, float, float]:
        mask = np.isfinite(y) & np.isfinite(x)
        y_v, x_v = y[mask], x[mask]
        n = len(y_v)
        if n < 3: return np.nan, np.nan, np.nan, np.nan, np.nan
        xm, ym = float(np.mean(x_v)), float(np.mean(y_v))
        dx, dy = x_v - xm, y_v - ym
        sxx, syy = float(np.dot(dx, dx)), float(np.dot(dy, dy))
        if sxx <= 1e-16: return ym, np.nan, np.nan, np.nan, 0.0
        beta = float(np.dot(dx, dy) / sxx)
        alpha = ym - beta * xm
        resid = y_v - (alpha + beta * x_v)
        sse = float(np.dot(resid, resid))
        r2 = float(np.clip(1.0 - sse / syy, 0.0, 1.0)) if syy > 1e-16 else 0.0
        dof = n - 2
        s2 = sse / float(dof)
        se_beta = np.sqrt(max(s2 / sxx, 0.0))
        se_alpha = np.sqrt(max(s2 * (1.0 / n + (xm ** 2) / sxx), 0.0))
        p_beta = float(2.0 * student_t.sf(abs(beta) / se_beta, df=dof)) if se_beta > 1e-16 else (0.0 if abs(beta) > 1e-16 else 1.0)
        p_alpha = float(2.0 * student_t.sf(abs(alpha) / se_alpha, df=dof)) if se_alpha > 1e-16 else (0.0 if abs(alpha) > 1e-16 else 1.0)
        return alpha, beta, p_alpha, p_beta, r2

    @staticmethod
    def _ols_appraisal_1d(y: np.ndarray, x: np.ndarray, ann_factor: float) -> float:
        """Treynor & Black (1973) within-window Appraisal Ratio = (alpha / sigma_eps) * sqrt(ann_factor)."""
        mask = np.isfinite(y) & np.isfinite(x)
        y_v, x_v = y[mask], x[mask]
        n = len(y_v)
        if n < 3:
            return np.nan
        xm, ym = float(np.mean(x_v)), float(np.mean(y_v))
        dx, dy = x_v - xm, y_v - ym
        sxx = float(np.dot(dx, dx))
        if sxx <= 1e-16:
            sd_y = float(np.std(y_v, ddof=1))
            return float((ym / sd_y) * np.sqrt(ann_factor)) if sd_y > 1e-15 else np.nan
        beta = float(np.dot(dx, dy) / sxx)
        alpha = ym - beta * xm
        resid = y_v - (alpha + beta * x_v)
        sse = float(np.dot(resid, resid))
        sigma_eps = np.sqrt(max(sse / float(n - 2), 0.0))
        if sigma_eps <= 1e-15:
            return np.nan
        return float((alpha / sigma_eps) * np.sqrt(ann_factor))

    def stability(self) -> pd.DataFrame:
        cum_log = np.log(self._wealth_index(start_val=100.0).clip(lower=1e-12))
        if self.window_type == "rolling":
            w, t_vec, out = int(self.window_size), np.arange(int(self.window_size), dtype=float), {}
            for col in cum_log.columns:
                vals = cum_log[col].to_numpy(dtype=float)
                r2s = np.full(len(vals), np.nan)
                for i in range(w - 1, len(vals)): r2s[i] = self._ols_1d(vals[i - w + 1 : i + 1], t_vec)[4]
                out[col] = r2s
            return pd.DataFrame(out, index=cum_log.index)
        if self.window_type == "expanding":
            out = {}
            for col in cum_log.columns:
                vals = cum_log[col].to_numpy(dtype=float)
                r2s = np.full(len(vals), np.nan)
                for i in range(2, len(vals)): r2s[i] = self._ols_1d(vals[: i + 1], np.arange(i + 1, dtype=float))[4]
                out[col] = r2s
            return pd.DataFrame(out, index=cum_log.index)
        t_vec = np.arange(len(cum_log), dtype=float)
        return pd.DataFrame([self._ols_1d(cum_log[c].to_numpy(dtype=float), t_vec)[4] for c in cum_log.columns], index=cum_log.columns, columns=["stability"])

    def _fit_factor_regression(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        ex_ret = self._get_excess_returns()
        ex_fac = self._get_excess_factor_returns()
        f_series = ex_fac.reindex(ex_ret.index).to_numpy(dtype=float)
        n_rows = len(ex_ret)
        if self.window_type == "fixed":
            a_l, b_l, pa_l, pb_l = [], [], [], []
            for col in ex_ret.columns:
                a, b, pa, pb, _ = self._ols_1d(ex_ret[col].to_numpy(dtype=float), f_series)
                a_l.append(a); b_l.append(b); pa_l.append(pa); pb_l.append(pb)
            idx = ex_ret.columns
            return pd.DataFrame({"alpha": a_l}, index=idx), pd.DataFrame({"beta": b_l}, index=idx), pd.DataFrame({"p_val": pa_l}, index=idx), pd.DataFrame({"p_val": pb_l}, index=idx)
        w = int(self.window_size)
        a_d, b_d, pa_d, pb_d = {}, {}, {}, {}
        for col in ex_ret.columns:
            y = ex_ret[col].to_numpy(dtype=float)
            a_arr, b_arr, pa_arr, pb_arr = np.full(n_rows, np.nan), np.full(n_rows, np.nan), np.full(n_rows, np.nan), np.full(n_rows, np.nan)
            start_i = (w - 1) if self.window_type == "rolling" else 2
            for i in range(start_i, n_rows):
                lo = (i - w + 1) if self.window_type == "rolling" else 0
                a_arr[i], b_arr[i], pa_arr[i], pb_arr[i], _ = self._ols_1d(y[lo : i + 1], f_series[lo : i + 1])
            a_d[col], b_d[col], pa_d[col], pb_d[col] = a_arr, b_arr, pa_arr, pb_arr
        idx = ex_ret.index
        return pd.DataFrame(a_d, index=idx), pd.DataFrame(b_d, index=idx), pd.DataFrame(pa_d, index=idx), pd.DataFrame(pb_d, index=idx)

    def beta(self) -> pd.DataFrame:
        _, b_df, _, pb_df = self._fit_factor_regression()
        if self.window_type == "fixed": return pd.concat([b_df, pb_df], axis=1)
        b_df.columns.name = pb_df.columns.name = "ticker"
        return pd.concat([_safe_stack(b_df).to_frame("beta"), _safe_stack(pb_df).to_frame("p_val")], axis=1)

    def alpha(self) -> pd.DataFrame:
        a_df, _, pa_df, _ = self._fit_factor_regression()
        ann_a = np.expm1(a_df * self.ann_factor) if self.ret_type == "log" else ((1.0 + a_df.clip(lower=-0.9999)) ** self.ann_factor) - 1.0
        if self.window_type == "fixed": return pd.concat([ann_a, pa_df], axis=1)
        ann_a.columns.name = pa_df.columns.name = "ticker"
        return pd.concat([_safe_stack(ann_a).to_frame("alpha"), _safe_stack(pa_df).to_frame("p_val")], axis=1)

    def beta_returns(self) -> pd.DataFrame:
        _, b_df, _, _ = self._fit_factor_regression()
        f = self._get_excess_factor_returns().reindex(self.returns.index)
        if self.window_type == "fixed":
            return pd.DataFrame({c: b_df.loc[c, "beta"] * f for c in self.returns.columns}, index=self.returns.index)
        return b_df.mul(f, axis=0)

    def alpha_returns(self) -> pd.DataFrame: return self._get_excess_returns() - self.beta_returns()

    def appraisal_ratio(self) -> Union[pd.Series, pd.DataFrame]:
        """Single-window Treynor-Black (1973) Appraisal Ratio = (alpha / sigma_eps) * sqrt(ann_factor)."""
        ex_ret = self._get_excess_returns()
        ex_fac = self._get_excess_factor_returns()
        f_series = ex_fac.reindex(ex_ret.index).to_numpy(dtype=float)
        n_rows = len(ex_ret)
        ann_f = float(self.ann_factor)
        if self.window_type == "fixed":
            return pd.Series(
                {col: self._ols_appraisal_1d(ex_ret[col].to_numpy(dtype=float), f_series, ann_f) for col in ex_ret.columns},
                dtype=float,
            )
        w = int(self.window_size)
        out = {}
        start_i = (w - 1) if self.window_type == "rolling" else 2
        for col in ex_ret.columns:
            y = ex_ret[col].to_numpy(dtype=float)
            ar_arr = np.full(n_rows, np.nan, dtype=float)
            for i in range(start_i, n_rows):
                lo = (i - w + 1) if self.window_type == "rolling" else 0
                ar_arr[i] = self._ols_appraisal_1d(y[lo : i + 1], f_series[lo : i + 1], ann_f)
            out[col] = ar_arr
        return pd.DataFrame(out, index=ex_ret.index)

try:
    from factorlab.research.sota import (
        minimum_track_record_length,
        probability_of_backtest_overfitting,
        romano_wolf_stepdown,
    )
    Metrics.minimum_track_record_length = lambda self, benchmark_sr=0.0, confidence=0.95: minimum_track_record_length(self._get_excess_returns(), benchmark_sr=benchmark_sr, confidence=confidence, ann_factor=self.ann_factor)
    Metrics.probability_of_backtest_overfitting = lambda self, n_splits=8, max_combinations=20_000, random_state=42: probability_of_backtest_overfitting(self._get_excess_returns(), n_splits=n_splits, ann_factor=self.ann_factor, max_combinations=max_combinations, random_state=random_state)
    Metrics.romano_wolf_stepdown = lambda self, benchmark_sr=0.0, n_boot=500, block_mean_len=10, random_state=42: romano_wolf_stepdown(self._get_excess_returns(), benchmark_sr=benchmark_sr, n_boot=n_boot, block_mean_len=block_mean_len, ann_factor=self.ann_factor, random_state=random_state)
except ImportError:
    pass
