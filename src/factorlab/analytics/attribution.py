from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from statsmodels.api import OLS
from statsmodels.tsa.tsatools import add_trend

from factorlab.core.utils.utils import infer_freq_str
from factorlab.features.transforms.normalization import (
    MinMaxScaler,
    ModZScore,
    Percentile,
    RobustZScore,
    ZScore,
)
from factorlab.learning.time_series_analysis import expanding_window, rolling_window


class FactorModel:
    """
    Factor model analytics for alpha or risk factors (FactorLab V2).
    """

    _NORM_MAP = {
        'z-score': ZScore,
        'zscore': ZScore,
        'iqr': RobustZScore,
        'robust_zscore': RobustZScore,
        'mod_z': ModZScore,
        'mod_zscore': ModZScore,
        'min-max': MinMaxScaler,
        'minmax': MinMaxScaler,
        'percentile': Percentile,
    }

    def __init__(self,
                 ret: Union[pd.DataFrame, pd.Series, np.ndarray],
                 factors: Union[pd.DataFrame, pd.Series, np.ndarray],
                 strategy: str = 'ts',
                 ann_factor: Optional[int] = None,
                 window_type: str = 'fixed',
                 window_size: int = 365,
                 normalize: bool = False,
                 orthogonalize: bool = False,
                 normalize_target: bool = False
                 ):
        self.ret = ret
        self.factors = factors
        self.strategy = strategy
        self.window_type = window_type
        self.window_size = window_size
        self.normalize = normalize
        self.orthogonalize = orthogonalize
        self.normalize_target = bool(normalize_target)
        self.freq = None
        self.ann_factor = ann_factor
        self.data = None
        self.index = None
        self.model = None
        self.results = None
        self.preprocess_data()
        self.get_ann_factor()
        self.normalize_data(normalize_target=self.normalize_target)
        self.orthogonalize_factors()

    @staticmethod
    def _ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if isinstance(out.index, pd.MultiIndex):
            if not isinstance(out.index.levels[0], pd.DatetimeIndex):
                lvl0 = pd.to_datetime(out.index.get_level_values(0))
                arrays = [lvl0] + [out.index.get_level_values(i) for i in range(1, out.index.nlevels)]
                out.index = pd.MultiIndex.from_arrays(arrays, names=out.index.names)
        else:
            if not isinstance(out.index, pd.DatetimeIndex):
                out.index = pd.to_datetime(out.index)
        return out

    def preprocess_data(self) -> None:
        """Preprocess returns and factors into aligned DataFrames."""
        if isinstance(self.ret, np.ndarray):
            arr_r = self.ret.reshape(-1, 1) if self.ret.ndim == 1 else self.ret
            idx_r = pd.date_range('2000-01-01', periods=arr_r.shape[0], freq='D')
            self.ret = pd.DataFrame(arr_r, index=idx_r, columns=[f"ret_{i}" for i in range(arr_r.shape[1])])
        elif isinstance(self.ret, pd.Series):
            self.ret = self.ret.to_frame(name=self.ret.name or 'ret').copy()
        else:
            self.ret = self.ret.copy()
        self.ret = self._ensure_datetime_index(self.ret).sort_index()

        if isinstance(self.factors, np.ndarray):
            arr_f = self.factors.reshape(-1, 1) if self.factors.ndim == 1 else self.factors
            idx_f = self.ret.index[: arr_f.shape[0]] if len(self.ret) >= arr_f.shape[0] else pd.date_range('2000-01-01', periods=arr_f.shape[0], freq='D')
            self.factors = pd.DataFrame(arr_f, index=idx_f, columns=[f"f_{i}" for i in range(arr_f.shape[1])])
        elif isinstance(self.factors, pd.Series):
            self.factors = self.factors.to_frame(name=self.factors.name or 'factor').copy()
        else:
            self.factors = self.factors.copy()
        self.factors = self._ensure_datetime_index(self.factors).sort_index()

        self.data = pd.concat([self.ret.iloc[:, [0]], self.factors], axis=1).sort_index().dropna()
        self.ret = self.data.iloc[:, [0]]
        self.factors = self.data.iloc[:, 1:]
        self.index = self.data.index

        if isinstance(self.index, pd.MultiIndex):
            lvl0_u = self.index.get_level_values(0).unique().sort_values()
            self.freq = infer_freq_str(lvl0_u) if len(lvl0_u) >= 3 else None
        else:
            self.freq = infer_freq_str(self.index) if len(self.index) >= 3 else None

    def get_ann_factor(self) -> Optional[int]:
        """Get annualization factor."""
        if self.ann_factor is None:
            if self.freq is not None:
                f_up = str(self.freq).upper().lstrip("0123456789")
                if f_up.startswith(('BM', 'BMS', 'BME')):
                    self.ann_factor = 12
                elif f_up.startswith(('BQ', 'BQS', 'BQE')):
                    self.ann_factor = 4
                elif f_up.startswith(('B', 'C')):
                    self.ann_factor = 252
                elif f_up.startswith('D'):
                    self.ann_factor = 365
                elif f_up.startswith('W'):
                    self.ann_factor = 52
                elif f_up.startswith(('M', 'SM')):
                    self.ann_factor = 12
                elif f_up.startswith('Q'):
                    self.ann_factor = 4
                elif f_up.startswith(('Y', 'A')):
                    self.ann_factor = 1
            if self.ann_factor is None and self.index is not None:
                u_idx = (
                    self.index.get_level_values(0).unique().sort_values()
                    if isinstance(self.index, pd.MultiIndex)
                    else self.index.unique().sort_values()
                )
                if isinstance(u_idx, pd.DatetimeIndex) and len(u_idx) >= 2:
                    dt_days = float(np.median((u_idx[1:] - u_idx[:-1]).total_seconds())) / 86_400.0
                    if 0.8 <= dt_days <= 1.5:
                        self.ann_factor = 365 if bool((u_idx.day_of_week >= 5).any()) else 252
                    elif 5.0 <= dt_days <= 9.0:
                        self.ann_factor = 52
                    elif 25.0 <= dt_days <= 35.0:
                        self.ann_factor = 12
                    elif 80.0 <= dt_days <= 100.0:
                        self.ann_factor = 4
                    else:
                        self.ann_factor = 252
        return self.ann_factor

    def _apply_norm_df(self, df: pd.DataFrame, method: str, axis: str, centering: bool, winsorize: Optional[int]) -> pd.DataFrame:
        norm_cls = self._NORM_MAP.get(method.lower())
        if norm_cls is None:
            raise ValueError(f"Unsupported normalization method '{method}'. Choose from {sorted(self._NORM_MAP)}.")
        wt = self.window_type if axis == 'ts' else 'fixed'
        out = pd.DataFrame(index=df.index)
        for col in df.columns:
            kw = dict(input_col=col, output_col=col, axis=axis, window_type=wt, window_size=self.window_size)
            if norm_cls is not Percentile:
                kw['centering'] = centering
            if winsorize is not None and norm_cls in {ZScore, RobustZScore, ModZScore}:
                kw['winsorize'] = winsorize
            tr = norm_cls(**kw)
            s = tr.fit_transform(df[[col]])[col]
            if winsorize is not None and norm_cls not in {ZScore, RobustZScore, ModZScore}:
                s = s.clip(-abs(winsorize), abs(winsorize))
            out[col] = s
        return out

    def normalize_data(self,
                       method: str = 'z-score',
                       centering: bool = True,
                       ts_norm: bool = False,
                       winsorize: Optional[int] = None,
                       normalize_target: Optional[bool] = None
                       ) -> Optional[pd.DataFrame]:
        """Normalize factors (and optionally target returns when normalize_target=True)."""
        if self.normalize:
            norm_tgt = self.normalize_target if normalize_target is None else bool(normalize_target)
            f_df, r_df = self.factors, self.ret
            if ts_norm and self.strategy != 'ts':
                f_df = self._apply_norm_df(f_df, method=method, axis='ts', centering=centering, winsorize=winsorize)
                if norm_tgt:
                    r_df = self._apply_norm_df(r_df, method=method, axis='ts', centering=centering, winsorize=winsorize)
            f_df = self._apply_norm_df(f_df, method=method, axis=self.strategy, centering=centering, winsorize=winsorize)
            if norm_tgt:
                r_df = self._apply_norm_df(r_df, method=method, axis=self.strategy, centering=centering, winsorize=winsorize)
            combined = pd.concat([r_df, f_df], axis=1).dropna()
            self.data = combined
            self.ret = combined.iloc[:, [0]]
            self.factors = combined.iloc[:, 1:]
            self.index = combined.index
            return self.factors
        return None

    @staticmethod
    def orthogonalize_data(df: Union[pd.DataFrame, np.ndarray]) -> pd.DataFrame:
        """
        Scale-invariant correlation-based symmetric Löwdin (1970) / Klein & Chow (2013) orthogonalization
        preserving each factor's original mean and standard deviation.
        """
        is_df = isinstance(df, pd.DataFrame)
        arr = df.to_numpy(dtype=np.float64) if is_df else np.asarray(df, dtype=np.float64).copy()
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        idx = df.index if is_df else pd.RangeIndex(arr.shape[0])
        cols = df.columns if is_df else pd.RangeIndex(arr.shape[1])

        if arr.shape[1] <= 1 or arr.shape[0] < 2:
            return pd.DataFrame(arr, index=idx, columns=cols)

        mu = np.mean(arr, axis=0, keepdims=True)
        xc = arr - mu
        std = np.std(xc, axis=0, ddof=1)
        active = std > 1e-15
        orth_arr = arr.copy()
        if int(np.sum(active)) <= 1:
            return pd.DataFrame(orth_arr, index=idx, columns=cols)

        z = xc[:, active] / std[active][None, :]
        corr = np.atleast_2d(np.cov(z, rowvar=False, ddof=1))
        corr = 0.5 * (corr + corr.T)
        np.fill_diagonal(corr, 1.0)
        eigvals, eigvecs = np.linalg.eigh(corr)
        tol = 1e-12 * max(float(np.max(eigvals)), 1e-30)
        inv_sqrt = np.where(eigvals > tol, np.maximum(eigvals, tol) ** (-0.5), 0.0)
        c_inv_sqrt = eigvecs @ np.diag(inv_sqrt) @ eigvecs.T
        orth_arr[:, active] = (z @ c_inv_sqrt) * std[active][None, :] + mu[:, active]
        return pd.DataFrame(orth_arr, index=idx, columns=cols)

    def orthogonalize_factors(self) -> Optional[pd.DataFrame]:
        """Orthogonalize factors over cross-section (strategy='cs') or fixed/rolling/expanding time-series windows."""
        if self.orthogonalize:
            if self.strategy == 'cs' and isinstance(self.factors.index, pd.MultiIndex):
                self.factors = self.factors.groupby(level=0, group_keys=False).apply(self.orthogonalize_data).sort_index()
            elif self.window_type == 'rolling':
                if isinstance(self.factors.index, pd.MultiIndex):
                    lvl_names = list(self.factors.index.names)
                    parts = []
                    for ticker, ticker_df in self.factors.groupby(level=1):
                        sub = ticker_df.droplevel(1)
                        if len(sub) < self.window_size:
                            continue
                        orth_factors = rolling_window(self.orthogonalize_data, sub, window_size=self.window_size)
                        mi = pd.MultiIndex.from_product([orth_factors.index, [ticker]], names=lvl_names)
                        parts.append(pd.DataFrame(orth_factors.to_numpy(), index=mi, columns=orth_factors.columns))
                    if not parts:
                        raise ValueError(f"No ticker has >= window_size={self.window_size} observations.")
                    self.factors = pd.concat(parts, axis=0).sort_index()
                else:
                    self.factors = rolling_window(self.orthogonalize_data, self.factors, window_size=self.window_size)
            elif self.window_type == 'expanding':
                min_o = min(30, max(2, len(self.factors)))
                if isinstance(self.factors.index, pd.MultiIndex):
                    lvl_names = list(self.factors.index.names)
                    parts = []
                    for ticker, ticker_df in self.factors.groupby(level=1):
                        sub = ticker_df.droplevel(1)
                        if len(sub) < 2:
                            continue
                        eff_min = min(30, max(2, len(sub)))
                        orth_factors = expanding_window(self.orthogonalize_data, sub, min_obs=eff_min)
                        mi = pd.MultiIndex.from_product([orth_factors.index, [ticker]], names=lvl_names)
                        parts.append(pd.DataFrame(orth_factors.to_numpy(), index=mi, columns=orth_factors.columns))
                    if not parts:
                        raise ValueError("No ticker has >= 2 observations for expanding orthogonalization.")
                    self.factors = pd.concat(parts, axis=0).sort_index()
                else:
                    self.factors = expanding_window(self.orthogonalize_data, self.factors, min_obs=min_o)
            else:
                if isinstance(self.factors.index, pd.MultiIndex):
                    self.factors = self.factors.groupby(level=1, group_keys=False).apply(self.orthogonalize_data).sort_index()
                else:
                    self.factors = self.orthogonalize_data(self.factors)

            common = self.ret.index.intersection(self.factors.index)
            self.ret = self.ret.loc[common]
            self.factors = self.factors.loc[common]
            self.data = pd.concat([self.ret, self.factors], axis=1).dropna()
            self.index = self.data.index
            return self.factors
        return None

    @staticmethod
    def _fit_panel_or_ts_ols(y: pd.Series, x: pd.DataFrame):
        if isinstance(x.index, pd.MultiIndex):
            groups = x.index.get_level_values(0)
            if groups.nunique() >= 2:
                return OLS(y, x).fit(cov_type='cluster', cov_kwds={'groups': groups})
        return OLS(y, x).fit(cov_type='HAC', cov_kwds={'maxlags': 1})

    def pooled_regression(self, multivariate: bool = True) -> Any:
        """Pooled regression of returns on factors (with date-clustered SEs on MultiIndex panels and HAC on SingleIndex)."""
        y_vec = self.ret.iloc[:, 0]
        const_s = pd.Series(1.0, index=self.factors.index, name='const')

        if multivariate:
            active_cols = [c for c in self.factors.columns if float(self.factors[c].std(ddof=1)) > 1e-15]
            sub_m = pd.concat([y_vec.rename('_y'), const_s, self.factors[active_cols]], axis=1).dropna()
            self.results = self._fit_panel_or_ts_ols(sub_m['_y'], sub_m.iloc[:, 1:]).summary()
        else:
            rows = {}
            for factor in self.factors.columns:
                sub_xy = pd.concat([y_vec.rename('_y'), self.factors[factor].rename(factor)], axis=1).dropna()
                if len(sub_xy) < 3 or float(sub_xy[factor].std(ddof=1)) <= 1e-15:
                    rows[factor] = {
                        'beta': 0.0,
                        'std_error': np.nan,
                        'p-val': np.nan,
                        'f_p-val': np.nan,
                        'R-squared': 0.0,
                    }
                else:
                    x_uni = pd.concat([pd.Series(1.0, index=sub_xy.index, name='const'), sub_xy[[factor]]], axis=1)
                    res = self._fit_panel_or_ts_ols(sub_xy['_y'], x_uni)
                    rows[factor] = {
                        'beta': float(res.params.iloc[1]),
                        'std_error': float(res.bse.iloc[1]),
                        'p-val': float(res.pvalues.iloc[1]),
                        'f_p-val': float(res.f_pvalue),
                        'R-squared': float(res.rsquared),
                    }
            self.results = pd.DataFrame.from_dict(rows, orient='index').sort_values(by='R-squared', ascending=False)

        return self.results

    def check_min_obs(self, min_obs: int = 10) -> None:
        """Filter panel to cross-sectional dates meeting `min_obs` observations per date (level 0)."""
        counts = self.factors.groupby(level=0).count()
        valid_dates = counts[(counts >= min_obs).all(axis=1)].index
        if len(valid_dates) == 0:
            raise ValueError(
                f"Cross-section does not meet minimum number of observations (min_obs={min_obs}). "
                "Lower min_obs or increase asset universe."
            )
        self.data = self.data.loc[self.data.index.get_level_values(0).isin(valid_dates)]
        self.factors = self.factors.loc[self.factors.index.get_level_values(0).isin(valid_dates)]
        self.ret = self.ret.loc[self.ret.index.get_level_values(0).isin(valid_dates)]
        self.index = self.data.index

    @staticmethod
    def _newey_west_se(series: pd.Series, max_lags: Optional[int] = None) -> float:
        r = series.astype(float).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        t = len(r)
        if t < 2:
            return np.nan
        if t < 4 or (max_lags is not None and int(max_lags) == 0):
            return float(np.std(r, ddof=1) / np.sqrt(t))
        e = r - float(np.mean(r))
        lags = int(max_lags) if max_lags is not None else int(np.floor(4.0 * ((t / 100.0) ** (2.0 / 9.0))))
        var0 = float(np.dot(e, e) / t)
        if var0 <= 1e-30:
            return 0.0
        lrv = var0
        for lag in range(1, min(lags, t - 1) + 1):
            lrv += 2.0 * (1.0 - lag / (lags + 1.0)) * float(np.dot(e[lag:], e[:-lag]) / t)
        if lrv <= 1e-30:
            return float(np.std(r, ddof=1) / np.sqrt(t))
        return float(np.sqrt(lrv / t))

    def fama_macbeth_regression(
        self,
        min_obs: int = 10,
        multivariate: bool = False,
        add_intercept: bool = True,
        max_lags: Optional[int] = None,
    ) -> pd.DataFrame:
        """Runs cross-sectional Fama-MacBeth (1973) regressions per date with Newey-West HAC standard errors."""
        if not isinstance(self.factors.index, pd.MultiIndex):
            raise TypeError("Dataframe index must be a MultiIndex with (date, ticker) levels.")

        self.check_min_obs(min_obs=min_obs)

        def _fit_cs(df_cs: pd.DataFrame, cols: list) -> Optional[pd.Series]:
            sub = df_cs[[self.data.columns[0]] + cols].dropna()
            if len(sub) < min_obs:
                return None
            active = [c for c in cols if float(sub[c].std(ddof=1)) > 1e-15]
            out_p = pd.Series(0.0, index=cols, dtype=float)
            if not active:
                return out_p
            if add_intercept:
                x_cs = pd.concat([pd.Series(1.0, index=sub.index, name='_const'), sub[active]], axis=1)
            else:
                x_cs = sub[active]
            if len(sub) < max(min_obs, x_cs.shape[1] + 1):
                return None
            params = OLS(sub.iloc[:, 0], x_cs).fit().params
            out_p.loc[active] = params[active].astype(float)
            return out_p

        factor_cols = list(self.factors.columns)
        if multivariate:
            cs_rows = {}
            for dt, grp in self.data.groupby(level=0):
                p = _fit_cs(grp, factor_cols)
                if p is not None:
                    cs_rows[dt] = p
            betas_df = pd.DataFrame.from_dict(cs_rows, orient='index')
        else:
            series_list = []
            for f_col in factor_cols:
                f_vals = {}
                for dt, grp in self.data.groupby(level=0):
                    p = _fit_cs(grp, [f_col])
                    if p is not None:
                        f_vals[dt] = float(p.iloc[0])
                series_list.append(pd.Series(f_vals, name=f_col, dtype=float))
            betas_df = pd.concat(series_list, axis=1)

        if betas_df.empty:
            raise ValueError("No cross-sectional dates had enough observations for Fama-MacBeth regression.")

        means = betas_df.mean(axis=0)
        ses = pd.Series({c: self._newey_west_se(betas_df[c], max_lags=max_lags) for c in betas_df.columns}, dtype=float)
        tstats = means / ses.replace(0.0, np.nan)
        self.results = pd.DataFrame({'beta': means, 'std_error': ses, 't-stat': tstats})
        return self.results.sort_values(by='t-stat', ascending=False)
