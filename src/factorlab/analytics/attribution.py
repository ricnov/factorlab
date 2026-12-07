from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from statsmodels.api import OLS
from statsmodels.tsa.tsatools import add_trend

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
                 orthogonalize: bool = False
                 ):
        self.ret = ret
        self.factors = factors
        self.strategy = strategy
        self.window_type = window_type
        self.window_size = window_size
        self.normalize = normalize
        self.orthogonalize = orthogonalize
        self.freq = None
        self.ann_factor = ann_factor
        self.data = None
        self.index = None
        self.model = None
        self.results = None
        self.preprocess_data()
        self.get_ann_factor()
        self.normalize_data()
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

        try:
            if isinstance(self.index, pd.MultiIndex):
                lvl0_u = self.index.get_level_values(0).unique().sort_values()
                self.freq = pd.infer_freq(lvl0_u) if len(lvl0_u) >= 3 else None
            else:
                self.freq = pd.infer_freq(self.index) if len(self.index) >= 3 else None
        except ValueError:
            self.freq = None

    def get_ann_factor(self) -> Optional[int]:
        """Get annualization factor."""
        if self.ann_factor is None and self.freq is not None:
            f_up = str(self.freq).upper()
            if f_up.startswith('D'):
                self.ann_factor = 365
            elif f_up.startswith('B'):
                self.ann_factor = 252
            elif f_up.startswith('W'):
                self.ann_factor = 52
            elif f_up.startswith('M'):
                self.ann_factor = 12
            elif f_up.startswith('Q'):
                self.ann_factor = 4
            elif f_up.startswith(('Y', 'A')):
                self.ann_factor = 1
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
                       winsorize: Optional[int] = None
                       ) -> Optional[pd.DataFrame]:
        """Normalize factors and returns using FactorLab V2 normalization transforms."""
        if self.normalize:
            f_df, r_df = self.factors, self.ret
            if ts_norm:
                f_df = self._apply_norm_df(f_df, method=method, axis='ts', centering=centering, winsorize=winsorize)
                r_df = self._apply_norm_df(r_df, method=method, axis='ts', centering=centering, winsorize=winsorize)
            f_df = self._apply_norm_df(f_df, method=method, axis=self.strategy, centering=centering, winsorize=winsorize)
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
        Symmetric Löwdin (1970) / Klein & Chow (2013) factor orthogonalization preserving factor means and variances.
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
        cov = np.atleast_2d(np.cov(xc, rowvar=False))
        cov = 0.5 * (cov + cov.T)
        std = np.sqrt(np.maximum(np.diag(cov), 0.0))
        eigvals, eigvecs = np.linalg.eigh(cov)
        tol = 1e-12 * max(float(np.max(eigvals)), 1e-30)
        safe_eigs = np.where(eigvals > tol, eigvals, 1.0)
        inv_sqrt = np.where(eigvals > tol, safe_eigs ** (-0.5), 0.0)
        s_rs = eigvecs @ np.diag(inv_sqrt) @ eigvecs.T @ np.diag(std)
        orth_arr = (xc @ s_rs) + mu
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

    def pooled_regression(self, multivariate: bool = True) -> Any:
        """Pooled regression of returns on factors (without mutating self.factors)."""
        y_vec = self.ret.iloc[:, 0]
        const_s = pd.Series(1.0, index=self.factors.index, name='const')

        if multivariate:
            active_cols = [c for c in self.factors.columns if float(self.factors[c].std(ddof=1)) > 1e-15]
            x_design = pd.concat([const_s, self.factors[active_cols]], axis=1)
            self.results = OLS(y_vec, x_design, missing='drop').fit(cov_type='HAC', cov_kwds={'maxlags': 1}).summary()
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
                    res = OLS(sub_xy['_y'], x_uni).fit(cov_type='HAC', cov_kwds={'maxlags': 1})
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
        """Check minimum number of cross-sectional observations per date (level 0)."""
        counts = self.factors.groupby(level=0).count()
        valid_dates = counts[(counts >= min_obs).all(axis=1)].index
        if len(valid_dates) == 0:
            raise ValueError(
                f"Cross-section does not meet minimum number of observations (min_obs={min_obs}). "
                "Lower min_obs or increase asset universe."
            )
        lvl0 = self.data.index.get_level_values(0)
        keep = lvl0 >= valid_dates.min()
        self.data = self.data.loc[keep]
        self.factors = self.factors.loc[self.factors.index.get_level_values(0) >= valid_dates.min()]
        self.ret = self.ret.loc[self.ret.index.get_level_values(0) >= valid_dates.min()]

    def fama_macbeth_regression(self, min_obs: int = 10, multivariate: bool = False, add_intercept: bool = False) -> pd.DataFrame:
        """Runs cross-sectional Fama-MacBeth regressions for each time period to compute factor risk premia."""
        if not isinstance(self.factors.index, pd.MultiIndex):
            raise TypeError("Dataframe index must be a MultiIndex with (date, ticker) levels.")

        self.check_min_obs(min_obs=min_obs)

        def _fit_cs(df_cs: pd.DataFrame, cols: list) -> Optional[pd.Series]:
            sub = df_cs[[self.data.columns[0]] + cols].dropna()
            if len(sub) < min_obs:
                return None
            if add_intercept:
                active = [c for c in cols if float(sub[c].std(ddof=1)) > 1e-15]
                out_p = pd.Series(0.0, index=cols, dtype=float)
                if not active:
                    return out_p
                x_cs = pd.concat([pd.Series(1.0, index=sub.index, name='_const'), sub[active]], axis=1)
                if len(sub) < max(min_obs, x_cs.shape[1] + 1):
                    return None
                params = OLS(sub.iloc[:, 0], x_cs).fit().params
                out_p.loc[active] = params[active].astype(float)
                return out_p
            if len(sub) < max(min_obs, len(cols) + 1):
                return None
            params = OLS(sub.iloc[:, 0], sub[cols]).fit().params
            return params[cols]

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

        desc = betas_df.describe().T
        desc['std_error'] = desc['std'] / np.sqrt(desc['count'].clip(lower=1.0))
        desc['t-stat'] = desc['mean'] / desc['std_error'].replace(0.0, np.nan)
        self.results = desc[['mean', 'std_error', 't-stat']].rename(columns={'mean': 'beta'})
        return self.results.sort_values(by='t-stat', ascending=False)
