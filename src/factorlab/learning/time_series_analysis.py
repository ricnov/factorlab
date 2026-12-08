import contextlib
import inspect
import io
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import statsmodels
from statsmodels.api import OLS, RecursiveLS
from statsmodels.regression.rolling import RollingOLS
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from statsmodels.tsa.tsatools import add_trend

from factorlab.core.utils.utils import infer_freq_str


def rolling_window(
    callable_obj: Callable,
    data: Union[pd.DataFrame, pd.Series, np.ndarray],
    window_size: int,
    method: Optional[str] = None,
    *args,
    **kwargs,
) -> Any:
    """Applies a callable or (class, method) over chronological rolling windows of `data`."""
    is_pandas = isinstance(data, (pd.DataFrame, pd.Series))
    work = data.sort_index() if is_pandas else np.asarray(data)
    is_mi = is_pandas and isinstance(work.index, pd.MultiIndex)
    if is_mi:
        unique_dates = work.index.get_level_values(0).unique().sort_values()
        lvl0 = work.index.get_level_values(0)
        n_steps = len(unique_dates)
    else:
        n_steps = work.shape[0]
    w_sz = int(window_size)
    if n_steps < 1 or w_sz > n_steps or w_sz < 1:
        raise ValueError(f"window_size must be in [1, {n_steps}], got {window_size}.")

    df_rows, arr_rows, list_rows = [], [], []
    tuple_acc: Optional[List[list]] = None
    out_kind: Optional[str] = None

    for i in range(n_steps - w_sz + 1):
        if is_mi:
            win_dates = unique_dates[i : i + w_sz]
            window_slice = work.loc[lvl0.isin(win_dates)]
        elif is_pandas:
            window_slice = work.iloc[i : i + w_sz]
        else:
            window_slice = work[i : i + w_sz]
        if inspect.isfunction(callable_obj) or (callable(callable_obj) and not inspect.isclass(callable_obj)):
            call_args = (method, *args) if method is not None else args
            try:
                sig_fn = inspect.signature(callable_obj).parameters
                fn_has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_fn.values())
                fn_kw = dict(kwargs) if fn_has_varkw else {k: v for k, v in kwargs.items() if k in sig_fn}
            except (TypeError, ValueError):
                fn_kw = dict(kwargs)
            res = callable_obj(window_slice, *call_args, **fn_kw)
        elif inspect.isclass(callable_obj) and method is not None:
            sig_init = inspect.signature(callable_obj.__init__).parameters
            init_has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_init.values())
            init_kw = dict(kwargs) if init_has_varkw else {k: v for k, v in kwargs.items() if k in sig_init}
            inst = callable_obj(window_slice, **init_kw)
            meth = getattr(inst, method)
            sig_meth = inspect.signature(meth).parameters
            meth_has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_meth.values())
            meth_kw = dict(kwargs) if meth_has_varkw else {k: v for k, v in kwargs.items() if k in sig_meth}
            res = meth(*args, **meth_kw)
        else:
            raise TypeError("callable_obj must be a callable or (class + method).")

        if isinstance(res, pd.DataFrame):
            out_kind = "df"
            if len(res) > 0:
                if is_mi and isinstance(res.index, pd.MultiIndex):
                    df_rows.append(res.loc[res.index.get_level_values(0) == win_dates[-1]])
                else:
                    df_rows.append(res.iloc[[-1]])
        elif isinstance(res, pd.Series):
            out_kind = "series"
            idx_label = (win_dates[-1] if is_mi else window_slice.index[-1]) if is_pandas else i + w_sz - 1
            df_rows.append(pd.DataFrame([res.to_numpy()], index=[idx_label], columns=res.index))
        elif isinstance(res, np.ndarray):
            out_kind = "ndarray"
            arr_rows.append(res.reshape(1, -1) if res.ndim <= 1 else res[-1:])
        elif isinstance(res, tuple):
            out_kind = "tuple"
            if tuple_acc is None:
                tuple_acc = [[] for _ in range(len(res))]
            for slot, item in enumerate(res):
                tuple_acc[slot].append(item)
        else:
            out_kind = "list"
            list_rows.append(res)

    if out_kind in {"df", "series"}:
        return pd.concat(df_rows, axis=0, sort=False) if df_rows else pd.DataFrame()
    if out_kind == "ndarray":
        return np.vstack(arr_rows) if arr_rows else np.empty((0, 0), dtype=float)
    if out_kind == "tuple" and tuple_acc is not None:
        return tuple(tuple_acc)
    return list_rows


def expanding_window(
    callable_obj: Callable,
    data: Union[pd.DataFrame, pd.Series, np.ndarray],
    min_obs: int,
    method: Optional[str] = None,
    *args,
    **kwargs,
) -> Any:
    """Applies a callable or (class, method) over chronological expanding windows of `data`."""
    is_pandas = isinstance(data, (pd.DataFrame, pd.Series))
    work = data.sort_index() if is_pandas else np.asarray(data)
    is_mi = is_pandas and isinstance(work.index, pd.MultiIndex)
    if is_mi:
        unique_dates = work.index.get_level_values(0).unique().sort_values()
        lvl0 = work.index.get_level_values(0)
        n_steps = len(unique_dates)
    else:
        n_steps = work.shape[0]
    m_obs = int(min_obs)
    if n_steps < 1 or m_obs > n_steps or m_obs < 1:
        raise ValueError(f"min_obs must be in [1, {n_steps}], got {min_obs}.")

    df_rows, arr_rows, list_rows = [], [], []
    tuple_acc: Optional[List[list]] = None
    out_kind: Optional[str] = None

    for row in range(m_obs, n_steps + 1):
        if is_mi:
            win_dates = unique_dates[:row]
            window_slice = work.loc[lvl0.isin(win_dates)]
        elif is_pandas:
            window_slice = work.iloc[:row]
        else:
            window_slice = work[:row]
        if inspect.isfunction(callable_obj) or (callable(callable_obj) and not inspect.isclass(callable_obj)):
            call_args = (method, *args) if method is not None else args
            try:
                sig_fn = inspect.signature(callable_obj).parameters
                fn_has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_fn.values())
                fn_kw = dict(kwargs) if fn_has_varkw else {k: v for k, v in kwargs.items() if k in sig_fn}
            except (TypeError, ValueError):
                fn_kw = dict(kwargs)
            res = callable_obj(window_slice, *call_args, **fn_kw)
        elif inspect.isclass(callable_obj) and method is not None:
            sig_init = inspect.signature(callable_obj.__init__).parameters
            init_has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_init.values())
            init_kw = dict(kwargs) if init_has_varkw else {k: v for k, v in kwargs.items() if k in sig_init}
            inst = callable_obj(window_slice, **init_kw)
            meth = getattr(inst, method)
            sig_meth = inspect.signature(meth).parameters
            meth_has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_meth.values())
            meth_kw = dict(kwargs) if meth_has_varkw else {k: v for k, v in kwargs.items() if k in sig_meth}
            res = meth(*args, **meth_kw)
        else:
            raise TypeError("callable_obj must be a callable or (class + method).")

        if isinstance(res, pd.DataFrame):
            out_kind = "df"
            if len(res) > 0:
                if is_mi and isinstance(res.index, pd.MultiIndex):
                    df_rows.append(res.loc[res.index.get_level_values(0) == win_dates[-1]])
                else:
                    df_rows.append(res.iloc[[-1]])
        elif isinstance(res, pd.Series):
            out_kind = "series"
            idx_label = (win_dates[-1] if is_mi else window_slice.index[-1]) if is_pandas else row - 1
            df_rows.append(pd.DataFrame([res.to_numpy()], index=[idx_label], columns=res.index))
        elif isinstance(res, np.ndarray):
            out_kind = "ndarray"
            arr_rows.append(res.reshape(1, -1) if res.ndim <= 1 else res[-1:])
        elif isinstance(res, tuple):
            out_kind = "tuple"
            if tuple_acc is None:
                tuple_acc = [[] for _ in range(len(res))]
            for slot, item in enumerate(res):
                tuple_acc[slot].append(item)
        else:
            out_kind = "list"
            list_rows.append(res)

    if out_kind in {"df", "series"}:
        return pd.concat(df_rows, axis=0, sort=False) if df_rows else pd.DataFrame()
    if out_kind == "ndarray":
        return np.vstack(arr_rows) if arr_rows else np.empty((0, 0), dtype=float)
    if out_kind == "tuple" and tuple_acc is not None:
        return tuple(tuple_acc)
    return list_rows


def add_lags(data: Union[pd.DataFrame, pd.Series], n_lags: int) -> pd.DataFrame:
    """
    Adds causal lags to time series data after sorting chronologically.
    """
    if n_lags < 1:
        raise ValueError(f"Number of lags {n_lags} must be greater than 0.")

    if isinstance(data, pd.Series):
        data = data.to_frame()

    orig_idx = data.index
    data_s = data.sort_index()
    lagged_cols_list = []

    for col in data_s.columns:
        if isinstance(data_s.index, pd.MultiIndex):
            lagged_cols = [
                data_s.groupby(level=1)[col].shift(lag).rename(f"{str(col)}_L{str(lag)}")
                for lag in range(1, n_lags + 1)
            ]
        else:
            lagged_cols = [
                data_s[col].shift(lag).rename(f"{str(col)}_L{str(lag)}")
                for lag in range(1, n_lags + 1)
            ]
        lagged_cols_list.extend(lagged_cols)

    new_df = pd.concat([data_s] + lagged_cols_list, axis=1, sort=False)
    return new_df.reindex(orig_idx)


class TimeSeriesAnalysis:
    """
    Class for time series analytics.
    """
    def __init__(self,
                 target: Union[pd.DataFrame, pd.Series],
                 features: Optional[Union[pd.DataFrame, pd.Series]] = None,
                 log: bool = False,
                 diff: bool = False,
                 n_lags: Optional[int] = None,
                 trend: Optional[str] = None,
                 window_type: str = 'fixed',
                 window_size: Optional[int] = 365
                 ):
        """
        Initialize TimeSeriesAnalysis class.

        Parameters
        ----------
        target: DataFrame or Series
            DataFrame or Series with DatetimeIndex and target variable (y) (column).
        features: DataFrame or Series, default None
            DataFrame or Series with DatetimeIndex and predictor variables (X) (columns).
        log: bool, default False
            Computes log of series.
        diff: bool, default False
            Computes difference of series.
        n_lags: int, default None
            Number of lags to include in the model.
        trend: str, {'c', 't', ct', 'ctt'}, default None
            Adds constant and time trend variables to X.
            'n': no constant or trend
            'c': adds intercept term/constant.
            't': adds time trend only.
            'ct': adds intercept term and time trend.
            'ctt': adds intercept term, time trend, and quadratic trend.
        window_type: str, {'fixed', 'expanding', 'rolling'}, default 'fixed'
            Window type used in the linear regression estimation procedure.
        window_size: int, default 365
            Size of rolling or expanding window (number of observations).
        """
        self._raw_target = target.copy() if hasattr(target, 'copy') else target
        self._raw_features = features.copy() if (features is not None and hasattr(features, 'copy')) else features
        self.target = target
        self.features = features
        self.log = log
        self.diff = diff
        self.n_lags = n_lags
        self.trend = trend
        self.window_type = window_type
        self.window_size = window_size
        self.data = None
        self._clean_data = None
        self._clean_target = None
        self._clean_features = None
        self.index = None
        self.freq = None
        self.model = {}
        self.results = None
        self._preprocess_data()

    def _preprocess_data(self) -> pd.DataFrame:
        """
        Preprocess time series data.

        Returns
        -------
        data: pd.DataFrame
            DataFrame with preprocessed time series data.
        """
        tgt = self._raw_target.copy() if hasattr(self._raw_target, 'copy') else self._raw_target
        feats = self._raw_features.copy() if (self._raw_features is not None and hasattr(self._raw_features, 'copy')) else self._raw_features

        if isinstance(tgt, pd.DataFrame):
            tgt = tgt.iloc[:, 0]
        tgt = tgt.sort_index()
        if isinstance(feats, pd.Series):
            feats = feats.to_frame()
        if feats is not None:
            feats = feats.sort_index()

        # log transform (causal, non-positive values -> NaN)
        if self.log:
            tgt = np.log(tgt.astype(float).where(tgt.astype(float) > 0.0))
            if feats is not None:
                f_num = feats.astype(float)
                feats = np.log(f_num.where(f_num > 0.0))

        # first difference (per ticker on MultiIndex)
        if self.diff:
            tgt = tgt.groupby(level=1).diff() if isinstance(tgt.index, pd.MultiIndex) else tgt.diff()
            if feats is not None:
                feats = feats.groupby(level=1).diff() if isinstance(feats.index, pd.MultiIndex) else feats.diff()

        # concat features and target
        self.data = pd.concat([tgt, feats], axis=1, sort=False).dropna()
        self.target = self.data.iloc[:, 0]
        self.features = self.data.iloc[:, 1:]

        # index
        self.index = self.data.index
        if isinstance(self.index, pd.MultiIndex):
            if not isinstance(self.index.levels[0], pd.DatetimeIndex):
                self.index = self.index.set_levels(pd.to_datetime(self.index.levels[0]), level=0)
                self.data.index = self.index
                self.target.index = self.index
                self.features.index = self.index
        else:
            if not isinstance(self.index, pd.DatetimeIndex):
                self.index = pd.to_datetime(self.index)
                self.data.index = self.index
                self.target.index = self.index
                self.features.index = self.index

        # freq
        if isinstance(self.index, pd.MultiIndex):
            lvl0_u = self.index.get_level_values(0).unique().sort_values()
            self.freq = infer_freq_str(lvl0_u) if len(lvl0_u) >= 3 else None
        else:
            self.freq = infer_freq_str(self.index) if len(self.index) >= 3 else None

        self._clean_data = self.data.copy()
        self._clean_target = self.target.copy()
        self._clean_features = self.features.copy()

        return self.data

    def _reset_working_state(self) -> None:
        """Restore clean preprocessed data and clear model/results before estimation."""
        self.data = self._clean_data.copy()
        self.target = self._clean_target.copy()
        self.features = self.features.copy() if self._clean_features is None else self._clean_features.copy()
        self.index = self.data.index
        self.model = {}
        self.results = None

    def _create_lags(self) -> pd.DataFrame:
        """
        Create lags for features and target.

        Returns
        -------
        new_df: pd.DataFrame
            DataFrame with the time series data and lags of those data added.
        """
        if self.n_lags is not None and self.n_lags > 0:
            target = add_lags(self.target, self.n_lags)
            if self.features is not None and self.features.shape[1] > 0:
                features = add_lags(self.features, self.n_lags)
                self.data = pd.concat([target, features], axis=1, sort=False).dropna()
            else:
                self.data = target.dropna()
            self.target = self.data.iloc[:, 0]
            self.features = self.data.iloc[:, 1:]
            self.index = self.data.index

            return self.data

    def _add_trend(self) -> pd.DataFrame:
        """
        Add intercept to time series data.

        Returns
        -------
        new_df: pd.DataFrame
            DataFrame with the time series data and intercept added.
        """
        if self.trend is not None:
            if self.trend not in ['n', 'c', 't', 'ct', 'ctt']:
                raise ValueError(f"Trend {self.trend} is not a valid trend. Select from ['n', 'c', 't', 'ct', 'ctt'].")

            has_feats = self.features is not None and self.features.shape[1] > 0
            if isinstance(self.target.index, pd.MultiIndex):
                if not has_feats:
                    self.features = self.target.to_frame().groupby(level=1, group_keys=False).\
                        apply(add_trend, trend=self.trend, prepend=True).iloc[:, :-1]
                else:
                    self.features = self.features.groupby(level=1, group_keys=False).\
                        apply(add_trend, trend=self.trend, prepend=True)
            else:
                if not has_feats:
                    self.features = add_trend(self.target.to_frame(), trend=self.trend, prepend=True).iloc[:, :-1]
                else:
                    self.features = add_trend(self.features, trend=self.trend, prepend=True)

            self.data = pd.concat([self.target, self.features], axis=1, sort=False).dropna()
            self.target = self.data.iloc[:, 0]
            self.features = self.data.iloc[:, 1:]
            self.index = self.data.index

            return self.data

    def _fit_ols(self,
                 cov_type: Optional[str] = 'nonrobust',
                 cov_kwds: Optional[dict] = None
                 ) -> Any:
        """
        Fit ordinary least squares regression model using Statsmodels.

        See statsmodels.regression.linear_model.OLS for more information.

        Parameters
        ----------
        cov_type: str, {'nonrobust', 'HC0', 'HC1', 'HC2', 'HC3', 'HAC'}, default None
            Covariance estimator to use.
        cov_kwds: any, default None
            Keywords for alternative covariance estimators.

        Returns
        -------
        out: Any
            Output from linear regression estimation.
        """
        if isinstance(self.target.index, pd.MultiIndex):
            for ticker, ticker_df in self.data.groupby(level=1):
                self.model[ticker] = OLS(self.target.loc[:, ticker, :], self.features.loc[:, ticker, :],
                                        missing='drop').fit(cov_type=cov_type, cov_kwds=cov_kwds)

        else:
            self.model = OLS(self.target, self.features, missing='drop').fit(cov_type=cov_type, cov_kwds=cov_kwds)

        return self.model

    def _fit_recursive_ols(self) -> Any:
        """
        Fit recursive least squares regression model using Statsmodels.

        See statsmodels.regression.linear_model.RecursiveLS for more information.
        -------
        out: Any
            Output from linear regression estimation.
        """
        if isinstance(self.target.index, pd.MultiIndex):
            for ticker, ticker_df in self.target.groupby(level=1):
                self.model[ticker] = RecursiveLS(self.target.loc[:, ticker, :], self.features.loc[:, ticker, :],
                                                missing='drop').fit()
        else:
            self.model = RecursiveLS(self.target, self.features, missing='drop').fit()

        return self.model

    def _fit_rolling_ols(self, cov_type: Optional[str] = 'nonrobust', cov_kwds: Optional[dict] = None) -> Any:
        """
        Fit rolling ordinary least squares regression model using Statsmodels.

        See statsmodels.regression.linear_model.RollingOLS for more information.

        Parameters
        ----------
        cov_type: str, {'nonrobust', 'HCCM', 'HC0'}, default 'nonrobust'
            Covariance estimator to use.
        cov_kwds: any, default None
            Keywords for alternative covariance estimators.

        Returns
        -------
        out: Any
            Output from linear regression estimation.
        """
        if isinstance(self.target.index, pd.MultiIndex):
            for ticker, ticker_df in self.target.groupby(level=1):
                t_ser = self.target.loc[:, ticker, :]
                f_df = self.features.loc[:, ticker, :]
                if len(t_ser) < self.window_size:
                    continue
                self.model[ticker] = RollingOLS(t_ser, f_df,
                                               window=self.window_size, missing='drop').fit(cov_type=cov_type,
                                                                                            cov_kwds=cov_kwds)
        else:
            if len(self.target) < self.window_size:
                raise ValueError(
                    f"Target length ({len(self.target)}) must be >= window_size ({self.window_size}) for RollingOLS."
                )
            self.model = RollingOLS(self.target, self.features, window=self.window_size,
                                    missing='drop').fit(cov_type=cov_type, cov_kwds=cov_kwds)

        return self.model

    @staticmethod
    def get_model_output(model_res: Union[statsmodels.regression.linear_model.RegressionResultsWrapper,
                                Dict[str, statsmodels.regression.linear_model.RegressionResultsWrapper]],
                         output: str = 'predict') -> Any:
        """
        Get output from linear regression model.

        Parameters
        ----------
        model_res: statsmodels.regression.linear_model.RegressionResultsWrapper
            Linear regression model.
        output: str, {'params', 'pvalues', 'predict', 'resid', 'rsquared', 'f_pvalue', 'summary'}, default 'predict'
            'params': coefficients from linear regression fit.
            'recursive_coefficients': coefficients from recursive least squares regression.
            'pvalues': p-values of coefficients.
            'predict': predictions from linear regression fit (y_hat).
            'fittedvalues': predictions from recursive least squares regression.
            'resid': residuals from linear regression fit.
            'resid_recursive': residuals from recursive least squares regression.
            'rsquared': coefficient of determination, aka R-squared of linear regression. Measures goodness of fit.
            'f_pvalue': The p-value of the F-statistic.
            'summary': summary results from linear regression estimation.

        Returns
        -------
        out: Any
            Output from linear regression estimation.
        """
        # output
        if hasattr(model_res, output):
            if callable(getattr(model_res, output)):
                out = getattr(model_res, output)()
            else:
                out = getattr(model_res, output)
        else:
            raise ValueError(f"Output {output} is not a valid output. "
                             f"Select from ['params', 'pvalues', 'predict', 'resid', 'rsquared', 'f_pvalue', "
                             f"'summary'].")

        return out

    def ols(self,
            output: str = 'predict',
            cov_type: Optional[str] = 'nonrobust',
            cov_kwds: Optional[dict] = None
            ) -> Any:
        """
        Ordinary least squares regression of target (y) on predictors (X).

        See statsmodels.regression.linear_model.OLS for more information.

        Parameters
        ----------
        output: str, {'params', 'pvalues', 'predict', 'resid', 'rsquared', 'f_pvalue', 'summary'}, default 'predict'
            'params': coefficients from linear regression fit.
            'pvalues': p-values of coefficients.
            'predict': predictions from linear regression fit (y_hat).
            'resid': residuals from linear regression fit (y - y_hat).
            'rsquared': coefficient of determination, aka R-squared of linear regression. Measures goodness of fit.
            'f_pvalue': The p-value of the F-statistic.
            'summary': summary results from linear regression estimation.
        cov_type: str, {None, 'HAC'}, default None
            Covariance estimator to use.
        cov_kwds: any, default None
            Keywords for alternative covariance estimators.

        Returns
        -------
        results: Any
            Output from linear regression estimation.
        """
        self._reset_working_state()

        # lags
        self._create_lags()

        # constant and trend
        self._add_trend()

        # fit ols
        self._fit_ols(cov_type=cov_type, cov_kwds=cov_kwds)

        # get output
        if isinstance(self.target.index, pd.MultiIndex):
            if output in ['params', 'pvalues', 'rsquared', 'f_pvalue', 'summary']:
                self.results = pd.DataFrame(index=self.model.keys(),
                                   data=[self.get_model_output(self.model[ticker], output=output)
                                         for ticker in self.model.keys()]).round(decimals=4)
                if output in ['rsquared', 'f_pvalue', 'summary']:
                    self.results.columns = [output]
            else:
                for ticker in self.model.keys():
                    vals = self.get_model_output(self.model[ticker], output=output)
                    if output == 'resid':
                        vals = vals.values
                    idx = self.target.loc[:, ticker, :].index
                    df = pd.DataFrame(index=pd.MultiIndex.from_product([idx, [ticker]], names=['date', 'ticker']),
                                      data=vals,
                                      columns=[output])
                    self.results = pd.concat([self.results, df])
                # sort index
                if self.results is not None:
                    self.results = self.results.sort_index()
                if output == 'predict' and self.results is not None:
                    self.results.columns = ['y_hat']
        else:
            if output in ['predict', 'resid']:
                self.results = pd.DataFrame(index=self.index, data=self.get_model_output(self.model, output=output),
                                   columns=[output])
                if output == 'predict':
                    self.results.columns = ['y_hat']
            else:
                self.results = self.get_model_output(self.model, output=output)

        return self.results

    def expanding_ols(self, output: str = 'predict') -> Any:
        """
        Expanding window ordinary least squares regression of target (y) on predictors (X).

        See statsmodels.regression.linear_model.RecursiveLS for more information.

        Parameters
        ----------
        output: str, {'params', 'pvalues', 'predict', 'resid', 'rsquared', 'summary'}, default 'predict'
            'params': coefficients from linear regression fit.
            'pvalues': p-values of coefficients.
            'predict': predictions from linear regression fit (y_hat).
            'resid': residuals from linear regression fit (y - y_hat).
            'rsquared': coefficient of determination, aka R-squared of linear regression. Measures goodness of fit.
            'summary': summary results from linear regression estimation.

        Returns
        -------
        results: Any
            Output from linear regression estimation.
        """
        self._reset_working_state()

        # lags
        self._create_lags()

        # constant and trend
        self._add_trend()

        # fit ols
        self._fit_recursive_ols()

        # get output
        if isinstance(self.target.index, pd.MultiIndex):
            if output == 'params':
                for ticker in self.model.keys():
                    vals = self.get_model_output(self.model[ticker], output='recursive_coefficients')['filtered'].T
                    idx = self.target.loc[:, ticker, :].index
                    df = pd.DataFrame(index=pd.MultiIndex.from_product([idx, [ticker]], names=['date', 'ticker']),
                                      data=vals, columns=self.features.columns)
                    self.results = pd.concat([self.results, df])
                # sort index
                if self.results is not None:
                    self.results = self.results.sort_index()

            elif output == 'resid':
                for ticker in self.model.keys():
                    vals = self.get_model_output(self.model[ticker], output=output).values
                    idx = self.target.loc[:, ticker, :].index
                    df = pd.DataFrame(index=pd.MultiIndex.from_product([idx, [ticker]], names=['date', 'ticker']),
                                      data=vals,
                                      columns=[output])
                    self.results = pd.concat([self.results, df])
                # sort index
                if self.results is not None:
                    self.results = self.results.sort_index()

            elif output == 'predict':
                for ticker in self.model.keys():
                    vals = self.get_model_output(self.model[ticker], output='fittedvalues')
                    idx = vals.index
                    df = pd.DataFrame(index=pd.MultiIndex.from_product([idx, [ticker]], names=['date', 'ticker']),
                                      data=vals.values, columns=['y_hat'])
                    self.results = pd.concat([self.results, df])
                # sort index
                if self.results is not None:
                    self.results = self.results.sort_index()

            elif output in ['pvalues', 'summary']:
                self.results = pd.DataFrame(index=self.model.keys(),
                                            data=[self.get_model_output(self.model[ticker], output=output)
                                                  for ticker in self.model.keys()]).round(decimals=4)
                if output == 'summary':
                    self.results.columns = [output]

            elif output == 'rsquared':
                rsq_dict = {ticker: self.get_model_output(self.model[ticker], output=output)
                            for ticker in self.model.keys()}
                self.results = pd.DataFrame(rsq_dict, index=[output]).T.round(decimals=4)

        else:
            if output == 'params':
                vals = self.get_model_output(self.model, output='recursive_coefficients')['filtered'].T
                self.results = pd.DataFrame(index=self.target.index, data=vals, columns=self.features.columns)
            elif output == 'resid':
                vals = self.get_model_output(self.model, output=output)
                self.results = pd.DataFrame(index=self.target.index, data=vals, columns=[output])
            elif output == 'predict':
                vals = self.get_model_output(self.model, output='fittedvalues')
                self.results = pd.DataFrame(index=vals.index, data=vals.values, columns=['y_hat'])
            else:
                self.results = self.get_model_output(self.model, output=output)

        return self.results

    def rolling_ols(self,
                    output: str = 'predict',
                    cov_type: Optional[str] = 'nonrobust',
                    cov_kwds: Optional[dict] = None
                    ) -> Any:
        """
        Rolling window ordinary least squares regression of target (y) on predictors (X).

        See statsmodels.regression.linear_model.RollingOLS for more information.

        Parameters
        ----------
        output: str, {'params', 'pvalues', 'predict', 'resid', 'rsquared', 'f_pvalue', 'summary'}, default 'predict'
            'params': coefficients from linear regression fit.
            'pvalues': p-values of coefficients.
            'predict': predictions from linear regression fit (y_hat).
            'resid': residuals from linear regression fit (y - y_hat).
            'rsquared': coefficient of determination, aka R-squared of linear regression. Measures goodness of fit.
            'f_pvalue': The p-value of the F-statistic.
            'summary': summary results from linear regression estimation.
        cov_type: str, {'nonrobust', 'HCCM', 'HC0'}, default 'nonrobust'
            Covariance estimator to use.
        cov_kwds: any, default None
            Keywords for alternative covariance estimators.

        Returns
        -------
        results: Any
            Output from linear regression estimation.

        """
        self._reset_working_state()

        # lags
        self._create_lags()

        # constant and trend
        self._add_trend()

        # fit ols
        self._fit_rolling_ols(cov_type=cov_type, cov_kwds=cov_kwds)

        # get output
        if isinstance(self.target.index, pd.MultiIndex):
            if output in ['params', 'rsquared', 'f_pvalue']:
                for ticker in self.model.keys():
                    vals = self.get_model_output(self.model[ticker], output=output)
                    if isinstance(vals, pd.Series):
                        vals = vals.to_frame()
                    idx = vals.index
                    if output == 'params':
                        df = pd.DataFrame(index=pd.MultiIndex.from_product([idx, [ticker]], names=['date', 'ticker']),
                                          data=vals.values, columns=self.features.columns)
                    else:
                        df = pd.DataFrame(index=pd.MultiIndex.from_product([idx, [ticker]], names=['date', 'ticker']),
                                          data=vals.clip(0).values, columns=[output])
                    self.results = pd.concat([self.results, df])

            elif output in ['pvalues']:
                for ticker in self.model.keys():
                    vals = self.get_model_output(self.model[ticker], output=output)
                    idx = self.target.loc[:, ticker, :].index
                    df = pd.DataFrame(index=pd.MultiIndex.from_product([idx, [ticker]], names=['date', 'ticker']),
                                      data=vals, columns=self.features.columns)
                    self.results = pd.concat([self.results, df])

            elif output in ['predict', 'resid']:
                for ticker in self.model.keys():
                    coef = self.get_model_output(self.model[ticker], output='params')
                    df = coef.mul(self.features.loc[:, ticker, :], axis=0).sum(axis=1, min_count=1).to_frame(name='y_hat')
                    if output == 'resid':
                        df = self.target.loc[:, ticker, :].sub(df.y_hat, axis=0).to_frame(name='resid')
                    # add ticker to index
                    idx = df.index
                    df = pd.DataFrame(index=pd.MultiIndex.from_product([idx, [ticker]], names=['date', 'ticker']),
                                      data=df.values, columns=df.columns)
                    self.results = pd.concat([self.results, df])

            else:
                raise ValueError(f"Output {output} is not a valid output. "
                                 f"Select from ['params', 'pvalues', 'predict', 'resid', 'rsquared', 'f_pvalue'].")
            # sort index
            if self.results is not None:
                self.results = self.results.sort_index()
            else:
                empty_cols = (
                    list(self.features.columns)
                    if output in ['params', 'pvalues']
                    else (['y_hat'] if output == 'predict' else [output])
                )
                self.results = pd.DataFrame(
                    columns=empty_cols,
                    index=pd.MultiIndex.from_arrays([[], []], names=['date', 'ticker']),
                )

        else:
            if output == 'pvalues':
                vals = self.get_model_output(self.model, output=output)
                self.results = pd.DataFrame(index=self.target.index, data=vals, columns=self.features.columns)

            elif output in ['predict', 'resid']:
                coef = self.get_model_output(self.model, output='params')
                self.results = coef.mul(self.features, axis=0).sum(axis=1, min_count=1).to_frame(name='y_hat')
                if output == 'resid':
                    self.results = self.target.sub(self.results.y_hat, axis=0).to_frame(name='resid')

            elif output in ['rsquared', 'f_pvalue']:
                self.results = self.get_model_output(self.model, output=output).to_frame(name=output).clip(0)

            elif output == 'params':
                self.results = self.get_model_output(self.model, output=output)

            else:
                raise ValueError(f"Output {output} is not a valid output. "
                                 f"Select from ['params', 'pvalues', 'predict', 'resid', 'rsquared', 'f_pvalue'].")

        return self.results

    def linear_regression(self,
                          output: str = 'predict',
                          cov_type: Optional[str] = 'nonrobust',
                          cov_kwds: Optional[dict] = None
                          ) -> Any:
        """
        Linear regression of target (y) on predictors (X).

        Parameters
        ----------
        output: str, {'params', 'pvalues', 'predict', 'resid', 'rsquared', 'f_pvalue', 'summary'}, default 'predict'
            'params': coefficients from linear regression fit.
            'pvalues': p-values of coefficients.
            'predict': predictions from linear regression fit (y_hat).
            'resid': residuals from linear regression fit (y - y_hat).
            'rsquared': coefficient of determination, aka R-squared of linear regression. Measures goodness of fit.
            'f_pvalue': The p-value of the F-statistic.
            'summary': summary results from linear regression estimation.
        cov_type: str, {'nonrobust', 'HAC'}, default None
            Covariance estimator to use.
        cov_kwds: any, default None
            Keywords for alternative covariance estimators.

        Returns
        -------
        out: Any
            Output from linear regression estimation.
        """
        # fixed window
        if self.window_type == 'fixed':
            return self.ols(output=output, cov_type=cov_type, cov_kwds=cov_kwds)
        # expanding window
        elif self.window_type == 'expanding':
            return self.expanding_ols(output=output)
        # rolling window
        elif self.window_type == 'rolling':
            return self.rolling_ols(output=output, cov_type=cov_type, cov_kwds=cov_kwds)

    def adf_test(self, coef: str = 'c', autolag: Optional[str] = 'AIC') -> pd.DataFrame:
        """
        Augmented Dickey-Fuller test for unit root.

        Parameters
        ----------
        coef: str, {'c', 'ct', 'ctt'}, default 'c'
            Constant and trend order to include in regression.
            'c': constant only.
            'ct': constant and trend.
            'ctt': constant, trend, and quadratic trend.
        autolag: str, {“AIC”, “BIC”, “t-stat”, None}, default, 'AIC'
            Method to use when automatically determining the lag length among the values 0, 1, …, maxlag.
            If “AIC” (default) or “BIC”, then the number of lags is chosen to minimize the corresponding information
            criterion. "t-stat” based choice of maxlag starts with maxlag and drops a lag until the t-statistic
            on the last lag length is significant using a 5%-sized test. If None, then the number of included lags
            is set to maxlag.

        Returns
        -------
        results: pd.DataFrame
            Results from Augmented Dickey-Fuller test.
        """
        # store results
        self.results = None

        # drop const and/or trend
        cols = [col for col in self.data.columns if col not in ['const', 'trend', 'trend_squared']]

        if isinstance(self.target.index, pd.MultiIndex):
            # loop through tickers, cols
            for ticker, ticker_df in self.data.groupby(level=1):
                for col in cols:
                    # adf test
                    stats = adfuller(self.data.loc[:, ticker, :][col], maxlag=self.n_lags,
                                     regression=coef, autolag=autolag)
                    # dict for test stats
                    adf_dict = {'adf': stats[0], 'p-val': stats[1], 'lags': stats[2], 'nobs': stats[3],
                                '1%': stats[4]['1%'].round(decimals=4), '5%': stats[4]['5%'], '10%': stats[4]['10%']}
                    # create df
                    # adf_df = pd.DataFrame(adf_dict, index=[col]).round(decimals=4)
                    adf_df = pd.DataFrame(adf_dict, index=pd.MultiIndex.from_product([[ticker], [col]],
                                                                                     names=['ticker', 'series']))
                    self.results = pd.concat([self.results, adf_df])

        else:
            # loop through cols
            for col in cols:
                # adf test
                stats = adfuller(self.data[col], maxlag=self.n_lags, regression=coef, autolag=autolag)
                # dict for test stats
                adf_dict = {'adf': stats[0], 'p-val': stats[1], 'lags': stats[2], 'nobs': stats[3],
                            '1%': stats[4]['1%'].round(decimals=4), '5%': stats[4]['5%'], '10%': stats[4]['10%']}
                # create df
                adf_df = pd.DataFrame(adf_dict, index=[col]).round(decimals=4)
                self.results = pd.concat([self.results, adf_df])

        return self.results

    def granger_causality(self,
                          test: str = 'ssr_ftest',
                          add_const: bool = True,
                          alpha: float = 0.05
                          ) -> pd.DataFrame:
        """
        Runs four tests for granger non causality of 2 time series (target, feature).
        """
        # check index
        if isinstance(self.target.index, pd.MultiIndex):
            raise TypeError("Granger causality test is not supported for MultiIndex dataframes.")
        # lags
        if self.n_lags is None:
            eff_lags = max(1, int(np.log(max(len(self.features), 2))))
        else:
            eff_lags = int(self.n_lags)
            if eff_lags < 1:
                raise ValueError(f"n_lags must be >= 1 for Granger causality, got {self.n_lags}.")
        self.n_lags = eff_lags

        # gc stats df
        self.results = pd.DataFrame(columns=[test, 'p-val'])

        for feature in self.features.columns:  # loop through features
            data = pd.concat([self.target, self.features[feature]], axis=1, sort=False)
            with contextlib.redirect_stdout(io.StringIO()):
                res = grangercausalitytests(data, maxlag=eff_lags, addconst=add_const)
            # add to df
            for i in range(1, eff_lags + 1):
                if res[i][0][test][1] <= alpha:
                    self.results.loc[f"{feature}_L{i}", test] = res[i][0][test][0]
                    self.results.loc[f"{feature}_L{i}", 'p-val'] = res[i][0][test][1]

        return self.results.astype(float).round(decimals=4).sort_values(by=test, ascending=False)

rolling_window_complete = rolling_window
