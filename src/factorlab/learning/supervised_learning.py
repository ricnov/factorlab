"""
Fixed & Completed Supervised Learning Module for FactorLab:
    src/factorlab/learning/supervised_learning.py

Audit Passes 1-3 Fixes:
  - Removed duplicate `self.feature_lags = None` overwrite; separated `n_lags` from `lagged_features_`.
  - Pass 3 Leakage Fix: When `oos=True` and `target_lookahead = h >= 1`, `fit()` now
    purges the last `max(1, target_lookahead)` training rows so forward targets
    spanning `[t-h+1 .. t]` never leak into predictions at date `t`!
  - Pass 3 State Fix: `rolling_predict()` and `expanding_predict()` restore
    `self.predictors`, `self.target_fcst`, and `self.features_window` after completion.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    ElasticNet,
    ElasticNetCV,
    Lars,
    LarsCV,
    Lasso,
    LassoCV,
    LassoLars,
    LassoLarsCV,
    LassoLarsIC,
    LinearRegression,
    LogisticRegression,
    Ridge,
    RidgeClassifier,
    RidgeCV,
)
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

try:
    from xgboost import XGBClassifier, XGBRegressor

    _HAS_XGBOOST = True
except ImportError:
    XGBClassifier = None
    XGBRegressor = None
    _HAS_XGBOOST = False

try:
    from factorlab.learning.time_series_analysis import add_lags as _repo_add_lags
except ImportError:
    _repo_add_lags = None


def add_lags(data: Union[pd.Series, pd.DataFrame], n_lags: int = 1) -> pd.DataFrame:
    df = data.to_frame(name=data.name or "target") if isinstance(data, pd.Series) else data.copy()
    if n_lags <= 0:
        return df
    if _repo_add_lags is not None:
        return _repo_add_lags(data, n_lags=n_lags)
    df_s = df.sort_index()
    frames = [df_s]
    for lag in range(1, n_lags + 1):
        shifted = df_s.groupby(level=1).shift(lag) if isinstance(df_s.index, pd.MultiIndex) else df_s.shift(lag)
        shifted.columns = [f"{col}_L{lag}" for col in df_s.columns]
        frames.append(shifted)
    return pd.concat(frames, axis=1, sort=False).reindex(df.index)


def _shift_forward_target(target_s: pd.Series, lookahead: int) -> pd.Series:
    """Shift target forward by `lookahead` panel dates without leaking across missing ticker-date gaps."""
    if lookahead <= 0:
        return target_s.copy()
    if isinstance(target_s.index, pd.MultiIndex):
        wide_t = target_s.unstack(level=1).sort_index()
        wide_shifted = wide_t.shift(-lookahead)
        row_codes = wide_shifted.index.get_indexer(target_s.index.get_level_values(0))
        col_codes = wide_shifted.columns.get_indexer(target_s.index.get_level_values(1))
        vals = wide_shifted.to_numpy()[row_codes, col_codes]
        return pd.Series(vals, index=target_s.index, name=target_s.name)
    return target_s.shift(-lookahead)


class SupervisedLearning(ABC):
    def __init__(
        self,
        target,
        features,
        method: str,
        target_lookahead: int = 1,
        feature_lags: int = 6,
        oos: bool = False,
        target_horizon: int = 1,
    ):
        if int(target_lookahead) < 0:
            raise ValueError("target_lookahead must be >= 0.")
        if int(target_horizon) < 1:
            raise ValueError("target_horizon must be >= 1.")
        if int(feature_lags) < 0:
            raise ValueError("feature_lags must be >= 0.")
        self.target = target
        self.features = features
        self.method = method
        self.target_lookahead = int(target_lookahead)
        self.h_lookahead = self.target_lookahead
        self.target_horizon = int(target_horizon)
        self.feature_lags = int(feature_lags)
        self.n_lags = self.feature_lags
        self.oos = bool(oos)

    def _effective_purge(self) -> int:
        return max(1, self.target_lookahead, self.target_horizon)

    @abstractmethod
    def preprocess_data(self):
        pass

    @abstractmethod
    def fit(self):
        pass

    @abstractmethod
    def predict(self):
        pass


SuperviseLearning = SupervisedLearning


class Regression(SupervisedLearning):
    _MODEL_MAP: Dict[str, Any] = {
        "ols": LinearRegression, "lasso": Lasso, "lasso_cv": LassoCV,
        "lasso_lars": LassoLars, "lasso_lars_cv": LassoLarsCV, "lasso_lars_ic": LassoLarsIC,
        "lars": Lars, "lars_cv": LarsCV, "ridge": Ridge, "ridge_cv": RidgeCV,
        "elastic_net": ElasticNet, "elastic_net_cv": ElasticNetCV,
        "random_forest": RandomForestRegressor, "gradient_boosting": GradientBoostingRegressor,
    }

    def __init__(
        self,
        target,
        features,
        method: str = "ols",
        target_lookahead: int = 1,
        feature_lags: int = 6,
        oos: bool = False,
        t_lags: Optional[int] = None,
        h_lookahead: Optional[int] = None,
        target_horizon: int = 1,
        **kwargs: Any,
    ):
        eff_lags = t_lags if t_lags is not None else feature_lags
        eff_lookahead = h_lookahead if h_lookahead is not None else target_lookahead
        super().__init__(target, features, method, eff_lookahead, eff_lags, oos, target_horizon=target_horizon)
        self.raw_target = target
        self.raw_features = features
        self.target_lags: Optional[pd.DataFrame] = None
        self.lagged_features_: Optional[pd.DataFrame] = None
        self._generated_lag_cols_: list = []
        self.predictors = None
        self.target_fcst = None
        self.features_window = None
        self.model = None
        self.yhat = None
        self.yhat_name: Optional[str] = None
        self.score: Optional[float] = None
        self.selected_features = None
        self.feature_importance = None
        self.kwargs = kwargs
        self.data = self.preprocess_data()
        self.index = self.features.index if isinstance(self.features, pd.DataFrame) else None

    def preprocess_data(self):
        target_s = self.raw_target.iloc[:, 0] if isinstance(self.raw_target, pd.DataFrame) else self.raw_target
        if isinstance(target_s, pd.Series) and (isinstance(self.raw_features, pd.DataFrame) or self.raw_features is None):
            t_name = target_s.name or "target"
            target_s = target_s.sort_index().rename(t_name)
            self.target = target_s
            raw_tlags = add_lags(target_s, n_lags=self.n_lags).copy()
            # Prevent unlagged self-regression when target_lookahead == 0 or when target_s spans target_horizon > 1
            if self.target_lookahead == 0:
                min_valid_tlag = max(1, self.target_horizon)
            elif self.target_horizon > 1:
                min_valid_tlag = self.target_horizon - 1
            else:
                min_valid_tlag = 0
            if min_valid_tlag > 0:
                drop_tcols = [t_name] + [f"{t_name}_L{k}" for k in range(1, min_valid_tlag)]
                raw_tlags = raw_tlags.drop(columns=[c for c in drop_tcols if c in raw_tlags.columns])
            self.target_lags = raw_tlags

            if self.raw_features is not None:
                raw_f_sorted = self.raw_features.sort_index()
                if t_name in raw_f_sorted.columns and self.target_lookahead == 0:
                    # Drop exact duplicate target column only if identical to target_s to avoid trivial identity fit
                    if raw_f_sorted[t_name].reindex(target_s.index).equals(target_s):
                        raw_f_sorted = raw_f_sorted.drop(columns=[t_name])
                self.lagged_features_ = add_lags(raw_f_sorted, n_lags=self.n_lags).copy()
                base_fcols = set(raw_f_sorted.columns)
                self._generated_lag_cols_ = [c for c in self.lagged_features_.columns if c not in base_fcols]
                if self.target_lags.shape[1] > 0:
                    feat_df = pd.concat([self.target_lags, self.lagged_features_], axis=1, sort=False).dropna().copy()
                else:
                    feat_df = self.lagged_features_.dropna().copy()
            else:
                self.lagged_features_ = pd.DataFrame(index=target_s.index)
                if self.target_lags.shape[1] == 0:
                    raise ValueError(
                        "Autoregressive Regression with features=None and target_lookahead=0 requires feature_lags >= target_horizon."
                    )
                feat_df = self.target_lags.dropna().copy()
            if feat_df.shape[1] == 0:
                raise ValueError("No valid predictor columns remain after removing non-causal target lags.")
            self.features = feat_df
            shifted_t = _shift_forward_target(target_s, self.target_lookahead)
            fwd_target = shifted_t.rename(f"{t_name}_F{self.target_lookahead}")
            combined = pd.concat([fwd_target, feat_df], axis=1, sort=False).dropna().copy()
            self.data = combined
            self.target_fcst = combined.iloc[:, 0]
            self.predictors = combined.iloc[:, 1:]
            self.features_window = feat_df.copy()
            return self.data

        if isinstance(target_s, np.ndarray) and isinstance(self.raw_features, np.ndarray):
            n = min(target_s.shape[0], self.raw_features.shape[0])
            self.data = np.concatenate([target_s[-n:].reshape(-1, 1), self.raw_features[-n:]], axis=1)
            self.target_fcst = self.data[:, 0]
            self.predictors = self.data[:, 1:]
            self.features = self.data[:, 1:]
            self.features_window = self.features.copy()
            return self.data
        raise TypeError("Target and features must be pandas Series/DataFrame or numpy ndarrays.")

    def _build_estimator(self):
        if self.method == "xgboost":
            if not _HAS_XGBOOST:
                raise ImportError("xgboost is not installed.")
            return XGBRegressor(**self.kwargs)
        if self.method not in self._MODEL_MAP:
            raise ValueError(f"Unsupported regression method '{self.method}'.")
        return self._MODEL_MAP[self.method](**self.kwargs)

    def fit(self):
        """Fits estimator with strict multi-horizon causal OOS purging when oos=True."""
        if self.oos:
            purge = self._effective_purge()
            if isinstance(self.predictors, pd.DataFrame) and isinstance(self.predictors.index, pd.MultiIndex):
                dates = self.predictors.index.get_level_values(0).unique().sort_values()
                if len(dates) <= purge:
                    raise ValueError(f"Insufficient training dates ({len(dates)}) for oos purge={purge}.")
                keep_mask = self.predictors.index.get_level_values(0).isin(dates[:-purge])
                x_fit = self.predictors.loc[keep_mask]
                y_fit = self.target_fcst.loc[keep_mask]
            else:
                n_avail = len(self.predictors)
                if n_avail <= purge:
                    raise ValueError(f"Insufficient training samples ({n_avail}) for oos purge={purge}.")
                x_fit = self.predictors.iloc[:-purge] if isinstance(self.predictors, pd.DataFrame) else self.predictors[:-purge]
                y_fit = self.target_fcst.iloc[:-purge] if isinstance(self.target_fcst, pd.Series) else self.target_fcst[:-purge]
        else:
            x_fit, y_fit = self.predictors, self.target_fcst
        self.model = self._build_estimator().fit(x_fit, y_fit)
        return self.model

    def get_selected_features(self, drop_target: bool = False, drop_feat_lags: bool = False) -> pd.DataFrame:
        self.fit()
        coef = np.asarray(self.model.feature_importances_ if self.method in {"random_forest", "gradient_boosting", "xgboost"} else self.model.coef_, dtype=float).ravel()
        sorted_idxs = np.argsort(np.abs(coef))[::-1]
        nz_coefs = coef[sorted_idxs][coef[sorted_idxs] != 0.0]
        ranked_cols = [list(self.predictors.columns)[i] for i in sorted_idxs]
        self.selected_features = self.predictors[ranked_cols[: len(nz_coefs)]].copy()
        self.feature_importance = pd.DataFrame(nz_coefs, index=ranked_cols[: len(nz_coefs)], columns=["feature_importance"])
        if drop_target and self.target_lags is not None and len(self.target_lags.columns) > 0:
            self.selected_features = self.selected_features.drop(columns=self.target_lags.columns, errors="ignore")
            self.feature_importance = self.feature_importance.drop(index=self.target_lags.columns, errors="ignore")
        if drop_feat_lags and self._generated_lag_cols_:
            lag_cols = list(self._generated_lag_cols_)
            self.selected_features = self.selected_features.drop(columns=lag_cols, errors="ignore")
            self.feature_importance = self.feature_importance.drop(index=lag_cols, errors="ignore")
        return self.selected_features

    def predict(self):
        self.fit()
        x_pred = self.features_window[self.predictors.columns] if (isinstance(self.features_window, pd.DataFrame) and isinstance(self.predictors, pd.DataFrame)) else self.features_window
        preds = self.model.predict(x_pred)
        if isinstance(x_pred, pd.DataFrame):
            t_name = self.target.name if isinstance(self.target, pd.Series) else "target"
            self.yhat_name = f"{t_name}_fcst_t+{self.target_lookahead}" if self.target_lookahead > 0 else f"{t_name}_nowcast"
            self.yhat = pd.DataFrame(preds, index=x_pred.index, columns=[self.yhat_name])
        else:
            self.yhat = preds
        return self.yhat

    def compute_score(self, metric: str = "mse") -> float:
        if self.yhat is None:
            self.predict()
        if isinstance(self.yhat, pd.DataFrame) and isinstance(self.target_fcst, pd.Series):
            data = pd.concat([self.yhat.iloc[:, 0], self.target_fcst], axis=1, sort=False).dropna()
            err = data.iloc[:, 0] - data.iloc[:, 1]
        elif isinstance(self.yhat, pd.DataFrame) and isinstance(self.target_fcst, np.ndarray):
            y_p = self.yhat.iloc[:, 0].to_numpy(dtype=float)
            y_t_all = np.asarray(self.target_fcst, dtype=float).ravel()
            idxs = self.yhat.index.to_numpy(dtype=int)
            valid = (idxs >= 0) & (idxs < len(y_t_all)) & np.isfinite(y_p)
            y_p, y_t = y_p[valid], y_t_all[idxs[valid]]
            err, data = pd.Series(y_p - y_t), pd.DataFrame({"yhat": y_p, "y": y_t})
        else:
            y_p, y_t = np.asarray(self.yhat, dtype=float).ravel(), np.asarray(self.target_fcst, dtype=float).ravel()
            m = min(len(y_p), len(y_t))
            err, data = pd.Series(y_p[-m:] - y_t[-m:]), pd.DataFrame({"yhat": y_p[-m:], "y": y_t[-m:]})
        if metric == "mse": score = float((err ** 2).mean())
        elif metric == "rmse": score = float(np.sqrt((err ** 2).mean()))
        elif metric == "mae": score = float(err.abs().mean())
        elif metric in {"r2", "adj_r2"}:
            y_true = data.iloc[:, 1].to_numpy(dtype=float)
            ss_res = float(np.sum(err.to_numpy(dtype=float) ** 2))
            ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
            r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-16 else np.nan
            if metric == "r2":
                score = r2
            else:
                n, p = len(y_true), int(self.predictors.shape[1])
                score = r2 if (not np.isfinite(r2) or n <= p + 1) else min(1.0, 1.0 - ((1.0 - r2) * (n - 1) / (n - p - 1)))
        elif metric == "chg_accuracy":
            d_sorted = data.sort_index()
            diffs = d_sorted.groupby(level=1).diff().dropna() if isinstance(d_sorted.index, pd.MultiIndex) else d_sorted.diff().dropna()
            sign = np.sign(diffs)
            score = float((sign.iloc[:, 0] == sign.iloc[:, 1]).mean()) if len(sign) > 0 else np.nan
        else:
            raise ValueError(f"Invalid metric '{metric}'.")
        self.score = round(score, 4) if np.isfinite(score) else score
        return self.score

    def expanding_predict(self, min_obs: int) -> pd.DataFrame:
        eff_h = self._effective_purge()
        is_mi = isinstance(self.data, pd.DataFrame) and isinstance(self.data.index, pd.MultiIndex)
        if is_mi:
            feat_dates = self.features.index.get_level_values(0).unique().sort_values()
            n_avail = len(feat_dates) - eff_h
            if min_obs > n_avail or min_obs < 2:
                raise ValueError(f"min_obs must be in [2, {n_avail}].")
            saved = (self.predictors, self.target_fcst, self.features_window, self.oos)
            frames = []
            data_lvl0 = self.data.index.get_level_values(0)
            feat_lvl0 = self.features.index.get_level_values(0)
            pred_cols = self.predictors.columns
            try:
                self.oos = False
                for idx_t in range(min_obs - 1 + eff_h, len(feat_dates)):
                    train_dates = feat_dates[: idx_t - eff_h + 1]
                    pred_date = feat_dates[idx_t]
                    train_sub = self.data.loc[data_lvl0.isin(train_dates)]
                    self.predictors = train_sub.iloc[:, 1:]
                    self.target_fcst = train_sub.iloc[:, 0]
                    self.features_window = self.features.loc[feat_lvl0 == pred_date, pred_cols]
                    frames.append(self.predict())
            finally:
                self.predictors, self.target_fcst, self.features_window, self.oos = saved
            self.yhat = pd.concat(frames, axis=0, sort=False)
            return self.yhat

        if isinstance(self.data, pd.DataFrame) and isinstance(self.features, pd.DataFrame):
            feat_dates = self.features.index
            n_avail = len(feat_dates) - eff_h
            if min_obs > n_avail or min_obs < 2:
                raise ValueError(f"min_obs must be in [2, {n_avail}].")
            saved = (self.predictors, self.target_fcst, self.features_window, self.oos)
            preds, idxs = [], []
            pred_cols = self.predictors.columns
            try:
                self.oos = False
                for idx_t in range(min_obs - 1 + eff_h, len(feat_dates)):
                    train_dates = feat_dates[: idx_t - eff_h + 1]
                    train_sub = self.data.loc[self.data.index.isin(train_dates)]
                    self.predictors = train_sub.iloc[:, 1:]
                    self.target_fcst = train_sub.iloc[:, 0]
                    self.features_window = self.features.iloc[idx_t : idx_t + 1][pred_cols]
                    y_step = self.predict()
                    preds.append(float(y_step.iloc[-1, 0]))
                    idxs.append(y_step.index[-1])
            finally:
                self.predictors, self.target_fcst, self.features_window, self.oos = saved
            self.yhat = pd.DataFrame(preds, index=idxs, columns=[self.yhat_name or "yhat"])
            return self.yhat

        min_req = max(2, eff_h + 1)
        if min_obs > self.data.shape[0] or min_obs < min_req:
            raise ValueError(f"min_obs must be in [{min_req}, {self.data.shape[0]}].")
        saved = (self.predictors, self.target_fcst, self.features_window, self.oos)
        preds, idxs = [], []
        try:
            self.oos = True
            for row in range(min_obs, self.data.shape[0] + 1):
                self.predictors, self.target_fcst, self.features_window = self.data[:row, 1:], self.data[:row, 0], self.data[row - 1 : row, 1:]
                y_step = self.predict()
                preds.append(float(y_step[-1]))
                idxs.append(row - 1)
        finally:
            self.predictors, self.target_fcst, self.features_window, self.oos = saved
        self.yhat = pd.DataFrame(preds, index=idxs, columns=[self.yhat_name or "yhat"])
        return self.yhat

    def rolling_predict(self, window_size: int) -> pd.DataFrame:
        eff_h = self._effective_purge()
        is_mi = isinstance(self.data, pd.DataFrame) and isinstance(self.data.index, pd.MultiIndex)
        if is_mi:
            feat_dates = self.features.index.get_level_values(0).unique().sort_values()
            n_avail = len(feat_dates) - eff_h
            if window_size > n_avail or window_size < 2:
                raise ValueError(f"window_size must be in [2, {n_avail}].")
            saved = (self.predictors, self.target_fcst, self.features_window, self.oos)
            frames = []
            data_lvl0 = self.data.index.get_level_values(0)
            feat_lvl0 = self.features.index.get_level_values(0)
            pred_cols = self.predictors.columns
            try:
                self.oos = False
                for idx_t in range(window_size - 1 + eff_h, len(feat_dates)):
                    train_dates = feat_dates[idx_t - eff_h - window_size + 1 : idx_t - eff_h + 1]
                    pred_date = feat_dates[idx_t]
                    train_sub = self.data.loc[data_lvl0.isin(train_dates)]
                    self.predictors = train_sub.iloc[:, 1:]
                    self.target_fcst = train_sub.iloc[:, 0]
                    self.features_window = self.features.loc[feat_lvl0 == pred_date, pred_cols]
                    frames.append(self.predict())
            finally:
                self.predictors, self.target_fcst, self.features_window, self.oos = saved
            self.yhat = pd.concat(frames, axis=0, sort=False)
            return self.yhat

        if isinstance(self.data, pd.DataFrame) and isinstance(self.features, pd.DataFrame):
            feat_dates = self.features.index
            n_avail = len(feat_dates) - eff_h
            if window_size > n_avail or window_size < 2:
                raise ValueError(f"window_size must be in [2, {n_avail}].")
            saved = (self.predictors, self.target_fcst, self.features_window, self.oos)
            preds, idxs = [], []
            pred_cols = self.predictors.columns
            try:
                self.oos = False
                for idx_t in range(window_size - 1 + eff_h, len(feat_dates)):
                    train_dates = feat_dates[idx_t - eff_h - window_size + 1 : idx_t - eff_h + 1]
                    train_sub = self.data.loc[self.data.index.isin(train_dates)]
                    self.predictors = train_sub.iloc[:, 1:]
                    self.target_fcst = train_sub.iloc[:, 0]
                    self.features_window = self.features.iloc[idx_t : idx_t + 1][pred_cols]
                    y_step = self.predict()
                    preds.append(float(y_step.iloc[-1, 0]))
                    idxs.append(y_step.index[-1])
            finally:
                self.predictors, self.target_fcst, self.features_window, self.oos = saved
            self.yhat = pd.DataFrame(preds, index=idxs, columns=[self.yhat_name or "yhat"])
            return self.yhat

        min_req = max(2, eff_h + 1)
        if window_size > self.data.shape[0] or window_size < min_req:
            raise ValueError(f"window_size must be in [{min_req}, {self.data.shape[0]}].")
        saved = (self.predictors, self.target_fcst, self.features_window, self.oos)
        preds, idxs = [], []
        try:
            self.oos = True
            for row in range(self.data.shape[0] - window_size + 1):
                end = row + window_size
                self.predictors, self.target_fcst, self.features_window = self.data[row:end, 1:], self.data[row:end, 0], self.data[end - 1 : end, 1:]
                y_step = self.predict()
                preds.append(float(y_step[-1]))
                idxs.append(end - 1)
        finally:
            self.predictors, self.target_fcst, self.features_window, self.oos = saved
        self.yhat = pd.DataFrame(preds, index=idxs, columns=[self.yhat_name or "yhat"])
        return self.yhat


class SPCA:
    """Supervised PCA (Bair et al., 2006; Bai & Ng, 2008)."""

    def __init__(
        self,
        target,
        features,
        method: str = "lars",
        oos: bool = False,
        n_feat: int = 30,
        n_components: Optional[int] = None,
        t_lags: int = 6,
        h_lookahead: int = 1,
        target_horizon: int = 1,
        **kwargs: Any,
    ):
        self.target, self.features, self.method, self.oos = target, features, method, oos
        self.n_feat, self.n_components, self.t_lags, self.h_lookahead = n_feat, n_components, t_lags, h_lookahead
        self.target_horizon = int(target_horizon)
        self.features_window = features.copy()
        self.selected_features = self.feature_importance = self.pcs = self.model = self.yhat = self.score = None
        self.index = self.features.index if isinstance(self.features, pd.DataFrame) else None
        self.kwargs = kwargs

    def get_selected_features(self) -> pd.DataFrame:
        lm = Regression(
            self.target,
            self.features_window,
            method=self.method,
            oos=self.oos,
            t_lags=self.t_lags,
            h_lookahead=self.h_lookahead,
            target_horizon=self.target_horizon,
            **self.kwargs,
        )
        lm.predictors = lm.predictors.drop(columns=list(lm._generated_lag_cols_), errors="ignore")
        lm.get_selected_features(drop_target=True)
        sel_cols = list(lm.selected_features.columns[: self.n_feat])
        if isinstance(lm.features_window, pd.DataFrame) and all(c in lm.features_window.columns for c in sel_cols):
            self.selected_features = lm.features_window[sel_cols].copy()
        else:
            self.selected_features = lm.selected_features.iloc[:, : self.n_feat].copy()
        self.feature_importance = lm.feature_importance.iloc[: self.n_feat]
        return self.selected_features

    def get_pcs(self) -> pd.DataFrame:
        self.get_selected_features()
        if self.selected_features is None or self.selected_features.shape[1] == 0:
            raise ValueError("SPCA returned 0 non-zero features.")
        k = min(self.n_components or self.selected_features.shape[1], self.selected_features.shape[1], self.selected_features.shape[0])
        x = self.selected_features.astype(float)
        if self.oos:
            purge = max(1, int(self.h_lookahead), int(self.target_horizon)) + max(0, int(self.h_lookahead))
            if isinstance(x.index, pd.MultiIndex):
                dates = x.index.get_level_values(0).unique().sort_values()
                x_fit = x.loc[x.index.get_level_values(0).isin(dates[:-purge])] if len(dates) > purge + 1 else x
            else:
                x_fit = x.iloc[:-purge] if len(x) > purge + 1 else x
        else:
            x_fit = x
        mu_f = x_fit.mean()
        sd_f = x_fit.std(ddof=1).replace(0.0, 1.0)
        x_fit_std = ((x_fit - mu_f) / sd_f).to_numpy()
        x_all_std = ((x - mu_f) / sd_f).to_numpy()
        k = min(k, x_fit_std.shape[0], x_fit_std.shape[1])
        pca = PCA(n_components=k).fit(x_fit_std)
        self.pcs = pd.DataFrame(pca.transform(x_all_std), index=x.index, columns=[f"PC{i + 1}" for i in range(k)])
        return self.pcs

    def predict(self, method: str = "ridge", **kwargs) -> pd.DataFrame:
        self.pcs = self.get_pcs()
        self.model = Regression(
            self.target,
            self.pcs,
            method=method,
            oos=self.oos,
            t_lags=self.t_lags,
            h_lookahead=self.h_lookahead,
            target_horizon=self.target_horizon,
            **kwargs,
        )
        self.yhat = self.model.predict()
        return self.yhat

    def compute_score(self, metric: str = "mse") -> float:
        if self.yhat is None:
            self.predict()
        self.score = self.model.compute_score(metric=metric)
        return self.score


class Classification(SupervisedLearning):
    _CLF_MAP: Dict[str, Any] = {
        "logistic": LogisticRegression, "ridge": RidgeClassifier,
        "random_forest": RandomForestClassifier, "gradient_boosting": GradientBoostingClassifier,
    }

    def __init__(
        self,
        target,
        features,
        method: str = "logistic",
        target_lookahead: int = 0,
        feature_lags: int = 0,
        oos: bool = False,
        target_horizon: int = 1,
        **kwargs: Any,
    ):
        super().__init__(target, features, method, target_lookahead, feature_lags, oos, target_horizon=target_horizon)
        self.raw_target, self.raw_features, self.kwargs = target, features, kwargs
        self.predictors = self.target_cls = self.features_window = self.model = self.yhat = self.yprob = self.score = None
        self.data = self.preprocess_data()
        self.index = self.predictors.index if isinstance(self.predictors, pd.DataFrame) else None

    def preprocess_data(self):
        target_s = self.raw_target.iloc[:, 0] if isinstance(self.raw_target, pd.DataFrame) else self.raw_target
        if isinstance(target_s, pd.Series) and isinstance(self.raw_features, pd.DataFrame):
            target_s = target_s.sort_index()
            raw_f_sorted = self.raw_features.sort_index()
            feat_df = add_lags(raw_f_sorted, n_lags=self.n_lags) if self.n_lags > 0 else raw_f_sorted.copy()
            shifted_y = _shift_forward_target(target_s, self.target_lookahead)
            y_shifted = shifted_y.rename(target_s.name or "label")
            combined = pd.concat([y_shifted, feat_df], axis=1, sort=False).dropna().copy()
            self.data, self.target_cls, self.predictors, self.features_window = combined, combined.iloc[:, 0], combined.iloc[:, 1:], feat_df.dropna().copy()
            return self.data
        if isinstance(target_s, np.ndarray) and isinstance(self.raw_features, np.ndarray):
            n = min(target_s.shape[0], self.raw_features.shape[0])
            self.target_cls, self.predictors = target_s[-n:], self.raw_features[-n:]
            self.features_window = self.predictors.copy()
            self.data = np.column_stack([self.target_cls, self.predictors])
            return self.data
        raise TypeError("Target and features must be pandas Series/DataFrame or numpy ndarrays.")

    def _build_classifier(self):
        if self.method == "xgboost":
            if not _HAS_XGBOOST:
                raise ImportError("xgboost is not installed.")
            return XGBClassifier(**self.kwargs)
        if self.method not in self._CLF_MAP:
            raise ValueError(f"Unsupported classification method '{self.method}'.")
        return self._CLF_MAP[self.method](**self.kwargs)

    def fit(self):
        if self.oos:
            purge = self._effective_purge()
            if isinstance(self.predictors, pd.DataFrame) and isinstance(self.predictors.index, pd.MultiIndex):
                dates = self.predictors.index.get_level_values(0).unique().sort_values()
                if len(dates) <= purge:
                    raise ValueError(f"Insufficient training dates ({len(dates)}) for oos purge={purge}.")
                keep_mask = self.predictors.index.get_level_values(0).isin(dates[:-purge])
                x_fit = self.predictors.loc[keep_mask]
                y_fit = self.target_cls.loc[keep_mask]
            else:
                if len(self.predictors) <= purge:
                    raise ValueError(f"Insufficient training samples ({len(self.predictors)}) for oos purge={purge}.")
                x_fit = self.predictors.iloc[:-purge] if isinstance(self.predictors, pd.DataFrame) else self.predictors[:-purge]
                y_fit = self.target_cls.iloc[:-purge] if isinstance(self.target_cls, pd.Series) else self.target_cls[:-purge]
        else:
            x_fit, y_fit = self.predictors, self.target_cls
        self.model = self._build_classifier().fit(x_fit, y_fit)
        return self.model

    def predict(self, X=None):
        if self.model is None:
            self.fit()
        x_in = self.features_window if X is None else X
        preds = self.model.predict(x_in)
        self.yhat = pd.Series(preds, index=x_in.index, name="pred_label") if isinstance(x_in, pd.DataFrame) else preds
        return self.yhat

    def predict_proba(self, X=None):
        if self.model is None:
            self.fit()
        x_in = self.features_window if X is None else X
        probs = self.model.predict_proba(x_in)
        self.yprob = pd.DataFrame(probs, index=x_in.index, columns=[f"prob_{c}" for c in self.model.classes_]) if isinstance(x_in, pd.DataFrame) else probs
        return self.yprob

    def compute_score(self, metric: str = "accuracy") -> float:
        if self.yhat is None:
            self.predict()
        if isinstance(self.yhat, pd.Series) and isinstance(self.target_cls, pd.Series):
            aligned = pd.concat([self.target_cls.rename("y"), self.yhat.rename("yhat")], axis=1, sort=False).dropna()
            y_true, y_pred = aligned["y"], aligned["yhat"]
        else:
            y_true, y_pred = self.target_cls, self.yhat
        if metric == "accuracy": s = float(accuracy_score(y_true, y_pred))
        elif metric == "f1_macro": s = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        elif metric == "roc_auc":
            if hasattr(self.model, "predict_proba"):
                p_arr = np.asarray(self.model.predict_proba(self.predictors))
                s = float(roc_auc_score(self.target_cls, p_arr[:, 1])) if p_arr.shape[1] == 2 else float(roc_auc_score(self.target_cls, p_arr, multi_class="ovr"))
            elif hasattr(self.model, "decision_function"):
                scores = np.asarray(self.model.decision_function(self.predictors), dtype=float)
                if scores.ndim == 1:
                    s = float(roc_auc_score(self.target_cls, scores))
                else:
                    shifted = scores - np.max(scores, axis=1, keepdims=True)
                    exp_s = np.exp(shifted)
                    probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
                    s = float(roc_auc_score(self.target_cls, probs, multi_class="ovr"))
            else:
                raise AttributeError(f"Classifier '{self.method}' exposes neither predict_proba nor decision_function.")
        elif metric == "log_loss":
            s = float(log_loss(self.target_cls, np.asarray(self.model.predict_proba(self.predictors)), labels=self.model.classes_))
        else:
            raise ValueError(f"Invalid metric '{metric}'.")
        self.score = round(s, 4)
        return self.score


class Forecast(SupervisedLearning):
    def __init__(
        self,
        target,
        features,
        method: str = "ridge",
        target_lookahead: int = 1,
        feature_lags: int = 4,
        window_type: str = "rolling",
        window_size: int = 60,
        target_horizon: int = 1,
        **kwargs: Any,
    ):
        if window_type not in {"fixed", "rolling", "expanding"}:
            raise ValueError("window_type must be 'fixed', 'rolling', or 'expanding'.")
        super().__init__(target, features, method, target_lookahead, feature_lags, oos=True, target_horizon=target_horizon)
        self.window_type, self.window_size, self.kwargs = window_type, int(window_size), kwargs
        self._reg = Regression(
            target,
            features,
            method=method,
            target_lookahead=target_lookahead,
            feature_lags=feature_lags,
            oos=True,
            target_horizon=target_horizon,
            **kwargs,
        )
        self.yhat = self.score = None

    def preprocess_data(self): return self._reg.preprocess_data()
    def fit(self): return self._reg.fit()

    def predict(self) -> pd.DataFrame:
        if self.window_type == "rolling": self.yhat = self._reg.rolling_predict(window_size=self.window_size)
        elif self.window_type == "expanding": self.yhat = self._reg.expanding_predict(min_obs=self.window_size)
        else: self.yhat = self._reg.predict()
        return self.yhat

    def compute_score(self, metric: str = "rmse") -> float:
        if self.yhat is None:
            self.predict()
        aligned = pd.concat([self.yhat.iloc[:, 0], self._reg.data.iloc[:, 0]], axis=1, sort=False).dropna()
        err = aligned.iloc[:, 0] - aligned.iloc[:, 1]
        if metric == "mse": s = float((err ** 2).mean())
        elif metric == "rmse": s = float(np.sqrt((err ** 2).mean()))
        elif metric == "mae": s = float(err.abs().mean())
        elif metric == "chg_accuracy":
            sign = np.sign(aligned)
            s = float((sign.iloc[:, 0] == sign.iloc[:, 1]).mean()) if len(sign) > 0 else np.nan
        else:
            raise ValueError(f"Invalid metric '{metric}'.")
        self.score = round(s, 4) if np.isfinite(s) else s
        return self.score
