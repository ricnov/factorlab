"""
Random Fourier Features (RFF) High-Complexity Ridge Return Predictor:
    src/factorlab/learning/rff.py

References:
    - Rahimi, A., & Recht, B. (2007). "Random Features for Large-Scale Kernel Machines."
      Advances in Neural Information Processing Systems (NeurIPS), 20.
    - Kelly, B. T., Malamud, S., & Zhou, K. (2024). "The Virtue of Complexity in Return
      Prediction." Journal of Finance, 79(1), 459-503.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd

from factorlab.core.base_transform import BaseTransform


class RandomFourierFeaturesRidge(BaseTransform):
    """
    Kelly, Malamud & Zhou (2024, *Journal of Finance*) Random Fourier Features Ridge Predictor:
        Phi(x) = (1 / sqrt(M)) * [cos(W * x), sin(W * x)] in R^{2M},  W_{m,j} ~ N(0, gamma_m^2)

    Uses exact primal (`P <= N_obs`) and Woodbury dual (`P > N_obs`) Ridge linear algebra:
        beta_hat = (Phi' Phi + (shrinkage * N_obs) I_P)^{-1} Phi' y_c
                 = Phi' (Phi Phi' + (shrinkage * N_obs) I_{N_obs})^{-1} y_c
    enabling fast, numerically stable estimation even in deep overparameterized `P / T >> 1`
    ("virtue of complexity") regimes, with strictly causal `horizon`-purged `rolling_predict`.
    """

    def __init__(
        self,
        feature_cols: Optional[List[str]] = None,
        target_col: str = "fwd_ret",
        output_col: str = "rff_pred",
        n_random_features: int = 256,
        gamma: Union[float, Sequence[float]] = (0.5, 1.0, 2.0),
        shrinkage: float = 1.0,
        fit_intercept: bool = True,
        standardize: bool = True,
        horizon: int = 1,
        random_state: int = 42,
    ):
        if int(n_random_features) < 2:
            raise ValueError(f"n_random_features must be >= 2, got {n_random_features}.")
        if float(shrinkage) <= 0.0 or not np.isfinite(float(shrinkage)):
            raise ValueError(f"shrinkage must be finite and > 0, got {shrinkage}.")
        if int(horizon) < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}.")

        if isinstance(gamma, (int, float)):
            gammas = (float(gamma),)
        else:
            gammas = tuple(float(g) for g in gamma)
        if not gammas or any(g <= 0.0 or not np.isfinite(g) for g in gammas):
            raise ValueError(f"gamma bandwidth(s) must be positive finite floats, got {gamma!r}.")

        super().__init__(
            name="RandomFourierFeaturesRidge",
            description="Kelly-Malamud-Zhou (2024, JF) Random Fourier Features high-complexity Ridge model.",
        )
        self.feature_cols = list(feature_cols) if feature_cols is not None else None
        self.target_col = target_col
        self.output_col = output_col
        # Ensure even P = 2 * M trigonometric pairs
        self.n_pairs = max(1, (int(n_random_features) + 1) // 2)
        self.n_random_features = 2 * self.n_pairs
        self.gammas = gammas
        self.shrinkage = float(shrinkage)
        self.fit_intercept = bool(fit_intercept)
        self.standardize = bool(standardize)
        self.horizon = int(horizon)
        self.random_state = int(random_state)

        self.weights_omega_: Optional[np.ndarray] = None
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.x_mean_: Optional[np.ndarray] = None
        self.x_std_: Optional[np.ndarray] = None
        self.complexity_ratio_: Optional[float] = None

    def _infer_feature_cols(self, df: pd.DataFrame) -> List[str]:
        if self.feature_cols is not None:
            missing = [c for c in self.feature_cols if c not in df.columns]
            if missing:
                raise ValueError(f"RandomFourierFeaturesRidge missing feature_cols: {missing}")
            return list(self.feature_cols)
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cols = [c for c in num_cols if c not in {self.target_col, self.output_col}]
        if not cols:
            raise ValueError("RandomFourierFeaturesRidge could not infer numeric feature_cols.")
        return cols

    def _sample_omega(self, d_in: int) -> np.ndarray:
        rng = np.random.default_rng(self.random_state)
        m = self.n_pairs
        n_g = len(self.gammas)
        counts = [m // n_g + (1 if i < (m % n_g) else 0) for i in range(n_g)]
        blocks = [rng.standard_normal((d_in, cnt)) * self.gammas[i] for i, cnt in enumerate(counts) if cnt > 0]
        return np.hstack(blocks)  # (d_in x M)

    def _rff_map(self, x_std: np.ndarray) -> np.ndarray:
        proj = x_std @ self.weights_omega_  # (N_obs x M)
        scale = 1.0 / np.sqrt(float(self.n_pairs))
        return scale * np.hstack([np.cos(proj), np.sin(proj)])  # (N_obs x 2M)

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "RandomFourierFeaturesRidge":
        if not isinstance(X, pd.DataFrame) or X.empty:
            raise ValueError("RandomFourierFeaturesRidge.fit requires a non-empty DataFrame.")
        if X.index.has_duplicates:
            raise ValueError("Duplicate index labels are not supported in RandomFourierFeaturesRidge.")

        feat_cols = self._infer_feature_cols(X)
        if y is not None:
            y_s = y.reindex(X.index).astype(float)
        else:
            if self.target_col not in X.columns:
                raise ValueError(f"target_col {self.target_col!r} not found in DataFrame.")
            y_s = X[self.target_col].astype(float)

        x_df = X[feat_cols].astype(float).replace([np.inf, -np.inf], np.nan)
        y_clean = y_s.replace([np.inf, -np.inf], np.nan)
        valid = y_clean.notna() & x_df.notna().all(axis=1)
        n_obs = int(valid.sum())
        if n_obs < 3:
            raise ValueError(f"RandomFourierFeaturesRidge requires >= 3 complete rows, got {n_obs}.")

        x_arr = x_df.loc[valid].to_numpy(dtype=float)
        y_arr = y_clean.loc[valid].to_numpy(dtype=float)

        if self.standardize:
            mu_x = np.mean(x_arr, axis=0)
            sd_x = np.std(x_arr, axis=0, ddof=1)
            sd_x = np.where(sd_x > 1e-12, sd_x, 1.0)
        else:
            mu_x = np.zeros(x_arr.shape[1], dtype=float)
            sd_x = np.ones(x_arr.shape[1], dtype=float)

        x_norm = (x_arr - mu_x[None, :]) / sd_x[None, :]
        self.feature_cols = feat_cols
        self.x_mean_ = mu_x
        self.x_std_ = sd_x
        self.weights_omega_ = self._sample_omega(x_norm.shape[1])

        phi = self._rff_map(x_norm)
        p_dim = phi.shape[1]
        self.complexity_ratio_ = float(p_dim) / float(n_obs)

        if self.fit_intercept:
            self.intercept_ = float(np.mean(y_arr))
            yc = y_arr - self.intercept_
        else:
            self.intercept_ = 0.0
            yc = y_arr

        reg = self.shrinkage * float(n_obs)
        if p_dim <= n_obs:
            # Primal solve O(P^3)
            gram_p = (phi.T @ phi) + reg * np.eye(p_dim, dtype=float)
            self.coef_ = np.linalg.solve(0.5 * (gram_p + gram_p.T), phi.T @ yc)
        else:
            # Woodbury dual solve O(N_obs^3) — exact to machine precision for P >> N_obs!
            gram_n = (phi @ phi.T) + reg * np.eye(n_obs, dtype=float)
            alpha_dual = np.linalg.solve(0.5 * (gram_n + gram_n.T), yc)
            self.coef_ = phi.T @ alpha_dual

        self._is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if not self._is_fitted or self.coef_ is None:
            raise RuntimeError("RandomFourierFeaturesRidge must be fitted before calling predict().")
        if X.index.has_duplicates:
            raise ValueError("Duplicate index labels are not supported in RandomFourierFeaturesRidge.")
        x_df = X[self.feature_cols].astype(float).replace([np.inf, -np.inf], np.nan)
        valid = x_df.notna().all(axis=1)
        out = pd.Series(np.nan, index=X.index, name=self.output_col, dtype=float)
        if valid.any():
            x_norm = (x_df.loc[valid].to_numpy(dtype=float) - self.x_mean_[None, :]) / self.x_std_[None, :]
            phi = self._rff_map(x_norm)
            out.loc[valid] = self.intercept_ + (phi @ self.coef_)
        return out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("RandomFourierFeaturesRidge must be fitted before calling transform().")
        if X.index.has_duplicates:
            raise ValueError("Duplicate index labels are not supported in RandomFourierFeaturesRidge.")
        out = X.copy(deep=True)
        out[self.output_col] = self.predict(out)
        return out

    def rolling_predict(
        self,
        X: pd.DataFrame,
        window_size: int = 252,
        min_obs: int = 63,
        refit_step: int = 21,
        expanding: bool = False,
    ) -> pd.Series:
        """
        Strictly causal `horizon`-purged walk-forward RFF Ridge predictions on both
        `(date, ticker)` MultiIndex panels and single-asset `DatetimeIndex` DataFrames.
        """
        if not isinstance(X, pd.DataFrame) or X.empty:
            raise ValueError("X must be a non-empty DataFrame.")
        if X.index.has_duplicates:
            raise ValueError("Duplicate index labels are not supported in RandomFourierFeaturesRidge.")
        if int(refit_step) < 1:
            raise ValueError("refit_step must be >= 1.")

        df_s = X.sort_index()
        feat_cols = self._infer_feature_cols(df_s)
        if self.target_col not in df_s.columns:
            raise ValueError(f"target_col {self.target_col!r} required in X for rolling_predict.")

        is_mi = isinstance(df_s.index, pd.MultiIndex)
        lvl0 = df_s.index.get_level_values(0) if is_mi else df_s.index
        u_dates = lvl0.unique().sort_values()
        n_dates = len(u_dates)
        # Positional row boundaries [date_starts[i] : date_ends[i]] for sorted level-0 index
        lvl0_arr = lvl0.to_numpy()
        u_arr = u_dates.to_numpy()
        date_starts = np.searchsorted(lvl0_arr, u_arr, side="left")
        date_ends = np.searchsorted(lvl0_arr, u_arr, side="right")

        # Precompute valid non-NaN observation dates so leading NaN warmup periods do not satisfy min_obs
        x_full = df_s[feat_cols].to_numpy(dtype=float, copy=True)
        x_full[~np.isfinite(x_full)] = np.nan
        y_full = df_s[self.target_col].to_numpy(dtype=float, copy=True)
        y_full[~np.isfinite(y_full)] = np.nan
        x_row_ok = ~np.isnan(x_full).any(axis=1)
        row_valid = x_row_ok & ~np.isnan(y_full)
        date_has_valid = np.array(
            [bool(row_valid[date_starts[i] : date_ends[i]].any()) for i in range(n_dates)],
            dtype=bool,
        )

        pred_vals = np.full(len(df_s), np.nan, dtype=float)
        curr_model: Optional[RandomFourierFeaturesRidge] = None
        steps_since_fit = int(refit_step)
        h = self.horizon
        w = int(window_size)
        m_dates = max(int(min_obs), 3)

        for i in range(n_dates):
            max_train_i = i - h
            if max_train_i < 0:
                continue
            lo_i = 0 if expanding else max(0, max_train_i - w + 1)
            if int(np.sum(date_has_valid[lo_i : max_train_i + 1])) < m_dates:
                continue

            if curr_model is None or steps_since_fit >= int(refit_step):
                tr_slice = df_s.iloc[date_starts[lo_i] : date_ends[max_train_i]]
                model = RandomFourierFeaturesRidge(
                    feature_cols=feat_cols,
                    target_col=self.target_col,
                    output_col=self.output_col,
                    n_random_features=self.n_random_features,
                    gamma=self.gammas,
                    shrinkage=self.shrinkage,
                    fit_intercept=self.fit_intercept,
                    standardize=self.standardize,
                    horizon=self.horizon,
                    random_state=self.random_state,
                )
                try:
                    model.fit(tr_slice)
                    curr_model = model
                    steps_since_fit = 0
                except ValueError:
                    if curr_model is None:
                        continue

            s_pos, e_pos = date_starts[i], date_ends[i]
            ok_i = x_row_ok[s_pos:e_pos]
            if ok_i.any():
                x_norm = (x_full[s_pos:e_pos][ok_i] - curr_model.x_mean_[None, :]) / curr_model.x_std_[None, :]
                phi = curr_model._rff_map(x_norm)
                sub_pred = np.full(e_pos - s_pos, np.nan, dtype=float)
                sub_pred[ok_i] = curr_model.intercept_ + (phi @ curr_model.coef_)
                pred_vals[s_pos:e_pos] = sub_pred
            steps_since_fit += 1

        return pd.Series(pred_vals, index=df_s.index, name=self.output_col, dtype=float).reindex(X.index)
