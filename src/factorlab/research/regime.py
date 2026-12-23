"""
Statistical Jump Model (SJM) for Persistent & Causal Market Regime Identification:
    src/factorlab/research/regime.py

References:
    - Bemporad, A., Breschi, V., Piga, D., & Boyd, S. P. (2018). "Fitting jump models."
      Automatica, 96, 11-21.
    - Nystrup, P., Kolm, P. N., & Lindstrom, E. (2020). "Learning hidden Markov models with
      persistent states by penalizing jumps." Expert Systems with Applications, 150, 113307.
    - Shu, Y., Yu, C., & Mulvey, J. M. (2024). "Downside Risk Reduction Using Regime-Switching
      Signals: A Statistical Jump Model Approach." Journal of Asset Management / arXiv:2402.05272.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from factorlab.core.base_transform import BaseTransform


def _viterbi_jump_dp(loss_matrix: np.ndarray, jump_penalty: float) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Exact O(T * K) dynamic-programming Viterbi solver for uniform jump penalty `lambda >= 0`:
        min_{s_0..s_{T-1}} sum_{t=0}^{T-1} L_{t, s_t} + lambda * sum_{t=1}^{T-1} I(s_t != s_{t-1})

    Returns
    -------
    states : np.ndarray of shape (T,), dtype int64 (offline two-way smoothed Viterbi path)
    v_table : np.ndarray of shape (T, K) (strictly causal forward optimal cumulative cost at each t, k)
    total_cost : float
    """
    t_obs, k_states = loss_matrix.shape
    lam = float(jump_penalty)
    v_table = np.empty((t_obs, k_states), dtype=float)
    backptr = np.empty((t_obs, k_states), dtype=np.int64)

    v_table[0, :] = loss_matrix[0, :]
    backptr[0, :] = 0

    ks = np.arange(k_states, dtype=np.int64)
    for t in range(1, t_obs):
        prev_v = v_table[t - 1, :]
        best_prev_k = int(np.argmin(prev_v))
        jump_cost = float(prev_v[best_prev_k]) + lam
        # Staying in state k costs prev_v[k]; jumping from best_prev_k costs prev_v[best_prev_k] + lam
        use_jump = jump_cost < prev_v
        v_table[t, :] = loss_matrix[t, :] + np.where(use_jump, jump_cost, prev_v)
        backptr[t, :] = np.where(use_jump, best_prev_k, ks)

    states = np.empty(t_obs, dtype=np.int64)
    states[t_obs - 1] = int(np.argmin(v_table[t_obs - 1, :]))
    total_cost = float(v_table[t_obs - 1, states[t_obs - 1]])
    for t in range(t_obs - 2, -1, -1):
        states[t] = backptr[t + 1, states[t + 1]]
    return states, v_table, total_cost


class StatisticalJumpModel(BaseTransform):
    """
    Jump-penalized temporal clustering regime estimator with deterministic state ordering
    (`0 = Bull / Low-Risk`, `K - 1 = Bear / High-Risk`) and strictly causal forward Viterbi filtering.

    By default (`causal_filter=True`), `transform(X)` emits strictly causal forward-filtered terminal
    states `argmin_k V_{t, k}` (`0.00e+00` look-ahead sensitivity to `tau > t`), alongside `bull_prob`
    and `regime_exposure`. Offline full-sample two-way Viterbi smoothing is available via `smooth(X)`
    (or `causal_filter=False`).
    """

    _RISK_TOKENS = {"vol", "volatility", "downside", "dd", "drawdown", "turb", "turbulence", "cvar", "cdar", "var"}
    _RET_TOKENS = {"ret", "return", "returns", "sortino", "sharpe", "calmar"}

    def __init__(
        self,
        n_states: int = 2,
        jump_penalty: float = 25.0,
        max_iter: int = 30,
        n_init: int = 5,
        standardize: bool = True,
        vol_col_idx: Optional[int] = None,
        ret_col_idx: int = 0,
        ret_col: Optional[str] = None,
        feature_cols: Optional[List[str]] = None,
        causal_filter: bool = True,
        append_columns: Optional[bool] = None,
        random_state: int = 42,
    ):
        if int(n_states) < 2:
            raise ValueError(f"n_states must be >= 2, got {n_states}.")
        if float(jump_penalty) < 0.0 or not np.isfinite(float(jump_penalty)):
            raise ValueError(f"jump_penalty must be finite and >= 0, got {jump_penalty}.")
        if int(max_iter) < 1 or int(n_init) < 1:
            raise ValueError("max_iter and n_init must be >= 1.")

        super().__init__(
            name="StatisticalJumpModel",
            description="Shu-Yu-Mulvey (2024) & Nystrup et al. (2020) jump-penalized regime model.",
        )
        self.n_states = int(n_states)
        self.jump_penalty = float(jump_penalty)
        self.max_iter = int(max_iter)
        self.n_init = int(n_init)
        self.standardize = bool(standardize)
        self.vol_col_idx = vol_col_idx
        self.ret_col_idx = int(ret_col_idx)
        self.ret_col = ret_col
        self.feature_cols = list(feature_cols) if feature_cols is not None else None
        self.causal_filter = bool(causal_filter)
        self.append_columns = append_columns
        self.random_state = int(random_state)

        self.centroids_: Optional[np.ndarray] = None
        self.feature_mean_: Optional[np.ndarray] = None
        self.feature_std_: Optional[np.ndarray] = None
        self.states_: Optional[pd.Series] = None
        self.objective_: Optional[float] = None
        self.feature_names_: Optional[list] = None
        self._fitted_from_returns: bool = False

    @staticmethod
    def _check_unique_index(X: Union[pd.Series, pd.DataFrame]) -> None:
        if not isinstance(X, (pd.Series, pd.DataFrame)):
            raise TypeError("X must be a pandas Series or DataFrame.")
        if X.index.has_duplicates:
            raise ValueError("Duplicate index labels are not supported in StatisticalJumpModel.")

    @staticmethod
    def build_return_risk_features(returns: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """
        Builds Shu, Yu & Mulvey (2024) strictly causal multi-horizon return & downside-risk features
        from a 1-D market/asset return series.
        """
        s = returns.iloc[:, 0].astype(float) if isinstance(returns, pd.DataFrame) else returns.astype(float)
        if s.index.has_duplicates:
            raise ValueError("Duplicate timestamps are not supported in build_return_risk_features.")
        s = s.sort_index().replace([np.inf, -np.inf], np.nan)
        down_sq = np.minimum(s, 0.0) ** 2

        ewm_ret_10 = s.ewm(span=10, min_periods=5).mean()
        ewm_ret_21 = s.ewm(span=21, min_periods=10).mean()
        ewm_ret_63 = s.ewm(span=63, min_periods=21).mean()
        dd_21 = np.sqrt(down_sq.ewm(span=21, min_periods=10).mean())
        vol_21 = s.rolling(21, min_periods=10).std()
        vol_63 = s.rolling(63, min_periods=21).std()
        sortino_21 = (ewm_ret_21 / dd_21.where(dd_21 > 1e-8, np.nan)).fillna(0.0).clip(-5.0, 5.0)

        return pd.DataFrame(
            {
                "ewm_ret_10": ewm_ret_10,
                "ewm_ret_21": ewm_ret_21,
                "ewm_ret_63": ewm_ret_63,
                "sortino_21": sortino_21,
                "downside_dev_21": dd_21,
                "vol_21": vol_21,
                "vol_63": vol_63,
            },
            index=s.index,
        )

    def _prepare_matrix(self, X: Union[pd.Series, pd.DataFrame], auto_features: bool = True) -> Tuple[pd.DataFrame, bool]:
        """Extracts date-indexed `(T x F)` feature matrix and flag indicating whether features were built from returns."""
        self._check_unique_index(X)
        if isinstance(X, pd.Series):
            return self.build_return_risk_features(X), True

        if isinstance(X.index, pd.MultiIndex):
            if self.feature_cols is not None:
                df_f = X[self.feature_cols].astype(float).replace([np.inf, -np.inf], np.nan)
                return df_f.groupby(level=0).mean().sort_index(), False
            if self.feature_names_ is not None and not self._fitted_from_returns and set(self.feature_names_).issubset(X.columns):
                df_f = X[self.feature_names_].astype(float).replace([np.inf, -np.inf], np.nan)
                return df_f.groupby(level=0).mean().sort_index(), False
            r_col = self.ret_col or (
                "mkt_ret"
                if "mkt_ret" in X.columns
                else ("ret" if "ret" in X.columns else (X.columns[0] if X.shape[1] == 1 else None))
            )
            if r_col is None or r_col not in X.columns:
                raise ValueError(
                    "MultiIndex input to StatisticalJumpModel requires `ret_col` (or `'ret'`/`'mkt_ret'`) or `feature_cols`."
                )
            mkt_r = X[r_col].astype(float).replace([np.inf, -np.inf], np.nan).groupby(level=0).mean().sort_index()
            return self.build_return_risk_features(mkt_r), True

        if self.feature_cols is not None:
            return X[self.feature_cols].sort_index().astype(float).replace([np.inf, -np.inf], np.nan), False
        if self.ret_col is not None:
            if self.ret_col not in X.columns:
                raise ValueError(f"ret_col {self.ret_col!r} not found in DataFrame.")
            return self.build_return_risk_features(X[self.ret_col]), True
        if X.shape[1] == 1 and auto_features:
            return self.build_return_risk_features(X.iloc[:, 0]), True
        if self.feature_names_ is not None and not self._fitted_from_returns and set(self.feature_names_).issubset(X.columns):
            return X[self.feature_names_].sort_index().astype(float).replace([np.inf, -np.inf], np.nan), False
        if auto_features and ("mkt_ret" in X.columns or ("ret" in X.columns and "close" in X.columns)):
            rc = "mkt_ret" if "mkt_ret" in X.columns else "ret"
            return self.build_return_risk_features(X[rc]), True
        return X.sort_index().astype(float).replace([np.inf, -np.inf], np.nan), False

    def _should_append_to_input(self, X: Union[pd.Series, pd.DataFrame]) -> bool:
        if self.append_columns is not None:
            return bool(self.append_columns) and isinstance(X, pd.DataFrame)
        if not isinstance(X, pd.DataFrame):
            return False
        if isinstance(X.index, pd.MultiIndex):
            return True
        if self.ret_col is not None or self.feature_cols is not None:
            return True
        return "close" in X.columns and ("ret" in X.columns or "mkt_ret" in X.columns)

    @staticmethod
    def _map_date_output_to_input(
        date_out: pd.DataFrame,
        X: Union[pd.Series, pd.DataFrame],
        append: bool,
    ) -> pd.DataFrame:
        if isinstance(X.index, pd.MultiIndex):
            lvl0 = X.index.get_level_values(0)
            mapped = date_out.reindex(lvl0)
            mapped.index = X.index
        else:
            mapped = date_out.reindex(X.index)

        if append and isinstance(X, pd.DataFrame):
            res = X.copy(deep=True)
            for col in mapped.columns:
                res[col] = mapped[col].to_numpy(dtype=float)
            return res
        return mapped

    def _standardize_fit(self, arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.standardize:
            mu = np.zeros(arr.shape[1], dtype=float)
            sd = np.ones(arr.shape[1], dtype=float)
            return arr.copy(), mu, sd
        mu = np.mean(arr, axis=0)
        sd = np.std(arr, axis=0, ddof=1)
        sd_safe = np.where(sd > 1e-12, sd, 1.0)
        return (arr - mu[None, :]) / sd_safe[None, :], mu, sd_safe

    @classmethod
    def _tokenize_name(cls, name: object) -> set:
        return {tok for tok in re.split(r"[^a-z0-9]+", str(name).lower()) if tok}

    def _order_centroids(self, centroids: np.ndarray, f_names: list) -> np.ndarray:
        """Orders states deterministically from 0 (Bull / Low-Risk) to K-1 (Bear / High-Risk)."""
        n_f = centroids.shape[1]
        if self.vol_col_idx is not None and 0 <= self.vol_col_idx < n_f:
            score = centroids[:, self.vol_col_idx]
        else:
            vol_cols = [i for i, nm in enumerate(f_names) if bool(self._tokenize_name(nm) & self._RISK_TOKENS)]
            ret_cols = [i for i, nm in enumerate(f_names) if bool(self._tokenize_name(nm) & self._RET_TOKENS)]
            if vol_cols and ret_cols:
                score = np.mean(centroids[:, vol_cols], axis=1) - np.mean(centroids[:, ret_cols], axis=1)
            elif vol_cols:
                score = np.mean(centroids[:, vol_cols], axis=1)
            else:
                r_idx = min(max(self.ret_col_idx, 0), n_f - 1)
                score = -centroids[:, r_idx]
        perm = np.argsort(score)
        return centroids[perm, :]

    def _fit_array(self, z_arr: np.ndarray, f_names: list, seed: int) -> Tuple[np.ndarray, np.ndarray, float]:
        t_obs, n_f = z_arr.shape
        k = self.n_states
        rng = np.random.default_rng(seed)

        best_obj = np.inf
        best_centroids = None

        for init_i in range(self.n_init):
            # k-means++ style dispersed initialization (with deterministic quantile seed on init 0)
            if init_i == 0:
                proj = z_arr[:, -1] - z_arr[:, 0] if n_f >= 2 else -z_arr[:, 0]
                qs = np.linspace(0.15, 0.85, k)
                q_vals = np.quantile(proj, qs)
                centroids = np.vstack([z_arr[int(np.argmin(np.abs(proj - qv)))] for qv in q_vals])
            else:
                centroids = np.empty((k, n_f), dtype=float)
                centroids[0] = z_arr[int(rng.integers(0, t_obs))]
                for c_idx in range(1, k):
                    d2 = np.min(np.sum((z_arr[:, None, :] - centroids[None, :c_idx, :]) ** 2, axis=2), axis=1)
                    d2_sum = float(np.sum(d2))
                    if d2_sum > 1e-18:
                        probs = d2 / d2_sum
                        centroids[c_idx] = z_arr[int(rng.choice(t_obs, p=probs))]
                    else:
                        centroids[c_idx] = z_arr[int(rng.integers(0, t_obs))]

            prev_states = None
            for _ in range(self.max_iter):
                loss_mat = 0.5 * np.sum((z_arr[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
                states, _, _ = _viterbi_jump_dp(loss_mat, self.jump_penalty)
                if prev_states is not None and np.array_equal(states, prev_states):
                    break
                prev_states = states

                new_c = np.empty_like(centroids)
                point_loss = loss_mat[np.arange(t_obs), states]
                for s_id in range(k):
                    m = states == s_id
                    if np.any(m):
                        new_c[s_id] = np.mean(z_arr[m], axis=0)
                    else:
                        worst_idx = int(np.argmax(point_loss))
                        new_c[s_id] = z_arr[worst_idx]
                        point_loss[worst_idx] = -1.0
                centroids = new_c

            loss_mat = 0.5 * np.sum((z_arr[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
            _, _, obj = _viterbi_jump_dp(loss_mat, self.jump_penalty)
            if obj < best_obj:
                best_obj = obj
                best_centroids = centroids.copy()

        ordered_c = self._order_centroids(best_centroids, f_names)
        loss_ord = 0.5 * np.sum((z_arr[:, None, :] - ordered_c[None, :, :]) ** 2, axis=2)
        states_ord, _, obj_ord = _viterbi_jump_dp(loss_ord, self.jump_penalty)
        return ordered_c, states_ord, obj_ord

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "StatisticalJumpModel":
        feat_df, from_rets = self._prepare_matrix(X, auto_features=True)
        clean = feat_df.dropna(how="any")
        if len(clean) < max(self.n_states * 3, 10):
            raise ValueError(f"Insufficient valid rows ({len(clean)}) to fit StatisticalJumpModel(n_states={self.n_states}).")

        self._fitted_from_returns = from_rets
        self.feature_names_ = list(clean.columns)
        z_arr, mu, sd = self._standardize_fit(clean.to_numpy(dtype=float))
        self.feature_mean_ = mu
        self.feature_std_ = sd
        self.centroids_, states_arr, self.objective_ = self._fit_array(z_arr, self.feature_names_, self.random_state)
        self.states_ = pd.Series(states_arr, index=clean.index, name="regime_state", dtype=int)
        self._is_fitted = True
        return self

    def _decode_with_mode(self, X: Union[pd.Series, pd.DataFrame], use_causal_filter: bool) -> pd.DataFrame:
        if not self._is_fitted or self.centroids_ is None:
            raise RuntimeError("StatisticalJumpModel must be fitted before calling transform()/smooth().")

        feat_df, _ = self._prepare_matrix(X, auto_features=self._fitted_from_returns)
        sub = feat_df[self.feature_names_]
        clean = sub.dropna(how="any")

        date_out = pd.DataFrame(
            index=feat_df.index,
            columns=["regime_state", "bull_prob", "regime_exposure"],
            dtype=float,
        )
        if not clean.empty:
            z_arr = (clean.to_numpy(dtype=float) - self.feature_mean_[None, :]) / self.feature_std_[None, :]
            loss_mat = 0.5 * np.sum((z_arr[:, None, :] - self.centroids_[None, :, :]) ** 2, axis=2)
            smoothed_states, v_table, _ = _viterbi_jump_dp(loss_mat, self.jump_penalty)

            # Strictly causal forward Viterbi filtering uses terminal forward DP costs argmin_k V_{t,k}
            states = np.argmin(v_table, axis=1) if use_causal_filter else smoothed_states

            v_shift = v_table - np.min(v_table, axis=1, keepdims=True)
            temp = max(0.5 * float(self.jump_penalty), 0.5 * float(z_arr.shape[1]), 1.0)
            weights = np.exp(-np.clip(v_shift / temp, 0.0, 50.0))
            probs = weights / np.sum(weights, axis=1, keepdims=True)
            exposure = 0.25 + 0.75 * (1.0 - states.astype(float) / float(max(self.n_states - 1, 1)))

            date_out.loc[clean.index, "regime_state"] = states.astype(float)
            date_out.loc[clean.index, "bull_prob"] = probs[:, 0]
            date_out.loc[clean.index, "regime_exposure"] = exposure

        return self._map_date_output_to_input(date_out, X, append=self._should_append_to_input(X))

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """Decodes regimes using causal forward Viterbi filtering by default (`self.causal_filter=True`)."""
        return self._decode_with_mode(X, use_causal_filter=self.causal_filter)

    def smooth(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """Offline full-sample two-way Viterbi regime smoothing (uses future observations inside `X`)."""
        return self._decode_with_mode(X, use_causal_filter=False)

    def predict_online(
        self,
        X: Union[pd.Series, pd.DataFrame],
        window_size: int = 252,
        min_obs: int = 126,
        refit_step: int = 21,
    ) -> pd.DataFrame:
        """
        Strictly causal online regime inference (Shu, Yu & Mulvey, 2024 Section 3.4.2):
        At each timestamp `t`, standardizes features, fits centroids (every `refit_step` bars),
        and runs forward Viterbi decoding strictly on trailing observations `<= t`, emitting ONLY
        the terminal state `s_hat_t` and `bull_prob_t`. Mutating future bars `tau > t` cannot
        alter `t` by a single bit.
        """
        req_min = max(10, self.n_states * 2)
        if int(window_size) < max(15, req_min) or int(min_obs) < req_min:
            raise ValueError(
                f"window_size (>= {max(15, req_min)}) and min_obs (>= {req_min}) required for predict_online."
            )
        if int(refit_step) < 1:
            raise ValueError("refit_step must be >= 1.")

        feat_df, _ = self._prepare_matrix(X, auto_features=True)
        f_names = list(feat_df.columns)
        arr_full = feat_df.to_numpy(dtype=float)
        valid_row = np.all(np.isfinite(arr_full), axis=1)

        n_rows = len(feat_df)
        states_out = np.full(n_rows, np.nan, dtype=float)
        bull_prob_out = np.full(n_rows, np.nan, dtype=float)
        risk_on_scale = np.full(n_rows, np.nan, dtype=float)

        curr_c = None
        curr_mu = None
        curr_sd = None
        steps_since_fit = int(refit_step)
        w = int(window_size)
        m_obs = min(w, int(min_obs))

        for t in range(n_rows):
            if not valid_row[t]:
                continue
            lo = max(0, t - w + 1)
            win_mask = valid_row[lo : t + 1]
            if int(np.sum(win_mask)) < m_obs:
                continue

            win_arr = arr_full[lo : t + 1][win_mask]
            if curr_c is None or steps_since_fit >= int(refit_step):
                z_win, curr_mu, curr_sd = self._standardize_fit(win_arr)
                curr_c, _, _ = self._fit_array(z_win, f_names, self.random_state)
                steps_since_fit = 0
            else:
                z_win = (win_arr - curr_mu[None, :]) / curr_sd[None, :]

            loss_win = 0.5 * np.sum((z_win[:, None, :] - curr_c[None, :, :]) ** 2, axis=2)
            st_seq, v_tab, _ = _viterbi_jump_dp(loss_win, self.jump_penalty)
            steps_since_fit += 1

            s_t = int(st_seq[-1])
            v_last = v_tab[-1, :] - float(np.min(v_tab[-1, :]))
            temp = max(0.5 * float(self.jump_penalty), 0.5 * float(z_win.shape[1]), 1.0)
            w_last = np.exp(-np.clip(v_last / temp, 0.0, 50.0))
            p_bull = float(w_last[0] / np.sum(w_last))

            states_out[t] = float(s_t)
            bull_prob_out[t] = p_bull
            # Continuous exposure multiplier in [0.25, 1.0]: 1.0 in pure bull, defensive 0.25 in pure bear
            risk_on_scale[t] = 0.25 + 0.75 * (1.0 - float(s_t) / float(max(self.n_states - 1, 1)))

        date_res = pd.DataFrame(
            {
                "regime_state": states_out,
                "bull_prob": bull_prob_out,
                "regime_exposure": risk_on_scale,
            },
            index=feat_df.index,
        )
        return self._map_date_output_to_input(date_res, X, append=bool(self.append_columns) and isinstance(X, pd.DataFrame))
