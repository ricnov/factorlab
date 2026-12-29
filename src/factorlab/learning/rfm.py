"""
Recursive Feature Machine (RFM / xRFM) Average Gradient Outer Product (AGOP) Kernel Regressor.

References
----------
* Radhakrishnan, A., Beaglehole, D., Pandit, P., & Belkin, M. (2024).
  "Mechanism for feature learning in neural networks and backpropagation-free machine learning models."
  *Science*, 383(6690), 1461-1467.
* Beaglehole, D., Holzmüller, D., Radhakrishnan, A., & Belkin, M. (2026).
  "xRFM: Scaling Recursive Feature Machines to Large Tabular Datasets."
  *International Conference on Learning Representations (ICLR 2026)*.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import linalg
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, RegressorMixin

__all__ = ["RecursiveFeatureMachineRegressor"]


def _matrix_sqrt_factor(m_mat: np.ndarray) -> np.ndarray:
    """Returns ``L`` such that ``L @ L.T == M`` for symmetric positive semi-definite ``M``."""
    sym = 0.5 * (m_mat + m_mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    pos = np.maximum(eigvals, 0.0)
    return eigvecs * np.sqrt(pos)[None, :]


def _matrix_power_trace_unit(m_mat: np.ndarray, power: float, diag_only: bool, ridge_floor: float = 1e-6) -> np.ndarray:
    """
    Raises symmetric PSD matrix ``M`` to ``power`` (or its diagonal when ``diag_only=True``)
    and normalizes ``tr(M) == 1`` so Mahalanobis distances remain dimension- and sparsity-invariant.
    """
    d = int(m_mat.shape[0])
    iso = np.eye(d, dtype=float) / float(d)
    if diag_only:
        diag_v = np.maximum(np.diag(m_mat), 0.0)
        if float(np.sum(diag_v)) <= 1e-18:
            return iso
        powered = diag_v ** float(power)
        s = float(np.sum(powered))
        if s <= 1e-18:
            return iso
        out = np.diag(powered / s)
        return (1.0 - ridge_floor) * out + ridge_floor * iso

    sym = 0.5 * (m_mat + m_mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    pos = np.maximum(eigvals, 0.0)
    if float(np.sum(pos)) <= 1e-18:
        return iso
    powered = pos ** float(power)
    s = float(np.sum(powered))
    if s <= 1e-18:
        return iso
    out = (eigvecs * (powered / s)[None, :]) @ eigvecs.T
    out = 0.5 * (out + out.T)
    return (1.0 - ridge_floor) * out + ridge_floor * iso


class RecursiveFeatureMachineRegressor(BaseEstimator, RegressorMixin):
    """
    Backpropagation-free AGOP metric-learning kernel regressor (Radhakrishnan et al., *Science* 2024;
    Beaglehole et al., ICLR 2026 ``xRFM``).

    Standard isotropic RBF/Laplace kernels drown out sparse nonlinear interactions when dozens of
    irrelevant characteristics are present. ``RecursiveFeatureMachineRegressor`` alternates between:

    1. Solving Mahalanobis kernel ridge regression ``(K_M + ridge * I) alpha = y - mean(y)`` where
       ``d_M(x, z) = sqrt((x - z)' M (x - z))`` and ``tr(M) = 1``;
    2. Updating ``M`` via the exact analytical Average Gradient Outer Product (AGOP):
       ``M <- ( (1 / n_g) sum_i grad_x f(x_i) grad_x f(x_i)' )^agop_power / tr(...)``.

    When the training sample exceeds ``max_leaf_size`` (for example, stacked stock-day panels inside
    :func:`~factorlab.research.factor_combination.walk_forward_combination`), the estimator switches
    automatically to the ``xRFM`` recursive binary tree architecture: each internal node projects samples
    onto the top eigenvector of a fast local AGOP matrix and splits at the median until every leaf has
    at most ``max_leaf_size`` observations, scaling in ``O(n log n)`` time with bounded memory.

    Parameters
    ----------
    kernel : {"laplace", "rbf"}, default "laplace"
        Base Mahalanobis kernel. ``"laplace"`` (``exp(-bandwidth * d_M)``) is the default recommended by
        Radhakrishnan et al. (2024) and Beaglehole et al. (2026) for tabular data with sharp interactions.
    bandwidth : float, default 1.5
        Inverse length-scale ``gamma > 0`` applied to trace-normalized Mahalanobis distances ``d_M``.
    ridge : float, default 0.05
        L2 kernel ridge regularization parameter ``> 0``.
    n_iters : int, default 3
        Number of AGOP metric-learning iterations per leaf.
    agop_power : float, default 0.75
        Matrix power ``p in (0, 1]`` applied to the raw AGOP matrix at each iteration (``xRFM`` default).
    diag_only : bool, default False
        If ``True``, restricts ``M`` to a diagonal feature-scaling matrix instead of learning full
        rotated linear subspaces.
    max_leaf_size : int, default 1024
        Maximum samples solved in a single dense Cholesky leaf before recursive AGOP tree splitting.
    grad_subsample : int, default 512
        Maximum points per leaf at which analytical gradients are evaluated during AGOP updates.
    standardize : bool, default True
        Whether to impute missing values to training column means and standardize features to unit variance.
    random_state : int, default 42
        Deterministic seed used only when subsampling large nodes/leaves for gradient evaluation.

    Attributes
    ----------
    agop_matrix_ : np.ndarray of shape (n_features, n_features)
        Sample-weighted learned AGOP metric matrix ``M`` normalized to ``tr(M) = 1``. Off-diagonal entries
        measure learned cross-feature interaction directions.
    feature_importances_ : np.ndarray of shape (n_features,)
        Normalized diagonal of ``agop_matrix_`` summing to ``1.0``.
    n_leaves_ : int
        Number of leaves in the fitted ``xRFM`` tree (``1`` when ``n_samples <= max_leaf_size``).
    """

    def __init__(
        self,
        kernel: str = "laplace",
        bandwidth: float = 1.5,
        ridge: float = 0.05,
        n_iters: int = 3,
        agop_power: float = 0.75,
        diag_only: bool = False,
        max_leaf_size: int = 1024,
        grad_subsample: int = 512,
        standardize: bool = True,
        random_state: int = 42,
    ):
        self.kernel = kernel
        self.bandwidth = bandwidth
        self.ridge = ridge
        self.n_iters = n_iters
        self.agop_power = agop_power
        self.diag_only = diag_only
        self.max_leaf_size = max_leaf_size
        self.grad_subsample = grad_subsample
        self.standardize = standardize
        self.random_state = random_state

    def _validate_params(self) -> Tuple[str, float, float, int, float, int, int]:
        k_name = str(self.kernel).lower().strip()
        if k_name not in {"laplace", "rbf"}:
            raise ValueError(f"kernel must be 'laplace' or 'rbf', got {self.kernel!r}.")
        bw = float(self.bandwidth)
        if (not np.isfinite(bw)) or bw <= 0.0:
            raise ValueError(f"bandwidth must be finite and > 0, got {self.bandwidth!r}.")
        reg = float(self.ridge)
        if (not np.isfinite(reg)) or reg <= 0.0:
            raise ValueError(f"ridge must be finite and > 0, got {self.ridge!r}.")
        n_it = int(self.n_iters)
        if n_it < 1:
            raise ValueError(f"n_iters must be >= 1, got {self.n_iters!r}.")
        pwr = float(self.agop_power)
        if (not np.isfinite(pwr)) or pwr <= 0.0 or pwr > 2.0:
            raise ValueError(f"agop_power must lie in (0, 2], got {self.agop_power!r}.")
        max_leaf = int(self.max_leaf_size)
        if max_leaf < 16:
            raise ValueError(f"max_leaf_size must be >= 16, got {self.max_leaf_size!r}.")
        g_sub = int(self.grad_subsample)
        if g_sub < 8:
            raise ValueError(f"grad_subsample must be >= 8, got {self.grad_subsample!r}.")
        return k_name, bw, reg, n_it, pwr, max_leaf, g_sub

    def _preprocess_fit(self, X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            arr = X.to_numpy(dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
            if arr.ndim == 1:
                arr = arr[:, None]
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
            raise ValueError("X must be a 2-D array with at least 2 rows and 1 column.")

        self.n_features_in_ = int(arr.shape[1])
        finite = np.isfinite(arr)
        counts = np.maximum(finite.sum(axis=0), 1)
        means = np.where(finite, arr, 0.0).sum(axis=0) / counts
        means = np.where(np.isfinite(means), means, 0.0)
        self.col_mean_ = means

        x_clean = np.where(finite, arr, means[None, :])
        if bool(self.standardize):
            centered = x_clean - means[None, :]
            stds = np.std(centered, axis=0, ddof=0)
            safe_stds = np.where(stds > 1e-12, stds, 1.0)
            self.col_std_ = safe_stds
            return centered / safe_stds[None, :]

        self.col_std_ = np.ones(self.n_features_in_, dtype=float)
        return x_clean

    def _preprocess_predict(self, X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            arr = X.to_numpy(dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
            if arr.ndim == 1:
                arr = arr[:, None]
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected 2-D input with {self.n_features_in_} features, got shape {arr.shape}.")
        finite = np.isfinite(arr)
        x_clean = np.where(finite, arr, self.col_mean_[None, :])
        if bool(self.standardize):
            return (x_clean - self.col_mean_[None, :]) / self.col_std_[None, :]
        return x_clean

    @staticmethod
    def _kernel_from_u(u_a: np.ndarray, u_b: np.ndarray, k_name: str, bw: float) -> Tuple[np.ndarray, np.ndarray]:
        if k_name == "laplace":
            dist = cdist(u_a, u_b, metric="euclidean")
            return np.exp((-bw) * dist), dist
        dist2 = cdist(u_a, u_b, metric="sqeuclidean")
        return np.exp((-0.5 * bw * bw) * dist2), dist2

    def _fit_leaf(
        self,
        x_sub: np.ndarray,
        y_sub: np.ndarray,
        k_name: str,
        bw: float,
        reg: float,
        n_iters: int,
        pwr: float,
        g_sub: int,
        rng: np.random.Generator,
    ) -> Dict[str, Any]:
        n, d = x_sub.shape
        y_mean = float(np.mean(y_sub))
        yc = y_sub - y_mean
        if float(np.dot(yc, yc)) <= 1e-24:
            m_iso = np.eye(d, dtype=float) / float(d)
            l_iso = _matrix_sqrt_factor(m_iso)
            return {
                "is_leaf": True,
                "M": m_iso,
                "L": l_iso,
                "U": x_sub @ l_iso,
                "alpha": np.zeros(n, dtype=float),
                "y_mean": y_mean,
                "n_samples": n,
            }

        m_curr = np.eye(d, dtype=float) / float(d)
        if n > g_sub:
            grad_idx = np.sort(rng.choice(n, size=g_sub, replace=False))
        else:
            grad_idx = np.arange(n, dtype=int)

        eye_n = np.eye(n, dtype=float)
        l_mat = _matrix_sqrt_factor(m_curr)
        u_all = x_sub @ l_mat
        alpha = np.zeros(n, dtype=float)

        for _ in range(n_iters):
            l_mat = _matrix_sqrt_factor(m_curr)
            u_all = x_sub @ l_mat
            k_mat, dist_info = self._kernel_from_u(u_all, u_all, k_name, bw)
            alpha = linalg.solve(k_mat + reg * eye_n, yc, assume_a="pos")

            u_g = u_all[grad_idx]
            k_g = k_mat[grad_idx]
            d_g = dist_info[grad_idx]

            if k_name == "laplace":
                mask = d_g > 1e-10
                inv_d = np.where(mask, 1.0 / np.maximum(d_g, 1e-10), 0.0)
                w_mat = (k_g * inv_d) * alpha[None, :]
                row_sums = np.sum(w_mat, axis=1, keepdims=True)
                grad_u = (-bw) * (row_sums * u_g - (w_mat @ u_all))
            else:
                w_mat = k_g * alpha[None, :]
                row_sums = np.sum(w_mat, axis=1, keepdims=True)
                grad_u = (-bw * bw) * (row_sums * u_g - (w_mat @ u_all))

            grad_x = grad_u @ l_mat.T
            m_raw = (grad_x.T @ grad_x) / float(grad_x.shape[0])
            m_curr = _matrix_power_trace_unit(m_raw, power=pwr, diag_only=bool(self.diag_only))

        # Final KRR solve under converged AGOP metric M
        l_mat = _matrix_sqrt_factor(m_curr)
        u_all = x_sub @ l_mat
        k_mat, _ = self._kernel_from_u(u_all, u_all, k_name, bw)
        alpha = linalg.solve(k_mat + reg * eye_n, yc, assume_a="pos")
        return {
            "is_leaf": True,
            "M": m_curr,
            "L": l_mat,
            "U": u_all,
            "alpha": alpha,
            "y_mean": y_mean,
            "n_samples": n,
        }

    def _build_tree(
        self,
        x_node: np.ndarray,
        y_node: np.ndarray,
        k_name: str,
        bw: float,
        reg: float,
        n_it: int,
        pwr: float,
        max_leaf: int,
        g_sub: int,
        rng: np.random.Generator,
        depth: int,
    ) -> Tuple[Dict[str, Any], List[Tuple[int, np.ndarray]]]:
        n = int(x_node.shape[0])
        if n <= max_leaf or depth >= 8:
            if n > max_leaf:
                keep = np.sort(rng.choice(n, size=max_leaf, replace=False))
                leaf = self._fit_leaf(x_node[keep], y_node[keep], k_name, bw, reg, n_it, pwr, g_sub, rng)
            else:
                leaf = self._fit_leaf(x_node, y_node, k_name, bw, reg, n_it, pwr, g_sub, rng)
            return leaf, [(n, leaf["M"])]

        # xRFM node split: estimate local AGOP on subsample and split along top AGOP eigenvector
        sub_idx = np.sort(rng.choice(n, size=max_leaf, replace=False))
        pilot = self._fit_leaf(
            x_node[sub_idx],
            y_node[sub_idx],
            k_name,
            bw,
            reg,
            min(2, n_it),
            pwr,
            min(g_sub, max_leaf),
            rng,
        )
        m_pilot = 0.5 * (pilot["M"] + pilot["M"].T)
        _, evecs = np.linalg.eigh(m_pilot)
        v_top = evecs[:, -1].copy()
        dom = int(np.argmax(np.abs(v_top)))
        if v_top[dom] < 0.0:
            v_top = -v_top

        proj = x_node @ v_top
        thresh = float(np.median(proj))
        left_mask = proj <= thresh
        n_left = int(np.sum(left_mask))
        if n_left < 8 or (n - n_left) < 8:
            # Degenerate constant projection: fit leaf on max_leaf subsample
            pilot_full = self._fit_leaf(x_node[sub_idx], y_node[sub_idx], k_name, bw, reg, n_it, pwr, g_sub, rng)
            return pilot_full, [(n, pilot_full["M"])]

        left_node, left_ms = self._build_tree(
            x_node[left_mask], y_node[left_mask], k_name, bw, reg, n_it, pwr, max_leaf, g_sub, rng, depth + 1
        )
        right_node, right_ms = self._build_tree(
            x_node[~left_mask], y_node[~left_mask], k_name, bw, reg, n_it, pwr, max_leaf, g_sub, rng, depth + 1
        )
        node = {
            "is_leaf": False,
            "proj_vec": v_top,
            "threshold": thresh,
            "left": left_node,
            "right": right_node,
            "n_samples": n,
        }
        return node, left_ms + right_ms

    def fit(self, X: Any, y: Any) -> "RecursiveFeatureMachineRegressor":
        k_name, bw, reg, n_it, pwr, max_leaf, g_sub = self._validate_params()
        x_proc = self._preprocess_fit(X)
        y_arr = np.asarray(y, dtype=float).ravel()
        if y_arr.shape[0] != x_proc.shape[0]:
            raise ValueError(f"X and y length mismatch: {x_proc.shape[0]} vs {y_arr.shape[0]}.")
        valid_y = np.isfinite(y_arr)
        if int(np.sum(valid_y)) < 2:
            raise ValueError("RecursiveFeatureMachineRegressor requires at least 2 finite target values.")
        x_fit = x_proc[valid_y]
        y_fit = y_arr[valid_y]

        rng = np.random.default_rng(int(self.random_state))
        tree, leaf_metrics = self._build_tree(
            x_fit, y_fit, k_name, bw, reg, n_it, pwr, max_leaf, g_sub, rng, depth=0
        )
        self.tree_ = tree
        self.n_leaves_ = len(leaf_metrics)
        self._kernel_key_ = k_name
        self._bw_ = bw

        total_w = float(sum(cnt for cnt, _ in leaf_metrics))
        agg_m = np.zeros((self.n_features_in_, self.n_features_in_), dtype=float)
        for cnt, m_leaf in leaf_metrics:
            agg_m += (float(cnt) / max(total_w, 1.0)) * m_leaf
        tr = float(np.trace(agg_m))
        if tr > 1e-18:
            agg_m /= tr
        self.agop_matrix_ = agg_m
        diag_imp = np.maximum(np.diag(agg_m), 0.0)
        d_sum = float(np.sum(diag_imp))
        self.feature_importances_ = (
            diag_imp / d_sum if d_sum > 1e-18 else np.full(self.n_features_in_, 1.0 / float(self.n_features_in_))
        )
        return self

    def _predict_node(self, node: Dict[str, Any], x_sub: np.ndarray) -> np.ndarray:
        if node["is_leaf"]:
            u_test = x_sub @ node["L"]
            k_ts, _ = self._kernel_from_u(u_test, node["U"], self._kernel_key_, self._bw_)
            return float(node["y_mean"]) + (k_ts @ node["alpha"])

        proj = x_sub @ node["proj_vec"]
        left_mask = proj <= float(node["threshold"])
        out = np.empty(x_sub.shape[0], dtype=float)
        if np.any(left_mask):
            out[left_mask] = self._predict_node(node["left"], x_sub[left_mask])
        if np.any(~left_mask):
            out[~left_mask] = self._predict_node(node["right"], x_sub[~left_mask])
        return out

    def predict(self, X: Any) -> np.ndarray:
        if not hasattr(self, "tree_"):
            raise ValueError("RecursiveFeatureMachineRegressor is not fitted yet.")
        x_proc = self._preprocess_predict(X)
        return self._predict_node(self.tree_, x_proc)
