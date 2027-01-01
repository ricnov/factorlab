"""
Symmetric Extreme-Tail Learning-to-Rank (ListFold / ListFold-weighted) for Cross-Sectional Asset Selection.

Reference
---------
* Linger, N., Metz, M., Sbai, S., & Boulanger, A. (2025).
  "Learning to Rank Assets: Extreme Emphasis and Symmetrical Treatment."
  *The Journal of Financial Data Science*, Fall 2025.
"""
from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, RegressorMixin

__all__ = ["ListFoldRanker"]


class ListFoldRanker(BaseEstimator, RegressorMixin):
    """
    Listwise cross-sectional Learning-to-Rank estimator with symmetrical top/bottom folding
    and U-shaped extreme-tail weighting (Linger, Metz, Sbai & Boulanger, *JFDS* 2025).

    Standard ``ListNet`` applies a single top-oriented softmax ``softmax(y / T)``, concentrating
    loss gradients on top-decile winners while under-weighting short-leg losers and asymmetric
    downside tail predictors. ``ListFoldRanker`` optimizes the folded symmetric KL divergence:

    .. math::

        \\mathcal{L}(\\theta) = \\frac{1}{2|G|} \\sum_{g \\in G} \\Big[
            D_{\\mathrm{KL}}\\big(P_+^{(g)}(y) \\,\\|\\, \\mathrm{softmax}(s^{(g)})\\big)
          + D_{\\mathrm{KL}}\\big(P_-^{(g)}(y) \\,\\|\\, \\mathrm{softmax}(-s^{(g)})\\big)
        \\Big] + \\frac{\\lambda}{2} \\|\\theta\\|_2^2

    where within each cross-sectional list ``g``, centered rank quantiles ``u_i in [-0.5, +0.5]``
    receive optional symmetric extreme-tail emphasis ``w_i = 1 + tail_emphasis * (2 |u_i|)^{2 * tail_power}``:
    ``P_+(y)_i proportional to w_i exp(u_i / T)`` and ``P_-(y)_i proportional to w_i exp(-u_i / T)``.

    Parameters
    ----------
    folded : bool, default True
        When ``True``, minimizes symmetric ``ListFold`` top + bottom cross-entropy. When ``False``,
        reduces to top-only ``ListNet`` for controlled ablation comparisons.
    weighted : bool, default True
        When ``True``, applies U-shaped extreme-tail emphasis ``1 + tail_emphasis * (2 |u|)^{2 * tail_power}``
        (``ListFold-weighted``).
    temperature : float, default 0.20
        Target softmax temperature ``T > 0``. Smaller values sharpen focus on extreme winners and losers.
    tail_emphasis : float, default 3.0
        Multiplier ``>= 0`` on the extreme-rank weight ``(2 |u|)^{2 * tail_power}`` when ``weighted=True``.
    tail_power : float, default 2.0
        Exponent ``>= 0.5`` governing how sharply tail weights concentrate near ``|u| = 0.5``.
    rank_targets : bool, default True
        When ``True``, converts raw ``y`` inside each cross-sectional list ``g`` to centered uniform quantiles
        ``u in [-0.5, +0.5]`` before forming ``P_+, P_-``. When ``False``, z-scores ``y`` within each list
        (clipped to ``[-3, 3]`` divided by ``6``) so extreme magnitude outliers also influence target weights.
    feature_map : {"linear", "nonlinear"}, default "linear"
        ``"linear"`` learns ``s = X theta``; ``"nonlinear"`` appends orthogonal quadratic ``z^2 - mean(z^2)``
        and absolute-tail ``|z| - mean(|z|)`` basis terms so asymmetric/curved tail predictors (e.g. crash risk
        that only penalizes high exposure) are captured while keeping the L-BFGS-B objective strictly convex in
        ``theta``.
    l2_reg : float, default 1e-3
        L2 ridge regularization ``lambda > 0`` on ``theta``.
    default_group_size : int, default 100
        Fallback cross-sectional list length when ``groups=None`` and ``X`` is passed as a flat 2-D array
        (for example inside :func:`~factorlab.research.factor_combination.walk_forward_combination`).
    standardize : bool, default True
        Impute missing features to training column means and standardize features to unit variance.
    max_iter : int, default 200
        Maximum L-BFGS-B iterations.

    Attributes
    ----------
    coef_ : np.ndarray of shape (n_design_features,)
        Fitted score vector ``theta``.
    linear_coef_ : np.ndarray of shape (n_features_in_,)
        Linear main-effect coefficients on the original input features.
    feature_importances_ : np.ndarray of shape (n_features_in_,)
        Normalized L2 parameter energy per input feature summing to ``1.0``.
    """

    def __init__(
        self,
        folded: bool = True,
        weighted: bool = True,
        temperature: float = 0.20,
        tail_emphasis: float = 3.0,
        tail_power: float = 2.0,
        rank_targets: bool = True,
        feature_map: str = "linear",
        l2_reg: float = 1e-3,
        default_group_size: int = 100,
        standardize: bool = True,
        max_iter: int = 200,
    ):
        self.folded = folded
        self.weighted = weighted
        self.temperature = temperature
        self.tail_emphasis = tail_emphasis
        self.tail_power = tail_power
        self.rank_targets = rank_targets
        self.feature_map = feature_map
        self.l2_reg = l2_reg
        self.default_group_size = default_group_size
        self.standardize = standardize
        self.max_iter = max_iter

    def _validate_params(self) -> Tuple[float, float, float, str, float, int, int]:
        temp = float(self.temperature)
        if (not np.isfinite(temp)) or temp <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {self.temperature!r}.")
        emph = float(self.tail_emphasis)
        if (not np.isfinite(emph)) or emph < 0.0:
            raise ValueError(f"tail_emphasis must be finite and >= 0, got {self.tail_emphasis!r}.")
        pwr = float(self.tail_power)
        if (not np.isfinite(pwr)) or pwr < 0.5:
            raise ValueError(f"tail_power must be >= 0.5, got {self.tail_power!r}.")
        fmap = str(self.feature_map).lower().strip()
        if fmap not in {"linear", "nonlinear"}:
            raise ValueError(f"feature_map must be 'linear' or 'nonlinear', got {self.feature_map!r}.")
        reg = float(self.l2_reg)
        if (not np.isfinite(reg)) or reg <= 0.0:
            raise ValueError(f"l2_reg must be finite and > 0, got {self.l2_reg!r}.")
        grp_sz = int(self.default_group_size)
        if grp_sz < 3:
            raise ValueError(f"default_group_size must be >= 3, got {self.default_group_size!r}.")
        m_it = int(self.max_iter)
        if m_it < 5:
            raise ValueError(f"max_iter must be >= 5, got {self.max_iter!r}.")
        return temp, emph, pwr, fmap, reg, grp_sz, m_it

    def _build_design(self, z_std: np.ndarray, fit_mode: bool) -> np.ndarray:
        fmap = str(self.feature_map).lower().strip()
        if fmap == "linear":
            return z_std
        z_sq = z_std ** 2
        z_abs = np.abs(z_std)
        if fit_mode:
            self._sq_mean_ = np.mean(z_sq, axis=0)
            self._sq_sd_ = np.where(np.std(z_sq, axis=0) > 1e-12, np.std(z_sq, axis=0), 1.0)
            self._abs_mean_ = np.mean(z_abs, axis=0)
            self._abs_sd_ = np.where(np.std(z_abs, axis=0) > 1e-12, np.std(z_abs, axis=0), 1.0)
        q_part = (z_sq - self._sq_mean_[None, :]) / self._sq_sd_[None, :]
        a_part = (z_abs - self._abs_mean_[None, :]) / self._abs_sd_[None, :]
        return np.hstack([z_std, q_part, a_part])

    def _preprocess_fit(self, X: Any) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        inferred_groups: Optional[np.ndarray] = None
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            if isinstance(X.index, pd.MultiIndex) and X.index.nlevels >= 2:
                inferred_groups = np.asarray(X.index.get_level_values(0))
            arr = X.to_numpy(dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
            if arr.ndim == 1:
                arr = arr[:, None]
        if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 1:
            raise ValueError("X must be a 2-D array with at least 3 rows and 1 column.")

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
            z_std = centered / safe_stds[None, :]
        else:
            self.col_std_ = np.ones(self.n_features_in_, dtype=float)
            z_std = x_clean

        return self._build_design(z_std, fit_mode=True), inferred_groups

    def _preprocess_predict(self, X: Any) -> np.ndarray:
        arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected 2-D input with {self.n_features_in_} features, got shape {arr.shape}.")
        finite = np.isfinite(arr)
        x_clean = np.where(finite, arr, self.col_mean_[None, :])
        if bool(self.standardize):
            z_std = (x_clean - self.col_mean_[None, :]) / self.col_std_[None, :]
        else:
            z_std = x_clean
        return self._build_design(z_std, fit_mode=False)

    @staticmethod
    def _extract_group_slices(n_rows: int, groups: Optional[np.ndarray], default_sz: int) -> List[np.ndarray]:
        if groups is not None:
            g_arr = np.asarray(groups)
            if g_arr.shape[0] != n_rows:
                raise ValueError("groups length must match X and y.")
            _, inv = np.unique(g_arr, return_inverse=True)
            order = np.argsort(inv, kind="mergesort")
            sorted_inv = inv[order]
            splits = np.flatnonzero(np.diff(sorted_inv) != 0) + 1
            chunks = np.split(order, splits)
            return [c for c in chunks if c.size >= 3]

        # Contiguous cross-sectional blocks when called from generic 2-arg sklearn pipelines
        if n_rows <= default_sz:
            return [np.arange(n_rows, dtype=int)]
        out: List[np.ndarray] = []
        for start in range(0, n_rows, default_sz):
            stop = min(start + default_sz, n_rows)
            if stop - start >= 3:
                out.append(np.arange(start, stop, dtype=int))
            elif out:
                out[-1] = np.concatenate([out[-1], np.arange(start, stop, dtype=int)])
        return out

    def _target_distributions(
        self,
        y_g: np.ndarray,
        temp: float,
        emph: float,
        pwr: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_g = y_g.size
        if bool(self.rank_targets):
            ranks = rankdata(y_g, method="average")
            u = (ranks - 0.5) / float(n_g) - 0.5
        else:
            sd = float(np.std(y_g))
            z = (y_g - float(np.mean(y_g))) / sd if sd > 1e-12 else np.zeros_like(y_g)
            u = np.clip(z / 6.0, -0.5, 0.5)

        if bool(self.weighted) and emph > 0.0:
            log_w = np.log(1.0 + emph * ((2.0 * np.abs(u)) ** (2.0 * pwr)))
        else:
            log_w = np.zeros(n_g, dtype=float)

        logits_p = log_w + (u / temp)
        logits_m = log_w - (u / temp)
        p_plus = np.exp(logits_p - float(logsumexp(logits_p)))
        p_minus = np.exp(logits_m - float(logsumexp(logits_m)))
        return p_plus, p_minus

    def fit(self, X: Any, y: Any, groups: Optional[Any] = None) -> "ListFoldRanker":
        temp, emph, pwr, fmap, reg, grp_sz, m_it = self._validate_params()
        x_design, inferred_groups = self._preprocess_fit(X)
        y_arr = np.asarray(y, dtype=float).ravel()
        if y_arr.shape[0] != x_design.shape[0]:
            raise ValueError(f"X and y length mismatch: {x_design.shape[0]} vs {y_arr.shape[0]}.")

        raw_groups = np.asarray(groups) if groups is not None else inferred_groups
        valid = np.isfinite(y_arr)
        if int(np.sum(valid)) < 3:
            raise ValueError("ListFoldRanker requires at least 3 finite targets.")

        x_v = x_design[valid]
        y_v = y_arr[valid]
        g_v = raw_groups[valid] if raw_groups is not None else None

        grp_indices = self._extract_group_slices(x_v.shape[0], g_v, grp_sz)
        if not grp_indices:
            raise ValueError("ListFoldRanker found no valid cross-sectional list with >= 3 items.")

        # Reorder x_v into contiguous list blocks so loss & exact gradient run swiftly without scatter writes
        perm = np.concatenate(grp_indices)
        x_ord = np.ascontiguousarray(x_v[perm], dtype=float)
        y_ord = y_v[perm]
        sizes = [idx.size for idx in grp_indices]
        bounds = np.cumsum([0] + sizes)
        n_groups = len(sizes)

        p_plus_all = np.empty_like(y_ord)
        p_minus_all = np.empty_like(y_ord)
        entropy_const = 0.0
        use_fold = bool(self.folded)

        for g_i in range(n_groups):
            lo, hi = int(bounds[g_i]), int(bounds[g_i + 1])
            pp, pm = self._target_distributions(y_ord[lo:hi], temp=temp, emph=emph, pwr=pwr)
            p_plus_all[lo:hi] = pp
            p_minus_all[lo:hi] = pm
            ep = float(np.sum(pp * np.log(np.maximum(pp, 1e-15))))
            if use_fold:
                em = float(np.sum(pm * np.log(np.maximum(pm, 1e-15))))
                entropy_const += 0.5 * (ep + em)
            else:
                entropy_const += ep
        entropy_const /= float(n_groups)

        inv_ng = 1.0 / float(n_groups)
        p_dim = x_ord.shape[1]

        def loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            scores = x_ord @ theta
            grad_s = np.empty_like(scores)
            ce_sum = 0.0

            for g_i in range(n_groups):
                lo, hi = int(bounds[g_i]), int(bounds[g_i + 1])
                sg = scores[lo:hi]
                pp = p_plus_all[lo:hi]
                lse_p = float(logsumexp(sg))
                qp = np.exp(sg - lse_p)
                ce_p = lse_p - float(np.dot(pp, sg))

                if use_fold:
                    pm = p_minus_all[lo:hi]
                    neg_sg = -sg
                    lse_m = float(logsumexp(neg_sg))
                    qm = np.exp(neg_sg - lse_m)
                    ce_m = lse_m - float(np.dot(pm, neg_sg))
                    ce_sum += 0.5 * (ce_p + ce_m)
                    grad_s[lo:hi] = (0.5 * inv_ng) * ((qp - pp) + (pm - qm))
                else:
                    ce_sum += ce_p
                    grad_s[lo:hi] = inv_ng * (qp - pp)

            kl_loss = entropy_const + inv_ng * ce_sum + 0.5 * reg * float(np.dot(theta, theta))
            grad_theta = (x_ord.T @ grad_s) + reg * theta
            return float(kl_loss), grad_theta

        theta0 = np.zeros(p_dim, dtype=float)
        opt = minimize(
            loss_and_grad,
            theta0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": m_it, "ftol": 1e-10, "gtol": 1e-7},
        )
        self.coef_ = opt.x.astype(float)
        self.loss_ = float(opt.fun)
        self.n_iter_ = int(getattr(opt, "nit", 0))
        self.n_groups_ = n_groups

        d_in = self.n_features_in_
        self.linear_coef_ = self.coef_[:d_in].copy()
        if fmap == "linear":
            energy = self.linear_coef_ ** 2
        else:
            reshaped = self.coef_.reshape(3, d_in)
            energy = np.sum(reshaped ** 2, axis=0)
        tot_e = float(np.sum(energy))
        self.feature_importances_ = (
            np.sqrt(energy) / float(np.sum(np.sqrt(energy)))
            if tot_e > 1e-18
            else np.full(d_in, 1.0 / float(d_in))
        )
        return self

    def predict(self, X: Any) -> np.ndarray:
        if not hasattr(self, "coef_"):
            raise ValueError("ListFoldRanker is not fitted yet.")
        x_design = self._preprocess_predict(X)
        return x_design @ self.coef_
