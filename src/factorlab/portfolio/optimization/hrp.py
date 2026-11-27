"""
V2 Hierarchical Risk Parity (HRP) Portfolio Optimizer for FactorLab:
    src/factorlab/portfolio/optimization/hrp.py

Audit Pass 5 Fixes:
  - Fixed `_apply_box_constraints()`: uses directional eligibility (`clipped < max_weight`
    when `diff > 0`, `clipped > min_weight` when `diff < 0`) so boundary-clamped weights
    like `[0, 0, 1]` with `max_weight=0.5` converge exactly to `[0.25, 0.25, 0.50]`
    instead of silently violating `max_weight`!
  - Scale-relative eigenvalue floor `max(1e-12, 1e-8 * avg_diag)` in `_regularize_cov()`.
"""

from typing import Any, Dict, List, Optional
from warnings import warn

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist, squareform

from factorlab.portfolio.optimization.base import PortfolioOptimizerBase
from factorlab.risk.estimators.covariance import RiskMetrics


class HRP(PortfolioOptimizerBase):
    """Hierarchical Risk Parity (Lopez de Prado, 2016) portfolio optimizer."""

    VALID_LINKAGE = {"single", "complete", "average", "weighted", "centroid", "median", "ward"}
    VALID_DISTANCES = {"angular", "abs_angular", "sq_angular"}

    def __init__(
        self,
        linkage_method: str = "single",
        distance_metric: str = "angular",
        use_correlation_profile: bool = True,
        risk_estimator: str = "ledoit_wolf",
        apply_signal: bool = True,
        min_weight: float = 0.0,
        max_weight: float = 1.0,
        **kwargs: Any,
    ):
        if linkage_method not in self.VALID_LINKAGE:
            raise ValueError(f"Invalid linkage_method '{linkage_method}'.")
        if distance_metric not in self.VALID_DISTANCES:
            raise ValueError(f"Invalid distance_metric '{distance_metric}'.")
        if not (0.0 <= min_weight <= max_weight <= 1.0):
            raise ValueError("Require 0.0 <= min_weight <= max_weight <= 1.0.")

        kwargs.setdefault("risk_estimator_params", {})
        super().__init__(risk_estimator=risk_estimator, **kwargs)

        self.name = "HRP"
        self.description = "Hierarchical Risk Parity (Lopez de Prado, 2016) portfolio optimizer."
        self.linkage_method = linkage_method
        self.distance_metric = distance_metric
        self.use_correlation_profile = bool(use_correlation_profile)
        self.apply_signal = apply_signal
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)

    @staticmethod
    def _regularize_cov(cov: pd.DataFrame, min_eigenvalue: Optional[float] = None) -> pd.DataFrame:
        mat = 0.5 * (cov.to_numpy(dtype=float) + cov.to_numpy(dtype=float).T)
        avg_diag = float(np.mean(np.maximum(np.diag(mat), 0.0)))
        floor = float(min_eigenvalue) if min_eigenvalue is not None else (1e-8 * avg_diag if avg_diag > 1e-30 else 1e-16)
        try:
            eigvals, eigvecs = np.linalg.eigh(mat)
            reg = eigvecs @ np.diag(np.maximum(eigvals, floor)) @ eigvecs.T
            reg = 0.5 * (reg + reg.T)
        except np.linalg.LinAlgError:
            warn("Covariance eigendecomposition failed; applying scale-relative diagonal jitter.")
            reg = mat + np.eye(mat.shape[0]) * floor
        return pd.DataFrame(reg, index=cov.index, columns=cov.columns)

    @staticmethod
    def _cov_to_corr(cov: pd.DataFrame) -> pd.DataFrame:
        std = np.sqrt(np.maximum(np.diag(cov.to_numpy(dtype=float)), 1e-30))
        corr = cov.to_numpy(dtype=float) / np.outer(std, std)
        corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
        np.fill_diagonal(corr, 1.0)
        return pd.DataFrame(corr, index=cov.index, columns=cov.columns)

    def _corr_to_distance(self, corr: pd.DataFrame) -> pd.DataFrame:
        c = corr.to_numpy(dtype=float)
        if self.distance_metric == "angular":
            dist = np.sqrt(np.maximum(0.5 * (1.0 - c), 0.0))
        elif self.distance_metric == "abs_angular":
            dist = np.sqrt(np.maximum(1.0 - np.abs(c), 0.0))
        else:
            dist = np.sqrt(np.maximum(1.0 - c ** 2, 0.0))
        dist = 0.5 * (dist + dist.T)
        np.fill_diagonal(dist, 0.0)
        return pd.DataFrame(dist, index=corr.index, columns=corr.columns)

    @staticmethod
    def _get_ivp(cov_slice: np.ndarray) -> np.ndarray:
        ivp = 1.0 / np.maximum(np.diag(cov_slice), 1e-30)
        return ivp / ivp.sum()

    @classmethod
    def _get_cluster_var(cls, cov: np.ndarray, cluster_items: List[int]) -> float:
        sub_cov = cov[np.ix_(cluster_items, cluster_items)]
        w = cls._get_ivp(sub_cov)
        return float(w.T @ sub_cov @ w)

    @classmethod
    def _recursive_bisection(cls, cov: np.ndarray, sorted_idx: List[int]) -> np.ndarray:
        n = cov.shape[0]
        weights = np.ones(n, dtype=float)
        clusters: List[List[int]] = [sorted_idx]
        while clusters:
            next_clusters: List[List[int]] = []
            for cluster in clusters:
                if len(cluster) <= 1:
                    continue
                split = len(cluster) // 2
                left, right = cluster[:split], cluster[split:]
                var_left = cls._get_cluster_var(cov, left)
                var_right = cls._get_cluster_var(cov, right)
                denom = var_left + var_right
                alpha = 0.5 if denom <= 0.0 else 1.0 - (var_left / denom)
                weights[left] *= alpha
                weights[right] *= (1.0 - alpha)
                if len(left) > 1:
                    next_clusters.append(left)
                if len(right) > 1:
                    next_clusters.append(right)
            clusters = next_clusters
        total = weights.sum()
        return weights / total if total > 0 else np.full(n, 1.0 / n)

    def _compute_estimators(self, returns: pd.DataFrame) -> Dict[str, Any]:
        clean_ret = RiskMetrics._clean_complete_panel(returns)
        assets = clean_ret.columns.tolist()
        try:
            risk_func = getattr(RiskMetrics, self.risk_estimator)
        except AttributeError as exc:
            raise ValueError(f"RiskMetrics has no method named '{self.risk_estimator}'.") from exc
        cov_df = self._regularize_cov(risk_func(clean_ret, **self.risk_estimator_params))
        corr_df = self._cov_to_corr(cov_df)
        dist_df = self._corr_to_distance(corr_df)

        if len(assets) == 1:
            link, sorted_idx = None, [0]
        else:
            d_arr = dist_df.to_numpy(dtype=float)
            condensed = pdist(d_arr, metric="euclidean") if self.use_correlation_profile else squareform(d_arr, checks=True)
            link = linkage(condensed, method=self.linkage_method)
            sorted_idx = leaves_list(link).tolist()

        return {
            "assets": assets, "cov_matrix": cov_df, "corr_matrix": corr_df,
            "distance_matrix": dist_df, "linkage": link, "sorted_idx": sorted_idx,
        }

    def _apply_box_constraints(self, weights: pd.Series) -> pd.Series:
        """Exact iterative simplex-box projection preserving sum(w) == 1 and [min_w, max_w]."""
        w = weights.copy().astype(float)
        n = len(w)
        if self.min_weight * n > 1.0 + 1e-10 or self.max_weight * n < 1.0 - 1e-10:
            warn("Infeasible [min_weight, max_weight] bounds for unit budget; skipping clipping.")
            return w / w.sum()

        for _ in range(100):
            clipped = w.clip(lower=self.min_weight, upper=self.max_weight)
            diff = 1.0 - float(clipped.sum())
            if abs(diff) < 1e-12:
                return clipped
            # Directional eligibility: include assets at min_weight when diff > 0, and at max_weight when diff < 0!
            eligible = (clipped < self.max_weight - 1e-12) if diff > 0.0 else (clipped > self.min_weight + 1e-12)
            if not eligible.any():
                return clipped / float(clipped.sum())
            w = clipped
            w_elig = w.loc[eligible]
            elig_sum = float(w_elig.sum())
            if elig_sum > 1e-12:
                w.loc[eligible] = w_elig + diff * (w_elig / elig_sum)
            else:
                w.loc[eligible] = w_elig + diff / float(eligible.sum())
        return w.clip(lower=self.min_weight, upper=self.max_weight)

    def _compute_weights(self, estimators: Dict[str, Any], signals: Optional[pd.Series], current_weights: Optional[pd.Series]) -> pd.Series:
        assets: List[str] = estimators["assets"]
        cov_df: pd.DataFrame = estimators["cov_matrix"]
        sorted_idx: List[int] = estimators["sorted_idx"]
        hrp_w = pd.Series([1.0], index=assets, dtype=float) if len(assets) == 1 else pd.Series(
            self._recursive_bisection(cov_df.to_numpy(dtype=float), sorted_idx), index=assets, dtype=float
        )
        if self.min_weight > 0.0 or self.max_weight < 1.0:
            hrp_w = self._apply_box_constraints(hrp_w)
        if self.apply_signal and signals is not None:
            sig = signals.reindex(assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            target = sig * hrp_w
            return target if target.abs().sum() > 0.0 else pd.Series(0.0, index=assets, dtype=float)
        return hrp_w
