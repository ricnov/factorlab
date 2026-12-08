"""
V2 Hierarchical Equal Risk Contribution (HERC) Portfolio Optimizer for FactorLab:
    src/factorlab/portfolio/optimization/herc.py

Reference
---------
Raffinot, T. (2018). The Hierarchical Equal Risk Contribution Portfolio.
SSRN 3237540.

Audit Pass 3 Fix:
  - Fixed metric inconsistency in the Gap Statistic: both observed and Monte Carlo
    reference dispersions now use pairwise Euclidean distances over the exact same
    correlation-profile feature space (`pdist(dist_mat)` vs `pdist(ref_pts)`),
    matching Tibshirani et al. (2001) and Raffinot (2018).
"""

from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import ClusterNode, fcluster, linkage, to_tree
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import silhouette_score

from factorlab.portfolio.optimization.base import PortfolioOptimizerBase
from factorlab.portfolio.optimization.hrp import HRP
from factorlab.risk.estimators.covariance import RiskMetrics


class HERC(PortfolioOptimizerBase):
    """Hierarchical Equal Risk Contribution (Raffinot, 2018) optimizer."""

    VALID_RISK_MEASURES = {"variance", "std", "cvar", "cdar", "equal_weight"}

    def __init__(
        self,
        risk_measure: str = "variance",
        confidence_level: float = 0.95,
        linkage_method: str = "ward",
        distance_metric: str = "angular",
        n_clusters: Union[int, str] = "gap",
        max_clusters: int = 10,
        n_gap_refs: int = 20,
        random_state: int = 42,
        risk_estimator: str = "ledoit_wolf",
        apply_signal: bool = True,
        **kwargs: Any,
    ):
        if risk_measure not in self.VALID_RISK_MEASURES:
            raise ValueError(f"Invalid risk_measure '{risk_measure}'.")
        if not (0.5 <= confidence_level < 1.0):
            raise ValueError("confidence_level must lie in [0.5, 1.0).")
        if linkage_method not in HRP.VALID_LINKAGE:
            raise ValueError(f"Invalid linkage_method '{linkage_method}'.")
        if distance_metric not in HRP.VALID_DISTANCES:
            raise ValueError(f"Invalid distance_metric '{distance_metric}'.")
        if isinstance(n_clusters, str) and n_clusters not in {"gap", "silhouette"}:
            raise ValueError("String n_clusters must be 'gap' or 'silhouette'.")
        if isinstance(n_clusters, int) and n_clusters < 1:
            raise ValueError("Integer n_clusters must be >= 1.")

        kwargs.setdefault("risk_estimator_params", {})
        super().__init__(risk_estimator=risk_estimator, **kwargs)

        self.name = "HERC"
        self.description = "Hierarchical Equal Risk Contribution (Raffinot, 2018) portfolio optimizer."
        self.risk_measure = risk_measure
        self.confidence_level = confidence_level
        self.linkage_method = linkage_method
        self.distance_metric = distance_metric
        self.n_clusters = n_clusters
        self.max_clusters = max_clusters
        self.n_gap_refs = n_gap_refs
        self.random_state = random_state
        self.apply_signal = apply_signal
        self.optimal_n_clusters_: Optional[int] = None

    @staticmethod
    def _within_cluster_dispersion(pair_dist: np.ndarray, labels: np.ndarray) -> float:
        wk = 0.0
        for label in np.unique(labels):
            idx = np.where(labels == label)[0]
            if len(idx) > 1:
                wk += float(pair_dist[np.ix_(idx, idx)].sum()) / (2.0 * len(idx))
        return max(wk, 1e-12)

    def _select_n_clusters(self, feat_mat: np.ndarray, obs_pair_dist: np.ndarray, link: np.ndarray) -> int:
        n = feat_mat.shape[0]
        if n <= 2:
            return 1 if n == 1 else 2
        if isinstance(self.n_clusters, int):
            return int(np.clip(self.n_clusters, 1, n))
        k_max = min(self.max_clusters, n - 1)
        if k_max < 2:
            return 1

        if self.n_clusters == "silhouette":
            best_k, best_score = 2, -np.inf
            for k in range(2, k_max + 1):
                labels = fcluster(link, t=k, criterion="maxclust")
                if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= n:
                    continue
                score = silhouette_score(obs_pair_dist, labels, metric="precomputed")
                if score > best_score:
                    best_score, best_k = score, k
            return best_k

        # Gap Statistic on matching Euclidean pairwise distances of feature coordinates
        rng = np.random.default_rng(self.random_state)
        lows, highs = feat_mat.min(axis=0), feat_mat.max(axis=0)
        gaps, sks = np.zeros(k_max, dtype=float), np.zeros(k_max, dtype=float)

        ref_dists, ref_links = [], []
        for _ in range(self.n_gap_refs):
            ref_pts = rng.uniform(lows, highs, size=feat_mat.shape)
            r_cond = pdist(ref_pts, metric="euclidean")
            ref_dists.append(squareform(r_cond))
            ref_links.append(linkage(r_cond, method=self.linkage_method))

        for k in range(1, k_max + 1):
            labels = fcluster(link, t=k, criterion="maxclust")
            log_wk = np.log(self._within_cluster_dispersion(obs_pair_dist, labels))
            ref_log_wks = np.array(
                [np.log(self._within_cluster_dispersion(rd, fcluster(rl, t=k, criterion="maxclust"))) for rd, rl in zip(ref_dists, ref_links)],
                dtype=float,
            )
            gaps[k - 1] = float(ref_log_wks.mean() - log_wk)
            sd_k = float(ref_log_wks.std(ddof=1)) if self.n_gap_refs > 1 else 0.0
            sks[k - 1] = sd_k * np.sqrt(1.0 + 1.0 / self.n_gap_refs)

        for k in range(1, k_max):
            if gaps[k - 1] >= gaps[k] - sks[k]:
                return k
        return int(np.argmax(gaps) + 1)

    def _compute_series_risk(self, ret_series: np.ndarray, var_override: Optional[float] = None) -> float:
        if self.risk_measure == "equal_weight":
            return 1.0
        if self.risk_measure == "variance":
            return max(var_override if var_override is not None else float(np.var(ret_series, ddof=1)), 1e-30)
        if self.risk_measure == "std":
            val = np.sqrt(max(var_override, 0.0)) if var_override is not None else float(np.std(ret_series, ddof=1))
            return max(float(val), 1e-30)
        if self.risk_measure in {"cvar", "cdar"}:
            if self.risk_measure == "cvar":
                vals = -ret_series
            else:
                wealth = np.concatenate([[1.0], np.cumprod(1.0 + np.clip(ret_series, -0.9999, None))])
                peaks = np.maximum.accumulate(wealth)
                vals = ((peaks - wealth) / np.maximum(peaks, 1e-12))[1:]
            v = vals[np.isfinite(vals)]
            n_v = len(v)
            if n_v == 0:
                return 1e-30
            # Exact Acerbi & Tasche (2002) / Rockafellar & Uryasev (2000) tie-exact upper CVaR/CDaR
            k_tail = (1.0 - self.confidence_level) * n_v
            s_desc = np.sort(v)[::-1]
            m_int = int(np.floor(k_tail))
            rem = k_tail - m_int
            tot = float(np.sum(s_desc[:m_int])) + (rem * float(s_desc[m_int]) if (m_int < n_v and rem > 0.0) else 0.0)
            return max(tot / max(k_tail, 1e-12), 1e-30)
        raise ValueError(f"Unsupported risk_measure: {self.risk_measure}")

    def _naive_risk_parity(self, returns_mat: np.ndarray, cov_mat: np.ndarray, indices: List[int]) -> np.ndarray:
        if self.risk_measure == "equal_weight" or len(indices) == 1:
            return np.full(len(indices), 1.0 / len(indices), dtype=float)
        risks = np.array([self._compute_series_risk(returns_mat[:, i], var_override=float(cov_mat[i, i])) for i in indices], dtype=float)
        col_stds = np.std(returns_mat[:, indices], axis=0, ddof=1) if returns_mat.shape[0] > 1 else np.ones(len(indices), dtype=float)
        max_std = max(float(np.max(col_stds)), 0.0)
        active = (col_stds > max(1e-15, 1e-10 * max_std)) & (risks > 1e-25)
        if not np.any(active):
            return np.full(len(indices), 1.0 / len(indices), dtype=float)
        inv = np.where(active, 1.0 / np.maximum(risks, 1e-30), 0.0)
        s_inv = float(inv.sum())
        return (inv / s_inv) if s_inv > 0.0 else np.full(len(indices), 1.0 / len(indices), dtype=float)

    def _cluster_portfolio_risk(self, returns_mat: np.ndarray, cov_mat: np.ndarray, indices: List[int], intra_w: np.ndarray) -> float:
        if self.risk_measure == "equal_weight":
            return 1.0
        port_var = float(intra_w.T @ cov_mat[np.ix_(indices, indices)] @ intra_w)
        if self.risk_measure in {"variance", "std"}:
            return self._compute_series_risk(np.empty(0), var_override=port_var)
        return self._compute_series_risk(returns_mat[:, indices] @ intra_w)

    @staticmethod
    def _tree_consistent_labels(link: np.ndarray, k_opt: int, raw_labels: np.ndarray) -> np.ndarray:
        """Guarantees disjoint subtree clusters even when centroid/median linkage has height inversions."""
        root: ClusterNode = to_tree(link)

        def _has_straddle(node: ClusterNode) -> bool:
            if node.is_leaf():
                return False
            lc = {int(raw_labels[i]) for i in node.get_left().pre_order()}
            rc = {int(raw_labels[i]) for i in node.get_right().pre_order()}
            if lc != rc and bool(lc & rc):
                return True
            return _has_straddle(node.get_left()) or _has_straddle(node.get_right())

        if not _has_straddle(root):
            return raw_labels

        # Top-down topological partition into k_opt disjoint subtrees by latest merge order (node.id)
        subtrees: List[ClusterNode] = [root]
        while len(subtrees) < k_opt:
            splittable = [idx for idx, nd in enumerate(subtrees) if not nd.is_leaf()]
            if not splittable:
                break
            best_pos = max(splittable, key=lambda idx: subtrees[idx].id)
            chosen = subtrees.pop(best_pos)
            subtrees.extend([chosen.get_left(), chosen.get_right()])

        clean_labels = np.zeros(len(raw_labels), dtype=int)
        for cid, nd in enumerate(subtrees, start=1):
            for leaf_idx in nd.pre_order():
                clean_labels[leaf_idx] = cid
        return clean_labels

    def _compute_estimators(self, returns: pd.DataFrame) -> Dict[str, Any]:
        clean_ret_all = RiskMetrics._clean_complete_panel(returns).sort_index()
        all_assets = clean_ret_all.columns.tolist()
        col_stds = clean_ret_all.std(axis=0, ddof=1) if len(clean_ret_all) > 1 else pd.Series(1.0, index=all_assets)
        max_std = float(col_stds.max()) if len(col_stds) > 0 else 0.0
        active_mask = col_stds > max(1e-15, 1e-10 * max_std)
        if self.risk_measure != "equal_weight" and 0 < int(active_mask.sum()) < len(all_assets):
            clean_ret = clean_ret_all.loc[:, active_mask]
        else:
            clean_ret = clean_ret_all
        assets = clean_ret.columns.tolist()
        try:
            risk_func = getattr(RiskMetrics, self.risk_estimator)
        except AttributeError as exc:
            raise ValueError(f"RiskMetrics has no method named '{self.risk_estimator}'.") from exc
        cov_df = HRP._regularize_cov(risk_func(clean_ret, **self.risk_estimator_params))
        corr_df = HRP._cov_to_corr(cov_df)

        c = corr_df.to_numpy(dtype=float)
        if self.distance_metric == "angular":
            feat_mat = np.sqrt(np.maximum(0.5 * (1.0 - c), 0.0))
        elif self.distance_metric == "abs_angular":
            feat_mat = np.sqrt(np.maximum(1.0 - np.abs(c), 0.0))
        else:
            feat_mat = np.sqrt(np.maximum(1.0 - c ** 2, 0.0))
        feat_mat = 0.5 * (feat_mat + feat_mat.T)
        np.fill_diagonal(feat_mat, 0.0)

        if len(assets) == 1:
            link, labels, k_opt = None, np.array([1]), 1
        else:
            obs_cond = pdist(feat_mat, metric="euclidean")
            obs_pair_dist = squareform(obs_cond)
            link = linkage(obs_cond, method=self.linkage_method)
            k_opt = self._select_n_clusters(feat_mat, obs_pair_dist, link)
            raw_labels = fcluster(link, t=k_opt, criterion="maxclust")
            labels = self._tree_consistent_labels(link, k_opt, raw_labels)
            k_opt = int(len(np.unique(labels)))

        self.optimal_n_clusters_ = k_opt
        return {
            "all_assets": all_assets,
            "assets": assets,
            "returns": clean_ret,
            "cov_matrix": cov_df,
            "corr_matrix": corr_df,
            "linkage": link,
            "cluster_labels": labels,
            "n_clusters": k_opt,
        }

    def _compute_weights(self, estimators: Dict[str, Any], signals: Optional[pd.Series], current_weights: Optional[pd.Series]) -> pd.Series:
        all_assets: List[str] = estimators.get("all_assets", estimators["assets"])
        assets: List[str] = estimators["assets"]
        returns_mat = estimators["returns"].to_numpy(dtype=float)
        cov_mat = estimators["cov_matrix"].to_numpy(dtype=float)
        link = estimators["linkage"]
        labels = estimators["cluster_labels"]
        n = len(assets)

        if n == 1:
            herc_w = pd.Series([1.0], index=assets, dtype=float)
        else:
            unique_clusters = np.unique(labels)
            cluster_members, intra_weights, cluster_risks = {}, {}, {}
            for cid in unique_clusters:
                m = np.where(labels == cid)[0].tolist()
                cluster_members[int(cid)] = m
                w_in = self._naive_risk_parity(returns_mat, cov_mat, m)
                intra_weights[int(cid)] = w_in
                cluster_risks[int(cid)] = self._cluster_portfolio_risk(returns_mat, cov_mat, m, w_in)

            root: ClusterNode = to_tree(link)

            def _subtree_allocation(node: ClusterNode):
                cl_set = {int(labels[i]) for i in node.pre_order()}
                if len(cl_set) == 1:
                    cid = next(iter(cl_set))
                    return cluster_members[cid], intra_weights[cid].copy(), cluster_risks[cid], 1

                idx_l, w_l, rl, nl = _subtree_allocation(node.get_left())
                idx_r, w_r, rr, nr = _subtree_allocation(node.get_right())

                if self.risk_measure == "equal_weight":
                    al = float(nl) / float(nl + nr)
                elif self.risk_measure in {"std", "cvar", "cdar"}:
                    if rl <= 0.0 and rr <= 0.0:
                        al = float(nl) / float(nl + nr)
                    elif rl <= 0.0:
                        al = 0.0
                    elif rr <= 0.0:
                        al = 1.0
                    else:
                        inv_l = np.sqrt(float(nl)) / rl
                        inv_r = np.sqrt(float(nr)) / rr
                        al = float(inv_l / (inv_l + inv_r))
                else:
                    al = 0.5 if (rl + rr) <= 0.0 else float(rr / (rl + rr))

                idx_comb = idx_l + idx_r
                w_comb = np.concatenate([al * w_l, (1.0 - al) * w_r])
                r_comb = self._cluster_portfolio_risk(returns_mat, cov_mat, idx_comb, w_comb)
                return idx_comb, w_comb, r_comb, nl + nr

            if len(unique_clusters) == 1:
                only_cid = int(unique_clusters[0])
                idx_all, w_all = cluster_members[only_cid], intra_weights[only_cid]
            else:
                idx_all, w_all, _, _ = _subtree_allocation(root)

            w_arr = np.zeros(n, dtype=float)
            w_arr[idx_all] = w_all
            herc_w = pd.Series(w_arr / w_arr.sum() if w_arr.sum() > 0 else np.full(n, 1.0 / n), index=assets, dtype=float)

        if self.apply_signal and signals is not None:
            sig = signals.reindex(assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            target = sig * herc_w
            out = target if target.abs().sum() > 0.0 else pd.Series(0.0, index=assets, dtype=float)
            return out.reindex(all_assets, fill_value=0.0)
        return herc_w.reindex(all_assets, fill_value=0.0)
