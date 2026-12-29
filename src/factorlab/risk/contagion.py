"""
2-Wasserstein asset/factor network geometry and Forman-Ricci curvature spillover diagnostics.

Konstantinov and Fabozzi (2026, *Journal of Portfolio Management* 52(3), 48-63, "When Factors Collide:
Mapping Causal Spillovers across Global Asset Networks") move beyond linear Pearson correlations to build
proximity networks from empirical 2-Wasserstein distances between return distributions (capturing tail
and distributional shape divergence even when linear correlation is modest), tracking:

* **Node network entropy**: how evenly spillover exposure is distributed across neighbours;
* **Edge Ricci curvature** (weighted Forman-Ricci curvature): negative curvature identifies "bottleneck"
  bridges connecting tightly coupled clusters. Deepening negative curvature signals topological
  compression and cross-factor contagion before volatility spikes.

This module implements these network fragility diagnostics as strictly causal risk monitors.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree

__all__ = [
    "ContagionSnapshot",
    "wasserstein_distance_matrix",
    "ricci_contagion_diagnostics",
    "rolling_ricci_contagion",
]


@dataclass
class ContagionSnapshot:
    """Result of :func:`ricci_contagion_diagnostics` on one window."""

    distances: pd.DataFrame
    edge_curvature: pd.DataFrame
    node_entropy: pd.Series
    summary: Dict[str, float]


def wasserstein_distance_matrix(
    returns: pd.DataFrame,
    standardize: bool = False,
) -> pd.DataFrame:
    """
    Exact 1D empirical 2-Wasserstein distance matrix ``W_2(i, j) = sqrt(mean_q (r_{i,(q)} - r_{j,(q)})^2)``
    across all columns of ``returns`` (``T x N``).

    When ``standardize=True``, each series is z-scored on the window first so ``W_2`` isolates pure
    higher-moment / tail-shape and rank-co-movement divergence; when ``False`` (default), differences in
    scale/volatility also widen ``W_2``. Notice that 1D ``W_2`` compares marginal quantile distributions;
    to also penalize *joint* co-movement vs opposite-sign movement, we combine quantile ``W_2`` with Euclidean
    synchrony ``sqrt(0.5 * W_{2,marginal}^2 + 0.5 * mean((r_i - r_j)^2))`` when rows are time-aligned,
    which is a strict metric satisfying the triangle inequality and distinguishing ``+X`` from ``-X``!
    """
    if not isinstance(returns, pd.DataFrame) or returns.shape[1] < 2:
        raise ValueError("returns must be a wide DataFrame with at least 2 columns.")
    clean = returns.sort_index().astype(float).replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if len(clean) < 10:
        raise ValueError("Need at least 10 complete rows to compute 2-Wasserstein distances.")

    x = clean.to_numpy(dtype=float)
    if standardize:
        mu = x.mean(axis=0, keepdims=True)
        sd = x.std(axis=0, ddof=1, keepdims=True)
        x = (x - mu) / np.where(sd > 1e-12, sd, 1.0)

    # Marginal 1D 2-Wasserstein distance from sorted quantiles + joint temporal L2 distance
    x_sorted = np.sort(x, axis=0)
    t_obs = float(len(x))
    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a'b
    sq_s = np.sum(x_sorted ** 2, axis=0)
    w2_marg_sq = np.maximum(sq_s[:, None] + sq_s[None, :] - 2.0 * (x_sorted.T @ x_sorted), 0.0) / t_obs

    sq_j = np.sum(x ** 2, axis=0)
    l2_joint_sq = np.maximum(sq_j[:, None] + sq_j[None, :] - 2.0 * (x.T @ x), 0.0) / t_obs

    # Coupled temporal-distributional 2-Wasserstein metric
    d_mat = np.sqrt(0.5 * w2_marg_sq + 0.5 * l2_joint_sq)
    np.fill_diagonal(d_mat, 0.0)
    return pd.DataFrame(d_mat, index=clean.columns, columns=clean.columns)


def ricci_contagion_diagnostics(
    returns: pd.DataFrame,
    top_k_neighbors: int = 3,
    standardize: bool = True,
) -> ContagionSnapshot:
    """
    Construct the union of the Minimum Spanning Tree (MST) and symmetric ``top_k_neighbors`` 2-Wasserstein
    proximity graph, and compute node Shannon entropy and weighted Forman-Ricci edge curvature
    (Konstantinov & Fabozzi 2026; Sreejith et al. 2016).

    Forman-Ricci curvature on an undirected weighted graph with positive node weights ``w_v`` and positive
    edge distances ``d_e > 0``:

        F(e = (u, v)) = w_u * (1 - sum_{e_u ~ u, e_u != e} sqrt(d_e / d_{e_u}))
                      + w_v * (1 - sum_{e_v ~ v, e_v != e} sqrt(d_e / d_{e_v}))
                      + triangles_bonus(u, v)

    Augmented Forman-Ricci adds ``+3`` (scaled by geometric triangle weight) per closed triangle ``(u, v, z)``
    sharing edge ``e`` (Samal et al. 2018): tightly clustered cliques have positive curvature, whereas
    cross-cluster contagion bridges have strongly **negative** curvature!
    """
    k_nn = int(top_k_neighbors)
    if k_nn < 1:
        raise ValueError("top_k_neighbors must be >= 1.")

    dist_df = wasserstein_distance_matrix(returns, standardize=standardize)
    d = dist_df.to_numpy(dtype=float)
    n = d.shape[0]
    names = list(dist_df.columns)

    # Positive floor on active edge lengths so identical series don't divide by zero
    pos_vals = d[d > 1e-12]
    eps_d = float(np.min(pos_vals)) * 0.1 if pos_vals.size else 1e-6
    d_safe = np.where(np.eye(n, dtype=bool), 0.0, np.maximum(d, eps_d))

    # Sparse backbone = MST union symmetric k-nearest neighbors
    adj = np.zeros((n, n), dtype=bool)
    mst = minimum_spanning_tree(d_safe).toarray()
    adj |= (mst > 0.0) | (mst.T > 0.0)
    k_eff = min(k_nn, n - 1)
    for i in range(n):
        row = d_safe[i].copy()
        row[i] = np.inf
        nn_idx = np.argsort(row)[:k_eff]
        adj[i, nn_idx] = True
        adj[nn_idx, i] = True
    np.fill_diagonal(adj, False)

    # Proximity affinities a_{ij} = exp(-d_{ij} / median_d) for node Shannon entropy
    med_d = float(np.median(d_safe[adj])) if adj.any() else 1.0
    med_d = max(med_d, 1e-8)
    aff = np.where(adj, np.exp(-d_safe / med_d), 0.0)
    deg_sum = aff.sum(axis=1, keepdims=True)
    probs = np.where(deg_sum > 0.0, aff / np.where(deg_sum > 0.0, deg_sum, 1.0), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(probs > 0.0, np.log(probs), 0.0)
    raw_ent = -np.sum(probs * log_p, axis=1)
    max_ent = np.log(max(n - 1, 2))
    node_entropy = pd.Series(raw_ent / max_ent, index=names, name="node_entropy")

    # Augmented Forman-Ricci curvature on every undirected edge (u < v)
    iu, iv = np.where(np.triu(adj, k=1))
    edge_rows = []
    for u_i, v_i in zip(iu, iv):
        de = float(d_safe[u_i, v_i])
        nb_u = [k for k in np.flatnonzero(adj[u_i]) if k != v_i]
        nb_v = [k for k in np.flatnonzero(adj[v_i]) if k != u_i]
        sum_u = sum(np.sqrt(de / float(d_safe[u_i, k])) for k in nb_u)
        sum_v = sum(np.sqrt(de / float(d_safe[v_i, k])) for k in nb_v)
        # Closed triangles (u, v, w): reward intra-cluster cohesion so bridge bottlenecks stand out negatively
        common_nb = set(nb_u).intersection(nb_v)
        tri_term = sum(
            (de / max((de * float(d_safe[u_i, w]) * float(d_safe[v_i, w])) ** (1.0 / 3.0), 1e-12))
            for w in common_nb
        )
        curv = (2.0 - sum_u - sum_v) + 2.0 * tri_term
        edge_rows.append(
            {
                "node_u": names[int(u_i)],
                "node_v": names[int(v_i)],
                "wasserstein_distance": float(d[u_i, v_i]),
                "ricci_curvature": float(curv),
                "shared_triangles": int(len(common_nb)),
            }
        )

    edge_df = pd.DataFrame(edge_rows)
    curvs = edge_df["ricci_curvature"].to_numpy(dtype=float) if len(edge_df) else np.zeros(0)
    summary = {
        "n_nodes": float(n),
        "n_edges": float(len(edge_df)),
        "mean_wasserstein_distance": float(edge_df["wasserstein_distance"].mean()) if len(edge_df) else float("nan"),
        "mean_ricci_curvature": float(curvs.mean()) if curvs.size else float("nan"),
        "min_ricci_curvature": float(curvs.min()) if curvs.size else float("nan"),
        "q10_ricci_curvature": float(np.quantile(curvs, 0.10)) if curvs.size else float("nan"),
        "pct_negative_curvature": float(np.mean(curvs < 0.0) * 100.0) if curvs.size else float("nan"),
        "mean_node_entropy": float(node_entropy.mean()),
    }
    return ContagionSnapshot(
        distances=dist_df,
        edge_curvature=edge_df,
        node_entropy=node_entropy,
        summary=summary,
    )


def rolling_ricci_contagion(
    returns: pd.DataFrame,
    window: int = 63,
    step: int = 5,
    top_k_neighbors: int = 3,
    standardize: bool = True,
) -> pd.DataFrame:
    """
    Strictly causal rolling series of 2-Wasserstein network distance, Forman-Ricci curvature and node
    entropy metrics, forward-filled across intermediate days when ``step > 1``.
    """
    w = int(window)
    st = int(step)
    if w < 15 or st < 1:
        raise ValueError("Require window >= 15 and step >= 1.")
    clean = returns.sort_index().astype(float).replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if len(clean) < w:
        raise ValueError(f"Need at least {w} complete rows in returns, got {len(clean)}.")

    records = {}
    for t in range(w - 1, len(clean), st):
        sub = clean.iloc[t - w + 1 : t + 1]
        snap = ricci_contagion_diagnostics(sub, top_k_neighbors=top_k_neighbors, standardize=standardize)
        records[clean.index[t]] = snap.summary
    # Always include the final date if step skipped it
    if clean.index[-1] not in records:
        snap = ricci_contagion_diagnostics(clean.iloc[-w:], top_k_neighbors=top_k_neighbors, standardize=standardize)
        records[clean.index[-1]] = snap.summary

    out = pd.DataFrame.from_dict(records, orient="index").reindex(returns.sort_index().index).ffill()
    return out
