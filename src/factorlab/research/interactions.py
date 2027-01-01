"""
Smooth Rank-Interaction Persistence Screening & Specification LASSO (S-LASSO).

References
----------
* Dong, C., Huang, S., Li, Z., & Linton, O. (2026).
  "Specification LASSO: Separating Linear, Nonlinear, and Interaction Effects in Cross-Sectional Return Prediction."
  *Journal of Business & Economic Statistics* (``arXiv:2611.03391``).
* "Analytical Persistence and Turnover of Smooth Rank Factor Interactions vs Boolean Splits"
  (``arXiv:2611.09834``, November 2026).
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, RegressorMixin

from factorlab.factors.library.equity._wide import cs_rank
from factorlab.research.factor_combination import _Grid, _forward_log_return, _rank_cube, _signs

__all__ = [
    "rank_interaction_persistence",
    "SpecificationLasso",
    "SLassoRegressor",
    "slasso_interaction_combination",
]


def _cross_sectional_autocorr(mat: np.ndarray, member: np.ndarray, lag_bars: int = 1) -> float:
    """Mean cross-sectional correlation between ``mat[t]`` and ``mat[t - lag_bars]`` across active universe rows."""
    n_dates = mat.shape[0]
    if n_dates <= lag_bars:
        return float("nan")
    corrs: List[float] = []
    for t in range(lag_bars, n_dates):
        ok = member[t] & member[t - lag_bars] & np.isfinite(mat[t]) & np.isfinite(mat[t - lag_bars])
        if int(ok.sum()) < 4:
            continue
        a = mat[t, ok] - float(np.mean(mat[t, ok]))
        b = mat[t - lag_bars, ok] - float(np.mean(mat[t - lag_bars, ok]))
        da = float(np.linalg.norm(a))
        db = float(np.linalg.norm(b))
        if da > 1e-12 and db > 1e-12:
            corrs.append(float(np.dot(a, b) / (da * db)))
    return float(np.mean(corrs)) if corrs else float("nan")


def _implied_ls_oneway_turnover(mat: np.ndarray, member: np.ndarray, step: int = 1) -> float:
    """
    Mean one-way turnover ``0.5 * sum_i |w_{t, i} - w_{t - step, i}|`` of the unit-gross dollar-neutral
    characteristic-weighted portfolio ``w_{t, i} = z_{t, i} / sum_m |z_{t, m}|``.
    """
    n_dates, n_assets = mat.shape
    if n_dates <= step:
        return float("nan")
    weights = np.zeros((n_dates, n_assets), dtype=float)
    valid_day = np.zeros(n_dates, dtype=bool)
    for t in range(n_dates):
        ok = member[t] & np.isfinite(mat[t])
        if int(ok.sum()) < 4:
            continue
        z = mat[t, ok] - float(np.mean(mat[t, ok]))
        gross = float(np.sum(np.abs(z)))
        if gross > 1e-12:
            weights[t, ok] = z / gross
            valid_day[t] = True

    turns: List[float] = []
    for t in range(step, n_dates):
        if valid_day[t] and valid_day[t - step]:
            turns.append(0.5 * float(np.sum(np.abs(weights[t] - weights[t - step]))))
    return float(np.mean(turns)) if turns else float("nan")


def rank_interaction_persistence(
    factors: pd.DataFrame,
    universe: Optional[pd.Series] = None,
    signs: Optional[Mapping[str, int]] = None,
    horizon: int = 21,
    cost_bps: float = 15.0,
    max_annual_cost_drag: float = 0.035,
    boolean_quantile: float = 0.25,
    ann_factor: int = 252,
) -> pd.DataFrame:
    """
    Analytical and empirical persistence & turnover diagnostic for smooth rank interactions vs Boolean
    double-sort threshold rules (``arXiv:2611.09834``).

    For every factor pair ``(j, k)``, compares:
      * **Smooth centered rank interaction:** ``I^{smooth}_{t, i} = 4 * r_{t, i, j} * r_{t, i, k} in [-1, +1]``
      * **Boolean quantile double-sort interaction:** 4-corner threshold portfolio with cutoff
        ``tau = 0.5 - boolean_quantile`` (default top/bottom quartile ``boolean_quantile = 0.25`` -> ``|r| >= 0.25``),
        long concordant extreme corners ``(+1)`` and short discordant extreme corners ``(-1)``.

    Boolean double-sort thresholds suffer severe boundary chatter whenever either parent characteristic crosses
    the quantile cutoff ``+/- tau``, inflating turnover even for persistent characteristics. Smooth centered rank
    products weight stocks continuously without hard entry/exit cliffs and preserve analytical product persistence
    ``rho_{1, j} * rho_{1, k}``.

    Returns
    -------
    pd.DataFrame
        Sorted by ``annual_cost_drag`` ascending, with columns:
        ``["factor_a", "factor_b", "ac1_a", "ac1_b", "cs_corr", "analytic_ac1", "smooth_ac1",
        "smooth_ac_horizon", "boolean_ac1", "smooth_turnover_1d", "boolean_turnover_1d",
        "turnover_reduction_pct", "smooth_turnover_horizon", "annual_cost_drag", "cost_viable"]``.
    """
    cols_out = [
        "factor_a",
        "factor_b",
        "ac1_a",
        "ac1_b",
        "cs_corr",
        "analytic_ac1",
        "smooth_ac1",
        "smooth_ac_horizon",
        "boolean_ac1",
        "smooth_turnover_1d",
        "boolean_turnover_1d",
        "turnover_reduction_pct",
        "smooth_turnover_horizon",
        "annual_cost_drag",
        "cost_viable",
    ]
    if factors.shape[1] < 2:
        return pd.DataFrame(columns=cols_out)
    bq = float(boolean_quantile)
    if (not np.isfinite(bq)) or bq <= 0.0 or bq > 0.5:
        raise ValueError(f"boolean_quantile must lie in (0, 0.5], got {boolean_quantile!r}.")
    cutoff = 0.5 - bq
    horizon = max(int(horizon), 1)
    grid = _Grid(factors.index)
    member = grid.flags(universe)
    sign_vec = _signs(factors.columns, signs)
    cube = _rank_cube(factors, grid, member, sign_vec)
    n_dates, _, n_factors = cube.shape
    names = [str(c) for c in factors.columns]

    parent_ac1 = [_cross_sectional_autocorr(cube[:, :, j], member, lag_bars=1) for j in range(n_factors)]
    rebal_per_year = float(ann_factor) / float(horizon)
    one_way_rate = float(cost_bps) * 1e-4

    rows: List[Dict[str, Any]] = []
    for j in range(n_factors):
        rj = cube[:, :, j]
        for k in range(j + 1, n_factors):
            rk = cube[:, :, k]
            both_ok = member & np.isfinite(rj) & np.isfinite(rk)

            # Average cross-sectional Spearman correlation between parent ranks
            cs_list: List[float] = []
            for t in range(n_dates):
                m_t = both_ok[t]
                if int(m_t.sum()) >= 4:
                    aj = rj[t, m_t] - float(np.mean(rj[t, m_t]))
                    ak = rk[t, m_t] - float(np.mean(rk[t, m_t]))
                    nj, nk = float(np.linalg.norm(aj)), float(np.linalg.norm(ak))
                    if nj > 1e-12 and nk > 1e-12:
                        cs_list.append(float(np.dot(aj, ak) / (nj * nk)))
            rho_cs = float(np.mean(cs_list)) if cs_list else 0.0

            smooth = np.where(both_ok, 4.0 * rj * rk, np.nan)
            # 4-corner Boolean quantile double-sort interaction (+1 concordant tail corners, -1 discordant corners, 0 middle)
            sj = np.where(rj >= cutoff, 1.0, np.where(rj <= -cutoff, -1.0, 0.0))
            sk = np.where(rk >= cutoff, 1.0, np.where(rk <= -cutoff, -1.0, 0.0))
            boolean = np.where(both_ok, sj * sk, np.nan)

            ac1_j, ac1_k = parent_ac1[j], parent_ac1[k]
            if np.isfinite(ac1_j) and np.isfinite(ac1_k):
                analytic = float(
                    (ac1_j * ac1_k + (rho_cs ** 2) * 1.0) / (1.0 + rho_cs ** 2)
                )
            else:
                analytic = float("nan")

            sm_ac1 = _cross_sectional_autocorr(smooth, both_ok, lag_bars=1)
            sm_ach = _cross_sectional_autocorr(smooth, both_ok, lag_bars=min(horizon, max(1, n_dates - 1)))
            bo_ac1 = _cross_sectional_autocorr(boolean, both_ok, lag_bars=1)

            sm_t1 = _implied_ls_oneway_turnover(smooth, both_ok, step=1)
            bo_t1 = _implied_ls_oneway_turnover(boolean, both_ok, step=1)
            sm_th = _implied_ls_oneway_turnover(smooth, both_ok, step=min(horizon, max(1, n_dates - 1)))

            red_pct = (
                100.0 * (1.0 - sm_t1 / bo_t1)
                if (np.isfinite(sm_t1) and np.isfinite(bo_t1) and bo_t1 > 1e-12)
                else 0.0
            )
            # Round-trip turnover per rebalance is 2 * one-way turnover
            ann_drag = float(2.0 * sm_th * one_way_rate * rebal_per_year) if np.isfinite(sm_th) else float("inf")
            viable = bool(np.isfinite(ann_drag) and ann_drag <= float(max_annual_cost_drag))

            rows.append(
                {
                    "factor_a": names[j],
                    "factor_b": names[k],
                    "ac1_a": ac1_j,
                    "ac1_b": ac1_k,
                    "cs_corr": rho_cs,
                    "analytic_ac1": analytic,
                    "smooth_ac1": sm_ac1,
                    "smooth_ac_horizon": sm_ach,
                    "boolean_ac1": bo_ac1,
                    "smooth_turnover_1d": sm_t1,
                    "boolean_turnover_1d": bo_t1,
                    "turnover_reduction_pct": red_pct,
                    "smooth_turnover_horizon": sm_th,
                    "annual_cost_drag": ann_drag,
                    "cost_viable": viable,
                }
            )

    out = pd.DataFrame(rows, columns=cols_out)
    if not out.empty:
        out = out.sort_values(["annual_cost_drag", "smooth_ac1"], ascending=[True, False]).reset_index(drop=True)
    return out


class SpecificationLasso(BaseEstimator, RegressorMixin):
    """
    Specification LASSO (``S-LASSO``) separating Linear Main Effects, Orthogonal Nonlinear Univariate Effects,
    and Smooth Pairwise Rank Interactions (Dong, Huang, Li & Linton, *JBES* 2026, ``arXiv:2611.03391``).

    Constructs an orthogonally decomposed dictionary over centered rank features ``u_j in [-0.5, +0.5]``:

    1. **Linear Main Effects:** ``phi_1(u_j) = sqrt(12) * u_j``.
    2. **Orthogonal Nonlinear Univariate Groups:** shifted Legendre degree-2 and degree-3 basis functions
       ``[phi_2(u_j), phi_3(u_j)]``, Gram-Schmidt residualized on the training sample against ``[1, phi_1(u_j)]``
       so linear signals have **exact zero leakage** into nonlinear univariate groups.
    3. **Orthogonal Smooth Pairwise Rank Interactions:** ``psi_{j, k}(u) = 12 * u_j * u_k``, residualized on the
       training sample against ``[1, phi_1(u_j), phi_1(u_k)]`` so linear main effects never masquerade as
       interactions.

    Estimation follows the two-step Adaptive Group LASSO of Dong et al. (2026):
      * **Step 1:** Consistent ridge-stabilized preliminary fit ``beta_init`` across the full specification basis.
      * **Step 2:** Block Coordinate Descent Adaptive Group LASSO with adaptive weights
        ``w_g proportional to (||beta_init_g||_2 / sqrt(|g|) + eps)^{-adaptive_gamma}`` (plus optional turnover
        multipliers), selecting regularization ``alpha`` either automatically via ``BIC`` (``alpha="bic"``) or
        at a user-fixed ``alpha > 0``.

    Parameters
    ----------
    alpha : float or "bic", default "bic"
        Adaptive Group LASSO penalty. ``"bic"`` evaluates a 16-point logarithmic regularization path with
        warm starts and selects the model minimizing Schwarz BIC.
    init_ridge : float, default 0.05
        Dimensionless ridge penalty in Step 1 used to compute adaptive weights ``w_g``.
    adaptive_gamma : float, default 1.5
        Exponent ``gamma > 0`` on inverse Step-1 group norms ``||beta_init_g||_2^{-gamma}``.
    include_nonlinear : bool, default True
        Include 2-D degree-(2, 3) orthogonal nonlinear univariate specification groups.
    include_interactions : bool, default True
        Include smooth pairwise rank interactions ``12 * u_j * u_k``.
    max_interactions : int or None, default 60
        When the number of candidate pairs ``K * (K - 1) / 2`` exceeds ``max_interactions``, retains the top
        ``max_interactions`` pairs ranked by marginal training correlation (or explicit ``interaction_pairs``).
    interaction_pairs : sequence of (int or str, int or str), optional
        Optional pre-screened list of allowed pairwise interactions (for example cost-viable pairs from
        :func:`rank_interaction_persistence`).
    nonlinear_penalty_mult : float, default 1.15
        Hierarchical parsimony multiplier ``>= 1.0`` on nonlinear univariate groups.
    interaction_penalty_mult : float, default 1.25
        Hierarchical parsimony multiplier ``>= 1.0`` on pairwise interaction terms.
    auto_rank : bool, default True
        Map raw unbounded features onto ``[-0.5, +0.5]`` using training empirical quantiles when inputs are not
        already bounded in ``[-0.55, +0.55]``.
    max_iter : int, default 150
        Maximum block coordinate descent sweeps per ``alpha``.

    Attributes
    ----------
    selected_linear_ : list of str
        Input features with non-zero linear main effects.
    selected_nonlinear_ : list of str
        Input features with non-zero nonlinear univariate specification ``||beta_{nonlin, j}||_2 > 0``.
    selected_interactions_ : list of (str, str)
        Selected smooth pairwise interaction tuples ``(feature_a, feature_b)``.
    specification_table_ : pd.DataFrame
        Full specification audit table across all linear, nonlinear, and interaction groups.
    """

    def __init__(
        self,
        alpha: Union[float, str] = "bic",
        init_ridge: float = 0.05,
        adaptive_gamma: float = 1.5,
        include_nonlinear: bool = True,
        include_interactions: bool = True,
        max_interactions: Optional[int] = 60,
        interaction_pairs: Optional[Sequence[Tuple[Any, Any]]] = None,
        nonlinear_penalty_mult: float = 1.15,
        interaction_penalty_mult: float = 1.25,
        auto_rank: bool = True,
        max_iter: int = 150,
    ):
        self.alpha = alpha
        self.init_ridge = init_ridge
        self.adaptive_gamma = adaptive_gamma
        self.include_nonlinear = include_nonlinear
        self.include_interactions = include_interactions
        self.max_interactions = max_interactions
        self.interaction_pairs = interaction_pairs
        self.nonlinear_penalty_mult = nonlinear_penalty_mult
        self.interaction_penalty_mult = interaction_penalty_mult
        self.auto_rank = auto_rank
        self.max_iter = max_iter

    def _to_centered_ranks_fit(self, X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = [str(c) for c in X.columns]
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            arr = X.to_numpy(dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
            if arr.ndim == 1:
                arr = arr[:, None]
            self.feature_names_ = [f"x{j}" for j in range(arr.shape[1])]
        if arr.ndim != 2 or arr.shape[0] < 8 or arr.shape[1] < 1:
            raise ValueError("SpecificationLasso requires a 2-D X with at least 8 rows and 1 column.")

        n, d = arr.shape
        self.n_features_in_ = d
        finite = np.isfinite(arr)
        finite_vals = arr[finite]
        already_rank = finite_vals.size > 0 and float(np.nanmin(arr)) >= -0.55 and float(np.nanmax(arr)) <= 0.55

        self._apply_ecdf_ = bool(self.auto_rank) and (not already_rank)
        self._ecdf_knots_: List[np.ndarray] = []

        u = np.zeros((n, d), dtype=float)
        for j in range(d):
            col_f = finite[:, j]
            if not np.any(col_f):
                self._ecdf_knots_.append(np.array([0.0], dtype=float))
                continue
            vals = arr[col_f, j]
            if self._apply_ecdf_:
                sorted_v = np.sort(vals)
                if sorted_v.size > 512:
                    q_grid = np.linspace(0.0, 1.0, 512)
                    knots = np.quantile(sorted_v, q_grid)
                else:
                    knots = sorted_v
                self._ecdf_knots_.append(knots)
                r = (rankdata(vals, method="average") - 0.5) / float(vals.size) - 0.5
                u[col_f, j] = r
            else:
                self._ecdf_knots_.append(np.array([0.0], dtype=float))
                u[col_f, j] = np.clip(vals, -0.5, 0.5)
        return u

    def _to_centered_ranks_predict(self, X: Any) -> np.ndarray:
        arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got shape {arr.shape}.")
        n, d = arr.shape
        finite = np.isfinite(arr)
        u = np.zeros((n, d), dtype=float)
        for j in range(d):
            col_f = finite[:, j]
            if not np.any(col_f):
                continue
            vals = arr[col_f, j]
            if self._apply_ecdf_:
                knots = self._ecdf_knots_[j]
                if knots.size <= 1:
                    u[col_f, j] = 0.0
                else:
                    left = np.searchsorted(knots, vals, side="left")
                    right = np.searchsorted(knots, vals, side="right")
                    mid = 0.5 * (left + right)
                    u[col_f, j] = np.clip(mid / float(knots.size) - 0.5, -0.5, 0.5)
            else:
                u[col_f, j] = np.clip(vals, -0.5, 0.5)
        return u

    def _resolve_candidate_pairs(self, u: np.ndarray, yc: np.ndarray) -> List[Tuple[int, int]]:
        d = self.n_features_in_
        if (not bool(self.include_interactions)) or d < 2:
            return []
        name_to_idx = {name: i for i, name in enumerate(self.feature_names_)}
        if self.interaction_pairs is not None:
            pairs: List[Tuple[int, int]] = []
            seen = set()
            for a, b in self.interaction_pairs:
                ia = name_to_idx[str(a)] if isinstance(a, str) or str(a) in name_to_idx else int(a)
                ib = name_to_idx[str(b)] if isinstance(b, str) or str(b) in name_to_idx else int(b)
                if ia == ib:
                    continue
                pair = (min(ia, ib), max(ia, ib))
                if 0 <= pair[0] < pair[1] < d and pair not in seen:
                    seen.add(pair)
                    pairs.append(pair)
            return pairs

        all_pairs = [(j, k) for j in range(d) for k in range(j + 1, d)]
        if self.max_interactions is None or len(all_pairs) <= int(self.max_interactions):
            return all_pairs

        # Marginal correlation screen on residualized smooth rank products 12 * u_j * u_k
        scores = []
        y_norm = max(float(np.linalg.norm(yc)), 1e-12)
        for j, k in all_pairs:
            prod = 12.0 * u[:, j] * u[:, k]
            prod_c = prod - float(np.mean(prod))
            pn = float(np.linalg.norm(prod_c))
            corr = abs(float(np.dot(prod_c, yc))) / (pn * y_norm) if pn > 1e-12 else 0.0
            scores.append(corr)
        top_idx = np.argsort(scores)[-int(self.max_interactions) :]
        return [all_pairs[int(i)] for i in sorted(top_idx)]

    def _build_orthogonal_dictionary_fit(
        self,
        u: np.ndarray,
        yc: np.ndarray,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Builds orthonormalized specification blocks ``D`` where within every group ``g``,
        ``(1 / n) D_g' D_g = I_{|g|}``, and nonlinear/interaction columns are Gram-Schmidt orthogonalized
        against their parent linear main effects using stored training regression coefficients.
        """
        n, d = u.shape
        blocks: List[np.ndarray] = []
        groups_meta: List[Dict[str, Any]] = []
        col_cursor = 0

        # 1) Linear main effects: phi_1(u_j) = sqrt(12) * (u_j - mean(u_j))
        self._lin_means_ = np.mean(u, axis=0)
        self._lin_scales_ = np.ones(d, dtype=float)
        phi1_mat = np.zeros((n, d), dtype=float)
        for j in range(d):
            v = np.sqrt(12.0) * (u[:, j] - self._lin_means_[j])
            rms = float(np.sqrt(np.mean(v ** 2)))
            sc = rms if rms > 1e-10 else 1.0
            self._lin_scales_[j] = sc
            col = v / sc if rms > 1e-10 else np.zeros(n, dtype=float)
            phi1_mat[:, j] = col
            blocks.append(col[:, None])
            groups_meta.append(
                {
                    "kind": "linear",
                    "term": self.feature_names_[j],
                    "feat_idx": (j,),
                    "cols": slice(col_cursor, col_cursor + 1),
                    "size": 1,
                    "mult": 1.0,
                }
            )
            col_cursor += 1

        # 2) Orthogonal nonlinear univariate groups: degree-2 and degree-3 shifted Legendre residualized on [1, phi_1]
        self._nl_params_: List[Dict[str, Any]] = []
        if bool(self.include_nonlinear):
            ones = np.ones((n, 1), dtype=float)
            for j in range(d):
                uj = u[:, j]
                raw_nl = np.column_stack(
                    [
                        np.sqrt(180.0) * (uj ** 2 - 1.0 / 12.0),
                        np.sqrt(2800.0) * (uj ** 3 - 0.15 * uj),
                    ]
                )
                base_j = np.hstack([ones, phi1_mat[:, [j]]])
                proj_coef, _, _, _ = np.linalg.lstsq(base_j, raw_nl, rcond=None)
                res_nl = raw_nl - base_j @ proj_coef

                # Orthonormalize the 2-column block so (1/n) Q' Q = I_2 via thin QR
                q_mat, r_mat = np.linalg.qr(res_nl / np.sqrt(float(n)), mode="reduced")
                diag_r = np.abs(np.diag(r_mat))
                valid_cols = diag_r > 1e-8
                if not np.any(valid_cols):
                    t_mat = np.zeros((2, 2), dtype=float)
                    block_j = np.zeros((n, 2), dtype=float)
                elif np.all(valid_cols):
                    t_mat = np.linalg.solve(r_mat.T, np.eye(2)).T
                    block_j = res_nl @ t_mat
                else:
                    # Rank-1 fallback when feature has only 2-3 discrete levels
                    idx_ok = int(np.argmax(diag_r))
                    t_mat = np.zeros((2, 2), dtype=float)
                    t_mat[idx_ok, 0] = 1.0 / max(float(np.sqrt(np.mean(res_nl[:, idx_ok] ** 2))), 1e-8)
                    block_j = res_nl @ t_mat

                self._nl_params_.append({"proj_coef": proj_coef, "t_mat": t_mat})
                blocks.append(block_j)
                groups_meta.append(
                    {
                        "kind": "nonlinear",
                        "term": f"nonlin({self.feature_names_[j]})",
                        "feat_name": self.feature_names_[j],
                        "feat_idx": (j,),
                        "cols": slice(col_cursor, col_cursor + 2),
                        "size": 2,
                        "mult": float(self.nonlinear_penalty_mult),
                    }
                )
                col_cursor += 2

        # 3) Smooth pairwise rank interactions residualized against [1, phi_1(u_j), phi_1(u_k)]
        self._pair_list_ = self._resolve_candidate_pairs(u, yc)
        self._pair_params_: List[Dict[str, Any]] = []
        if self._pair_list_:
            ones = np.ones((n, 1), dtype=float)
            for j, k in self._pair_list_:
                raw_int = 12.0 * u[:, j] * u[:, k]
                base_jk = np.column_stack([ones[:, 0], phi1_mat[:, j], phi1_mat[:, k]])
                p_coef, _, _, _ = np.linalg.lstsq(base_jk, raw_int, rcond=None)
                res_int = raw_int - base_jk @ p_coef
                rms = float(np.sqrt(np.mean(res_int ** 2)))
                sc = rms if rms > 1e-10 else 1.0
                col_int = res_int / sc if rms > 1e-10 else np.zeros(n, dtype=float)
                self._pair_params_.append({"proj_coef": p_coef, "scale": sc, "active": rms > 1e-10})
                blocks.append(col_int[:, None])
                fa, fb = self.feature_names_[j], self.feature_names_[k]
                groups_meta.append(
                    {
                        "kind": "interaction",
                        "term": f"{fa}*{fb}",
                        "pair_names": (fa, fb),
                        "feat_idx": (j, k),
                        "cols": slice(col_cursor, col_cursor + 1),
                        "size": 1,
                        "mult": float(self.interaction_penalty_mult),
                    }
                )
                col_cursor += 1

        d_mat = np.hstack(blocks) if blocks else np.zeros((n, 0), dtype=float)
        return d_mat, groups_meta

    def _build_orthogonal_dictionary_predict(self, u: np.ndarray) -> np.ndarray:
        n, d = u.shape
        blocks: List[np.ndarray] = []
        phi1_mat = np.zeros((n, d), dtype=float)
        for j in range(d):
            v = np.sqrt(12.0) * (u[:, j] - self._lin_means_[j])
            phi1_mat[:, j] = v / self._lin_scales_[j]
            blocks.append(phi1_mat[:, [j]])

        if bool(self.include_nonlinear):
            ones = np.ones((n, 1), dtype=float)
            for j in range(d):
                uj = u[:, j]
                raw_nl = np.column_stack(
                    [
                        np.sqrt(180.0) * (uj ** 2 - 1.0 / 12.0),
                        np.sqrt(2800.0) * (uj ** 3 - 0.15 * uj),
                    ]
                )
                base_j = np.hstack([ones, phi1_mat[:, [j]]])
                pars = self._nl_params_[j]
                res_nl = raw_nl - base_j @ pars["proj_coef"]
                blocks.append(res_nl @ pars["t_mat"])

        if self._pair_list_:
            ones = np.ones(n, dtype=float)
            for idx_p, (j, k) in enumerate(self._pair_list_):
                raw_int = 12.0 * u[:, j] * u[:, k]
                base_jk = np.column_stack([ones, phi1_mat[:, j], phi1_mat[:, k]])
                pars = self._pair_params_[idx_p]
                if not pars["active"]:
                    blocks.append(np.zeros((n, 1), dtype=float))
                else:
                    res_int = (raw_int - base_jk @ pars["proj_coef"]) / pars["scale"]
                    blocks.append(res_int[:, None])

        return np.hstack(blocks) if blocks else np.zeros((n, 0), dtype=float)

    @staticmethod
    def _solve_adaptive_group_lasso(
        d_mat: np.ndarray,
        yc: np.ndarray,
        groups: List[Dict[str, Any]],
        weights: np.ndarray,
        alpha_val: float,
        beta_init: np.ndarray,
        max_iter: int,
    ) -> np.ndarray:
        """
        Block Coordinate Descent for Adaptive Group LASSO where every block satisfies ``(1/n) D_g' D_g = I``
        (exact closed-form Euclidean soft-thresholding per block).
        """
        n = float(d_mat.shape[0])
        beta = beta_init.copy()
        residual = yc - (d_mat @ beta)
        n_groups = len(groups)

        # Precompute true block Gram diagonals/2x2 matrices in case a degenerate column is zero
        block_grams = []
        for g in groups:
            dg = d_mat[:, g["cols"]]
            gram_g = (dg.T @ dg) / n
            block_grams.append(gram_g)

        for _ in range(max_iter):
            max_diff = 0.0
            for gi in range(n_groups):
                sl = groups[gi]["cols"]
                dg = d_mat[:, sl]
                old_bg = beta[sl].copy()
                # Partial residual correlation c_g = (1/n) D_g' (residual + D_g old_bg)
                gram_g = block_grams[gi]
                c_vec = (dg.T @ residual) / n + (gram_g @ old_bg)
                c_norm = float(np.linalg.norm(c_vec))
                thresh = float(alpha_val) * float(weights[gi])

                if c_norm <= thresh or float(np.trace(gram_g)) <= 1e-12:
                    new_bg = np.zeros_like(old_bg)
                else:
                    shrink_factor = 1.0 - thresh / c_norm
                    if sl.stop - sl.start == 1:
                        g_scalar = max(float(gram_g[0, 0]), 1e-12)
                        new_bg = (shrink_factor / g_scalar) * c_vec
                    else:
                        new_bg = shrink_factor * np.linalg.solve(gram_g + 1e-10 * np.eye(2), c_vec)

                diff_bg = new_bg - old_bg
                if np.any(diff_bg != 0.0):
                    residual -= dg @ diff_bg
                    beta[sl] = new_bg
                    step_abs = float(np.max(np.abs(diff_bg)))
                    if step_abs > max_diff:
                        max_diff = step_abs
            if max_diff < 1e-6:
                break
        return beta

    def fit(self, X: Any, y: Any) -> "SpecificationLasso":
        u_raw = self._to_centered_ranks_fit(X)
        y_arr = np.asarray(y, dtype=float).ravel()
        if y_arr.shape[0] != u_raw.shape[0]:
            raise ValueError(f"X and y length mismatch: {u_raw.shape[0]} vs {y_arr.shape[0]}.")
        valid_y = np.isfinite(y_arr)
        if int(np.sum(valid_y)) < 8:
            raise ValueError("SpecificationLasso requires at least 8 finite target values.")

        u = u_raw[valid_y]
        yv = y_arr[valid_y]
        self.intercept_ = float(np.mean(yv))
        yc = yv - self.intercept_

        d_mat, groups = self._build_orthogonal_dictionary_fit(u, yc)
        self._groups_meta_ = groups
        n, p_total = d_mat.shape

        if p_total == 0 or float(np.dot(yc, yc)) <= 1e-24:
            self.coef_ = np.zeros(p_total, dtype=float)
            self.alpha_ = 0.0
            self._populate_selected_attributes(np.zeros(p_total, dtype=float))
            return self

        # Step 1: Consistent ridge-stabilized preliminary fit across orthogonal dictionary
        reg1 = max(float(self.init_ridge), 1e-6) * float(n)
        gram_full = d_mat.T @ d_mat
        rhs_full = d_mat.T @ yc
        beta_step1 = np.linalg.solve(gram_full + reg1 * np.eye(p_total), rhs_full)

        # Compute adaptive group weights w_g = sqrt(|g|) * mult_g / (||beta_step1_g||_2 / sqrt(|g|) + 1e-3)^gamma
        gamma_ad = max(float(self.adaptive_gamma), 0.25)
        n_groups = len(groups)
        w_adapt = np.empty(n_groups, dtype=float)
        c0_norms = np.empty(n_groups, dtype=float)
        for gi, g in enumerate(groups):
            sl = g["cols"]
            sz = float(g["size"])
            b_norm = float(np.linalg.norm(beta_step1[sl])) / np.sqrt(sz)
            w_adapt[gi] = (np.sqrt(sz) * float(g["mult"])) / ((b_norm + 1e-3) ** gamma_ad)
            c0_norms[gi] = float(np.linalg.norm(rhs_full[sl] / float(n)))

        alpha_max = float(np.max(c0_norms / np.maximum(w_adapt, 1e-12)))
        if alpha_max <= 1e-15:
            self.coef_ = np.zeros(p_total, dtype=float)
            self.alpha_ = 0.0
            self._populate_selected_attributes(self.coef_)
            return self

        m_it = max(int(self.max_iter), 20)
        if isinstance(self.alpha, str):
            if self.alpha.lower() != "bic":
                raise ValueError(f"alpha string mode must be 'bic', got {self.alpha!r}.")
            alpha_grid = alpha_max * np.geomspace(0.95, 5e-4, num=18)
            best_bic = np.inf
            best_beta = np.zeros(p_total, dtype=float)
            best_alpha = float(alpha_grid[0])
            warm = np.zeros(p_total, dtype=float)
            log_n = float(np.log(max(float(n), 2.0)))

            for a_cand in alpha_grid:
                warm = self._solve_adaptive_group_lasso(d_mat, yc, groups, w_adapt, float(a_cand), warm, m_it)
                res = yc - (d_mat @ warm)
                mse = max(float(np.mean(res ** 2)), 1e-15)
                # Group LASSO degrees of freedom (Yuan & Lin 2006)
                df_val = 1.0  # intercept
                for gi, g in enumerate(groups):
                    bn = float(np.linalg.norm(warm[g["cols"]]))
                    if bn > 1e-10:
                        b1_n = max(float(np.linalg.norm(beta_step1[g["cols"]])), bn)
                        df_val += 1.0 + float(g["size"] - 1) * min(bn / b1_n, 1.0)
                bic = float(n) * float(np.log(mse)) + df_val * log_n
                if bic < best_bic:
                    best_bic = bic
                    best_beta = warm.copy()
                    best_alpha = float(a_cand)

            self.coef_ = best_beta
            self.alpha_ = best_alpha
        else:
            a_fixed = float(self.alpha)
            if (not np.isfinite(a_fixed)) or a_fixed < 0.0:
                raise ValueError(f"alpha must be >= 0 or 'bic', got {self.alpha!r}.")
            self.coef_ = self._solve_adaptive_group_lasso(
                d_mat, yc, groups, w_adapt, a_fixed, beta_step1, m_it
            )
            self.alpha_ = a_fixed

        self._populate_selected_attributes(self.coef_)
        return self

    def _populate_selected_attributes(self, beta: np.ndarray) -> None:
        lin_sel: List[str] = []
        nl_sel: List[str] = []
        int_sel: List[Tuple[str, str]] = []
        rows: List[Dict[str, Any]] = []

        feat_energy = np.zeros(self.n_features_in_, dtype=float)
        for g in self._groups_meta_:
            bg = beta[g["cols"]]
            gnorm = float(np.linalg.norm(bg))
            active = gnorm > 1e-8
            kind = g["kind"]
            if kind == "linear" and active:
                lin_sel.append(g["term"])
            elif kind == "nonlinear" and active:
                nl_sel.append(g["feat_name"])
            elif kind == "interaction" and active:
                int_sel.append(g["pair_names"])

            for fi in g["feat_idx"]:
                feat_energy[int(fi)] += (gnorm ** 2) / float(len(g["feat_idx"]))

            rows.append(
                {
                    "term": g["term"],
                    "kind": kind,
                    "weight_l2": gnorm,
                    "signed_weight": float(bg[0]) if g["size"] == 1 else gnorm,
                    "selected": bool(active),
                }
            )

        self.selected_linear_ = lin_sel
        self.selected_nonlinear_ = nl_sel
        self.selected_interactions_ = int_sel
        self.specification_table_ = pd.DataFrame(
            rows, columns=["term", "kind", "weight_l2", "signed_weight", "selected"]
        )
        tot = float(np.sum(np.sqrt(feat_energy)))
        self.feature_importances_ = (
            np.sqrt(feat_energy) / tot
            if tot > 1e-18
            else np.full(self.n_features_in_, 1.0 / float(self.n_features_in_))
        )

    def predict(self, X: Any) -> np.ndarray:
        if not hasattr(self, "coef_"):
            raise ValueError("SpecificationLasso is not fitted yet.")
        u = self._to_centered_ranks_predict(X)
        d_mat = self._build_orthogonal_dictionary_predict(u)
        if d_mat.shape[1] == 0:
            return np.full(u.shape[0], self.intercept_, dtype=float)
        return self.intercept_ + (d_mat @ self.coef_)


SLassoRegressor = SpecificationLasso


def slasso_interaction_combination(
    factors: pd.DataFrame,
    returns: pd.Series,
    horizon: int = 21,
    lag: int = 0,
    min_train: int = 252,
    window: Optional[int] = 504,
    refit_every: int = 21,
    embargo: int = 1,
    allow_closed_bars: int = 0,
    cost_bps: float = 15.0,
    max_annual_cost_drag: float = 0.04,
    max_interactions: int = 45,
    alpha: Union[float, str] = "bic",
    universe: Optional[pd.Series] = None,
    signs: Optional[Mapping[str, int]] = None,
    target: Optional[pd.Series] = None,
    return_weights: bool = False,
    name: str = "slasso_interaction",
) -> Union[pd.Series, Tuple[pd.Series, pd.DataFrame]]:
    """
    Strictly causal walk-forward factor combiner combining :func:`rank_interaction_persistence` turnover
    pre-screening (``arXiv:2611.09834``) with :class:`SpecificationLasso` (``arXiv:2611.03391``).

    At each refit date ``t``:
      1. Screens pairwise smooth rank interactions strictly on past characteristic realizations through
         ``t - 1 - embargo``, discarding pairs whose implied annualized round-trip cost drag exceeds
         ``max_annual_cost_drag``.
      2. Fits :class:`SpecificationLasso` on closed training sessions ``d + lag + horizon + embargo <= t``
         using orthogonal linear, degree-(2, 3) nonlinear univariate, and cost-viable pairwise rank-product terms.
      3. Scores out-of-sample sessions ``[t, t + refit_every)`` and stores per-refit specification discovery
         diagnostics in ``out.attrs["specifications"]`` (returned as second tuple element when ``return_weights=True``).
    """
    if factors.shape[1] < 1:
        raise ValueError("factors must have at least one column.")
    horizon, lag, min_train, refit_every, embargo = (
        int(horizon),
        int(lag),
        int(min_train),
        int(refit_every),
        int(embargo),
    )
    if horizon < 1 or min_train < 2 or refit_every < 1 or lag < 0 or embargo < 0:
        raise ValueError("Invalid walk-forward window or embargo settings.")

    grid = _Grid(factors.index)
    member = grid.flags(universe)
    sign_vec = _signs(factors.columns, signs)
    cube = _rank_cube(factors, grid, member, sign_vec)
    n_dates, n_assets, n_factors = cube.shape
    col_names = [str(c) for c in factors.columns]

    if target is None:
        ret = grid.wide(returns.reindex(factors.index).to_numpy(dtype=float))
        with np.errstate(invalid="ignore", divide="ignore"):
            log_ret = np.where(ret > -1.0, np.log1p(ret), np.nan)
        label = cs_rank(_forward_log_return(log_ret, horizon, lag=lag, allow_closed_bars=int(allow_closed_bars)), member)
    else:
        if not isinstance(target, pd.Series) or target.index.has_duplicates:
            raise ValueError("target must be a Series on the (date, asset) index, without duplicate rows.")
        made = [target.attrs.get(k) for k in ("horizon", "lag")]
        if None not in made and sum(map(int, made)) > horizon + lag + embargo:
            raise ValueError(
                f"target was made with horizon={made[0]} and lag={made[1]}: with horizon={horizon}, lag={lag} "
                f"and embargo={embargo} the model would learn from returns it cannot know yet."
            )
        label = grid.wide(target.reindex(factors.index).to_numpy(dtype=float))

    finite_cube = np.isfinite(cube)
    scored = member & finite_cube.any(axis=2)
    trained = scored & np.isfinite(label)
    has_rows = trained.any(axis=1)
    seen = np.concatenate([[0], np.cumsum(has_rows)])

    scores = np.full((n_dates, n_assets), np.nan, dtype=float)
    spec_records: Dict[Any, Dict[str, Any]] = {}
    rebal_per_year = 252.0 / float(horizon)
    one_way_rate = float(cost_bps) * 1e-4

    for t in range(0, n_dates, refit_every):
        last = t - horizon - lag - embargo
        if last < 0 or seen[last + 1] < min_train:
            continue
        first = 0
        if window is not None:
            wanted = seen[last + 1] - int(window)
            first = int(np.searchsorted(seen, wanted, side="right") - 1) if wanted > 0 else 0
            first = max(first, 0)
        if seen[last + 1] - seen[first] < min_train:
            continue

        # 1) Strictly causal turnover pre-screen of candidate smooth rank interactions on [first .. t - 1 - embargo]
        om_end = max(last + 1, min(t - embargo, n_dates))
        viable_pairs: List[Tuple[int, int]] = []
        if n_factors >= 2 and om_end - first > horizon + 2:
            step_h = min(horizon, om_end - first - 1)
            for j in range(n_factors):
                for k in range(j + 1, n_factors):
                    both_m = member[first:om_end] & finite_cube[first:om_end, :, j] & finite_cube[first:om_end, :, k]
                    sm = np.where(both_m, 4.0 * cube[first:om_end, :, j] * cube[first:om_end, :, k], np.nan)
                    th = _implied_ls_oneway_turnover(sm, both_m, step=step_h)
                    drag = 2.0 * th * one_way_rate * rebal_per_year if np.isfinite(th) else float("inf")
                    if drag <= float(max_annual_cost_drag):
                        viable_pairs.append((j, k))
        elif n_factors >= 2:
            viable_pairs = [(j, k) for j in range(n_factors) for k in range(j + 1, n_factors)]

        days = [d for d in range(first, last + 1) if has_rows[d]]
        if not days:
            continue
        x_tr = np.concatenate([np.where(finite_cube[d, trained[d], :], cube[d, trained[d], :], 0.0) for d in days])
        y_tr = np.concatenate([label[d, trained[d]] for d in days])
        x_tr_df = pd.DataFrame(x_tr, columns=col_names)

        model = SpecificationLasso(
            alpha=alpha,
            include_nonlinear=True,
            include_interactions=bool(viable_pairs),
            max_interactions=max_interactions,
            interaction_pairs=[(col_names[j], col_names[k]) for j, k in viable_pairs] if viable_pairs else [],
            auto_rank=False,
        ).fit(x_tr_df, y_tr)

        spec_records[grid.dates[t]] = {
            "n_train_days": len(days),
            "n_cost_viable_pairs": len(viable_pairs),
            "n_linear": len(model.selected_linear_),
            "n_nonlinear": len(model.selected_nonlinear_),
            "n_interactions": len(model.selected_interactions_),
            "selected_linear": ",".join(model.selected_linear_),
            "selected_nonlinear": ",".join(model.selected_nonlinear_),
            "selected_interactions": ",".join(f"{a}*{b}" for a, b in model.selected_interactions_),
        }

        stop = min(t + refit_every, n_dates)
        rows_te = scored[t:stop]
        if rows_te.any():
            x_te = np.where(finite_cube[t:stop][rows_te], cube[t:stop][rows_te], 0.0)
            block = np.full(rows_te.shape, np.nan, dtype=float)
            block[rows_te] = model.predict(pd.DataFrame(x_te, columns=col_names))
            # Center per session across active universe stocks
            for local_d in range(stop - t):
                m_d = rows_te[local_d]
                if int(m_d.sum()) >= 2:
                    block[local_d, m_d] -= float(np.mean(block[local_d, m_d]))
            scores[t:stop] = block

    spec_cols = [
        "n_train_days",
        "n_cost_viable_pairs",
        "n_linear",
        "n_nonlinear",
        "n_interactions",
        "selected_linear",
        "selected_nonlinear",
        "selected_interactions",
    ]
    spec_df = (
        pd.DataFrame.from_dict(spec_records, orient="index", columns=spec_cols)
        if spec_records
        else pd.DataFrame(columns=spec_cols)
    )
    spec_df.index.name = "refit"

    out = grid.long(scores, name)
    out.attrs["specifications"] = spec_df
    if return_weights:
        return out, spec_df
    return out
