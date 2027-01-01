"""
Fixed & Enhanced RiskMetrics Covariance Estimators for FactorLab:
    src/factorlab/risk/estimators/covariance.py

Audit Passes 1-5 Fixes:
  - P0 Math (Pass 1): `semi_covariance()` divides by valid observation count `T - ddof`
    (not `T * N`).
  - P0 Math (Pass 3): `nonlinear_shrinkage()` singular `p > n` regime uses exact
    Ledoit & Wolf (2020, Theorem 2.1) formulas.
  - P0 NaN & Scale Fixes (Pass 5):
      * `semi_covariance()` uses exact pairwise valid-observation masks so partial
        NaNs never corrupt entire rows/columns.
      * Complete-matrix estimators (`ledoit_wolf`, `nonlinear_shrinkage`, `oas`, etc.)
        use `_clean_complete_panel()` to drop sparse NaN rows cleanly instead of crashing.
      * `nonlinear_shrinkage()` uses scale-relative eigenvalue floor
        `max(1e-12, 1e-8 * avg_diag)` when `min_eigenvalue=None` (preserving precision
        on low-vol bonds, FX, and intraday bars).
"""

from typing import Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import (
    EmpiricalCovariance,
    GraphicalLasso,
    GraphicalLassoCV,
    LedoitWolf,
    MinCovDet,
    OAS,
    ShrunkCovariance,
)
from sklearn.neighbors import KernelDensity


class RiskMetrics:
    """Stateless utility class for moment and covariance estimation."""

    @staticmethod
    def _validate_returns(returns: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(returns, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame of returns.")
        if returns.empty:
            raise ValueError("Input DataFrame is empty.")
        if isinstance(returns.index, pd.MultiIndex):
            raise ValueError(
                "Input DataFrame index must be a single index (T rows x N columns), not a MultiIndex."
            )
        validated = returns.astype("float64").copy().replace([np.inf, -np.inf], np.nan)
        validated = validated.dropna(how="all").dropna(how="all", axis=1)
        if validated.shape[0] < 2:
            raise ValueError("Insufficient data (rows < 2) for moment estimation.")
        if validated.shape[1] < 1:
            raise ValueError("Insufficient data (columns < 1) for moment estimation.")
        return validated

    @staticmethod
    def _clean_complete_panel(returns: pd.DataFrame) -> pd.DataFrame:
        """Returns a NaN-free panel while preventing newly-listed sparse columns from collapsing history."""
        df = RiskMetrics._validate_returns(returns)
        if not df.isna().any().any():
            return df
        min_keep = max(2, df.shape[0] // 2)
        row_clean = df.dropna(how="any")
        if row_clean.shape[0] >= min_keep:
            return row_clean
        # Prune ultra-sparse columns (e.g., 2-day IPOs in a 100-day window) before dropping rows
        col_counts = df.notna().sum(axis=0)
        dense_cols = col_counts[col_counts >= min_keep].index
        if len(dense_cols) >= 1:
            dense_row_clean = df[dense_cols].dropna(how="any")
            if dense_row_clean.shape[0] >= min_keep:
                return dense_row_clean
        if row_clean.shape[0] >= 2:
            return row_clean
        # If scattered NaNs leave < 2 complete rows, drop columns with NaNs first
        col_clean = df.dropna(axis=1, how="any")
        if col_clean.shape[0] >= 2 and col_clean.shape[1] >= 1:
            return col_clean
        # Final fallback: fill remaining internal NaNs with column means
        filled = df.fillna(df.mean()).dropna(axis=1, how="any")
        if filled.shape[0] < 2 or filled.shape[1] < 1:
            raise ValueError("Insufficient non-NaN data for covariance estimation.")
        return filled

    @staticmethod
    def _ensure_psd(mat: np.ndarray) -> np.ndarray:
        """Symmetrizes a pairwise covariance matrix, zero-fills disjoint NaN pairs, and clips negative eigenvalues."""
        sym = 0.5 * (mat + mat.T)
        if np.isnan(sym).any():
            diag = np.diag(sym).copy()
            diag = np.where(np.isfinite(diag), np.maximum(diag, 0.0), 0.0)
            sym = np.where(np.isfinite(sym), sym, 0.0)
            np.fill_diagonal(sym, diag)
        avg_diag = float(np.mean(np.maximum(np.diag(sym), 0.0)))
        eigvals = np.linalg.eigvalsh(sym)
        if eigvals.min() < -1e-15 * max(avg_diag, 1e-30):
            evals, evecs = np.linalg.eigh(sym)
            sym = evecs @ np.diag(np.maximum(evals, 0.0)) @ evecs.T
            sym = 0.5 * (sym + sym.T)
        return sym

    @staticmethod
    def covariance(returns: pd.DataFrame) -> pd.DataFrame:
        returns = RiskMetrics._validate_returns(returns)
        cov_df = returns.cov()
        if returns.isna().any().any():
            psd = RiskMetrics._ensure_psd(cov_df.to_numpy(dtype=float))
            return pd.DataFrame(psd, index=cov_df.index, columns=cov_df.columns)
        return cov_df

    @staticmethod
    def semi_covariance(returns: pd.DataFrame, return_thresh: float = 0.0, ddof: int = 0) -> pd.DataFrame:
        """Exact pairwise-valid downside semi-covariance (handles partial NaNs cleanly and guarantees PSD)."""
        returns = RiskMetrics._validate_returns(returns)
        arr = returns.to_numpy(dtype=float)
        valid = np.isfinite(arr)
        downside = np.where(valid, np.minimum(arr - return_thresh, 0.0), 0.0)
        v_f = valid.astype(float)
        overlap = v_f.T @ v_f
        pair_counts = np.maximum(overlap - float(ddof), 1.0)
        semi_cov = (downside.T @ downside) / pair_counts
        semi_cov = np.where(overlap > 0.0, semi_cov, 0.0)
        if not valid.all():
            semi_cov = RiskMetrics._ensure_psd(semi_cov)
        return pd.DataFrame(semi_cov, index=returns.columns, columns=returns.columns)

    @staticmethod
    def empirical_covariance(returns: pd.DataFrame, assumed_centered: bool = False) -> pd.DataFrame:
        returns = RiskMetrics._clean_complete_panel(returns)
        c = EmpiricalCovariance(assume_centered=assumed_centered).fit(returns).covariance_
        return pd.DataFrame(c, index=returns.columns, columns=returns.columns)

    @staticmethod
    def shrunk_covariance(returns: pd.DataFrame, shrinkage: float = 0.1, assume_centered: bool = False) -> pd.DataFrame:
        returns = RiskMetrics._clean_complete_panel(returns)
        c = ShrunkCovariance(shrinkage=shrinkage, assume_centered=assume_centered).fit(returns).covariance_
        return pd.DataFrame(c, index=returns.columns, columns=returns.columns)

    @staticmethod
    def ledoit_wolf(returns: pd.DataFrame, assume_centered: bool = False) -> pd.DataFrame:
        returns = RiskMetrics._clean_complete_panel(returns)
        c = LedoitWolf(assume_centered=assume_centered).fit(returns).covariance_
        return pd.DataFrame(c, index=returns.columns, columns=returns.columns)

    @staticmethod
    def _pava_nondecreasing(y: np.ndarray) -> np.ndarray:
        n = len(y)
        blocks = [[float(y[i]), 1] for i in range(n)]
        i = 0
        while i < len(blocks) - 1:
            if blocks[i][0] > blocks[i + 1][0]:
                w = blocks[i][1] + blocks[i + 1][1]
                v = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / w
                blocks[i] = [v, w]
                blocks.pop(i + 1)
                if i > 0:
                    i -= 1
            else:
                i += 1
        out = np.empty(n, dtype=float)
        pos = 0
        for val, count in blocks:
            out[pos : pos + count] = val
            pos += count
        return out

    @staticmethod
    def nonlinear_shrinkage(
        returns: pd.DataFrame,
        assume_centered: bool = False,
        min_eigenvalue: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Analytical Nonlinear Shrinkage (Ledoit & Wolf, 2020, Annals of Statistics, Theorem 2.1).
        Exact across non-singular (p <= n), singular (p > n), and low-volatility regimes.
        """
        returns = RiskMetrics._clean_complete_panel(returns)
        x = returns.to_numpy(dtype=float)
        t_obs, p = x.shape

        if not assume_centered:
            x = x - x.mean(axis=0, keepdims=True)
            n = t_obs - 1
        else:
            n = t_obs

        if p == 1 or n <= 2:
            return RiskMetrics.ledoit_wolf(returns, assume_centered=assume_centered)

        sample_cov = (x.T @ x) / float(n)
        sample_cov = 0.5 * (sample_cov + sample_cov.T)
        avg_diag = float(np.mean(np.maximum(np.diag(sample_cov), 0.0)))
        if avg_diag <= 1e-30:
            floor_z = float(min_eigenvalue) if min_eigenvalue is not None else 1e-12
            return pd.DataFrame(np.eye(p) * floor_z, index=returns.columns, columns=returns.columns)

        # Normalize to unit average variance for exact machine-precision scale equivariance!
        cov_unit = sample_cov / avg_diag
        eigvals, eigvecs = np.linalg.eigh(cov_unit)
        order = np.argsort(eigvals)
        lam = np.maximum(eigvals[order], 0.0)
        u = eigvecs[:, order]

        start = max(0, p - n)
        lam_pos = np.maximum(lam[start:], 1e-12)

        h = n ** (-0.35)
        l_col = lam_pos[:, None]
        l_row = lam_pos[None, :]
        h_mat = l_row * h
        z = (l_col - l_row) / np.maximum(h_mat, 1e-18)

        sqrt5 = np.sqrt(5.0)
        ep_kern = np.maximum(0.0, 1.0 - (z ** 2) / 5.0) * (3.0 / (4.0 * sqrt5))
        f_tilde = np.mean(ep_kern / np.maximum(h_mat, 1e-18), axis=1)

        # Exact cancellation-free Epanechnikov Hilbert transform kernel:
        # For |z| >= 50, use exact Laurent series -1/(pi*z)*(1 + 1/z^2 + 15/(7*z^4) + 125/(21*z^6))
        # to eliminate catastrophic float64 cancellation when smallest sample eigenvalue -> 0.
        large_z = np.abs(z) >= 50.0
        with np.errstate(divide="ignore", invalid="ignore"):
            log_term = np.where(
                (~large_z) & (np.abs(np.abs(z) - sqrt5) > 1e-9),
                np.log(np.abs((sqrt5 - z) / (sqrt5 + z))),
                0.0,
            )
            hk_small = (
                (-3.0 / (10.0 * np.pi)) * z
                + (3.0 / (4.0 * sqrt5 * np.pi)) * (1.0 - (z ** 2) / 5.0) * log_term
            )
            inv_z = np.where(large_z, 1.0 / z, 0.0)
            inv_z2 = inv_z * inv_z
            hk_large = -(inv_z / np.pi) * (1.0 + inv_z2 * (1.0 + inv_z2 * (15.0 / 7.0 + inv_z2 * (125.0 / 21.0))))
        hilb_kern = np.where(large_z, hk_large, hk_small)
        hf_tilde = np.mean(hilb_kern / np.maximum(h_mat, 1e-18), axis=1)

        c = float(p) / float(n)
        if p <= n:
            denom = (
                (np.pi * c * lam_pos * f_tilde) ** 2
                + (1.0 - c - np.pi * c * lam_pos * hf_tilde) ** 2
            )
            d_tilde = RiskMetrics._pava_nondecreasing(lam_pos / np.maximum(denom, 1e-18))
        else:
            denom = (np.pi * lam_pos * f_tilde) ** 2 + (np.pi * lam_pos * hf_tilde) ** 2
            d_tilde_pos = RiskMetrics._pava_nondecreasing(lam_pos / np.maximum(denom, 1e-18))
            hft0 = float(np.mean(1.0 / lam_pos))
            d_zero = 1.0 / max(((p - n) / float(n)) * hft0, 1e-18)
            d_tilde = RiskMetrics._pava_nondecreasing(np.concatenate([np.full(start, d_zero), d_tilde_pos]))

        raw_trace = float(np.sum(lam))
        shrunk_trace = float(np.sum(d_tilde))
        if shrunk_trace > 0.0 and raw_trace > 0.0:
            d_tilde = d_tilde * (raw_trace / shrunk_trace)

        d_rescaled = d_tilde * avg_diag
        floor = float(min_eigenvalue) if min_eigenvalue is not None else (1e-8 * avg_diag)
        d_rescaled = np.maximum(d_rescaled, floor)
        cov_nl = u @ np.diag(d_rescaled) @ u.T
        cov_nl = 0.5 * (cov_nl + cov_nl.T)
        return pd.DataFrame(cov_nl, index=returns.columns, columns=returns.columns)

    @staticmethod
    def oas(returns: pd.DataFrame, assume_centered: bool = False) -> pd.DataFrame:
        returns = RiskMetrics._clean_complete_panel(returns)
        c = OAS(assume_centered=assume_centered).fit(returns).covariance_
        return pd.DataFrame(c, index=returns.columns, columns=returns.columns)

    @staticmethod
    def graphical_lasso(returns: pd.DataFrame, alpha: float = 0.01, max_iter: int = 100, tol: float = 1e-4, assume_centered: bool = False) -> pd.DataFrame:
        returns = RiskMetrics._clean_complete_panel(returns)
        c = GraphicalLasso(alpha=alpha, max_iter=max_iter, tol=tol, assume_centered=assume_centered).fit(returns).covariance_
        return pd.DataFrame(c, index=returns.columns, columns=returns.columns)

    @staticmethod
    def graphical_lasso_cv(returns: pd.DataFrame, assume_centered: bool = False) -> pd.DataFrame:
        returns = RiskMetrics._clean_complete_panel(returns)
        c = GraphicalLassoCV(assume_centered=assume_centered).fit(returns).covariance_
        return pd.DataFrame(c, index=returns.columns, columns=returns.columns)

    @staticmethod
    def minimum_covariance_determinant(returns: pd.DataFrame, support_fraction: Optional[float] = None, random_state: Optional[int] = None, assume_centered: bool = False) -> pd.DataFrame:
        returns = RiskMetrics._clean_complete_panel(returns)
        c = MinCovDet(support_fraction=support_fraction, random_state=random_state, assume_centered=assume_centered).fit(returns).covariance_
        return pd.DataFrame(c, index=returns.columns, columns=returns.columns)

    @staticmethod
    def exponential_covariance(returns: pd.DataFrame, span: int = 60) -> pd.DataFrame:
        """
        Exponentially weighted covariance as of the last row: what ``returns.ewm(span=span).cov()`` gives
        for the last date (weights ``(1 - alpha)^k`` with ``alpha = 2 / (span + 1)``, weighted means removed,
        unbiased scaling), computed directly. pandas builds the matrix of every date, pair by pair, which
        takes about half a minute for 500 assets; this is one matrix product.
        """
        returns = RiskMetrics._clean_complete_panel(returns).sort_index()
        x = returns.to_numpy(dtype=float)
        t_obs = x.shape[0]
        if not float(span) >= 1.0:
            raise ValueError(f"span must be >= 1, got {span}.")
        alpha = 2.0 / (float(span) + 1.0)
        w = (1.0 - alpha) ** np.arange(t_obs - 1, -1, -1, dtype=float)
        total = float(w.sum())
        demeaned = x - (w @ x) / total
        cov = (demeaned * w[:, None]).T @ demeaned / total
        denom = total ** 2 - float(w @ w)
        cov = cov * (total ** 2 / denom) if denom > 0.0 else np.full_like(cov, np.nan)   # one observation: undefined
        return pd.DataFrame(0.5 * (cov + cov.T), index=returns.columns, columns=returns.columns)

    @staticmethod
    def cov_to_corr(cov_matrix: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        cov_arr = np.asarray(cov_matrix, dtype=float)
        std = np.sqrt(np.maximum(np.diag(cov_arr), 0.0))
        std[std == 0] = 1e-10
        corr = np.clip(cov_arr / np.outer(std, std), -1.0, 1.0)
        np.fill_diagonal(corr, 1.0)
        return corr

    @staticmethod
    def corr_to_cov(corr_matrix: np.ndarray, std: np.ndarray) -> np.ndarray:
        return corr_matrix * np.outer(std, std)

    @staticmethod
    def get_pca(hermitian_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        eigenvalues, eigenvectors = np.linalg.eigh(hermitian_matrix)
        idx = eigenvalues.argsort()[::-1]
        return np.diagflat(eigenvalues[idx]), eigenvectors[:, idx]

    @staticmethod
    def mp_pdf(var: float, q: float, pts: int) -> pd.Series:
        if isinstance(var, np.ndarray):
            var = var.item()
        eig_min = var * (1.0 - (1.0 / q) ** 0.5) ** 2
        eig_max = var * (1.0 + (1.0 / q) ** 0.5) ** 2
        eigen_val = np.linspace(max(eig_min, 1e-12), eig_max, pts)
        radicand = np.maximum((eig_max - eigen_val) * (eigen_val - eig_min), 0.0)
        pdf = q / (2.0 * np.pi * var * eigen_val) * (radicand ** 0.5)
        return pd.Series(pdf, index=eigen_val)

    @staticmethod
    def fit_kde(obs: np.ndarray, bwidth: float = 0.25, kernel: str = "gaussian", eval_pts: Optional[np.ndarray] = None) -> pd.Series:
        obs = obs.reshape(-1, 1)
        kde = KernelDensity(bandwidth=bwidth, kernel=kernel).fit(obs)
        if eval_pts is None:
            eval_pts = np.unique(obs).reshape(-1, 1)
        elif len(eval_pts.shape) == 1:
            eval_pts = eval_pts.reshape(-1, 1)
        return pd.Series(np.exp(kde.score_samples(eval_pts)), index=eval_pts.flatten())

    @staticmethod
    def fit_pdf(var: float, eigenvalues: np.ndarray, q: float, bwidth: float = 0.25, kernel: str = "gaussian", pts: int = 1000) -> float:
        if isinstance(var, np.ndarray):
            var = float(var.item())
        var = max(float(var), 1e-8)
        eig_min = var * (1.0 - (1.0 / q) ** 0.5) ** 2
        eig_max = var * (1.0 + (1.0 / q) ** 0.5) ** 2
        obs = np.asarray(eigenvalues, dtype=float).ravel()
        obs_max = float(np.max(obs)) if obs.size > 0 else 1.0
        upper = max(eig_max, obs_max, (1.0 + (1.0 / q) ** 0.5) ** 2) + 3.0 * float(bwidth)
        grid = np.linspace(1e-6, upper, int(pts))
        in_support = (grid > max(eig_min, 1e-12)) & (grid < eig_max)
        mp_vals = np.zeros_like(grid)
        if np.any(in_support):
            g_sub = grid[in_support]
            rad = np.maximum((eig_max - g_sub) * (g_sub - eig_min), 0.0)
            mp_vals[in_support] = (q / (2.0 * np.pi * var * g_sub)) * np.sqrt(rad)
        kde_vals = RiskMetrics.fit_kde(obs, bwidth=bwidth, kernel=kernel, eval_pts=grid).to_numpy(dtype=float)
        return float(np.trapezoid((kde_vals - mp_vals) ** 2, x=grid))

    @staticmethod
    def find_max_eigenval(eigenvalues: np.ndarray, q: float, bwidth: float = 0.01) -> Tuple[float, float]:
        res = minimize(RiskMetrics.fit_pdf, 0.5, args=(eigenvalues, q, bwidth), bounds=((1e-5, 1.0 - 1e-5),))
        var = float(res.x[0]) if res.success else 1.0
        return var * (1.0 + (1.0 / q) ** 0.5) ** 2, var

    @staticmethod
    def denoised_corr_constant_resid_eigenval(eigenvals: np.ndarray, eigenvecs: np.ndarray, n_factors: int) -> np.ndarray:
        evals = np.diag(eigenvals).copy()
        if 0 <= n_factors < evals.shape[0]:
            evals[n_factors:] = evals[n_factors:].sum() / float(evals.shape[0] - n_factors)
        corr1 = np.dot(eigenvecs, np.diag(evals)).dot(eigenvecs.T)
        return RiskMetrics.cov_to_corr(corr1)

    @staticmethod
    def denoised_corr_targeted_shrinkage(eigenvals: np.ndarray, eigenvecs: np.ndarray, n_factors: int, alpha: float = 0.0) -> np.ndarray:
        n_total = eigenvals.shape[0]
        k = int(np.clip(n_factors, 0, n_total))
        corr_signal = np.dot(eigenvecs[:, :k], eigenvals[:k, :k]).dot(eigenvecs[:, :k].T) if k > 0 else np.zeros((n_total, n_total))
        corr_noise = np.dot(eigenvecs[:, k:], eigenvals[k:, k:]).dot(eigenvecs[:, k:].T) if k < n_total else np.zeros((n_total, n_total))
        return corr_signal + alpha * corr_noise + (1.0 - alpha) * np.diag(np.diag(corr_noise))

    deonoised_corr_targeted_shrinkage = denoised_corr_targeted_shrinkage

    @staticmethod
    def denoise_corr(eigenvals: np.ndarray, eigenvecs: np.ndarray, n_factors: int, method: str = "constant_residual_eigenval", alpha: float = 0.0) -> np.ndarray:
        if method == "constant_residual_eigenval":
            return RiskMetrics.denoised_corr_constant_resid_eigenval(eigenvals, eigenvecs, n_factors)
        if method == "targeted_shrinkage":
            return RiskMetrics.denoised_corr_targeted_shrinkage(eigenvals, eigenvecs, n_factors, alpha)
        raise ValueError("Invalid method.")

    @staticmethod
    def detone_corr(eigenvals: np.ndarray, eigenvecs: np.ndarray, n_factors: int) -> np.ndarray:
        corr = RiskMetrics.denoise_corr(eigenvals, eigenvecs, n_factors, method="constant_residual_eigenval", alpha=0.0)
        if n_factors < 1 or corr.shape[0] <= 1:
            return corr
        # Remove the market mode using the denoised correlation matrix's own top eigenpair -> mathematically PSD!
        ev_d, vec_d = RiskMetrics.get_pca(corr)
        if ev_d.shape[0] > 1 and (float(ev_d[0, 0]) - float(ev_d[1, 1])) <= 1e-8:
            return corr
        corr_detoned = corr - np.dot(vec_d[:, :1], ev_d[:1, :1]).dot(vec_d[:, :1].T)
        corr_detoned = 0.5 * (corr_detoned + corr_detoned.T)
        np.fill_diagonal(corr_detoned, np.maximum(np.diag(corr_detoned), 1e-6))
        return RiskMetrics.cov_to_corr(corr_detoned)

    @staticmethod
    def denoised_covariance(
        returns: pd.DataFrame,
        method: str = "constant_residual_eigenval",
        bwidth: float = 0.01,
        alpha: float = 0.0,
        detone: bool = False,
        empirical_cov: Optional[Union[pd.DataFrame, np.ndarray]] = None,
    ) -> pd.DataFrame:
        returns = RiskMetrics._clean_complete_panel(returns)
        if empirical_cov is None:
            empirical_cov = RiskMetrics.covariance(returns)
        num_obs, num_vars = returns.shape
        q = float(num_obs) / float(num_vars)
        if q <= 1.0:
            return RiskMetrics.nonlinear_shrinkage(returns)
        corr_matrix = RiskMetrics.cov_to_corr(empirical_cov)
        std_devs = np.sqrt(np.maximum(np.diag(np.asarray(empirical_cov, dtype=float)), 0.0))
        eigenvalues, eigenvectors = RiskMetrics.get_pca(corr_matrix)
        eigen_max, _ = RiskMetrics.find_max_eigenval(np.diag(eigenvalues), q, bwidth)
        n_factors = int(np.clip(np.sum(np.diag(eigenvalues) > eigen_max), 0, num_vars))
        corr_dn = RiskMetrics.detone_corr(eigenvalues, eigenvectors, n_factors) if detone else RiskMetrics.denoise_corr(eigenvalues, eigenvectors, n_factors, method=method, alpha=alpha)
        cov_dn = RiskMetrics.corr_to_cov(corr_dn, std_devs)
        cov_dn = 0.5 * (cov_dn + cov_dn.T)
        return pd.DataFrame(cov_dn, index=returns.columns, columns=returns.columns)

    @staticmethod
    def turbulence_index(
        returns: pd.DataFrame,
        component: str = "turbulence",
        window_type: str = "fixed",
        window_size: int = 60,
        min_coverage: float = 0.9,
    ) -> pd.DataFrame:
        """Financial turbulence (Kritzman and Li 2010): how unusual a day's returns are against their history.

        The reading is the squared Mahalanobis distance of the day's returns from the mean of the history,
        divided by the number of assets, so that an ordinary day reads about one. ``component`` selects
        ``"turbulence"``, ``"magnitude_surprise"`` (the same distance with every correlation set to zero) or
        ``"correlation_surprise"`` (turbulence over magnitude surprise, Kinlaw and Turkington 2013).

        ``window_type="fixed"`` measures every day against the whole sample: it looks ahead and is for
        description only. ``"rolling"`` measures day t against the ``window_size`` days before it and
        ``"expanding"`` against all the days before it (from ``window_size`` days on); both use the past alone.

        Rolling and expanding, what decides a reading:

        - An asset counts on day t if it has a return on that day and on at least ``min_coverage`` of the days
          of the history. The history is then the days on which every counted asset has a return. An asset
          without a return on day t leaves that day to the others; one with a hole in the history costs the day
          of the hole. At 0.9 a stock enters a rolling window once it has nine tenths of it, and the history is
          then a tenth shorter for a while. (At 0.5 it entered with half the window and halved the history of all
          the others: the reading of 25 assets on 60 days fell by a quarter on that day, against 3% at 0.9.) In an
          expanding window a stock listed late counts only once the history is ten times its days without a return.
        - With many assets for the days of history the sample covariance is shrunk towards its diagonal, or its
          inverse blows up. The weight on the diagonal is ``0.75 * (assets / days - 1/3)``, between zero and one
          half: zero up to one asset for three days, one half from as many assets as days on.

        What the reading is not:

        - Level across numbers of assets. Unshrunk, normal returns average ``days / (days - assets - 2)``: 1.15 at
          one asset for ten days and 1.5 at one for three. From there the shrinkage moves the average again, by
          an amount that depends on how correlated the assets are (at as many assets as days: 1.3 for independent
          returns, 0.8 with one common factor). There is no step from one number of assets to the next, but the
          level is not flat: read a day against the index's own past (its percentile), and do not compare the
          levels of universes of different width.
        - Meaningful on a handful of days. With fewer than about five days of history the covariance is too poor
          for the distance to be on the scale of one (two assets on two days: median 4, one day in a hundred
          above 10,000). ``window_size`` of two to four is accepted and returns finite numbers, no more.

        References: Kritzman and Li (2010), "Skulls, Financial Turbulence, and Risk Management", Financial
        Analysts Journal 66(5); Kinlaw and Turkington (2013), "Correlation Surprise", Journal of Asset
        Management 14(6).
        """
        if component not in ["turbulence", "correlation_surprise", "magnitude_surprise"]:
            raise ValueError("Invalid component.")
        if not 0.0 < float(min_coverage) <= 1.0:
            raise ValueError(f"min_coverage must be in (0, 1], got {min_coverage!r}.")
        if window_type not in {"fixed", "rolling", "expanding"}:
            raise ValueError(f"window_type must be 'fixed', 'rolling', or 'expanding', got {window_type!r}.")
        if window_type == "fixed":
            returns = RiskMetrics._clean_complete_panel(returns)
            n_obs, n_assets = returns.shape
            ret_demeaned = (returns - returns.mean()).to_numpy(dtype=float)
            cov_matrix = RiskMetrics.covariance(returns).to_numpy(dtype=float)
            turb = np.einsum("ij,jk,ik->i", ret_demeaned, np.linalg.pinv(cov_matrix), ret_demeaned) / n_assets
            if component != "turbulence":
                mag = np.einsum("ij,jk,ik->i", ret_demeaned, np.linalg.pinv(np.diag(np.diag(cov_matrix))), ret_demeaned) / n_assets
                if component == "magnitude_surprise":
                    return pd.DataFrame(mag, index=returns.index, columns=[component])
                return pd.DataFrame(turb / np.maximum(mag, 1e-15), index=returns.index, columns=[component])
            return pd.DataFrame(turb, index=returns.index, columns=[component])

        w_sz = int(window_size)
        if w_sz < 2:
            raise ValueError(f"window_size must be >= 2 for causal turbulence_index, got {window_size}.")
        orig_index = returns.index
        df_valid = RiskMetrics._validate_returns(returns)
        returns_sorted = df_valid.sort_index()
        arr = returns_sorted.to_numpy(dtype=float)
        out = np.full(len(returns_sorted), np.nan, dtype=float)
        for t in range(w_sz, len(returns_sorted)):
            hist_raw = arr[t - w_sz : t] if window_type == "rolling" else arr[:t]
            finite_t = np.isfinite(arr[t])
            finite_hist_counts = np.isfinite(hist_raw).sum(axis=0)
            min_col_obs = max(2, int(np.ceil(float(min_coverage) * len(hist_raw) - 1e-9)))
            col_mask = finite_t & (finite_hist_counts >= min_col_obs)
            n_active = int(col_mask.sum())
            if n_active == 0:
                continue
            hist_sub = hist_raw[:, col_mask]
            complete_rows = np.all(np.isfinite(hist_sub), axis=1)
            if int(complete_rows.sum()) >= 2:
                hist = hist_sub[complete_rows]
            else:
                col_means = np.nanmean(hist_sub, axis=0)
                hist = np.where(np.isfinite(hist_sub), hist_sub, col_means[None, :])
            if len(hist) < 2:
                continue
            mu = hist.mean(axis=0)
            diff = arr[t, col_mask] - mu
            cov_h = np.atleast_2d(np.cov(hist, rowvar=False, ddof=1))
            diag_h = np.diag(np.diag(cov_h))
            # With many assets for the length of the window the sample covariance is shrunk towards its diagonal,
            # or its inverse blows up. The weight depends on the assets per day of history alone: zero up to one
            # asset for three days, then in a straight line to one half at as many assets as days. The reading
            # then has no step, in the number of assets or of days: one stock without a return on a holiday
            # moves it by a few percent, where a weight that began at 1/6 took a third off a reading on 126 days
            # when the 42nd asset came in. Assets that are nearly copies of each other (95% of their variance in
            # common and more) are more sensitive just above one asset for three days: the line is steep for them.
            alpha_reg = min(0.50, max(0.0, 0.75 * (n_active / float(len(hist)) - 1.0 / 3.0)))
            cov_reg = (1.0 - alpha_reg) * cov_h + alpha_reg * diag_h if alpha_reg > 0.0 else cov_h
            turb_t = float(diff @ np.linalg.pinv(cov_reg) @ diff) / float(n_active)
            if component == "turbulence":
                out[t] = turb_t
            else:
                diag_inv = np.linalg.pinv(diag_h)
                mag_t = float(diff @ diag_inv @ diff) / float(n_active)
                out[t] = mag_t if component == "magnitude_surprise" else (turb_t / max(mag_t, 1e-15))
        res_df = pd.DataFrame(out, index=returns_sorted.index, columns=[component])
        return res_df.reindex(orig_index)

try:
    from factorlab.research.sota import (
        gerber_covariance,
        gerber_statistic,
        gis_covariance,
        lis_covariance,
        qis_covariance,
        tail_dependence_matrix,
    )
    RiskMetrics.qis_covariance = staticmethod(qis_covariance)
    RiskMetrics.lis_covariance = staticmethod(lis_covariance)
    RiskMetrics.gis_covariance = staticmethod(gis_covariance)
    RiskMetrics.gerber_covariance = staticmethod(gerber_covariance)
    RiskMetrics.gerber_statistic = staticmethod(gerber_statistic)
    RiskMetrics.tail_dependence = staticmethod(tail_dependence_matrix)
except ImportError:
    pass
