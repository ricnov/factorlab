import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from typing import Optional, Union, Any, Tuple
from scipy.optimize import linear_sum_assignment
from factorlab.core.base_transform import BaseTransform
from factorlab.core.time_series.window_outputs import PCAWindowOutputCollector


class R2PCA(BaseTransform):
    """
    R2-PCA principal component analytics class.

    See details for R2-PCA: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4400158

    Parameters
    ----------
    n_components: int, default None
        Number of principal components.
    svd_solver: str, {'auto', 'full', 'arpack', 'randomized'}, default='auto'
        SVD solver to use.
        See sklearn.decomposition.PCA for details:
        https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
    **kwargs: Optional keyword arguments, for PCA object. See sklearn.decomposition.PCA for details.
    """

    def __init__(self,
                 n_components: Optional[int] = None,
                 svd_solver: str = 'auto',
                 **kwargs: Any
                 ):
        super().__init__()
        self.n_components = n_components
        self.svd_solver = svd_solver
        self.pca_kwargs = kwargs
        self.window_output_collector = PCAWindowOutputCollector()

        # Internal state
        self._data: Optional[pd.DataFrame] = None
        self.ticker_to_idx: dict[str, int] = {}

        # Results storage
        self.output: Optional[pd.DataFrame] = None
        self.eigenvecs: Optional[pd.DataFrame] = None
        self.expl_var_ratio: Optional[Union[pd.DataFrame, np.ndarray]] = None
        self.alignment_scores: Optional[pd.DataFrame] = None

        # For rolling/expanding outputs
        self._window_outputs: dict[str, Any] = {}

    def _get_clean_window_data(self, window_df: pd.DataFrame) -> pd.DataFrame:
        """
        Filters a window to only include assets (columns) that have no
        missing values for the duration of this specific window.

        Parameters
        ----------
        window_df : pd.DataFrame
            DataFrame for the current rolling window.

        Returns
        -------
        clean_df : pd.DataFrame
            Cleaned DataFrame with rows and columns with missing values removed.
        """
        clean_df = window_df.dropna(how='all').dropna(axis=1, how='any')
        if clean_df.empty or clean_df.shape[1] < (self.n_components or 1):
            raise ValueError("Not enough data after cleaning missing values for PCA computation.")

        return clean_df

    @staticmethod
    def _normalize_data(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        """
        Normalizes the data to have zero mean and unit variance.

        Parameters:
        -----------
        data : pd.DataFrame
            The data (Observations x Assets).

        Returns:
        --------
        normalized_data : pd.DataFrame
            The normalized data.
        """
        mu = data.mean()
        sigma = data.std().replace(0, 1)
        normalized_data = (data - mu) / sigma
        return normalized_data, mu, sigma

    @staticmethod
    def correct_pc1_sign(eigenvecs: np.ndarray, window_data: pd.DataFrame) -> np.ndarray:
        """
        Ensures PC1 is positively correlated with the cross-sectional market return.

        Parameters:
        -----------
        eigenvecs : np.ndarray
            Loadings matrix (Assets x Components) from PCA.fit().
        window_data : pd.DataFrame
            The returns data (Observations x Assets).

        Returns:
        --------
        eigenvecs : np.ndarray
            Loadings matrix with PC1 sign corrected.
        """
        eigenvecs = eigenvecs.copy()
        pc1_loadings = eigenvecs[:, 0]
        pc1_ts = np.dot(window_data.values, pc1_loadings)
        market_proxy = window_data.mean(axis=1).values
        if np.dot(pc1_ts, market_proxy) < 0:
            eigenvecs[:, 0] *= -1
        return eigenvecs

    @staticmethod
    def _pad_vector(vec: np.ndarray, target_k: int) -> np.ndarray:
        """
        Pads a vector with NaNs to reach the target length of target_k.

        Parameters:
        -----------
        vec : np.ndarray
            The input vector to pad.
        target_k : int
            The desired length of the output vector.

        Returns:
        --------
        padded_vec : np.ndarray
            The input vector padded with NaNs to reach target_k length.

        """
        out = np.full(target_k, np.nan)
        out[:vec.shape[0]] = vec
        return out

    def fit(self,
            X: Union[pd.Series, pd.DataFrame],
            y: Optional[Union[pd.Series, pd.DataFrame]] = None
            ) -> 'R2PCA':
        """
        Fit the R2-PCA model to the data in X.

        Parameters
        ----------
        X: Union[pd.Series, pd.DataFrame]
            Input data to fit the model on. Should be a DataFrame of returns with shape (
        y: Optional[Union[pd.Series, pd.DataFrame]], optional
            Optional target data (not used in unsupervised learning, but included for API consistency).

        Returns
        -------
        self : R2PCA
            The fitted R2PCA instance.

        """
        # Ensure input is a DataFrame and store it for potential use in alignment
        df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        if isinstance(df.index, pd.MultiIndex):
            raise ValueError("R2PCA expects a wide SingleIndex DataFrame (dates x assets); unstack MultiIndex first.")
        self._data = df
        # Create a mapping of tickers to their column indices for later use in alignment
        self.ticker_to_idx = {ticker: i for i, ticker in enumerate(df.columns)}

        # clean data for PCA fitting
        clean_df = self._get_clean_window_data(df)
        norm_df, mu, sigma = self._normalize_data(clean_df)

        # number of components
        target_k = self.n_components if self.n_components is not None else df.shape[1]
        k_eff = min(min(norm_df.shape), target_k)

        # fit PCA on normalized, cleaned data
        pca = PCA(n_components=k_eff, svd_solver=self.svd_solver, **self.pca_kwargs)
        pca.fit(norm_df)

        # get eigenvectors and correct PC1 sign
        ev_raw = pca.components_.T
        ev_corrected = self.correct_pc1_sign(ev_raw, norm_df)

        # map to full universe
        n_assets = df.shape[1]
        full_ev = np.zeros((n_assets, target_k))
        clean_indices = df.columns.get_indexer(clean_df.columns)
        full_ev[clean_indices, :k_eff] = ev_corrected

        # store fresh fitted parameters for transform and alignment (clearing any stale align() keys)
        self._fitted_params = {
            'mu': mu,
            'sigma': sigma,
            'clean_columns': clean_df.columns,
            'universe_cols': df.columns,
            'target_k': target_k,
            'k_eff': k_eff,
            'eigenvectors_full': full_ev,
            'expl_var_ratio_raw': pca.explained_variance_ratio_,
            'expl_var_ratio': self._pad_vector(pca.explained_variance_ratio_, target_k),
            'alignment_scores': self._pad_vector(np.ones(k_eff), target_k),
        }

        # Fixed-results attributes for consistent access after fit()
        pc_cols = [f"PC{i + 1}" for i in range(target_k)]
        ev_cols = [f"EV{i + 1}" for i in range(target_k)]

        pcs_raw = np.dot(norm_df.values, ev_corrected)
        pcs_full = np.full((pcs_raw.shape[0], target_k), np.nan)
        pcs_full[:, :k_eff] = pcs_raw
        self.output = pd.DataFrame(pcs_full, index=norm_df.index, columns=pc_cols)
        self.eigenvecs = pd.DataFrame(full_ev, index=df.columns, columns=ev_cols)
        self.expl_var_ratio = pd.DataFrame(
            np.atleast_2d(self._fitted_params['expl_var_ratio']),
            index=[norm_df.index[-1]],
            columns=pc_cols
        )
        self.alignment_scores = pd.DataFrame(
            np.atleast_2d(self._fitted_params['alignment_scores']),
            index=[norm_df.index[-1]],
            columns=pc_cols
        )

        self._is_fitted = True
        return self

    def align(self, previous_params: dict) -> None:
        """
        Maps current eigenvectors to the full universe and aligns them to the reference eigenvectors
        from previous_params using the Hungarian algorithm on common-universe cosine similarity.
        """
        curr_ev = self._fitted_params['eigenvectors_full']
        ref_ev = previous_params.get('eigenvectors_aligned', previous_params.get('eigenvectors_full'))

        if ref_ev is None:
            self._fitted_params['eigenvectors_aligned'] = curr_ev
            return

        target_k = self._fitted_params['target_k']
        k_eff = self._fitted_params['k_eff']
        curr_ev_eff = curr_ev[:, :k_eff]
        ref_cols_avail = min(ref_ev.shape[1], target_k)
        prev_mask = previous_params.get('active_mask')
        if prev_mask is not None and len(prev_mask) >= ref_cols_avail:
            active_ref_slots = np.where(np.asarray(prev_mask[:ref_cols_avail], dtype=bool))[0]
        else:
            ref_norms = np.linalg.norm(np.nan_to_num(ref_ev[:, :ref_cols_avail], nan=0.0), axis=0)
            active_ref_slots = np.where(ref_norms > 1e-12)[0]
        if len(active_ref_slots) == 0:
            active_ref_slots = np.arange(min(previous_params.get('k_eff', ref_cols_avail), ref_cols_avail))
        ref_ev_eff = np.nan_to_num(ref_ev[:, active_ref_slots], nan=0.0)

        # Common-intersection normalized cosine similarity (handles asset turnover cleanly)
        corr_matrix = np.zeros((ref_ev_eff.shape[1], curr_ev_eff.shape[1]), dtype=float)
        for r_i in range(ref_ev_eff.shape[1]):
            rv = ref_ev_eff[:, r_i]
            for c_i in range(curr_ev_eff.shape[1]):
                cv = curr_ev_eff[:, c_i]
                common = (np.abs(rv) > 1e-15) & (np.abs(cv) > 1e-15)
                if np.any(common):
                    rn = float(np.linalg.norm(rv[common]))
                    cn = float(np.linalg.norm(cv[common]))
                    if rn > 1e-15 and cn > 1e-15:
                        corr_matrix[r_i, c_i] = float(np.clip(np.dot(rv[common], cv[common]) / (rn * cn), -1.0, 1.0))

        cost_matrix = -np.abs(corr_matrix)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        aligned_full = np.zeros((curr_ev.shape[0], target_k))
        scores_full = np.full(target_k, np.nan)
        expl_raw = self._fitted_params['expl_var_ratio_raw']
        expl_full = np.full(target_k, np.nan)
        active_mask = np.zeros(target_k, dtype=bool)

        for r_idx, c in zip(row_ind, col_ind):
            slot = int(active_ref_slots[r_idx])
            vec = curr_ev_eff[:, c].copy()
            if corr_matrix[r_idx, c] < 0 or (corr_matrix[r_idx, c] == 0.0 and np.dot(vec, ref_ev_eff[:, r_idx]) < 0):
                vec *= -1
            aligned_full[:, slot] = vec
            scores_full[slot] = np.abs(corr_matrix[r_idx, c])
            expl_full[slot] = expl_raw[c]
            active_mask[slot] = True

        if k_eff > len(col_ind):
            matched_c = set(col_ind.tolist())
            unmatched_c = [c for c in range(k_eff) if c not in matched_c]
            free_slots = [s for s in range(target_k) if not active_mask[s]]
            for slot, c in zip(free_slots, unmatched_c):
                aligned_full[:, slot] = curr_ev_eff[:, c]
                scores_full[slot] = np.nan
                expl_full[slot] = expl_raw[c]
                active_mask[slot] = True

        self._fitted_params['eigenvectors_aligned'] = aligned_full
        self._fitted_params['col_map'] = col_ind
        self._fitted_params['active_mask'] = active_mask
        self._fitted_params['alignment_scores'] = scores_full
        self._fitted_params['expl_var_ratio'] = expl_full

        universe_cols = self._fitted_params.get('universe_cols', list(range(curr_ev.shape[0])))
        pc_cols = [f"PC{i + 1}" for i in range(target_k)]
        ev_cols = [f"EV{i + 1}" for i in range(target_k)]
        last_idx = self.expl_var_ratio.index if isinstance(self.expl_var_ratio, pd.DataFrame) else [0]
        self.eigenvecs = pd.DataFrame(aligned_full, index=universe_cols, columns=ev_cols)
        self.expl_var_ratio = pd.DataFrame(np.atleast_2d(expl_full), index=last_idx, columns=pc_cols)
        self.alignment_scores = pd.DataFrame(np.atleast_2d(scores_full), index=last_idx, columns=pc_cols)

    @staticmethod
    def _project_with_missing(norm_vals: np.ndarray, ev_mat: np.ndarray) -> np.ndarray:
        """Projects normalized returns onto unit eigenvectors, rescaling cleanly across partial OOS NaNs."""
        if not np.isnan(norm_vals).any():
            return np.dot(norm_vals, ev_mat)
        out = np.full((norm_vals.shape[0], ev_mat.shape[1]), np.nan, dtype=float)
        for r_idx in range(norm_vals.shape[0]):
            row = norm_vals[r_idx]
            obs = np.isfinite(row)
            if not np.any(obs):
                continue
            ev_sub = ev_mat[obs]
            weight_sq = np.sum(ev_sub ** 2, axis=0)
            proj = row[obs] @ ev_sub
            out[r_idx] = np.where(weight_sq > 1e-12, proj / weight_sq, np.nan)
        return out

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """
        Transforms the input data X into principal component space using the fitted eigenvectors and
        normalization parameters.
        """
        if not self._is_fitted:
            raise RuntimeError("Transform called before fit.")

        df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        if isinstance(df.index, pd.MultiIndex):
            raise ValueError("R2PCA expects a wide SingleIndex DataFrame (dates x assets); unstack MultiIndex first.")
        cols = self._fitted_params['clean_columns']
        mu = self._fitted_params['mu']
        sigma = self._fitted_params['sigma']
        universe_cols = self._fitted_params['universe_cols']
        target_k = self._fitted_params['target_k']
        k_eff = self._fitted_params['k_eff']
        ev_full = self._fitted_params.get('eigenvectors_aligned', self._fitted_params['eigenvectors_full'])
        active_mask = self._fitted_params.get('active_mask', None)

        norm_df = (df.reindex(columns=cols) - mu) / sigma
        clean_indices = universe_cols.get_indexer(cols)

        pc_cols = [f"PC{k + 1}" for k in range(target_k)]
        pcs_full = np.full((norm_df.shape[0], target_k), np.nan)
        if active_mask is not None:
            ev_active = ev_full[clean_indices][:, active_mask]
            pcs_full[:, active_mask] = self._project_with_missing(norm_df.to_numpy(dtype=float), ev_active)
        else:
            ev_clean = ev_full[clean_indices, :k_eff]
            pcs_full[:, :k_eff] = self._project_with_missing(norm_df.to_numpy(dtype=float), ev_clean)

        pcs = pd.DataFrame(pcs_full, index=df.index, columns=pc_cols)
        self.output = pcs

        self._window_outputs = {
            'eigenvectors_full': ev_full,
            'expl_var_ratio': self._fitted_params['expl_var_ratio'],
            'alignment_scores': self._fitted_params['alignment_scores'],
            'target_k': target_k,
            'universe_cols': universe_cols
        }

        return pcs

    @property
    def pcs(self) -> Optional[pd.DataFrame]:
        """
        Returns the most recent PCs.

        If the transform has been used inside a WindowTransform, prefer the
        aggregated window output stored on the instance.
        """
        return getattr(self, "output", None)

    def window_outputs(self) -> dict:
        return self._window_outputs
