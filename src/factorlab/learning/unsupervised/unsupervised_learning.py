import pandas as pd
import numpy as np
from scipy.linalg import orth
from scipy.optimize import linear_sum_assignment

from typing import Optional, Union, Any, Tuple
from sklearn.decomposition import PCA
from tqdm import tqdm


class PCAWrapper:
    """
    Principal component analytics wrapper class.
    """
    def __init__(self,
                 data: Union[np.array, pd.DataFrame],
                 n_components: Optional[int] = None,
                 missing_values: str = 'drop_rows',
                 **kwargs: Any
                 ):
        """
        Initialize PCAWrapper object.

        Parameters
        ----------
        data: np.ndarray or pd.DataFrame
            Data matrix for principal component analytics
        n_components: int or float, default None
            Number of principal components, or percentage of variance explained.
        missing_values: str, {'drop_any_rows', 'drop_all_rows_any_cols'}, default 'drop_any_rows'
            How to handle missing values in the data.
            'drop_any_rows' - drop rows with any missing values,
            'drop_all_rows_any_cols' - drop rows where all columns have missing values and
            columns with any missing values.
        **kwargs: Optional keyword arguments, for PCA object. See sklearn.decomposition.PCA for details:
            https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
        """
        self.raw_data = data
        self.missing_values = missing_values
        self.index = None
        self.data = self.remove_missing()
        self.n_components = min(self.data.shape) if n_components is None else n_components
        self.kwargs = kwargs
        self.data_window = self.data.copy()
        self.pca = self.create_pca_instance()
        self.eigenvecs = None
        self.expl_var_ratio = None
        self.pcs = None

    def remove_missing(self) -> np.array:
        """
        Remove missing values from data.

        Returns
        -------
        data: np.ndarray
            Data matrix with missing values removed.
        """
        if self.missing_values not in ('drop_rows', 'drop_any_rows', 'drop_all_rows_any_cols'):
            raise ValueError(
                f"Invalid missing_values={self.missing_values!r}. "
                "Expected one of ('drop_rows', 'drop_any_rows', 'drop_all_rows_any_cols')."
            )
        if isinstance(self.raw_data, pd.DataFrame):
            if self.missing_values in ('drop_rows', 'drop_any_rows'):
                cleaned = self.raw_data.dropna()
            else:
                cleaned = self.raw_data.dropna(how='all').dropna(axis=1)
            self.index = cleaned.index
            self.data = cleaned.to_numpy(dtype=np.float64)

        elif isinstance(self.raw_data, np.ndarray):
            self.index = None
            if self.missing_values in ('drop_rows', 'drop_any_rows'):
                self.data = self.raw_data[~np.isnan(self.raw_data).any(axis=1)].astype(np.float64)
            else:
                not_all_nan_rows = ~np.isnan(self.raw_data).all(axis=1)
                temp = self.raw_data[not_all_nan_rows]
                not_any_nan_cols = ~np.isnan(temp).any(axis=0)
                self.data = temp[:, not_any_nan_cols].astype(np.float64)

        else:
            raise ValueError("Data must be pd.DataFrame or np.array.")

        return self.data

    def create_pca_instance(self) -> PCA:
        """
        Perform PCA.

        Returns
        -------
        pca: PCA
            PCA object.
        """
        self.pca = PCA(n_components=self.n_components, **self.kwargs)

        return self.pca

    def get_eigenvectors(self) -> np.ndarray:
        """
        Get eigenvectors from SVD decomposition.

        Returns
        -------
        eigenvecs: np.ndarray
            Eigenvectors from SVD decomposition.
        """
        # pca
        self.pca.fit(self.data_window)

        # eigenvectors
        self.eigenvecs = self.pca.components_.T

        return self.eigenvecs

    def correct_sign_pc1(self, pcs: np.ndarray) -> np.ndarray:
        """
        Constrain the sign of the first principal component to be consistent with the mean of the cross-section.

        Parameters
        ----------
        pcs: np.ndarray
            Principal components.

        Returns
        -------
        pcs: np.ndarray
            Principal components with first PC sign corrected.
        """
        # check sign of first PC (flip only PC1, preserving higher PCs)
        if pcs.shape[1] > 0 and np.dot(pcs[:, 0], np.mean(self.data_window, axis=1)) < 0:
            pcs = pcs.copy()
            pcs[:, 0] *= -1

        return pcs

    def get_pcs(self) -> Union[np.ndarray, pd.DataFrame]:
        """
        Get principal components.

        Returns
        -------
        pcs: np.ndarray or pd.DataFrame
            Principal components.
        """
        # pcs
        self.pcs = self.pca.fit_transform(self.data_window)

        # flip first PC
        self.pcs = self.correct_sign_pc1(self.pcs)

        # add index and cols if available
        if self.index is not None:
            self.pcs = pd.DataFrame(self.pcs, index=self.index[-self.pcs.shape[0]:])

        return self.pcs

    def get_expl_var_ratio(self) -> np.ndarray:
        """
        Get explained variance ratio from sklearn PCA implementation.

        Returns
        -------
        explained_var_ratio: np.ndarray
            Explained variance ratio.
        """
        # explained variance ratio
        self.expl_var_ratio = self.pca.fit(self.data_window).explained_variance_ratio_

        return self.expl_var_ratio

    def get_rolling_pcs(self, window_size: Optional[int] = None) -> Union[np.ndarray, pd.DataFrame]:
        """
        Get rolling principal components.

        Parameters
        ----------
        window_size: int, default None
            Size of rolling window (number of observations).

        Returns
        -------
        rolling_pcs: np.ndarray or pd.DataFrame
            Rolling principal components.
        """
        if window_size is None:
            window_size = int(self.n_components) if isinstance(self.n_components, (int, np.integer)) else min(self.data.shape)
        if window_size < 1 or window_size > self.data.shape[0]:
            raise ValueError(f"window_size must lie in [1, {self.data.shape[0]}], got {window_size}.")

        if isinstance(self.n_components, (int, np.integer)):
            k_eff = min(int(self.n_components), int(window_size), self.data.shape[1])
        else:
            k_eff = self.n_components
        local_pca = PCA(n_components=k_eff, **self.kwargs)

        rows = []
        for row in range(self.data.shape[0] - window_size + 1):
            self.data_window = self.data[row: row + window_size, :]
            pcs_win = local_pca.fit_transform(self.data_window)
            pcs_win = self.correct_sign_pc1(pcs_win)
            rows.append(pcs_win[-1])

        self.data_window = self.data.copy()
        self.pcs = np.vstack(rows) if rows else None

        if self.index is not None and self.pcs is not None:
            self.pcs = pd.DataFrame(self.pcs, index=self.index[-self.pcs.shape[0]:])

        return self.pcs

    def get_rolling_expl_var_ratio(self, window_size: Optional[int] = None) -> Union[np.ndarray, pd.DataFrame]:
        """
        Get rolling explained variance ratio.

        Parameters
        ----------
        window_size: int, default None
            Size of rolling window (number of observations).

        Returns
        -------
        rolling_expl_var_ratio: np.ndarray or pd.DataFrame
            Rolling explained variance ratio.
        """
        # window size
        if window_size is None:
            window_size = self.n_components
        if window_size < self.n_components:
            raise ValueError(f"Window size {window_size} is less than {self.n_components} n_components.")

        # get rolling window expl var
        out = None

        # loop through rows of data
        for row in range(self.data.shape[0] - window_size + 1):

            # set rolling window
            self.data_window = self.data[row: row + window_size, :]
            # get expl var ratio
            self.get_expl_var_ratio()

            if row == 0:
                out = self.expl_var_ratio
            else:
                out = np.vstack([out, self.expl_var_ratio])

        self.data_window = self.data.copy()
        self.expl_var_ratio = out

        # add index and cols if available
        if self.index is not None and self.expl_var_ratio is not None:
            self.expl_var_ratio = pd.DataFrame(self.expl_var_ratio, index=self.index[-self.expl_var_ratio.shape[0]:])

        return self.expl_var_ratio

    def get_expanding_pcs(self, min_obs: Optional[int] = None) -> Union[np.ndarray, pd.DataFrame]:
        """
        Get rolling principal components.

        Parameters
        ----------
        min_obs: int, default 1
            Mininum number of observations for expanding window computation.

        Returns
        -------
        exp_pcs: np.ndarray or pd.DataFrame
            Expanding principal components.
        """
        # min obs
        if min_obs is None:
            min_obs = min(self.data.shape)
        if min_obs < self.n_components:
            raise ValueError(f"Minimum observations {min_obs} is less than {self.n_components} n_components.")

        # get expanding window pcs
        out = None

        # loop through rows of data
        for row in range(min_obs, self.data.shape[0] + 1):

            # set expanding window
            self.data_window = self.data[: row, :]

            # get pcs
            self.get_pcs()

            if row == min_obs:
                if isinstance(self.pcs, pd.DataFrame):
                    out = self.pcs.values[-1]
                else:
                    out = self.pcs[-1]
            else:
                # add output to array
                if isinstance(self.pcs, pd.DataFrame):
                    out = np.vstack([out, self.pcs.values[-1]])
                else:
                    out = np.vstack([out, self.pcs[-1]])

        self.data_window = self.data.copy()
        self.pcs = out

        # add index and cols if available
        if self.index is not None and self.pcs is not None:
            self.pcs = pd.DataFrame(self.pcs, index=self.index[-self.pcs.shape[0]:], columns=range(self.pcs.shape[1]))

        return self.pcs

    def get_expanding_expl_var_ratio(self, min_obs: Optional[int] = None) -> Union[np.ndarray, pd.DataFrame]:
        """
        Get rolling explained variance ratio.

        Parameters
        ----------
        min_obs: int, default 1
            Mininum number of observations for expanding window computation.

        Returns
        -------
        exp_expl_var_ratio: np.ndarray or pd.DataFrame
            Expanding explained variance ratio.
        """
        # min obs
        if min_obs is None:
            min_obs = min(self.data.shape)
        if min_obs < self.n_components:
            raise ValueError(f"Minimum observations {min_obs} is less than {self.n_components} n_components.")

        # get expanding window expl var
        out = None

        # loop through rows of data
        for row in range(min_obs, self.data.shape[0] + 1):

            # set expanding window
            self.data_window = self.data[: row, :]
            # get expl var ratio
            self.get_expl_var_ratio()

            if row == min_obs:
                out = self.expl_var_ratio
            else:
                out = np.vstack([out, self.expl_var_ratio])

        self.data_window = self.data.copy()
        self.expl_var_ratio = out

        # add index and cols if available
        if self.index is not None and self.expl_var_ratio is not None:
            self.expl_var_ratio = pd.DataFrame(self.expl_var_ratio, index=self.index[-self.expl_var_ratio.shape[0]:])

        return self.expl_var_ratio


class R2PCA:
    """
    R2-PCA principal component analytics class.

    See details for R2-PCA: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4400158

    Parameters
    ----------
    data: np.ndarray or pd.DataFrame
        Data matrix for principal component analytics
    n_components: int, default None
        Number of principal components.
    svd_solver: str, {'auto', 'full', 'arpack', 'randomized'}, default='auto'
        SVD solver to use.
        See sklearn.decomposition.PCA for details:
        https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
    **kwargs: Optional keyword arguments, for PCA object. See sklearn.decomposition.PCA for details.

    """

    def __init__(self,
                 data: Union[np.ndarray, pd.DataFrame],
                 n_components: Optional[int] = None,
                 svd_solver: str = 'auto',
                 **kwargs: Any
                 ):
        """
        Initialize R2-PCA object.
        """
        self.raw_data = data
        self.df = pd.DataFrame(data) if not isinstance(data, pd.DataFrame) else data
        if isinstance(self.df.index, pd.MultiIndex):
            raise ValueError("R2PCA expects a wide single-index DataFrame (dates x tickers), got MultiIndex.")
        self.n_components = n_components
        self.svd_solver = svd_solver
        pca_kwargs = dict(kwargs)
        self.window_size = pca_kwargs.pop('window_size', None)
        self.min_obs = pca_kwargs.pop('min_obs', None)
        self.pca_kwargs = pca_kwargs

        # ticker mapping
        self.ticker_to_idx = {ticker: i for i, ticker in enumerate(self.df.columns)}

        # Internal state
        self.eigenvecs = None
        self.expl_var_ratio = None
        self.pcs = None
        self.alignment_scores = None

    @staticmethod
    def _project_row_with_missing(norm_row_values: np.ndarray, ev_mat: np.ndarray) -> np.ndarray:
        """Projects a normalized asset return vector onto eigenvectors, rescaling over observed assets if partial NaNs occur."""
        k_cols = ev_mat.shape[1]
        if k_cols == 0:
            return np.empty(0, dtype=float)
        finite_mask = np.isfinite(norm_row_values)
        if np.all(finite_mask):
            return np.dot(norm_row_values, ev_mat)
        if not np.any(finite_mask):
            return np.full(k_cols, np.nan, dtype=float)
        ev_sub = ev_mat[finite_mask, :]
        weight_sq = np.sum(ev_sub ** 2, axis=0)
        raw_proj = np.dot(norm_row_values[finite_mask], ev_sub)
        out = np.full(k_cols, np.nan, dtype=float)
        valid_comp = weight_sq > 1e-12
        out[valid_comp] = raw_proj[valid_comp] / weight_sq[valid_comp]
        return out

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
        # drop missing values
        clean_df = window_df.dropna(how='all').dropna(axis=1, how='any')
        # check if enough data
        if clean_df.empty or clean_df.shape[1] < 1:
            raise ValueError("Not enough data after cleaning missing values for PCA computation.")

        return clean_df

    def _normalize_data(self, data: pd.DataFrame) -> pd.DataFrame:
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
        # mu, sigma
        mu = data.mean()
        sigma = data.std()

        normalized_data = (data - mu) / sigma.replace(0, 1)  # avoid division by zero

        return normalized_data

    def correct_pc1_sign(self, eigenvecs: np.ndarray, window_data: pd.DataFrame) -> np.ndarray:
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
        if eigenvecs.shape[1] == 0:
            return eigenvecs
        # compute PC1 time series
        pc1_loadings = eigenvecs[:, 0]
        pc1_ts = np.dot(window_data.values, pc1_loadings)

        # compute market proxy (cross-sectional mean at each time t)
        market_proxy = window_data.mean(axis=1).values

        # Direct alignment check (flip ONLY PC1, leaving PC2..PCk intact)
        if np.dot(pc1_ts, market_proxy) < 0:
            eigenvecs = eigenvecs.copy()
            eigenvecs[:, 0] *= -1

        return eigenvecs

    def get_fixed_results(self) -> None:
        """
        Get PCA results for fixed data window.
        """
        # clean data
        clean_df = self._get_clean_window_data(self.df)

        # normalize data
        norm_df = self._normalize_data(clean_df)

        # fit PCA without overwriting self.n_components
        k_eff = min(norm_df.shape) if self.n_components is None else min(min(norm_df.shape), self.n_components)
        pca = PCA(n_components=k_eff, svd_solver=self.svd_solver, **self.pca_kwargs)
        pca.fit(norm_df)

        # raw eigenvectors from fit
        ev_raw = pca.components_.T  # (N_assets x K)
        # correct pc1 sign
        ev_corrected = self.correct_pc1_sign(ev_raw, norm_df)

        # calculate scores (PCs) using corrected loadings
        pcs_raw = np.dot(norm_df.values, ev_corrected)  # (N_obs x K)
        self.pcs = pd.DataFrame(pcs_raw, index=norm_df.index, columns=[f"PC{i + 1}" for i in range(pcs_raw.shape[1])])
        self.eigenvecs = pd.DataFrame(ev_corrected,
                                      index=norm_df.columns,
                                      columns=[f"EV{i + 1}" for i in range(ev_corrected.shape[1])])
        self.expl_var_ratio = pca.explained_variance_ratio_

    def get_pcs(self) -> pd.DataFrame:
        """
        Get principal components.

        Returns
        -------
        pcs: pd.DataFrame
            Principal components.
        """
        self.get_fixed_results()

        return self.pcs

    def get_eigenvectors(self) -> np.ndarray:
        """
        Get eigenvectors from SVD decomposition.

        Returns
        -------
        eigenvecs: np.ndarray
            Eigenvectors from SVD decomposition.
        """
        self.get_fixed_results()

        return self.eigenvecs

    def get_expl_var_ratio(self) -> np.ndarray:
        """
        Get explained variance ratio from sklearn PCA implementation.

        Returns
        -------
        explained_var_ratio: np.ndarray
            Explained variance ratio.
        """
        self.get_fixed_results()

        return self.expl_var_ratio

    def align_and_correct(self,
                          current_ev: np.ndarray,
                          clean_columns: pd.Index,
                          ref_ev: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Maps current eigenvectors to the full universe and corrects for ordering and
        sign flips using Hungarian matching onto reference component slots via
        common-intersection normalized cosine similarity.
        """
        clean_indices = [self.ticker_to_idx[col] for col in clean_columns]
        n_total = self.df.shape[1]
        n_comps = current_ev.shape[1]
        full_ev_np = np.full((n_total, n_comps), np.nan, dtype=float)
        full_ev_np[clean_indices, :] = current_ev

        if ref_ev is None:
            return np.nan_to_num(full_ev_np, nan=0.0), np.arange(n_comps, dtype=int), np.ones(n_comps, dtype=float)

        k_ref = ref_ev.shape[1]
        k_out = max(k_ref, n_comps)
        if k_ref < k_out:
            ref_pad = np.full((n_total, k_out), np.nan, dtype=float)
            ref_pad[:, :k_ref] = ref_ev
        else:
            ref_pad = ref_ev.copy()

        # Common-intersection normalized cosine similarity between ref_pad[:, r] and full_ev_np[:, c]
        corr_matrix = np.zeros((k_out, n_comps), dtype=float)
        for r in range(k_out):
            r_col = ref_pad[:, r]
            r_valid = np.isfinite(r_col) & (np.abs(r_col) > 0.0)
            if not np.any(r_valid):
                r_valid = np.isfinite(r_col)
            for c in range(n_comps):
                c_col = full_ev_np[:, c]
                common = r_valid & np.isfinite(c_col)
                if np.any(common):
                    rv = r_col[common]
                    cv = c_col[common]
                    denom = float(np.linalg.norm(rv) * np.linalg.norm(cv))
                    corr_matrix[r, c] = float(np.dot(rv, cv) / denom) if denom > 1e-12 else 0.0

        cost_matrix = -np.abs(corr_matrix)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        reordered_ev = np.full((n_total, k_out), np.nan, dtype=float)
        col_map = np.full(k_out, -1, dtype=int)
        similarities = np.full(k_out, np.nan, dtype=float)
        full_ev_zero = np.nan_to_num(full_ev_np, nan=0.0)

        for r, c in zip(row_ind, col_ind):
            vec = full_ev_zero[:, c].copy()
            if corr_matrix[r, c] < 0.0:
                vec *= -1.0
            reordered_ev[:, r] = vec
            col_map[r] = int(c)
            similarities[r] = float(np.clip(np.abs(corr_matrix[r, c]), 0.0, 1.0))

        return reordered_ev, col_map, similarities

    def get_rolling_results(self, window_size: int, step: int = 1, show_progress: bool = True) -> None:
        """
        Computes rolling PCA results.

        Parameters
        ----------
        window_size: int
            Size of the rolling window (number of observations).
        step: int, default 1
            Step size for filling results. For example, step=5 will compute PCA every 5 days and
            forward-fill results for the intermediate days.
        """
        if window_size > len(self.df):
            raise ValueError("Window size exceeds data length.")

        n_windows = len(self.df) - window_size + 1
        n_assets = self.df.shape[1]
        target_k = self.n_components if self.n_components is not None else n_assets
        dates = self.df.index[window_size - 1:]

        all_pcs = np.full((n_windows, target_k), np.nan)
        all_ev_ratios = np.full((n_windows, target_k), np.nan)
        all_similarities = np.full((n_windows, target_k), np.nan)
        all_eigenvecs = np.full((n_windows * n_assets, target_k), np.nan)

        ref_ev = None
        universe_cols = self.df.columns

        loop_iterator = tqdm(range(0, n_windows, step),
                             desc=f"Rolling PCA (Step={step})",
                             disable=not show_progress)

        for i in loop_iterator:
            window_raw = self.df.iloc[i: i + window_size]
            clean_df = self._get_clean_window_data(window_raw)
            norm_df = self._normalize_data(clean_df)

            window_mean = clean_df.mean()
            window_std = clean_df.std().replace(0, 1)

            k_eff = min(min(norm_df.shape), target_k)
            pca = PCA(n_components=k_eff, svd_solver=self.svd_solver, **self.pca_kwargs)
            pca.fit(norm_df)

            current_raw_ev = pca.components_.T
            current_raw_ev = self.correct_pc1_sign(current_raw_ev, norm_df)
            corrected_ev, col_map, sims = self.align_and_correct(current_raw_ev, norm_df.columns, ref_ev)

            clean_indices = universe_cols.get_indexer(norm_df.columns)
            ev_with_active_mask = np.full_like(corrected_ev, np.nan)
            ev_with_active_mask[clean_indices, :] = corrected_ev[clean_indices, :]
            if ref_ev is None:
                ref_ev = ev_with_active_mask.copy()
            else:
                k_out = corrected_ev.shape[1]
                new_ref = np.full((n_assets, k_out), np.nan, dtype=float)
                new_ref[:, :ref_ev.shape[1]] = ref_ev
                matched_slots = col_map >= 0
                new_ref[:, matched_slots] = ev_with_active_mask[:, matched_slots]
                ref_ev = new_ref

            n_comp_found = corrected_ev.shape[1]
            aligned_ev_clean = corrected_ev[clean_indices, :n_comp_found]
            matched_slots = col_map >= 0
            mapped_ratios = np.full(n_comp_found, np.nan, dtype=float)
            mapped_ratios[matched_slots] = pca.explained_variance_ratio_[col_map[matched_slots]]

            fill_until = min(i + step, n_windows)
            for j in range(i, fill_until):
                if j == i:
                    norm_row_values = norm_df.iloc[-1].values
                else:
                    day_idx = window_size - 1 + j
                    raw_row = self.df.iloc[day_idx][norm_df.columns]
                    norm_row_values = ((raw_row - window_mean) / window_std).values

                proj_pc = np.full(n_comp_found, np.nan, dtype=float)
                if np.any(matched_slots):
                    proj_pc[matched_slots] = self._project_row_with_missing(
                        norm_row_values, aligned_ev_clean[:, matched_slots]
                    )

                all_pcs[j, :n_comp_found] = proj_pc
                all_ev_ratios[j, :n_comp_found] = mapped_ratios
                all_similarities[j, :sims.shape[0]] = sims
                start_idx = j * n_assets
                all_eigenvecs[start_idx: start_idx + n_assets, :n_comp_found] = corrected_ev

        pc_cols = [f"PC{k + 1}" for k in range(target_k)]
        self.pcs = pd.DataFrame(all_pcs, index=dates, columns=pc_cols)
        self.expl_var_ratio = pd.DataFrame(all_ev_ratios, index=dates, columns=pc_cols)
        self.alignment_scores = pd.DataFrame(all_similarities, index=dates, columns=pc_cols)
        self.eigenvecs = pd.DataFrame(
            all_eigenvecs,
            index=pd.MultiIndex.from_product([dates, universe_cols], names=['date', 'ticker']),
            columns=[f"EV{k + 1}" for k in range(target_k)]
        ).sort_index()

    def get_expanding_results(self, min_obs: int, step: int = 1, show_progress: bool = True) -> None:
        """
        Computes expanding PCA results.

        Parameters
        ----------
        min_obs: int
            Minimum number of observations to start the expanding window.
        step: int, default 1
            Step size for filling results. For example, step=5 will compute PCA every 5 days and
            forward-fill results for the intermediate days.
        """
        if min_obs > len(self.df):
            raise ValueError("min_periods exceeds data length.")

        n_windows = len(self.df) - min_obs + 1
        n_assets = self.df.shape[1]
        target_k = self.n_components if self.n_components is not None else n_assets
        dates = self.df.index[min_obs - 1:]

        all_pcs = np.full((n_windows, target_k), np.nan)
        all_ev_ratios = np.full((n_windows, target_k), np.nan)
        all_similarities = np.full((n_windows, target_k), np.nan)
        all_eigenvecs = np.full((n_windows * n_assets, target_k), np.nan)

        ref_ev = None
        universe_cols = self.df.columns

        loop_iterator = tqdm(range(0, n_windows, step),
                             desc=f"Expanding PCA (Step={step})",
                             disable=not show_progress)

        for i in loop_iterator:
            window_raw = self.df.iloc[: i + min_obs]
            clean_df = self._get_clean_window_data(window_raw)
            norm_df = self._normalize_data(clean_df)

            window_mean = clean_df.mean()
            window_std = clean_df.std().replace(0, 1)

            k_eff = min(min(norm_df.shape), target_k)
            pca = PCA(n_components=k_eff, svd_solver=self.svd_solver, **self.pca_kwargs)
            pca.fit(norm_df)

            current_raw_ev = pca.components_.T
            current_raw_ev = self.correct_pc1_sign(current_raw_ev, norm_df)
            corrected_ev, col_map, sims = self.align_and_correct(current_raw_ev, norm_df.columns, ref_ev)

            clean_indices = universe_cols.get_indexer(norm_df.columns)
            ev_with_active_mask = np.full_like(corrected_ev, np.nan)
            ev_with_active_mask[clean_indices, :] = corrected_ev[clean_indices, :]
            if ref_ev is None:
                ref_ev = ev_with_active_mask.copy()
            else:
                k_out = corrected_ev.shape[1]
                new_ref = np.full((n_assets, k_out), np.nan, dtype=float)
                new_ref[:, :ref_ev.shape[1]] = ref_ev
                matched_slots = col_map >= 0
                new_ref[:, matched_slots] = ev_with_active_mask[:, matched_slots]
                ref_ev = new_ref

            n_comp_found = corrected_ev.shape[1]
            aligned_ev_clean = corrected_ev[clean_indices, :n_comp_found]
            matched_slots = col_map >= 0
            mapped_ratios = np.full(n_comp_found, np.nan, dtype=float)
            mapped_ratios[matched_slots] = pca.explained_variance_ratio_[col_map[matched_slots]]

            fill_until = min(i + step, n_windows)
            for j in range(i, fill_until):
                if j == i:
                    norm_row_values = norm_df.iloc[-1].values
                else:
                    day_idx = min_obs - 1 + j
                    raw_row = self.df.iloc[day_idx][norm_df.columns]
                    norm_row_values = ((raw_row - window_mean) / window_std).values

                proj_pc = np.full(n_comp_found, np.nan, dtype=float)
                if np.any(matched_slots):
                    proj_pc[matched_slots] = self._project_row_with_missing(
                        norm_row_values, aligned_ev_clean[:, matched_slots]
                    )

                all_pcs[j, :n_comp_found] = proj_pc
                all_ev_ratios[j, :n_comp_found] = mapped_ratios
                all_similarities[j, :sims.shape[0]] = sims
                start_idx = j * n_assets
                all_eigenvecs[start_idx: start_idx + n_assets, :n_comp_found] = corrected_ev

        pc_cols = [f"PC{k + 1}" for k in range(target_k)]
        self.pcs = pd.DataFrame(all_pcs, index=dates, columns=pc_cols)
        self.expl_var_ratio = pd.DataFrame(all_ev_ratios, index=dates, columns=pc_cols)
        self.alignment_scores = pd.DataFrame(all_similarities, index=dates, columns=pc_cols)
        self.eigenvecs = pd.DataFrame(
            all_eigenvecs,
            index=pd.MultiIndex.from_product([dates, universe_cols], names=['date', 'ticker']),
            columns=[f"EV{k + 1}" for k in range(target_k)]
        ).sort_index()

    def get_rolling_pcs(self, window_size: int) -> pd.DataFrame:
        """
        Returns the rolling principal component time series.

        Parameters
        ----------
        window_size: int
            Size of the rolling window (number of observations).

        Returns
        -------
        pd.DataFrame
            Rolling principal component time series.

        """
        self.get_rolling_results(window_size)
        return self.pcs

    def get_rolling_eigenvectors(self, window_size: int) -> pd.DataFrame:
        """
        Returns the rolling eigenvectors mapped to the full universe.

        Parameters
        ----------
        window_size: int
            Size of the rolling window (number of observations).

        Returns
        -------
        pd.DataFrame
            Rolling eigenvectors mapped to the full universe.
        """
        self.get_rolling_results(window_size)
        return self.eigenvecs

    def get_rolling_expl_var_ratio(self, window_size: int) -> pd.DataFrame:
        """
        Returns the rolling explained variance ratios.

        Parameters
        ----------
        window_size: int
            Size of the rolling window (number of observations).

        Returns
        -------
        pd.DataFrame
            Rolling explained variance ratios.

        """
        self.get_rolling_results(window_size)
        return self.expl_var_ratio

    def get_expanding_pcs(self, min_obs: int) -> pd.DataFrame:
        """
        Returns the expanding principal component time series.

        Parameters
        ----------
        min_obs: int
            Minimum number of observations to start expanding window.

        Returns
        -------
        pd.DataFrame
            Expanding principal component time series.

        """
        self.get_expanding_results(min_obs)
        return self.pcs

    def get_expanding_eigenvectors(self, min_obs: int) -> pd.DataFrame:
        """
        Returns the expanding eigenvectors mapped to the full universe.

        Parameters
        ----------
        min_obs: int
            Minimum number of observations to start expanding window.

        Returns
        -------
        pd.DataFrame
            Expanding eigenvectors mapped to the full universe.

        """
        self.get_expanding_results(min_obs)
        return self.eigenvecs

    def get_expanding_expl_var_ratio(self, min_obs: int) -> pd.DataFrame:
        """
        Returns the expanding explained variance ratios.

        Parameters
        ----------
        min_obs: int
            Minimum number of observations to start expanding window.

        Returns
        -------
        pd.DataFrame
            Expanding explained variance ratios.

        """
        self.get_expanding_results(min_obs)
        return self.expl_var_ratio


class PPCA:
    """
    Probabilistic PCA class.
    """
    def __init__(self,
                 data: Union[np.array, pd.DataFrame],
                 min_obs: int = 10,
                 min_feat: int = 5,
                 n_components: Optional[int] = None,
                 thresh: float = 1E-4,
                 random_state: Optional[int] = None
                 ):
        """
        Initialize PPCA object.

        Parameters
        ----------
        data: np.array or pd.DataFrame
            Data matrix for principal component analytics
        min_obs: int, default 10
            Minimum number of observations for each feature (col).
        min_feat: int, default 5
            Minimum number of features for each observation (row).
        n_components: int, default None
            Number of principal components.
        thresh: float, default 1E-4
            Threshold for convergence.
        random_state: int, optional
            Optional seed for reproducible EM initialization.
        """
        self.n_cols = None
        self.n_rows = None
        self.feature_means = None
        self.tot_missing_vals = None
        self.missing_vals = None
        self.index = None
        self._centered_init = None
        self._imputed_centered = None
        self.raw_data = data
        self.min_obs = min_obs
        self.min_feat = min_feat
        self.random_state = random_state
        self.data = self.preprocess_data()
        self.n_components = min(self.data.shape) if n_components is None else min(min(self.data.shape), n_components)
        self.thresh = thresh
        self.data_window = self.data.copy()
        self.eigenvecs = None
        self.eigenvals = None
        self.expl_var_ratio = None
        self.pcs = None

    def preprocess_data(self) -> np.array:
        """
        Preprocess data.

        Returns
        -------
        data: np.array
            Centered initial data with missing values imputed to 0.
        """
        if isinstance(self.raw_data, pd.DataFrame):
            arr = self.raw_data.to_numpy(dtype=np.float64).copy()
            raw_idx = self.raw_data.index
        elif isinstance(self.raw_data, np.ndarray):
            arr = self.raw_data.astype(np.float64, copy=True)
            raw_idx = None
        else:
            raise ValueError("Data must be pd.DataFrame or np.array.")

        arr[~np.isfinite(arr)] = np.nan

        valid_cols = np.sum(~np.isnan(arr), axis=0) >= self.min_obs
        arr = arr[:, valid_cols]
        valid_rows = np.sum(~np.isnan(arr), axis=1) >= self.min_feat
        arr = arr[valid_rows]
        self.index = raw_idx[valid_rows] if raw_idx is not None else None

        if arr.size == 0 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError("No observations/features remain after min_obs and min_feat filtering.")

        self.missing_vals = np.isnan(arr)
        self.tot_missing_vals = int(np.sum(self.missing_vals))
        self.feature_means = np.nanmean(arr, axis=0)
        self.n_rows, self.n_cols = arr.shape

        centered = arr - self.feature_means
        if self.tot_missing_vals > 0:
            centered[self.missing_vals] = 0.0

        self._centered_init = centered.copy()
        self._imputed_centered = centered.copy()
        self.data = centered.copy()
        return self.data

    def em_algo(self, max_iter: int = 500) -> np.array:
        """
        EM algorithm.

        Returns
        -------
        C: np.array
            Factor loading subspace matrix (n_cols x n_components).
        """
        work = self._centered_init.copy()
        rng = np.random.default_rng(self.random_state)
        C = rng.normal(loc=0.0, scale=1.0, size=(self.n_cols, self.n_components))
        CtC = C.T @ C
        X = work @ C @ np.linalg.pinv(CtC)
        recon_data = X @ C.T
        if self.tot_missing_vals > 0:
            recon_data[self.missing_vals] = 0.0
        denom_obs = max(1, self.n_rows * self.n_cols - self.tot_missing_vals)
        ss = max(float(np.sum((recon_data - work) ** 2) / denom_obs), 1e-15)

        count = 1
        old = np.inf
        threshold = self.thresh
        eye_k = np.identity(self.n_components)

        while count and count <= max_iter:
            Sx = np.linalg.pinv(eye_k + CtC / ss)
            ss_old = max(float(ss), 1e-15)
            if self.tot_missing_vals > 0:
                proj = X @ C.T
                work[self.missing_vals] = proj[self.missing_vals]

            X = (work @ C @ Sx) / ss_old
            SumXtX = X.T @ X
            M = SumXtX + self.n_rows * Sx
            C = (work.T @ X) @ np.linalg.pinv(M)
            CtC = C.T @ C
            ss = max(
                float(
                    (np.sum((X @ C.T - work) ** 2) + self.n_rows * np.sum(CtC * Sx) + self.tot_missing_vals * ss_old)
                    / (self.n_rows * self.n_cols)
                ),
                1e-15,
            )

            sign_sx, logdet_sx = np.linalg.slogdet(Sx)
            if sign_sx <= 0 or not np.isfinite(logdet_sx):
                eigs_sx = np.clip(np.linalg.eigvalsh(0.5 * (Sx + Sx.T)), 1e-18, None)
                logdet_sx = float(np.sum(np.log(eigs_sx)))

            objective = (
                self.n_rows * self.n_cols
                + self.n_rows * (self.n_cols * np.log(ss) + np.trace(Sx) - logdet_sx)
                + np.trace(SumXtX)
                - self.tot_missing_vals * np.log(ss_old)
            )
            rel_ch = np.abs(1.0 - objective / old) if np.isfinite(old) and abs(old) > 1e-15 else np.inf
            old = objective

            count += 1
            if rel_ch < threshold and count > 5:
                count = 0

        self._imputed_centered = work
        return C

    def decompose(self) -> np.array:
        """
        Decompose data matrix using EM algorithm.

        Returns
        -------
        C: np.array
            Orthonormalized subspace matrix.
        """
        if getattr(self, "_C_subspace", None) is not None and self.eigenvecs is not None and self.eigenvals is not None:
            return self._C_subspace

        C = self.em_algo()
        C = orth(C)
        if C.shape[1] == 0:
            C = np.eye(self.n_cols, self.n_components)
        proj = self._imputed_centered @ C
        cov_matrix = np.atleast_2d(np.cov(proj, rowvar=False))
        eigenvals, eigenvecs = np.linalg.eigh(0.5 * (cov_matrix + cov_matrix.T))
        eigenvals = np.clip(eigenvals.real, 0.0, None)
        idx = np.argsort(eigenvals)[::-1]
        self.eigenvecs = eigenvecs[:, idx].real
        self.eigenvals = eigenvals[idx]
        # Reconstructed expected complete data in original feature units (idempotent across calls)
        self.data = self._imputed_centered + self.feature_means
        self._C_subspace = C

        return C

    def get_eigenvectors(self) -> np.array:
        """
        Get eigenvectors.

        Returns
        -------
        eig: np.array
            Eigenvectors.
        """
        C = self.decompose()
        C = np.dot(C, self.eigenvecs)

        norms = np.linalg.norm(C.T, axis=1, keepdims=True)
        norms = np.where(norms > 1e-15, norms, 1.0)
        norm_eig = C.T / norms
        flip_indices = np.argmax(np.abs(norm_eig), axis=1)
        sign = np.sign(C.T[np.arange(len(norm_eig)), flip_indices].reshape(-1, 1))
        sign = np.where(sign == 0.0, 1.0, sign)
        eig = (C.T * sign).T

        return eig

    def get_pcs(self) -> Union[np.array, pd.DataFrame]:
        """
        Get principal components.

        Returns
        -------
        pcs: np.array or pd.DataFrame
            Principal components.
        """
        eig = self.get_eigenvectors()
        # Project centered expected complete data (not uncentered self.data!)
        pcs = np.dot(self._imputed_centered, eig)
        pcs = pcs[:, :self.n_components]

        if self.index is not None:
            pcs = pd.DataFrame(pcs, index=self.index[-pcs.shape[0]:], columns=range(pcs.shape[1]))

        return pcs

    def get_expl_var_ratio(self) -> np.array:
        """
        Get explained variance ratio relative to total variance across all imputed features.

        Returns
        -------
        var_exp: np.array
            Explained variance ratio.
        """
        self.decompose()
        ddof = 1 if self._imputed_centered.shape[0] > 1 else 0
        full_var = float(np.sum(np.var(self._imputed_centered, axis=0, ddof=ddof)))
        tot_var = max(full_var, float(np.sum(self.eigenvals)))
        self.expl_var_ratio = (self.eigenvals / tot_var) if tot_var > 1e-15 else np.zeros_like(self.eigenvals)

        return self.expl_var_ratio[: self.n_components]
