import pandas as pd
from typing import Optional, Any, Union
from copy import deepcopy
from tqdm import tqdm
from abc import abstractmethod

from factorlab.core.base_transform import BaseTransform
from factorlab.core.time_series.window_outputs import WindowOutputCollector


class WindowTransform(BaseTransform):
    """
    Base class for time-windowed transforms.

    This wrapper enforces a point-in-time contract by fitting on a window
    and transforming only the current (and optionally forward-filled) rows.
    """

    def __init__(self,
                 base_transform: BaseTransform,
                 step: int = 1,
                 show_progress: bool = True,
                 output_collector: Optional[WindowOutputCollector] = None):
        """
        Initialize the windowed transform wrapper.

        Parameters
        ----------
        base_transform : BaseTransform
            The transformation to apply on each window.
        step : int, default 1
            Number of observations to skip between window fits. Must be >= 1.
        show_progress : bool, default True
            Whether to display a progress bar.
        """
        super().__init__()
        if step < 1:
            raise ValueError("step must be >= 1.")
        self.base_transform = base_transform
        self.step = step
        self.show_progress = show_progress
        self._prev_fitted_params = None
        self._fit_history: Optional[pd.DataFrame] = None
        self._output_collector = output_collector or getattr(base_transform, "window_output_collector", None)

    @staticmethod
    def _sort_chronological(X: pd.DataFrame) -> pd.DataFrame:
        if isinstance(X.index, pd.MultiIndex):
            return X if X.index.is_monotonic_increasing else X.sort_index()
        return X if X.index.is_monotonic_increasing else X.sort_index()

    def fit(self, X: Union[pd.Series, pd.DataFrame], y: Any = None) -> 'WindowTransform':
        """
        Persist chronological training context so out-of-sample `transform(X_test)`
        can causally evaluate windows shorter than `window_size`.
        """
        df = X.to_frame() if isinstance(X, pd.Series) else X
        self._fit_history = self._sort_chronological(df).copy()
        self._prev_fitted_params = None
        self._train_last_fitted_params = None
        self._is_fitted = True
        return self

    @abstractmethod
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Subclasses must implement rolling/expanding transform behavior."""
        raise NotImplementedError

    def _apply_window_logic(self,
                            X: pd.DataFrame,
                            is_rolling: bool,
                            window_size: Optional[int] = None) -> pd.DataFrame:
        """
        Applies the windowing logic to fit and transform the data in a point-in-time manner using the base_transform.
        """
        if window_size is None:
            raise ValueError("window_size must be provided.")
        if window_size < 1:
            raise ValueError("window_size must be >= 1.")

        X_df = X.to_frame() if isinstance(X, pd.Series) else X
        was_unsorted = not X_df.index.is_monotonic_increasing
        X_sorted = self._sort_chronological(X_df)

        is_multi = isinstance(X_sorted.index, pd.MultiIndex)
        oos_mode = False
        X_work = X_sorted

        if self._is_fitted and self._fit_history is not None and not self._fit_history.empty and not X_sorted.empty:
            if is_multi == isinstance(self._fit_history.index, pd.MultiIndex):
                hist_last = (
                    self._fit_history.index.get_level_values(0).max()
                    if is_multi
                    else self._fit_history.index.max()
                )
                curr_first = (
                    X_sorted.index.get_level_values(0).min()
                    if is_multi
                    else X_sorted.index.min()
                )
                if curr_first > hist_last:
                    oos_mode = True
                    if is_rolling:
                        if getattr(self, "_train_last_fitted_params", None) is None:
                            X_work = pd.concat([self._fit_history, X_sorted], axis=0)
                        elif window_size > 1:
                            if is_multi:
                                h_dates = self._fit_history.index.get_level_values(0).unique().sort_values()
                                tail_dates = h_dates[-(window_size - 1):]
                                prefix = self._fit_history.loc[self._fit_history.index.get_level_values(0).isin(tail_dates)]
                            else:
                                prefix = self._fit_history.iloc[-(window_size - 1):]
                            X_work = pd.concat([prefix, X_sorted], axis=0)
                    else:
                        X_work = pd.concat([self._fit_history, X_sorted], axis=0)

        if is_multi:
            unique_dates = X_work.index.get_level_values(0).unique().sort_values()
            n_obs = len(unique_dates)
        else:
            unique_dates = None
            n_obs = len(X_work)

        if window_size > n_obs:
            raise ValueError("window_size exceeds data length.")

        results = []
        start_idx = window_size
        if oos_mode and is_rolling and getattr(self, "_train_last_fitted_params", None) is not None:
            self._prev_fitted_params = deepcopy(self._train_last_fitted_params)
        else:
            self._prev_fitted_params = None
        if self._output_collector is not None:
            self._output_collector.reset()

        total_steps = range(start_idx, n_obs + 1, self.step)
        pbar = tqdm(total_steps, desc="Window Computation", disable=not self.show_progress)

        # Collect any forward target columns whose h-step labels are not yet realized at the end of `window`
        target_horizons = {}
        def _collect_th(node):
            if node is None:
                return
            if hasattr(node, "steps") and isinstance(node.steps, list):
                for _, st in node.steps:
                    _collect_th(st)
                return
            if node.__class__.__name__ in {"RollingTransform", "ExpandingTransform"}:
                return
            sub_t = getattr(node, "_transformer", None)
            if sub_t is not None:
                _collect_th(sub_t)
            t_col = getattr(node, "target_col", None)
            if isinstance(t_col, str) and t_col:
                if node.__class__.__name__ == "OptimalICFactorCombiner" and getattr(node, "window_type", None) != "fixed":
                    return
                raw_h = getattr(node, "horizon", 0)
                h = int(raw_h) if raw_h is not None else 0
                if h > 0:
                    target_horizons[t_col] = max(target_horizons.get(t_col, 0), h)

        _collect_th(self.base_transform)

        for i in pbar:
            fill_until = min(i + self.step, n_obs + 1)
            if is_multi:
                win_dates = unique_dates[i - window_size: i] if is_rolling else unique_dates[:i]
                tgt_dates = unique_dates[i - 1: fill_until - 1]
                lvl0 = X_work.index.get_level_values(0)
                window = X_work.loc[lvl0.isin(win_dates)]
                target_slice = X_work.loc[lvl0.isin(tgt_dates)]
                fit_window = window
                if target_horizons:
                    cols_to_purge = [tc for tc, h in target_horizons.items() if h > 0 and tc in window.columns]
                    if cols_to_purge:
                        import numpy as np
                        fit_window = window.copy()
                        w_lvl0 = fit_window.index.get_level_values(0)
                        for tc in cols_to_purge:
                            h = target_horizons[tc]
                            purge_dates = win_dates[max(0, len(win_dates) - h):]
                            fit_window.loc[w_lvl0.isin(purge_dates), tc] = np.nan
            else:
                if is_rolling:
                    window = X_work.iloc[i - window_size: i]
                else:
                    window = X_work.iloc[:i]
                target_slice = X_work.iloc[i - 1: fill_until - 1]
                fit_window = window
                if target_horizons:
                    cols_to_purge = [tc for tc, h in target_horizons.items() if h > 0 and tc in window.columns]
                    if cols_to_purge:
                        import numpy as np
                        fit_window = window.copy()
                        for tc in cols_to_purge:
                            h = target_horizons[tc]
                            col_loc = fit_window.columns.get_loc(tc)
                            fit_window.iloc[max(0, len(fit_window) - h):, col_loc] = np.nan

            self.base_transform.fit(fit_window)

            if self._prev_fitted_params is not None:
                self.base_transform.align(self._prev_fitted_params)

            res = self.base_transform.transform(target_slice)
            results.append(res)

            if self._output_collector is not None and hasattr(self.base_transform, "window_outputs"):
                window_output = self.base_transform.window_outputs()
                if window_output:
                    self._output_collector.append(window_output, target_slice.index)

            self._prev_fitted_params = deepcopy(self.base_transform._fitted_params)

        if not oos_mode:
            self._train_last_fitted_params = deepcopy(self._prev_fitted_params)

        output = pd.concat(results)
        if oos_mode:
            keep = output.index.isin(X_df.index)
            output = output.loc[keep]

        if was_unsorted and X_df.index.is_unique:
            orig_pos = [idx for idx in X_df.index if idx in output.index]
            output = output.reindex(orig_pos)

        if self._output_collector is not None:
            collected = self._output_collector.finalize()
            for key, value in collected.items():
                setattr(self, key, value)
                setattr(self.base_transform, key, value)

        self.output = output
        self.base_transform.output = output

        return output


class RollingTransform(WindowTransform):
    """Applies a transformation over a sliding window of fixed size.

    Prefer the `window_size` argument; `window` is kept for backward compatibility.
    """

    def __init__(self,
                 base_transform: BaseTransform,
                 window_size: Optional[int] = None,
                 step: int = 1,
                 show_progress: bool = True,
                 output_collector: Optional[WindowOutputCollector] = None):
        """
        Initialize the rolling window transform.

        Parameters
        ----------
        base_transform : BaseTransform
            The transformation to apply on each rolling window.
        window_size : int
            Size of the rolling window. Must be >= 1.
        step : int, default 1
            Number of observations to skip between window fits. Must be >= 1.
        show_progress : bool, default True
            Whether to display a progress bar.
        """
        super().__init__(base_transform, step, show_progress, output_collector)
        self.window_size = window_size
        if self.window_size is None:
            raise ValueError("Provide window_size.")
        if self.window_size < 1:
            raise ValueError("window_size must be >= 1.")

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the rolling window transformation.

        Parameters
        ----------
        X : pd.DataFrame
            Input data.

        Returns
        -------
        pd.DataFrame
            Transformed data.
        """
        return self._apply_window_logic(X, is_rolling=True, window_size=self.window_size)


class ExpandingTransform(WindowTransform):
    """Applies a transformation over a window that grows with time."""

    def __init__(self,
                 base_transform: BaseTransform,
                 min_obs: int = 30,
                 step: int = 1,
                 show_progress: bool = True,
                 output_collector: Optional[WindowOutputCollector] = None):
        """
        Initialize the expanding window transform.

        Parameters
        ----------
        base_transform : BaseTransform
            The transformation to apply on each expanding window.
        min_obs : int, default 30
            Minimum number of observations before producing output. Must be >= 1.
        step : int, default 1
            Number of observations to skip between window fits. Must be >= 1.
        show_progress : bool, default True
            Whether to display a progress bar.
        """
        super().__init__(base_transform, step, show_progress, output_collector)
        self.min_obs = min_obs

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the expanding window transformation.

        Parameters
        ----------
        X : pd.DataFrame
            Input data.

        Returns
        -------
        pd.DataFrame
            Transformed data.
        """
        if self.min_obs < 1:
            raise ValueError("min_obs must be >= 1.")

        return self._apply_window_logic(X, is_rolling=False, window_size=self.min_obs)
