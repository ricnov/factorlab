"""
Leakage-Free Financial Cross-Validation Splitters for FactorLab:
    src/factorlab/learning/cross_validation.py

Audit Passes 3 & 6 Fixes:
  - Pass 3: Conservatively fills `NaT` in `eval_times` with `unique_dates[-1]`.
  - Pass 6 P0 Math Fixes:
      * Embargo is anchored strictly AFTER `test_max_t1 = t1[test_mask].max()` per
        Lopez de Prado (2018, Ch. 7.4.2), preventing multi-period `horizon` purge
        windows from swallowing the post-test embargo!
      * Aligns `eval_times` by index (`reindex(X.index)`) and enforces `t1 >= timestamps`.
      * Adds `CombinatorialPurgedCV.get_path_assignments()` to reconstruct all
        phi = (k / N) * C(N, k) complete out-of-sample backtest paths cleanly.
"""

from itertools import combinations
from typing import Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


class PurgedKFold:
    """Scikit-learn compatible Purged K-Fold Cross-Validation with Embargo (Lopez de Prado, 2018)."""

    def __init__(self, n_splits: int = 5, embargo_pct: float = 0.01, horizon: int = 1):
        if n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {n_splits}.")
        if not (0.0 <= embargo_pct < 0.5):
            raise ValueError(f"embargo_pct must lie in [0.0, 0.5), got {embargo_pct}.")
        if horizon < 0:
            raise ValueError(f"horizon must be >= 0, got {horizon}.")
        self.n_splits = int(n_splits)
        self.embargo_pct = float(embargo_pct)
        self.horizon = int(horizon)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    @staticmethod
    def _extract_timestamps(X: Union[pd.DataFrame, pd.Series]) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(X.index.get_level_values(0)) if isinstance(X.index, pd.MultiIndex) else pd.DatetimeIndex(X.index)

    def _resolve_eval_times(
        self,
        X: Union[pd.DataFrame, pd.Series],
        timestamps: pd.DatetimeIndex,
        unique_dates: pd.DatetimeIndex,
        eval_times: Optional[pd.Series],
    ) -> pd.DatetimeIndex:
        date_pos = unique_dates.searchsorted(timestamps)
        default_t1 = unique_dates[np.minimum(date_pos + self.horizon, len(unique_dates) - 1)]
        if eval_times is None:
            return default_t1

        if isinstance(eval_times, pd.Series):
            if eval_times.index.equals(X.index):
                aligned = eval_times
            elif len(eval_times.index.intersection(X.index)) > 0:
                aligned = eval_times.reindex(X.index)
            elif len(eval_times) == len(X):
                aligned = eval_times
            else:
                raise ValueError("eval_times length/index does not match X.")
            t1_idx = pd.DatetimeIndex(aligned.to_numpy())
        else:
            if len(eval_times) != len(X):
                raise ValueError("eval_times length must match X.")
            t1_idx = pd.DatetimeIndex(eval_times)

        # Align timezone to timestamps before filling NaT or comparing (Pandas 3.x unit-safe)
        if timestamps.tz is not None:
            if t1_idx.tz is None:
                t1_idx = t1_idx.tz_localize(timestamps.tz)
            else:
                t1_idx = t1_idx.tz_convert(timestamps.tz)
        elif t1_idx.tz is not None:
            t1_idx = t1_idx.tz_localize(None)

        # Align datetime resolution (e.g. datetime64[us] vs datetime64[ns]) without raw .asi8 ns cast
        ts_unit = getattr(timestamps.dtype, "unit", None)
        if ts_unit is not None and hasattr(t1_idx, "as_unit"):
            t1_idx = t1_idx.as_unit(ts_unit)

        t1_s = pd.Series(t1_idx, index=np.arange(len(timestamps)))
        def_s = pd.Series(default_t1, index=np.arange(len(timestamps)))
        ts_s = pd.Series(timestamps, index=np.arange(len(timestamps)))
        t1_filled = t1_s.fillna(def_s)
        t1_causal = t1_filled.where(t1_filled >= ts_s, ts_s)
        return pd.DatetimeIndex(t1_causal)

    @staticmethod
    def _embargo_end_date(
        test_max_t1: pd.Timestamp, unique_dates: pd.DatetimeIndex, embargo_steps: int
    ) -> pd.Timestamp:
        """Anchors embargo strictly after `test_max_t1` per Lopez de Prado (2018, Ch. 7.4.2)."""
        t1_pos = int(np.clip(unique_dates.searchsorted(test_max_t1, side="right") - 1, 0, len(unique_dates) - 1))
        return unique_dates[min(t1_pos + embargo_steps, len(unique_dates) - 1)]

    @staticmethod
    def _coerce_groups_eval_times(groups, eval_times):
        if eval_times is None and groups is not None:
            if isinstance(groups, pd.DatetimeIndex) or (
                isinstance(groups, (pd.Series, np.ndarray)) and pd.api.types.is_datetime64_any_dtype(groups)
            ):
                return groups
        return eval_times

    def split(
        self,
        X: Union[pd.DataFrame, pd.Series],
        y=None,
        groups=None,
        eval_times: Optional[pd.Series] = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        eval_times = self._coerce_groups_eval_times(groups, eval_times)
        timestamps = self._extract_timestamps(X)
        unique_dates = pd.DatetimeIndex(timestamps.unique()).sort_values()
        n_dates = len(unique_dates)
        if n_dates < self.n_splits:
            raise ValueError(f"Unique dates ({n_dates}) < n_splits ({self.n_splits}).")

        t1 = self._resolve_eval_times(X, timestamps, unique_dates, eval_times)
        embargo_steps = int(np.ceil(n_dates * self.embargo_pct))
        date_folds = np.array_split(np.arange(n_dates), self.n_splits)
        all_pos = np.arange(len(X))

        for fold_idx in date_folds:
            test_start, test_end = unique_dates[fold_idx[0]], unique_dates[fold_idx[-1]]
            test_mask = (timestamps >= test_start) & (timestamps <= test_end)
            test_max_t1 = t1[test_mask].max()

            overlap_mask = (timestamps <= test_max_t1) & (t1 >= test_start)
            if embargo_steps > 0:
                embargo_end = self._embargo_end_date(test_max_t1, unique_dates, embargo_steps)
                embargo_mask = (timestamps > test_max_t1) & (timestamps <= embargo_end)
            else:
                embargo_mask = np.zeros(len(X), dtype=bool)

            train_mask = (~test_mask) & (~overlap_mask) & (~embargo_mask)
            yield all_pos[train_mask], all_pos[test_mask]


class CombinatorialPurgedCV(PurgedKFold):
    """Combinatorial Purged Cross-Validation (CPCV) per Lopez de Prado (2018, Ch. 12)."""

    def __init__(self, n_splits: int = 6, n_test_splits: int = 2, embargo_pct: float = 0.01, horizon: int = 1):
        super().__init__(n_splits=n_splits, embargo_pct=embargo_pct, horizon=horizon)
        if not (1 <= n_test_splits < n_splits):
            raise ValueError("Require 1 <= n_test_splits < n_splits.")
        self.n_test_splits = int(n_test_splits)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        from math import comb
        return comb(self.n_splits, self.n_test_splits)

    def get_n_paths(self) -> int:
        return (self.get_n_splits() * self.n_test_splits) // self.n_splits

    def get_path_assignments(self) -> Dict[int, List[Tuple[int, int]]]:
        """
        Returns mapping `{path_id: [(split_idx, group_id), ...]}` covering all
        `N` chronological groups in order for each of the `phi = get_n_paths()` backtest paths.
        """
        n_paths = self.get_n_paths()
        next_path_for_group = {g: 0 for g in range(self.n_splits)}
        paths: Dict[int, List[Tuple[int, int]]] = {p: [] for p in range(n_paths)}
        for split_idx, test_groups in enumerate(combinations(range(self.n_splits), self.n_test_splits)):
            for gid in test_groups:
                p_id = next_path_for_group[gid]
                paths[p_id].append((split_idx, gid))
                next_path_for_group[gid] += 1
        for p_id in paths:
            paths[p_id].sort(key=lambda pair: pair[1])
        return paths

    def split(
        self,
        X: Union[pd.DataFrame, pd.Series],
        y=None,
        groups=None,
        eval_times: Optional[pd.Series] = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        eval_times = self._coerce_groups_eval_times(groups, eval_times)
        timestamps = self._extract_timestamps(X)
        unique_dates = pd.DatetimeIndex(timestamps.unique()).sort_values()
        n_dates = len(unique_dates)
        if n_dates < self.n_splits:
            raise ValueError(f"Unique dates ({n_dates}) < n_splits ({self.n_splits}).")

        t1 = self._resolve_eval_times(X, timestamps, unique_dates, eval_times)
        embargo_steps = int(np.ceil(n_dates * self.embargo_pct))
        date_folds = np.array_split(np.arange(n_dates), self.n_splits)
        all_pos = np.arange(len(X))

        for test_group_ids in combinations(range(self.n_splits), self.n_test_splits):
            test_mask = np.zeros(len(X), dtype=bool)
            excluded_mask = np.zeros(len(X), dtype=bool)
            for gid in test_group_ids:
                fold_idx = date_folds[gid]
                t_start, t_end = unique_dates[fold_idx[0]], unique_dates[fold_idx[-1]]
                g_test = (timestamps >= t_start) & (timestamps <= t_end)
                test_mask |= g_test
                g_max_t1 = t1[g_test].max()
                excluded_mask |= g_test | ((timestamps <= g_max_t1) & (t1 >= t_start))
                if embargo_steps > 0:
                    emb_end = self._embargo_end_date(g_max_t1, unique_dates, embargo_steps)
                    excluded_mask |= (timestamps > g_max_t1) & (timestamps <= emb_end)
            yield all_pos[~excluded_mask], all_pos[test_mask]
