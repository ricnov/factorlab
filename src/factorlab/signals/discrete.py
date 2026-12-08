import numpy as np
import pandas as pd
from typing import Union

from factorlab.signals.base import BaseSignal
from factorlab.core.utils.utils import to_dataframe


class Sign(BaseSignal):
    """
    Generates a discrete signal (-1, 0, 1) based on the sign of the input score.
    """

    def __init__(self,
                 input_col: str = 'score',
                 output_col: str = 'signal',
                 **kwargs):

        super().__init__(input_col=input_col, output_col=output_col, **kwargs)
        self.name = "SignSignal"
        self.description = "Generates a discrete trading signal from the sign of the score."
        self.input_col = input_col
        self.output_col = output_col

    def _compute_signal(self, X: Union[pd.Series, pd.DataFrame]) -> pd.Series:
        s = X[self.input_col].astype("float64")
        out = pd.Series(np.where(s.isna(), np.nan, np.sign(s)), index=X.index, name=self.output_col, dtype="float64")
        return out


class DiscreteZScoreSignal(BaseSignal):
    """
    Generates a discrete signal (-1, 0, 1) based on Z-score thresholds.
    """

    def __init__(self,
                 input_col: str = 'score',
                 long_z_score: float = 1.5,
                 short_z_score: float = -1.5,
                 output_col: str = 'signal',
                 **kwargs):

        super().__init__(input_col=input_col, output_col=output_col, **kwargs)
        self.name = "ZScoreSignal"
        self.description = "Generates a discrete trading signal from Z-score thresholds."
        self.input_col = input_col
        self.long_z_score = long_z_score
        self.short_z_score = short_z_score
        self.output_col = output_col

        if long_z_score <= short_z_score:
            raise ValueError("long_z_score must be greater than short_z_score.")

    def _compute_signal(self, X: Union[pd.Series, pd.DataFrame]) -> pd.Series:
        s = X[self.input_col].astype("float64")
        sig = pd.Series(0.0, index=X.index, name=self.output_col, dtype="float64")
        sig.loc[s >= self.long_z_score] = 1.0
        sig.loc[s <= self.short_z_score] = -1.0
        sig.loc[s.isna()] = np.nan
        return sig


class DiscreteQuantileSignal(BaseSignal):
    """
    Generates a discrete signal (-1, 0, 1) based on cross-sectional or time-series quantile thresholds.
    """

    def __init__(self,
                 input_col: str = 'quantile',
                 output_col: str = 'signal',
                 axis: str = 'ts',
                 n_bins: int | None = None,
                 bins: int | None = None,
                 **kwargs):
        eff_bins = bins if bins is not None else n_bins
        if eff_bins is not None and int(eff_bins) < 2:
            raise ValueError("n_bins must be >= 2.")
        super().__init__(input_col=input_col, output_col=output_col, axis=axis, **kwargs)
        self.name = "QuantileSignal"
        self.description = "Generates a discrete trading signal from quantile thresholds."
        self.score_col = input_col
        self.output_col = output_col
        self.axis = axis
        self.n_bins = int(eff_bins) if eff_bins is not None else None

    def _compute_signal(self, X: Union[pd.Series, pd.DataFrame]) -> pd.Series:
        s_sorted = X[self.input_col].sort_index().astype("float64")

        if self.n_bins is not None:
            if self.axis == 'cs' and not isinstance(s_sorted.index, pd.MultiIndex):
                raise ValueError("Cross-section axis requires a MultiIndex DataFrame.")
            sig = pd.Series(0.0, index=s_sorted.index, name=self.output_col, dtype="float64")
            sig.loc[s_sorted >= float(self.n_bins)] = 1.0
            sig.loc[s_sorted <= 1.0] = -1.0
            sig.loc[s_sorted.isna()] = np.nan
            return sig.reindex(X.index)

        if self.axis == 'cs':
            if not isinstance(s_sorted.index, pd.MultiIndex):
                raise ValueError("Cross-section axis requires a MultiIndex DataFrame.")
            top_quantile = s_sorted.groupby(level=0).transform('max')
            bottom_quantile = s_sorted.groupby(level=0).transform('min')
        elif isinstance(s_sorted.index, pd.MultiIndex):
            top_quantile = s_sorted.groupby(level=1, group_keys=False).apply(lambda g: g.expanding().max())
            bottom_quantile = s_sorted.groupby(level=1, group_keys=False).apply(lambda g: g.expanding().min())
        else:
            top_quantile = s_sorted.expanding().max()
            bottom_quantile = s_sorted.expanding().min()

        sig = pd.Series(0.0, index=s_sorted.index, name=self.output_col, dtype="float64")
        has_spread = top_quantile > bottom_quantile
        sig.loc[has_spread & (s_sorted == top_quantile)] = 1.0
        sig.loc[has_spread & (s_sorted == bottom_quantile)] = -1.0
        sig.loc[s_sorted.isna()] = np.nan

        return sig.reindex(X.index)


class DiscreteRankSignal(BaseSignal):
    """
    Generates a discrete signal (-1, 0, 1) selecting the top and bottom `n_assets` by rank.
    """

    def __init__(self,
                 input_col: str = 'rank',
                 n_assets: int = 10,
                 output_col: str = 'signal',
                 axis: str = 'cs',
                 window_size: int = 30,
                 **kwargs):

        super().__init__(input_col=input_col, output_col=output_col, axis=axis, **kwargs)
        self.name = "RankSignal"
        self.description = "Generates a discrete trading signal from rank thresholds."
        self.score_col = input_col
        self.n_assets = int(n_assets)
        self.output_col = output_col
        self.axis = axis
        self.window_size = int(window_size)
        if self.n_assets < 1:
            raise ValueError("n_assets must be >= 1.")
        if self.axis == 'ts' and self.window_size < 2 * self.n_assets:
            raise ValueError(f"window_size ({self.window_size}) must be >= 2 * n_assets ({2 * self.n_assets}) for axis='ts'.")

    def _compute_signal(self, X: Union[pd.Series, pd.DataFrame]) -> pd.Series:
        df = to_dataframe(X).copy()
        self.validate_inputs(df)
        s_sorted = df[self.input_col].sort_index().astype("float64")

        if self.axis == 'cs':
            if not isinstance(s_sorted.index, pd.MultiIndex):
                raise ValueError("Cross-section axis ('cs') requires a MultiIndex DataFrame.")
            cs_count = s_sorted.groupby(level=0).transform('count')
            s_valid = s_sorted.where(cs_count >= 2 * self.n_assets)

            rank_desc = s_valid.groupby(level=0).rank(ascending=False, method='max')
            rank_asc = s_valid.groupby(level=0).rank(ascending=True, method='max')
            cs_min = s_valid.groupby(level=0).transform('min')
            cs_max = s_valid.groupby(level=0).transform('max')
            has_spread = cs_max > cs_min

            sig = pd.Series(0.0, index=s_sorted.index, name=self.output_col, dtype="float64")
            is_long = has_spread & (rank_desc <= self.n_assets)
            is_short = has_spread & (rank_asc <= self.n_assets)
            sig.loc[is_long & ~is_short] = 1.0
            sig.loc[is_short & ~is_long] = -1.0
            sig.loc[s_valid.isna()] = np.nan
            return sig.reindex(X.index)
        else:
            def _ts_rank_sig(g: pd.Series) -> pd.Series:
                min_p = max(2, 2 * self.n_assets)
                w_count = g.rolling(self.window_size, min_periods=min_p).count()
                w_rank = g.rolling(self.window_size, min_periods=min_p).rank(method='average')
                w_min = g.rolling(self.window_size, min_periods=min_p).min()
                w_max = g.rolling(self.window_size, min_periods=min_p).max()
                has_spread = w_max > w_min
                out = pd.Series(0.0, index=g.index, dtype="float64")
                out.loc[has_spread & (w_rank > (w_count - self.n_assets))] = 1.0
                out.loc[has_spread & (w_rank <= self.n_assets)] = -1.0
                out.loc[w_rank.isna() | g.isna()] = np.nan
                return out

            if isinstance(s_sorted.index, pd.MultiIndex):
                parts = [_ts_rank_sig(grp) for _, grp in s_sorted.groupby(level=1, sort=False)]
                sig = pd.concat(parts).reindex(X.index) if parts else pd.Series(dtype="float64", index=X.index)
            else:
                sig = _ts_rank_sig(s_sorted).reindex(X.index)
            return sig.rename(self.output_col)
