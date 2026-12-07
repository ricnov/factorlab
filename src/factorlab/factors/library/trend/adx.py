from __future__ import annotations
import pandas as pd
import numpy as np
from typing import List
from factorlab.factors.library.trend.base import TrendFactor
from factorlab.features.transforms.smoothing import WindowSmoother


class ADX(TrendFactor):
    """
    Computes the average directional index (ADX) of a price series, with optional signal conversion.
    """
    def __init__(self,
                 open_col: str = 'open',
                 high_col: str = 'high',
                 low_col: str = 'low',
                 close_col: str = 'close',
                 scale: bool = False,
                 smooth: bool = False,
                 central_tendency: str = 'mean',
                 signal: bool = True,
                 **kwargs):
        """
        Constructor.

        Parameters
        ----------
        open_col: str, default 'open'
            Column name for opening price.
        high_col: str, default 'high'
            Column name for highest price.
        low_col: str, default 'low'
            Column name for lowest price.
        close_col: str, default 'close'
            Column name for closing price.
        scale: bool, default False
            Whether to scale the trend values.
        smooth: bool, default False
            Whether to apply smoothing to the price series.
        central_tendency: str, {'mean', 'median'}, default 'mean'
            Central tendency measure for smoothing.
        signal: bool, default True
            Converts adx values to a signal in the range [-1, 1] if True.

        """
        super().__init__(scale=scale, smooth=smooth, **kwargs)
        self.name = 'ADX'
        self.description = 'Average Directional Index (ADX) Trend Factor'
        self.open_col = open_col
        self.high_col = high_col
        self.low_col = low_col
        self.close_col = close_col
        self.central_tendency = central_tendency
        self.signal = signal

    @property
    def inputs(self) -> List[str]:
        """
        Required input columns.
        Override in subclasses as needed.
        """
        return [self.open_col, self.high_col, self.low_col, self.close_col]

    def _compute_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the ADX indicator.
        """
        df_s = df[[self.high_col, self.low_col, self.close_col]].sort_index().astype("float64")
        is_multi = isinstance(df_s.index, pd.MultiIndex)

        prev_close = df_s[self.close_col].groupby(level=1).shift(1) if is_multi else df_s[self.close_col].shift(1)
        hilo = df_s[self.high_col] - df_s[self.low_col]
        hicl = (df_s[self.high_col] - prev_close).abs()
        locl = (df_s[self.low_col] - prev_close).abs()
        tr = pd.concat([hilo, hicl, locl], axis=1).max(axis=1).to_frame('tr')

        if is_multi:
            high_chg = df_s[self.high_col].groupby(level=1).diff()
            low_chg = df_s[self.low_col].groupby(level=1).shift(1) - df_s[self.low_col]
        else:
            high_chg = df_s[self.high_col].diff()
            low_chg = df_s[self.low_col].shift(1) - df_s[self.low_col]

        na_mask = high_chg.isna() | low_chg.isna()
        dm_pos_vals = np.where((high_chg > low_chg) & (high_chg > 0.0), high_chg, 0.0)
        dm_neg_vals = np.where((low_chg > high_chg) & (low_chg > 0.0), low_chg, 0.0)
        dm_pos_vals = np.where(na_mask, np.nan, dm_pos_vals)
        dm_neg_vals = np.where(na_mask, np.nan, dm_neg_vals)

        dm_pos = pd.DataFrame(dm_pos_vals, index=df_s.index, columns=['dm_pos'])
        dm_neg = pd.DataFrame(dm_neg_vals, index=df_s.index, columns=['dm_neg'])

        dm_pos_sm = WindowSmoother(input_cols='dm_pos',
                                   output_cols='dm_pos_smoothed',
                                   window_size=self.window_size,
                                   window_type=self.window_type,
                                   central_tendency=self.central_tendency).compute(dm_pos)['dm_pos_smoothed']
        dm_neg_sm = WindowSmoother(input_cols='dm_neg',
                                   output_cols='dm_neg_smoothed',
                                   window_size=self.window_size,
                                   window_type=self.window_type,
                                   central_tendency=self.central_tendency).compute(dm_neg)['dm_neg_smoothed']
        tr_sm = WindowSmoother(input_cols='tr',
                               output_cols='tr_smoothed',
                               window_size=self.window_size,
                               window_type=self.window_type,
                               central_tendency=self.central_tendency).compute(tr)['tr_smoothed']

        tr_denom = tr_sm.replace(0.0, np.nan)
        di_pos = 100.0 * (dm_pos_sm / tr_denom)
        di_neg = 100.0 * (dm_neg_sm / tr_denom)

        di_diff = di_pos - di_neg
        di_sum = di_pos + di_neg
        dx = np.where(
            di_sum == 0.0,
            0.0,
            100.0 * (di_diff / di_sum.replace(0.0, np.nan)),
        )
        dx = np.where(di_pos.isna() | di_neg.isna(), np.nan, dx)
        dx_df = pd.DataFrame(dx, index=df_s.index, columns=['dx'])

        if self.signal:
            adx = WindowSmoother(input_cols='dx',
                                 output_cols='trend',
                                 window_size=self.window_size,
                                 window_type=self.window_type,
                                 central_tendency=self.central_tendency).compute(dx_df)[['trend']]
            trend_df = (adx / 100.0).clip(-1.0, 1.0)
        else:
            adx = WindowSmoother(input_cols='dx',
                                 output_cols='trend',
                                 window_size=self.window_size,
                                 window_type=self.window_type,
                                 central_tendency=self.central_tendency).compute(dx_df.abs())[['trend']]
            trend_df = adx

        return trend_df.reindex(df.index)
