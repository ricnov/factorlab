from __future__ import annotations
import pandas as pd
from factorlab.factors.library.trend.base import TrendFactor
from factorlab.features.transforms.normalization import Normalization
from factorlab.signals.continuous import ScoreSignal


class Breakout(TrendFactor):
    """
    Computes the breakout trend factor by normalizing price over a rolling window.
    """
    def __init__(self,
                 input_col: str = 'close',
                 method: str = 'min_max',
                 signal: bool = True,
                 signal_method: str | None = None,
                 window_type: str = 'rolling',
                 scale: bool = False,
                 **kwargs):
        """
        Constructor.

        Parameters
        ----------
        input_col: str, default 'close'
            Column name for closing price.
        method: str, {'min_max', 'percentile', 'zscore', 'iqr', 'mad'}, default 'min_max'
            Method to use for normalizing the price series.
        signal: bool, default True
            Whether to convert normalized values to a signal between -1 and 1.
        signal_method: str or None, default None
            Method to use for converting scores to signals. When None, defaults to 'min_max' for
            bounded [0, 1] methods ('min_max', 'percentile') and 'norm' for unbounded z-scores.
        """
        super().__init__(window_type=window_type, scale=scale, **kwargs)
        self.name = 'Breakout'
        self.description = 'Measures price relative to its recent range.'
        self.input_col = input_col
        self.method = method
        self.signal = signal
        if signal_method is None:
            self.signal_method = 'min_max' if method in {'min_max', 'percentile'} else 'norm'
        else:
            self.signal_method = signal_method

    def _compute_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the breakout signal.
        """
        norm_win = 'expanding' if self.window_type == 'expanding' else ('ewm' if (self.window_type == 'ewm' and self.method == 'zscore') else 'rolling')
        norm_transform = Normalization(input_col=self.input_col,
                                       output_col='scores',
                                       method=self.method,
                                       window_type=norm_win,
                                       window_size=self.window_size)
        trend_df = norm_transform.compute(df)

        if self.signal:
            trend_df = ScoreSignal(input_col='scores',
                                   output_col='trend',
                                   mapping=self.signal_method).compute(trend_df)
        else:
            trend_df = trend_df.rename(columns={'scores': 'trend'})

        return trend_df[['trend']]
