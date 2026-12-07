from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Optional
from factorlab.factors.library.trend.base import TrendFactor
from factorlab.features.transforms.dispersion import Dispersion
from factorlab.features.transforms.returns import LogReturn


class Energy(TrendFactor):
    """
    Computes the energy trend factor, E = mc^2, where E is energy, m is mass (volatility or VaR)
    and c is the speed (price momentum).

    Parameters
    ----------
    mass_method: str, {'std', 'var'}, default 'std'
        Method to compute mass. 'std' uses volatility, 'var' uses Value at Risk.
    perc: float, default 0.05
        Percentile for VaR calculation if mass_method is 'var'.
    """
    def __init__(self,
                 input_col: str = 'close',
                 mass_method='std',
                 perc: Optional[float] = 0.05,
                 window_type: str = "rolling",
                 scale: bool = False,
                 smooth: bool = False,
                 **kwargs):
        super().__init__(window_type=window_type, scale=scale, smooth=smooth, **kwargs)
        self.name = 'Energy'
        self.description = 'Measures the energy of price movements, combining momentum and volatility.'
        self.input_col = input_col
        self.mass_method = mass_method
        self.perc = perc

    def _compute_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the energy signal.
        """
        # price change (speed c)
        sub = df[[self.input_col]]
        speed_s = LogReturn(lags=self.window_size, input_col=self.input_col, output_col='speed').compute(sub)['speed']

        # 1-period log returns for mass estimation
        ret = LogReturn(lags=1, input_col=self.input_col, output_col='ret').compute(sub)[['ret']]

        win_type = self.window_type if self.window_type in ('rolling', 'expanding', 'ewm') else 'rolling'
        if self.mass_method == 'std':
            mass_s = Dispersion(input_col='ret', method='std', window_type=win_type, window_size=self.scaling_window).compute(ret)['std'].abs()
        else:
            q_win = 'expanding' if win_type == 'expanding' else 'rolling'
            left_tail = Dispersion(input_col='ret',
                                   method='quantile',
                                   q=self.perc,
                                   window_type=q_win,
                                   window_size=self.scaling_window).compute(ret)['quantile'].abs()
            right_tail = Dispersion(input_col='ret',
                                    method='quantile',
                                    q=1.0 - self.perc,
                                    window_type=q_win,
                                    window_size=self.scaling_window).compute(ret)['quantile'].abs()
            mass_s = pd.Series(np.where(speed_s > 0, left_tail, right_tail), index=speed_s.index, dtype="float64")

        # Directional kinetic energy: sign(c) * m * c^2 = m * c * |c|
        energy_s = mass_s * speed_s * speed_s.abs()
        return energy_s.to_frame('trend')
