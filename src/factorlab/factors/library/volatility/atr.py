import numpy as np
import pandas as pd
from typing import List

from factorlab.factors.library.volatility.base import VolFactor
from factorlab.features.transforms.dispersion import AverageTrueRange


class ATR(VolFactor):
    """
    Computes the Average True Range (ATR) volatility factor, with optional close-price normalization (NATR).
    """

    def __init__(
        self,
        high_col: str = 'high',
        low_col: str = 'low',
        close_col: str = 'close',
        normalize: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.name = 'ATR'
        self.description = "Computes the Average True Range volatility of an asset."
        self.high_col = high_col
        self.low_col = low_col
        self.close_col = close_col
        self.normalize = bool(normalize)

    @property
    def inputs(self) -> List[str]:
        return [self.high_col, self.low_col, self.close_col]

    def _compute_vol(self, df: pd.DataFrame) -> pd.DataFrame:
        vol_df = AverageTrueRange(
            high_col=self.high_col,
            low_col=self.low_col,
            close_col=self.close_col,
            output_col=self.output_col,
            window_type=self.window_type,
            window_size=self.window_size,
        ).compute(df)
        if self.normalize:
            denom = df[self.close_col].astype("float64").where(df[self.close_col] > 0.0, np.nan)
            vol_df[self.output_col] = (vol_df[self.output_col] / denom).replace([np.inf, -np.inf], np.nan)
        return vol_df
