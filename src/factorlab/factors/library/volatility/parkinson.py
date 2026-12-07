import pandas as pd
import numpy as np
from typing import List

from factorlab.core.utils.utils import grouped, maybe_droplevel
from factorlab.factors.library.volatility.base import VolFactor


class Parkinson(VolFactor):
    """
    Computes the Parkinson's volatility of an asset.

    This factor calculates the volatility of an asset's returns using the
    Parkinson's volatility estimator, which is based on the high and low prices
    of the asset over a specified window.

    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.name = 'Parkinson'
        self.description = 'Computes the volatility of an asset\'s returns using the Parkinson estimator.'

    @property
    def inputs(self) -> List[str]:
        """
        Required input columns.
        Override in subclasses as needed.
        """
        return ['high', 'low']

    def _compute_vol(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the Parkinson's volatility of the asset.

        Parameters
        ----------
        df : pd.DataFrame
            The input DataFrame containing the required columns.

        Returns
        -------
        pd.DataFrame
            A new DataFrame with the computed vol values in the specified output column.

        Raises
        ------
        ValueError
            If the input DataFrame is missing the required columns for computation.
        """
        df_s = df[self.inputs].sort_index().astype(float).where(lambda x: x > 0.0, np.nan)
        hl = np.log(df_s['high'] / df_s['low']) ** 2
        const = 1.0 / (4.0 * np.log(2.0))

        g = grouped(hl)
        if self.window_type == 'rolling':
            mean_hl = g.rolling(self.window_size).mean()
        elif self.window_type == 'ewm':
            mean_hl = g.ewm(span=self.window_size, min_periods=2).mean()
        elif self.window_type == 'expanding':
            mean_hl = g.expanding(min_periods=2).mean()
        else:
            raise ValueError(f"Unsupported window_type '{self.window_type}'.")

        vol = np.sqrt((const * maybe_droplevel(mean_hl)).clip(lower=0.0))

        out = df.copy()
        out[self.output_col] = vol.reindex(df.index)
        return out
