import pandas as pd
import numpy as np
from typing import List

from factorlab.core.utils.utils import grouped, maybe_droplevel
from factorlab.factors.library.volatility.base import VolFactor


class GarmanKlass(VolFactor):
    """
    Computes the Garman-Klass volatility of an asset.

    This factor calculates the volatility of an asset's returns using the
    Garman-Klass volatility estimator, which is based on the open, high,
    low, and close prices of the asset over a specified window.

    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.name = 'GarmanKlass'
        self.description = 'Computes the volatility of an asset\'s returns using the Garman-Klass estimator.'

    @property
    def inputs(self) -> List[str]:
        """
        Required input columns.
        Override in subclasses as needed.
        """
        return ['open', 'high', 'low', 'close']

    def _compute_vol(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the Garman-Klass volatility of the asset.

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
        co = np.log(df_s['close'] / df_s['open']) ** 2

        const = 2.0 * np.log(2.0) - 1.0
        gk_bar = 0.5 * hl - const * co

        g = grouped(gk_bar)
        if self.window_type == 'rolling':
            gk_var = g.rolling(self.window_size).mean()
        elif self.window_type == 'ewm':
            gk_var = g.ewm(span=self.window_size, min_periods=2).mean()
        elif self.window_type == 'expanding':
            gk_var = g.expanding(min_periods=2).mean()
        else:
            raise ValueError(f"Unsupported window_type '{self.window_type}'.")

        vol = np.sqrt(maybe_droplevel(gk_var).clip(lower=0.0))

        out = df.copy()
        out[self.output_col] = vol.reindex(df.index)
        return out
