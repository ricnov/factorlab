import numpy as np
import pandas as pd

from factorlab.core.base_transform import BaseTransform
from factorlab.factors.library.liquidity import NotionalValue
from factorlab.core.utils.utils import to_dataframe


class LiquidityFilter(BaseTransform):
    """
    Filters the asset universe based on liquidity measures.

    Parameters
    ----------
    price_col : str
        The name of the price column.
    volume_col : str
        The name of the volume column.
    filter_col : str
        The name of the column to filter on (e.g., 'signal').
    thresh : float
        The liquidity threshold for filtering assets.
    rank : bool
        Whether to filter assets by liquidity ranking.
    n_assets : int
        The number of top most liquid assets to select if ranking is enabled.
    """

    def __init__(self,
                 price_col: str = "close",
                 volume_col: str = "volume",
                 filter_col: str = 'signal',
                 window_type: str = "rolling",
                 window_size: int = 30,
                 smooth: bool = True,
                 thresh: float = 1e6,
                 rank: bool = False,
                 n_assets: int = 10,
                 lags: int = 0
                 ):
        super().__init__(name="LiquidityFilter", description="Filters assets based on liquidity measures.")
        if int(lags) < 0:
            raise ValueError("lags must be >= 0.")
        if int(n_assets) < 1:
            raise ValueError("n_assets must be >= 1.")

        self.price_col = price_col
        self.volume_col = volume_col
        self.filter_col = filter_col
        self.liquidity_threshold = thresh
        self.rank = rank
        self.n_assets = int(n_assets)
        self.lags = int(lags)
        self.output_col = filter_col

        # Initialize the NotionalValue factor to compute liquidity
        self.liquidity_factor = NotionalValue(price_col=self.price_col,
                                              volume_col=self.volume_col,
                                              window_type=window_type,
                                              window_size=window_size,
                                              smooth=smooth)

    @property
    def inputs(self):
        return [self.price_col, self.volume_col, self.filter_col]

    def fit(self, X: pd.DataFrame, y=None) -> 'LiquidityFilter':
        """Fit method to validate inputs."""
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        if self.rank and not isinstance(df_input.index, pd.MultiIndex):
            raise ValueError("LiquidityFilter(rank=True) requires a MultiIndex (date, ticker) DataFrame.")
        self.liquidity_factor.fit(df_input)
        self._is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the liquidity filter to select eligible assets."""
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_out = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_out)
        is_mi = isinstance(df_out.index, pd.MultiIndex)
        if self.rank and not is_mi:
            raise ValueError("LiquidityFilter(rank=True) requires a MultiIndex (date, ticker) DataFrame.")

        df = self.liquidity_factor.transform(df_out.copy(deep=True))
        liq_col = self.liquidity_factor.output_col if self.liquidity_factor.output_col in df.columns else 'NotionalValue'

        liq_s = df[liq_col].astype(float)
        if self.lags > 0:
            s_sorted = liq_s.sort_index()
            liq_s = (
                s_sorted.groupby(level=1).shift(self.lags)
                if is_mi
                else s_sorted.shift(self.lags)
            ).reindex(df.index)

        if self.rank:
            # Exclude halted / zero-volume / negative-liquidity stocks before cross-sectional ranking
            pos_liq = liq_s.sort_index().where(liq_s.sort_index() > 0.0, np.nan)
            ranks = pos_liq.groupby(level=0).rank(ascending=False, method='min').reindex(df.index)
            eligible = ranks.notna() & (ranks <= self.n_assets)
        else:
            eligible = liq_s.notna() & (liq_s > 0.0) & (liq_s >= self.liquidity_threshold)

        df_out[self.filter_col] = df_out[self.filter_col].where(eligible, np.nan)
        return df_out

