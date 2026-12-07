import pandas as pd
from typing import List, Union, Optional
from factorlab.factors.base import Factor
from factorlab.core.utils.utils import to_dataframe


class Size(Factor):
    """
    Computes the size factor, optionally applying log transformation and/or
    smoothing to the input size metric (e.g., market capitalization).

    This factor is typically computed as the negative logarithm of market cap
    to align with common factor investing convention (smaller firm = higher size factor value).


    Parameters
    ----------
    size_col : str
        Column name for the size metric (e.g., market cap).
    sign_flip : bool, default True
        If True, flips the sign of the computed size values.
    **kwargs:
        Additional keyword arguments.

    """

    def __init__(self,
                 size_col: str,
                 log: bool = True,
                 smooth: bool = False,
                 window_type: str = 'rolling',
                 window_size: int = 30,
                 sign_flip: bool = True,
                 **kwargs):
        super().__init__(name='Size',
                         description='Size factor',
                         category='Size',
                         tags=['size', 'market_cap'])

        self.size_col = size_col
        self.log = log
        self.smooth = smooth
        self.window_type = window_type
        self.window_size = window_size
        self.sign_flip = sign_flip
        self.kwargs = kwargs

    @property
    def inputs(self) -> List[str]:
        """Required input columns."""
        return [self.size_col]

    def _generate_name(self) -> str:
        """
        Generates a standardized name for the factor based on its parameters.
        """
        name_parts = [self.name, self.size_col]

        return "_".join(name_parts)

    def fit(self, X: Union[pd.Series, pd.DataFrame], y: Optional[Union[pd.Series, pd.DataFrame]] = None):
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)

    def _transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        import numpy as np
        from factorlab.core.utils.utils import grouped, maybe_droplevel

        s = X[self.size_col].astype("float64").copy()
        if self.log:
            s = np.log(s.where(s > 0.0, np.nan))

        if self.smooth:
            s_sorted = s.sort_index()
            g = grouped(s_sorted)
            if self.window_type == 'ewm':
                s_smooth = g.ewm(span=self.window_size).mean()
            elif self.window_type == 'expanding':
                s_smooth = g.expanding().mean()
            else:
                s_smooth = g.rolling(self.window_size, min_periods=1).mean()
            s = maybe_droplevel(s_smooth, level=0).reindex(X.index)

        if self.sign_flip:
            s = -s

        X[self._generate_name()] = s.astype("float64")
        return X
