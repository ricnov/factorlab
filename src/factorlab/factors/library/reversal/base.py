"""Auto-installed by apply_factorlab_upgrades.py from p0_factor_and_cost_patches.py."""

from abc import ABC, abstractmethod
from typing import List, Optional, Union

import pandas as pd

from factorlab.core.utils.utils import to_dataframe
from factorlab.factors.base import Factor


class ReversalFactor(Factor, ABC):
    """Fixed ReversalFactor returning `[self.input_col]` in `inputs`."""

    def __init__(
        self,
        input_col: str = "close",
        central_tendency: str = "mean",
        window_type: str = "ewm",
        window_size: int = 30,
        min_periods: Optional[int] = None,
        sign_flip: bool = True,
        winsorize: Optional[float] = None,
        **kwargs,
    ):
        super().__init__(name=self.__class__.__name__, description="Base class for reversal factors.", category="Reversal")
        self.input_col = input_col
        self.central_tendency = central_tendency
        self.window_type = window_type
        self.window_size = window_size
        self.min_periods = min_periods if min_periods is not None else window_size
        self.sign_flip = sign_flip
        self.winsorize = winsorize
        self.kwargs = kwargs

    @property
    def inputs(self) -> List[str]:
        return [self.input_col]

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "ReversalFactor":
        self.validate_inputs(to_dataframe(X))
        self._is_fitted = True
        return self

    @abstractmethod
    def _compute_reversal(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform().")
        df = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df)
        df_s = df.sort_index()
        rev_df = self._compute_reversal(df_s)
        rev_s = rev_df.iloc[:, -1] if isinstance(rev_df, pd.DataFrame) else rev_df
        if self.sign_flip:
            rev_s = -rev_s
        if self.winsorize is not None:
            rev_s = rev_s.clip(-self.winsorize, self.winsorize)
        df[f"{self.name}_{self.window_size}"] = rev_s.reindex(df.index)
        return df

