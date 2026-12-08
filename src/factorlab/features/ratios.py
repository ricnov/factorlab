"""Auto-installed by apply_factorlab_upgrades.py from core_features_signals_fixed.py."""

from typing import List, Optional, Union

import numpy as np
import pandas as pd

from factorlab.core.base_transform import BaseTransform
from factorlab.core.utils.utils import to_dataframe


class Ratios(BaseTransform):
    """Fixed Ratios feature (eliminates trailing-comma tuple bug & MultiIndex Series safe_divide crash)."""

    def __init__(self, numerator_col: str, denominator_col: str, output_col: Optional[str] = None):
        super().__init__(name="Ratio", description="Computes the ratio between two specified columns.")
        self.numerator_col = numerator_col
        self.denominator_col = denominator_col
        self.output_col = output_col or f"{numerator_col}_to_{denominator_col}_ratio"

    @property
    def inputs(self) -> List[str]:
        return [self.numerator_col, self.denominator_col]

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "Ratios":
        self.validate_inputs(to_dataframe(X))
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform().")
        df = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df)
        denom = df[self.denominator_col].astype(float).replace(0.0, np.nan)
        df[self.output_col] = df[self.numerator_col].astype(float).div(denom).replace([np.inf, -np.inf], np.nan)
        return df

