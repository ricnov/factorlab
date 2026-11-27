"""Auto-installed by apply_factorlab_upgrades.py from targets_completed.py."""

from typing import List, Optional, Union
import numpy as np
import pandas as pd

from factorlab.core.utils.utils import to_dataframe
from factorlab.targets.base import Target


class ExcessReturns(Target):
    """Computes excess returns relative to a benchmark column, scalar rate, or CS mean/median."""

    def __init__(self, return_col: str = "fwd_ret_1", benchmark: Union[str, float] = "cs_mean", output_col: Optional[str] = None):
        super().__init__(name="ExcessReturns", description="Returns in excess of benchmark or CS central tendency.")
        self.return_col, self.benchmark, self.output_col = return_col, benchmark, output_col or f"{return_col}_excess"

    @property
    def inputs(self) -> List[str]:
        if isinstance(self.benchmark, str) and self.benchmark not in {"cs_mean", "cs_median"}:
            return [self.return_col, self.benchmark]
        return [self.return_col]

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "ExcessReturns":
        self.validate_inputs(to_dataframe(X)); self._is_fitted = True; return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted: raise RuntimeError(f"Transform '{self.name}' must be fitted before transform().")
        df = to_dataframe(X).copy(deep=True); self.validate_inputs(df)
        if isinstance(self.benchmark, (int, float)): bench = float(self.benchmark)
        elif self.benchmark == "cs_mean":
            if not isinstance(df.index, pd.MultiIndex): raise ValueError("benchmark='cs_mean' requires MultiIndex.")
            bench = df.groupby(level=0)[self.return_col].transform("mean")
        elif self.benchmark == "cs_median":
            if not isinstance(df.index, pd.MultiIndex): raise ValueError("benchmark='cs_median' requires MultiIndex.")
            bench = df.groupby(level=0)[self.return_col].transform("median")
        else:
            bench = df[self.benchmark]
        df[self.output_col] = df[self.return_col] - bench
        return df

