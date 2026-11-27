"""Auto-installed by apply_factorlab_upgrades.py from core_features_signals_fixed.py."""

from typing import List, Union

import numpy as np
import pandas as pd

from factorlab.core.base_transform import BaseTransform
from factorlab.core.utils.utils import to_dataframe


class DualSignal(BaseTransform):
    VALID_MODES = {"filter", "blend", "long_only_filter"}
    def __init__(self, ts_col: str = "ts_signal", cs_col: str = "cs_signal", output_col: str = "dual_signal", mode: str = "filter", weight_ts: float = 0.5, lags: int = 0):
        if mode not in self.VALID_MODES: raise ValueError(f"mode must be one of {sorted(self.VALID_MODES)}.")
        if not (0.0 <= weight_ts <= 1.0): raise ValueError("weight_ts must lie in [0.0, 1.0].")
        super().__init__(name="DualSignal", description="Antonacci (2014) Dual Momentum signal.")
        self.ts_col, self.cs_col, self.output_col, self.mode, self.weight_ts, self.lags = ts_col, cs_col, output_col, mode, float(weight_ts), int(lags)
    @property
    def inputs(self) -> List[str]: return [self.ts_col, self.cs_col]
    def fit(self, X, y=None) -> "DualSignal": self.validate_inputs(to_dataframe(X)); self._is_fitted = True; return self
    def transform(self, X) -> pd.DataFrame:
        if not self._is_fitted: raise RuntimeError(f"Transform '{self.name}' must be fitted before transform().")
        df = to_dataframe(X).copy(deep=True); self.validate_inputs(df)
        df_s = df.sort_index()
        ts, cs = df_s[self.ts_col].astype(float), df_s[self.cs_col].astype(float)
        if self.mode == "filter": out = cs.where((ts * cs) > 0.0, 0.0)
        elif self.mode == "long_only_filter": out = cs.clip(lower=0.0).where(ts > 0.0, 0.0)
        else: out = self.weight_ts * ts + (1.0 - self.weight_ts) * cs
        out = out.where(ts.notna() & cs.notna(), np.nan)
        if self.lags > 0:
            out = out.groupby(level=1).shift(self.lags) if isinstance(df_s.index, pd.MultiIndex) else out.shift(self.lags)
        df[self.output_col] = out.clip(-1.0, 1.0).reindex(df.index)
        return df

