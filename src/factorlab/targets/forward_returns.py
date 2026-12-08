"""Auto-installed by apply_factorlab_upgrades.py from targets_completed.py."""

from typing import List, Optional, Union
import numpy as np
import pandas as pd

from factorlab.core.utils.utils import grouped, maybe_droplevel, to_dataframe
from factorlab.targets.base import Target


class ForwardReturns(Target):
    """Computes h-period forward simple or log returns as a supervised target."""

    def __init__(self, input_col: str = "close", horizon: int = 1, ret_type: str = "log", is_price: bool = True, output_col: Optional[str] = None):
        if horizon < 1: raise ValueError(f"horizon must be >= 1, got {horizon}.")
        if ret_type not in {"simple", "log"}: raise ValueError("ret_type must be 'simple' or 'log'.")
        super().__init__(name=f"ForwardReturns_{horizon}", description=f"{horizon}-period forward {ret_type} returns target.")
        self.input_col, self.horizon, self.ret_type, self.is_price = input_col, int(horizon), ret_type, bool(is_price)
        self.output_col = output_col or f"fwd_ret_{horizon}"

    @property
    def inputs(self) -> List[str]: return [self.input_col]

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "ForwardReturns":
        self.validate_inputs(to_dataframe(X)); self._is_fitted = True; return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted: raise RuntimeError(f"Transform '{self.name}' must be fitted before transform().")
        df = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df)
        df_s = df.sort_index()
        s = df_s[self.input_col].astype(float).replace([np.inf, -np.inf], np.nan)
        is_mi = isinstance(df_s.index, pd.MultiIndex)

        if self.is_price:
            pos_s = s.where(s > 0.0, np.nan)
            if is_mi:
                wide_p = pos_s.unstack(level=1).sort_index()
                wide_fwd = wide_p.shift(-self.horizon)
                ratio_wide = wide_fwd / wide_p
                fwd_wide = np.log(ratio_wide.where(ratio_wide > 0.0, np.nan)) if self.ret_type == "log" else (ratio_wide - 1.0)
                fwd_ret = fwd_wide.stack(future_stack=True)
            else:
                fwd_price = pos_s.shift(-self.horizon)
                ratio = fwd_price / pos_s
                fwd_ret = np.log(ratio.where(ratio > 0.0, np.nan)) if self.ret_type == "log" else (ratio - 1.0)
        else:
            if is_mi:
                wide_r = s.unstack(level=1).sort_index()
                if self.ret_type == "log":
                    rolled_w = wide_r.rolling(self.horizon, min_periods=self.horizon).sum()
                else:
                    is_wipe = (wide_r <= -1.0).astype(float).where(wide_r.notna(), np.nan)
                    any_wipe = is_wipe.rolling(self.horizon, min_periods=self.horizon).max()
                    safe_l1p = np.log1p(wide_r.mask(wide_r <= -1.0, 0.0))
                    sum_l1p = safe_l1p.rolling(self.horizon, min_periods=self.horizon).sum()
                    rolled_w = np.expm1(sum_l1p)
                    rolled_w = rolled_w.where(~(any_wipe >= 0.5), -1.0).where(any_wipe.notna(), np.nan)
                fwd_ret = rolled_w.shift(-self.horizon).stack(future_stack=True)
            else:
                if self.ret_type == "log":
                    rolled = s.rolling(self.horizon, min_periods=self.horizon).sum()
                else:
                    is_wipeout = (s <= -1.0).astype(float).where(s.notna(), np.nan)
                    any_wipeout = is_wipeout.rolling(self.horizon, min_periods=self.horizon).max()
                    safe_log1p = np.log1p(s.mask(s <= -1.0, 0.0))
                    rolled = np.expm1(safe_log1p.rolling(self.horizon, min_periods=self.horizon).sum())
                    rolled = rolled.where(~(any_wipeout >= 0.5), -1.0).where(any_wipeout.notna(), np.nan)
                fwd_ret = rolled.shift(-self.horizon)

        df[self.output_col] = fwd_ret.reindex(df.index)
        return df

