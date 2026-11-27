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

        if self.is_price:
            pos_s = s.where(s > 0.0, np.nan)
            fwd_price = grouped(pos_s).shift(-self.horizon)
            if isinstance(fwd_price.index, pd.MultiIndex) and fwd_price.index.nlevels > df_s.index.nlevels:
                fwd_price = maybe_droplevel(fwd_price, level=0)
            ratio = fwd_price / pos_s
            fwd_ret = np.log(ratio.where(ratio > 0, np.nan)) if self.ret_type == "log" else ratio - 1.0
        else:
            if self.ret_type == "log":
                rolled = maybe_droplevel(grouped(s).rolling(self.horizon).sum())
            else:
                # Exact total-wipeout (-100%) handling while STRICTLY preserving internal NaNs!
                is_wipeout = (s <= -1.0).astype(float)
                any_wipeout = maybe_droplevel(grouped(is_wipeout).rolling(self.horizon).max())
                # .mask(s <= -1.0, 0.0) leaves NaN as NaN (unlike .where(s > -1.0, 0.0)!)
                safe_log1p = np.log1p(s.mask(s <= -1.0, 0.0))
                rolled = np.expm1(maybe_droplevel(grouped(safe_log1p).rolling(self.horizon).sum()))
                rolled = rolled.where(~(any_wipeout >= 0.5), -1.0)
            fwd_ret = grouped(rolled).shift(-self.horizon)
            if isinstance(fwd_ret.index, pd.MultiIndex) and fwd_ret.index.nlevels > df_s.index.nlevels:
                fwd_ret = maybe_droplevel(fwd_ret, level=0)

        df[self.output_col] = fwd_ret.reindex(df.index)
        return df

