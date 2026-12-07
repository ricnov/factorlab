"""
Fixed CarryFactor base class for FactorLab:
    src/factorlab/factors/library/carry/base.py

Audit Passes 1-4 Fixes:
  - P0 Math (Pass 1): Linear `* ann_factor` for raw carry vs `* sqrt(ann_factor)` for vol-scaled CarryVol.
  - P0 Bug (Pass 4): Explicitly selects `scaling_factor[["disp"]]` instead of `iloc[:, -1]`
    (prevents picking the wrong column when `'disp'` already existed earlier in `df`).
  - P1 Safety (Pass 4): Masks non-positive prices (`> 0.0`) instead of only `0`,
    validates `spot_col` when `scale=True`, and avoids mutating caller DataFrame.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Union

import numpy as np
import pandas as pd

from factorlab.core.utils.utils import safe_divide, to_dataframe
from factorlab.factors.base import Factor
from factorlab.features.transforms.dispersion import Dispersion
from factorlab.features.transforms.returns import LogReturn


class CarryFactor(Factor, ABC):
    """Abstract base class for all carry factors in FactorLab."""

    def __init__(
        self,
        spot_col: Optional[str] = None,
        rate_col: Optional[str] = None,
        fwd_col: Optional[str] = None,
        annualize: bool = True,
        ann_factor: int = 365,
        sign_flip: Optional[bool] = None,
        scale: bool = False,
        scaling_method: str = "std",
        scaling_window: int = 365,
        **kwargs,
    ):
        super().__init__(
            name=self.__class__.__name__,
            description="Base class for carry factors.",
            category="Carry",
        )
        if scale and not spot_col:
            raise ValueError("CarryFactor(scale=True) requires `spot_col` to estimate volatility.")

        if sign_flip is None:
            if rate_col is not None:
                rc_low = str(rate_col).lower()
                resolved_flip = any(tok in rc_low for tok in ("fund", "borrow", "cost", "fee"))
            else:
                resolved_flip = True
        else:
            resolved_flip = bool(sign_flip)

        self.spot_col = spot_col
        self.rate_col = rate_col
        self.fwd_col = fwd_col
        self.annualize = annualize
        self.ann_factor = ann_factor
        self.sign_flip = resolved_flip
        self.scale = scale
        self.scaling_method = scaling_method
        self.scaling_window = scaling_window
        self.kwargs = kwargs
        self.scaler: Optional[Dispersion] = None
        self.log_return_transformer: Optional[LogReturn] = None

        if self.scale:
            self.log_return_transformer = LogReturn(input_col=self.spot_col, output_col="_carry_ret", lags=1)
            self.scaler = Dispersion(
                input_col="_carry_ret",
                output_col="_carry_disp",
                method=self.scaling_method,
                window_type="rolling",
                window_size=self.scaling_window,
            )

    @property
    def inputs(self) -> List[str]:
        if self.spot_col and self.fwd_col:
            return [self.spot_col, self.fwd_col]
        if self.rate_col and self.spot_col:
            return [self.rate_col, self.spot_col]
        if self.rate_col:
            return [self.rate_col]
        raise ValueError("CarryFactor requires either (spot_col, fwd_col) or rate_col.")

    def _generate_name(self) -> str:
        name_parts = [self.name]
        if self.scale:
            name_parts.append(f"scaled_{self.scaling_method}_{self.scaling_window}")
        return "_".join(name_parts)

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "CarryFactor":
        df_input = to_dataframe(X).sort_index()
        self.validate_inputs(df_input)
        if self.scale:
            chg_df = self.log_return_transformer.compute(df_input)
            self.scaler.fit(chg_df)
        self._is_fitted = True
        return self

    @abstractmethod
    def _compute_carry(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform().")
        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)

    def _transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        out = X.copy(deep=True)
        df = X.sort_index().copy(deep=True)

        if self.spot_col and self.spot_col in df.columns:
            df[self.spot_col] = df[self.spot_col].where(df[self.spot_col] > 0.0, np.nan)
        if self.fwd_col and self.fwd_col in df.columns:
            df[self.fwd_col] = df[self.fwd_col].where(df[self.fwd_col] > 0.0, np.nan)

        carry_df = self._compute_carry(df)
        carry_series = (carry_df.iloc[:, -1] if isinstance(carry_df, pd.DataFrame) else carry_df).astype(float)

        if self.scale:
            chg_df = self.log_return_transformer.compute(df)
            scaling_df = self.scaler.transform(chg_df)
            disp_series = scaling_df["_carry_disp"].astype(float).replace(0.0, np.nan)
            carry_series = carry_series.div(disp_series.reindex(carry_series.index))

        if self.annualize:
            ann_mult = np.sqrt(self.ann_factor) if self.scale else float(self.ann_factor)
            carry_series = carry_series * ann_mult

        if self.sign_flip:
            carry_series = carry_series * -1.0

        out[self._generate_name()] = carry_series.reindex(out.index)
        return out
