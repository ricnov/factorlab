"""
Roll (1984) Implicit Effective Bid-Ask Spread Estimator:
    src/factorlab/factors/library/liquidity/roll_spread.py

References:
    - Roll, R. (1984). "A Simple Implicit Measure of the Effective Bid-Ask Spread in an
      Efficient Market." Journal of Finance, 39(4), 1127-1139.
    - Goyenko, R. Y., Holden, C. W., & Trzcinka, C. A. (2009). "Do liquidity measures
      measure liquidity?" Journal of Financial Economics, 92(2), 153-181.
"""

from __future__ import annotations

from typing import List
import numpy as np
import pandas as pd

from factorlab.factors.library.liquidity.base import LiquidityFactor


class RollSpread(LiquidityFactor):
    """
    Roll (1984) serial-covariance effective proportional bid-ask spread estimator:
        Spread_{Roll, t} = 2 * sqrt(max(-Cov(Delta ln P_s, Delta ln P_{s-1}), 0))
    Following Goyenko, Holden & Trzcinka (2009), windows with positive first-order return
    autocovariance are truncated to 0.0.
    """

    def __init__(
        self,
        price_col: str = "close",
        window_type: str = "rolling",
        window_size: int = 21,
        output_col: str = "roll_spread",
        sign_flip: bool = False,
        **kwargs,
    ):
        if window_type not in {"rolling", "expanding", "ewm"}:
            raise ValueError(f"RollSpread requires window_type in {{'rolling', 'expanding', 'ewm'}}, got {window_type!r}.")
        if int(window_size) < 3:
            raise ValueError(f"RollSpread requires window_size >= 3, got {window_size}.")

        super().__init__(
            input_col=price_col,
            window_type=window_type,
            window_size=window_size,
            sign_flip=sign_flip,
            **kwargs,
        )
        self.name = "RollSpread"
        self.description = "Roll (1984) first-order return autocovariance effective bid-ask spread estimator."
        self.price_col = price_col
        self.output_col = output_col

    @property
    def inputs(self) -> List[str]:
        return [self.price_col]

    def validate_inputs(self, df: pd.DataFrame) -> None:
        super().validate_inputs(df)
        if df.index.has_duplicates:
            raise ValueError(f"Duplicate index labels are not supported in '{self.name}'.")

    def _roll_single(self, s_price: pd.Series) -> pd.Series:
        p = s_price.astype(float).where(lambda s: (s > 0.0) & np.isfinite(s), np.nan)
        dp = np.log(p / p.shift(1)).replace([np.inf, -np.inf], np.nan)
        dp_lag = dp.shift(1)

        w = int(self.window_size)
        min_p = min(w, max(3, w // 2))
        if self.window_type == "rolling":
            acov = dp.rolling(window=w, min_periods=min_p).cov(dp_lag)
        elif self.window_type == "expanding":
            acov = dp.expanding(min_periods=min_p).cov(dp_lag)
        else:
            acov = dp.ewm(span=w, min_periods=min_p).cov(dp_lag)

        spread = 2.0 * np.sqrt(np.maximum(-acov, 0.0))
        spread = spread.where(acov.notna(), np.nan).replace([np.inf, -np.inf], np.nan)
        if self.smooth:
            spread = self._get_ts_window_op(spread).mean()
        return spread

    def _compute_liquidity(self, df: pd.DataFrame) -> pd.Series:
        s_in = df[self.price_col].sort_index()
        if isinstance(s_in.index, pd.MultiIndex):
            parts = [self._roll_single(grp) for _, grp in s_in.groupby(level=1, sort=False)]
            res = pd.concat(parts) if parts else pd.Series(dtype=float, index=s_in.index)
        else:
            res = self._roll_single(s_in)
        return res.reindex(df.index)
