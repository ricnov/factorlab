"""
52-Week High Anchoring Momentum Factor:
    src/factorlab/factors/library/trend/high_52w.py

Reference:
    George, T. J., & Hwang, C.-Y. (2004). "The 52-Week High and Momentum Investing."
    Journal of Finance, 59(5), 2145-2176.
"""

from __future__ import annotations

from typing import List
import numpy as np
import pandas as pd

from factorlab.factors.library.trend.base import TrendFactor


class High52Week(TrendFactor):
    """
    George & Hwang (2004) 52-Week High proximity factor:
        P_{i,t} / max_{s in [t-W+1, t]} High_{i,s} in (0, 1]
    (or non-positive log proximity `ln(P_{i,t} / max High_{i,s}) <= 0` when `log_ratio=True` or
    `scale=True`, ensuring 52-week-high breakouts remain anchored at `0.0` as the strict maximum
    after volatility scaling).
    """

    def __init__(
        self,
        high_col: str = "high",
        close_col: str = "close",
        window_type: str = "rolling",
        window_size: int = 252,
        skip_lags: int = 0,
        log_ratio: bool = False,
        scale: bool = False,
        **kwargs,
    ):
        if window_type not in {"rolling", "expanding"}:
            raise ValueError(f"High52Week requires window_type in {{'rolling', 'expanding'}}, got {window_type!r}.")
        if int(window_size) < 2:
            raise ValueError(f"window_size must be >= 2, got {window_size}.")
        if int(skip_lags) < 0:
            raise ValueError("skip_lags must be >= 0.")
        if int(window_size) - int(skip_lags) < 2:
            raise ValueError(f"window_size ({window_size}) - skip_lags ({skip_lags}) must be >= 2.")

        super().__init__(
            input_col=close_col,
            window_type=window_type,
            window_size=window_size,
            scale=scale,
            **kwargs,
        )
        self.name = "High52Week"
        self.description = "George & Hwang (2004) 52-week high anchoring proximity momentum factor."
        self.high_col = high_col
        self.close_col = close_col
        self.skip_lags = int(skip_lags)
        self.log_ratio = bool(log_ratio)

    @property
    def inputs(self) -> List[str]:
        return self._with_scale_inputs([self.high_col, self.close_col])

    def validate_inputs(self, df: pd.DataFrame) -> None:
        super().validate_inputs(df)
        if df.index.has_duplicates:
            raise ValueError(f"Duplicate index labels are not supported in '{self.name}'.")

    def _compute_single(self, gdf: pd.DataFrame, eff_w: int) -> pd.Series:
        c = gdf[self.close_col].astype(float).where(lambda s: (s > 0.0) & np.isfinite(s), np.nan)
        h_raw = gdf[self.high_col].astype(float).where(lambda s: (s > 0.0) & np.isfinite(s), np.nan)
        both_na = h_raw.isna() & c.isna()
        h = pd.Series(np.fmax(h_raw.to_numpy(), c.to_numpy()), index=gdf.index).where(~both_na, np.nan)

        min_p = min(eff_w, max(2, eff_w // 4))
        if self.window_type == "rolling":
            max_h = h.rolling(window=eff_w, min_periods=min_p).max()
        else:
            max_h = h.expanding(min_periods=min_p).max()

        ratio = (c / max_h.where(max_h > 0.0, np.nan)).clip(upper=1.0)
        use_log = self.log_ratio or self.scale
        res = np.log(ratio.where(ratio > 0.0, np.nan)) if use_log else ratio
        if self.skip_lags > 0:
            res = res.shift(self.skip_lags)
        return res.replace([np.inf, -np.inf], np.nan)

    def _compute_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        eff_w = int(self.window_size) - self.skip_lags
        req_cols = list(dict.fromkeys([self.high_col, self.close_col]))
        df_s = df[req_cols].sort_index()
        if isinstance(df_s.index, pd.MultiIndex):
            parts = [self._compute_single(grp, eff_w) for _, grp in df_s.groupby(level=1, sort=False)]
            out = pd.concat(parts) if parts else pd.Series(dtype=float, index=df_s.index)
        else:
            out = self._compute_single(df_s, eff_w)
        return out.reindex(df.index).to_frame("trend")
