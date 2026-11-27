"""
Completed drop-in implementation for:
    src/factorlab/factors/library/volatility/yang_zhang.py

Implements the Yang & Zhang (2000) drift-independent, minimum-variance
OHLC volatility estimator with exact time-varying k_t in expanding mode.

Audit Pass 6 Fixes:
  - Chronologically sorts input DataFrame before computing lagged overnight returns
    and rolling/expanding/ewm windows, then reindexes back to caller order.
  - Validates `0.0 < alpha < 1.0` (Yang & Zhang's `alpha_yz - 1`, default `0.34`).
"""

from typing import List
import numpy as np
import pandas as pd

from factorlab.core.utils.utils import grouped, maybe_droplevel
from factorlab.factors.library.volatility.base import VolFactor


class YangZhang(VolFactor):
    """Yang-Zhang (2000) drift-independent OHLC volatility estimator."""

    def __init__(self, alpha: float = 0.34, **kwargs):
        super().__init__(**kwargs)
        self.name = "YangZhang"
        self.description = "Computes volatility using the Yang-Zhang (2000) OHLC estimator."
        self.alpha = float(alpha)
        if not (0.0 < self.alpha < 1.0):
            raise ValueError(
                f"YangZhang requires 0.0 < alpha < 1.0 (Yang & Zhang's alpha_yz - 1, default 0.34), got {self.alpha}."
            )
        if self.window_size < 2:
            raise ValueError(f"YangZhang requires window_size >= 2, got {self.window_size}.")

    @property
    def inputs(self) -> List[str]:
        return ["open", "high", "low", "close"]

    def _compute_vol(self, df: pd.DataFrame) -> pd.DataFrame:
        df_s = df.sort_index()
        ohlc = df_s[self.inputs].astype(float).where(lambda x: x > 0.0, np.nan)
        prev_close = grouped(ohlc["close"]).shift(1)
        if isinstance(prev_close.index, pd.MultiIndex) and prev_close.index.nlevels > df_s.index.nlevels:
            prev_close = maybe_droplevel(prev_close, level=0)

        log_ho = np.log(ohlc["high"] / ohlc["open"])
        log_lo = np.log(ohlc["low"] / ohlc["open"])
        log_hc = np.log(ohlc["high"] / ohlc["close"])
        log_lc = np.log(ohlc["low"] / ohlc["close"])
        log_oc = np.log(ohlc["open"] / prev_close)
        log_co = np.log(ohlc["close"] / ohlc["open"])
        rs = (log_hc * log_ho) + (log_lc * log_lo)

        n = self.window_size
        if self.window_type == "rolling":
            k = self.alpha / (1.0 + self.alpha + (n + 1.0) / (n - 1.0))
            sigma_o_sq = maybe_droplevel(grouped(log_oc).rolling(n).var(ddof=1))
            sigma_c_sq = maybe_droplevel(grouped(log_co).rolling(n).var(ddof=1))
            sigma_rs_sq = maybe_droplevel(grouped(rs).rolling(n).mean())
        elif self.window_type == "ewm":
            k = self.alpha / (1.0 + self.alpha + (n + 1.0) / (n - 1.0))
            sigma_o_sq = maybe_droplevel(grouped(log_oc).ewm(span=n, min_periods=2).var())
            sigma_c_sq = maybe_droplevel(grouped(log_co).ewm(span=n, min_periods=2).var())
            sigma_rs_sq = maybe_droplevel(grouped(rs).ewm(span=n, min_periods=2).mean())
        elif self.window_type == "expanding":
            n_t = maybe_droplevel(grouped(log_oc).expanding(min_periods=2).count())
            k = self.alpha / (1.0 + self.alpha + (n_t + 1.0) / (n_t - 1.0).replace(0.0, np.nan))
            sigma_o_sq = maybe_droplevel(grouped(log_oc).expanding(min_periods=2).var(ddof=1))
            sigma_c_sq = maybe_droplevel(grouped(log_co).expanding(min_periods=2).var(ddof=1))
            sigma_rs_sq = maybe_droplevel(grouped(rs).expanding(min_periods=2).mean())
        else:
            raise ValueError(f"Unsupported window_type '{self.window_type}'.")

        yz_var = sigma_o_sq + k * sigma_c_sq + (1.0 - k) * sigma_rs_sq
        vol = np.sqrt(yz_var.clip(lower=0.0))

        out = df.copy()
        out[self.output_col] = vol.reindex(df.index)
        return out
