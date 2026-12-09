"""
Salience Theory Asset Pricing Factor (ST):
    src/factorlab/factors/library/skew/salience.py

References:
    - Bordalo, P., Gennaioli, N., & Shleifer, A. (2012, 2013). "Salience and Asset Prices."
      American Economic Review, 103(3), 623-628.
    - Cosemans, M., & Frehen, R. (2021). "Salience theory and stock prices."
      Journal of Financial Economics, 140(2), 460-483.
"""

from __future__ import annotations

from typing import List, Optional
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
from scipy.stats import rankdata

from factorlab.factors.library.skew.base import SkewFactor


class Salience(SkewFactor):
    """
    Cosemans & Frehen (2021) Salience Theory value (ST):
        sigma(r_{i,s}, r_bar_s) = |r_{i,s} - r_bar_s| / (|r_{i,s}| + |r_bar_s| + theta)
        omega_{i,s} = delta^{k_{i,s}} / ((1/S) * sum_u delta^{k_{i,u}})
        ST_{i,t} = Cov(omega_{i,s}, r_{i,s}) = sum_s pi_{i,s} * r_{i,s} - mean(r_{i,s})

    High positive ST indicates salient past upside payoffs (overvaluation under salient thinking ->
    negative subsequent alpha; set `sign_flip=True` to invert directly into positive-alpha direction).
    """

    def __init__(
        self,
        return_col: str = "ret",
        mkt_col: Optional[str] = None,
        theta: float = 0.10,
        delta: float = 0.70,
        window_type: str = "rolling",
        window_size: int = 21,
        min_periods: Optional[int] = None,
        sign_flip: bool = False,
        **kwargs,
    ):
        if float(theta) <= 0.0:
            raise ValueError(f"theta must be > 0, got {theta}.")
        if not (0.0 < float(delta) < 1.0):
            raise ValueError(f"delta must lie strictly in (0, 1), got {delta}.")
        if window_type not in {"rolling", "expanding"}:
            raise ValueError(f"Salience requires window_type in {{'rolling', 'expanding'}}, got {window_type!r}.")
        if int(window_size) < 3:
            raise ValueError(f"Salience requires window_size >= 3, got {window_size}.")

        super().__init__(
            return_col=return_col,
            sign_flip=sign_flip,
            window_type=window_type,
            window_size=window_size,
            **kwargs,
        )
        self.name = "Salience"
        self.description = "Cosemans & Frehen (2021) Salience Theory value (ST) behavioral lottery factor."
        self.mkt_col = mkt_col
        self.theta = float(theta)
        self.delta = float(delta)
        self.min_periods = int(min_periods) if min_periods is not None else max(3, int(window_size) // 2)

    @property
    def inputs(self) -> List[str]:
        if self.mkt_col is not None:
            return list(dict.fromkeys([self.return_col, self.mkt_col]))
        return [self.return_col]

    def validate_inputs(self, df: pd.DataFrame) -> None:
        super().validate_inputs(df)
        if df.index.has_duplicates:
            raise ValueError(f"Duplicate index labels are not supported in '{self.name}'.")

    def _st_1d(self, r_arr: np.ndarray, sig_arr: np.ndarray) -> np.ndarray:
        n = len(r_arr)
        out = np.full(n, np.nan, dtype=float)
        w = int(self.window_size)
        min_p = min(w, max(3, self.min_periods))
        valid = np.isfinite(r_arr) & np.isfinite(sig_arr)

        if self.window_type == "rolling" and n >= w and np.all(valid):
            r_win = sliding_window_view(r_arr, w)
            s_win = sliding_window_view(sig_arr, w)
            # Descending salience rank k in [1, w] with deterministic average tie handling
            ranks = rankdata(-s_win, method="average", axis=1)
            weights = np.power(self.delta, ranks)
            pi = weights / np.sum(weights, axis=1, keepdims=True)
            out[w - 1 :] = np.sum(pi * r_win, axis=1) - np.mean(r_win, axis=1)
            # Fill partial initial windows [min_p - 1, w - 2]
            for i in range(min_p - 1, w - 1):
                rw = r_arr[: i + 1]
                sw = sig_arr[: i + 1]
                rk = rankdata(-sw, method="average")
                wt = np.power(self.delta, rk)
                out[i] = float(np.sum((wt / np.sum(wt)) * rw) - np.mean(rw))
            return out

        for i in range(min_p - 1, n):
            lo = (i - w + 1) if self.window_type == "rolling" else 0
            lo = max(0, lo)
            m = valid[lo : i + 1]
            if int(np.sum(m)) < min_p:
                continue
            rw = r_arr[lo : i + 1][m]
            sw = sig_arr[lo : i + 1][m]
            rk = rankdata(-sw, method="average")
            wt = np.power(self.delta, rk)
            out[i] = float(np.sum((wt / np.sum(wt)) * rw) - np.mean(rw))
        return out

    def _compute_skew(self, df: pd.DataFrame) -> pd.DataFrame:
        df_s = df.sort_index()
        r_s = df_s[self.return_col].astype(float).replace([np.inf, -np.inf], np.nan)

        if self.mkt_col is not None:
            r_bar = df_s[self.mkt_col].astype(float).replace([np.inf, -np.inf], np.nan)
        elif "mkt_ret" in df_s.columns:
            r_bar = df_s["mkt_ret"].astype(float).replace([np.inf, -np.inf], np.nan)
        elif isinstance(df_s.index, pd.MultiIndex):
            # Choice-set cross-sectional average return on each date s (Cosemans & Frehen, 2021);
            # fall back to 0.0 on dates with < 2 valid assets so 1-ticker MultiIndex matches SingleIndex
            cs_cnt = r_s.groupby(level=0).transform("count")
            cs_mean = r_s.groupby(level=0).transform("mean")
            r_bar = cs_mean.where(cs_cnt >= 2, 0.0)
        else:
            r_bar = pd.Series(0.0, index=df_s.index, dtype=float)

        sal_daily = (r_s - r_bar).abs() / (r_s.abs() + r_bar.abs() + self.theta)

        if isinstance(df_s.index, pd.MultiIndex):
            work = pd.DataFrame({"_r": r_s, "_sig": sal_daily}, index=df_s.index)
            parts = []
            for _, grp in work.groupby(level=1, sort=False):
                vals = self._st_1d(grp["_r"].to_numpy(dtype=float), grp["_sig"].to_numpy(dtype=float))
                parts.append(pd.Series(vals, index=grp.index, dtype=float))
            res = pd.concat(parts).reindex(df.index) if parts else pd.Series(np.nan, index=df.index, dtype=float)
        else:
            vals = self._st_1d(r_s.to_numpy(dtype=float), sal_daily.to_numpy(dtype=float))
            res = pd.Series(vals, index=df_s.index, dtype=float).reindex(df.index)

        return res.to_frame("salience")
