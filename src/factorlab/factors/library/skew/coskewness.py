"""
Conditional Systematic Coskewness Factor:
    src/factorlab/factors/library/skew/coskewness.py

Reference:
    Harvey, C. R., & Siddique, A. (2000). "Conditional Skewness in Asset Pricing Tests."
    Journal of Finance, 55(3), 1263-1295.
"""

from __future__ import annotations

from typing import List, Optional
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

from factorlab.factors.library.skew.base import SkewFactor


class Coskewness(SkewFactor):
    """
    Harvey & Siddique (2000) standardized systematic coskewness:
        beta_{SKD, i, t} = E[eps_{i,s} * (r_{m,s} - mean(r_m))^2] / (sqrt(E[eps_{i,s}^2]) * E[(r_{m,s} - mean(r_m))^2])
    where eps_{i,s} is the within-window market-regression residual of asset i.

    Assets with more negative coskewness experience larger losses during high-volatility market episodes
    and command a positive expected risk premium (use `sign_flip=True` to orient positive = higher premium).
    """

    def __init__(
        self,
        return_col: str = "ret",
        mkt_col: Optional[str] = None,
        window_type: str = "rolling",
        window_size: int = 63,
        min_periods: Optional[int] = None,
        sign_flip: bool = False,
        **kwargs,
    ):
        if window_type not in {"rolling", "expanding"}:
            raise ValueError(f"Coskewness requires window_type in {{'rolling', 'expanding'}}, got {window_type!r}.")
        if int(window_size) < 5:
            raise ValueError(f"Coskewness requires window_size >= 5, got {window_size}.")

        super().__init__(
            return_col=return_col,
            sign_flip=sign_flip,
            window_type=window_type,
            window_size=window_size,
            **kwargs,
        )
        self.name = "Coskewness"
        self.description = "Harvey & Siddique (2000) standardized systematic coskewness factor."
        self.mkt_col = mkt_col
        self.min_periods = int(min_periods) if min_periods is not None else min(int(window_size), max(10, int(window_size) // 2))

    @property
    def inputs(self) -> List[str]:
        if self.mkt_col is not None:
            return list(dict.fromkeys([self.return_col, self.mkt_col]))
        return [self.return_col]

    def validate_inputs(self, df: pd.DataFrame) -> None:
        super().validate_inputs(df)
        if df.index.has_duplicates:
            raise ValueError(f"Duplicate index labels are not supported in '{self.name}'.")
        if not isinstance(df.index, pd.MultiIndex) and self.mkt_col is None and "mkt_ret" not in df.columns:
            raise ValueError("Coskewness on a SingleIndex DataFrame requires `mkt_col` (or a `'mkt_ret'` column).")

    @staticmethod
    def _coskew_window(r_w: np.ndarray, m_w: np.ndarray) -> float:
        rc = r_w - float(np.mean(r_w))
        mc = m_w - float(np.mean(m_w))
        vm = float(np.mean(mc * mc))
        if vm <= 1e-24:
            return np.nan
        beta = float(np.mean(rc * mc)) / vm
        eps = rc - beta * mc
        ve = float(np.mean(eps * eps))
        if ve <= 1e-24:
            return np.nan
        num = float(np.mean(eps * (mc * mc)))
        return float(num / (np.sqrt(ve) * vm))

    def _coskew_1d(self, r_arr: np.ndarray, m_arr: np.ndarray) -> np.ndarray:
        n = len(r_arr)
        out = np.full(n, np.nan, dtype=float)
        w = int(self.window_size)
        min_p = min(w, max(5, self.min_periods))
        valid = np.isfinite(r_arr) & np.isfinite(m_arr)

        if self.window_type == "rolling" and n >= w and np.all(valid):
            rw = sliding_window_view(r_arr, w)
            mw = sliding_window_view(m_arr, w)
            rc = rw - np.mean(rw, axis=1, keepdims=True)
            mc = mw - np.mean(mw, axis=1, keepdims=True)
            vm = np.mean(mc * mc, axis=1)
            safe_vm = np.where(vm > 1e-24, vm, np.nan)
            beta = np.mean(rc * mc, axis=1) / safe_vm
            eps = rc - beta[:, None] * mc
            ve = np.mean(eps * eps, axis=1)
            denom = np.sqrt(np.where(ve > 1e-24, ve, np.nan)) * safe_vm
            out[w - 1 :] = np.mean(eps * (mc * mc), axis=1) / denom
            for i in range(min_p - 1, w - 1):
                out[i] = self._coskew_window(r_arr[: i + 1], m_arr[: i + 1])
            return out

        for i in range(min_p - 1, n):
            lo = max(0, (i - w + 1) if self.window_type == "rolling" else 0)
            mask = valid[lo : i + 1]
            if int(np.sum(mask)) < min_p:
                continue
            out[i] = self._coskew_window(r_arr[lo : i + 1][mask], m_arr[lo : i + 1][mask])
        return out

    def _compute_skew(self, df: pd.DataFrame) -> pd.DataFrame:
        df_s = df.sort_index()
        r_s = df_s[self.return_col].astype(float).replace([np.inf, -np.inf], np.nan)

        if self.mkt_col is not None:
            m_s = df_s[self.mkt_col].astype(float).replace([np.inf, -np.inf], np.nan)
        elif "mkt_ret" in df_s.columns:
            m_s = df_s["mkt_ret"].astype(float).replace([np.inf, -np.inf], np.nan)
        elif isinstance(df_s.index, pd.MultiIndex):
            m_s = r_s.groupby(level=0).transform("mean")
        else:
            raise ValueError("Coskewness on a SingleIndex DataFrame requires `mkt_col` (or a `'mkt_ret'` column).")

        if isinstance(df_s.index, pd.MultiIndex):
            work = pd.DataFrame({"_r": r_s, "_m": m_s}, index=df_s.index)
            parts = []
            for _, grp in work.groupby(level=1, sort=False):
                vals = self._coskew_1d(grp["_r"].to_numpy(dtype=float), grp["_m"].to_numpy(dtype=float))
                parts.append(pd.Series(vals, index=grp.index, dtype=float))
            res = pd.concat(parts).reindex(df.index) if parts else pd.Series(np.nan, index=df.index, dtype=float)
        else:
            vals = self._coskew_1d(r_s.to_numpy(dtype=float), m_s.to_numpy(dtype=float))
            res = pd.Series(vals, index=df_s.index, dtype=float).reindex(df.index)

        return res.to_frame("coskewness")
