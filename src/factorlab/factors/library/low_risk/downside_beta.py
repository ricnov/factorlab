"""
Conditional Downside Market Beta Factor:
    src/factorlab/factors/library/low_risk/downside_beta.py

Reference:
    Ang, A., Chen, J., & Xing, Y. (2006). "Downside Risk."
    Review of Financial Studies, 19(4), 1191-1239.
"""

from __future__ import annotations

from typing import List, Optional
import numpy as np
import pandas as pd

from factorlab.factors.library.low_risk.base import LowRiskFactor


class DownsideBeta(LowRiskFactor):
    """
    Ang, Chen & Xing (2006) conditional downside beta:
        beta^-_{i,t} = Cov(r_{i,s}, r_{m,s} | r_{m,s} < tau_t) / Var(r_{m,s} | r_{m,s} < tau_t)
    where `tau_t` is the within-window market mean (`threshold='mean'`) or `0.0` (`threshold='zero'`).

    Inherits `LowRiskFactor` (`sign_flip=True` by default, so higher output indicates lower downside crash risk).
    """

    _VALID_THRESHOLDS = {"mean", "zero"}

    def __init__(
        self,
        return_col: str = "ret",
        factor_col: Optional[str] = None,
        window_type: str = "rolling",
        window_size: int = 63,
        threshold: str = "mean",
        min_down_obs: int = 5,
        sign_flip: bool = True,
        **kwargs,
    ):
        if threshold not in self._VALID_THRESHOLDS:
            raise ValueError(f"threshold must be one of {sorted(self._VALID_THRESHOLDS)}, got {threshold!r}.")
        if window_type not in {"rolling", "expanding", "ewm"}:
            raise ValueError(f"window_type must be 'rolling', 'expanding', or 'ewm', got {window_type!r}.")
        if int(window_size) < 5:
            raise ValueError(f"DownsideBeta requires window_size >= 5, got {window_size}.")
        if int(min_down_obs) < 3:
            raise ValueError(f"min_down_obs must be >= 3, got {min_down_obs}.")

        super().__init__(
            return_col=return_col,
            window_type=window_type,
            window_size=window_size,
            sign_flip=sign_flip,
            **kwargs,
        )
        self.name = "DownsideBeta"
        self.description = "Ang, Chen & Xing (2006) conditional downside market beta factor."
        self.factor_col = factor_col
        self.threshold = threshold
        self.min_down_obs = int(min_down_obs)

    @property
    def inputs(self) -> List[str]:
        if self.factor_col is not None:
            return list(dict.fromkeys([self.return_col, self.factor_col]))
        return [self.return_col]

    def validate_inputs(self, df: pd.DataFrame) -> None:
        super().validate_inputs(df)
        if df.index.has_duplicates:
            raise ValueError(f"Duplicate index labels are not supported in '{self.name}'.")
        if not isinstance(df.index, pd.MultiIndex) and self.factor_col is None and "mkt_ret" not in df.columns:
            raise ValueError("DownsideBeta on a SingleIndex DataFrame requires `factor_col` (or a `'mkt_ret'` column).")

    def _down_beta_1d(self, r_arr: np.ndarray, m_arr: np.ndarray) -> np.ndarray:
        n = len(r_arr)
        out = np.full(n, np.nan, dtype=float)
        if n == 0:
            return out
        w = int(self.window_size)
        valid = np.isfinite(r_arr) & np.isfinite(m_arr)
        min_req = max(self.min_down_obs + 1, min(w, 8))
        alpha_ewm = 2.0 / (float(w) + 1.0)
        decay_pow = np.power(1.0 - alpha_ewm, np.arange(n, dtype=float)) if self.window_type == "ewm" else None

        for i in range(min_req - 1, n):
            lo = 0 if self.window_type in {"expanding", "ewm"} else max(0, i - w + 1)
            mask = valid[lo : i + 1]
            if int(np.sum(mask)) < min_req:
                continue

            rw = r_arr[lo : i + 1][mask]
            mw = m_arr[lo : i + 1][mask]
            if self.window_type == "ewm":
                ages_all = i - np.arange(lo, i + 1)[mask]
                wt_all = decay_pow[ages_all]
                wt_all_sum = float(np.sum(wt_all))
                if wt_all_sum <= 1e-30:
                    continue
                wt_all = wt_all / wt_all_sum
                tau = float(np.dot(wt_all, mw)) if self.threshold == "mean" else 0.0
                d_mask = mw < tau
                if int(np.sum(d_mask)) < self.min_down_obs:
                    continue
                rd = rw[d_mask]
                md = mw[d_mask]
                wt = wt_all[d_mask]
                wt_sum = float(np.sum(wt))
                if wt_sum <= 1e-30:
                    continue
                wt = wt / wt_sum
                rm = float(np.dot(wt, rd))
                mm = float(np.dot(wt, md))
                sxx = float(np.sum(wt * ((md - mm) ** 2)))
                if sxx <= 1e-20:
                    continue
                sxy = float(np.sum(wt * (rd - rm) * (md - mm)))
                out[i] = float(sxy / sxx)
            else:
                tau = float(np.mean(mw)) if self.threshold == "mean" else 0.0
                d_mask = mw < tau
                if int(np.sum(d_mask)) < self.min_down_obs:
                    continue
                rd = rw[d_mask]
                md = mw[d_mask]
                dc_r = rd - float(np.mean(rd))
                dc_m = md - float(np.mean(md))
                sxx = float(np.dot(dc_m, dc_m))
                if sxx <= 1e-20:
                    continue
                out[i] = float(np.dot(dc_r, dc_m) / sxx)
        return out

    def _compute_low_risk(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = list(self.inputs)
        if self.factor_col is None and "mkt_ret" in df.columns and "mkt_ret" not in cols:
            cols.append("mkt_ret")
        df_s = df[cols].sort_index()
        r_s = df_s[self.return_col].astype(float).replace([np.inf, -np.inf], np.nan)

        if self.factor_col is not None:
            m_s = df_s[self.factor_col].astype(float).replace([np.inf, -np.inf], np.nan)
        elif "mkt_ret" in df_s.columns:
            m_s = df_s["mkt_ret"].astype(float).replace([np.inf, -np.inf], np.nan)
        elif isinstance(df_s.index, pd.MultiIndex):
            m_s = r_s.groupby(level=0).transform("mean")
        else:
            raise ValueError("DownsideBeta on a SingleIndex DataFrame requires `factor_col` (or a `'mkt_ret'` column).")

        if isinstance(df_s.index, pd.MultiIndex):
            work = pd.DataFrame({"_r": r_s, "_m": m_s}, index=df_s.index)
            parts = []
            for _, grp in work.groupby(level=1, sort=False):
                vals = self._down_beta_1d(grp["_r"].to_numpy(dtype=float), grp["_m"].to_numpy(dtype=float))
                parts.append(pd.Series(vals, index=grp.index, dtype=float))
            res = pd.concat(parts).reindex(df.index) if parts else pd.Series(np.nan, index=df.index, dtype=float)
        else:
            vals = self._down_beta_1d(r_s.to_numpy(dtype=float), m_s.to_numpy(dtype=float))
            res = pd.Series(vals, index=df_s.index, dtype=float).reindex(df.index)

        return res.to_frame("downside_beta")
