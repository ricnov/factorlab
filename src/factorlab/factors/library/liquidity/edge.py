"""
Vectorized EDGE Bid-Ask Spread Estimator for FactorLab:
    src/factorlab/factors/library/liquidity/edge.py

Based on Ardia, Guidotti, & Kroencke (2024), Journal of Financial Economics.

Audit Pass 3 Fix:
  - Clips `v1` and `v2` at 0.0 (`np.maximum(..., 0.0)`) to prevent tiny negative
    floating-point cancellation values on constant/flat-price bars from skewing
    the variance-weighted combination `(v2 * e1 + v1 * e2) / (v1 + v2)`.
"""

import warnings
from typing import List

import numpy as np
import pandas as pd

from factorlab.core.utils.utils import grouped
from factorlab.factors.library.liquidity.base import LiquidityFactor


class EDGE(LiquidityFactor):
    """Exact O(T) vectorized EDGE bid-ask spread estimator (Ardia et al., 2024)."""

    def __init__(
        self,
        open_col: str = "open",
        high_col: str = "high",
        low_col: str = "low",
        close_col: str = "close",
        output_col: str = "edge_spread",
        sign: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.name = "EDGE"
        self.description = "Vectorized EDGE bid-ask spread estimator (Ardia, Guidotti, & Kroencke, 2024)."
        self.category = "Liquidity"
        self.open_col = open_col
        self.high_col = high_col
        self.low_col = low_col
        self.close_col = close_col
        self.output_col = output_col
        self.sign = sign

        if self.window_type not in {"rolling", "expanding"}:
            raise ValueError(f"EDGE does not support window_type='{self.window_type}'. Use 'rolling' or 'expanding'.")
        if self.window_type == "rolling" and int(self.window_size) < 3:
            raise ValueError(f"EDGE requires window_size >= 3 in rolling mode, got {self.window_size}.")

    @property
    def inputs(self) -> List[str]:
        return [self.open_col, self.high_col, self.low_col, self.close_col]

    def _compute_edge_vectorized_single(self, gdf: pd.DataFrame) -> pd.Series:
        gdf = gdf.sort_index()
        n = len(gdf)
        min_len = self.window_size if self.window_type == "rolling" else 3
        if n < min_len:
            return pd.Series(np.nan, index=gdf.index, name=self.output_col, dtype=float)

        o_raw = gdf[self.open_col].to_numpy(dtype=float)
        h_raw = gdf[self.high_col].to_numpy(dtype=float)
        l_raw = gdf[self.low_col].to_numpy(dtype=float)
        c_raw = gdf[self.close_col].to_numpy(dtype=float)

        with np.errstate(divide="ignore", invalid="ignore"):
            o_log = np.where(o_raw > 0, np.log(o_raw), np.nan)
            h_log = np.where(h_raw > 0, np.log(h_raw), np.nan)
            l_log = np.where(l_raw > 0, np.log(l_raw), np.nan)
            c_log = np.where(c_raw > 0, np.log(c_raw), np.nan)

        m_log = 0.5 * (h_log + l_log)
        h1, l1, c1, m1 = h_log[:-1], l_log[:-1], c_log[:-1], m_log[:-1]
        o, h, l, c, m = o_log[1:], h_log[1:], l_log[1:], c_log[1:], m_log[1:]

        r1, r2, r3, r4, r5 = m - o, o - m1, m - c1, c1 - m1, o - c1
        tau = np.where(np.isnan(h) | np.isnan(l) | np.isnan(c1), np.nan, ((h != l) | (l != c1)).astype(float))
        po1 = tau * np.where(np.isnan(o) | np.isnan(h), np.nan, (o != h).astype(float))
        po2 = tau * np.where(np.isnan(o) | np.isnan(l), np.nan, (o != l).astype(float))
        pc1 = tau * np.where(np.isnan(c1) | np.isnan(h1), np.nan, (c1 != h1).astype(float))
        pc2 = tau * np.where(np.isnan(c1) | np.isnan(l1), np.nan, (c1 != l1).astype(float))

        valid_x1 = np.isfinite(r1) & np.isfinite(r2) & np.isfinite(r3) & np.isfinite(r4) & np.isfinite(tau)
        valid_x2 = np.isfinite(r1) & np.isfinite(r5) & np.isfinite(r4) & np.isfinite(tau)

        A = np.where(valid_x1, r1 * r2, np.nan)
        B = np.where(valid_x1, r3 * r4, np.nan)
        C = np.where(valid_x1, tau * r2, np.nan)
        D1 = np.where(valid_x1, tau * r4, np.nan)

        E = np.where(valid_x2, r1 * r5, np.nan)
        F = np.where(valid_x2, r5 * r4, np.nan)
        G = np.where(valid_x2, tau * r5, np.nan)
        D2 = np.where(valid_x2, tau * r4, np.nan)

        pair_df = pd.DataFrame(
            {
                "tau": tau, "po1": po1, "po2": po2, "pc1": pc1, "pc2": pc2,
                "r1": r1, "r3": r3, "r5": r5,
                "A": A, "B": B, "C": C, "D1": D1,
                "AA": A * A, "BB": B * B, "CC": C * C, "D1D1": D1 * D1,
                "AB": A * B, "AC": A * C, "AD1": A * D1, "BC": B * C, "BD1": B * D1, "CD1": C * D1,
                "E": E, "F": F, "G": G, "D2": D2,
                "EE": E * E, "FF": F * F, "GG": G * G, "D2D2": D2 * D2,
                "EF": E * F, "EG": E * G, "ED2": E * D2, "FG": F * G, "FD2": F * D2, "GD2": G * D2,
            },
            index=gdf.index[1:],
        )

        if self.window_type == "rolling":
            w_pairs = self.window_size - 1
            means = pair_df.rolling(window=w_pairs, min_periods=1).mean()
            tau_sum = pair_df["tau"].rolling(window=w_pairs, min_periods=1).sum()
            valid_idx = np.arange(len(pair_df)) >= (w_pairs - 1)
        else:
            means = pair_df.expanding(min_periods=2).mean()
            tau_sum = pair_df["tau"].expanding(min_periods=2).sum()
            valid_idx = np.arange(len(pair_df)) >= 1

        pt = means["tau"].to_numpy(dtype=float)
        po = (means["po1"] + means["po2"]).to_numpy(dtype=float)
        pc = (means["pc1"] + means["pc2"]).to_numpy(dtype=float)
        tau_s = tau_sum.to_numpy(dtype=float)
        good = valid_idx & (tau_s >= 2.0) & np.isfinite(pt) & (pt > 0.0) & (po > 0.0) & (pc > 0.0)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            p = np.where(good, -4.0 / po, np.nan)
            q = np.where(good, -4.0 / pc, np.nan)
            r_c1 = np.where(good, (4.0 * means["r1"].to_numpy()) / (po * pt), np.nan)
            s_c3 = np.where(good, (4.0 * means["r3"].to_numpy()) / (pc * pt), np.nan)
            s_c5 = np.where(good, (4.0 * means["r5"].to_numpy()) / (pc * pt), np.nan)

            e1 = p * means["A"].to_numpy() + q * means["B"].to_numpy() + r_c1 * means["C"].to_numpy() + s_c3 * means["D1"].to_numpy()
            ex1_sq = (
                (p ** 2) * means["AA"].to_numpy() + (q ** 2) * means["BB"].to_numpy()
                + (r_c1 ** 2) * means["CC"].to_numpy() + (s_c3 ** 2) * means["D1D1"].to_numpy()
                + 2.0 * p * q * means["AB"].to_numpy() + 2.0 * p * r_c1 * means["AC"].to_numpy()
                + 2.0 * p * s_c3 * means["AD1"].to_numpy() + 2.0 * q * r_c1 * means["BC"].to_numpy()
                + 2.0 * q * s_c3 * means["BD1"].to_numpy() + 2.0 * r_c1 * s_c3 * means["CD1"].to_numpy()
            )
            v1 = np.maximum(ex1_sq - e1 ** 2, 0.0)

            e2 = p * means["E"].to_numpy() + q * means["F"].to_numpy() + r_c1 * means["G"].to_numpy() + s_c5 * means["D2"].to_numpy()
            ex2_sq = (
                (p ** 2) * means["EE"].to_numpy() + (q ** 2) * means["FF"].to_numpy()
                + (r_c1 ** 2) * means["GG"].to_numpy() + (s_c5 ** 2) * means["D2D2"].to_numpy()
                + 2.0 * p * q * means["EF"].to_numpy() + 2.0 * p * r_c1 * means["EG"].to_numpy()
                + 2.0 * p * s_c5 * means["ED2"].to_numpy() + 2.0 * q * r_c1 * means["FG"].to_numpy()
                + 2.0 * q * s_c5 * means["FD2"].to_numpy() + 2.0 * r_c1 * s_c5 * means["GD2"].to_numpy()
            )
            v2 = np.maximum(ex2_sq - e2 ** 2, 0.0)

            vt = v1 + v2
            s2 = np.where(vt > 0.0, (v2 * e1 + v1 * e2) / vt, 0.5 * (e1 + e2))
            if self.sign:
                s = np.sign(s2) * np.sqrt(np.abs(s2))
            else:
                s = np.sqrt(np.maximum(s2, 0.0))
            vals = np.where(good, s, np.nan)

        out = pd.Series(np.nan, index=gdf.index, name=self.output_col, dtype=float)
        out.iloc[1:] = vals
        return out

    def _compute_liquidity(self, df: pd.DataFrame) -> pd.Series:
        df = df.copy()
        if isinstance(df.index, pd.MultiIndex):
            results = [self._compute_edge_vectorized_single(gdf) for _, gdf in grouped(df, axis="ts")]
            result = pd.concat(results).sort_index()
        else:
            result = self._compute_edge_vectorized_single(df).sort_index()
        result.name = self.output_col
        return result.reindex(df.index)
