"""
Pastor & Stambaugh (2003) Order-Flow Return-Reversal Liquidity Factor:
    src/factorlab/factors/library/liquidity/pastor_stambaugh.py

Reference:
    Pastor, L., & Stambaugh, R. F. (2003). "Liquidity Risk and Expected Stock Returns."
    Journal of Political Economy, 111(3), 642-685.
"""

from __future__ import annotations

from typing import List, Optional
import numpy as np
import pandas as pd

from factorlab.factors.library.liquidity.base import LiquidityFactor


class PastorStambaughLiquidity(LiquidityFactor):
    """
    Pastor & Stambaugh (2003) order-flow-induced return reversal liquidity measure (gamma_{i,t}):
        r^e_{i, tau} = theta_i + phi_i * r_{i, tau-1} + gamma_i * sign(r^e_{i, tau-1}) * DollarVol_{i, tau-1} + eps_{i, tau}
    estimated causally over trailing observations `tau <= t` (dollar volume expressed in $ millions).

    More illiquid assets exhibit more negative `gamma_{i,t} < 0` because signed volume temporarily pushes
    price away from fundamental value and induces next-period reversal.
    """

    def __init__(
        self,
        return_col: str = "ret",
        price_col: str = "close",
        volume_col: str = "volume",
        mkt_col: Optional[str] = None,
        window_type: str = "rolling",
        window_size: int = 63,
        output_col: str = "ps_liquidity",
        sign_flip: bool = False,
        **kwargs,
    ):
        if window_type not in {"rolling", "expanding"}:
            raise ValueError(
                f"PastorStambaughLiquidity requires window_type in {{'rolling', 'expanding'}}, got {window_type!r}."
            )
        if int(window_size) < 8:
            raise ValueError(f"PastorStambaughLiquidity requires window_size >= 8, got {window_size}.")

        super().__init__(
            input_col=return_col,
            window_type=window_type,
            window_size=window_size,
            sign_flip=sign_flip,
            **kwargs,
        )
        self.name = "PastorStambaughLiquidity"
        self.description = "Pastor & Stambaugh (2003) signed-order-flow return reversal liquidity factor."
        self.return_col = return_col
        self.price_col = price_col
        self.volume_col = volume_col
        self.mkt_col = mkt_col
        self.output_col = output_col

    @property
    def inputs(self) -> List[str]:
        cols = [self.return_col, self.price_col, self.volume_col]
        if self.mkt_col is not None:
            cols.append(self.mkt_col)
        return list(dict.fromkeys(cols))

    def validate_inputs(self, df: pd.DataFrame) -> None:
        super().validate_inputs(df)
        if df.index.has_duplicates:
            raise ValueError(f"Duplicate index labels are not supported in '{self.name}'.")

    def _ps_gamma_1d(self, r_arr: np.ndarray, re_arr: np.ndarray, dvol_m: np.ndarray) -> np.ndarray:
        n = len(r_arr)
        out = np.full(n, np.nan, dtype=float)
        if n < 6:
            return out

        # Strictly causal transition pairs at index tau: y[tau] = r^e[tau], x1[tau] = r[tau-1], x2[tau] = sign(r^e[tau-1]) * dvol_m[tau-1]
        y = re_arr.copy()
        x1 = np.empty(n, dtype=float)
        x2 = np.empty(n, dtype=float)
        x1[0] = np.nan
        x2[0] = np.nan
        x1[1:] = r_arr[:-1]
        x2[1:] = np.sign(re_arr[:-1]) * dvol_m[:-1]

        valid = np.isfinite(y) & np.isfinite(x1) & np.isfinite(x2)
        w = int(self.window_size)
        min_p = min(w, max(8, w // 2))

        for i in range(min_p - 1, n):
            lo = max(1, (i - w + 1) if self.window_type == "rolling" else 1)
            m = valid[lo : i + 1]
            cnt = int(np.sum(m))
            if cnt < max(6, min_p - 1):
                continue

            yw = y[lo : i + 1][m]
            z1 = x1[lo : i + 1][m]
            z2 = x2[lo : i + 1][m]

            yc = yw - float(np.mean(yw))
            z1c = z1 - float(np.mean(z1))
            z2c = z2 - float(np.mean(z2))

            s11 = float(np.dot(z1c, z1c))
            s22 = float(np.dot(z2c, z2c))
            if s11 <= 1e-20 or s22 <= 1e-20:
                continue
            s12 = float(np.dot(z1c, z2c))
            det = s11 * s22 - s12 * s12
            if det <= 1e-20 * (s11 * s22):
                continue

            sy1 = float(np.dot(z1c, yc))
            sy2 = float(np.dot(z2c, yc))
            gamma = (s11 * sy2 - s12 * sy1) / det
            if np.isfinite(gamma):
                out[i] = float(gamma)
        return out

    def _compute_liquidity(self, df: pd.DataFrame) -> pd.Series:
        cols = list(self.inputs)
        if self.mkt_col is None and "mkt_ret" in df.columns and "mkt_ret" not in cols:
            cols.append("mkt_ret")
        df_s = df[cols].sort_index()

        r_s = df_s[self.return_col].astype(float).replace([np.inf, -np.inf], np.nan)
        p_s = df_s[self.price_col].astype(float).where(lambda s: (s > 0.0) & np.isfinite(s), np.nan)
        v_s = df_s[self.volume_col].astype(float).where(lambda s: (s > 0.0) & np.isfinite(s), np.nan)
        dvol_millions = (p_s * v_s) / 1e6

        if self.mkt_col is not None:
            m_s = df_s[self.mkt_col].astype(float).replace([np.inf, -np.inf], np.nan)
        elif "mkt_ret" in df_s.columns:
            m_s = df_s["mkt_ret"].astype(float).replace([np.inf, -np.inf], np.nan)
        elif isinstance(df_s.index, pd.MultiIndex):
            m_s = r_s.groupby(level=0).transform("mean")
        else:
            m_s = pd.Series(0.0, index=df_s.index, dtype=float)

        re_s = r_s - m_s

        if isinstance(df_s.index, pd.MultiIndex):
            work = pd.DataFrame({"_r": r_s, "_re": re_s, "_dv": dvol_millions}, index=df_s.index)
            parts = []
            for _, grp in work.groupby(level=1, sort=False):
                vals = self._ps_gamma_1d(
                    grp["_r"].to_numpy(dtype=float),
                    grp["_re"].to_numpy(dtype=float),
                    grp["_dv"].to_numpy(dtype=float),
                )
                s_part = pd.Series(vals, index=grp.index, dtype=float)
                if self.smooth:
                    s_part = self._get_ts_window_op(s_part).mean()
                parts.append(s_part)
            res = pd.concat(parts).reindex(df.index) if parts else pd.Series(np.nan, index=df.index, dtype=float)
        else:
            vals = self._ps_gamma_1d(
                r_s.to_numpy(dtype=float),
                re_s.to_numpy(dtype=float),
                dvol_millions.to_numpy(dtype=float),
            )
            s_part = pd.Series(vals, index=df_s.index, dtype=float)
            if self.smooth:
                s_part = self._get_ts_window_op(s_part).mean()
            res = s_part.reindex(df.index)

        return res
