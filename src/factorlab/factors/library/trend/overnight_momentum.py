"""
Overnight vs. Intraday Tug-of-War Momentum Factor:
    src/factorlab/factors/library/trend/overnight_momentum.py

Reference:
    Lou, D., Polk, C., & Skouras, S. (2019). "A Tug of War: Overnight Versus Intraday
    Expected Returns." Journal of Financial Economics, 134(1), 192-213.
"""

from __future__ import annotations

from typing import List
import numpy as np
import pandas as pd

from factorlab.factors.library.trend.base import TrendFactor


class OvernightMomentum(TrendFactor):
    """
    Decomposes close-to-close log returns into overnight (`ln(Open_t / Close_{t-1})`, driven by
    retail attention and opening order imbalances) and intraday (`ln(Close_t / Open_t)`, driven by
    institutional intraday execution) components following Lou, Polk & Skouras (2019).

    Components
    ----------
    - `'intraday'`: Institutional intraday continuation leg (carries the positive close-to-close momentum premium).
    - `'overnight'`: Retail overnight continuation / daytime reversal leg.
    - `'tug_of_war'`: `r_overnight - r_intraday` clientele divergence spread.
    """

    _VALID_COMPONENTS = {"overnight", "intraday", "tug_of_war"}

    def __init__(
        self,
        open_col: str = "open",
        close_col: str = "close",
        component: str = "tug_of_war",
        skip_lags: int = 0,
        window_type: str = "rolling",
        window_size: int = 126,
        scale: bool = False,
        **kwargs,
    ):
        if component not in self._VALID_COMPONENTS:
            raise ValueError(f"component must be one of {sorted(self._VALID_COMPONENTS)}, got {component!r}.")
        if int(skip_lags) < 0:
            raise ValueError("skip_lags must be >= 0.")
        if int(window_size) - int(skip_lags) < 2:
            raise ValueError(f"window_size ({window_size}) - skip_lags ({skip_lags}) must be >= 2.")
        if window_type not in {"rolling", "ewm", "expanding"}:
            raise ValueError(f"window_type must be 'rolling', 'ewm', or 'expanding', got {window_type!r}.")

        super().__init__(
            input_col=close_col,
            window_type=window_type,
            window_size=window_size,
            scale=scale,
            **kwargs,
        )
        self.name = "OvernightMomentum"
        self.description = (
            "Lou-Polk-Skouras (2019) overnight vs. intraday return decomposition momentum factor."
        )
        self.open_col = open_col
        self.close_col = close_col
        self.component = component
        self.skip_lags = int(skip_lags)

    @property
    def inputs(self) -> List[str]:
        return self._with_scale_inputs([self.open_col, self.close_col])

    def validate_inputs(self, df: pd.DataFrame) -> None:
        super().validate_inputs(df)
        if df.index.has_duplicates:
            raise ValueError(f"Duplicate index labels are not supported in '{self.name}'.")

    def _extract_leg_1d(self, gdf: pd.DataFrame) -> pd.Series:
        o = gdf[self.open_col].astype(float).where(lambda s: (s > 0.0) & np.isfinite(s), np.nan)
        c = gdf[self.close_col].astype(float).where(lambda s: (s > 0.0) & np.isfinite(s), np.nan)
        prev_c = c.shift(1)

        r_overnight = np.log(o / prev_c).replace([np.inf, -np.inf], np.nan)
        r_intraday = np.log(c / o).replace([np.inf, -np.inf], np.nan)

        if self.component == "overnight":
            return r_overnight
        if self.component == "intraday":
            return r_intraday
        return r_overnight - r_intraday

    def _prepare_scale_input(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.scaling_method == "atr" or self.return_transformer is None:
            return df
        req_cols = list(dict.fromkeys([self.open_col, self.close_col]))
        df_s = df[req_cols].sort_index()
        if isinstance(df_s.index, pd.MultiIndex):
            parts = [self._extract_leg_1d(grp) for _, grp in df_s.groupby(level=1, sort=False)]
            leg_s = pd.concat(parts) if parts else pd.Series(dtype=float, index=df_s.index)
        else:
            leg_s = self._extract_leg_1d(df_s)
        out = df.copy()
        out["_trend_ret"] = leg_s.reindex(df.index)
        return out

    def _compute_single(self, gdf: pd.DataFrame, eff_horizon: int) -> pd.Series:
        leg = self._extract_leg_1d(gdf)
        min_p = min(eff_horizon, max(2, eff_horizon // 2))
        scale_sqrt = np.sqrt(float(eff_horizon))
        if self.window_type == "rolling":
            agg = leg.rolling(window=eff_horizon, min_periods=min_p).mean() * scale_sqrt
        elif self.window_type == "ewm":
            agg = leg.ewm(span=eff_horizon, min_periods=min_p).mean() * scale_sqrt
        else:
            agg = leg.expanding(min_periods=min_p).mean() * scale_sqrt

        if self.skip_lags > 0:
            agg = agg.shift(self.skip_lags)
        return agg.replace([np.inf, -np.inf], np.nan)

    def _compute_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        eff_horizon = int(self.window_size) - self.skip_lags
        req_cols = list(dict.fromkeys([self.open_col, self.close_col]))
        df_s = df[req_cols].sort_index()
        if isinstance(df_s.index, pd.MultiIndex):
            parts = [self._compute_single(grp, eff_horizon) for _, grp in df_s.groupby(level=1, sort=False)]
            out = pd.concat(parts) if parts else pd.Series(dtype=float, index=df_s.index)
        else:
            out = self._compute_single(df_s, eff_horizon)
        return out.reindex(df.index).to_frame("trend")
