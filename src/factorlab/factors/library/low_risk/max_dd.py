"""Auto-installed by apply_factorlab_upgrades.py from p0_factor_and_cost_patches.py."""

from typing import List, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

from factorlab.core.utils.utils import to_dataframe
from factorlab.factors.base import Factor


class MaxDD(Factor):
    """
    Exact Rolling & Expanding Maximum Drawdown low-risk factor.

    Pass 4 P0 Math Fix:
      Computes the TRUE window-local maximum drawdown over `[t - W + 1 .. t]`
      using vectorized `sliding_window_view` (eliminating the 2W - 1 peak leak
      from chaining two rolling windows).
    """

    def __init__(
        self,
        return_col: str = "ret",
        ret_type: str = "simple",
        is_price: bool = False,
        window_type: str = "rolling",
        window_size: int = 30,
        sign_flip: bool = False,
        **kwargs,
    ):
        super().__init__(
            name="MaxDD",
            description="Exact window-local Max Drawdown low-risk factor.",
            category="LowRisk",
        )
        if window_type not in {"rolling", "expanding"}:
            raise ValueError("window_type must be 'rolling' or 'expanding'.")
        if ret_type not in {"simple", "log"}:
            raise ValueError("ret_type must be 'simple' or 'log'.")
        if int(window_size) < 1:
            raise ValueError("window_size must be >= 1.")

        self.return_col = return_col
        self.ret_type = ret_type
        self.is_price = is_price
        self.window_type = window_type
        self.window_size = int(window_size)
        self.sign_flip = sign_flip
        self.kwargs = kwargs

    @property
    def inputs(self) -> List[str]:
        return [self.return_col]

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "MaxDD":
        self.validate_inputs(to_dataframe(X))
        self._is_fitted = True
        return self

    def _compute_single_asset(self, s: pd.Series) -> pd.Series:
        s = s.astype(float)
        n = len(s)
        if n == 0:
            return pd.Series(dtype=float, index=s.index)

        if self.is_price:
            lw = np.log(s.where(s > 0.0, np.nan)).to_numpy(dtype=float)
            wiped_mask = np.zeros(n, dtype=bool)
        elif self.ret_type == "simple":
            r_c = s.clip(lower=-1.0)
            wiped_bar = (r_c <= -1.0).to_numpy(dtype=bool)
            wiped_mask = np.maximum.accumulate(wiped_bar)
            log_r = np.log1p(r_c.where(r_c > -1.0, np.nan))
            lw = log_r.cumsum().to_numpy(dtype=float)
            lw = np.where(wiped_mask & s.notna().to_numpy(dtype=bool), -np.inf, lw)
        else:
            lw = s.cumsum().to_numpy(dtype=float)
            wiped_mask = np.zeros(n, dtype=bool)

        def _dd_from_lw(vals: np.ndarray, rmax: np.ndarray) -> np.ndarray:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                diff = vals - rmax
                res = np.expm1(diff)
            res = np.where((vals == -np.inf) & np.isfinite(rmax), -1.0, res)
            res = np.where(~np.isfinite(rmax) | np.isnan(vals), np.nan, res)
            return res

        if self.window_type == "expanding":
            valid_lw = ~np.isnan(lw)
            run_max = np.maximum.accumulate(np.where(valid_lw, lw, -np.inf))
            if not self.is_price:
                run_max = np.maximum(run_max, 0.0)
            dd_arr = _dd_from_lw(lw, run_max)
            return pd.Series(dd_arr, index=s.index, dtype=float).expanding(min_periods=1).min()

        W = self.window_size
        out = np.full(n, np.nan, dtype=float)
        prefix_end = min(W - 1, n)
        for t in range(prefix_end):
            sub = lw[: t + 1] if self.is_price else np.concatenate([[0.0], lw[: t + 1]])
            valid = sub[~np.isnan(sub)]
            if len(valid) > 0:
                rmax = np.maximum.accumulate(valid)
                dds = _dd_from_lw(valid, rmax)
                body = dds if self.is_price else dds[1:]
                fin = body[np.isfinite(body)]
                out[t] = float(np.min(fin)) if len(fin) > 0 else np.nan

        if n >= W:
            if self.is_price:
                wins = sliding_window_view(lw, W)
                valid_mask = ~np.isnan(wins)
                run_max = np.maximum.accumulate(np.where(valid_mask, wins, -np.inf), axis=1)
                dd_win = _dd_from_lw(wins, run_max)
            else:
                lw_ffill = pd.Series(lw).ffill().fillna(0.0).to_numpy(dtype=float)
                entry_ref = np.concatenate([[0.0], lw_ffill[:-1]])
                wins_body = sliding_window_view(lw, W)
                wins = np.column_stack([entry_ref[: len(wins_body)], wins_body])
                valid_mask = ~np.isnan(wins)
                run_max = np.maximum.accumulate(np.where(valid_mask, wins, -np.inf), axis=1)
                dd_win = _dd_from_lw(wins, run_max)[:, 1:]
            has_any = np.any(np.isfinite(dd_win), axis=1)
            mdd_tail = np.full(len(wins), np.nan, dtype=float)
            if has_any.any():
                mdd_tail[has_any] = np.nanmin(dd_win[has_any], axis=1)
            out[W - 1 :] = mdd_tail

        return pd.Series(out, index=s.index, dtype=float)

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform().")
        df = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df)

        df_s = df.sort_index()
        if isinstance(df_s.index, pd.MultiIndex):
            max_dd = df_s.groupby(level=1, group_keys=False)[self.return_col].apply(self._compute_single_asset)
        else:
            max_dd = self._compute_single_asset(df_s[self.return_col])

        if self.sign_flip:
            max_dd = -max_dd
        df[f"{self.name}_{self.window_size}"] = max_dd.reindex(df.index)
        return df

