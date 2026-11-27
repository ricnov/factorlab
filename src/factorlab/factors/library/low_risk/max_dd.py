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
        if self.is_price:
            wealth = s.where(s > 0.0, np.nan)
        elif self.ret_type == "simple":
            wealth = (1.0 + s.clip(lower=-1.0)).cumprod()
        else:
            wealth = np.exp(s.cumsum())

        w_arr = wealth.to_numpy(dtype=float)
        n = len(w_arr)
        if n == 0:
            return pd.Series(dtype=float, index=s.index)

        if self.window_type == "expanding":
            peak = pd.Series(w_arr, index=s.index).expanding(min_periods=1).max()
            if not self.is_price:
                peak = peak.clip(lower=1.0)
            dd = (wealth / peak.replace(0.0, np.nan)) - 1.0
            return dd.expanding(min_periods=1).min()

        # Exact window-local rolling MaxDD over [t - W + 1 .. t]:
        # - For prices (is_price=True): window contains W prices [t-W+1 .. t]
        # - For returns (is_price=False): window of W returns starts from forward-filled entry wealth w_{t-W} (w_{-1} = 1.0)
        W = self.window_size
        out = np.full(n, np.nan, dtype=float)
        prefix_end = min(W - 1, n)
        for t in range(prefix_end):
            sub = w_arr[: t + 1] if self.is_price else np.concatenate([[1.0], w_arr[: t + 1]])
            valid = sub[np.isfinite(sub) & (sub > 0.0 if self.is_price else sub >= 0.0)]
            if len(valid) > 0:
                rmax = np.maximum.accumulate(valid)
                with np.errstate(divide="ignore", invalid="ignore"):
                    dds = np.where(rmax > 0.0, (valid / rmax) - 1.0, np.nan)
                body = dds if self.is_price else dds[1:]
                fin = body[np.isfinite(body)]
                out[t] = float(np.min(fin)) if len(fin) > 0 else np.nan

        if n >= W:
            if self.is_price:
                wins = sliding_window_view(w_arr, W)
                valid_mask = np.isfinite(wins) & (wins > 0.0)
                run_max = np.maximum.accumulate(np.where(valid_mask, wins, -np.inf), axis=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    dd_win = np.where(valid_mask & (run_max > 0.0), (wins / run_max) - 1.0, np.nan)
            else:
                # Forward-fill ONLY the prepended entry-equity reference so an internal NaN never erases pre-gap wealth
                w_ffill = pd.Series(w_arr).ffill().fillna(1.0).to_numpy(dtype=float)
                entry_ref = np.concatenate([[1.0], w_ffill[:-1]])
                wins_body = sliding_window_view(w_arr, W)
                wins = np.column_stack([entry_ref[: len(wins_body)], wins_body])
                valid_mask = np.isfinite(wins) & (wins >= 0.0)
                run_max = np.maximum.accumulate(np.where(valid_mask, wins, -np.inf), axis=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    dd_win = np.where(valid_mask & (run_max > 0.0), (wins / run_max) - 1.0, np.nan)[:, 1:]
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

