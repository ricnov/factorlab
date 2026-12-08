"""Auto-installed by apply_factorlab_upgrades.py from targets_completed.py."""

from typing import List, Optional, Union
import numpy as np
import pandas as pd

from factorlab.core.utils.utils import to_dataframe
from factorlab.targets.base import Target


class TripleBarrierLabels(Target):
    """Lopez de Prado (2018) volatility-scaled Triple-Barrier ML labeling."""

    def __init__(self, price_col: str = "close", vol_col: Optional[str] = None, vol_window: int = 20, pt_mult: float = 2.0, sl_mult: float = 2.0, max_holding: int = 10, vertical_label_mode: str = "zero", output_prefix: str = "tb"):
        if max_holding < 1: raise ValueError("max_holding must be >= 1.")
        if pt_mult < 0.0 or sl_mult < 0.0: raise ValueError("pt_mult and sl_mult must be >= 0.0.")
        if vertical_label_mode not in {"zero", "sign"}: raise ValueError("vertical_label_mode must be 'zero' or 'sign'.")
        super().__init__(name="TripleBarrierLabels", description="Lopez de Prado (2018) triple-barrier labels.")
        self.price_col, self.vol_col, self.vol_window = price_col, vol_col, int(vol_window)
        self.pt_mult, self.sl_mult, self.max_holding = float(pt_mult), float(sl_mult), int(max_holding)
        self.vertical_label_mode, self.output_prefix = vertical_label_mode, output_prefix

    @property
    def inputs(self) -> List[str]: return [self.price_col, self.vol_col] if self.vol_col else [self.price_col]

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "TripleBarrierLabels":
        self.validate_inputs(to_dataframe(X)); self._is_fitted = True; return self

    def _label_single_asset(self, sub_df: pd.DataFrame) -> pd.DataFrame:
        prices = sub_df[self.price_col].to_numpy(dtype=float)
        n = len(prices)
        if self.vol_col is not None:
            vols = sub_df[self.vol_col].to_numpy(dtype=float)
        else:
            log_rets = pd.Series(np.log(np.where(prices > 0, prices, np.nan))).diff()
            vols = log_rets.ewm(span=self.vol_window, min_periods=max(2, self.vol_window // 2)).std().to_numpy()

        labels, realized_rets, holdings = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        for i in range(n - 1):
            p0, sigma = prices[i], vols[i]
            if not np.isfinite(p0) or p0 <= 0 or not np.isfinite(sigma) or sigma <= 0: continue
            end = min(i + self.max_holding, n - 1)
            path = prices[i + 1 : end + 1]
            if len(path) == 0: continue
            cum_log_rets = np.log(np.where(path > 0, path, np.nan) / p0)
            upper = self.pt_mult * sigma if self.pt_mult > 0 else np.inf
            lower = -self.sl_mult * sigma if self.sl_mult > 0 else -np.inf
            hit_up = np.where(cum_log_rets >= upper)[0]
            hit_dn = np.where(cum_log_rets <= lower)[0]
            t_up = int(hit_up[0]) if len(hit_up) > 0 else None
            t_dn = int(hit_dn[0]) if len(hit_dn) > 0 else None

            if t_up is not None and (t_dn is None or t_up <= t_dn):
                labels[i], realized_rets[i], holdings[i] = 1.0, cum_log_rets[t_up], float(t_up + 1)
            elif t_dn is not None:
                labels[i], realized_rets[i], holdings[i] = -1.0, cum_log_rets[t_dn], float(t_dn + 1)
            elif i + self.max_holding <= n - 1:
                final_ret = cum_log_rets[-1]
                if np.isfinite(final_ret):
                    labels[i] = 0.0 if self.vertical_label_mode == "zero" else float(np.sign(final_ret))
                    realized_rets[i], holdings[i] = final_ret, float(len(path))

        return pd.DataFrame({f"{self.output_prefix}_label": labels, f"{self.output_prefix}_ret": realized_rets, f"{self.output_prefix}_holding": holdings}, index=sub_df.index)

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted: raise RuntimeError(f"Transform '{self.name}' must be fitted before transform().")
        df = to_dataframe(X).copy(deep=True); self.validate_inputs(df)
        df_s = df.sort_index()
        cols = self.inputs
        if isinstance(df_s.index, pd.MultiIndex):
            parts = [self._label_single_asset(grp) for _, grp in df_s[cols].groupby(level=1)]
            labeled = pd.concat(parts) if parts else pd.DataFrame(index=df_s.index)
        else:
            labeled = self._label_single_asset(df_s)
        for col in labeled.columns:
            df[col] = labeled[col].reindex(df.index)
        return df

