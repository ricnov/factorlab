from __future__ import annotations
import numpy as np
import pandas as pd
from factorlab.features.residuals import Residuals
from factorlab.factors.library.value.base import ValueFactor


class ValueResidual(ValueFactor):
    """
    Computes the value factor as the residuals from regressing price on a fundamental metric.

    Parameters
    ----------
    window_type : str, {'rolling', 'ewm', 'expanding'}, default "rolling"
        Method for time-series regression when ``axis="ts"``.
    window_size : int, default 360
        Window size for time-series regression when ``axis="ts"``.
    axis : {'ts', 'cs'}, default 'ts'
        ``'ts'`` regresses per asset over time; ``'cs'`` regresses across the cross-section on each date.
    log_space : bool, default False
        When True, regresses ``log(price)`` on ``log(fundamental)`` where both are positive so residuals
        are scale-invariant percentage valuation discounts rather than raw currency units.
    """

    def __init__(
        self,
        window_type: str = 'rolling',
        window_size: int = 360,
        axis: str = 'ts',
        log_space: bool = False,
        **kwargs,
    ):
        if axis not in {'ts', 'cs'}:
            raise ValueError("axis must be 'ts' or 'cs'.")
        super().__init__(**kwargs)
        self.name = 'ValueResidual'
        self.description = (
            'Value Residual factor computed as the residuals from regressing price on a fundamental metric.'
        )
        self.window_type = window_type
        self.window_size = window_size
        self.axis = axis
        self.log_space = bool(log_space)

    def _compute_value(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the value residual signal: (fitted fundamental fair value) - price,
        so undervalued (cheap) assets receive higher scores consistently with ValueRatio.
        """
        if self.axis == 'cs' and isinstance(df.index, pd.MultiIndex):
            out = df.copy()
            y_raw = pd.to_numeric(out[self.price_col], errors='coerce').to_numpy(dtype=float)
            x_raw = pd.to_numeric(out[self.fundamental_col], errors='coerce').to_numpy(dtype=float)
            if self.log_space:
                with np.errstate(invalid='ignore', divide='ignore'):
                    y = np.where(y_raw > 0.0, np.log(y_raw), np.nan)
                    x = np.where(x_raw > 0.0, np.log(x_raw), np.nan)
            else:
                y, x = y_raw, x_raw
            res = np.full(len(out), np.nan, dtype=float)
            dates = out.index.get_level_values(0)
            for _, pos in pd.Series(np.arange(len(out))).groupby(dates, sort=False).indices.items():
                yi, xi = y[pos], x[pos]
                ok = np.isfinite(yi) & np.isfinite(xi)
                if int(ok.sum()) >= 3:
                    xm, ym = xi[ok].mean(), yi[ok].mean()
                    dx = xi[ok] - xm
                    denom = float(np.dot(dx, dx))
                    slope = float(np.dot(dx, yi[ok] - ym) / denom) if denom > 1e-18 else 0.0
                    fitted = ym + slope * (xi[ok] - xm)
                    sub = np.full(len(pos), np.nan, dtype=float)
                    sub[ok] = fitted - yi[ok]
                    res[pos] = sub
            out[self.output_col] = res
            return out

        work = df
        price_col, fund_col = self.price_col, self.fundamental_col
        if self.log_space:
            work = df.copy()
            price_col, fund_col = '__vr_log_p', '__vr_log_f'
            p_num = pd.to_numeric(work[self.price_col], errors='coerce')
            f_num = pd.to_numeric(work[self.fundamental_col], errors='coerce')
            with np.errstate(invalid='ignore', divide='ignore'):
                work[price_col] = np.log(p_num.where(p_num > 0.0))
                work[fund_col] = np.log(f_num.where(f_num > 0.0))
        value_df = Residuals(
            target_col=price_col,
            feature_col=fund_col,
            model='linear',
            window_type=self.window_type,
            window_size=self.window_size,
            output_col=self.output_col,
        ).compute(work)
        out = df.copy()
        out[self.output_col] = -value_df[self.output_col]
        return out
