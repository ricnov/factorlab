"""
Frog-in-the-Pan (FIP) Information Discreteness Momentum Factor:
    src/factorlab/factors/library/trend/fip.py

Reference:
    Da, Z., Gurun, U. G., & Warachka, M. (2014). "Frog in the Pan: Continuous Information
    and Momentum." Review of Financial Studies, 27(7), 2171-2218.
"""

from __future__ import annotations

from typing import List
import numpy as np
import pandas as pd

from factorlab.factors.library.trend.base import TrendFactor


class InformationDiscreteness(TrendFactor):
    """
    Computes Da, Gurun & Warachka (2014) Information Discreteness:
        ID_{i,t} = sign(PRET_{i,t}) * (%neg_{i,t} - %pos_{i,t}) in [-1, 1]
    and continuous-information-weighted Frog-in-the-Pan momentum.
    """

    _VALID_MODES = {"fip_momentum", "neg_id", "raw_id"}

    def __init__(
        self,
        input_col: str = "close",
        window_type: str = "rolling",
        window_size: int = 126,
        skip_lags: int = 0,
        mode: str = "fip_momentum",
        scale: bool = False,
        **kwargs,
    ):
        if mode not in self._VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(self._VALID_MODES)}, got {mode!r}.")
        if window_type not in {"rolling", "expanding"}:
            raise ValueError(f"InformationDiscreteness requires window_type in {{'rolling', 'expanding'}}, got {window_type!r}.")
        if int(skip_lags) < 0:
            raise ValueError("skip_lags must be >= 0.")
        if int(window_size) - int(skip_lags) < 2:
            raise ValueError(f"window_size ({window_size}) - skip_lags ({skip_lags}) must be >= 2.")

        super().__init__(
            input_col=input_col,
            window_type=window_type,
            window_size=window_size,
            scale=scale,
            **kwargs,
        )
        self.name = "InformationDiscreteness"
        self.description = (
            "Da-Gurun-Warachka (2014) Frog-in-the-Pan (FIP) continuous information momentum factor."
        )
        self.skip_lags = int(skip_lags)
        self.mode = mode

    @property
    def inputs(self) -> List[str]:
        return self._with_scale_inputs([self.input_col])

    def validate_inputs(self, df: pd.DataFrame) -> None:
        super().validate_inputs(df)
        if df.index.has_duplicates:
            raise ValueError(f"Duplicate index labels are not supported in '{self.name}'.")

    def _compute_single(self, s_price: pd.Series, eff_w: int) -> pd.Series:
        p = s_price.astype(float).where(lambda s: (s > 0.0) & np.isfinite(s), np.nan)
        log_r = np.log(p / p.shift(1)).replace([np.inf, -np.inf], np.nan)

        valid_ind = log_r.notna().astype(float)
        pos_ind = (log_r > 1e-12).astype(float).where(log_r.notna(), np.nan)
        neg_ind = (log_r < -1e-12).astype(float).where(log_r.notna(), np.nan)
        nz_ind = pos_ind + neg_ind

        min_p = min(eff_w, max(2, eff_w // 2))
        if self.window_type == "rolling":
            cum_log = log_r.rolling(window=eff_w, min_periods=min_p).sum()
            n_valid = valid_ind.rolling(window=eff_w, min_periods=min_p).sum()
            n_pos = pos_ind.rolling(window=eff_w, min_periods=min_p).sum()
            n_neg = neg_ind.rolling(window=eff_w, min_periods=min_p).sum()
            n_nz = nz_ind.rolling(window=eff_w, min_periods=min_p).sum()
        else:
            cum_log = log_r.expanding(min_periods=min_p).sum()
            n_valid = valid_ind.expanding(min_periods=min_p).sum()
            n_pos = pos_ind.expanding(min_periods=min_p).sum()
            n_neg = neg_ind.expanding(min_periods=min_p).sum()
            n_nz = nz_ind.expanding(min_periods=min_p).sum()

        # Da, Gurun & Warachka (2014) Eq. (1): %pos + %neg + %zero = 1 over all valid trading days
        denom = n_valid.where(n_valid > 0.0, np.nan)
        pct_pos = n_pos / denom
        pct_neg = n_neg / denom

        pret_sign = np.sign(cum_log)
        id_raw = (pret_sign * (pct_neg - pct_pos)).where(cum_log.notna(), np.nan)
        # Flat zero-move windows have zero discreteness
        flat_mask = cum_log.notna() & ((n_nz == 0.0) | (cum_log.abs() <= 1e-12))
        id_raw = id_raw.where(~flat_mask, 0.0).clip(-1.0, 1.0)

        if self.mode == "raw_id":
            res = id_raw
        elif self.mode == "neg_id":
            res = -id_raw
        else:
            # Continuous-information weight in [0, 1] amplifying gradual winners/losers,
            # normalized by valid observation count `denom` for horizon invariance in expanding/gappy windows
            cont_weight = 0.5 * (1.0 - id_raw)
            scaled_pret = (cum_log / denom) * np.sqrt(float(eff_w))
            res = scaled_pret * cont_weight

        if self.skip_lags > 0:
            res = res.shift(self.skip_lags)
        return res.replace([np.inf, -np.inf], np.nan)

    def _compute_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        eff_w = int(self.window_size) - self.skip_lags
        s_in = df[self.input_col].sort_index()
        if isinstance(s_in.index, pd.MultiIndex):
            parts = [self._compute_single(grp, eff_w) for _, grp in s_in.groupby(level=1, sort=False)]
            out = pd.concat(parts) if parts else pd.Series(dtype=float, index=s_in.index)
        else:
            out = self._compute_single(s_in, eff_w)
        return out.reindex(df.index).to_frame("trend")
