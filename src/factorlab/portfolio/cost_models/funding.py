"""Auto-installed by apply_factorlab_upgrades.py from p0_factor_and_cost_patches.py."""

from typing import Optional, Union

import numpy as np
import pandas as pd

from factorlab.portfolio.cost_models.base import CostModelBase, skipna_sum, values_on


class FundingCostModel(CostModelBase):
    """Perpetual futures funding & equity short-borrow holding cost model (sorted-index & inf-safe)."""

    def __init__(
        self,
        rates: Optional[Union[float, pd.Series, pd.DataFrame]] = None,
        mode: str = "perpetual",
        default_rate: float = 0.0,
        rates_are_annual: bool = False,
        ann_factor: int = 252,
    ):
        if mode not in {"perpetual", "short_borrow"}:
            raise ValueError("mode must be 'perpetual' or 'short_borrow'.")
        if int(ann_factor) <= 0:
            raise ValueError("ann_factor must be > 0.")
        super().__init__(name="FundingCostModel")
        if isinstance(rates, pd.DataFrame):
            if isinstance(rates.index, pd.MultiIndex):
                self.rates = rates.iloc[:, 0].sort_index().unstack(level=1).sort_index()
            else:
                self.rates = rates.sort_index()
        elif isinstance(rates, pd.Series) and isinstance(rates.index, pd.MultiIndex):
            self.rates = rates.sort_index().unstack(level=1).sort_index()
        else:
            self.rates = rates
        self.mode = mode
        self.default_rate = float(default_rate)
        self.rates_are_annual = bool(rates_are_annual)
        self.ann_factor = int(ann_factor)
        self._current_rates: Optional[Union[float, pd.Series]] = None

    def update_market_state(
        self,
        rates: Optional[Union[float, pd.Series]] = None,
        date: Optional[pd.Timestamp] = None,
    ) -> None:
        if rates is not None:
            self._current_rates = rates
        elif date is not None and isinstance(self.rates, pd.DataFrame):
            prior = self.rates.loc[:date]
            self._current_rates = prior.iloc[-1] if not prior.empty else pd.Series(dtype=float)

    def _resolve_rate_values(self, assets: pd.Index, prices: Optional[pd.Series]) -> np.ndarray:
        source = self._current_rates
        if source is None:
            if isinstance(self.rates, pd.DataFrame):
                lookup_date = prices.name if (prices is not None and isinstance(prices.name, pd.Timestamp)) else None
                if lookup_date is not None:
                    prior = self.rates.loc[:lookup_date]
                    source = prior.iloc[-1] if not prior.empty else None
                else:
                    source = None
            else:
                source = self.rates

        if source is None:
            out = np.full(len(assets), self.default_rate, dtype=float)
        elif np.isscalar(source):
            out = np.full(len(assets), float(source) if np.isfinite(source) else self.default_rate, dtype=float)
        else:
            raw = values_on(source, assets)
            out = np.where(np.isfinite(raw), raw, self.default_rate)
        return (out / float(self.ann_factor)) if self.rates_are_annual else out

    def _resolve_rates(self, assets: pd.Index, prices: Optional[pd.Series]) -> pd.Series:
        return pd.Series(self._resolve_rate_values(assets, prices), index=assets, dtype=float)

    def compute_cost(
        self,
        current_weights: pd.Series,
        target_weights: pd.Series,
        prices: pd.Series,
        portfolio_value: float,
    ) -> float:
        if portfolio_value <= 0.0:
            return 0.0
        w = target_weights.to_numpy(dtype=float, na_value=np.nan)
        w = np.where(np.isfinite(w), w, 0.0)
        r = self._resolve_rate_values(target_weights.index, prices)
        if self.mode == "perpetual":
            return float(skipna_sum(w * r) * float(portfolio_value))
        short_exposure = np.where(-w >= 0.0, -w, 0.0)
        return float(skipna_sum(short_exposure * np.where(np.isnan(r) | (r >= 0.0), r, 0.0)) * float(portfolio_value))
