"""Auto-installed by apply_factorlab_upgrades.py from p0_factor_and_cost_patches.py."""

from typing import Optional, Union

import numpy as np
import pandas as pd

from factorlab.portfolio.cost_models.base import CostModelBase


class FundingCostModel(CostModelBase):
    """Perpetual futures funding & equity short-borrow holding cost model (sorted-index & inf-safe)."""

    def __init__(
        self,
        rates: Optional[Union[float, pd.Series, pd.DataFrame]] = None,
        mode: str = "perpetual",
        default_rate: float = 0.0,
    ):
        if mode not in {"perpetual", "short_borrow"}:
            raise ValueError("mode must be 'perpetual' or 'short_borrow'.")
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

    def _resolve_rates(self, assets: pd.Index, prices: Optional[pd.Series]) -> pd.Series:
        source = self._current_rates
        if source is None:
            if isinstance(self.rates, pd.DataFrame):
                lookup_date = prices.name if (prices is not None and isinstance(prices.name, pd.Timestamp)) else None
                if lookup_date is not None:
                    prior = self.rates.loc[:lookup_date]
                    source = prior.iloc[-1] if not prior.empty else None
                else:
                    source = self.rates.iloc[-1]
            else:
                source = self.rates

        if source is None:
            return pd.Series(self.default_rate, index=assets, dtype=float)
        if np.isscalar(source):
            val = float(source) if np.isfinite(source) else self.default_rate
            return pd.Series(val, index=assets, dtype=float)
        return source.reindex(assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(self.default_rate)

    def compute_cost(
        self,
        current_weights: pd.Series,
        target_weights: pd.Series,
        prices: pd.Series,
        portfolio_value: float,
    ) -> float:
        if portfolio_value <= 0.0:
            return 0.0
        w = target_weights.astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        r = self._resolve_rates(w.index, prices)
        if self.mode == "perpetual":
            return float((w * r).sum() * float(portfolio_value))
        short_exposure = (-w).clip(lower=0.0)
        return float((short_exposure * r.clip(lower=0.0)).sum() * float(portfolio_value))

