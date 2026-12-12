"""
Spread-Based Transaction Cost Model for FactorLab:
    src/factorlab/portfolio/cost_models/spread.py

Audit Pass 4 Fixes:
  - Sorts DataFrame `spreads` index once in `__init__` so `.loc[:date]` never raises
    KeyError on unsorted inputs.
  - Replaces `inf` / `-inf` with `np.nan` before fallback filling so anomalous
    spread values cannot wipe out equity to 0.
"""

from typing import Optional, Union
from warnings import warn

import numpy as np
import pandas as pd

from factorlab.portfolio.cost_models.base import (
    CostModelBase,
    aligned_weight_arrays,
    clip_values,
    skipna_sum,
    values_on,
)


class SpreadCostModel(CostModelBase):
    """Bid-ask spread crossing cost model compatible with Rebalancer & BacktestEngine."""

    def __init__(
        self,
        spreads: Optional[Union[float, pd.Series, pd.DataFrame]] = None,
        default_spread: float = 0.0010,
        half_spread_factor: float = 0.5,
        commission_rate: float = 0.0,
        min_spread: float = 0.0,
        max_spread: float = 0.10,
    ):
        if default_spread < 0.0 or half_spread_factor < 0.0 or commission_rate < 0.0:
            raise ValueError("default_spread, half_spread_factor, and commission_rate must be >= 0.")
        if min_spread < 0.0 or min_spread > max_spread:
            raise ValueError("Require 0.0 <= min_spread <= max_spread.")

        super().__init__(name="SpreadCostModel")
        if isinstance(spreads, pd.DataFrame):
            self.spreads = (
                spreads.iloc[:, 0].sort_index().unstack(level=1).sort_index()
                if isinstance(spreads.index, pd.MultiIndex)
                else spreads.sort_index()
            )
        elif isinstance(spreads, pd.Series) and isinstance(spreads.index, pd.MultiIndex):
            self.spreads = spreads.sort_index().unstack(level=1).sort_index()
        else:
            self.spreads = spreads
        self.default_spread = float(default_spread)
        self.half_spread_factor = float(half_spread_factor)
        self.commission_rate = float(commission_rate)
        self.min_spread = float(min_spread)
        self.max_spread = float(max_spread)
        self._current_spreads: Optional[Union[float, pd.Series]] = None
        self._last_missing: Optional[pd.Series] = None
        self._warned_default = False

    def update_market_state(
        self,
        spreads: Optional[Union[float, pd.Series]] = None,
        date: Optional[pd.Timestamp] = None,
    ) -> None:
        if spreads is not None:
            self._current_spreads = spreads
        elif date is not None and isinstance(self.spreads, pd.DataFrame):
            if date in self.spreads.index:
                row = self.spreads.loc[date]
                self._current_spreads = row.iloc[-1] if isinstance(row, pd.DataFrame) else row
            else:
                prior = self.spreads.loc[:date]
                self._current_spreads = prior.iloc[-1] if not prior.empty else pd.Series(dtype=float)

    def _resolve_spread_values(
        self,
        assets: pd.Index,
        prices: Optional[pd.Series],
        spreads_override: Optional[Union[float, pd.Series]] = None,
        date: Optional[pd.Timestamp] = None,
    ):
        """Returns `(spreads, missing)` as arrays aligned to `assets`; `missing` is None unless per-asset data was used."""
        source = spreads_override if spreads_override is not None else self._current_spreads
        if source is None:
            if isinstance(self.spreads, pd.DataFrame):
                lookup_date = date
                if lookup_date is None and prices is not None and isinstance(prices.name, pd.Timestamp):
                    lookup_date = prices.name
                if lookup_date is not None:
                    prior = self.spreads.loc[:lookup_date]
                    source = prior.iloc[-1] if not prior.empty else None
                else:
                    source = None
            else:
                source = self.spreads

        missing = None
        if source is None:
            resolved = np.full(len(assets), self.default_spread, dtype=float)
        elif np.isscalar(source):
            val = float(source) if np.isfinite(source) else self.default_spread
            resolved = np.full(len(assets), val, dtype=float)
        elif isinstance(source, pd.Series):
            raw = values_on(source, assets)
            missing = ~np.isfinite(raw)
            resolved = np.where(missing, self.default_spread, raw)
        else:
            raise TypeError(f"Unsupported spreads type: {type(source)}")

        return clip_values(resolved, lower=self.min_spread, upper=self.max_spread), missing

    def _resolve_spreads(
        self,
        assets: pd.Index,
        prices: Optional[pd.Series],
        spreads_override: Optional[Union[float, pd.Series]] = None,
        date: Optional[pd.Timestamp] = None,
    ) -> pd.Series:
        resolved, missing = self._resolve_spread_values(assets, prices, spreads_override, date)
        if missing is not None:
            self._last_missing = pd.Series(missing, index=assets)
        return pd.Series(resolved, index=assets, dtype=float)

    def compute_cost(
        self,
        current_weights: pd.Series,
        target_weights: pd.Series,
        prices: pd.Series,
        portfolio_value: float,
        spreads: Optional[Union[float, pd.Series]] = None,
        date: Optional[pd.Timestamp] = None,
    ) -> float:
        if portfolio_value <= 0.0:
            return 0.0
        index, old_w, new_w = aligned_weight_arrays(current_weights, target_weights)
        turnover = np.abs(new_w - old_w)
        self._last_missing = None
        spread_vec, missing = self._resolve_spread_values(index, prices, spreads_override=spreads, date=date)
        if missing is not None:
            self._last_missing = pd.Series(missing, index=index)
            if not self._warned_default:
                n_miss = int((missing & (turnover > 0.0)).sum())
                if n_miss > 0:
                    self._warned_default = True
                    warn(
                        f"SpreadCostModel: {n_miss} traded asset(s) have no spread data; using "
                        f"default_spread={self.default_spread}. This warning is shown once.",
                        RuntimeWarning,
                    )
        effective_rate = self.half_spread_factor * spread_vec + self.commission_rate
        return float(skipna_sum(turnover * effective_rate) * float(portfolio_value))
