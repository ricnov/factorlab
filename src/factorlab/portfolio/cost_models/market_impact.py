"""
Square-Root Market Impact & Composite Transaction Cost Models for FactorLab:
    src/factorlab/portfolio/cost_models/market_impact.py

References
----------
- Almgren, R., & Chriss, N. (2001). Optimal Execution of Portfolio Transactions.
- Kyle, A. S., & Obizhaeva, A. A. (2016). Market Microstructure Invariance.

Audit Pass 4 Fixes:
  - Sorts DataFrame `volatilities` and `adv` indices in `__init__` (prevents `.loc[:date]` KeyError).
  - Guards against `inf` / `-inf` values in `vol_vec` and `adv_vec`.
  - Applies exact Almgren & Chriss (2001, Eq. 5) `0.5 * permanent_impact_coeff * vol * pi`
    average execution shortfall factor for linear permanent market impact.
"""

import inspect
from typing import List, Optional, Union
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


class SquareRootImpactModel(CostModelBase):
    """
    Empirical Square-Root Law + Almgren-Chriss Permanent Market Impact Model:

        Q_i = |w_new,i - w_old,i| * V_port
        pi_i = Q_i / ADV_i
        slippage_i = impact_coeff * sigma_i * (pi_i ** exponent)
                     + 0.5 * permanent_impact_coeff * sigma_i * pi_i
        Cost_impact = sum_i Q_i * slippage_i
    """

    def __init__(
        self,
        volatilities: Optional[Union[float, pd.Series, pd.DataFrame]] = None,
        adv: Optional[Union[float, pd.Series, pd.DataFrame]] = None,
        impact_coeff: float = 0.5,
        permanent_impact_coeff: float = 0.0,
        exponent: float = 0.5,
        default_volatility: float = 0.02,
        default_adv: float = 10_000_000.0,
        min_adv: float = 1.0,
        max_participation: Optional[float] = None,
    ):
        if impact_coeff < 0.0 or permanent_impact_coeff < 0.0:
            raise ValueError("impact_coeff and permanent_impact_coeff must be >= 0.")
        if not (0.0 < exponent <= 1.0):
            raise ValueError("exponent must lie in (0.0, 1.0].")
        if default_volatility < 0.0 or default_adv <= 0.0 or min_adv <= 0.0:
            raise ValueError("default_volatility must be >= 0 and default_adv/min_adv > 0.")
        if max_participation is not None and max_participation <= 0.0:
            raise ValueError("max_participation must be strictly positive when specified.")

        super().__init__(name="SquareRootImpactModel")
        if isinstance(volatilities, pd.DataFrame):
            self.volatilities = (
                volatilities.iloc[:, 0].sort_index().unstack(level=1).sort_index()
                if isinstance(volatilities.index, pd.MultiIndex)
                else volatilities.sort_index()
            )
        elif isinstance(volatilities, pd.Series) and isinstance(volatilities.index, pd.MultiIndex):
            self.volatilities = volatilities.sort_index().unstack(level=1).sort_index()
        else:
            self.volatilities = volatilities

        if isinstance(adv, pd.DataFrame):
            self.adv = (
                adv.iloc[:, 0].sort_index().unstack(level=1).sort_index()
                if isinstance(adv.index, pd.MultiIndex)
                else adv.sort_index()
            )
        elif isinstance(adv, pd.Series) and isinstance(adv.index, pd.MultiIndex):
            self.adv = adv.sort_index().unstack(level=1).sort_index()
        else:
            self.adv = adv
        self.impact_coeff = float(impact_coeff)
        self.permanent_impact_coeff = float(permanent_impact_coeff)
        self.exponent = float(exponent)
        self.default_volatility = float(default_volatility)
        self.default_adv = float(default_adv)
        self.min_adv = float(min_adv)
        self.max_participation = max_participation

        self._current_vol: Optional[Union[float, pd.Series]] = None
        self._current_adv: Optional[Union[float, pd.Series]] = None
        self._warned_default = False

    def update_market_state(
        self,
        volatilities: Optional[Union[float, pd.Series]] = None,
        adv: Optional[Union[float, pd.Series]] = None,
        date: Optional[pd.Timestamp] = None,
    ) -> None:
        if volatilities is not None:
            self._current_vol = volatilities
        elif date is not None and isinstance(self.volatilities, pd.DataFrame):
            prior = self.volatilities.loc[:date]
            self._current_vol = prior.iloc[-1] if not prior.empty else pd.Series(dtype=float)

        if adv is not None:
            self._current_adv = adv
        elif date is not None and isinstance(self.adv, pd.DataFrame):
            prior = self.adv.loc[:date]
            self._current_adv = prior.iloc[-1] if not prior.empty else pd.Series(dtype=float)

    @staticmethod
    def _resolve_values(
        assets: pd.Index,
        override: Optional[Union[float, pd.Series]],
        current_state: Optional[Union[float, pd.Series]],
        stored: Optional[Union[float, pd.Series, pd.DataFrame]],
        prices: Optional[pd.Series],
        date: Optional[pd.Timestamp],
    ) -> np.ndarray:
        """Market state aligned to `assets` as a float array, NaN where no finite value is available."""
        source = override if override is not None else current_state
        if source is None:
            if isinstance(stored, pd.DataFrame):
                lookup_date = date
                if lookup_date is None and prices is not None and isinstance(prices.name, pd.Timestamp):
                    lookup_date = prices.name
                if lookup_date is not None:
                    prior = stored.loc[:lookup_date]
                    source = prior.iloc[-1] if not prior.empty else None
                else:
                    source = None
            else:
                source = stored

        if source is None:
            return np.full(len(assets), np.nan, dtype=float)
        if np.isscalar(source):
            return np.full(len(assets), float(source) if np.isfinite(source) else np.nan, dtype=float)
        if isinstance(source, pd.Series):
            raw = values_on(source, assets)
            return np.where(np.isfinite(raw), raw, np.nan)
        raise TypeError(f"Unsupported market state type: {type(source)}")

    @staticmethod
    def _resolve_vector(
        assets: pd.Index,
        override: Optional[Union[float, pd.Series]],
        current_state: Optional[Union[float, pd.Series]],
        stored: Optional[Union[float, pd.Series, pd.DataFrame]],
        default_val: float,
        prices: Optional[pd.Series],
        date: Optional[pd.Timestamp],
    ) -> pd.Series:
        raw = SquareRootImpactModel._resolve_values(assets, override, current_state, stored, prices, date)
        return pd.Series(np.where(np.isnan(raw), default_val, raw), index=assets, dtype=float)

    def compute_cost(
        self,
        current_weights: pd.Series,
        target_weights: pd.Series,
        prices: pd.Series,
        portfolio_value: float,
        volatilities: Optional[Union[float, pd.Series]] = None,
        adv: Optional[Union[float, pd.Series]] = None,
        date: Optional[pd.Timestamp] = None,
    ) -> float:
        if portfolio_value <= 0.0:
            return 0.0

        index, old_w, new_w = aligned_weight_arrays(current_weights, target_weights)
        trade_notional = np.abs(new_w - old_w) * float(portfolio_value)
        traded = trade_notional > 0.0
        if not traded.any():
            return 0.0

        raw_vol = self._resolve_values(index, volatilities, self._current_vol, self.volatilities, prices, date)
        raw_adv = self._resolve_values(index, adv, self._current_adv, self.adv, prices, date)

        # Warn once when traded assets fall back to default volatility/ADV although data was supplied
        if not self._warned_default:
            msgs = []
            for label, raw, override, state, stored, dflt in (
                ("volatility", raw_vol, volatilities, self._current_vol, self.volatilities, self.default_volatility),
                ("ADV", raw_adv, adv, self._current_adv, self.adv, self.default_adv),
            ):
                if override is None and state is None and stored is None:
                    continue
                n_miss = int((np.isnan(raw) & traded).sum())
                if n_miss > 0:
                    msgs.append(f"{n_miss} traded asset(s) have no {label} data (default {dflt:g} used)")
            if msgs:
                self._warned_default = True
                warn("SquareRootImpactModel: " + "; ".join(msgs) + ". This warning is shown once.", RuntimeWarning)

        vol_vec = clip_values(np.where(np.isnan(raw_vol), self.default_volatility, raw_vol), lower=0.0)
        adv_vec = clip_values(np.where(np.isnan(raw_adv), self.default_adv, raw_adv), lower=self.min_adv)

        with np.errstate(all="ignore"):
            participation = trade_notional / adv_vec
            if self.max_participation is not None:
                exceeded = participation > self.max_participation
                if exceeded.any():
                    warn(f"SquareRootImpactModel: {int(exceeded.sum())} asset(s) exceeded max_participation={self.max_participation:.2%}; capping.")
                participation = clip_values(participation, upper=self.max_participation)

            temp_impact = self.impact_coeff * vol_vec * np.power(participation, self.exponent)
            # Almgren-Chriss (2001) linear permanent impact average execution shortfall = 0.5 * gamma * sigma * pi
            perm_impact = 0.5 * self.permanent_impact_coeff * vol_vec * participation
            return skipna_sum(trade_notional * (temp_impact + perm_impact))


class CompositeCostModel(CostModelBase):
    """Aggregates multiple CostModelBase instances additively."""

    def __init__(self, models: List[CostModelBase]):
        if not models:
            raise ValueError("CompositeCostModel requires at least one CostModelBase instance.")
        super().__init__(name="CompositeCostModel")
        self.models = list(models)

    def update_market_state(self, **kwargs) -> None:
        for model in self.models:
            if hasattr(model, "update_market_state"):
                sig = inspect.signature(model.update_market_state)
                has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                accepted = dict(kwargs) if has_var_kw else {k: v for k, v in kwargs.items() if k in sig.parameters}
                if accepted:
                    model.update_market_state(**accepted)

    def compute_cost(self, current_weights: pd.Series, target_weights: pd.Series, prices: pd.Series, portfolio_value: float) -> float:
        return float(sum(m.compute_cost(current_weights, target_weights, prices, portfolio_value) for m in self.models))
