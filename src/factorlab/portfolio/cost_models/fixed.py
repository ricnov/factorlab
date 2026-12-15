import numpy as np
import pandas as pd
from factorlab.portfolio.cost_models.base import CostModelBase, aligned_weight_arrays, skipna_sum, values_on


class FixedCommissionModel(CostModelBase):
    """
    Calculates cost based on a fixed commission or transaction rate applied to total turnover.
    """

    def __init__(self, rate: float = 0.001):
        """
        Parameters
        ----------
        rate : float, default 0.001
            The fixed percentage cost applied to every dollar of absolute turnover (0.1%).
        """
        super().__init__()
        self.name = "FixedCommissionModel"
        self.rate = rate

    def compute_cost(self,
                     current_weights: pd.Series,
                     target_weights: pd.Series,
                     prices: pd.Series,
                     portfolio_value: float) -> float:
        """
        Calculates the absolute dollar cost of rebalancing from current_weights to target_weights.

        Parameters
        ----------
        current_weights: pd.Series
            Weights before rebalancing (W_t-1).
        target_weights: pd.Series
            Weights after optimization (W_t).
        prices: pd.Series
            The prices (or closing prices) used for execution (not used in this model).
        portfolio_value: float
            The total dollar value of the portfolio at the time of trade decision.

        Returns
        -------
        float
            The total absolute dollar cost of the transaction.
        """

        # 1. Align weights (union of all assets present in either series)
        _, old_w, new_w = aligned_weight_arrays(current_weights, target_weights, drop_inf=False)

        # 2. Turnover is the absolute change in weights (buys and sells)
        # Turnover is dimensionless (a fraction of the portfolio)
        with np.errstate(all="ignore"):
            turnover_fraction = np.float64(skipna_sum(np.abs(new_w - old_w)))

        # 3. Cost as a fraction of portfolio value
        fractional_cost = turnover_fraction * self.rate

        # 4. Convert fraction to absolute dollar cost (Crucial Step)
        dollar_cost = fractional_cost * portfolio_value

        return dollar_cost


class PerTradeCommissionModel(CostModelBase):
    """
    Broker-style commission charged per order, which dominates costs for small accounts:

        fee_i = clip(max(rate * notional_i, per_share * shares_i), min_fee, max_fee_rate * notional_i)

    for every asset actually traded. With `min_fee=1.0`, a $5,000 account rebalancing 20 names pays
    about $20 (40 bp) per rebalance, which a proportional-rate model would report as almost nothing.
    """

    def __init__(
        self,
        min_fee: float = 1.0,
        rate: float = 0.0,
        per_share: float = 0.0,
        max_fee_rate: float = None,
        min_trade_notional: float = 1e-8,
    ):
        if min(min_fee, rate, per_share) < 0.0:
            raise ValueError("min_fee, rate and per_share must be >= 0.")
        if max_fee_rate is not None and max_fee_rate <= 0.0:
            raise ValueError("max_fee_rate must be > 0 when specified.")
        super().__init__(name="PerTradeCommissionModel")
        self.min_fee = float(min_fee)
        self.rate = float(rate)
        self.per_share = float(per_share)
        self.max_fee_rate = None if max_fee_rate is None else float(max_fee_rate)
        self.min_trade_notional = float(min_trade_notional)

    def compute_cost(self, current_weights: pd.Series, target_weights: pd.Series, prices: pd.Series, portfolio_value: float) -> float:
        if portfolio_value <= 0.0:
            return 0.0
        index, old_w, new_w = aligned_weight_arrays(current_weights, target_weights)
        notional = np.abs(new_w - old_w) * float(portfolio_value)
        traded = notional > self.min_trade_notional
        if not traded.any():
            return 0.0
        fee = self.rate * notional
        if self.per_share > 0.0 and isinstance(prices, pd.Series):
            px = values_on(prices, index)
            with np.errstate(all="ignore"):
                shares = notional / np.where(px > 0.0, px, np.nan)
            shares = np.where(np.isnan(shares), 0.0, shares)
            fee = np.maximum(fee, self.per_share * shares)
        fee = np.maximum(fee, self.min_fee)
        if self.max_fee_rate is not None:
            fee = np.minimum(fee, self.max_fee_rate * notional)
        return skipna_sum(fee[traded])


class TransactionTaxModel(CostModelBase):
    """
    Tax on share purchases, charged per asset (a financial transaction tax or stamp duty).

    France, Italy and Spain tax the purchase of shares of their large listed companies, and the UK
    charges stamp duty on purchases. Sales are not taxed. The tax depends on where the company is
    registered, so in one portfolio some names carry it and others do not.

    The cost of a rebalance is the sum over assets of ``rate * max(target weight - current weight, 0)``
    times the portfolio value: every increase of a holding is a purchase, and so is buying back a
    short position. The tax laws charge the net purchase of the day, which is what a daily bar sees.

    Parameters
    ----------
    rates : mapping or pd.Series
        Asset -> tax rate on purchases (0.004 is 0.4%). Assets that are not listed pay ``default_rate``.
    default_rate : float, default 0.0
        Rate of every asset missing from ``rates``.
    """

    def __init__(self, rates=None, default_rate: float = 0.0, tax_short_covers: bool = True):
        super().__init__()
        self.name = "TransactionTaxModel"
        self.rates = pd.Series(dict(rates) if rates is not None else {}, dtype=float)
        self.default_rate = float(default_rate)
        self.tax_short_covers = bool(tax_short_covers)
        if (self.rates < 0.0).any() or self.default_rate < 0.0:
            raise ValueError("Tax rates must be >= 0.")

    def compute_cost(self, current_weights: pd.Series, target_weights: pd.Series, prices: pd.Series, portfolio_value: float) -> float:
        if portfolio_value <= 0.0:
            return 0.0
        index, old_w, new_w = aligned_weight_arrays(current_weights, target_weights, drop_inf=True)
        if len(index) == 0:
            return 0.0
        rate = values_on(self.rates, index) if len(self.rates) else np.full(len(index), np.nan)
        rate = np.where(np.isnan(rate), self.default_rate, rate)
        with np.errstate(all="ignore"):
            if self.tax_short_covers:
                bought = np.clip(new_w - old_w, 0.0, None)
            else:
                bought = np.clip(np.maximum(new_w, 0.0) - np.maximum(old_w, 0.0), 0.0, None)
            fraction = skipna_sum(bought * rate)
        return float(fraction * portfolio_value)
