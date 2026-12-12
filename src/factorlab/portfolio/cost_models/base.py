import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Optional, Tuple


def skipna_sum(values: np.ndarray) -> float:
    """Sum that skips NaN exactly like `pd.Series.sum()` (same summation order when nothing is missing)."""
    total = float(values.sum())
    if total != total:
        total = float(np.where(np.isnan(values), 0.0, values).sum())
    return total


def aligned_weight_arrays(
    current_weights: pd.Series, target_weights: pd.Series, drop_inf: bool = True
) -> Tuple[pd.Index, np.ndarray, np.ndarray]:
    """
    Aligns current and target weights on the union of their assets and returns `(index, old, new)`
    as float arrays with missing weights set to 0 (and +/-inf too when `drop_inf`).

    Weights that already share an index, which is what `BacktestEngine` passes on every rebalance,
    skip the pandas alignment; anything else goes through `pd.concat` as before.
    """
    if (
        isinstance(current_weights, pd.Series)
        and isinstance(target_weights, pd.Series)
        and current_weights.index.equals(target_weights.index)
    ):
        index = current_weights.index
        old = current_weights.to_numpy(dtype=float, na_value=np.nan)
        new = target_weights.to_numpy(dtype=float, na_value=np.nan)
    else:
        aligned = pd.concat([current_weights, target_weights], axis=1)
        index = aligned.index
        old = aligned.iloc[:, 0].to_numpy(dtype=float, na_value=np.nan)
        new = aligned.iloc[:, 1].to_numpy(dtype=float, na_value=np.nan)
    if drop_inf:
        return index, np.where(np.isfinite(old), old, 0.0), np.where(np.isfinite(new), new, 0.0)
    return index, np.where(np.isnan(old), 0.0, old), np.where(np.isnan(new), 0.0, new)


def values_on(series: pd.Series, index: pd.Index) -> np.ndarray:
    """Float values of `series` reindexed to `index` (missing labels become NaN); no reindex when already aligned."""
    if not series.index.equals(index):
        series = series.reindex(index)
    return series.to_numpy(dtype=float, na_value=np.nan)


def clip_values(values: np.ndarray, lower: Optional[float] = None, upper: Optional[float] = None) -> np.ndarray:
    """Scalar clip with the semantics of `pd.Series.clip`: NaN is kept and both bounds test the unclipped value."""
    missing = np.isnan(values)
    out = values
    if lower is not None:
        out = np.where(missing | (values >= lower), out, lower)
    if upper is not None:
        out = np.where(missing | (values <= upper), out, upper)
    return out


class CostModelBase(ABC):
    """
    Abstract Base Class for calculating transaction costs (slippage, commission, etc.).

    This class defines the interface for all transaction cost models used in the
    backtesting backtesting. It does not inherit from BaseTransform as cost calculation
    is a concurrent, stateless utility function applied at the point of trade execution.
    """

    def __init__(self, name: str = "CostModelBase"):
        self.name = name

    @abstractmethod
    def compute_cost(self,
                     current_weights: pd.Series,
                     target_weights: pd.Series,
                     prices: pd.Series,
                     portfolio_value: float) -> float:
        """
        Calculates the fractional transaction cost based on turnover between
        the old and new portfolio weights.

        Parameters
        ----------
        current_weights : pd.Series
            Weights held at the end of the previous period.
        target_weights : pd.Series
            Target weights determined by the optimizer for the current period.
        prices : pd.Series
            The prices (or closing prices) used for execution (needed for
            slippage or price-dependent cost models).
        portfolio_value : float
            The total dollar value of the portfolio at the time of trade decision.

        Returns
        -------
        float
            The total absolute dollar cost of the transaction, computed as the total fractional cost incurred
            (e.g., 0.001 for 0.1% cost) multiplied by the portfolio value.
        """
        raise NotImplementedError
