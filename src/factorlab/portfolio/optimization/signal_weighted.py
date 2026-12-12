import pandas as pd
import numpy as np
from typing import Dict, Any

from factorlab.portfolio.optimization.base import PortfolioOptimizerBase
from factorlab.risk.estimators.covariance import RiskMetrics


class SignalWeighted(PortfolioOptimizerBase):
    """
    Implements a signal-weighted portfolio optimizer where weights are directly
    proportional to the trading signal (S_t).

    The final target weights W*_t are calculated as:
    W*_t = S_t / sum(|S_t|)
    """

    def __init__(self, window_size: int = 360, **kwargs):
        super().__init__(window_size=window_size, **kwargs)

        self.name = "SignalWeighted"
        self.description = "Portfolio optimizer using signal-weighted allocation."

    def _compute_estimators(self, returns: pd.DataFrame) -> Dict[str, Any]:
        """
        Gathers necessary information (asset names, optional cov_matrix for vol_target) for weight calculation.
        """
        if self.vol_target is None:
            # Only the asset names are needed: every column with at least one finite return
            values = returns.to_numpy(dtype=float, na_value=np.nan)
            return {
                'assets': returns.columns[np.isfinite(values).any(axis=0)].tolist(),
                'cov_matrix': None,
            }

        clean_ret = returns.astype(float).replace([np.inf, -np.inf], np.nan).dropna(axis=1, how='all')
        assets = clean_ret.columns.tolist()
        cov_matrix = None

        if self.vol_target is not None:
            valid_cols = clean_ret.columns[clean_ret.notna().sum(axis=0) >= 2]
            if len(valid_cols) < 1:
                raise ValueError("SignalWeighted(vol_target=...) requires at least 1 asset with >= 2 finite observations.")
            clean_ret = clean_ret[valid_cols]
            try:
                risk_func = getattr(RiskMetrics, self.risk_estimator)
            except AttributeError:
                raise ValueError(
                    f"RiskMetrics has no method named '{self.risk_estimator}'. "
                    "Check available estimators."
                )
            cov_matrix = risk_func(clean_ret, **self.risk_estimator_params)
            if isinstance(cov_matrix, pd.DataFrame):
                assets = cov_matrix.columns.tolist()

        return {
            'assets': assets,
            'cov_matrix': cov_matrix,
        }

    def _compute_weights(self,
                         estimators: Dict[str, Any],
                         signals: pd.Series = None,
                         current_weights: pd.Series = None
                         ) -> pd.Series:
        """
        Computes the signal-weighted portfolio weights restricted to fitted universe assets.
        """
        assets = estimators['assets']
        if not assets:
            raise ValueError("Asset list not found in estimators.")
        if signals is None:
            return pd.Series(1.0 / len(assets), index=assets, dtype=float)

        sig = self._signals_on(signals, assets)
        denom = float(sig.abs().sum())
        if denom <= 1e-15:
            return pd.Series(0.0, index=assets, dtype=float)
        return sig / denom
