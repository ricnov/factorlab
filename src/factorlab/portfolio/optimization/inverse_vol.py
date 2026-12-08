import pandas as pd
import numpy as np
from typing import Dict, Any

from factorlab.portfolio.optimization.base import PortfolioOptimizerBase
from factorlab.risk.estimators.covariance import RiskMetrics


class InverseVolatility(PortfolioOptimizerBase):
    """
    Implements a risk-scaled portfolio optimizer where weights are inversely
    proportional to volatility, and then scaled by the trading signal (S_t).

    The final target weights W*_t are calculated as:
    W*_t = S_t * ( (1 / sigma_t) / sum(1 / sigma_t) )
    The base class handles the final normalization to the specified leverage.
    """

    def __init__(self, window_size: int = 360, **kwargs):
        super().__init__(window_size=window_size, **kwargs)

        self.name = "InverseVolatility"
        self.description = "Portfolio optimizer using inverse volatility weighting."

    def _compute_estimators(self, returns: pd.DataFrame) -> Dict[str, Any]:
        """
        Estimates the annualized volatility (sigma) for each asset from the
        historical returns provided by the Backtester.
        """
        clean_ret = returns.astype(float).replace([np.inf, -np.inf], np.nan).dropna(axis=1, how='all')
        valid_cols = clean_ret.columns[clean_ret.notna().sum(axis=0) >= 2]
        if len(valid_cols) < 1:
            raise ValueError("InverseVolatility requires at least 1 asset with >= 2 finite return observations.")
        clean_ret = clean_ret[valid_cols]

        # risk estimator function
        try:
            risk_func = getattr(RiskMetrics, self.risk_estimator)
        except AttributeError:
            raise ValueError(
                f"RiskMetrics has no method named '{self.risk_estimator}'. "
                "Check available estimators."
            )

        # Execute the chosen risk estimator function
        cov_matrix = risk_func(clean_ret, **self.risk_estimator_params)
        assets = cov_matrix.columns.tolist() if isinstance(cov_matrix, pd.DataFrame) else clean_ret.columns.tolist()

        return {
            'assets': assets,
            'cov_matrix': cov_matrix
        }

    def _compute_weights(self,
                         estimators: Dict[str, Any],
                         signals: pd.Series = None,
                         current_weights: pd.Series = None
                         ) -> pd.Series:
        """
        Computes the directional target weights based on the signal and
        inverse volatility risk parity.
        """
        assets = estimators['assets']
        cov_matrix = estimators['cov_matrix']
        if isinstance(cov_matrix, pd.DataFrame):
            diag = np.diag(cov_matrix.reindex(index=assets, columns=assets).to_numpy(dtype=float))
        else:
            diag = np.diag(np.asarray(cov_matrix, dtype=float))

        sqrt_diag = np.sqrt(np.maximum(diag, 0.0))
        sqrt_diag = np.where(sqrt_diag <= 1e-15, np.nan, sqrt_diag)
        ivp = 1.0 / sqrt_diag
        tot_ivp = float(np.nansum(ivp))
        if not np.isfinite(tot_ivp) or tot_ivp <= 1e-15:
            ivp_s = pd.Series(1.0 / len(assets), index=assets, dtype=float)
        else:
            ivp_s = pd.Series(np.nan_to_num(ivp / tot_ivp, nan=0.0), index=assets, dtype=float)

        if signals is None:
            return ivp_s

        sig = signals.reindex(assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return sig * ivp_s
