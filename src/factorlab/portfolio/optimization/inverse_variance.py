"""
Fixed Inverse Variance Portfolio Optimizer for FactorLab:
    src/factorlab/portfolio/optimization/inverse_variance.py

Audit Passes 1-4 Fixes:
  - Fixed `self.name` metadata from `"InverseVolatility"` to `"InverseVariance"`.
  - Pass 4 Fix: Uses scale-relative zero-variance floor (`max(1e-16, 1e-12 * max_diag)`)
    so low-vol / intraday assets are never spuriously dropped as zero-variance.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from factorlab.portfolio.optimization.base import PortfolioOptimizerBase
from factorlab.risk.estimators.covariance import RiskMetrics


class InverseVariance(PortfolioOptimizerBase):
    """Inverse-variance risk-weighted portfolio optimizer."""

    def __init__(self, apply_signal: bool = True, **kwargs: Any):
        kwargs.setdefault("risk_estimator_params", {})
        super().__init__(**kwargs)
        self.name = "InverseVariance"
        self.description = "Portfolio optimizer using inverse variance weighting."
        self.apply_signal = bool(apply_signal)

    def _compute_estimators(self, returns: pd.DataFrame) -> Dict[str, Any]:
        returns = RiskMetrics._clean_complete_panel(returns)
        try:
            risk_func = getattr(RiskMetrics, self.risk_estimator)
        except AttributeError as exc:
            raise ValueError(f"RiskMetrics has no method named '{self.risk_estimator}'.") from exc
        cov_matrix = risk_func(returns, **self.risk_estimator_params)
        if not isinstance(cov_matrix, pd.DataFrame):
            cov_matrix = pd.DataFrame(cov_matrix, index=returns.columns, columns=returns.columns)
        return {"assets": returns.columns.tolist(), "cov_matrix": cov_matrix}

    def _compute_weights(
        self,
        estimators: Dict[str, Any],
        signals: Optional[pd.Series],
        current_weights: Optional[pd.Series],
    ) -> pd.Series:
        assets: List[str] = estimators["assets"]
        diag = np.diag(np.asarray(estimators["cov_matrix"], dtype=float))
        finite_pos = diag[np.isfinite(diag) & (diag > 0.0)]
        floor = (1e-12 * float(np.max(finite_pos))) if len(finite_pos) > 0 else 1e-30
        safe_diag = np.where(np.isfinite(diag) & (diag > floor), diag, np.nan)
        ivp = 1.0 / safe_diag
        total = float(np.nansum(ivp))

        if not np.isfinite(total) or total <= 0.0:
            ivp_series = pd.Series(1.0 / len(assets), index=assets, dtype=float)
        else:
            ivp_series = pd.Series(np.nan_to_num(ivp / total, nan=0.0), index=assets, dtype=float)

        if self.apply_signal and signals is not None:
            sig = signals.reindex(assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            target = sig * ivp_series
            return target if target.abs().sum() > 0.0 else pd.Series(0.0, index=assets, dtype=float)
        return ivp_series
