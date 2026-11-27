"""Auto-installed by apply_factorlab_upgrades.py from p0_factor_and_cost_patches.py."""

from abc import abstractmethod
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from factorlab.core.base_transform import BaseTransform


class PortfolioOptimizerBase(BaseTransform):
    """Fixed PortfolioOptimizerBase with safe normalization, NaN/inf guards, and vol targeting."""

    def __init__(
        self,
        window_size: int = 360,
        risk_estimator: str = "covariance",
        risk_estimator_params: Optional[Dict[str, Any]] = None,
        vol_target: Optional[float] = None,
        ann_factor: int = 365,
        leverage: float = 1.0,
        normalize_weights: bool = True,
    ):
        super().__init__(
            name="PortfolioOptimizer",
            description="Abstract base class for portfolio optimizers.",
        )
        self.window_size = window_size
        self.risk_estimator = risk_estimator
        self.risk_estimator_params = dict(risk_estimator_params) if risk_estimator_params is not None else {}
        self.vol_target = vol_target
        self.ann_factor = ann_factor
        self.leverage = leverage
        self.normalize_weights = bool(normalize_weights)
        self.estimators: Dict[str, Any] = {}

    @abstractmethod
    def _compute_estimators(self, returns: pd.DataFrame) -> Dict[str, Any]:
        pass

    @abstractmethod
    def _compute_weights(
        self,
        estimators: Dict[str, Any],
        signals: pd.Series,
        current_weights: pd.Series,
    ) -> pd.Series:
        pass

    def _compute_portfolio_volatility(self, target_weights: pd.Series) -> float:
        cov_raw = self.estimators.get("cov_matrix", self.estimators.get("covariance_matrix"))
        if cov_raw is None:
            raise RuntimeError(
                f"{self.name}: Cannot perform volatility targeting without 'cov_matrix' in self.estimators."
            )

        if isinstance(cov_raw, pd.DataFrame):
            cov_aligned = cov_raw.loc[target_weights.index, target_weights.index].to_numpy(dtype=float)
        else:
            assets = self.estimators.get("assets")
            if assets is not None:
                cov_aligned = pd.DataFrame(cov_raw, index=assets, columns=assets).loc[
                    target_weights.index, target_weights.index
                ].to_numpy(dtype=float)
            else:
                cov_aligned = np.asarray(cov_raw, dtype=float)

        w = target_weights.to_numpy(dtype=float)
        daily_var = max(float(w.T @ cov_aligned @ w), 0.0)
        return float(np.sqrt(daily_var * self.ann_factor))

    def fit(self, returns: pd.DataFrame, **kwargs) -> "PortfolioOptimizerBase":
        if returns.empty:
            raise ValueError(f"{self.name}: Input returns for fit cannot be empty.")
        self.estimators = self._compute_estimators(returns)
        self._is_fitted = True
        return self

    def transform(self, signals: pd.Series, current_weights: pd.Series) -> pd.Series:
        if not self._is_fitted:
            raise RuntimeError(f"{self.name} must be fitted before transformation.")

        raw_weights = self._compute_weights(self.estimators, signals, current_weights)
        target_weights = raw_weights.astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        gross = float(target_weights.abs().sum())
        if gross <= 1e-12:
            return pd.Series(0.0, index=target_weights.index, dtype=float)

        target_budget = float(getattr(self, "budget", 1.0))
        if self.vol_target is not None:
            current_vol = self._compute_portfolio_volatility(target_weights)
            if current_vol > 1e-6:
                return target_weights * (self.vol_target / current_vol)
            if self.normalize_weights:
                target_weights = (target_weights / gross) * target_budget
            return target_weights * self.leverage if self.leverage != 1.0 else target_weights
        if self.normalize_weights:
            target_weights = (target_weights / gross) * target_budget

        return target_weights * self.leverage if self.leverage != 1.0 else target_weights

