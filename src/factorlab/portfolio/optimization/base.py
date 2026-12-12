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
        max_leverage: Optional[float] = None,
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
        if max_leverage is not None and float(max_leverage) <= 0.0:
            raise ValueError("max_leverage must be > 0 when specified.")
        # Cap on gross exposure after volatility targeting (None = uncapped, the original behaviour)
        self.max_leverage = None if max_leverage is None else float(max_leverage)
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
            cov_aligned = cov_raw.reindex(
                index=target_weights.index, columns=target_weights.index, fill_value=0.0
            ).to_numpy(dtype=float)
        else:
            assets = self.estimators.get("assets")
            if assets is not None:
                cov_aligned = (
                    pd.DataFrame(cov_raw, index=assets, columns=assets)
                    .reindex(index=target_weights.index, columns=target_weights.index, fill_value=0.0)
                    .to_numpy(dtype=float)
                )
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

    @staticmethod
    def _project_capped_simplex(w: np.ndarray, target_sum: float, lb: float, ub: float) -> np.ndarray:
        """Exact Euclidean projection onto {x : sum(x) == target_sum, lb <= x_i <= ub} via bisection."""
        n = len(w)
        if n == 0:
            return w
        if lb * n >= target_sum - 1e-12:
            return np.full(n, target_sum / n, dtype=float)
        if ub * n <= target_sum + 1e-12:
            return np.full(n, target_sum / n, dtype=float)
        lo = lb - float(np.max(w))
        hi = ub - float(np.min(w))
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            if float(np.sum(np.clip(w + mid, lb, ub))) < target_sum:
                lo = mid
            else:
                hi = mid
        return np.clip(w + 0.5 * (lo + hi), lb, ub)

    def _enforce_box_bounds_if_needed(self, weights: pd.Series, target_budget: float) -> pd.Series:
        if self.vol_target is not None or getattr(self, "dollar_neutral", False):
            return weights
        raw_lb = getattr(self, "min_weight", None)
        raw_ub = getattr(self, "max_weight", None)
        if raw_lb is None or raw_ub is None or len(weights) == 0:
            return weights
        w_np = weights.to_numpy(dtype=float)
        # Apply capped-simplex projection on long-only bounded portfolios whose sum equals target_budget * leverage
        if float(raw_lb) >= 0.0 and np.all(w_np >= -1e-12):
            total_b = float(target_budget) * float(self.leverage)
            if np.isclose(float(np.sum(w_np)), total_b, rtol=1e-4, atol=1e-5):
                n = len(w_np)
                lb = min(float(raw_lb) * float(self.leverage), total_b / n)
                ub = max(float(raw_ub) * float(self.leverage), total_b / n)
                if np.any(w_np < lb - 1e-9) or np.any(w_np > ub + 1e-9):
                    proj = self._project_capped_simplex(np.maximum(w_np, 0.0), total_b, lb, ub)
                    return pd.Series(proj, index=weights.index, dtype=float)
        return weights

    def _refresh_post_transform_diagnostics(self, final_weights: pd.Series) -> None:
        w_np = final_weights.to_numpy(dtype=float)
        cov_raw = self.estimators.get("cov_matrix", self.estimators.get("covariance_matrix"))
        if cov_raw is not None and (hasattr(self, "risk_contributions_") or hasattr(self, "diversification_ratio_")):
            if isinstance(cov_raw, pd.DataFrame):
                cov_np = cov_raw.reindex(
                    index=final_weights.index, columns=final_weights.index, fill_value=0.0
                ).to_numpy(dtype=float)
            else:
                cov_np = np.asarray(cov_raw, dtype=float)
            if cov_np.shape == (len(w_np), len(w_np)):
                sw = cov_np @ w_np
                p_var = float(w_np @ sw)
                if hasattr(self, "risk_contributions_") and getattr(self, "risk_contributions_", None) is not None:
                    if p_var > 1e-30:
                        self.risk_contributions_ = pd.Series(
                            (w_np * sw) / p_var, index=final_weights.index, dtype=float
                        )
                if hasattr(self, "diversification_ratio_") and getattr(self, "diversification_ratio_", None) is not None:
                    p_vol = float(np.sqrt(max(p_var, 0.0)))
                    if p_vol > 1e-15:
                        sigma = np.sqrt(np.maximum(np.diag(cov_np), 0.0))
                        self.diversification_ratio_ = float((w_np @ sigma) / p_vol)

        ret_df = self.estimators.get("returns")
        conf = getattr(self, "confidence_level", None)
        if (
            isinstance(ret_df, pd.DataFrame)
            and conf is not None
            and (getattr(self, "cvar_", None) is not None or getattr(self, "var_", None) is not None)
        ):
            ret_mat = ret_df.reindex(columns=final_weights.index, fill_value=0.0).to_numpy(dtype=float)
            n_v = ret_mat.shape[0]
            if n_v > 0:
                losses = -(ret_mat @ w_np)
                k_tail = (1.0 - float(conf)) * n_v
                s_desc = np.sort(losses)[::-1]
                m_int = int(np.floor(k_tail))
                rem = k_tail - m_int
                if getattr(self, "var_", None) is not None:
                    self.var_ = float(s_desc[min(m_int, n_v - 1)])
                if getattr(self, "cvar_", None) is not None:
                    tot = float(np.sum(s_desc[:m_int])) + (
                        rem * float(s_desc[m_int]) if (m_int < n_v and rem > 0.0) else 0.0
                    )
                    self.cvar_ = float(tot / max(k_tail, 1e-12))

    @staticmethod
    def _finite_or_zero(weights: pd.Series) -> pd.Series:
        """Float copy of `weights` with NaN and +/-inf set to 0, i.e. astype(float) -> replace(inf) -> fillna(0) in one pass."""
        values = weights.to_numpy(dtype=float, na_value=np.nan)
        return pd.Series(np.where(np.isfinite(values), values, 0.0), index=weights.index, name=weights.name)

    @classmethod
    def _signals_on(cls, signals: pd.Series, assets) -> pd.Series:
        """Signals aligned to `assets` as floats with NaN and +/-inf set to 0 (no reindex when already aligned)."""
        if signals.index.tolist() != list(assets):
            signals = signals.reindex(assets)
        return cls._finite_or_zero(signals)

    def transform(
        self,
        signals: Optional[pd.Series] = None,
        current_weights: Optional[pd.Series] = None,
    ) -> pd.Series:
        if not self._is_fitted:
            raise RuntimeError(f"{self.name} must be fitted before transformation.")

        raw_weights = self._compute_weights(self.estimators, signals, current_weights)
        if isinstance(raw_weights, pd.Series):
            target_weights = self._finite_or_zero(raw_weights)
        else:
            target_weights = raw_weights.astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        gross = float(target_weights.abs().sum())
        if gross <= 1e-12:
            zero_w = pd.Series(0.0, index=target_weights.index, dtype=float)
            self._refresh_post_transform_diagnostics(zero_w)
            return zero_w

        target_budget = float(getattr(self, "budget", 1.0))
        # Preserve net-budget equality (sum(w) == budget) on GMV / constrained risk portfolios with short hedge legs
        preserve_net_hedge = (
            not getattr(self, "dollar_neutral", False)
            and float(getattr(self, "min_weight", 0.0)) < 0.0
            and bool((target_weights < -1e-12).any())
            and np.isclose(float(target_weights.sum()), target_budget, atol=1e-5)
        )

        if self.vol_target is not None:
            current_vol = self._compute_portfolio_volatility(target_weights)
            if current_vol > 1e-6:
                scale = (self.vol_target / current_vol) * self.leverage
                final_weights = target_weights * scale
                if self.max_leverage is not None:
                    gross_scaled = float(final_weights.abs().sum())
                    if gross_scaled > self.max_leverage:
                        final_weights = final_weights * (self.max_leverage / gross_scaled)
                self._refresh_post_transform_diagnostics(final_weights)
                return final_weights
            norm_mult = (target_budget / gross) if (self.normalize_weights and not preserve_net_hedge) else 1.0
            total_scale = norm_mult * self.leverage
            final_weights = target_weights * total_scale if total_scale != 1.0 else target_weights
            self._refresh_post_transform_diagnostics(final_weights)
            return final_weights

        norm_mult = (target_budget / gross) if (self.normalize_weights and not preserve_net_hedge) else 1.0
        total_scale = norm_mult * self.leverage
        final_weights = target_weights * total_scale if total_scale != 1.0 else target_weights
        final_weights = self._enforce_box_bounds_if_needed(final_weights, target_budget)
        self._refresh_post_transform_diagnostics(final_weights)
        return final_weights

