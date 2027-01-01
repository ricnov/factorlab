"""
Gârleanu & Pedersen (2013) Multi-Period Dynamic Aim-Portfolio Optimizer:
    src/factorlab/portfolio/optimization/garleanu_pedersen.py

Reference:
    Gârleanu, N., & Pedersen, L. H. (2013).
    "Dynamic Trading with Predictable Returns and Transaction Costs."
    Journal of Finance, 68(6), 2309-2340.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union
from warnings import catch_warnings, simplefilter

import numpy as np
import pandas as pd

from factorlab.portfolio.optimization.constrained_mvo import ConstrainedMeanVarianceOptimizer

__all__ = ["GarleanuPedersenOptimizer"]


_NO_NAMES = (
    "GarleanuPedersenOptimizer does not take {}: it trades part of the way to its aim, and a mixture of two "
    "portfolios holds the names of both. Use ConstrainedMeanVarianceOptimizer with trading costs."
)


def _mean_over(phi: float, bars: float) -> float:
    """Average over the next ``bars`` bars of an expected return that starts at 1 and loses the share ``phi`` per bar."""
    if bars == 1.0 or phi <= 0.0:
        return 1.0
    return float((1.0 - (1.0 - phi) ** bars) / (bars * phi))


class GarleanuPedersenOptimizer(ConstrainedMeanVarianceOptimizer):
    """
    Gârleanu & Pedersen (2013, *Journal of Finance*) Multi-Period Dynamic Optimal Trading Policy
    under Predictable Mean-Reverting Returns, Multi-Factor Risk Models, and Transaction Costs.

    Solves the infinite-horizon dynamic Bellman problem with per-period objective:
        ``E_0 [ sum_{t=0}^inf rho^t ( w_t' mu_t - gamma * x_t' Sigma x_t - kappa * (w_t - w_{t-1})' Sigma (w_t - w_{t-1}) ) ]``
    and AR(1) alpha decay ``E_t[mu_{k,t+1}] = (1 - phi_k) * mu_{k,t}`` (``phi_k in [0, 1]``).

    Closed-Form Optimal Policy (Gârleanu & Pedersen 2013, Propositions 1 & 2):
      1. **Optimal Partial Trade Rate ``a in (0, 1]``** solving the exact scalar Riccati equation
         ``rho * kappa * a^2 + (gamma + kappa * (1 - rho)) * a - gamma = 0``:
             ``a = 2 * gamma / (b + sqrt(b^2 + 4 * rho * kappa * gamma))``
         where ``b = gamma + kappa * (1 - rho)`` (and ``a = 1.0`` when ``kappa == 0``).
      2. **Aim Portfolio ``w_t^{aim}`` ("Aim in front of the moving target")**: scales each predictor's
         expected return by its persistence multiplier
             ``m(phi_k) = 1 / (1 + phi_k * (rho * kappa * a / gamma)) in (0, 1]``
         (weighting persistent slow-decaying factors more heavily than fast-decaying high-turnover signals)
         and solves the constrained Markowitz Aim Portfolio over the convex feasible set (supporting
         ``FactorRiskModel``, ``benchmark``, ``tracking_error``, ``groups`` / ``group_bounds``,
         ``factor_bounds``, and asymmetric ``buy_cost`` / ``sell_cost`` FTT schedules).
      3. **Partial Adjustment ("Trade partially toward the aim")**:
             ``w_t = (1 - a) * w_{t-1}^{feasible} + a * w_t^{aim}``.

    Trading less often than every bar (``bars_per_step``):
        ``alpha_decay``, ``sleeve_decays`` and ``discount_factor`` are per bar. A portfolio that is rebuilt every
        ``n`` bars earns ``n`` bars of alpha and risk for one trade, so its problem is the one above with the discount
        ``rho^n``, the cost ``kappa / n``, the decay ``1 - (1 - phi)^n`` and, for each sleeve, the average alpha over the
        ``n`` bars in place of today's. With the values per bar and a trade every 21 bars the policy closes half the gap
        where nine tenths are right, and gives fast signals the weight of slow ones: for three independent sleeves with
        decays 0.35, 0.12 and 0.04, risk aversion 2.5 and cost aversion 6, the information ratio after costs is 0.62
        instead of 0.74.
        ``signal_horizon`` says what the signals are: None for the expected return of the next bar, ``h`` for the average
        expected return per bar over the next ``h`` bars (a 21-day forecast divided by 21).
    """

    def __init__(
        self,
        risk_aversion: float = 2.5,
        tcost_aversion: float = 5.0,
        alpha_decay: float = 0.10,
        discount_factor: float = 0.99,
        ic: Optional[float] = 0.05,
        sleeve_decays: Optional[Dict[str, float]] = None,
        decay_matrix: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        asset_tcost_scale: Optional[Union[pd.Series, Dict[str, float]]] = None,
        impact_matrix: Optional[Union[np.ndarray, pd.Series, pd.DataFrame, Dict[str, float]]] = None,
        max_weight: float = 1.0,
        min_weight: float = 0.0,
        budget: float = 1.0,
        dollar_neutral: bool = False,
        fully_invested: bool = True,
        risk_estimator: str = "ledoit_wolf",
        solver: Optional[str] = None,
        bars_per_step: float = 1.0,
        signal_horizon: Optional[float] = None,
        target_vol_mode: str = "gamma",
        **kwargs: Any,
    ):
        if float(tcost_aversion) < 0.0 or not np.isfinite(float(tcost_aversion)):
            raise ValueError(f"tcost_aversion must be finite and >= 0.0, got {tcost_aversion}.")
        if not (0.0 <= float(alpha_decay) <= 1.0):
            raise ValueError(f"alpha_decay must lie in [0.0, 1.0], got {alpha_decay}.")
        if not (0.0 < float(discount_factor) <= 1.0):
            raise ValueError(f"discount_factor must lie in (0.0, 1.0], got {discount_factor}.")
        v_mode_clean = str(target_vol_mode).strip().lower()
        if v_mode_clean not in {"gamma", "alpha_scale"}:
            raise ValueError(f"target_vol_mode must be 'gamma' or 'alpha_scale', got {target_vol_mode!r}.")
        if sleeve_decays is not None:
            for k_name, phi_k in sleeve_decays.items():
                if not (0.0 <= float(phi_k) <= 1.0):
                    raise ValueError(f"sleeve_decays[{k_name!r}] must lie in [0.0, 1.0], got {phi_k}.")
        if decay_matrix is not None:
            dm_arr = np.asarray(decay_matrix, dtype=float)
            if dm_arr.ndim != 2 or dm_arr.shape[0] != dm_arr.shape[1] or dm_arr.shape[0] == 0:
                raise ValueError("decay_matrix must be a non-empty square 2-D matrix.")
            if not np.all(np.isfinite(dm_arr)):
                raise ValueError("decay_matrix must contain finite values.")
        if asset_tcost_scale is not None:
            scale_s = pd.Series(asset_tcost_scale, dtype=float)
            if (scale_s <= 0.0).any() or not np.all(np.isfinite(scale_s.to_numpy(dtype=float))):
                raise ValueError("asset_tcost_scale values must be strictly positive and finite.")

        parsed_impact: Optional[Union[np.ndarray, pd.Series, pd.DataFrame]] = None
        if impact_matrix is not None:
            if isinstance(impact_matrix, dict):
                parsed_impact = pd.Series(impact_matrix, dtype=float)
            elif isinstance(impact_matrix, (pd.Series, pd.DataFrame)):
                parsed_impact = impact_matrix.copy()
            else:
                parsed_impact = np.asarray(impact_matrix, dtype=float).copy()
            imp_arr = np.asarray(parsed_impact, dtype=float)
            if imp_arr.ndim == 1:
                if imp_arr.size == 0 or np.any(~np.isfinite(imp_arr)) or np.any(imp_arr <= 0.0):
                    raise ValueError("1-D impact_matrix must contain strictly positive finite entries.")
            elif imp_arr.ndim == 2:
                if imp_arr.shape[0] != imp_arr.shape[1] or imp_arr.shape[0] == 0 or not np.all(np.isfinite(imp_arr)):
                    raise ValueError("2-D impact_matrix must be a non-empty finite square SPD matrix.")
                sym_imp = 0.5 * (imp_arr + imp_arr.T)
                if float(np.min(np.linalg.eigvalsh(sym_imp))) <= 0.0:
                    raise ValueError("2-D impact_matrix must be strictly positive definite.")
            else:
                raise ValueError("impact_matrix must be 1-D diagonal or 2-D square SPD.")

        if not (float(bars_per_step) >= 1.0 and np.isfinite(float(bars_per_step))):
            raise ValueError(f"bars_per_step must be finite and >= 1, got {bars_per_step}.")
        if signal_horizon is not None and not (float(signal_horizon) >= 1.0 and np.isfinite(float(signal_horizon))):
            raise ValueError(f"signal_horizon must be finite and >= 1 (or None), got {signal_horizon}.")

        for name in ("max_names", "min_position"):
            if kwargs.get(name) is not None:
                raise ValueError(_NO_NAMES.format(name))
        # Aim portfolio friction enters dynamically via Riccati trade rate `a` (plus any asymmetric FTT buy/sell costs)
        kwargs.setdefault("turnover_penalty", 0.0)
        super().__init__(
            risk_aversion=risk_aversion,
            max_weight=max_weight,
            min_weight=min_weight,
            budget=budget,
            dollar_neutral=dollar_neutral,
            fully_invested=fully_invested,
            risk_estimator=risk_estimator,
            solver=solver,
            ic=ic,
            **kwargs,
        )
        if parsed_impact is not None and float(getattr(self, "eigen_exponent", 1.0)) < 1.0 - 1e-12:
            from warnings import warn

            warn(
                "GarleanuPedersenOptimizer: stacking eigen_exponent < 1.0 (static ARP shrinkage) on top of a "
                "non-proportional impact_matrix triggers the Double-Regularization Trap (inverting low-eigenvalue "
                "relative-value holdings toward lambda^(+1/2)). Prefer eigen_exponent=1.0 when impact_matrix is set.",
                RuntimeWarning,
            )

        self.name = "GarleanuPedersenOptimizer"
        self.description = (
            "Garleanu & Pedersen (2013) closed-form dynamic aim-portfolio optimizer under transaction costs."
        )
        self.tcost_aversion = float(tcost_aversion)
        self.alpha_decay = float(alpha_decay)
        self.discount_factor = float(discount_factor)
        self.sleeve_decays = dict(sleeve_decays) if sleeve_decays is not None else None
        self.decay_matrix = decay_matrix.copy() if isinstance(decay_matrix, (np.ndarray, pd.DataFrame)) else None
        self.asset_tcost_scale = pd.Series(asset_tcost_scale, dtype=float) if asset_tcost_scale is not None else None
        self.impact_matrix = parsed_impact
        self.bars_per_step = float(bars_per_step)
        self.signal_horizon = float(signal_horizon) if signal_horizon is not None else None
        self.target_vol_mode: str = v_mode_clean

        self.trade_rate_: float = self._step_trade_rate()
        self.aim_multiplier_: float = self._sleeve_multiplier(self.alpha_decay)
        self.aim_multiplier_matrix_: Optional[pd.DataFrame] = None
        self.asset_trade_rates_: Optional[pd.Series] = None
        self.modal_trade_rates_: Optional[np.ndarray] = None
        self.modal_horizons_: Optional[np.ndarray] = None
        self.modal_eigenvalues_: Optional[np.ndarray] = None
        self.trade_operator_: Optional[pd.DataFrame] = None
        self.aim_weights_: Optional[pd.Series] = None
        self.aim_diagnostics_: Dict[str, Any] = {}
        self.effective_trade_rate_: float = self.trade_rate_
        self.sleeve_multipliers_: Dict[str, float] = {}
        self._computing_aim_only: bool = False

    def _step_trade_rate(self) -> float:
        """Share of the gap to close per trade, with ``bars_per_step`` bars between two trades."""
        n = self.bars_per_step
        return self.compute_optimal_trade_rate(self.risk_aversion, self.tcost_aversion / n, self.discount_factor ** n)

    def _sleeve_multiplier(self, phi: float) -> float:
        """What a sleeve with decay ``phi`` per bar counts for in the aim: its persistence, and its average until the next trade."""
        return self.step_multiplier(
            phi, self.risk_aversion, self.tcost_aversion, self.discount_factor, self.bars_per_step, self.signal_horizon
        )

    @classmethod
    def step_multiplier(
        cls,
        phi: float,
        gamma: float,
        kappa: float,
        rho: float,
        bars_per_step: float = 1.0,
        signal_horizon: Optional[float] = None,
    ) -> float:
        """
        Weight of a sleeve in the aim portfolio when a trade happens every ``bars_per_step`` bars.

        The persistence multiplier of the problem per step, times the average expected return over the step in units of the
        signal: ``A(n)`` of today's expected return, or ``A(n) / A(h)`` of an average over ``h`` bars, with
        ``A(n) = (1 - (1 - phi)^n) / (n phi)``. One step per bar and signals for the next bar give
        :meth:`compute_persistence_multiplier`.
        """
        n = float(bars_per_step)
        a = cls.compute_optimal_trade_rate(gamma, kappa / n, rho ** n)
        m = cls.compute_persistence_multiplier(1.0 - (1.0 - phi) ** n if n != 1.0 else phi, gamma, kappa / n, rho ** n, a)
        return m * _mean_over(phi, n) / _mean_over(phi, 1.0 if signal_horizon is None else float(signal_horizon))

    @staticmethod
    def compute_optimal_trade_rate(gamma: float, kappa: float, rho: float = 0.99) -> float:
        """Closed-form positive root ``a in (0, 1]`` of ``rho * kappa * a^2 + (gamma + kappa*(1-rho))*a - gamma = 0``."""
        if kappa <= 1e-15:
            return 1.0
        if kappa >= gamma:
            g_over_k = gamma / kappa
            u = g_over_k + (1.0 - rho)
            v = 2.0 * float(np.sqrt(max(rho * g_over_k, 0.0)))
            denom = u + float(np.hypot(u, v))
            if not np.isfinite(denom) or denom <= 0.0:
                return 0.0
            return float(np.clip((2.0 * g_over_k) / denom, 0.0, 1.0))
        b_coef = gamma + kappa * (1.0 - rho)
        v_raw = 2.0 * float(np.sqrt(max(rho * kappa * gamma, 0.0)))
        denom = b_coef + float(np.hypot(b_coef, v_raw))
        if not np.isfinite(denom) or denom <= 0.0:
            return 0.0
        return float(np.clip((2.0 * gamma) / denom, 0.0, 1.0))

    @staticmethod
    def compute_persistence_multiplier(
        phi: float,
        gamma: float,
        kappa: float,
        rho: float,
        trade_rate: Optional[float] = None,
    ) -> float:
        """Closed-form Gârleanu-Pedersen aim-portfolio attenuation multiplier ``1 / (1 + phi * rho * kappa * a / gamma)``."""
        if kappa <= 1e-15 or phi <= 0.0:
            return 1.0
        if trade_rate is not None:
            rka_over_g = (rho * kappa * float(trade_rate)) / gamma
            if np.isfinite(rka_over_g) and float(trade_rate) > 0.0:
                return float(1.0 / (1.0 + phi * rka_over_g))
        g_over_k = gamma / kappa
        u = g_over_k + (1.0 - rho)
        v = 2.0 * float(np.sqrt(max(rho * g_over_k, 0.0)))
        denom = u + float(np.hypot(u, v))
        if not np.isfinite(denom) or denom <= 0.0:
            return 0.0
        rka_over_g = (2.0 * rho) / denom
        return float(1.0 / (1.0 + phi * rka_over_g))

    @staticmethod
    def estimate_sleeve_decays(
        sleeve_panel: pd.DataFrame,
        as_of: Optional[Any] = None,
        universe: Optional[pd.Series] = None,
        prior_decays: Optional[Dict[str, float]] = None,
        lookback: int = 252,
        lag_step: int = 5,
        prior_weight: float = 40.0,
        bounds: Tuple[float, float] = (0.01, 0.85),
    ) -> Dict[str, float]:
        """
        Estimate causal daily AR(1) mean-reversion decay rates ``phi_k = 1 - Corr(z_{k, t-lag}, z_{k, t})^(1/lag)``
        for each alpha sleeve column in a ``(date, asset)`` MultiIndex ``sleeve_panel`` strictly up to ``as_of``.

        Uses Empirical-Bayes shrinkage toward ``prior_decays`` (weight ``prior_weight`` effective non-overlapping
        observations) so short histories fall back smoothly to theoretical horizon priors while longer histories
        adapt ``m(phi_k)`` to each signal's realized turnover/persistence (Gârleanu & Pedersen 2013, Section II).
        """
        if not isinstance(sleeve_panel, pd.DataFrame) or sleeve_panel.empty:
            return dict(prior_decays or {})
        if not isinstance(sleeve_panel.index, pd.MultiIndex) or sleeve_panel.index.nlevels != 2:
            raise ValueError("sleeve_panel must be a MultiIndex DataFrame indexed by (date, asset).")
        step = max(int(lag_step), 1)
        lo_b, hi_b = float(bounds[0]), float(bounds[1])
        priors = dict(prior_decays or {})

        df = sleeve_panel
        if universe is not None:
            u_mask = universe.reindex(df.index).where(lambda s: s.notna(), False).astype(bool)
            df = df.where(u_mask)
        if as_of is not None:
            cutoff = pd.Timestamp(as_of)
            df = df.loc[df.index.get_level_values(0) <= cutoff]

        out: Dict[str, float] = {}
        for col in sleeve_panel.columns:
            p_def = float(np.clip(priors.get(str(col), 0.12), lo_b, hi_b))
            if col not in df.columns:
                out[str(col)] = p_def
                continue
            wide = pd.to_numeric(df[col], errors="coerce").unstack(level=1).sort_index()
            if lookback is not None and int(lookback) > step:
                wide = wide.iloc[-int(lookback) :]
            if len(wide) <= step + 5:
                out[str(col)] = p_def
                continue

            # Cross-sectional rank correlation at lag `step` avoids outlier sensitivity
            ranked = wide.rank(axis=1, pct=True) - 0.5
            lagged_r = ranked.shift(step)
            both_ok = ranked.notna() & lagged_r.notna()
            n_cs = both_ok.sum(axis=1)
            valid_days = n_cs >= 4
            if int(valid_days.sum()) < max(10, 2 * step):
                out[str(col)] = p_def
                continue

            a_mat = ranked.loc[valid_days].where(both_ok.loc[valid_days])
            b_mat = lagged_r.loc[valid_days].where(both_ok.loc[valid_days])
            a_c = a_mat.sub(a_mat.mean(axis=1), axis=0)
            b_c = b_mat.sub(b_mat.mean(axis=1), axis=0)
            num = (a_c * b_c).sum(axis=1)
            den = np.sqrt((a_c * a_c).sum(axis=1) * (b_c * b_c).sum(axis=1))
            corrs = (num / den.where(den > 1e-12)).dropna()
            if len(corrs) < 10:
                out[str(col)] = p_def
                continue

            rho_step = float(np.clip(corrs.median(), 0.0, 0.999))
            phi_emp = float(1.0 - (rho_step ** (1.0 / float(step))))
            n_eff = float(len(corrs)) / float(step)
            w_emp = n_eff / (n_eff + max(float(prior_weight), 0.0))
            phi_shrunk = w_emp * phi_emp + (1.0 - w_emp) * p_def
            out[str(col)] = float(np.clip(phi_shrunk, lo_b, hi_b))
        return out

    @staticmethod
    def _matrix_step_average(phi_matrix: np.ndarray, bars: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return ``(phi_step, avg_matrix)`` over ``bars >= 1`` for 1-bar transition ``T = I - Phi``:
        ``phi_step = I - T^bars`` and ``avg_matrix = (1 / bars) * sum_{tau=0}^{bars-1} T^tau``.
        """
        k_dim = phi_matrix.shape[0]
        eye = np.eye(k_dim, dtype=float)
        if abs(float(bars) - 1.0) <= 1e-12:
            return phi_matrix.copy(), eye
        t_mat = eye - phi_matrix
        m_int = int(round(float(bars)))
        if abs(float(bars) - float(m_int)) <= 1e-9 and m_int >= 1:
            acc = np.zeros((k_dim, k_dim), dtype=float)
            p_cur = eye.copy()
            for _ in range(m_int):
                acc = acc + p_cur
                p_cur = p_cur @ t_mat
            return eye - p_cur, acc / float(m_int)
        # Non-integer step fallback via diagonal / series interpolation
        m_lo = max(1, int(np.floor(float(bars))))
        w_frac = float(bars) - float(m_lo)
        p_lo, a_lo = GarleanuPedersenOptimizer._matrix_step_average(phi_matrix, float(m_lo))
        p_hi, a_hi = GarleanuPedersenOptimizer._matrix_step_average(phi_matrix, float(m_lo + 1))
        return (1.0 - w_frac) * p_lo + w_frac * p_hi, (1.0 - w_frac) * a_lo + w_frac * a_hi

    @classmethod
    def compute_matrix_persistence_multiplier(
        cls,
        phi_matrix: Union[np.ndarray, pd.DataFrame],
        gamma: float,
        kappa: float,
        rho: float,
        bars_per_step: float = 1.0,
        signal_horizon: Optional[float] = None,
    ) -> np.ndarray:
        """
        Exact Gârleanu & Pedersen (2013, Proposition 2, eq. 14) ``K x K`` vector-AR(1) persistence
        multiplier matrix ``M(Phi) = (I + (rho_step * kappa_step * a / gamma) * Phi_step)^(-1) A(n) A(h)^(-1)``
        for coupled multi-horizon predictors ``E_t[f_{t+1}] = (I - Phi) f_t``.

        When ``Phi`` is diagonal, ``M(Phi)`` equals ``diag(step_multiplier(phi_1), ..., step_multiplier(phi_K))``
        to machine precision, and off-diagonal ``Phi_{j, k} < 0`` (predictor ``k`` migrating positively into
        persistent predictor ``j``) boosts sleeve ``k``'s aim weight ``(1' M(Phi))_k``.
        """
        phi = np.asarray(phi_matrix, dtype=float)
        if phi.ndim != 2 or phi.shape[0] != phi.shape[1] or phi.shape[0] == 0:
            raise ValueError("phi_matrix must be a non-empty square 2-D matrix.")
        k_dim = phi.shape[0]
        eye = np.eye(k_dim, dtype=float)
        n = float(bars_per_step)
        kappa_step = float(kappa) / n
        rho_step = float(rho) ** n
        a_step = cls.compute_optimal_trade_rate(float(gamma), kappa_step, rho_step)
        c_mult = (rho_step * kappa_step * a_step) / max(float(gamma), 1e-15) if kappa_step > 1e-15 else 0.0

        phi_step, avg_n = cls._matrix_step_average(phi, n)
        _, avg_h = cls._matrix_step_average(phi, 1.0 if signal_horizon is None else float(signal_horizon))

        lhs = eye + c_mult * phi_step
        # Regularize lightly if user passes a near-singular extreme negative Phi
        inv_lhs = np.linalg.solve(lhs + 1e-12 * eye, eye)
        step_scale = np.linalg.solve(avg_h.T + 1e-12 * eye, avg_n.T).T
        return inv_lhs @ step_scale

    @classmethod
    def estimate_sleeve_decay_matrix(
        cls,
        sleeve_panel: pd.DataFrame,
        as_of: Optional[Any] = None,
        universe: Optional[pd.Series] = None,
        prior_decays: Optional[Dict[str, float]] = None,
        lookback: int = 252,
        lag_step: int = 5,
        ridge: float = 0.25,
        prior_weight: float = 40.0,
        off_diag_shrinkage: float = 0.50,
        bounds: Tuple[float, float] = (0.01, 0.85),
        structure: str = "lower_triangular",
    ) -> pd.DataFrame:
        """
        Estimate causal ``K x K`` vector-AR(1) decay transition matrix ``Phi`` (where
        ``E_t[z_{t+1}] = (I - Phi) z_t``) across standardized alpha sleeves strictly up to ``as_of``.

        By default (``structure="lower_triangular"``), orders sleeves from fastest to slowest diagonal
        decay ``phi_1 >= ... >= phi_K`` and restricts off-diagonal transitions to forward fast-to-slow
        migration (zeroing reverse slow-to-fast feedback ``Phi_{fast, slow} = 0``), eliminating half of
        the off-diagonal nuisance parameters and guaranteeing real positive eigenvalues in ``I - Phi``.
        Also supports ``"diagonal"`` and ``"full"``.
        """
        struct_key = str(structure).lower().strip()
        if struct_key not in {"lower_triangular", "diagonal", "full"}:
            raise ValueError(f"structure must be 'lower_triangular', 'diagonal', or 'full', got {structure!r}.")
        cols = [str(c) for c in sleeve_panel.columns] if isinstance(sleeve_panel, pd.DataFrame) else []
        k_dim = len(cols)
        if k_dim == 0:
            return pd.DataFrame()
        diag_map = cls.estimate_sleeve_decays(
            sleeve_panel=sleeve_panel,
            as_of=as_of,
            universe=universe,
            prior_decays=prior_decays,
            lookback=lookback,
            lag_step=lag_step,
            prior_weight=prior_weight,
            bounds=bounds,
        )
        phi_prior = np.diag([float(diag_map.get(c, 0.12)) for c in cols])
        if k_dim == 1 or struct_key == "diagonal":
            return pd.DataFrame(phi_prior, index=cols, columns=cols)

        # Permute sleeves into descending speed order (fastest decay first -> slowest decay last)
        speed_order = np.argsort([-float(diag_map.get(c, 0.12)) for c in cols], kind="mergesort")
        inv_order = np.argsort(speed_order)
        ord_cols = [cols[idx] for idx in speed_order]
        phi_prior_ord = np.diag([float(diag_map.get(c, 0.12)) for c in ord_cols])

        step = max(int(lag_step), 1)
        df = sleeve_panel[[sleeve_panel.columns[idx] for idx in speed_order]]
        if universe is not None:
            u_mask = universe.reindex(df.index).where(lambda s: s.notna(), False).astype(bool)
            df = df.where(u_mask)
        if as_of is not None:
            df = df.loc[df.index.get_level_values(0) <= pd.Timestamp(as_of)]

        dates = df.index.get_level_values(0).unique().sort_values()
        if lookback is not None and int(lookback) > step:
            dates = dates[-int(lookback) :]
        if len(dates) <= step + 10:
            return pd.DataFrame(phi_prior, index=cols, columns=cols)

        df_sub = df.loc[df.index.get_level_values(0).isin(dates)]
        # Cross-sectional rank standardization to unit variance per date and sleeve
        z_wide_list = []
        assets = df_sub.index.get_level_values(1).unique().sort_values()
        for c in df_sub.columns:
            w_c = pd.to_numeric(df_sub[c], errors="coerce").unstack(level=1).reindex(index=dates, columns=assets)
            rk = (w_c.rank(axis=1, pct=True) - 0.5) * np.sqrt(12.0)
            z_wide_list.append(rk.to_numpy(dtype=float))
        cube = np.stack(z_wide_list, axis=2)  # (T_w, N, K)

        x_past = cube[:-step]  # (T_w - step, N, K)
        y_now = cube[step:]
        valid = np.isfinite(x_past).all(axis=2) & np.isfinite(y_now).all(axis=2)
        n_pairs = int(valid.sum())
        if n_pairs < max(30, 5 * k_dim):
            return pd.DataFrame(phi_prior, index=cols, columns=cols)

        x_mat = x_past[valid]  # (M, K)
        y_mat = y_now[valid]   # (M, K)
        x_mat = x_mat - x_mat.mean(axis=0, keepdims=True)
        y_mat = y_mat - y_mat.mean(axis=0, keepdims=True)

        eye = np.eye(k_dim, dtype=float)
        t_prior_step = np.diag([(1.0 - float(diag_map.get(c, 0.12))) ** step for c in ord_cols])
        gram = (x_mat.T @ x_mat) / float(n_pairs)
        cross = (y_mat.T @ x_mat) / float(n_pairs)
        reg = max(float(ridge), 1e-4)
        # Ridge regression shrunk toward t_prior_step: E[y_now | x_past] = T_step x_past
        t_emp_step = (cross + reg * t_prior_step) @ np.linalg.inv(gram + reg * eye)
        if struct_key == "lower_triangular":
            t_emp_step = np.tril(t_emp_step)

        n_eff_dates = float(len(dates) - step) / float(step)
        w_emp = n_eff_dates / (n_eff_dates + max(float(prior_weight), 0.0))
        t_blend_step = w_emp * t_emp_step + (1.0 - w_emp) * t_prior_step

        # Extract real 1-bar transition T_1 from T_step via damped matrix Newton power root starting at diagonal prior
        t_one = np.diag([1.0 - float(diag_map.get(c, 0.12)) for c in ord_cols])
        if step == 1:
            t_one = t_blend_step
        else:
            for _ in range(12):
                p_sm1 = np.linalg.matrix_power(t_one, step - 1)
                t_pow = t_one @ p_sm1
                rhs = (t_blend_step - t_pow) / float(step)
                step_upd = np.linalg.solve(p_sm1.T @ p_sm1 + 1e-4 * eye, p_sm1.T @ rhs)
                t_cand = t_one + 0.5 * step_upd
                if struct_key == "lower_triangular":
                    t_cand = np.tril(t_cand)
                if not np.all(np.isfinite(t_cand)):
                    break
                t_one = t_cand

        # Shrink off-diagonals and anchor diagonal within bounds
        off_scale = float(np.clip(1.0 - float(off_diag_shrinkage), 0.0, 1.0))
        diag_t = np.clip(np.diag(t_one), 1.0 - float(bounds[1]), 1.0 - float(bounds[0]))
        off_raw = t_one - np.diag(np.diag(t_one))
        if struct_key == "lower_triangular":
            off_raw = np.tril(off_raw, k=-1)
        t_clean = off_scale * off_raw + np.diag(diag_t)

        # Enforce Schur spectral radius <= 0.99 so (I + c * Phi) is strictly invertible for all c >= 0
        eigvals = np.linalg.eigvals(t_clean)
        spec_rad = float(np.max(np.abs(eigvals))) if eigvals.size else 0.0
        if spec_rad > 0.99:
            off_part = t_clean - np.diag(diag_t)
            for shrink_try in (0.7, 0.5, 0.25, 0.1, 0.0):
                cand = np.diag(diag_t) + shrink_try * off_part
                if float(np.max(np.abs(np.linalg.eigvals(cand)))) <= 0.99:
                    t_clean = cand
                    break

        phi_ord = eye - t_clean
        phi_out = phi_ord[np.ix_(inv_order, inv_order)]
        return pd.DataFrame(phi_out, index=cols, columns=cols)

    def _project_prev_to_feasible(
        self,
        prev_w: np.ndarray,
        lb: Union[float, np.ndarray],
        ub: Union[float, np.ndarray],
        aim_w: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """
        Projects ``prev_w`` onto the optimizer's unlevered convex box/budget feasible set when ``prev_w``
        is an active invested portfolio; returns ``None`` on initial cash entry (``||prev_w||_1 <= 1e-8``)
        when ``fully_invested=True`` so Day 1 enters the feasible aim portfolio cleanly.

        When ``prev_w`` is only partially invested (``0 < sum(prev_w) < budget``) under ``fully_invested=True``,
        uninvested cash ``budget - sum(prev_w)`` is deployed proportionally along ``aim_w`` (within ``ub``)
        rather than shifted uniformly across zero-holding assets, so cash is never spent buying negative-alpha
        stocks outside the aim portfolio.
        """
        n = len(prev_w)
        l1 = float(np.sum(np.abs(prev_w)))
        if l1 <= 1e-8:
            if not self.dollar_neutral and self.fully_invested and abs(self.budget) > 1e-12:
                return None
            return np.zeros(n, dtype=float)

        w = np.clip(prev_w, lb, ub)
        if float(np.sum(np.abs(w))) <= 1e-8 and not self.dollar_neutral and self.fully_invested and abs(self.budget) > 1e-12:
            return None
        if self.dollar_neutral:
            w = self._project_box_simplex(w, 0.0, lb, ub)
            l1_w = float(np.sum(np.abs(w)))
            if l1_w > self.budget + 1e-12 and l1_w > 1e-18:
                w = w * (self.budget / l1_w)
            return w

        if self.fully_invested:
            deficit = float(self.budget - np.sum(w))
            if deficit > 1e-12 and aim_w is not None and len(aim_w) == n:
                w_cur = w.copy()
                rem = deficit
                for _ in range(16):
                    hr = np.maximum(0.0, ub - w_cur)
                    ap = np.maximum(aim_w, 0.0) * (hr > 1e-12)
                    ap_sum = float(np.sum(ap))
                    if rem <= 1e-12 or ap_sum <= 1e-12:
                        break
                    add = np.minimum(hr, rem * (ap / ap_sum))
                    w_cur = w_cur + add
                    rem = float(self.budget - np.sum(w_cur))
                if abs(float(self.budget - np.sum(w_cur))) <= 1e-9:
                    return w_cur
                w = w_cur
            return self._project_box_simplex(w, self.budget, lb, ub)

        if float(np.sum(w)) > self.budget + 1e-12:
            return self._project_box_simplex(w, self.budget, lb, ub)
        return w

    def _attenuate_signals(
        self,
        estimators: Dict[str, Any],
        signals: Optional[Union[pd.Series, pd.DataFrame]],
    ) -> Optional[pd.Series]:
        asset_names = list(estimators.get("input_assets", estimators["assets"]))
        n_assets = len(asset_names)
        self.aim_multiplier_matrix_ = None
        if signals is None:
            self.aim_multiplier_ = self._sleeve_multiplier(self.alpha_decay)
            self.sleeve_multipliers_ = {}
            return None
        if isinstance(signals, pd.DataFrame):
            cols = [str(c) for c in signals.columns]
            s_cols = [
                pd.to_numeric(signals[c], errors="coerce")
                .reindex(asset_names)
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
                .to_numpy(dtype=float)
                for c in signals.columns
            ]
            s_mat = np.column_stack(s_cols) if s_cols else np.zeros((n_assets, 0), dtype=float)

            if self.decay_matrix is not None and len(cols) > 0:
                if isinstance(self.decay_matrix, pd.DataFrame):
                    if set(cols) <= set(map(str, self.decay_matrix.index)) and set(cols) <= set(
                        map(str, self.decay_matrix.columns)
                    ):
                        dm_df = self.decay_matrix.copy()
                        dm_df.index = dm_df.index.astype(str)
                        dm_df.columns = dm_df.columns.astype(str)
                        phi_mat = dm_df.loc[cols, cols].to_numpy(dtype=float)
                    elif self.decay_matrix.shape == (len(cols), len(cols)):
                        phi_mat = self.decay_matrix.to_numpy(dtype=float)
                    else:
                        raise ValueError(
                            f"decay_matrix labels/shape {self.decay_matrix.shape} do not match signal columns {cols}."
                        )
                else:
                    phi_arr = np.asarray(self.decay_matrix, dtype=float)
                    if phi_arr.shape != (len(cols), len(cols)):
                        raise ValueError(
                            f"decay_matrix shape {phi_arr.shape} must match signal column count ({len(cols)}, {len(cols)})."
                        )
                    phi_mat = phi_arr

                m_mat = self.compute_matrix_persistence_multiplier(
                    phi_mat,
                    self.risk_aversion,
                    self.tcost_aversion,
                    self.discount_factor,
                    bars_per_step=self.bars_per_step,
                    signal_horizon=self.signal_horizon,
                )
                self.aim_multiplier_matrix_ = pd.DataFrame(m_mat, index=cols, columns=cols)
                # Total discounted aim contribution per sleeve k is (1' M(Phi))_k
                eff_w = m_mat.sum(axis=0)
                combined = s_mat @ eff_w
                self.sleeve_multipliers_ = {c: float(eff_w[i]) for i, c in enumerate(cols)}
                self.aim_multiplier_ = float(np.mean(eff_w)) if len(eff_w) else 1.0
                return pd.Series(combined, index=asset_names, dtype=float)

            combined = np.zeros(n_assets, dtype=float)
            mults = []
            s_map: Dict[str, float] = {}
            for idx_c, col in enumerate(signals.columns):
                phi_c = (
                    float(self.sleeve_decays[col])
                    if (self.sleeve_decays is not None and col in self.sleeve_decays)
                    else self.alpha_decay
                )
                m_c = self._sleeve_multiplier(phi_c)
                s_map[str(col)] = m_c
                mults.append(m_c)
                combined = combined + m_c * s_cols[idx_c]
            self.sleeve_multipliers_ = s_map
            self.aim_multiplier_ = float(np.mean(mults)) if mults else 1.0
            return pd.Series(combined, index=asset_names, dtype=float)

        m_mult = self._sleeve_multiplier(self.alpha_decay)
        self.aim_multiplier_ = m_mult
        self.sleeve_multipliers_ = {str(signals.name or "signal"): m_mult}
        s_vec = (
            pd.to_numeric(signals, errors="coerce")
            .reindex(asset_names)
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        return pd.Series(m_mult * s_vec, index=asset_names, dtype=float)

    def names_frontier(self, *args: Any, **kwargs: Any) -> pd.DataFrame:
        """Not available: see the refusal of ``max_names``."""
        raise ValueError(_NO_NAMES.format("max_names, so it has no names_frontier"))

    def _portfolio_constraint_violations(
        self,
        estimators: Dict[str, Any],
        weights: np.ndarray,
    ) -> Dict[str, float]:
        """
        Evaluate portfolio-level soft constraint exceedances (beyond any unavoidable slack in ``aim_diagnostics_``)
        for candidate active-asset weight vector ``weights``.
        """
        from typing import Mapping

        has_any = (
            self.tracking_error is not None
            or self.max_volatility is not None
            or self.max_active_weight is not None
            or self.min_effective_holdings is not None
            or bool(self.group_bounds)
            or bool(self.factor_bounds)
        )
        if not has_any:
            return {}

        assets = list(estimators["assets"])
        n = len(assets)
        as_of = estimators["as_of"]
        cov = estimators["cov_matrix_np"]
        aim_rel = dict(self.aim_diagnostics_.get("relaxed") or {})

        bench = np.zeros(n, dtype=float)
        if self.benchmark is not None:
            raw_b = pd.Series(1.0, index=assets) if isinstance(self.benchmark, str) else self._by_asset(self.benchmark, as_of, "benchmark weights").astype(float)
            bench = raw_b.reindex(assets).fillna(0.0).to_numpy(dtype=float)
            target_b = float(weights.sum()) if abs(float(weights.sum())) > 1e-12 else float(self.budget)
            bench = bench / bench.sum() * target_b if abs(bench.sum()) > 1e-12 else bench
        ref = bench if self.relative else np.zeros(n, dtype=float)
        active = weights - bench

        viol: Dict[str, float] = {}
        if self.tracking_error is not None and self.benchmark is not None:
            te = float(np.sqrt(max(float(active @ cov @ active), 0.0) * self.ann_factor))
            lim = float(self.tracking_error) + float(aim_rel.get("tracking_error", 0.0))
            if te > lim + 1e-6:
                viol["tracking_error"] = te - float(self.tracking_error)

        if self.max_volatility is not None:
            vol = float(np.sqrt(max(float(weights @ cov @ weights), 0.0) * self.ann_factor))
            lim = float(self.max_volatility) + float(aim_rel.get("max_volatility", 0.0))
            if vol > lim + 1e-6:
                viol["max_volatility"] = vol - float(self.max_volatility)

        if self.max_active_weight is not None and self.benchmark is not None:
            maw = float(np.max(np.abs(active))) if n else 0.0
            lim = float(self.max_active_weight) + float(aim_rel.get("max_active_weight", 0.0))
            if maw > lim + 1e-6:
                viol["max_active_weight"] = maw - float(self.max_active_weight)

        if self.min_effective_holdings is not None and weights.any():
            short = float(self.min_effective_holdings) - self._effective_holdings(weights)
            if short > float(aim_rel.get("min_effective_holdings", 0.0)) + 1e-4:
                viol["min_effective_holdings"] = short

        if self.factor_bounds:
            if self.factor_exposures is not None:
                fx = self.factor_exposures
                expo = self._as_of(fx, as_of, "factor exposures") if isinstance(fx.index, pd.MultiIndex) else fx
            else:
                expo = estimators.get("model_exposures")
                if expo is None and self.risk_model is not None:
                    expo = self.risk_model.exposures(as_of, assets, on_missing="drop")
            if expo is not None:
                expo_sub = expo.reindex(index=assets, columns=list(self.factor_bounds)).astype(float).fillna(0.0)
                f_vals = expo_sub.to_numpy(dtype=float).T @ (weights - ref)
                for idx_k, (k, (lo, hi)) in enumerate(self.factor_bounds.items()):
                    fv = float(f_vals[idx_k])
                    key = f"factor:{k}"
                    slack_k = float(aim_rel.get(key, 0.0))
                    over = max(fv - hi if np.isfinite(hi) else 0.0, lo - fv if np.isfinite(lo) else 0.0)
                    if over > slack_k + 1e-6:
                        viol[key] = over

        if self.group_bounds and self.groups is not None:
            w_rel = weights - ref
            if isinstance(self.groups, Mapping):
                global_def = self.group_bounds.get("*") if isinstance(self.group_bounds.get("*"), tuple) else None
                for gname, gobj in self.groups.items():
                    glab = self._by_asset(gobj, as_of, f"groups[{gname!r}]").reindex(assets)
                    sub_spec = self.group_bounds.get(gname)
                    def_b = sub_spec.get("*", global_def) if isinstance(sub_spec, dict) else global_def
                    lookup = sub_spec if isinstance(sub_spec, dict) else self.group_bounds
                    for g in pd.unique(glab.dropna()):
                        bounds = lookup.get(g, def_b)
                        if not isinstance(bounds, tuple):
                            continue
                        gv = float(np.sum(w_rel[glab.to_numpy() == g]))
                        key = f"group:{gname}:{g}"
                        slack_g = float(aim_rel.get(key, 0.0))
                        over = max(
                            gv - bounds[1] if np.isfinite(bounds[1]) else 0.0,
                            bounds[0] - gv if np.isfinite(bounds[0]) else 0.0,
                        )
                        if over > slack_g + 1e-6:
                            viol[key] = over
            else:
                glab = self._by_asset(self.groups, as_of, "groups").reindex(assets)
                default = self.group_bounds.get("*")
                for g in pd.unique(glab.dropna()):
                    bounds = self.group_bounds.get(g, default)
                    if bounds is None:
                        continue
                    gv = float(np.sum(w_rel[glab.to_numpy() == g]))
                    key = f"group:{g}"
                    slack_g = float(aim_rel.get(key, 0.0))
                    over = max(
                        gv - bounds[1] if np.isfinite(bounds[1]) else 0.0,
                        bounds[0] - gv if np.isfinite(bounds[0]) else 0.0,
                    )
                    if over > slack_g + 1e-6:
                        viol[key] = over
        return viol

    def _min_trade_rate_for_portfolio_constraints(
        self,
        estimators: Dict[str, Any],
        a_rate: float,
        prev_feas: np.ndarray,
        aim_active: np.ndarray,
    ) -> float:
        """
        When ``prev_feas`` already lies inside the mandate's portfolio constraints (steady state), returns ``a_rate``.
        When transitioning an out-of-bounds legacy portfolio ``prev_feas``, finds the minimal ``a in [a_rate, 1.0]``
        along the ray to ``aim_active`` that brings the portfolio onto the feasible boundary.
        """
        if a_rate >= 1.0 - 1e-14 or self.vol_target is not None:
            return a_rate
        w_base = (1.0 - a_rate) * prev_feas + a_rate * aim_active
        if not self._portfolio_constraint_violations(estimators, w_base):
            return a_rate
        lo, hi = float(a_rate), 1.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            w_mid = (1.0 - mid) * prev_feas + mid * aim_active
            if not self._portfolio_constraint_violations(estimators, w_mid):
                hi = mid
            else:
                lo = mid
        return float(hi)

    def _cap_trade_rate_for_max_turnover(
        self,
        a_rate: float,
        prev_active: np.ndarray,
        prev_feas: np.ndarray,
        aim_active: np.ndarray,
        dropped_turnover: float,
        has_prev: bool,
        max_to: Optional[float],
        as_of: Any,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Enforce ``max_turnover`` on the actual partial-adjustment step ``w_new = (1 - a_eff) * prev_feas + a_eff * aim``.
        """
        if max_to is None or not has_prev:
            return a_rate, {}

        def _turnover_at(alpha: float) -> float:
            w_step = (1.0 - alpha) * prev_feas + alpha * aim_active
            return 0.5 * float(np.sum(np.abs(w_step - prev_active))) + dropped_turnover

        to_full = _turnover_at(a_rate)
        if to_full <= max_to + 1e-10:
            return a_rate, {}

        to_zero = _turnover_at(0.0)
        if to_zero > max_to + 1e-10:
            if self.on_infeasible == "raise":
                raise ValueError(
                    f"{self.name}: the constraints cannot all be satisfied on {pd.Timestamp(as_of).date()} "
                    f"(minimum feasible turnover {to_zero:.4g} exceeds max_turnover {max_to:.4g})."
                )
            from warnings import warn

            viol = float(to_zero - max_to)
            warn(
                f"{self.name}: the constraints cannot all hold on {pd.Timestamp(as_of).date()}; "
                f"exceeded max_turnover by {viol:.4g}.",
                RuntimeWarning,
            )
            return 0.0, {"max_turnover": viol}

        # Exact convex root on [0.0, a_rate]: closed-form when prev_feas == prev_active, bisection otherwise.
        if np.allclose(prev_feas, prev_active, atol=1e-13):
            step_to = 0.5 * float(np.sum(np.abs(aim_active - prev_feas)))
            if step_to <= 1e-15:
                return a_rate, {}
            return float(np.clip((max_to - dropped_turnover) / step_to, 0.0, a_rate)), {}

        lo, hi = 0.0, float(a_rate)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _turnover_at(mid) <= max_to:
                lo = mid
            else:
                hi = mid
        return float(lo), {}

    def _update_gp_diagnostics(
        self,
        estimators: Dict[str, Any],
        w_series: pd.Series,
        current_weights: Optional[pd.Series],
        a_eff: float,
        extra_relaxed: Optional[Dict[str, float]] = None,
    ) -> None:
        """Recompute ``self.diagnostics_`` on the returned portfolio ``w_series`` rather than ``w_aim``."""
        import copy
        from typing import Mapping
        from warnings import warn

        assets = list(estimators["assets"])
        n = len(assets)
        as_of = estimators["as_of"]
        cov = estimators["cov_matrix_np"]
        weights = (
            pd.to_numeric(w_series, errors="coerce")
            .reindex(assets)
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        prev = np.zeros(n, dtype=float)
        dropped_turnover = 0.0
        if current_weights is not None:
            prev = (
                pd.to_numeric(current_weights, errors="coerce")
                .reindex(assets)
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            outside = (
                current_weights.drop(index=assets, errors="ignore")
                .astype(float)
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
            )
            dropped_turnover = 0.5 * float(outside.abs().sum())
        has_prev = current_weights is not None and (float(np.abs(prev).sum()) + 2.0 * dropped_turnover) > 1e-10

        bench = np.zeros(n, dtype=float)
        coverage = self.aim_diagnostics_.get("benchmark_coverage")
        if self.benchmark is not None:
            if isinstance(self.benchmark, str):
                raw_b = pd.Series(1.0, index=assets)
            else:
                raw_b = self._by_asset(self.benchmark, as_of, "benchmark weights").astype(float)
            total_b = float(raw_b.abs().sum())
            bench = raw_b.reindex(assets).fillna(0.0).to_numpy(dtype=float)
            if total_b > 0.0:
                coverage = float(np.abs(bench).sum()) / total_b
            target_b = float(weights.sum()) if abs(float(weights.sum())) > 1e-12 else float(self.budget)
            bench = bench / bench.sum() * target_b if abs(bench.sum()) > 1e-12 else bench
        ref = bench if self.relative else np.zeros(n, dtype=float)
        active = weights - bench

        grp_diag: Any = None
        if isinstance(self.groups, Mapping):
            grp_diag = {
                str(gname): pd.Series(weights - ref, index=assets)
                .groupby(self._by_asset(gobj, as_of, f"groups[{gname!r}]").reindex(assets).to_numpy())
                .sum()
                for gname, gobj in self.groups.items()
            }
        elif self.groups is not None:
            glab = self._by_asset(self.groups, as_of, "groups").reindex(assets)
            grp_diag = pd.Series(weights - ref, index=assets).groupby(glab.to_numpy()).sum()

        fac_exp_diag: Optional[pd.Series] = None
        if self.factor_bounds:
            if self.factor_exposures is not None:
                fx = self.factor_exposures
                expo = self._as_of(fx, as_of, "factor exposures") if isinstance(fx.index, pd.MultiIndex) else fx
            else:
                expo = estimators.get("model_exposures")
                if expo is None and self.risk_model is not None:
                    expo = self.risk_model.exposures(as_of, assets, on_missing="drop")
            if expo is not None:
                expo_sub = expo.reindex(index=assets, columns=list(self.factor_bounds)).astype(float).fillna(0.0)
                fac_exp_diag = pd.Series(expo_sub.to_numpy().T @ (weights - ref), index=expo_sub.columns)

        buy_vec = self._cost_vector(self.buy_cost, assets, as_of, "buy_cost")
        sell_vec = self._cost_vector(self.sell_cost, assets, as_of, "sell_cost")
        impact_vec = self._cost_vector(getattr(self, "market_impact", None), assets, as_of, "market_impact")
        borrow_vec = self._cost_vector(getattr(self, "short_borrow_cost", None), assets, as_of, "short_borrow_cost")
        est_impact_cost = 0.0
        if current_weights is not None and impact_vec is not None:
            est_impact_cost = float((impact_vec * (np.abs(weights - prev) ** 1.5)).sum())
        est_holding_cost = 0.0
        if borrow_vec is not None:
            est_holding_cost = float((borrow_vec * np.clip(-weights, 0.0, None)).sum())
        est_trade_cost = None
        if current_weights is not None and (
            buy_vec is not None or sell_vec is not None or impact_vec is not None or self.turnover_penalty > 0.0
        ):
            dw = weights - prev
            c_buy = float((buy_vec * np.clip(dw, 0.0, None)).sum()) if buy_vec is not None else 0.0
            c_sell = float((sell_vec * np.clip(-dw, 0.0, None)).sum()) if sell_vec is not None else 0.0
            c_sym = float(self.turnover_penalty * np.abs(dw).sum())
            est_trade_cost = c_buy + c_sell + c_sym + est_impact_cost

        rem_viol = self._portfolio_constraint_violations(estimators, weights) if self.vol_target is None else {}
        if rem_viol and self.on_infeasible == "raise":
            raise ValueError(
                f"{self.name}: the constraints cannot all be satisfied on {pd.Timestamp(as_of).date()} "
                f"under max_turnover ({rem_viol})."
            )
        relaxed = dict(copy.deepcopy(self.aim_diagnostics_.get("relaxed") or {}))
        if extra_relaxed:
            relaxed.update(extra_relaxed)
        if rem_viol:
            new_keys = {k: v for k, v in rem_viol.items() if k not in relaxed}
            relaxed.update(rem_viol)
            if new_keys:
                warn(
                    f"{self.name}: the constraints cannot all hold on {pd.Timestamp(as_of).date()}; exceeded "
                    + ", ".join(f"{k} by {v:.4g}" for k, v in new_keys.items())
                    + ".",
                    RuntimeWarning,
                )
        status = "relaxed" if relaxed else str(self.aim_diagnostics_.get("status", "optimal"))

        alpha_unc_pen = 0.0
        if getattr(self, "alpha_uncertainty", 0.0) > 0.0 and n > 0:
            if getattr(self, "alpha_se", None) is not None:
                with catch_warnings():                 # the aim solve has already warned about missing values
                    simplefilter("ignore", RuntimeWarning)
                    se_vec = self._alpha_se_vector(assets, as_of)
            else:
                se_vec = abs(float(self.ic)) * self._score_volatility(estimators, specific=True)
            if se_vec is not None:
                se2 = se_vec * se_vec
                se2_sum = float(np.sum(se2))
                if se2_sum > 1e-30:
                    x_val = active if self.active_risk else weights
                    if getattr(self, "net_zero_uncertainty", True) and n >= 2:
                        x_val = x_val - float((se2 @ x_val) / se2_sum)
                    alpha_unc_pen = float(self.alpha_uncertainty * np.linalg.norm(se_vec * x_val, ord=2))

        cov_unc_pen = 0.0
        if getattr(self, "cov_uncertainty", 0.0) > 0.0 and n > 0:
            x_cov = active if self.active_risk else weights
            if estimators.get("factor_form") is not None:
                cov_raw_t = estimators["factor_form"][0].T
            else:
                reg_cov = self._regularize_cov_matrix(cov)
                evals_c, evecs_c = np.linalg.eigh(0.5 * (reg_cov + reg_cov.T))
                cov_raw_t = (evecs_c * np.sqrt(np.maximum(evals_c, 0.0))).T
            if cov_raw_t.shape[0] > 0:
                cov_unc_pen = float(
                    self.risk_aversion * float(self.cov_uncertainty) * (float(np.sum(np.abs(cov_raw_t @ x_cov))) ** 2)
                )

        self.diagnostics_ = {
            "status": status,
            "as_of": pd.Timestamp(as_of),
            "n_assets": n,
            "dropped_assets": list(self.aim_diagnostics_.get("dropped_assets", [])),
            "predicted_vol": float(np.sqrt(max(weights @ cov @ weights, 0.0) * self.ann_factor)),
            "tracking_error": (
                float(np.sqrt(max(active @ cov @ active, 0.0) * self.ann_factor))
                if self.benchmark is not None
                else None
            ),
            "turnover": float(0.5 * np.abs(weights - prev).sum() + dropped_turnover) if has_prev else None,
            "expected_trade_cost": est_trade_cost,
            "expected_impact_cost": est_impact_cost,
            "expected_holding_cost": est_holding_cost,
            "alpha_uncertainty_penalty": alpha_unc_pen,
            "cov_uncertainty_penalty": cov_unc_pen,
            "factor_exposures": fac_exp_diag,
            "group_weights": grp_diag,
            "benchmark_coverage": None if self.benchmark is None else coverage,
            "relaxed": relaxed,
            "n_names": int((np.abs(weights) > 1e-7).sum()),
            "effective_holdings": float(np.abs(weights).sum() ** 2 / max(float(weights @ weights), 1e-300)) if weights.any() else 0.0,
            "trade_rate": float(self.trade_rate_),
            "effective_trade_rate": float(a_eff),
        }

    def _resolve_active_impact(
        self,
        estimators: Dict[str, Any],
        active_assets: list,
    ) -> np.ndarray:
        """Align ``self.impact_matrix`` onto ``active_assets`` and scale by ``1 / bars_per_step``."""
        assert self.impact_matrix is not None
        n_act = len(active_assets)
        input_assets = list(estimators.get("input_assets", active_assets))
        n_step = float(self.bars_per_step)

        if isinstance(self.impact_matrix, pd.Series):
            s = pd.to_numeric(self.impact_matrix, errors="coerce")
            pos_vals = s.to_numpy(dtype=float)
            pos_vals = pos_vals[np.isfinite(pos_vals) & (pos_vals > 0.0)]
            med = float(np.median(pos_vals)) if pos_vals.size else 1.0
            arr = s.reindex(active_assets).fillna(med).clip(lower=1e-12).to_numpy(dtype=float)
            return arr / n_step

        if isinstance(self.impact_matrix, pd.DataFrame):
            df = self.impact_matrix.copy()
            diag_vals = np.diag(df.to_numpy(dtype=float))
            diag_pos = diag_vals[np.isfinite(diag_vals) & (diag_vals > 0.0)]
            med_d = float(np.median(diag_pos)) if diag_pos.size else 1.0
            sub = df.reindex(index=active_assets, columns=active_assets)
            mat = sub.to_numpy(dtype=float)
            bad_row = ~np.isfinite(np.diag(mat)) | (np.diag(mat) <= 0.0)
            mat = np.where(np.isfinite(mat), mat, 0.0)
            if np.any(bad_row):
                for idx_r in np.flatnonzero(bad_row):
                    mat[idx_r, :] = 0.0
                    mat[:, idx_r] = 0.0
                    mat[idx_r, idx_r] = med_d
            mat = 0.5 * (mat + mat.T)
            return mat / n_step

        raw = np.asarray(self.impact_matrix, dtype=float)
        if raw.ndim == 1:
            if raw.shape[0] == n_act:
                return np.maximum(raw, 1e-12) / n_step
            if raw.shape[0] == len(input_assets):
                s = pd.Series(raw, index=input_assets)
                return s.reindex(active_assets).fillna(float(np.median(raw))).clip(lower=1e-12).to_numpy(dtype=float) / n_step
            raise ValueError(f"1-D impact_matrix length {raw.shape[0]} does not match active assets ({n_act}).")

        if raw.shape == (n_act, n_act):
            return 0.5 * (raw + raw.T) / n_step
        if raw.shape == (len(input_assets), len(input_assets)):
            df = pd.DataFrame(raw, index=input_assets, columns=input_assets)
            sub = df.reindex(index=active_assets, columns=active_assets).to_numpy(dtype=float)
            return 0.5 * (sub + sub.T) / n_step
        raise ValueError(f"2-D impact_matrix shape {raw.shape} does not match active assets ({n_act}, {n_act}).")

    def _prepare_noncommuting_impact(
        self,
        estimators: Dict[str, Any],
        signals: Optional[Union[pd.Series, pd.DataFrame]],
    ) -> Tuple[Optional[pd.Series], np.ndarray, np.ndarray]:
        """
        Compute Theorem 1's exact dual dynamic expected-return vector ``mu_dyn`` and matrix trading-speed
        operator ``A = Lambda^(-1/2) V diag(a_k) V^T Lambda^(1/2)`` when ``self.impact_matrix`` is active.
        """
        from factorlab.portfolio.optimization.dynamic_geometric import (
            DynamicGeometricStepResult,
            _impact_sqrt_ops,
            dynamic_geometric_gp_step,
        )

        active_assets = list(estimators["assets"])
        input_assets = list(estimators.get("input_assets", active_assets))
        n_act = len(active_assets)
        cov_reg = self._regularize_cov_matrix(estimators["cov_matrix_np"])
        lam_step = self._resolve_active_impact(estimators, active_assets)
        n_step = float(self.bars_per_step)
        rho_rate = float(np.clip(1.0 - (self.discount_factor ** n_step), 0.0, 1.0))

        # Assemble (N_active, K) sleeves in expected-return units per bar and (K, K) 1-bar decay matrix
        if signals is None:
            f_mat = np.zeros((n_act, 1), dtype=float)
            phi_1bar = np.array([[self.alpha_decay]], dtype=float)
            cols = ["signal"]
        elif isinstance(signals, pd.DataFrame):
            cols = [str(c) for c in signals.columns]
            if len(cols) == 0:
                f_mat = np.zeros((n_act, 1), dtype=float)
                phi_1bar = np.array([[self.alpha_decay]], dtype=float)
                cols = ["signal"]
            else:
                s_cols = [
                    pd.to_numeric(signals[c], errors="coerce")
                    .reindex(active_assets)
                    .replace([np.inf, -np.inf], np.nan)
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                    for c in signals.columns
                ]
                f_mat = np.column_stack(s_cols)
                if self.decay_matrix is not None:
                    if isinstance(self.decay_matrix, pd.DataFrame):
                        dm_df = self.decay_matrix.copy()
                        dm_df.index = dm_df.index.astype(str)
                        dm_df.columns = dm_df.columns.astype(str)
                        if set(cols) <= set(dm_df.index) and set(cols) <= set(dm_df.columns):
                            phi_1bar = dm_df.loc[cols, cols].to_numpy(dtype=float)
                        elif dm_df.shape == (len(cols), len(cols)):
                            phi_1bar = dm_df.to_numpy(dtype=float)
                        else:
                            raise ValueError(
                                f"decay_matrix labels/shape {self.decay_matrix.shape} do not match signal columns {cols}."
                            )
                    else:
                        phi_arr = np.asarray(self.decay_matrix, dtype=float)
                        if phi_arr.shape != (len(cols), len(cols)):
                            raise ValueError(
                                f"decay_matrix shape {phi_arr.shape} must match signal column count ({len(cols)}, {len(cols)})."
                            )
                        phi_1bar = phi_arr
                else:
                    phi_1bar = np.diag(
                        [
                            float(self.sleeve_decays[c])
                            if (self.sleeve_decays is not None and c in self.sleeve_decays)
                            else self.alpha_decay
                            for c in signals.columns
                        ]
                    )
        else:
            cols = [str(signals.name or "signal")]
            s_vec = (
                pd.to_numeric(signals, errors="coerce")
                .reindex(active_assets)
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            f_mat = s_vec[:, None]
            phi_1bar = np.array([[self.alpha_decay]], dtype=float)

        if self.ic is not None:
            vol_scale = float(self.ic) * self._score_volatility(estimators)
            f_mat = f_mat * vol_scale[:, None]

        k_dim = phi_1bar.shape[0]
        eye_k = np.eye(k_dim, dtype=float)
        phi_step, avg_n = self._matrix_step_average(phi_1bar, n_step)
        _, avg_h = self._matrix_step_average(
            phi_1bar, 1.0 if self.signal_horizon is None else float(self.signal_horizon)
        )
        step_scale = np.linalg.solve(avg_h.T + 1e-12 * eye_k, avg_n.T).T
        f_mat_step = f_mat @ step_scale.T

        psi_val = float(getattr(self, "eigen_exponent", 1.0))
        if psi_val < 1.0 - 1e-14 and n_act >= 2 and np.any(f_mat_step != 0.0):
            from factorlab.portfolio.optimization.agnostic_risk_parity import eigen_regularize_expected_returns

            f_mat_step = np.column_stack(
                [
                    np.asarray(eigen_regularize_expected_returns(f_mat_step[:, j], cov_reg, psi=psi_val), dtype=float)
                    for j in range(f_mat_step.shape[1])
                ]
            )

        # Factor-of-2 bridge between CMVO (`w' mu - gamma_cmvo w' Sigma w - dw' Lambda_cmvo dw`)
        # and Theorem 1 (`w' mu - (gamma/2) w' Sigma w - (1/2) dw' Lambda dw`)
        gamma_th1 = 2.0 * float(self.risk_aversion)
        lam_th1 = 2.0 * lam_step
        eq_dn = bool(self.dollar_neutral)
        eq_budget: Optional[float] = None if self.dollar_neutral else (float(self.budget) if self.fully_invested else None)
        target_bar_vol: Optional[float] = (
            float(self.vol_target) / float(np.sqrt(max(float(self.ann_factor), 1e-12)))
            if self.vol_target is not None
            else None
        )

        res = dynamic_geometric_gp_step(
            w_prev=np.zeros(n_act, dtype=float),
            F_t=f_mat_step,
            Sigma=cov_reg,
            Lambda_tc=lam_th1,
            Phi=phi_step,
            gamma=gamma_th1,
            rho=rho_rate,
            dollar_neutral=eq_dn,
            budget=eq_budget,
            target_vol=target_bar_vol,
            target_vol_mode=self.target_vol_mode,
            return_details=True,
        )
        assert isinstance(res, DynamicGeometricStepResult)
        assert res.trade_operator is not None and res.continuation_factor is not None and res.reference_weights is not None

        a_op = np.asarray(res.trade_operator, dtype=float)
        g_cont = np.asarray(res.continuation_factor, dtype=float)
        w_ref = np.asarray(res.reference_weights, dtype=float)
        eff_gamma_th1 = float(res.effective_gamma)
        eff_ra = 0.5 * eff_gamma_th1

        self.modal_trade_rates_ = res.a.copy()
        self.modal_horizons_ = res.tau.copy()
        self.modal_eigenvalues_ = res.mu.copy()
        self.trade_rate_ = float(np.mean(res.a)) if res.a.size else 1.0
        self.trade_operator_ = pd.DataFrame(a_op, index=active_assets, columns=active_assets)
        self.asset_trade_rates_ = pd.Series(np.diag(a_op), index=active_assets, name="asset_trade_rate")

        # Modal-average sleeve persistence multipliers for diagnostic parity
        tau_bar = float(np.median(res.tau)) if res.tau.size else 0.0
        m_avg = np.linalg.solve(eye_k + tau_bar * phi_step + 1e-12 * eye_k, eye_k) @ step_scale
        eff_w = m_avg.sum(axis=0)
        self.sleeve_multipliers_ = {c: float(eff_w[i]) for i, c in enumerate(cols)}
        self.aim_multiplier_ = float(np.mean(eff_w)) if eff_w.size else 1.0
        self.aim_multiplier_matrix_ = pd.DataFrame(m_avg, index=cols, columns=cols) if isinstance(signals, pd.DataFrame) else None

        # Exact Bellman 1-step QP operators:
        #   min_{w in C} risk_aversion * ||R_Sigma(w - bench)||_2^2 + ((1 - rho)/2) * ||G_cont^T (w - w_ref)||_2^2
        #                + (w - w_{t-1})^T Lambda_cmvo (w - w_{t-1}) - mu_bellman(w_aim_feas)^T w + costs(w - w_{t-1})
        cont_root_t = float(np.sqrt(max(0.5 * (1.0 - rho_rate), 0.0))) * g_cont.T
        is_diag_cmvo, l_cmvo_sqrt, _ = _impact_sqrt_ops(lam_step)
        cont_col_norm = float(np.max(np.sum(cont_root_t * cont_root_t, axis=0))) if cont_root_t.size else 0.0
        bellman_scale = max(float(np.max(np.abs(lam_step))), cont_col_norm)
        bench_act, _ = self._benchmark_weights(active_assets, estimators["as_of"])
        risk_offset = (eff_gamma_th1 * (cov_reg @ bench_act)) if self.active_risk else np.zeros(n_act, dtype=float)
        bellman_qp: Dict[str, Any] = {
            "cont_root_t": cont_root_t,
            "cont_center": w_ref,
            "imp_diag_sqrt": l_cmvo_sqrt if is_diag_cmvo else None,
            "imp_root_t": None if is_diag_cmvo else l_cmvo_sqrt.T,
            "scale": bellman_scale,
            "_g_cont": g_cont,
            "_w_ref": w_ref,
            "_cov_reg": cov_reg,
            "_eff_gamma_th1": eff_gamma_th1,
            "_one_minus_rho": 1.0 - rho_rate,
            "_risk_offset": risk_offset,
            "_active_assets": active_assets,
            "_input_assets": input_assets,
        }

        mu_aim_vec = eff_gamma_th1 * (cov_reg @ res.w_aim) - risk_offset
        mu_aim_series = (
            None
            if signals is None
            else pd.Series(mu_aim_vec, index=active_assets, dtype=float).reindex(input_assets, fill_value=0.0)
        )
        return mu_aim_series, bellman_qp, a_op, lam_step, eff_ra

    @staticmethod
    def _build_bellman_linear_target(bellman_qp: Dict[str, Any], aim_unlev_vec: np.ndarray) -> pd.Series:
        """
        Build ``mu_bellman = gamma_th1 * Sigma * w_aim_feas - risk_offset + (1 - rho) * P_w * (w_aim_feas - w_ref)``
        anchored at the feasible stationary aim portfolio ``w_aim_feas in C``:
        * When constraints are inactive, ``w_aim_feas == w_aim_unc`` and the QP recovers ``dynamic_geometric_gp_step``
          at exact Bellman modal speeds ``a_k``.
        * When box/long-only/cone constraints bind, centering at ``w_aim_feas`` prevents unattainable unconstrained
          leverage from slamming weights to boundaries in 1 step and matches ``(1 - a) w_{t-1} + a w_aim_feas``
          identically when ``Lambda = kappa * Sigma``.
        """
        g_cont = bellman_qp["_g_cont"]
        w_ref = bellman_qp["_w_ref"]
        cov_reg = bellman_qp["_cov_reg"]
        eff_g = float(bellman_qp["_eff_gamma_th1"])
        omr = float(bellman_qp["_one_minus_rho"])
        r_off = bellman_qp["_risk_offset"]
        act_assets = bellman_qp["_active_assets"]
        inp_assets = bellman_qp["_input_assets"]
        mu_vec = eff_g * (cov_reg @ aim_unlev_vec) - r_off + omr * (g_cont @ (g_cont.T @ (aim_unlev_vec - w_ref)))
        return pd.Series(mu_vec, index=act_assets, dtype=float).reindex(inp_assets, fill_value=0.0)

    def _noncommuting_partial_step(
        self,
        estimators: Dict[str, Any],
        active_assets: list,
        a_op: np.ndarray,
        lam_step: np.ndarray,
        prev_active: np.ndarray,
        prev_feas: np.ndarray,
        aim_active: np.ndarray,
        lb: Union[float, np.ndarray],
        ub: Union[float, np.ndarray],
        dropped_to: float,
        has_prev: bool,
        orig_max_to: Optional[float],
        leverage: float = 1.0,
    ) -> Tuple[np.ndarray, float, Dict[str, float]]:
        """
        Execute Theorem 1's matrix partial-adjustment step ``w_raw = prev_feas + A @ (aim_active - prev_feas)``
        with minimum-impact ``Lambda``-metric budget/dollar-neutral bridging and mandate constraint projection.
        """
        w_raw = prev_feas + a_op @ (aim_active - prev_feas)
        lev = float(leverage) if float(leverage) > 0.0 else 1.0

        if self.vol_target is None:
            target_sum: Optional[float] = (
                0.0 if self.dollar_neutral else (float(self.budget) * lev if self.fully_invested else None)
            )
            w_cand: Optional[np.ndarray] = None
            if target_sum is not None and len(w_raw) >= 2:
                # Minimum-impact Lambda-metric hyperplane bridge: min_{1'w = target_sum} (1/2)(w - w_raw)' Lambda (w - w_raw)
                if lam_step.ndim == 1:
                    lam_inv_one = 1.0 / np.maximum(lam_step, 1e-15)
                else:
                    lam_inv_one = np.linalg.solve(0.5 * (lam_step + lam_step.T), np.ones(len(w_raw), dtype=float))
                denom_one = float(np.sum(lam_inv_one))
                if denom_one > 1e-24:
                    w_lam = w_raw - ((float(np.sum(w_raw)) - target_sum) / denom_one) * lam_inv_one
                    lb_lev = lb * lev
                    ub_lev = ub * lev
                    if np.all(w_lam >= lb_lev - 1e-10) and np.all(w_lam <= ub_lev + 1e-10):
                        w_cand = np.clip(w_lam, lb_lev, ub_lev)
                        if self.dollar_neutral and float(np.sum(np.abs(w_cand))) > float(self.budget) * lev + 1e-9:
                            w_cand = None
            if w_cand is None:
                proj_unlev = self._project_prev_to_feasible(w_raw / lev, lb, ub, aim_w=aim_active / lev)
                w_cand = (proj_unlev * lev) if proj_unlev is not None else aim_active.copy()
        else:
            w_cand = w_raw

        if self.vol_target is None and self._portfolio_constraint_violations(estimators, w_cand):
            b_min = self._min_trade_rate_for_portfolio_constraints(estimators, 0.0, w_cand, aim_active)
            w_cand = (1.0 - b_min) * w_cand + b_min * aim_active

        seg_rate, extra_rel = self._cap_trade_rate_for_max_turnover(
            1.0, prev_active, prev_feas, w_cand, dropped_to, has_prev, orig_max_to, estimators["as_of"]
        )
        w_out = (1.0 - seg_rate) * prev_feas + seg_rate * w_cand
        gap_tot = float(np.sum(np.abs(aim_active - prev_feas)))
        closed_tot = float(np.sum(np.abs(w_out - prev_feas)))
        a_eff_avg = float(np.clip(closed_tot / gap_tot, 0.0, 1.0)) if gap_tot > 1e-12 else float(self.trade_rate_)
        return w_out, a_eff_avg, extra_rel

    def _heterogeneous_partial_step(
        self,
        estimators: Dict[str, Any],
        active_assets: list,
        prev_active: np.ndarray,
        prev_feas: np.ndarray,
        aim_active: np.ndarray,
        lb: Union[float, np.ndarray],
        ub: Union[float, np.ndarray],
        dropped_to: float,
        has_prev: bool,
        orig_max_to: Optional[float],
        leverage: float = 1.0,
    ) -> Tuple[np.ndarray, float, Dict[str, float]]:
        """Compute liquidity-scaled per-asset Riccati partial adjustment when ``asset_tcost_scale`` is set."""
        n_step = self.bars_per_step
        scales = self.asset_tcost_scale.reindex(active_assets).fillna(1.0).clip(lower=1e-4).to_numpy(dtype=float)
        a_vec = np.array(
            [
                self.compute_optimal_trade_rate(
                    self.risk_aversion, (self.tcost_aversion * float(sc)) / n_step, self.discount_factor ** n_step
                )
                for sc in scales
            ],
            dtype=float,
        )
        self.asset_trade_rates_ = pd.Series(a_vec, index=active_assets, name="asset_trade_rate")
        w_raw = (1.0 - a_vec) * prev_feas + a_vec * aim_active
        if self.vol_target is None:
            lev = float(leverage) if float(leverage) > 0.0 else 1.0
            proj_unlev = self._project_prev_to_feasible(w_raw / lev, lb, ub, aim_w=aim_active / lev)
            w_cand = (proj_unlev * lev) if proj_unlev is not None else aim_active.copy()
        else:
            w_cand = w_raw

        # Ensure mandate constraints hold by blending w_cand toward aim_active if needed
        if self.vol_target is None and self._portfolio_constraint_violations(estimators, w_cand):
            b_min = self._min_trade_rate_for_portfolio_constraints(estimators, 0.0, w_cand, aim_active)
            w_cand = (1.0 - b_min) * w_cand + b_min * aim_active

        # Enforce max_turnover along the segment from prev_feas to w_cand
        seg_rate, extra_rel = self._cap_trade_rate_for_max_turnover(
            1.0, prev_active, prev_feas, w_cand, dropped_to, has_prev, orig_max_to, estimators["as_of"]
        )
        w_out = (1.0 - seg_rate) * prev_feas + seg_rate * w_cand
        gap_tot = float(np.sum(np.abs(aim_active - prev_feas)))
        closed_tot = float(np.sum(np.abs(w_out - prev_feas)))
        a_eff_avg = float(np.clip(closed_tot / gap_tot, 0.0, 1.0)) if gap_tot > 1e-12 else float(np.mean(a_vec))
        return w_out, a_eff_avg, extra_rel

    def _compute_weights(
        self,
        estimators: Dict[str, Any],
        signals: Optional[Union[pd.Series, pd.DataFrame]],
        current_weights: Optional[pd.Series],
    ) -> pd.Series:
        if self._computing_aim_only:
            return super()._compute_weights(estimators, signals, current_weights=current_weights)

        import copy

        self.asset_trade_rates_ = None
        self.modal_trade_rates_ = None
        self.modal_horizons_ = None
        self.modal_eigenvalues_ = None
        self.trade_operator_ = None
        a_op_nc: Optional[np.ndarray] = None
        lam_step_nc: Optional[np.ndarray] = None
        bellman_qp_nc: Optional[Dict[str, Any]] = None
        eff_ra_nc: float = float(self.risk_aversion)
        has_noncomm = self.impact_matrix is not None

        if has_noncomm:
            attenuated_sig, bellman_qp_nc, a_op_nc, lam_step_nc, eff_ra_nc = (
                self._prepare_noncommuting_impact(estimators, signals)
            )
            a_rate = self.trade_rate_
        else:
            a_rate = self._step_trade_rate()
            self.trade_rate_ = a_rate
            attenuated_sig = self._attenuate_signals(estimators, signals)

        has_het = has_noncomm or (self.asset_tcost_scale is not None)
        orig_max_to = self.max_turnover
        orig_ic = self.ic
        orig_psi = float(getattr(self, "eigen_exponent", 1.0))
        orig_ra = float(self.risk_aversion)
        aim_prev = (
            current_weights
            if (
                not has_noncomm
                and (
                    self.buy_cost is not None
                    or self.sell_cost is not None
                    or getattr(self, "market_impact", None) is not None
                    or (a_rate >= 1.0 - 1e-14 and orig_max_to is not None and not has_het)
                )
            )
            else None
        )
        use_inner_max_to = orig_max_to if (a_rate >= 1.0 - 1e-14 and not has_het) else None
        self.max_turnover = use_inner_max_to
        if has_noncomm:
            self.ic = None
            self.eigen_exponent = 1.0
            self.risk_aversion = eff_ra_nc
        try:
            w_aim_series = super()._compute_weights(estimators, attenuated_sig, current_weights=aim_prev)
        finally:
            self.max_turnover = orig_max_to
            self.ic = orig_ic
            self.eigen_exponent = orig_psi
            self.risk_aversion = orig_ra

        self.aim_weights_ = w_aim_series.copy()
        self.aim_diagnostics_ = copy.deepcopy(self.diagnostics_)
        aim_solution = copy.deepcopy(self._solution)

        if current_weights is None or (a_rate >= 1.0 - 1e-14 and not has_het):
            self.effective_trade_rate_ = a_rate
            self._update_gp_diagnostics(estimators, w_aim_series, current_weights, a_eff=a_rate)
            return w_aim_series

        out_assets = list(w_aim_series.index)
        active_assets = list(estimators["assets"])
        prev_active = (
            pd.to_numeric(current_weights, errors="coerce")
            .reindex(active_assets)
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        outside = (
            current_weights.drop(index=active_assets, errors="ignore")
            .astype(float)
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )
        dropped_to = 0.5 * float(outside.abs().sum())
        has_prev = (float(np.abs(prev_active).sum()) + 2.0 * dropped_to) > 1e-10

        aim_active = w_aim_series.reindex(active_assets).fillna(0.0).to_numpy(dtype=float)
        lb, ub = (
            self._asset_bound_vectors(active_assets)
            if getattr(self, "asset_bounds", None)
            else self._effective_bounds(len(active_assets))
        )
        prev_feas = self._project_prev_to_feasible(prev_active, lb, ub, aim_w=aim_active)
        if prev_feas is None:
            self.effective_trade_rate_ = 1.0
            self._update_gp_diagnostics(estimators, w_aim_series, current_weights, a_eff=1.0)
            return w_aim_series

        if has_noncomm and bellman_qp_nc is not None:
            # Exact 1-step Bellman dynamic programming SOCP/QP directly over traded weights w_t in C
            mu_bellman_nc = self._build_bellman_linear_target(bellman_qp_nc, aim_active)
            estimators["_bellman_qp"] = bellman_qp_nc
            self.ic = None
            self.eigen_exponent = 1.0
            self.risk_aversion = eff_ra_nc
            try:
                w_bellman = super()._compute_weights(estimators, mu_bellman_nc, current_weights=current_weights)
                bellman_relaxed = dict(self.diagnostics_.get("relaxed") or {})
            finally:
                estimators.pop("_bellman_qp", None)
                self.ic = orig_ic
                self.eigen_exponent = orig_psi
                self.risk_aversion = orig_ra
                self._solution = aim_solution
            w_act = w_bellman.reindex(active_assets).fillna(0.0).to_numpy(dtype=float)
            gap_tot = float(np.sum(np.abs(aim_active - prev_active)))
            closed_tot = float(np.sum(np.abs(w_act - prev_active)))
            a_eff = float(np.clip(closed_tot / gap_tot, 0.0, 1.0)) if gap_tot > 1e-12 else float(self.trade_rate_)
            self.effective_trade_rate_ = a_eff
            blended = w_bellman.reindex(out_assets, fill_value=0.0)
            self._update_gp_diagnostics(estimators, blended, current_weights, a_eff=a_eff, extra_relaxed=bellman_relaxed)
            return blended

        if self.asset_tcost_scale is not None:
            w_step, a_eff, extra_rel = self._heterogeneous_partial_step(
                estimators, active_assets, prev_active, prev_feas, aim_active, lb, ub, dropped_to, has_prev, orig_max_to
            )
            self.effective_trade_rate_ = a_eff
            blended = pd.Series(w_step, index=active_assets, dtype=float).reindex(out_assets, fill_value=0.0)
            self._update_gp_diagnostics(estimators, blended, current_weights, a_eff=a_eff, extra_relaxed=extra_rel)
            return blended

        a_target = self._min_trade_rate_for_portfolio_constraints(estimators, a_rate, prev_feas, aim_active)
        a_eff, extra_rel = self._cap_trade_rate_for_max_turnover(
            a_target, prev_active, prev_feas, aim_active, dropped_to, has_prev, orig_max_to, estimators["as_of"]
        )
        self.effective_trade_rate_ = a_eff
        blended = pd.Series(
            (1.0 - a_eff) * prev_feas + a_eff * aim_active, index=active_assets, dtype=float
        ).reindex(out_assets, fill_value=0.0)
        self._update_gp_diagnostics(estimators, blended, current_weights, a_eff=a_eff, extra_relaxed=extra_rel)
        return blended

    def transform(
        self,
        signals: Optional[Union[pd.Series, pd.DataFrame]] = None,
        current_weights: Optional[pd.Series] = None,
    ) -> pd.Series:
        if not self._is_fitted:
            raise RuntimeError(f"{self.name} must be fitted before transformation.")

        import copy

        self.asset_trade_rates_ = None
        self.modal_trade_rates_ = None
        self.modal_horizons_ = None
        self.modal_eigenvalues_ = None
        self.trade_operator_ = None
        a_op_nc: Optional[np.ndarray] = None
        lam_step_nc: Optional[np.ndarray] = None
        bellman_qp_nc: Optional[Dict[str, Any]] = None
        eff_ra_nc: float = float(self.risk_aversion)
        has_noncomm = self.impact_matrix is not None

        if has_noncomm:
            attenuated_sig, bellman_qp_nc, a_op_nc, lam_step_nc, eff_ra_nc = (
                self._prepare_noncommuting_impact(self.estimators, signals)
            )
            a_rate = self.trade_rate_
        else:
            a_rate = self._step_trade_rate()
            self.trade_rate_ = a_rate
            attenuated_sig = self._attenuate_signals(self.estimators, signals)

        has_het = has_noncomm or (self.asset_tcost_scale is not None)
        orig_max_to = self.max_turnover
        orig_ic = self.ic
        orig_psi = float(getattr(self, "eigen_exponent", 1.0))
        orig_ra = float(self.risk_aversion)
        aim_prev = (
            current_weights
            if (
                not has_noncomm
                and (
                    self.buy_cost is not None
                    or self.sell_cost is not None
                    or getattr(self, "market_impact", None) is not None
                    or (a_rate >= 1.0 - 1e-14 and orig_max_to is not None and not has_het)
                )
            )
            else None
        )
        use_inner_max_to = orig_max_to if (a_rate >= 1.0 - 1e-14 and not has_het) else None
        self.max_turnover = use_inner_max_to
        if has_noncomm:
            self.ic = None
            self.eigen_exponent = 1.0
            self.risk_aversion = eff_ra_nc
        self._computing_aim_only = True
        try:
            w_aim_final = super().transform(signals=attenuated_sig, current_weights=aim_prev)
        finally:
            self._computing_aim_only = False
            self.max_turnover = orig_max_to
            self.ic = orig_ic
            self.eigen_exponent = orig_psi
            self.risk_aversion = orig_ra

        self.aim_weights_ = w_aim_final.copy()
        self.aim_diagnostics_ = copy.deepcopy(self.diagnostics_)
        aim_solution = copy.deepcopy(self._solution)

        if current_weights is None or (a_rate >= 1.0 - 1e-14 and not has_het):
            self.effective_trade_rate_ = a_rate
            self._update_gp_diagnostics(self.estimators, w_aim_final, current_weights, a_eff=a_rate)
            self._refresh_post_transform_diagnostics(w_aim_final)
            return w_aim_final

        out_assets = list(w_aim_final.index)
        active_assets = list(self.estimators["assets"])
        n_active = len(active_assets)
        prev_active = (
            pd.to_numeric(current_weights, errors="coerce")
            .reindex(active_assets)
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        outside = (
            current_weights.drop(index=active_assets, errors="ignore")
            .astype(float)
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )
        dropped_to = 0.5 * float(outside.abs().sum())
        has_prev = (float(np.abs(prev_active).sum()) + 2.0 * dropped_to) > 1e-10
        aim_active = w_aim_final.reindex(active_assets).fillna(0.0).to_numpy(dtype=float)

        lev = float(self.leverage) if float(self.leverage) > 0.0 else 1.0
        lb, ub = (
            self._asset_bound_vectors(active_assets)
            if getattr(self, "asset_bounds", None)
            else self._effective_bounds(n_active)
        )
        if self.vol_target is not None:
            if float(np.sum(np.abs(prev_active))) <= 1e-8:
                if not self.dollar_neutral and self.fully_invested and abs(self.budget) > 1e-12:
                    self.effective_trade_rate_ = 1.0
                    self._update_gp_diagnostics(self.estimators, w_aim_final, current_weights, a_eff=1.0)
                    self._refresh_post_transform_diagnostics(w_aim_final)
                    return w_aim_final
                prev_feas_post = np.zeros(n_active, dtype=float)
            elif self.dollar_neutral:
                prev_feas_post = prev_active - float(np.mean(prev_active))
            elif self.min_weight >= 0.0:
                prev_feas_post = np.maximum(prev_active, 0.0)
            else:
                prev_feas_post = prev_active
        else:
            prev_unlev = self._project_prev_to_feasible(prev_active / lev, lb, ub, aim_w=aim_active / lev)
            if prev_unlev is None:
                self.effective_trade_rate_ = 1.0
                self._update_gp_diagnostics(self.estimators, w_aim_final, current_weights, a_eff=1.0)
                self._refresh_post_transform_diagnostics(w_aim_final)
                return w_aim_final
            prev_feas_post = prev_unlev * lev

        if has_noncomm and self.vol_target is None and bellman_qp_nc is not None:
            # Exact 1-step Bellman dynamic programming SOCP/QP directly over traded weights w_t in C
            prev_unlev_ser = current_weights / lev if abs(lev - 1.0) > 1e-12 else current_weights
            mu_bellman_nc = self._build_bellman_linear_target(bellman_qp_nc, aim_active / lev)
            self.estimators["_bellman_qp"] = bellman_qp_nc
            self.ic = None
            self.eigen_exponent = 1.0
            self.risk_aversion = eff_ra_nc
            self._computing_aim_only = True
            try:
                w_new = super().transform(signals=mu_bellman_nc, current_weights=prev_unlev_ser)
                bellman_relaxed = dict(self.diagnostics_.get("relaxed") or {})
            finally:
                self._computing_aim_only = False
                self.estimators.pop("_bellman_qp", None)
                self.ic = orig_ic
                self.eigen_exponent = orig_psi
                self.risk_aversion = orig_ra
                self._solution = aim_solution
            w_act = w_new.reindex(active_assets).fillna(0.0).to_numpy(dtype=float)
            gap_tot = float(np.sum(np.abs(aim_active - prev_active)))
            closed_tot = float(np.sum(np.abs(w_act - prev_active)))
            a_eff = float(np.clip(closed_tot / gap_tot, 0.0, 1.0)) if gap_tot > 1e-12 else float(self.trade_rate_)
            self.effective_trade_rate_ = a_eff
            w_new = w_new.reindex(out_assets, fill_value=0.0)
            self._update_gp_diagnostics(self.estimators, w_new, current_weights, a_eff=a_eff, extra_relaxed=bellman_relaxed)
            self._refresh_post_transform_diagnostics(w_new)
            return w_new

        if has_noncomm and a_op_nc is not None and lam_step_nc is not None:
            w_step, a_eff, extra_rel = self._noncommuting_partial_step(
                self.estimators,
                active_assets,
                a_op_nc,
                lam_step_nc,
                prev_active,
                prev_feas_post,
                aim_active,
                lb,
                ub,
                dropped_to,
                has_prev,
                orig_max_to,
                leverage=lev,
            )
            self.effective_trade_rate_ = a_eff
            w_new = pd.Series(w_step, index=active_assets, dtype=float).reindex(out_assets, fill_value=0.0)
            self._update_gp_diagnostics(self.estimators, w_new, current_weights, a_eff=a_eff, extra_relaxed=extra_rel)
            self._refresh_post_transform_diagnostics(w_new)
            return w_new

        if self.asset_tcost_scale is not None:
            w_step, a_eff, extra_rel = self._heterogeneous_partial_step(
                self.estimators,
                active_assets,
                prev_active,
                prev_feas_post,
                aim_active,
                lb,
                ub,
                dropped_to,
                has_prev,
                orig_max_to,
                leverage=lev,
            )
            self.effective_trade_rate_ = a_eff
            w_new = pd.Series(w_step, index=active_assets, dtype=float).reindex(out_assets, fill_value=0.0)
            self._update_gp_diagnostics(self.estimators, w_new, current_weights, a_eff=a_eff, extra_relaxed=extra_rel)
            self._refresh_post_transform_diagnostics(w_new)
            return w_new

        a_target = self._min_trade_rate_for_portfolio_constraints(self.estimators, a_rate, prev_feas_post, aim_active)
        a_eff, extra_rel = self._cap_trade_rate_for_max_turnover(
            a_target, prev_active, prev_feas_post, aim_active, dropped_to, has_prev, orig_max_to, self.estimators["as_of"]
        )
        self.effective_trade_rate_ = a_eff
        w_new = pd.Series(
            (1.0 - a_eff) * prev_feas_post + a_eff * aim_active,
            index=active_assets,
            dtype=float,
        ).reindex(out_assets, fill_value=0.0)
        self._update_gp_diagnostics(self.estimators, w_new, current_weights, a_eff=a_eff, extra_relaxed=extra_rel)
        self._refresh_post_transform_diagnostics(w_new)
        return w_new



