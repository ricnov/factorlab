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
        max_weight: float = 1.0,
        min_weight: float = 0.0,
        budget: float = 1.0,
        dollar_neutral: bool = False,
        fully_invested: bool = True,
        risk_estimator: str = "ledoit_wolf",
        solver: Optional[str] = None,
        bars_per_step: float = 1.0,
        signal_horizon: Optional[float] = None,
        **kwargs: Any,
    ):
        if float(tcost_aversion) < 0.0 or not np.isfinite(float(tcost_aversion)):
            raise ValueError(f"tcost_aversion must be finite and >= 0.0, got {tcost_aversion}.")
        if not (0.0 <= float(alpha_decay) <= 1.0):
            raise ValueError(f"alpha_decay must lie in [0.0, 1.0], got {alpha_decay}.")
        if not (0.0 < float(discount_factor) <= 1.0):
            raise ValueError(f"discount_factor must lie in (0.0, 1.0], got {discount_factor}.")
        if sleeve_decays is not None:
            for k_name, phi_k in sleeve_decays.items():
                if not (0.0 <= float(phi_k) <= 1.0):
                    raise ValueError(f"sleeve_decays[{k_name!r}] must lie in [0.0, 1.0], got {phi_k}.")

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
        self.name = "GarleanuPedersenOptimizer"
        self.description = (
            "Garleanu & Pedersen (2013) closed-form dynamic aim-portfolio optimizer under transaction costs."
        )
        self.tcost_aversion = float(tcost_aversion)
        self.alpha_decay = float(alpha_decay)
        self.discount_factor = float(discount_factor)
        self.sleeve_decays = dict(sleeve_decays) if sleeve_decays is not None else None
        self.bars_per_step = float(bars_per_step)
        self.signal_horizon = float(signal_horizon) if signal_horizon is not None else None

        self.trade_rate_: float = self._step_trade_rate()
        self.aim_multiplier_: float = self._sleeve_multiplier(self.alpha_decay)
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
        if signals is None:
            self.aim_multiplier_ = self._sleeve_multiplier(self.alpha_decay)
            self.sleeve_multipliers_ = {}
            return None
        if isinstance(signals, pd.DataFrame):
            combined = np.zeros(n_assets, dtype=float)
            mults = []
            s_map: Dict[str, float] = {}
            for col in signals.columns:
                phi_c = (
                    float(self.sleeve_decays[col])
                    if (self.sleeve_decays is not None and col in self.sleeve_decays)
                    else self.alpha_decay
                )
                m_c = self._sleeve_multiplier(phi_c)
                s_map[str(col)] = m_c
                mults.append(m_c)
                s_c = (
                    pd.to_numeric(signals[col], errors="coerce")
                    .reindex(asset_names)
                    .replace([np.inf, -np.inf], np.nan)
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                )
                combined = combined + m_c * s_c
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

    def _compute_weights(
        self,
        estimators: Dict[str, Any],
        signals: Optional[Union[pd.Series, pd.DataFrame]],
        current_weights: Optional[pd.Series],
    ) -> pd.Series:
        if self._computing_aim_only:
            return super()._compute_weights(estimators, signals, current_weights=current_weights)

        import copy

        a_rate = self._step_trade_rate()
        self.trade_rate_ = a_rate
        attenuated_sig = self._attenuate_signals(estimators, signals)

        orig_max_to = self.max_turnover
        aim_prev = (
            current_weights
            if (
                self.buy_cost is not None
                or self.sell_cost is not None
                or getattr(self, "market_impact", None) is not None
                or (a_rate >= 1.0 - 1e-14 and orig_max_to is not None)
            )
            else None
        )
        use_inner_max_to = orig_max_to if a_rate >= 1.0 - 1e-14 else None
        self.max_turnover = use_inner_max_to
        try:
            w_aim_series = super()._compute_weights(estimators, attenuated_sig, current_weights=aim_prev)
        finally:
            self.max_turnover = orig_max_to

        self.aim_weights_ = w_aim_series.copy()
        self.aim_diagnostics_ = copy.deepcopy(self.diagnostics_)

        if current_weights is None or a_rate >= 1.0 - 1e-14:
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

        a_rate = self._step_trade_rate()
        self.trade_rate_ = a_rate
        attenuated_sig = self._attenuate_signals(self.estimators, signals)

        orig_max_to = self.max_turnover
        aim_prev = (
            current_weights
            if (
                self.buy_cost is not None
                or self.sell_cost is not None
                or getattr(self, "market_impact", None) is not None
                or (a_rate >= 1.0 - 1e-14 and orig_max_to is not None)
            )
            else None
        )
        use_inner_max_to = orig_max_to if a_rate >= 1.0 - 1e-14 else None
        self.max_turnover = use_inner_max_to
        self._computing_aim_only = True
        try:
            w_aim_final = super().transform(signals=attenuated_sig, current_weights=aim_prev)
        finally:
            self._computing_aim_only = False
            self.max_turnover = orig_max_to

        self.aim_weights_ = w_aim_final.copy()
        self.aim_diagnostics_ = copy.deepcopy(self.diagnostics_)

        if current_weights is None or a_rate >= 1.0 - 1e-14:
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
            lev = float(self.leverage) if float(self.leverage) > 0.0 else 1.0
            lb, ub = (
                self._asset_bound_vectors(active_assets)
                if getattr(self, "asset_bounds", None)
                else self._effective_bounds(n_active)
            )
            prev_unlev = self._project_prev_to_feasible(prev_active / lev, lb, ub, aim_w=aim_active / lev)
            if prev_unlev is None:
                self.effective_trade_rate_ = 1.0
                self._update_gp_diagnostics(self.estimators, w_aim_final, current_weights, a_eff=1.0)
                self._refresh_post_transform_diagnostics(w_aim_final)
                return w_aim_final
            prev_feas_post = prev_unlev * lev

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


