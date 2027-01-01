"""
Boyd, Moehle, Kochenderfer & Ang (2021) Two-Pass Convex Tax-Lot Loss-Harvesting and
30-Day IRS §1091 Wash-Sale-Aware Portfolio Optimizer.

Reference
---------
* Moehle, N., Kochenderfer, M. J., Boyd, S., & Ang, A. (2021).
  "Tax-Aware Portfolio Construction via Convex Optimization."
  *Journal of Optimization Theory and Applications* (arXiv:2008.04985).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import cvxpy as cp
import numpy as np
import pandas as pd

from factorlab.portfolio.optimization.constrained_mvo import ConstrainedMeanVarianceOptimizer

__all__ = [
    "TaxLot",
    "parse_tax_lots",
    "compute_wash_sale_bounds",
    "TaxAwarePortfolioOptimizer",
]


@dataclass(frozen=True)
class TaxLot:
    """One tax lot of a security held in a taxable account."""

    asset: str
    shares: float
    cost_basis: float
    acquired_date: pd.Timestamp
    lot_id: str = ""


def parse_tax_lots(source: Union[str, Path, pd.DataFrame, Iterable[TaxLot]]) -> List[TaxLot]:
    """
    Parse tax lots from a CSV path, DataFrame, or iterable of :class:`TaxLot`.

    Accepted columns (case-insensitive):
      - ``ticker`` / ``symbol`` / ``asset``
      - ``shares`` / ``quantity``
      - ``cost_basis`` / ``basis`` / ``purchase_price`` (per-share cost basis)
      - ``acquired_date`` / ``acquired`` / ``open_date`` / ``purchase_date``
      - optional ``lot_id`` / ``id``
    """
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.is_file():
            raise FileNotFoundError(f"Tax-lots file not found: {source}")
        df = pd.read_csv(p)
    elif isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        items = list(source)
        if all(isinstance(x, TaxLot) for x in items):
            return [
                TaxLot(
                    asset=str(x.asset).strip().upper(),
                    shares=float(x.shares),
                    cost_basis=float(x.cost_basis),
                    acquired_date=pd.Timestamp(x.acquired_date),
                    lot_id=str(x.lot_id or f"{str(x.asset).strip().upper()}_{idx}"),
                )
                for idx, x in enumerate(items)
                if float(x.shares) > 1e-12
            ]
        raise TypeError("source must be a CSV path, DataFrame, or iterable of TaxLot.")

    if df.empty:
        return []
    cmap = {str(c).strip().lower(): c for c in df.columns}

    def _col(*names: str) -> Optional[str]:
        for n in names:
            if n in cmap:
                return cmap[n]
        return None

    c_asset = _col("asset", "ticker", "symbol")
    c_sh = _col("shares", "quantity", "qty")
    c_basis = _col("cost_basis", "basis", "purchase_price", "avg_cost")
    c_dt = _col("acquired_date", "acquired", "open_date", "purchase_date", "date")
    c_id = _col("lot_id", "id")

    if c_asset is None or c_sh is None or c_basis is None or c_dt is None:
        raise ValueError(
            "Tax lots table must include asset/ticker, shares/quantity, cost_basis/basis, and acquired_date columns."
        )

    lots: List[TaxLot] = []
    for idx, row in df.iterrows():
        sh = float(pd.to_numeric(row[c_sh], errors="coerce"))
        basis = float(pd.to_numeric(row[c_basis], errors="coerce"))
        dt = pd.to_datetime(row[c_dt], errors="coerce")
        sym = str(row[c_asset]).strip().upper()
        if not sym or sym == "NAN" or not np.isfinite(sh) or sh <= 1e-12 or not np.isfinite(basis) or basis < 0.0 or pd.isna(dt):
            continue
        lid = str(row[c_id]).strip() if (c_id is not None and pd.notna(row[c_id])) else f"{sym}_L{len(lots) + 1}"
        lots.append(TaxLot(asset=sym, shares=sh, cost_basis=basis, acquired_date=pd.Timestamp(dt), lot_id=lid))
    return lots


def compute_wash_sale_bounds(
    tax_lots: Sequence[TaxLot],
    as_of: Any,
    recent_trades: Optional[pd.DataFrame] = None,
    wash_window_days: int = 30,
) -> Dict[str, Any]:
    """
    Evaluate IRS §1091 30-day wash-sale constraints as of ``as_of``.

    Returns
    -------
    dict
        ``buy_blocked`` : set of assets with a realized-loss sale within the past ``wash_window_days``
            calendar days (new purchases today would trigger a retroactive wash sale).
        ``tainted_shares`` : dict mapping asset -> shares acquired within the past ``wash_window_days``
            calendar days (selling older underwater lots while retaining these recently acquired shares
            disallows up to ``tainted_shares[asset]`` of harvested losses).
    """
    as_of_ts = pd.Timestamp(as_of)
    win = max(int(wash_window_days), 0)
    cutoff = as_of_ts - pd.Timedelta(days=win)

    buy_blocked: set[str] = set()
    tainted_shares: Dict[str, float] = {}

    lots_by_sym: Dict[str, List[TaxLot]] = {}
    for lot in tax_lots:
        if float(lot.shares) > 1e-12:
            sym = str(lot.asset).strip().upper()
            lots_by_sym.setdefault(sym, []).append(lot)

    for sym, sym_lots in lots_by_sym.items():
        has_older_lot = any(pd.Timestamp(lt.acquired_date) < cutoff for lt in sym_lots)
        if has_older_lot:
            recent_sh = sum(
                float(lt.shares)
                for lt in sym_lots
                if cutoff <= pd.Timestamp(lt.acquired_date) <= as_of_ts
            )
            if recent_sh > 1e-12:
                tainted_shares[sym] = tainted_shares.get(sym, 0.0) + recent_sh

    if isinstance(recent_trades, pd.DataFrame) and not recent_trades.empty:
        cmap = {str(c).strip().lower(): c for c in recent_trades.columns}
        c_dt = cmap.get("date") or cmap.get("trade_date")
        c_sym = cmap.get("asset") or cmap.get("ticker") or cmap.get("symbol")
        c_act = cmap.get("action") or cmap.get("side")
        c_sh = cmap.get("shares") or cmap.get("quantity")
        c_gain = cmap.get("realized_gain") or cmap.get("gain") or cmap.get("pnl")
        if c_dt is not None and c_sym is not None and c_act is not None:
            dts = pd.to_datetime(recent_trades[c_dt], errors="coerce")
            in_win = (dts >= cutoff) & (dts <= as_of_ts)
            sub = recent_trades.loc[in_win]
            for _, r in sub.iterrows():
                sym = str(r[c_sym]).strip().upper()
                act = str(r[c_act]).strip().upper()
                sh = abs(float(pd.to_numeric(r[c_sh], errors="coerce"))) if c_sh is not None else 0.0
                gain = float(pd.to_numeric(r[c_gain], errors="coerce")) if c_gain is not None else np.nan
                if act in ("SELL", "S") and (np.isnan(gain) or gain < -1e-6):
                    buy_blocked.add(sym)
                elif act in ("BUY", "B") and np.isfinite(sh) and sh > 1e-12:
                    tainted_shares[sym] = tainted_shares.get(sym, 0.0) + sh

    return {
        "buy_blocked": buy_blocked,
        "tainted_shares": tainted_shares,
        "window_days": win,
        "as_of": as_of_ts,
    }


class TaxAwarePortfolioOptimizer(ConstrainedMeanVarianceOptimizer):
    """
    Moehle, Kochenderfer, Boyd & Ang (2021) Two-Pass Convex Tax-Lot Portfolio Optimizer.

    Jointly optimizes expected active return, multi-factor risk (or benchmark tracking error),
    proportional transaction/FTT costs, 30-day IRS §1091 wash-sale restrictions, capital-gains
    tax deferral on appreciated lots, and active tax-loss harvesting on underwater lots without
    mixed-integer programming:

      1. **Pass 1 (Exact Convex Lower-Envelope Relaxation):** Replaces the non-convex wash-sale
         kink at ``w_i = w_{i, curr}`` on assets carrying underwater lots with its exact analytical
         convex hull on ``[0, max_weight_i]``, borrowing full covariance curvature from the risk
         model to decide whether each asset should be a net harvest/sell candidate
         (``w_i <= w_{i, curr}``) or a hold/buy candidate (``w_i >= w_{i, curr}``, zero same-day
         loss harvesting).
      2. **Pass 2 (Direction-Locked Exact Lot-Level Convex QP/SOCP):** Solves the exact lot-ordered
         piecewise-linear convex tax program over individual lot sell variables ``u_{i, l}`` with
         zero same-day wash sales, producing both optimal target weights and lot-specific share
         disposal instructions (``lot_trades_``).
    """

    def __init__(
        self,
        risk_aversion: float = 2.5,
        short_term_tax_rate: float = 0.37,
        long_term_tax_rate: float = 0.20,
        long_term_days: int = 365,
        tax_aversion: float = 1.0,
        wash_sale_window_days: int = 30,
        **kwargs: Any,
    ):
        if not (0.0 <= float(short_term_tax_rate) < 1.0) or not (0.0 <= float(long_term_tax_rate) < 1.0):
            raise ValueError("short_term_tax_rate and long_term_tax_rate must lie in [0.0, 1.0).")
        if int(long_term_days) < 0 or int(wash_sale_window_days) < 0:
            raise ValueError("long_term_days and wash_sale_window_days must be >= 0.")
        if float(tax_aversion) < 0.0 or not np.isfinite(float(tax_aversion)):
            raise ValueError("tax_aversion must be finite and >= 0.0.")

        super().__init__(risk_aversion=risk_aversion, **kwargs)
        self.name = "TaxAwarePortfolioOptimizer"
        self.description = (
            "Moehle, Kochenderfer, Boyd & Ang (2021) two-pass convex tax-lot & wash-sale portfolio optimizer."
        )
        self.short_term_tax_rate = float(short_term_tax_rate)
        self.long_term_tax_rate = float(long_term_tax_rate)
        self.long_term_days = int(long_term_days)
        self.tax_aversion = float(tax_aversion)
        self.wash_sale_window_days = int(wash_sale_window_days)

        self.lot_trades_: pd.DataFrame = pd.DataFrame()
        self.tax_summary_: Dict[str, Any] = {}

    def optimize_with_lots(
        self,
        signals: Union[pd.Series, Mapping[str, float]],
        tax_lots: Union[str, Path, pd.DataFrame, Iterable[TaxLot]],
        prices: Union[pd.Series, Mapping[str, float]],
        as_of: Optional[Any] = None,
        capital: Optional[float] = None,
        cash: float = 0.0,
        recent_trades: Optional[pd.DataFrame] = None,
    ) -> pd.Series:
        """
        Solve the two-pass convex tax-aware portfolio problem from explicit ``tax_lots`` and ``prices``.
        """
        if not self._is_fitted:
            raise RuntimeError(f"{self.name} must be fitted before calling optimize_with_lots.")

        est = self.estimators
        assets = list(est["assets"])
        n_assets = len(assets)
        eval_dt = pd.Timestamp(as_of if as_of is not None else est["as_of"])
        px_s = pd.Series(prices, dtype=float).reindex(assets)
        if (px_s.isna() | (px_s <= 0.0)).any():
            bad = list(px_s.index[px_s.isna() | (px_s <= 0.0)])
            raise ValueError(f"Positive prices are required for all active assets; missing/invalid: {bad}.")

        lots = [lt for lt in parse_tax_lots(tax_lots) if lt.asset in set(assets)]
        wash_info = compute_wash_sale_bounds(
            lots, as_of=eval_dt, recent_trades=recent_trades, wash_window_days=self.wash_sale_window_days
        )
        buy_blocked: set[str] = set(wash_info["buy_blocked"])
        tainted_sh_map: Dict[str, float] = dict(wash_info["tainted_shares"])

        # Compute total account NAV from lots + cash (or explicit capital)
        lot_mkt_val = sum(float(lt.shares) * float(px_s.loc[lt.asset]) for lt in lots)
        nav = float(capital) if (capital is not None and float(capital) > 0.0) else (lot_mkt_val + float(cash))
        if nav <= 0.0:
            raise ValueError(f"Account NAV must be strictly positive, got {nav}.")

        # Organize lots per asset sorted in optimal HIFO / tax-minimization order (most negative tax impact first)
        asset_lots: Dict[str, List[Dict[str, Any]]] = {a: [] for a in assets}
        for lt in lots:
            px_i = float(px_s.loc[lt.asset])
            days_held = int((eval_dt - pd.Timestamp(lt.acquired_date)).days)
            is_lt = days_held > self.long_term_days
            rate = self.long_term_tax_rate if is_lt else self.short_term_tax_rate
            w_lot = (float(lt.shares) * px_i) / nav
            # Tax paid per unit weight sold: negative when underwater (tax-loss harvesting credit!)
            raw_unit_tax = rate * ((px_i - float(lt.cost_basis)) / px_i)
            asset_lots[lt.asset].append(
                {
                    "lot": lt,
                    "days_held": days_held,
                    "term": "LT" if is_lt else "ST",
                    "tax_rate": rate,
                    "weight": w_lot,
                    "raw_unit_tax": raw_unit_tax,
                    "price": px_i,
                }
            )

        # Apply 30-day replacement-share wash-sale disallowance on partial loss harvesting:
        # up to tainted_shares[a] of underwater lot sales cannot claim a tax-loss credit.
        for a in assets:
            entries = sorted(asset_lots[a], key=lambda d: (d["raw_unit_tax"], -d["lot"].cost_basis))
            taint_rem_w = (float(tainted_sh_map.get(a, 0.0)) * float(px_s.loc[a])) / nav
            split_entries: List[Dict[str, Any]] = []
            for ent in entries:
                if ent["raw_unit_tax"] < -1e-12 and taint_rem_w > 1e-12:
                    # Recently acquired lot itself or older underwater lot tainted by recent purchase
                    disallow_w = min(ent["weight"], taint_rem_w)
                    taint_rem_w -= disallow_w
                    clean_w = ent["weight"] - disallow_w
                    if clean_w > 1e-12:
                        c_ent = dict(ent, weight=clean_w, eff_unit_tax=ent["raw_unit_tax"], wash_tainted=False)
                        split_entries.append(c_ent)
                    if disallow_w > 1e-12:
                        d_ent = dict(ent, weight=disallow_w, eff_unit_tax=0.0, wash_tainted=True)
                        split_entries.append(d_ent)
                else:
                    split_entries.append(dict(ent, eff_unit_tax=ent["raw_unit_tax"], wash_tainted=False))
            # Resort by effective unit tax so piecewise-linear cumulative tax curve on sells is strictly convex!
            asset_lots[a] = sorted(split_entries, key=lambda d: (d["eff_unit_tax"], d["raw_unit_tax"]))

        w_curr = np.array([sum(d["weight"] for d in asset_lots[a]) for a in assets], dtype=float)

        # Expected returns vector (matching ConstrainedMeanVarianceOptimizer scaling)
        sig_s = pd.Series(signals, dtype=float).reindex(assets).fillna(0.0)
        if self.ic is not None:
            vols = self._score_volatility(est, specific=False)
            mu_vec = float(self.ic) * vols * sig_s.to_numpy(dtype=float)
        else:
            mu_vec = sig_s.to_numpy(dtype=float)

        # Covariance / risk matrix and benchmark
        cov_mat = self._regularize_cov_matrix(est["cov_matrix_np"])
        cov_sym = 0.5 * (cov_mat + cov_mat.T)
        evals_c, evecs_c = np.linalg.eigh(cov_sym)
        cov_sqrt_t = (evecs_c * np.sqrt(np.maximum(evals_c, 1e-14))).T  # ||cov_sqrt_t @ x||_2^2 = x' Sigma x

        bench = np.zeros(n_assets, dtype=float)
        if self.benchmark is not None:
            raw_b = (
                pd.Series(1.0, index=assets)
                if isinstance(self.benchmark, str)
                else self._by_asset(self.benchmark, eval_dt, "benchmark weights").astype(float)
            )
            bench = raw_b.reindex(assets).fillna(0.0).to_numpy(dtype=float)
            if abs(float(bench.sum())) > 1e-12:
                bench = bench / float(bench.sum()) * float(self.budget)

        # Bounds & transaction costs (amortized over holding_period so units match 1-bar mu_vec and cov_sym)
        if getattr(self, "asset_bounds", None):
            lb_vec, ub_vec = self._asset_bound_vectors(assets)
            lb_arr = np.broadcast_to(np.asarray(lb_vec, dtype=float), (n_assets,)).copy()
            ub_arr = np.broadcast_to(np.asarray(ub_vec, dtype=float), (n_assets,)).copy()
        else:
            lb_s, ub_s = self._effective_bounds(n_assets)
            lb_arr = np.full(n_assets, float(lb_s), dtype=float)
            ub_arr = np.full(n_assets, float(ub_s), dtype=float)
        # Long-only taxable lot model requires lb >= 0 on held tax-lot positions
        lb_arr = np.maximum(lb_arr, 0.0)
        for idx_i, a in enumerate(assets):
            if a in buy_blocked:
                ub_arr[idx_i] = min(ub_arr[idx_i], w_curr[idx_i])
                lb_arr[idx_i] = min(lb_arr[idx_i], ub_arr[idx_i])
        if self.fully_invested and float(ub_arr.sum()) < float(self.budget) - 1e-9:
            ub_arr = np.maximum(ub_arr, w_curr)

        hp = max(float(getattr(self, "holding_period", 21.0) or 21.0), 1.0)
        buy_c = self._cost_vector(self.buy_cost, assets, eval_dt, "buy_cost")
        sell_c = self._cost_vector(self.sell_cost, assets, eval_dt, "sell_cost")
        buy_rate = ((buy_c if buy_c is not None else np.zeros(n_assets)) / hp) + float(self.turnover_penalty)
        sell_rate = ((sell_c if sell_c is not None else np.zeros(n_assets)) / hp) + float(self.turnover_penalty)
        tax_scale = float(self.tax_aversion) / hp

        def _mandate_constraints(w_var: cp.Variable) -> List[Any]:
            cons: List[Any] = [w_var >= lb_arr, w_var <= ub_arr]
            if self.fully_invested:
                cons.append(cp.sum(w_var) == float(self.budget))
            else:
                cons.append(cp.sum(w_var) <= float(self.budget))
            if self.max_active_weight is not None and self.benchmark is not None:
                maw = float(self.max_active_weight)
                cons.append(w_var - bench <= maw)
                cons.append(bench - w_var <= maw)
            if self.tracking_error is not None and self.benchmark is not None:
                te_1d = float(self.tracking_error) / np.sqrt(float(self.ann_factor))
                cons.append(cp.norm(cov_sqrt_t @ (w_var - bench), 2) <= te_1d)
            if self.max_volatility is not None:
                mv_1d = float(self.max_volatility) / np.sqrt(float(self.ann_factor))
                cons.append(cp.norm(cov_sqrt_t @ w_var, 2) <= mv_1d)
            if self.group_bounds and self.groups is not None and not isinstance(self.groups, Mapping):
                glab = self._by_asset(self.groups, eval_dt, "groups").reindex(assets)
                ref_g = bench if self.relative else np.zeros(n_assets, dtype=float)
                default_b = self.group_bounds.get("*")
                for g in pd.unique(glab.dropna()):
                    b_g = self.group_bounds.get(g, default_b)
                    if isinstance(b_g, tuple):
                        mask_g = (glab.to_numpy() == g).astype(float)
                        expr_g = mask_g @ (w_var - ref_g)
                        if np.isfinite(b_g[0]):
                            cons.append(expr_g >= float(b_g[0]))
                        if np.isfinite(b_g[1]):
                            cons.append(expr_g <= float(b_g[1]))
            return cons

        def _solve_problem(prob: cp.Problem) -> None:
            for s_name in ([self.solver] if self.solver else [cp.CLARABEL, cp.ECOS, cp.OSQP, cp.SCS]):
                if s_name is None:
                    continue
                try:
                    prob.solve(solver=s_name)
                    if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and prob.value is not None:
                        return
                except Exception:
                    continue
            prob.solve()

        # ---- PASS 1: Exact Convex Lower-Envelope Relaxation (Moehle, Kochenderfer, Boyd & Ang 2021, Sec. 3.2) ----
        w1 = cp.Variable(n_assets)
        b1 = cp.Variable(n_assets, nonneg=True)
        s1 = cp.Variable(n_assets, nonneg=True)
        cons1 = _mandate_constraints(w1) + [w1 - w_curr == b1 - s1]

        env_tax_terms: List[Any] = []
        has_underwater = np.zeros(n_assets, dtype=bool)
        for i, a in enumerate(assets):
            ents = asset_lots[a]
            if not ents:
                continue
            loss_ents = [d for d in ents if d["eff_unit_tax"] < -1e-12]
            gain_ents = [d for d in ents if d["eff_unit_tax"] >= -1e-12]
            w_loss = sum(d["weight"] for d in loss_ents)
            t_min = sum(d["eff_unit_tax"] * d["weight"] for d in loss_ents)  # <= 0
            w_keep = max(w_curr[i] - w_loss, 0.0)

            if w_loss > 1e-12 and ub_arr[i] > w_keep + 1e-12 and a not in buy_blocked:
                has_underwater[i] = True
                # Exact convex lower hull of f_i(w_i) on [0, ub_i]:
                # piecewise-linear max of supporting lines through (w_keep, t_min) -> (ub_i, 0) and gain-lot slopes!
                slope_right = (0.0 - t_min) / (ub_arr[i] - w_keep)  # >= 0
                epi_i = cp.Variable()
                cons1.append(epi_i >= t_min + slope_right * (w1[i] - w_keep))
                # Supporting hyperplanes on [0, w_keep] from cumulative gain-lot sales
                cum_w_prev = w_keep
                cum_t_prev = t_min
                for g_d in gain_ents:
                    gw = g_d["weight"]
                    gt = g_d["eff_unit_tax"]  # >= 0, so selling more increases tax as w_i decreases
                    if gw <= 1e-12:
                        continue
                    # On [cum_w_prev - gw, cum_w_prev], f_i(w) = cum_t_prev + gt * (cum_w_prev - w)
                    cons1.append(epi_i >= cum_t_prev + gt * (cum_w_prev - w1[i]))
                    cum_w_prev -= gw
                    cum_t_prev += gt * gw
                env_tax_terms.append(epi_i)
            else:
                # Already convex on [0, ub_i] (either no loss lots, or buy_blocked so ub_i == w_curr[i])
                u_i1 = cp.Variable(len(ents), nonneg=True)
                cons1.append(u_i1 <= np.array([d["weight"] for d in ents], dtype=float))
                cons1.append(cp.sum(u_i1) == s1[i])
                env_tax_terms.append(np.array([d["eff_unit_tax"] for d in ents], dtype=float) @ u_i1)

        x_risk1 = (w1 - bench) if (self.active_risk and self.benchmark is not None) else w1
        tcost1 = buy_rate @ b1 + sell_rate @ s1
        tax_obj1 = tax_scale * cp.sum(env_tax_terms) if env_tax_terms else 0.0
        obj1 = cp.Maximize(mu_vec @ w1 - float(self.risk_aversion) * cp.sum_squares(cov_sqrt_t @ x_risk1) - tcost1 - tax_obj1)
        prob1 = cp.Problem(obj1, cons1)
        _solve_problem(prob1)
        w1_val = np.asarray(w1.value, dtype=float) if w1.value is not None else w_curr.copy()

        # Direction assignment from Pass 1: net sell / harvest (b_i = 0) vs hold / buy (loss lots locked at 0)
        harvest_mode = np.zeros(n_assets, dtype=bool)
        for i, a in enumerate(assets):
            if a in buy_blocked:
                harvest_mode[i] = True
            elif has_underwater[i]:
                harvest_mode[i] = bool(w1_val[i] < w_curr[i] - 1e-6)

        # ---- PASS 2: Exact Direction-Locked Lot-Level Convex QP/SOCP (Zero Same-Day Wash Sales) ----
        w2 = cp.Variable(n_assets)
        b2 = cp.Variable(n_assets, nonneg=True)
        s2 = cp.Variable(n_assets, nonneg=True)
        cons2 = _mandate_constraints(w2) + [w2 - w_curr == b2 - s2]

        lot_vars: Dict[int, cp.Variable] = {}
        exact_tax_terms: List[Any] = []
        for i, a in enumerate(assets):
            ents = asset_lots[a]
            if not ents:
                cons2.append(s2[i] == 0.0)
                continue
            u_var = cp.Variable(len(ents), nonneg=True)
            lot_vars[i] = u_var
            w_caps_i = np.array([d["weight"] for d in ents], dtype=float)
            t_rates_i = np.array([d["eff_unit_tax"] for d in ents], dtype=float)
            cons2.append(u_var <= w_caps_i)
            cons2.append(cp.sum(u_var) == s2[i])

            if harvest_mode[i]:
                # Net seller / harvester: disallow buying on the same day to prevent same-day wash sale
                cons2.append(b2[i] == 0.0)
            elif has_underwater[i]:
                # Buyer / holder: disallow harvesting underwater lots while buying/holding
                for l_idx, d in enumerate(ents):
                    if d["eff_unit_tax"] < -1e-12:
                        cons2.append(u_var[l_idx] == 0.0)

            exact_tax_terms.append(t_rates_i @ u_var)

        x_risk2 = (w2 - bench) if (self.active_risk and self.benchmark is not None) else w2
        tcost2 = buy_rate @ b2 + sell_rate @ s2
        tax_obj2 = tax_scale * cp.sum(exact_tax_terms) if exact_tax_terms else 0.0
        obj2 = cp.Maximize(mu_vec @ w2 - float(self.risk_aversion) * cp.sum_squares(cov_sqrt_t @ x_risk2) - tcost2 - tax_obj2)
        prob2 = cp.Problem(obj2, cons2)
        _solve_problem(prob2)

        w_opt = np.asarray(w2.value, dtype=float) if w2.value is not None else w1_val
        w_opt = np.clip(w_opt, lb_arr, ub_arr)
        if self.fully_invested and abs(float(w_opt.sum()) - float(self.budget)) > 1e-7:
            w_opt = self._project_box_simplex(w_opt, float(self.budget), lb_arr, ub_arr)

        # Extract exact lot-by-lot disposal instructions & tax summary
        lot_rows: List[Dict[str, Any]] = []
        harvested_losses = 0.0
        realized_gains = 0.0
        total_tax_dollars = 0.0

        # Merge split entries of the same original lot_id back into one lot trade record
        for i, a in enumerate(assets):
            ents = asset_lots[a]
            if not ents:
                continue
            u_vals = (
                np.clip(np.asarray(lot_vars[i].value, dtype=float), 0.0, [d["weight"] for d in ents])
                if (i in lot_vars and lot_vars[i].value is not None)
                else np.zeros(len(ents), dtype=float)
            )
            by_lid: Dict[str, Dict[str, Any]] = {}
            for d, u_w in zip(ents, u_vals):
                lt: TaxLot = d["lot"]
                px_i = d["price"]
                sold_dollars = float(u_w) * nav
                sold_sh = sold_dollars / px_i if px_i > 0.0 else 0.0
                gain_dollars = sold_sh * (px_i - float(lt.cost_basis))
                # Effective tax impact accounts for wash-sale disallowance on tainted slices
                tax_dollars = float(u_w) * nav * float(d["eff_unit_tax"])
                rec = by_lid.get(lt.lot_id)
                if rec is None:
                    by_lid[lt.lot_id] = {
                        "lot_id": lt.lot_id,
                        "asset": a,
                        "acquired_date": lt.acquired_date.strftime("%Y-%m-%d"),
                        "days_held": int(d["days_held"]),
                        "term": d["term"],
                        "shares_held": float(lt.shares),
                        "shares_to_sell": sold_sh,
                        "price": px_i,
                        "cost_basis": float(lt.cost_basis),
                        "realized_gain": gain_dollars,
                        "tax_rate": float(d["tax_rate"]),
                        "tax_impact": tax_dollars,
                        "wash_sale_tainted": bool(d["wash_tainted"]),
                    }
                else:
                    rec["shares_to_sell"] += sold_sh
                    rec["realized_gain"] += gain_dollars
                    rec["tax_impact"] += tax_dollars
                    rec["wash_sale_tainted"] = bool(rec["wash_sale_tainted"] or d["wash_tainted"])

            for rec in by_lid.values():
                rec["shares_to_sell"] = min(float(rec["shares_to_sell"]), float(rec["shares_held"]))
                if rec["shares_to_sell"] > 1e-8:
                    if rec["realized_gain"] < 0.0:
                        harvested_losses += abs(float(rec["realized_gain"]))
                    else:
                        realized_gains += float(rec["realized_gain"])
                    total_tax_dollars += float(rec["tax_impact"])
                lot_rows.append(rec)

        self.lot_trades_ = pd.DataFrame(lot_rows)
        self.tax_summary_ = {
            "as_of": eval_dt.strftime("%Y-%m-%d"),
            "nav": nav,
            "harvested_losses": float(harvested_losses),
            "realized_gains": float(realized_gains),
            "net_realized_gain": float(realized_gains - harvested_losses),
            "net_tax_impact": float(total_tax_dollars),
            "net_tax_savings": float(-total_tax_dollars),
            "wash_sale_buy_blocked": sorted(buy_blocked),
            "wash_sale_tainted_assets": sorted(k for k, v in tainted_sh_map.items() if v > 1e-12),
            "n_lots_sold": int(sum(1 for r in lot_rows if r["shares_to_sell"] > 1e-8)),
        }
        out = pd.Series(w_opt, index=assets, name="target_weight", dtype=float)
        self.weights = out
        return out
