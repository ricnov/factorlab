"""
Online Adaptive Conformal Inference (ACI) for Cross-Sectional Alpha Intervals and Cost-Hurdle Gating.

Implements Gibbs & Candès (2021, *NeurIPS*, "Adaptive Conformal Inference Under Distribution Shift")
tailored to multi-horizon quantitative return forecasting with:
  1. Strict ``horizon``-purged calibration (only forecasts matured on or before ``t - horizon`` enter
     date ``t``'s nonconformity pool and online step update — zero future return leakage).
  2. Heteroskedastic per-asset volatility normalization :math:`E_{s,i} = |R_{s,i} - \\hat{\\mu}_{s,i}| / \\sigma_{s,i}`,
     so prediction intervals widen immediately on high-volatility stocks and regimes while preserving
     distribution-free finite-sample coverage under heavy tails and volatility shifts.
  3. Transaction-cost-hurdle gating (:func:`conformal_cost_gate`), shrinking or abstaining on
     uncertain forecasts whose conformal prediction interval straddles the round-trip execution hurdle.

Reference
---------
* Gibbs, I., & Candès, E. (2021). "Adaptive Conformal Inference Under Distribution Shift."
  *Advances in Neural Information Processing Systems (NeurIPS)*, 34, 1660-1672.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, TypeVar, Union

import numpy as np
import pandas as pd
from scipy.stats import norm

__all__ = [
    "ConformalAlphaResult",
    "conformal_cost_gate",
    "AdaptiveConformalAlpha",
]

ArrayLikeT = TypeVar("ArrayLikeT", np.ndarray, pd.Series, pd.DataFrame)


@dataclass(frozen=True)
class ConformalAlphaResult:
    """Outputs of causal online Adaptive Conformal Alpha calibration."""

    lower: pd.DataFrame
    upper: pd.DataFrame
    half_width: pd.DataFrame
    gated_forecast: pd.DataFrame
    effective_alpha: pd.Series
    empirical_coverage: pd.Series
    quantile_multiplier: pd.Series


def conformal_cost_gate(
    forecast: ArrayLikeT,
    lower: ArrayLikeT,
    upper: ArrayLikeT,
    hurdle: Union[float, ArrayLikeT] = 0.0,
    mode: str = "soft",
) -> ArrayLikeT:
    """
    Shrink or gate point return forecasts against a transaction-cost ``hurdle`` using conformal bounds.

    Parameters
    ----------
    forecast : np.ndarray, pd.Series, or pd.DataFrame
        Point return forecast :math:`\\hat{\\mu}`.
    lower, upper : same shape as ``forecast``
        Lower and upper conformal prediction interval bounds :math:`[L, U]`.
    hurdle : float or array-like, default 0.0
        Non-negative cost hurdle :math:`c \\ge 0` in the same return units as ``forecast``.
    mode : {"soft", "hard"}, default "soft"
        * ``"hard"``: retains ``forecast`` only when the entire conformal interval clears the cost
          hurdle (``lower > hurdle`` for longs or ``upper < -hurdle`` for shorts), else ``0.0``.
        * ``"soft"``: continuous Lipschitz shrinkage ``forecast * clip((|forecast| - hurdle) / half_width, 0, 1)``,
          which equals ``0.0`` inside ``[-hurdle, hurdle]``, equals ``forecast`` (unshrunk) whenever
          the conformal bound clears ``hurdle``, and smoothly attenuates low-conviction trades in between.
    """
    if mode not in {"soft", "hard"}:
        raise ValueError(f"mode must be 'soft' or 'hard', got {mode!r}.")

    f_arr = np.asarray(forecast, dtype=float)
    lo_arr = np.asarray(lower, dtype=float)
    hi_arr = np.asarray(upper, dtype=float)
    c_arr = np.maximum(np.asarray(hurdle, dtype=float), 0.0)

    if mode == "hard":
        keep = ((f_arr > 0.0) & (lo_arr > c_arr)) | ((f_arr < 0.0) & (hi_arr < -c_arr))
        out = np.where(np.isfinite(f_arr), np.where(keep, f_arr, 0.0), np.nan)
    else:
        hw = np.maximum(0.5 * (hi_arr - lo_arr), 1e-12)
        net_edge = np.maximum(np.abs(f_arr) - c_arr, 0.0)
        weight = np.clip(net_edge / hw, 0.0, 1.0)
        out = np.where(np.isfinite(f_arr) & np.isfinite(hw), f_arr * weight, np.nan)

    if isinstance(forecast, pd.DataFrame):
        return pd.DataFrame(out, index=forecast.index, columns=forecast.columns)
    if isinstance(forecast, pd.Series):
        return pd.Series(out, index=forecast.index, name=forecast.name)
    return out


def _forward_compounded_returns(daily_returns: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """
    Compute ``horizon``-bar forward compounded return realized over ``(t, t + horizon]``, indexed at ``t``.

    Note: row ``s`` depends on daily returns up to ``s + horizon``, so a causal learner at decision
    bar ``t`` may ONLY inspect rows ``s <= t - horizon``.
    """
    h = int(horizon)
    r = daily_returns.to_numpy(dtype=float)
    n_t, n_a = r.shape
    out = np.full((n_t, n_a), np.nan, dtype=float)
    if h <= 0 or n_t <= h:
        return pd.DataFrame(out, index=daily_returns.index, columns=daily_returns.columns)
    gross = 1.0 + r
    for s in range(0, n_t - h):
        window = gross[s + 1 : s + 1 + h]
        valid = np.all(np.isfinite(window) & (window > 0.0), axis=0)
        prod = np.prod(np.where(valid[None, :], window, 1.0), axis=0) - 1.0
        out[s] = np.where(valid, prod, np.nan)
    return pd.DataFrame(out, index=daily_returns.index, columns=daily_returns.columns)


class AdaptiveConformalAlpha:
    """
    Gibbs & Candès (2021) Online Adaptive Conformal Alpha Calibrator with Strict ``horizon`` Purging.

    Parameters
    ----------
    target_alpha : float, default 0.20
        Target miscoverage rate :math:`\\alpha_{\\text{target}} \\in (0, 1)` (``0.20`` yields 80% prediction intervals).
    gamma_aci : float, default 0.02
        Online ACI learning rate :math:`\\gamma_{\\text{aci}} > 0` in
        :math:`\\alpha_t = \\alpha_{t-1} + \\gamma_{\\text{aci}}(\\alpha_{\\text{target}} - \\text{err}_{t-h})`.
    horizon : int, default 21
        Forecast horizon in bars. Enforces strict ``s <= t - horizon`` causal embargo on calibration residuals.
    calibration_window : int, default 252
        Maximum number of matured historical bars retained in the rolling nonconformity pool.
    min_calibration_bars : int, default 20
        Minimum number of matured historical bars required before switching from the Gaussian prior
        multiplier :math:`\\Phi^{-1}(1 - \\alpha_t / 2)` to the distribution-free conformal quantile.
    vol_window : int, default 63
        Causal trailing window used to estimate per-asset ``horizon``-scaled volatility when explicit
        ``volatility`` is not supplied.
    cost_hurdle : float, default 0.0
        Default transaction-cost hurdle passed to :func:`conformal_cost_gate`.
    gate_mode : {"soft", "hard"}, default "soft"
        Gating mode passed to :func:`conformal_cost_gate`.
    """

    def __init__(
        self,
        target_alpha: float = 0.20,
        gamma_aci: float = 0.02,
        horizon: int = 21,
        calibration_window: int = 252,
        min_calibration_bars: int = 20,
        vol_window: int = 63,
        cost_hurdle: float = 0.0,
        gate_mode: str = "soft",
    ):
        if not (0.01 <= float(target_alpha) <= 0.90):
            raise ValueError("target_alpha must lie in [0.01, 0.90].")
        if float(gamma_aci) < 0.0 or not np.isfinite(float(gamma_aci)):
            raise ValueError("gamma_aci must be finite and >= 0.0.")
        if int(horizon) < 1:
            raise ValueError("horizon must be >= 1.")
        if int(calibration_window) < 5 or int(min_calibration_bars) < 2:
            raise ValueError("calibration_window must be >= 5 and min_calibration_bars >= 2.")
        if int(vol_window) < 5:
            raise ValueError("vol_window must be >= 5.")
        if gate_mode not in {"soft", "hard"}:
            raise ValueError("gate_mode must be 'soft' or 'hard'.")

        self.target_alpha = float(target_alpha)
        self.gamma_aci = float(gamma_aci)
        self.horizon = int(horizon)
        self.calibration_window = int(calibration_window)
        self.min_calibration_bars = int(min_calibration_bars)
        self.vol_window = int(vol_window)
        self.cost_hurdle = float(cost_hurdle)
        self.gate_mode = gate_mode

    def _default_volatility(
        self,
        forecasts: pd.DataFrame,
        daily_returns: Optional[pd.DataFrame],
        realized_forward_returns: Optional[pd.DataFrame],
    ) -> pd.DataFrame:
        if daily_returns is not None:
            dr = daily_returns.reindex(index=forecasts.index, columns=forecasts.columns)
            min_p = min(max(10, self.vol_window // 3), self.vol_window)
            vol_1d = dr.rolling(self.vol_window, min_periods=min_p).std(ddof=1)
            # Fill early warm-up with causal cross-sectional median volatility
            cs_med = vol_1d.median(axis=1)
            vol_1d = vol_1d.T.fillna(cs_med).T.bfill(limit=0)
            vol_h = vol_1d * np.sqrt(float(self.horizon))
            return vol_h.where(vol_h > 1e-8, 0.02 * np.sqrt(float(self.horizon)))
        if realized_forward_returns is not None:
            # Strictly lagged by horizon so volatility at t uses only returns realized on or before t
            matured = realized_forward_returns.reindex(index=forecasts.index, columns=forecasts.columns).shift(self.horizon)
            min_p = min(max(5, self.vol_window // 3), self.vol_window)
            vol_h = matured.rolling(self.vol_window, min_periods=min_p).std(ddof=1)
            cs_med = vol_h.median(axis=1)
            vol_h = vol_h.T.fillna(cs_med).T
            return vol_h.where(vol_h > 1e-8, 0.02 * np.sqrt(float(self.horizon)))
        return pd.DataFrame(
            0.02 * np.sqrt(float(self.horizon)),
            index=forecasts.index,
            columns=forecasts.columns,
            dtype=float,
        )

    def fit_predict(
        self,
        forecasts: pd.DataFrame,
        realized_forward_returns: Optional[pd.DataFrame] = None,
        *,
        daily_returns: Optional[pd.DataFrame] = None,
        volatility: Optional[pd.DataFrame] = None,
        cost_hurdle: Optional[Union[float, pd.Series, pd.DataFrame]] = None,
    ) -> ConformalAlphaResult:
        """
        Produce causal, distribution-free ``(1 - target_alpha)`` return intervals and cost-gated forecasts.

        Parameters
        ----------
        forecasts : pd.DataFrame
            Point ``horizon``-bar return forecasts (``dates x assets``).
        realized_forward_returns : pd.DataFrame, optional
            Realized ``horizon``-bar forward returns aligned with ``forecasts`` (row ``s`` is the return
            from ``s`` to ``s + horizon``). At bar ``t``, ONLY rows ``s <= t - horizon`` are accessed.
        daily_returns : pd.DataFrame, optional
            1-bar realized returns (``dates x assets``); used to derive ``realized_forward_returns`` and/or
            causal trailing volatility when either is omitted.
        volatility : pd.DataFrame, optional
            Causal ``horizon``-bar volatility scale :math:`\\sigma_{t,i} > 0` known at ``t``.
        cost_hurdle : float, pd.Series, or pd.DataFrame, optional
            Overrides ``self.cost_hurdle`` when gating ``forecasts``.
        """
        if not isinstance(forecasts, pd.DataFrame) or isinstance(forecasts.index, pd.MultiIndex):
            raise TypeError("forecasts must be a wide DataFrame (dates x assets).")

        f_df = forecasts.sort_index()
        dates = f_df.index
        assets = f_df.columns
        n_t, n_a = f_df.shape

        if realized_forward_returns is None and daily_returns is not None:
            dr_aligned = daily_returns.sort_index().reindex(index=dates, columns=assets)
            fwd_df = _forward_compounded_returns(dr_aligned, self.horizon)
        elif realized_forward_returns is not None:
            fwd_df = realized_forward_returns.sort_index().reindex(index=dates, columns=assets)
        else:
            fwd_df = None

        if volatility is not None:
            vol_df = volatility.sort_index().reindex(index=dates, columns=assets)
        else:
            vol_df = self._default_volatility(f_df, daily_returns, fwd_df)

        f_mat = f_df.to_numpy(dtype=float)
        v_mat = np.where(np.isfinite(vol_df.to_numpy(dtype=float)) & (vol_df.to_numpy(dtype=float) > 1e-10), vol_df.to_numpy(dtype=float), np.nan)
        # Fallback cross-sectional / prior floor so valid forecasts always receive a positive scale
        default_sigma = 0.02 * np.sqrt(float(self.horizon))
        for t in range(n_t):
            row_v = v_mat[t]
            fin_v = np.isfinite(row_v)
            fill_v = float(np.median(row_v[fin_v])) if fin_v.any() else default_sigma
            v_mat[t] = np.where(fin_v, row_v, fill_v)

        y_mat = fwd_df.to_numpy(dtype=float) if fwd_df is not None else None

        lo_mat = np.full((n_t, n_a), np.nan, dtype=float)
        hi_mat = np.full((n_t, n_a), np.nan, dtype=float)
        hw_mat = np.full((n_t, n_a), np.nan, dtype=float)
        alpha_seq = np.full(n_t, self.target_alpha, dtype=float)
        cov_seq = np.full(n_t, np.nan, dtype=float)
        q_seq = np.full(n_t, np.nan, dtype=float)

        alpha_t = self.target_alpha
        # Per-bar pools of normalized nonconformity scores |R_{s,i} - f_{s,i}| / sigma_{s,i} for matured bars s <= t - horizon
        matured_scores_by_bar: list[np.ndarray] = []
        matured_cov_history: list[float] = []

        for t in range(n_t):
            # Step 1: Harvest newly matured bar s_new = t - horizon (strictly causal: s_new + horizon == t!)
            s_new = t - self.horizon
            if y_mat is not None and s_new >= 0:
                f_old = f_mat[s_new]
                y_old = y_mat[s_new]
                v_old = v_mat[s_new]
                lo_old = lo_mat[s_new]
                hi_old = hi_mat[s_new]
                valid_old = np.isfinite(f_old) & np.isfinite(y_old) & np.isfinite(v_old) & (v_old > 0.0)
                if valid_old.any():
                    scores_s = np.abs(y_old[valid_old] - f_old[valid_old]) / v_old[valid_old]
                    matured_scores_by_bar.append(scores_s)
                    if len(matured_scores_by_bar) > self.calibration_window:
                        matured_scores_by_bar.pop(0)

                    # Evaluate realized miscoverage on the interval actually issued at s_new
                    covered = (y_old[valid_old] >= lo_old[valid_old]) & (y_old[valid_old] <= hi_old[valid_old])
                    cov_rate = float(np.mean(covered))
                    err_s = 1.0 - cov_rate
                    matured_cov_history.append(cov_rate)
                    # Gibbs & Candès (2021) online conformal update
                    alpha_t = float(np.clip(alpha_t + self.gamma_aci * (self.target_alpha - err_s), 0.005, 0.90))

            alpha_seq[t] = alpha_t
            if matured_cov_history:
                tail_cov = matured_cov_history[-self.calibration_window :]
                cov_seq[t] = float(np.mean(tail_cov))

            # Step 2: Compute finite-sample conformal quantile q_t at level (1 - alpha_t)
            a_eff = float(np.clip(alpha_t, 0.005, 0.90))
            if len(matured_scores_by_bar) >= self.min_calibration_bars:
                pool = np.concatenate(matured_scores_by_bar)
                n_pool = len(pool)
                level = min(1.0, np.ceil((n_pool + 1) * (1.0 - a_eff)) / float(n_pool))
                q_t = float(np.quantile(pool, level))
            else:
                q_t = float(norm.ppf(1.0 - 0.5 * a_eff))

            q_t = max(q_t, 1e-6)
            q_seq[t] = q_t

            # Step 3: Form date-t heteroskedastic conformal intervals
            f_row = f_mat[t]
            fin_f = np.isfinite(f_row)
            hw_row = np.where(fin_f, q_t * v_mat[t], np.nan)
            hw_mat[t] = hw_row
            lo_mat[t] = np.where(fin_f, f_row - hw_row, np.nan)
            hi_mat[t] = np.where(fin_f, f_row + hw_row, np.nan)

        lo_df = pd.DataFrame(lo_mat, index=dates, columns=assets)
        hi_df = pd.DataFrame(hi_mat, index=dates, columns=assets)
        hw_df = pd.DataFrame(hw_mat, index=dates, columns=assets)

        hurdle_eff: Union[float, pd.DataFrame] = self.cost_hurdle if cost_hurdle is None else (
            pd.DataFrame(np.broadcast_to(cost_hurdle.reindex(assets).to_numpy(dtype=float)[None, :], (n_t, n_a)), index=dates, columns=assets)
            if isinstance(cost_hurdle, pd.Series)
            else (cost_hurdle.reindex(index=dates, columns=assets) if isinstance(cost_hurdle, pd.DataFrame) else float(cost_hurdle))
        )
        gated_df = conformal_cost_gate(f_df, lo_df, hi_df, hurdle=hurdle_eff, mode=self.gate_mode)

        return ConformalAlphaResult(
            lower=lo_df,
            upper=hi_df,
            half_width=hw_df,
            gated_forecast=gated_df,
            effective_alpha=pd.Series(alpha_seq, index=dates, name="effective_alpha"),
            empirical_coverage=pd.Series(cov_seq, index=dates, name="empirical_coverage"),
            quantile_multiplier=pd.Series(q_seq, index=dates, name="quantile_multiplier"),
        )
