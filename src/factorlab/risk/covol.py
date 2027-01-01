"""
Global COVOL: multiplicative common volatility shocks and equicorrelation testing on standardized residuals.

Even after removing linear market, industry and style factor returns ``B f_t`` and dividing each stock's
specific return by its own causal EWMA/GARCH volatility ``sigma_{i,t|t-1}``, the squared standardized
residuals ``e_{i,t}^2 - 1`` move together across nearly all assets on macroeconomic and geopolitical shock
days. Engle and Campos-Martins (2023, *Journal of Financial Economics* 147(1), "What Are the Events That
Shake Our World? Measuring and Hedging Global COVOL") model this multiplicative common volatility shock:

    eps_{i,t} = sigma_{i,t|t-1} * sqrt(1 + s_i * (x_t - 1)) * eta_{i,t},     E[x_t] = 1,  s_i >= 0

so ``Cov(e_{i,t}^2 - 1, e_{j,t}^2 - 1) = s_i * s_j * Var(x_t) > 0`` even when ``Cov(e_{i,t}, e_{j,t}) = 0``!
Engle and Karagozoglu (2026, *Journal of Portfolio Management* 52(9), "Price of Risk: Are Volatility-Controlled
Indices Priceless?") further show that volatility-controlled exposures outperform when the price of risk varies
across calm versus elevated volatility-shock regimes.

This module provides:
* :func:`covol_equicorrelation_test`: the Engle-Campos-Martins off-diagonal equicorrelation ``z`` / LM test on
  ``e_{i,t}^2 - 1`` and non-negative volatility-shock loadings ``s_i``;
* :func:`estimate_global_covol`: strictly causal rolling estimation of daily ``covol_shock`` ``x_t``, smoothed
  predictive multiplier ``covol_forecast``, asset sensitivities ``s_{i,t}`` and stress regime indicators;
* :class:`CovolSpecificRiskOverlay`: drop-in wrapper around any fitted :class:`~factorlab.risk.FactorRiskModel`
  or :class:`~factorlab.risk.ResidualFactorOverlay` scaling each asset's ordinary specific variance by its
  causal COVOL multiplier while leaving company-specific scheduled earnings event variance untouched.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2

__all__ = [
    "CovolTestResult",
    "covol_equicorrelation_test",
    "estimate_global_covol",
    "CovolSpecificRiskOverlay",
]


@dataclass
class CovolTestResult:
    """
    Result of :func:`covol_equicorrelation_test`.

    ``p_value`` belongs to ``z_statistic``, the one-sided test that the mean pair correlation of the squared residuals
    is zero. Under independence the statistic is a sum of squares over the days, so it is skewed to the right like a
    chi-square with ``n_obs - 1`` degrees of freedom, and the p-value is read from that law: with normal residuals it
    rejects in 5.0% to 5.6% of samples at the 5% level and in 0.08% to 0.13% at the 0.1% level, also on panels with
    gaps. It is not a full cure for very fat tails with few assets (Student-t(3), 14 assets: 5.8% and 0.4%), and
    volatility clustering of each series left in the residuals raises the size to 7% or 8%.

    ``lm_chi2`` with ``df`` degrees of freedom is reported beside it as a description. Its own p-value is too small
    when the residuals have fat tails, and also on normal residuals when the number of pairs is large against the
    number of days (each term ``n * rho^2`` has mean ``n / (n - 1)``, so the statistic sits
    ``sqrt(N (N - 1) / 4) / (T - 1)`` standard deviations too high: it rejects in 23% of samples with 100 assets
    and 60 days). It does not enter ``p_value``.
    """

    n_obs: int
    n_assets: int
    mean_equicorrelation: float
    pct_positive_pairs: float
    z_statistic: float
    lm_chi2: float
    df: int
    p_value: float
    sensitivities: pd.Series


def _extract_positive_first_mode(cov_u: np.ndarray) -> np.ndarray:
    """Principal eigenvector oriented positively and normalized to mean 1 over active assets."""
    sym = 0.5 * (cov_u + cov_u.T)
    vals, vecs = np.linalg.eigh(sym)
    v1 = vecs[:, -1].copy()
    if float(v1.sum()) < 0.0:
        v1 = -v1
    s = np.maximum(v1, 0.0)
    mean_s = float(s.mean())
    return s / mean_s if mean_s > 1e-12 else np.ones_like(s)


def covol_equicorrelation_test(
    standardized_residuals: pd.DataFrame,
    clip: float = 8.0,
    min_obs: int = 60,
) -> CovolTestResult:
    """
    Engle & Campos-Martins (2023) test for common multiplicative volatility shocks across standardized
    residuals ``e_{t,i}`` (wide DataFrame, ``dates x assets``).

    Under the null of independent variance shocks across assets, ``u_{t,i} = e_{t,i}^2 - mean(e_i^2)`` has
    zero off-diagonal correlations ``rho_{ij} = 0`` for all ``i < j``. Under Global COVOL, off-diagonal
    correlations are systematically positive (``s_i s_j Var(x_t) > 0``).
    """
    if not isinstance(standardized_residuals, pd.DataFrame) or standardized_residuals.shape[1] < 2:
        raise ValueError("standardized_residuals must be a wide DataFrame (dates x assets) with at least 2 columns.")
    c_lim = float(clip)
    if not (c_lim > 1.0 and math.isfinite(c_lim)):
        raise ValueError("clip must be finite and > 1.")

    clean_cols = [c for c in standardized_residuals.columns if standardized_residuals[c].notna().sum() >= int(min_obs)]
    if len(clean_cols) < 2:
        raise ValueError(f"Need at least 2 assets with >= {min_obs} observations.")

    z = standardized_residuals[clean_cols].astype(float).clip(-c_lim, c_lim)
    e2 = z ** 2
    u = e2.sub(e2.mean(axis=0), axis=1)

    corr_df = u.corr(min_periods=max(20, int(min_obs) // 2))
    corr = corr_df.to_numpy(dtype=float)
    iu, ju = np.triu_indices(len(clean_cols), k=1)
    pairs = corr[iu, ju]
    valid_pairs = pairs[np.isfinite(pairs)]
    if valid_pairs.size == 0:
        raise ValueError("No overlapping asset pairs with sufficient observations to compute COVOL correlations.")

    # Effective common sample size across pairs
    valid_mask = u.notna().to_numpy(dtype=float)
    n_ij = (valid_mask.T @ valid_mask)[iu, ju]
    n_ij_valid = n_ij[np.isfinite(pairs)]
    t_eff = float(np.median(n_ij_valid))

    mean_rho = float(np.mean(valid_pairs))
    pct_pos = float(np.mean(valid_pairs > 0.0) * 100.0)
    # Under H0: rho_ij ~ N(0, 1 / n_ij) approximately across M = N(N-1)/2 pairs
    lm_stat = float(np.sum(n_ij_valid * (valid_pairs ** 2)))
    df = int(valid_pairs.size)
    z_stat = float(np.sum(np.sqrt(n_ij_valid) * valid_pairs) / math.sqrt(df))
    # The test is one-sided on the mean pair correlation, as a common shock can only make it positive. With columns of
    # unit variance the sum of the pair correlations is half of (sum over days of the squared cross-sectional sum,
    # divided by T, less N), so z is a chi-square with T - 1 degrees of freedom, centred and scaled: the normal law
    # rejects 5.4% to 6.2% of independent samples at the 5% level and 1.4 to 5.7 times too many at 0.1%.
    # The smaller of the normal p-value and the chi-square one of ``lm_chi2`` was reported before: at the 5% level it
    # rejected independent normal residuals in 11% to 14% of samples and Student-t(5) ones in 19% to 27% with more
    # days than assets, and in 26% to 39% and 32% to 42% with more assets than days.
    dof = max(t_eff - 1.0, 1.0)
    p_val = float(chi2.sf(dof + z_stat * math.sqrt(2.0 * dof), dof))

    cov_u = u.cov(min_periods=max(20, int(min_obs) // 2)).fillna(0.0).to_numpy(dtype=float)
    s_vec = _extract_positive_first_mode(cov_u)
    sens = pd.Series(s_vec, index=pd.Index(clean_cols, name="asset"), name="covol_sensitivity")

    return CovolTestResult(
        n_obs=int(round(t_eff)),
        n_assets=len(clean_cols),
        mean_equicorrelation=mean_rho,
        pct_positive_pairs=pct_pos,
        z_statistic=z_stat,
        lm_chi2=lm_stat,
        df=df,
        p_value=p_val,
        sensitivities=sens,
    )


def estimate_global_covol(
    standardized_residuals: pd.DataFrame,
    lookback: int = 504,
    min_obs: int = 126,
    refit_every: int = 21,
    shock_halflife: float = 5.0,
    damping: float = 0.5,
    clip: float = 8.0,
    min_multiplier: float = 0.4,
    max_multiplier: float = 4.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Strictly causal rolling estimation of Global COVOL daily shock ``x_t`` and per-asset next-bar specific
    variance multipliers ``m_{t,i}`` (made as of the close of ``t`` for bars ``> t``).

    Parameters
    ----------
    standardized_residuals : pd.DataFrame
        Wide ``dates x assets`` standardized specific returns ``e_{t,i}``.
    lookback, min_obs : int
        Trailing window and minimum non-missing bars required for an asset to participate in the COVOL
        eigenvector at date ``t``.
    refit_every : int, default 21
        Bars between sensitivity eigenvector refits.
    shock_halflife : float, default 5.0
        Half-life (in bars) of the causal EWMA smoothing ``x_t`` into the forecast state.
    damping : float, default 0.5
        Shrinkage toward 1.0 on the predicted variance multiplier ``1 + damping * s_{i,t} * (x_ema_t - 1)``.

    Returns
    -------
    (state, multipliers)
        ``state``: DataFrame indexed by date with ``covol_shock`` (realized ``x_t``), ``covol_ema`` (smoothed
        state as of ``t``), ``high_covol_regime`` (1.0 when ``covol_ema`` exceeds its trailing 80th percentile,
        else 0.0; Engle & Karagozoglu 2026 stress indicator).
        ``multipliers``: wide ``dates x assets`` DataFrame of strictly causal specific-variance multipliers
        as of ``t`` (1.0 before warmup or for assets with insufficient history).
    """
    if not isinstance(standardized_residuals, pd.DataFrame) or standardized_residuals.shape[1] < 2:
        raise ValueError("standardized_residuals must be a wide DataFrame with at least 2 columns.")
    lb = int(lookback)
    mo = int(min_obs)
    step = int(refit_every)
    hl = float(shock_halflife)
    damp = float(damping)
    c_lim = float(clip)
    if lb < 20 or not (10 <= mo <= lb) or step < 1:
        raise ValueError("Require lookback >= 20, 10 <= min_obs <= lookback, and refit_every >= 1.")
    if not (hl > 0.0 and 0.0 <= damp <= 2.0 and c_lim > 1.0):
        raise ValueError("Invalid shock_halflife, damping, or clip.")

    df = standardized_residuals.sort_index().astype(float)
    z = np.clip(df.to_numpy(dtype=float), -c_lim, c_lim)
    u = z ** 2 - 1.0
    finite = np.isfinite(u)
    t_len, n_assets = u.shape

    alpha = 1.0 - math.exp(-math.log(2.0) / hl)
    x_real = np.full(t_len, np.nan, dtype=float)
    x_ema_arr = np.full(t_len, np.nan, dtype=float)
    mult_mat = np.ones((t_len, n_assets), dtype=float)

    s_curr = np.ones(n_assets, dtype=float)
    has_fit = False
    since_fit = step
    ema_val = 1.0

    for t in range(t_len):
        lo = max(0, t - lb + 1)
        win_fin = finite[lo : t + 1]
        counts = win_fin.sum(axis=0)
        active = np.flatnonzero((counts >= mo) & finite[t])

        if active.size >= 3:
            if (not has_fit) or since_fit >= step:
                u_sub = np.where(win_fin[:, active], u[lo : t + 1][:, active], 0.0)
                m_sub = win_fin[:, active].astype(float)
                # Center each column over its own observed bars in the trailing window
                col_means = u_sub.sum(axis=0) / np.maximum(m_sub.sum(axis=0), 1.0)
                uc = np.where(win_fin[:, active], u[lo : t + 1][:, active] - col_means[None, :], 0.0)
                cov_sub = (uc.T @ uc) / np.maximum(m_sub.T @ m_sub, 1.0)
                s_sub = _extract_positive_first_mode(cov_sub)
                s_curr = np.ones(n_assets, dtype=float)
                s_curr[active] = s_sub
                has_fit = True
                since_fit = 0
            else:
                since_fit += 1

            obs_today = finite[t]
            s_obs = s_curr[obs_today]
            u_obs = u[t, obs_today]
            denom = float(np.dot(s_obs, s_obs))
            x_t = float(np.clip(1.0 + float(np.dot(s_obs, u_obs)) / max(denom, 1e-8), 0.25, 6.0))
            ema_val = (1.0 - alpha) * ema_val + alpha * x_t
            x_real[t] = x_t
            x_ema_arr[t] = ema_val
            mult_t = np.clip(1.0 + damp * s_curr * (ema_val - 1.0), float(min_multiplier), float(max_multiplier))
            mult_mat[t, :] = mult_t

    state = pd.DataFrame({"covol_shock": x_real, "covol_ema": x_ema_arr}, index=df.index)
    # Strictly causal trailing 252-bar 80th percentile threshold for high-COVOL stress regime
    q80 = state["covol_ema"].rolling(lb, min_periods=max(20, mo // 2)).quantile(0.80)
    state["high_covol_regime"] = np.where(
        state["covol_ema"].notna() & q80.notna(),
        (state["covol_ema"] >= q80).astype(float),
        np.nan,
    )
    multipliers = pd.DataFrame(mult_mat, index=df.index, columns=df.columns)
    return state, multipliers


class CovolSpecificRiskOverlay:
    """
    Drop-in wrapper around a fitted :class:`~factorlab.risk.FactorRiskModel` or
    :class:`~factorlab.risk.ResidualFactorOverlay` that scales each asset's ordinary specific variance
    by its causal Global COVOL multiplier (:func:`estimate_global_covol`).

    Scheduled company-specific event variance (``event_col`` of the underlying model) is kept separate
    and unscaled: global macroeconomic volatility shocks multiply ordinary daily specific variance, not an
    individual company's idiosyncratic earnings jump.
    """

    def __init__(
        self,
        model: Any,
        lookback: int = 504,
        min_obs: int = 126,
        refit_every: int = 21,
        shock_halflife: float = 5.0,
        damping: float = 0.5,
        clip: float = 8.0,
    ):
        missing = [
            a
            for a in ("factor_structure", "dates_", "first_date")
            if not hasattr(model, a)
        ]
        if missing:
            raise TypeError(f"model must be a fitted factor risk model; it lacks {missing}.")
        inner = model
        while not hasattr(inner, "standardized_specific_returns") and hasattr(inner, "model"):
            inner = inner.model
        if not hasattr(inner, "standardized_specific_returns"):
            raise TypeError("Underlying model must expose `standardized_specific_returns()`.")

        self.model = model
        self._inner = inner
        self.lookback = int(lookback)
        self.min_obs = int(min_obs)
        self.refit_every = int(refit_every)
        self.shock_halflife = float(shock_halflife)
        self.damping = float(damping)
        self.clip = float(clip)

        z_df = inner.standardized_specific_returns()
        self.covol_state_, self.multipliers_ = estimate_global_covol(
            z_df,
            lookback=self.lookback,
            min_obs=self.min_obs,
            refit_every=self.refit_every,
            shock_halflife=self.shock_halflife,
            damping=self.damping,
            clip=self.clip,
        )
        self._events: Optional[pd.DataFrame] = None

    @property
    def ann_factor(self) -> Any:
        return self.model.ann_factor

    @property
    def dates_(self) -> pd.DatetimeIndex:
        return self.model.dates_

    @property
    def assets_(self) -> Any:
        return self.model.assets_

    @property
    def factors_(self) -> List[str]:
        return list(self.model.factors_)

    def first_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.model.first_date())

    def standardized_specific_returns(self) -> pd.DataFrame:
        return self._inner.standardized_specific_returns()

    def _event_multiple(self, date: Any, assets: pd.Index) -> pd.Series:
        if getattr(self._inner, "event_multiplier_", None) is None:
            return pd.Series(1.0, index=assets)
        if self._events is None:
            self._events = self._inner.event_multipliers()
        t = int(self._events.index.searchsorted(pd.Timestamp(date), side="right")) - 1
        if t < 0:
            return pd.Series(1.0, index=assets)
        return self._events.iloc[t].reindex(assets).fillna(1.0).clip(lower=1.0)

    def _multiplier_on(self, date: Any, assets: pd.Index) -> pd.Series:
        idx = int(self.multipliers_.index.searchsorted(pd.Timestamp(date), side="right")) - 1
        if idx < 0:
            return pd.Series(1.0, index=assets)
        return self.multipliers_.iloc[idx].reindex(assets).fillna(1.0)

    def factor_structure(
        self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        exposures, factor_cov, own = self.model.factor_structure(date, assets, on_missing)
        ev_mult = self._event_multiple(date, exposures.index)
        ordinary = own / ev_mult
        event_part = own - ordinary
        covol_mult = self._multiplier_on(date, exposures.index)
        scaled_own = (ordinary * covol_mult + event_part).clip(lower=1e-12).rename("specific_variance")
        return exposures, factor_cov, scaled_own

    def factor_covariance(self, date: Any) -> pd.DataFrame:
        return self.model.factor_covariance(date)

    def covariance(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        exposures, factor_cov, own = self.factor_structure(date, assets, on_missing)
        b = exposures.to_numpy(dtype=float)
        cov = b @ factor_cov.to_numpy(dtype=float) @ b.T
        cov[np.diag_indices_from(cov)] += own.to_numpy(dtype=float)
        return pd.DataFrame(cov, index=exposures.index, columns=exposures.index)

    def score_volatility(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        if hasattr(self.model, "score_volatility"):
            return self.model.score_volatility(date, assets, on_missing)
        exposures, factor_cov, own = self.factor_structure(date, assets, on_missing)
        b, d = exposures.to_numpy(dtype=float), own.to_numpy(dtype=float)
        common = np.einsum("ij,jk,ik->i", b, factor_cov.to_numpy(dtype=float), b)
        return pd.DataFrame({"total": np.sqrt(common + d), "specific": np.sqrt(d)}, index=exposures.index)
