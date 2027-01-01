"""
Fundamental (characteristic-based) cross-sectional factor risk model.

The model explains the cross-section of asset returns with a small number of
factors whose loadings are observable characteristics:

    r_t = B_{t-1} f_t + e_t            Cov_t(r) = B_t F_t B_t' + D_t

``B`` holds the exposures (an optional market intercept, industry dummies,
optionally country dummies, and standardized style characteristics), ``f_t`` the
factor returns estimated by one
weighted cross-sectional regression per date, ``F_t`` their covariance and
``D_t`` the diagonal matrix of specific variances.

Everything is causal: a regression at date ``t`` uses exposures known at
``t - exposure_lag``; every forecast "as of" a date uses factor and specific
returns up to that date only; all standardization is cross-sectional. Fitting on
a longer panel never changes the forecast of an earlier date.

Estimation choices, with their sources:

* Exposures are winsorized and standardized in each cross-section, centred on
  the capitalization-weighted mean when capitalizations are given, so that the
  market factor is the return of the cap-weighted estimation universe. An
  asset without a value for a characteristic (a stock too young for a beta)
  gets the neutral exposure, zero, or with ``missing_exposures="fit"`` the
  value fitted from its industry and its size (USE4 notes, section 2.2).
* With a market factor and industries the regression is not identified; the
  cap-weighted industry factor returns are constrained to sum to zero (Menchero,
  Orr & Wang 2011, "The Barra US Equity Model (USE4)"). Countries, when given,
  are a second group of 0/1 factors with the same constraint of their own, as
  in the Barra global models: the market factor is then the cap-weighted
  estimation universe, and every industry and country factor a return relative
  to it.
* Regression weights are the square root of capitalization, equal, or the
  inverse of the model's own lagged specific variance (two-stage weighted least
  squares, Paleologo 2025, ch. 6).
* The factor covariance is exponentially weighted with separate half-lives for
  volatilities and correlations and corrected for the sampling error of the
  estimated factor returns, ``Var(f_hat) = F + E[P D P']`` (Paleologo 2025,
  sec. 6.3).
* Serial correlation is optional (Newey & West 1987, as in USE4): lags of
  their own for factor volatilities, factor correlations and specific
  variances add what the autocovariances of the returns contribute to the
  risk of a holding period of several bars. The lags enter the forecast only.
  Regression weights, the sampling-error correction and the regime
  adjustment stay those of one bar.
* Specific variances are exponentially weighted, corrected for the degrees of
  freedom the regression uses and shrunk towards the mean of their size group.
  An asset with a short history is given the structural variance of the USE4
  notes (section 5.1): what a regression on exposures and size says of assets
  like it, plus the risk of the factors it has no exposure to yet, which stays
  in its specific returns until it has them. Its own variance takes over as
  its returns come in (``specific_structural``).
* A volatility regime adjustment rescales both parts by the recent ratio of
  realised to predicted cross-sectional variance (USE4). For specific risk the
  ratio is read from the assets with a full history when there are enough of
  them: what a stand-in gets wrong about a young asset is no news about the
  level of volatility.
* The market factor gets a volatility forecast of its own (``market_vol``),
  a GARCH(1,1) fitted to its returns, and the factor covariance is scaled
  to it as in the Barra Risk Model Handbook ("Covariance matrix scaling:
  computing market volatility"): every other factor keeps its sensitivity
  to the market factor and the covariance of what that sensitivity does not
  explain. The level of market volatility moves apart from the level of the
  other factors, which the one multiplier of the regime adjustment cannot
  follow, and a GARCH forecast has a level to return to, so it can be made
  for a horizon (``horizon``). ``market_vol=None`` leaves the market factor
  with the exponentially weighted variance of every other factor.
* The sampling-error correction is bounded in every direction, not only for
  single factors: no combination of factors keeps less than a tenth of the
  variance of its estimated returns. Without the bound a short history can
  leave combinations of factors with no predicted risk at all.
* An eigenfactor adjustment (after USE4; Menchero, Wang & Orr 2012) removes
  the bias an optimizer exploits. Sampling error spreads the eigenvalues of
  estimated correlations, so the combinations of factors that look safest are
  riskier than predicted. The bias of each eigenvalue is measured by
  simulating the estimator itself; eigenvalues are rescaled, eigenvectors and
  factor volatilities are kept.
* Scheduled events (``event_col``; earnings releases): the bars around an
  event carry a multiple of an asset's ordinary specific variance, measured
  on past events. The bar of the event stays out of the asset's ordinary
  variance, and the regressions divide an asset's weight by the multiple of
  the bar (``event_weights``): weighted least squares with the variances of
  the day, so that the return of a company on its results does not move the
  factor returns of the day.
* A factor that starts later than the others (a new industry label, a style
  that needs a year of prices) is phased in. From the day assets load on it,
  it has the median variance of the established factors of its group and no
  correlation with the others; its own estimates take over linearly over its
  first ``min_history`` returns. Until then it stays out of the regime
  adjustment and of the eigenfactor adjustment. A factor that has had no
  return for more than ``min_history`` regressions (a label that was folded
  away) is forgotten, and phased in again if it comes back.

All variances are per bar (daily for daily data). ``ann_factor`` is only used to
report annualized volatilities.
"""
from __future__ import annotations

import copy
import warnings
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from factorlab.risk.volatility import GarchVolatility, HarVolatility

__all__ = ["FactorRiskModel"]

_PRE_CLIP = 5.0          # robust pre-clip of raw characteristics, in MAD-based standard deviations
_MAX_LEVERAGE = 0.9      # cap on the regression leverage used in the degrees-of-freedom correction
_Z_CLIP = 6.0            # cap on standardized specific returns in the regime statistic
_STRUCTURAL_MIN_ASSETS = 30      # assets with a full history that the structural specific risk regression needs
_STRUCTURAL_MIN_PER_FACTOR = 3   # and how many of them for each factor in it
_OWN_HALF = 40.0                 # weight of the structural specific variance, in returns of the asset's own
_OWN_FULL = 252.0                # returns after which the asset's own variance is used alone
_REGIME_PRIOR = 20.0     # pseudo-observations at 1.0 that anchor the regime multiplier early in the sample
_EVENT_PRIOR = 5.0       # pseudo-events at 1.0 that anchor an event multiplier until events have been seen
_EVENT_FLOOR = 0.1       # smallest multiplier of a bar of an event window: a variance stays positive
_NO_EVENT = -128         # offset of a bar outside every event window
_MIN_VAR_RATIO = 0.1     # a bias-corrected factor variance is never below this share of the uncorrected one
_CORR_FLOOR = 1e-8       # smallest eigenvalue allowed in a factor correlation matrix
_EIGEN_TAIL = 1e-3       # simulated histories end where the exponential weight falls below this share of the latest
_EIGEN_CLIP = 3.0        # bound on the simulated volatility bias of one eigenfactor
_EIGEN_CHUNK = 2_000_000 # simulated factor returns (rows x simulations x factors) held in memory at once


def _decay(half_life: float) -> float:
    return float(0.5 ** (1.0 / float(half_life)))


class _Regime:
    """
    Variance multiplier of the volatility regime, updated with one number per bar.

    ``update`` takes the mean squared standardized return of the bar (``None`` when nothing was measured) and returns
    the multiplier for the bars that follow. Without ``persistence`` it is an exponential average that keeps its last
    value for every horizon. With it the multiplier is a first-order process around 1: the news of the bar moves it by
    ``gain`` and the distance from 1 shrinks by ``persistence`` a bar, so the forecast is the mean over ``horizon`` bars.
    ``next_bar`` is the forecast for the next bar alone, the yardstick for the return of that bar.
    """

    def __init__(self, half_life: float, persistence: Optional[float] = None, gain: float = 0.1, horizon: int = 1):
        self.lam = _decay(half_life)
        self.num = self.den = _REGIME_PRIOR
        self.phi = None if persistence is None else float(persistence)
        self.gain = float(gain)
        self.expected = 1.0
        h = int(horizon)
        self.fade = 1.0 if self.phi is None or self.phi == 1.0 else (1.0 - self.phi ** h) / (h * (1.0 - self.phi))

    @property
    def next_bar(self) -> float:
        return self.num / self.den if self.phi is None else self.expected

    def update(self, b2: Optional[float]) -> float:
        if self.phi is None:
            if b2 is not None:
                self.num = self.lam * self.num + b2
                self.den = self.lam * self.den + 1.0
            return self.num / self.den
        level = self.expected if b2 is None else self.expected + self.gain * (b2 - self.expected)
        self.expected = 1.0 + self.phi * (level - 1.0)
        return 1.0 + self.fade * (self.expected - 1.0)


class _EigenDraws:
    """
    Standard normal draws for the eigenfactor simulations, shared by all dates (common random numbers).

    Each factor has its own stream, seeded by its name, and rows are generated in blocks, so the first
    ``n`` rows of a factor never depend on how many rows or which other factors are requested. A
    forecast therefore does not change when the model is fitted on a longer panel.
    """

    _BLOCK = 256

    def __init__(self, names: Sequence[str], n_sims: int, seed: int) -> None:
        self._keys = [zlib.crc32(str(name).encode("utf-8")) for name in names]
        self._n_sims = int(n_sims)
        self._seed = int(seed)
        self._rows = 0
        self._z = np.zeros((0, self._n_sims, len(self._keys)), dtype=np.float32)

    def rows(self, n: int, cols: np.ndarray) -> np.ndarray:
        """Draws of shape ``(n, simulations, len(cols))``; row 0 stands for the most recent date."""
        while self._rows < n:
            block = self._rows // self._BLOCK
            new = np.empty((self._BLOCK, self._n_sims, len(self._keys)), dtype=np.float32)
            for j, key in enumerate(self._keys):
                rng = np.random.default_rng([self._seed, key, block])
                new[:, :, j] = rng.standard_normal((self._BLOCK, self._n_sims), dtype=np.float32)
            self._z = np.concatenate([self._z, new], axis=0)
            self._rows += self._BLOCK
        return self._z[:n][:, :, cols]


def _unit_diagonal(m: np.ndarray) -> np.ndarray:
    """Symmetric ``m`` rescaled to a unit diagonal (a correlation matrix when ``m`` is a covariance)."""
    d = np.diag(m)
    d = np.sqrt(np.where(d > 0.0, d, 1.0))
    out = m / np.outer(d, d)
    return 0.5 * (out + out.T)


def _bounded_noise(base: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """
    The part of ``noise`` that can be subtracted from the covariance ``base`` without leaving any
    combination of factors with less than ``_MIN_VAR_RATIO`` of its variance under ``base``.

    ``base - noise`` estimates the covariance of the true factor returns, but in a short sample the
    difference can be negative for some combinations of factors. Clipping those to zero would predict
    no risk at all where there is some; this bounds the correction in every direction instead, the way
    the factor variances themselves are bounded. ``noise`` is returned unchanged when no bound binds.
    """
    vals, vecs = np.linalg.eigh(0.5 * (base + base.T))
    keep = vals > 1e-12 * max(float(vals[-1]), 0.0)
    if not keep.any():
        return noise
    root = np.sqrt(vals[keep])
    share, rot = np.linalg.eigh((vecs[:, keep] / root).T @ (0.5 * (noise + noise.T)) @ (vecs[:, keep] / root))
    excess = share - (1.0 - _MIN_VAR_RATIO)
    if excess[-1] <= 0.0:
        return noise
    over = excess > 0.0
    g = (vecs[:, keep] * root) @ rot[:, over]
    return noise - (g * excess[over]) @ g.T


def _zscore(x: np.ndarray, xu: np.ndarray, cap: Optional[np.ndarray]) -> np.ndarray:
    """Standardize rows of ``x`` with the moments of ``xu`` (the same values, NaN outside the estimation universe)."""
    mean = np.nanmean(xu, axis=1, keepdims=True)
    std = np.nanstd(xu, axis=1, keepdims=True)
    if cap is not None:
        w = np.where(np.isfinite(xu) & np.isfinite(cap) & (cap > 0.0), cap, 0.0)
        wsum = w.sum(axis=1, keepdims=True)
        cap_mean = np.where(np.isfinite(xu), xu, 0.0) * w
        cap_mean = cap_mean.sum(axis=1, keepdims=True) / np.where(wsum > 0.0, wsum, 1.0)
        mean = np.where(wsum > 0.0, cap_mean, mean)
    std = np.where(np.isfinite(std) & (std > 1e-12), std, np.nan)
    return (x - mean) / std


def _standardize(x: np.ndarray, univ: np.ndarray, cap: Optional[np.ndarray], clip: Optional[float]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cross-sectional winsorization and standardization of one characteristic.

    Returns the z-scores (NaN where the characteristic is missing) and, per date, whether the
    characteristic has enough variation in the estimation universe to be used as a factor.
    """
    x = np.where(np.isfinite(x), x, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN cross-sections
        xu = np.where(univ, x, np.nan)
        if clip is not None:
            med = np.nanmedian(xu, axis=1, keepdims=True)
            mad = 1.4826 * np.nanmedian(np.abs(xu - med), axis=1, keepdims=True)
            ok = np.isfinite(mad) & (mad > 0.0)
            x = np.clip(x, np.where(ok, med - _PRE_CLIP * mad, -np.inf), np.where(ok, med + _PRE_CLIP * mad, np.inf))
            xu = np.where(univ, x, np.nan)
        z = _zscore(x, xu, cap)
        if clip is not None:
            z = np.clip(z, -float(clip), float(clip))
            z = _zscore(z, np.where(univ, z, np.nan), cap)
        active = (np.isfinite(np.where(univ, z, np.nan)).sum(axis=1) >= 3)
    return z, active


def _fitted_exposures(Z: np.ndarray, est: np.ndarray, cap: Optional[np.ndarray], codes: Optional[np.ndarray],
                      n_groups: int) -> np.ndarray:
    """
    Standardized exposures of one date (assets x styles, NaN where an asset has no value) fitted to every
    asset from its industry and its size.

    For each style, the assets ``est`` that have a value give the mean of each industry and one slope on
    the logarithm of capitalization, estimated inside the industries with root-capitalization weights
    (the weights of the factor regressions). An asset gets the mean of its industry plus the slope times
    the distance of its size from that of the industry; in an industry with fewer than three values, or
    without an industry, the mean and the size of the whole cross-section take their place. A style with
    fewer than three values is NaN for every asset.
    """
    n = Z.shape[0]
    has = np.isfinite(Z) & est[:, None]
    if cap is not None:
        sized = np.isfinite(cap) & (cap > 0.0)
        x = np.log(np.where(sized, cap, 1.0))[:, None]
        w = np.sqrt(np.where(sized, cap, 0.0))
        has &= sized[:, None]
    else:
        sized = np.zeros(n, dtype=bool)
        x = np.zeros((n, 1))
        w = np.ones(n)
    W = np.where(has, w[:, None], 0.0)
    Zs = np.where(has, Z, 0.0)
    total = W.sum(axis=0)
    safe_total = np.where(total > 0.0, total, 1.0)
    mean_x = (W * x).sum(axis=0) / safe_total
    mean_z = (W * Zs).sum(axis=0) / safe_total
    dx = x - mean_x[None, :]
    num = (W * dx * (Zs - mean_z[None, :])).sum(axis=0)
    den = (W * dx * dx).sum(axis=0)
    grouped = n_groups > 0 and codes is not None
    if grouped:
        lab = codes >= 0
        at = np.where(lab, codes, 0)
        dummies = np.zeros((n, n_groups))
        dummies[np.flatnonzero(lab), codes[lab]] = 1.0
        hl = has & lab[:, None]
        WL = np.where(hl, W, 0.0)
        count = dummies.T @ hl.astype(float)
        sw = dummies.T @ WL
        safe = np.where(sw > 0.0, sw, 1.0)
        gx = (dummies.T @ (WL * x)) / safe
        gz = (dummies.T @ (WL * Zs)) / safe
        gxi, gzi = gx[at], gz[at]
        dxi = x - gxi
        inside = hl.sum(axis=0) - (count > 0.0).sum(axis=0) >= 3       # enough values to estimate the slope inside industries
        num = np.where(inside, (WL * dxi * (Zs - gzi)).sum(axis=0), num)
        den = np.where(inside, (WL * dxi * dxi).sum(axis=0), den)
    ok = (den > 1e-12 * total) if cap is not None else np.zeros(Z.shape[1], dtype=bool)
    slope = np.where(ok, num / np.where(ok, den, 1.0), 0.0)
    fit = mean_z[None, :] + slope[None, :] * (np.where(sized[:, None], x, mean_x[None, :]) - mean_x[None, :])
    if grouped:
        own = lab[:, None] & (count[at] >= 3.0)
        fit = np.where(own, gzi + slope[None, :] * (np.where(sized[:, None], x, gxi) - gxi), fit)
    fit[:, has.sum(axis=0) < 3] = np.nan
    return fit


def _fill_exposures(Z: np.ndarray, present: np.ndarray, univ: np.ndarray, cap: Optional[np.ndarray],
                    codes: Optional[np.ndarray], clip: Optional[float], fit: bool, moments: bool) -> Optional[np.ndarray]:
    """
    Work on the missing standardized exposures (dates x assets x styles, NaN where missing) of assets on the
    panel, date by date.

    With ``fit`` they are replaced, in place, by fitted values (USE4 methodology notes, section 2.2): see
    :func:`_fitted_exposures`. The estimation universe supplies the industry means and the slope on size,
    and a value stays missing on a date when fewer than three assets have one. A fitted value is kept
    within ``clip`` standard deviations, or without ``clip`` within the values the universe has on the
    date: a slope times the size of a very small company is no reason for an exposure no stock has.

    With ``moments`` the function returns what the value put in place of a missing exposure leaves
    unexplained: for every date with a missing exposure, the second moments (styles x styles) of the
    exposures of the members of the universe that have them all, less their fitted values with ``fit``
    (a missing exposure is otherwise read as zero).
    """
    Ks = Z.shape[2]
    need = present[:, :, None] & ~np.isfinite(Z)
    second = np.zeros((Z.shape[0], Ks, Ks), dtype=np.float32) if moments else None
    n_groups = int(codes.max()) + 1 if codes is not None and codes.size and int(codes.max()) >= 0 else 0
    for t in np.flatnonzero(need.any(axis=(1, 2))):
        cols = np.arange(Ks) if moments else np.flatnonzero(need[t].any(axis=0))
        block = Z[t][:, cols].astype(float)
        fitted = None
        if fit:
            fitted = _fitted_exposures(block, univ[t], None if cap is None else cap[t], codes[t] if n_groups else None, n_groups)
            if clip is not None:
                fitted = np.clip(fitted, -float(clip), float(clip))
            else:
                seen = np.where(univ[t][:, None], block, np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)     # a style without a value on the date
                    fitted = np.clip(fitted, np.nanmin(seen, axis=0), np.nanmax(seen, axis=0))
        if second is not None:
            live = np.isfinite(block).sum(axis=0) >= 3
            if fitted is not None:
                live &= np.isfinite(fitted).all(axis=0)
            whole = univ[t] & np.isfinite(block[:, live]).all(axis=1)
            if live.any() and int(whole.sum()) >= 3:
                err = block[whole][:, live]
                if fitted is not None:
                    err = err - fitted[whole][:, live]
                second[t][np.ix_(cols[live], cols[live])] = err.T @ err / float(whole.sum())
        if fitted is not None:
            Z[t][:, cols] = np.where(need[t][:, cols] & np.isfinite(fitted), fitted, block)
    return second


class _Group:
    """One group of 0/1 factors (industries, countries): a label code per (date, asset), -1 where the label is missing."""

    __slots__ = ("kind", "column", "labels", "codes", "offset")

    def __init__(self, kind: str, column: str, labels: List[str], codes: np.ndarray) -> None:
        self.kind = kind            # "industry" or "country"
        self.column = column
        self.labels = labels
        self.codes = codes
        self.offset = 0             # index of the group's first factor, set when the model is fitted


class _Data:
    """Dense arrays of the fitted panel (dates x assets)."""

    def __init__(self) -> None:
        self.dates: pd.Index
        self.assets: pd.Index
        self.ret: np.ndarray
        self.present: np.ndarray
        self.univ: np.ndarray
        self.cap: Optional[np.ndarray] = None
        self.groups: List[_Group] = []
        self.Z: Optional[np.ndarray] = None
        self.style_active: Optional[np.ndarray] = None
        self.style_coverage: Optional[np.ndarray] = None
        self.missing: Optional[np.ndarray] = None       # exposures an asset on the panel has no value for (dates x assets x styles)
        self.exposure_error: Optional[np.ndarray] = None  # second moments of what stands in for them leaves out (dates x styles x styles)
        # With an event calendar (dates x assets): the place of bar t in the asset's event window as known at the close
        # of t - 1 (0 on the event bar, _NO_EVENT outside), the index of the event bar scheduled at the close of t (-1:
        # none) and the index of the asset's latest event bar up to t (-1: none).
        self.event_offset: Optional[np.ndarray] = None
        self.event_next: Optional[np.ndarray] = None
        self.event_last: Optional[np.ndarray] = None
        # With ``event_weights``, once a first pass has measured the multipliers (dates x assets): the multiple of an
        # ordinary bar's variance on the bar the regression weights of each date are for, as known at its close (1
        # outside an event window). The weights are divided by it. ``None``: the weights know no calendar.
        self.event_scale: Optional[np.ndarray] = None
        self.avail: np.ndarray


class FactorRiskModel:
    """
    Fundamental factor risk model estimated by cross-sectional regressions.

    Parameters
    ----------
    style_factors : sequence of str
        Columns of the panel holding the raw characteristics (momentum, value,
        size, ...). They are standardized in each cross-section; missing values
        get the neutral exposure 0.
    industry_col : str, optional
        Column with one industry (or sector) label per row. Each label becomes
        a factor with 0/1 exposures. The labels may change over time (a
        reclassification, or industries folded point in time with
        :func:`~factorlab.risk.groups.fold_thin_groups`): a label that is new
        gets a factor that is phased in.
    market_factor : bool
        Add an intercept, the "market" factor every asset loads on with 1.
    weight_col : str, optional
        Column with the market capitalization. Used for the regression weights
        (``sqrt`` of it), to centre the style exposures and to weight the
        industry and country constraints.
    universe_col : str, optional
        Boolean column marking the estimation universe (for example the
        ``in_universe`` flag of the equity data layer). Assets outside it are
        not used to estimate factor returns but still get exposures, specific
        returns and risk forecasts. Default: every row with a return.
    return_col, price_col : str
        Column with the asset's simple return over the bar. When it is absent,
        returns are computed from ``price_col``.
    exposure_lag : int
        The regression at date ``t`` uses exposures of ``t - exposure_lag``.
        Keep it >= 1 unless the characteristics are already lagged.
    regression_weights : {"auto", "sqrt_cap", "equal", "inv_specific_var"}
        ``"auto"`` is ``"sqrt_cap"`` when ``weight_col`` is given, else
        ``"equal"``. ``"inv_specific_var"`` runs a first pass, then weights each
        asset by the inverse of its lagged specific variance from that pass.
        With a calendar of events every one of these is divided by the
        multiple of the asset's variance on the bar (``event_weights``).
    standardize : bool
        ``False`` uses the style columns as they are (already standardized).
    exposure_clip : float, optional
        Winsorize standardized exposures at this many standard deviations.
    return_clip : float, optional
        Winsorize returns at this many robust standard deviations around the
        cross-sectional median before estimating factor returns. Specific
        returns are computed from the unclipped returns.
    vol_half_life, corr_half_life : float
        Half-lives, in bars, of the weights for factor volatilities and factor
        correlations.
    nw_lags : int
        Newey-West lags for factor volatilities (0: none). With ``L`` lags a
        factor's variance is the one of its returns over ``L + 1`` bars, per
        bar, with the autocovariances weighted ``1 - l / (L + 1)``. They matter
        when risk is predicted over several bars and factor returns are
        serially correlated: trending returns add risk over the holding
        period, reverting ones take some off. Each lag also adds estimation
        noise to every forecast. USE4 uses 5 lags for a one-month horizon. On
        S&P 500 stocks, 2016 to 2026, five lags here and two on correlations
        improved the forecast of the index for a model without the market
        factor's own forecast (``market_vol=None``), whose market factor
        reverts from day to day after a shock, and of nothing else; that
        forecast, the default, improves it four times as much, and beside it
        the lags made the index's forecast slightly worse. Over a month the
        minimum-variance portfolio built from the model with lags realised 6%
        less variance, which is within chance on eleven years
        (``examples/factor_risk_model_real_prices.py --parameters``). Measure
        the serial correlation of the factor returns before setting lags.
        The result stays a covariance per bar.
    bias_correction : bool
        Subtract the sampling-error covariance of the estimated factor returns.
        The correction is bounded: no factor and no combination of factors
        keeps less than 10% of the variance of its estimated returns. With a
        calendar of events and ``event_weights`` the sampling error is that
        of the weighted regressions, from the variance that each asset is
        forecast to have on the bar.
    shrinkage : float
        Shrink factor correlations towards zero by this share (0: none).
    specific_half_life : float
        Half-life, in bars, for specific variances.
    specific_nw_lags : int, optional
        Newey-West lags for specific variances. Default: ``nw_lags``. Serial
        correlation enters as a multiple of each asset's variance of one bar
        (its Newey-West variance over its variance without lags, not below
        0.25), blended with the median multiple for a short history, with
        the weight its variance has against its stand-in
        (``specific_structural``). The regressions are weighted by the
        variances of one bar. The specific returns of S&P 500 stocks have no
        serial correlation to speak of (five lags measure a multiple of
        0.99), and lags on them raised the bias statistic of optimized
        portfolios from 1.02 to 1.05: set ``specific_nw_lags=0`` next to
        ``nw_lags`` unless the specific returns of the universe call for them.
    specific_min_obs : int
        Specific returns that make a full history. The assets with as many
        set the typical variance of their size group, and the structural
        variance of short histories is fitted on them. With
        ``specific_structural=False`` it is also the number of returns after
        which an asset's own variance is used alone.
    specific_shrinkage : float
        Intensity of the shrinkage of specific volatilities towards the mean of
        their size decile (0: none; USE4 uses 0.1).
    dof_adjust : bool
        Divide squared residuals by ``1 - h_i`` (the regression leverage) so
        that specific variances are not understated in small universes.
    regime_half_life : float, optional
        Half-life of the volatility regime adjustment. ``None`` disables it.
        A shorter half-life follows a change in the level of volatility
        sooner and is noisier in calm markets; compare settings with
        :func:`~factorlab.risk.evaluation.evaluate_risk_model` over calm and
        stressed periods separately. The default of 21 bars (42 until
        December 2026) was chosen on S&P 500 stocks, 2016 to 2026: against 42
        it was better in every period on one-day forecasts and equal overall
        at a one-month horizon (``examples/factor_risk_model_real_prices.py``).
    eigen_adjust : bool
        Apply the eigenfactor adjustment. Sampling error spreads the
        eigenvalues of an estimated correlation matrix: the combinations of
        factors that look least risky are riskier than predicted, and an
        optimizer loads on exactly those. The bias of every eigenvalue is
        measured by simulation as in USE4 (methodology notes, appendix B):
        factor returns are drawn from the current estimate and this model's
        own estimator is applied to them. The eigenvalues are then rescaled
        and the eigenvectors kept. Two differences from USE4: the adjustment
        acts on the correlations of the estimated factor returns, before the
        sampling-error correction, so the volatility forecast of every single
        factor is unchanged; and each simulation starts from the correlations
        as corrected so far, because the raw estimate is itself too dispersed
        to stand for the truth. The effect grows with the number of factors
        and is largest while the history is short.
    eigen_scale : float
        Share of the simulated bias that is applied: 0 switches the adjustment
        off, 1 applies it as simulated. Real returns are neither normal nor
        stationary, so the simulation tends to understate the bias: the USE4
        notes report that 1.4 removed it fully for eigenfactors of US
        equities, and USE4 itself applies the simulated bias unscaled.
        Values above 1 amplify only the corrections that add risk.
    eigen_simulations : int
        Simulated histories per refresh.
    eigen_refresh : int
        Bars between two simulations of the bias (fewer while the history is
        short); the last simulated bias is used in between.
    random_state : int
        Seed of the simulations. The same seed gives the same forecasts.
    min_assets : int, optional
        Minimum number of assets in a cross-section for a regression. Default
        ``max(20, 3 * number of factors)``.
    min_history : int, optional
        Regressions needed before a factor covariance is reported. Default
        ``max(60, 2 * number of factors)``. A factor that starts later is
        phased in over the same number of its own returns: its variance is
        blended with the median variance of the established factors of its
        group (industries, countries or styles) and its correlations are shrunk towards
        zero, both in proportion to the history it still lacks. A variance
        from a handful of returns is no forecast, and in the regime
        adjustment one such factor would rescale all the others.
    ann_factor : int
        Bars per year, for reporting.
    country_col : str, optional
        Column with one country label per row, for a universe that spans
        several countries. Each label becomes a factor with 0/1 exposures,
        next to the industries: a stock then loads on the market, on its
        industry and on its country. The cap-weighted country factor returns
        are constrained to sum to zero, like the industry ones, so a country
        factor is the return of the country relative to the market, net of
        the industries and styles of its stocks. A label with few stocks
        gives a noisy factor: fold thin countries first
        (:func:`~factorlab.risk.groups.fold_thin_groups`). Rows without a
        label are left out, as for industries.
    market_vol : {"auto", "garch", "gjr"}, a forecaster or None
        The volatility forecast of the market factor. ``"garch"`` fits a
        GARCH(1,1) to the market factor's returns, ``"gjr"`` its asymmetric
        extension, both out of sample
        (:class:`~factorlab.risk.volatility.GarchVolatility`); pass a
        configured ``GarchVolatility``, or any object with ``fit(returns)``
        and ``forecast(horizon)`` (a series of variances per bar, each made
        with the returns up to its date), to set it up differently. ``None``
        treats the market factor like every other factor: it keeps the
        model's own exponentially weighted variance. ``"auto"``, the default,
        is ``"garch"`` for a model with a market factor and ``None`` for one
        without (the attribute holds the one in use). Until December 2026
        the default was ``None``.

        With a forecast the factor covariance is scaled as in the Barra Risk
        Model Handbook: the market factor's variance becomes the forecast,
        every other factor keeps its sensitivity to the market factor (their
        covariance over the market variance), and what that sensitivity does
        not explain keeps its covariance. So a portfolio's predicted variance
        changes by its squared sensitivity to the market factor times the
        change of the market variance, and a portfolio without that
        sensitivity is not touched. The forecast is one of estimated returns:
        the variance of their sampling error is taken off it, as for every
        factor. Dates before the forecaster's first forecast keep the model's
        own: a GARCH forecast starts after 252 returns of the market factor.
        A value other than ``"auto"`` and ``None`` needs ``market_factor``.

        On S&P 500 stocks, 2016 to 2026, ``"garch"`` took the mean absolute
        deviation of the index's 12-month bias statistics from 0.14 to 0.08
        and its QLIKE from 1.81 to 1.63, lower in six of seven periods (the
        minimum-variance portfolio: 0.12 to 0.08 and 1.54 to 1.44); random
        long-short portfolios changed only in the 2020 crash (bias statistic
        1.33 instead of 1.39) and predicted betas by 0.01. Tested date by date
        the gain of the index has a t-statistic of -4.4 at one day and -2.8
        over 21 days, and it was the one setting among those of the USE4
        notes with a clear gain at both horizons, which made it the default.
        The asymmetric model was not significantly better at one day and no
        better over a month (``examples/factor_risk_model_real_prices.py``).

        Its limit: with a forecast the market factor no longer takes the
        regime adjustment, so its variance follows only what the market's
        own returns have shown. On a simulated market without volatility
        clustering whose volatilities all double overnight, the forecast
        follows the step later than the model's own variance and leaves it
        sooner (bias statistic of the capitalization-weighted portfolio 1.49
        against 1.19 in the shock and 0.90 against 0.75 after it, 12 seeds);
        with clustering as in real markets the two are 1.24 and 1.18. Score
        ``market_vol=None`` beside the default when the market factor's
        history is short and calm
        (``examples/factor_risk_model_calibration.py``).
    horizon : int
        Bars the forecast is made for. The covariance stays per bar: it is
        the mean over the next ``horizon`` bars, so multiply by ``horizon``
        for the risk over the whole horizon. Two forecasts depend on it. The
        market factor's own (after a shock a GARCH forecast for the average
        day of next month is closer to the long-run level than the forecast
        for tomorrow), and with ``event_col`` the specific variances: an
        event bar among the next 21 adds a twenty-first of what it adds to
        the forecast for that bar alone. With ``regime_persistence`` the
        regime multiplier fades over the horizon too. So any value but 1
        needs a market factor with a forecast of its own (``market_vol``), a
        calendar (``event_col``) or ``regime_persistence``. With the last two
        an event tomorrow weighs more than one next month while volatility is
        high. The variances of the single factors are held: letting them return
        to a long-run level over the horizon was tried on S&P 500 stocks, 2016
        to 2026, and gave no clear gain. Serial correlation over the horizon is
        a separate matter: see ``nw_lags``.
    corr_nw_lags : int, optional
        Newey-West lags for factor correlations. Default: ``nw_lags``. USE4
        uses fewer lags for correlations (2) than for volatilities (5). A lag
        adds the cross-autocovariances of every pair of factors, and with
        them estimation noise in the correlations, which a portfolio built to
        have little risk picks up. The eigenfactor adjustment simulates the
        estimator with these lags.
    specific_nw_half_life : float, optional
        Half-life, in bars, of the weights that measure the serial
        correlation of specific returns. Default: ``specific_half_life``. The
        serial correlation of one stock over a few months is mostly noise, so
        a longer half-life than the one of the variance gives the same
        correction on average with less scatter from stock to stock (USE4
        uses 252 against 84). Without ``specific_nw_lags`` it has no effect.
    missing_exposures : str
        What an asset gets for a style it has no value for: a stock too
        young for a beta or a momentum, a characteristic its accounts do not
        give. ``"zero"`` (default): the neutral exposure, the mean of the
        estimation universe. ``"fit"``: the value fitted from its industry
        and its size (USE4 notes, section 2.2), which is the mean
        standardized exposure of its industry (the first group of 0/1
        factors) plus a common slope on the logarithm of capitalization,
        estimated inside industries on the estimation universe with the
        weights of the factor regressions. An industry with fewer than three
        values gives way to the whole cross-section, and a fitted value
        stays inside ``exposure_clip`` (inside the range of the universe's
        values on the date when the model does not standardize or clip).
        An asset that has a value keeps it, so without missing values the two
        settings are one model. On S&P 500 stocks listed late in a test
        (2,000 listings, see ``specific_structural``) the fitted values are
        closer than zero to the exposures the stocks have with their whole
        history, for every style (mean squared distance 0.50 of zero's for
        liquidity, 0.71 to 0.85 for the four that need returns), they leave
        less factor risk in the specific returns (squared, 1.20 times those
        with the whole history in the first five returns against 1.29), and
        the total risk of those stocks has a slightly lower QLIKE through
        the first 120 returns (by 0.004 to 0.012, t -2.0 to -4.0). For the
        33 stocks that really entered that index young since 2016, most of
        them spin-offs, it was slightly higher instead (by 0.009 to 0.021
        between 5 and 120 returns, t 2.1 to 2.5), and in the first year of a
        model the minimum-variance portfolio lost about what the least risky
        eigenfactors gained (t 2.2 and -2.4). The evidence is mixed, so the
        neutral exposure stays the default.
    specific_structural : bool
        How an asset with a short history gets its specific variance.
        ``True`` (default): the structural model of the USE4 notes (section
        5.1). The logarithm of the specific volatility of the assets with a
        full history (``specific_min_obs`` returns) is regressed on their
        factor exposures and on the logarithm of their capitalization, with
        the weights of the factor regressions, and a young asset gets the
        value fitted to its own, from a regression on the styles it has a
        value for. To that is added the risk of the factors it has no
        exposure to yet, whose returns stay in its specific returns until it
        has one: the factor covariance of the missing styles times the
        cross-sectional second moments of what the value in their place
        leaves unexplained. The asset's own variance takes over with a
        weight of ``h / (h + 40)`` after ``h`` returns, scaled to reach 1
        at 252 returns, or at the length of the longest history when the
        model itself is younger: an asset as old as the model keeps its own
        variance. ``False``: the rule of earlier versions, the median
        variance of the asset's size decile, replaced by the asset's own in
        a straight line over ``specific_min_obs`` returns. That rule also
        stays in force where no structural value can be fitted (fewer than
        30 assets with a full history, or fewer than three for each factor
        of the regression).

        The setting moves short histories and nothing else. Factor returns,
        specific returns and the factor covariance are the same under both.
        The regime adjustment of specific risk is read from the assets whose
        forecast is all their own history (a year of returns, or as many as
        the model has) when at least 30 of them have a return on the day,
        and from every asset, each against its whole forecast, when there
        are fewer: what a stand-in gets wrong about one asset is no news
        about the volatility regime, and with capitalization weights the
        return of one large young asset would otherwise move the specific
        risk of every other (the notes take every stock; among thousands
        the young ones have little weight). So an asset with a year of
        returns keeps its variance but for what the shrinkage to the mean of
        its size group passes on and for a regime multiplier that the young
        assets no longer move (0.05% of the variance on average on S&P 500
        stocks). On S&P 500 stocks listed
        late in a test (2,000 listings: a stock loses the start of its
        history and its characteristics are computed again from the rest),
        the old rule under-predicts specific risk with a bias statistic of
        1.23 in the first five returns and 1.13 in the next fifteen; the
        structural variance reads 1.03 and 0.99 with a lower QLIKE up to 120
        returns (t -3.6 to -5.9), and the total risk of those stocks 1.00
        and 0.97 against 1.11 and 1.05. The old rule's gap has two causes of
        about the same size. The median of a size decile is a low stand-in
        for variances that are skewed to the right: the stocks with a year
        of returns read 1.16 against it and 1.06 against their own
        forecasts. And the specific returns of a stock without exposures
        contain factor risk: squared, they are 1.29 times those of the same
        stock with its whole history. The first days of a real new listing
        stay under-predicted: 2.2 against 2.8 in the first five returns of
        the stocks that entered that index young since 2016, most of them
        spin-offs, whose first days no cross-section of seasoned stocks
        describes
        (``examples/factor_risk_model_real_prices.py --short-histories``).
    event_col : str, optional
        Panel column with the number of bars from each date to the asset's
        next scheduled event, as known at the close of the date: 1 when the
        event is the next bar, NaN when none is scheduled. The event meant
        is the bar on which the market reacts to a company's earnings
        release: :func:`~factorlab.risk.events.reaction_dates` finds that
        bar from the time of a release and
        :func:`~factorlab.risk.events.bars_to_next_event` writes the
        column. Default ``None``: no calendar, and the model of before.

        The specific variance of a stock is not spread evenly over the
        quarter. On S&P 500 stocks, 2016 to 2026, the reaction bar is 1.7%
        of the stock-days and holds 21% of the specific variance: for the
        average stock, 21 times an ordinary bar's. A model without the
        calendar averages those bars into all the others. Its forecasts
        have a bias statistic of 3.96 on the reaction bar and 0.92 on
        ordinary bars, and a large reaction lifts the asset's forecast for
        months although the next release is a quarter away. With the
        column:

        - An asset's variance is the variance of its ordinary bars. The
          event bar stays out of it. The other bars of ``event_window``
          count, each squared return divided by the multiplier of its
          place: a week after a release a return is still a sample of the
          asset's variance, only larger by a known factor.
        - Each bar of the window has a multiplier, common to all assets:
          the mean over past events, exponentially weighted
          (``event_half_life``), of the squared specific return over the
          variance of an ordinary bar predicted for it. On the event bar
          it is scaled by the asset's own history (``event_shrinkage``).
        - The regime adjustment of specific risk is read off the bars that
          are not event bars: on a day when many companies report it would
          otherwise rise for every asset.
        - The forecast of a date holds the multiplier of the bar it is
          made for, or the mean over the bars of ``horizon``. The column
          knows one event ahead, so the horizon should not be longer than
          the gap between two events (63 bars for quarterly releases): the
          later ones would count as ordinary bars, and the model warns.
        - With ``max_stale_bars``, an event on a bar on which the asset
          did not trade moves to its next return, which spans the gap.

        The regressions know the calendar too (``event_weights``, the
        default): an asset weighs less on the bars of its window, so the
        factor returns, the specific returns and the factor covariance
        are no longer those of the model without the column. With
        ``event_weights=False`` they are, element by element, and only
        specific variances change. Either way a column that marks no event
        gives the model without it exactly, and a forecast uses the
        calendar and the returns up to its own date.

        What the calendar does for specific risk was measured with
        ``event_weights=False``, so that both models are scored on the same
        specific returns. On the S&P 500 the bias statistic becomes 1.00
        on the reaction bar, 1.01 on the bar after (from 1.33) and 1.03 on
        ordinary bars, and the QLIKE per stock-day falls by 0.222
        (t -14.8): by 13.7 on the reaction bar and by 0.018 on ordinary
        bars (t -3.8). In portfolios the gain is where specific risk is:
        the stocks that report on the next bar, held together, go from
        1.93 to 1.00, portfolios of five stocks, the tracking error of
        portfolios of twenty and the minimum-variance portfolio have a
        lower QLIKE (t -9.5, -6.6 and -4.3), and the index is all but
        unchanged. A calendar with every fifth release a bar off keeps 91%
        of the gain, one without the time of day 94%, and one of random
        dates costs a hundredth of it. With the weights every one of these
        bias statistics is within 0.005 of its value without them (README,
        section 5.7).

        The dates have to be known ahead, as those of earnings releases
        are: a history built from the releases that took place treats each
        as scheduled. A surprise announcement was not, and should not be
        in the column.
    event_window : (int, int)
        Bars before and after the event bar that get a multiplier of their
        own, each from 0 to 20. Default ``(1, 5)``: on the S&P 500 the
        variance is 1.24 times an ordinary bar's the bar before a reaction
        and 2.46, 1.55, 1.28, 1.24 and 1.15 times on the five bars after
        it, no different two to five bars before, and within a tenth of
        an ordinary bar's from the sixth bar after (a window of ten bars
        after forecasts no better: QLIKE -0.000, t -0.6). A longer window
        costs an asset none of its history, since every bar but the event
        bar still counts, but each place adds a multiplier to estimate,
        which a universe of twenty stocks does with noise.
    event_half_life : float
        Half-life, in bars, of the weights of past events in the common
        multipliers. Default 252. The multiplier of the reaction bar moved
        between 15 and 26 on the S&P 500 from 2016 to 2026.
    event_shrinkage : float or None
        How far an asset's own multiplier on the event bar follows its own
        history: its past ratios to the common multiplier of their day are
        averaged with this many events at 1. Default 8, two years of
        quarterly releases. Some companies move several times more on
        their release than others, year after year (on the S&P 500 the
        own multiplier runs from 7.6 at the 5th percentile to 46 at the
        95th), and following that lowers the QLIKE of the reaction bar by
        0.132 (t -10.4). ``None``: the common multiplier for every asset.
        The other bars of the window always use the common one: an asset's
        own history there was tried and forecast no better.
    event_weights : bool
        With ``event_col``: divide the regression weight of an asset by the
        multiple of an ordinary bar's variance that the bar of the
        regression holds for it, as the model knew it the day before (the
        multiplier of the bar's place in the window, on the event bar the
        asset's own). Default ``True``. Without a calendar, or with one
        that marks no event, it changes nothing.

        A regression that weighs a reporting stock like any other lets its
        jump into the factor returns of the day and, through them, into
        the specific returns of every other stock. A regression weight is
        the inverse of a variance, and the model forecasts that variance:
        with the weights the regressions are the weighted least squares of
        the model's own forecast for the bar. The multipliers come from
        the model itself, so it runs the regressions three times: with
        ordinary weights, with the multipliers of that pass, and with those
        of the second pass, whose residuals also give the variances of an
        ordinary bar that go into the sampling error of the factor returns
        (``bias_correction``). Read off the first pass those are too high,
        by 5% in a universe of 40 assets, since its residuals still hold
        the returns of the reporting assets. On the S&P 500 panel a fit
        takes 39 seconds instead of 27.

        On the S&P 500, 2016 to 2026, the regression takes back 0.3% of
        the return of a stock on its reaction bar instead of 4.0%. On the
        tenth of the days with the most releases (5.6% of the members or
        more) the variance of the industry factor returns is 27% lower and
        that of the styles 17%; over all days 8% and 5%, and 0.4% for the
        market factor. What went was noise: with the regressions run on a
        random half of the members, the factor returns leave 2.1% less of
        the other half's variance unexplained on ordinary bars (t -9.7)
        and 9.6% less on those busiest days. In simulated markets, where
        the true factor returns are known, their error falls by 9%, in
        universes of 200 and of 40 stocks alike.

        Risk forecasts gain where the universe is small. In thirty
        universes of 20 S&P 500 stocks the QLIKE of a stock's total
        variance falls by 0.005 (t -4.3) and that of every portfolio tested
        falls too (t -1.5 to -4.0). With all members the forecasts are the
        same within noise for indices and random portfolios, a little
        better for single stocks and the minimum-variance portfolio
        (t -1.6 and -2.7), and a little worse for the active risk of an
        industry held against the index and of twenty random stocks (bias
        statistic 1.046 and 1.048 against 1.024 and 1.034; QLIKE +0.004
        and +0.002, t 2.1 and 2.3). The industry and style factors are
        forecast with 6% to 7% less variance, and that is closer to the
        variance of the true factor returns as two halves of the index
        measure it (the mean product of the factor returns estimated on
        each half, which share nothing but the true ones): its ratio to
        the forecast goes from 0.88-0.91 to 0.93-0.96 for the industries
        and from 0.94-0.96 to 0.96-0.99 for the styles. Active risk, which
        the model reads too low with or without a calendar (1.045 and
        1.062), had part of that gap covered by factor variances that
        were too high (README, section 5.7).

        ``False``: the regressions of the model without the calendar.
    regime_persistence : float or None
        ``None`` (default): the volatility regime adjustment is an
        exponential average that keeps its last value for every horizon, as
        in USE4. A number between 0 and 1 lets the multiplier return to
        normal: the bar's news moves it by ``regime_gain`` and its distance
        from 1 shrinks by this factor every bar, so the forecast for
        ``horizon`` bars is ``1 + (v - 1) (1 - p^h) / (h (1 - p))``. An
        average that keeps its last value has to be slow to be any good for a
        month and is then late for tomorrow; one that fades can be quick. On
        S&P 500 stocks, 2016 to 2026, next to the GARCH market factor and
        with both numbers chosen every year on the past only (0.90 or 0.95,
        gain 0.10 or 0.15), the QLIKE of lists of 20 stocks against the
        average stock fell by 0.024 one day ahead (t -3.5) and by 0.019 a
        month ahead (t -3.5), with the same sign in both halves; the
        volatility of minimum variance portfolios did not change. A quick
        average without the return to 1 did less at one day and nothing at a
        month. Start with 0.95. The idea of a state that updates the
        volatilities between two estimates is in Paleologo (2025, section
        6.3.3); the fading and its horizon are those of a GARCH process.
    regime_gain : float
        Share of the bar's news that enters the multiplier when
        ``regime_persistence`` is set. ``regime_half_life`` then only
        switches the adjustment on.

    Attributes
    ----------
    factors_ : list of str
        Factor names: ``"market"``, the industry labels, the country labels,
        the style columns.
    factor_groups_ : dict
        Factor names by group: ``"market"``, ``"industry"``, ``"country"``
        (only with ``country_col``) and ``"style"``.
    factor_returns_ : pd.DataFrame
        Estimated factor returns (dates x factors).
    specific_returns_ : pd.DataFrame
        Specific returns (dates x assets).
    r2_, n_obs_ : pd.Series
        Weighted R-squared and number of assets of each regression. The
        R-squared is descriptive only; do not select models with it.
    t_stats_ : pd.DataFrame
        t-statistics of the factor returns.
    regime_multiplier_ : pd.DataFrame
        Variance multipliers of the regime adjustment (``factor``, ``specific``).
        They compare the returns of one bar with the variances predicted for
        one bar, so Newey-West lags do not change them.
        With ``market_vol`` (the default for a model with a market factor)
        there is a column ``market``: the market factor's variance over the
        one it would have without any adjustment.
    market_vol_ : forecaster or None
        With ``market_vol``: the fitted forecaster of the market factor's
        variance (for a ``GarchVolatility``, ``parameters_`` holds the
        estimates date by date). ``None`` without it.
    eigen_bias_ : pd.DataFrame or None
        With ``eigen_adjust``: the volatility multiplier applied to each
        eigenvector of the factor correlations (dates x rank; rank 0 is the
        smallest eigenvalue). Above 1 the adjustment added risk. Only factors
        with ``min_history`` returns of their own take part, so there are as
        many values per date as such factors.
    event_multiplier_ : pd.DataFrame or None
        With ``event_col``: the common multiplier of each bar of the event
        window as known at the close of each date (dates x places; column
        0 is the event bar, 1 the bar after, -1 the bar before). ``None``
        without a calendar. :meth:`event_multipliers` has what the
        calendar puts into each asset's forecast and :meth:`event_offsets`
        the place of every bar.
    """

    def __init__(
        self,
        style_factors: Sequence[str] = (),
        industry_col: Optional[str] = None,
        market_factor: bool = True,
        weight_col: Optional[str] = None,
        universe_col: Optional[str] = None,
        return_col: str = "ret",
        price_col: str = "close",
        exposure_lag: int = 1,
        regression_weights: str = "auto",
        standardize: bool = True,
        exposure_clip: Optional[float] = 3.0,
        return_clip: Optional[float] = 10.0,
        vol_half_life: float = 84.0,
        corr_half_life: float = 252.0,
        nw_lags: int = 0,
        bias_correction: bool = True,
        shrinkage: float = 0.0,
        specific_half_life: float = 84.0,
        specific_nw_lags: Optional[int] = None,
        specific_min_obs: int = 60,
        specific_shrinkage: float = 0.1,
        dof_adjust: bool = True,
        regime_half_life: Optional[float] = 21.0,
        eigen_adjust: bool = True,
        eigen_scale: float = 1.0,
        eigen_simulations: int = 50,
        eigen_refresh: int = 63,
        random_state: int = 0,
        min_assets: Optional[int] = None,
        min_history: Optional[int] = None,
        ann_factor: int = 252,
        country_col: Optional[str] = None,
        max_stale_bars: int = 0,
        market_vol: Any = "auto",
        horizon: int = 1,
        corr_nw_lags: Optional[int] = None,
        specific_nw_half_life: Optional[float] = None,
        missing_exposures: str = "zero",
        specific_structural: bool = True,
        event_col: Optional[str] = None,
        event_window: Tuple[int, int] = (1, 5),
        event_half_life: float = 252.0,
        event_shrinkage: Optional[float] = 8.0,
        regime_persistence: Optional[float] = None,
        regime_gain: float = 0.1,
        event_weights: bool = True,
    ):
        self.style_factors = [str(c) for c in style_factors]
        if len(set(self.style_factors)) != len(self.style_factors):
            raise ValueError("style_factors contains duplicates.")
        if not self.style_factors and industry_col is None and country_col is None and not market_factor:
            raise ValueError("The model needs at least one factor: a style, industries, countries or the market factor.")
        if country_col is not None and country_col == industry_col:
            raise ValueError("industry_col and country_col name the same column.")
        if regression_weights not in {"auto", "sqrt_cap", "equal", "inv_specific_var"}:
            raise ValueError("regression_weights must be 'auto', 'sqrt_cap', 'equal' or 'inv_specific_var'.")
        if regression_weights == "sqrt_cap" and weight_col is None:
            raise ValueError("regression_weights='sqrt_cap' needs weight_col.")
        if int(exposure_lag) < 0:
            raise ValueError("exposure_lag must be >= 0.")
        if int(max_stale_bars) < 0:
            raise ValueError("max_stale_bars must be >= 0.")
        for name, value in (("vol_half_life", vol_half_life), ("corr_half_life", corr_half_life),
                            ("specific_half_life", specific_half_life)):
            if not float(value) > 0.0:
                raise ValueError(f"{name} must be > 0.")
        if regime_half_life is not None and not float(regime_half_life) > 0.0:
            raise ValueError("regime_half_life must be > 0 or None.")
        if regime_persistence is not None:
            if regime_half_life is None:
                raise ValueError("regime_persistence describes the regime adjustment, which regime_half_life=None switches off.")
            if not 0.0 <= float(regime_persistence) <= 1.0:
                raise ValueError("regime_persistence must be between 0 and 1, or None.")
            if not 0.0 < float(regime_gain) <= 1.0:
                raise ValueError("regime_gain must be above 0 and at most 1.")
        if int(nw_lags) < 0 or (specific_nw_lags is not None and int(specific_nw_lags) < 0) \
                or (corr_nw_lags is not None and int(corr_nw_lags) < 0):
            raise ValueError("Newey-West lags must be >= 0.")
        if specific_nw_half_life is not None and not float(specific_nw_half_life) > 0.0:
            raise ValueError("specific_nw_half_life must be > 0 or None.")
        if not 0.0 <= float(shrinkage) <= 1.0:
            raise ValueError("shrinkage must be in [0, 1].")
        if float(specific_shrinkage) < 0.0:
            raise ValueError("specific_shrinkage must be >= 0.")
        if int(specific_min_obs) < 1:
            raise ValueError("specific_min_obs must be >= 1.")
        for name, value in (("exposure_clip", exposure_clip), ("return_clip", return_clip)):
            if value is not None and not float(value) > 0.0:
                raise ValueError(f"{name} must be > 0 or None.")
        if float(eigen_scale) < 0.0:
            raise ValueError("eigen_scale must be >= 0.")
        if int(eigen_simulations) < 1 or int(eigen_refresh) < 1:
            raise ValueError("eigen_simulations and eigen_refresh must be >= 1.")
        if int(random_state) < 0:
            raise ValueError("random_state must be >= 0.")
        if isinstance(market_vol, str) and market_vol == "auto":
            market_vol = "garch" if market_factor else None
        if isinstance(market_vol, str):
            if market_vol not in {"garch", "gjr", "har", "log_har"}:
                raise ValueError("market_vol must be 'auto', 'garch', 'gjr', 'har', 'log_har', a forecaster with fit() and forecast(), or None.")
        elif market_vol is not None and not (callable(getattr(market_vol, "fit", None))
                                             and callable(getattr(market_vol, "forecast", None))):
            raise ValueError("market_vol must be 'auto', 'garch', 'gjr', 'har', 'log_har', a forecaster with fit() and forecast(), or None.")
        if market_vol is not None and not market_factor:
            raise ValueError("market_vol needs market_factor=True: it is the market factor's volatility forecast.")
        if missing_exposures not in {"zero", "fit"}:
            raise ValueError("missing_exposures must be 'zero' or 'fit'.")
        if int(horizon) < 1:
            raise ValueError("horizon must be >= 1.")
        if int(horizon) != 1 and market_vol is None and event_col is None and regime_persistence is None:
            raise ValueError("horizon changes the market factor's own forecast, the specific risk of scheduled events and a regime "
                             "multiplier that fades: it needs a market factor with market_vol, event_col or regime_persistence, "
                             "or leave it at 1.")
        try:
            window = (int(event_window[0]), int(event_window[1]))
            if len(event_window) != 2 or min(window) < 0 or max(window) > 20:
                raise ValueError
        except (TypeError, ValueError, IndexError):
            raise ValueError("event_window must be (bars before, bars after) the event bar, each from 0 to 20.") from None
        if not float(event_half_life) > 0.0:
            raise ValueError("event_half_life must be > 0.")
        if event_shrinkage is not None and not float(event_shrinkage) > 0.0:
            raise ValueError("event_shrinkage must be > 0, or None for one multiplier for all assets.")
        if not isinstance(event_weights, (bool, np.bool_)):
            raise ValueError("event_weights must be True or False.")

        self.industry_col = industry_col
        self.country_col = country_col
        self.market_factor = bool(market_factor)
        self.weight_col = weight_col
        self.universe_col = universe_col
        self.return_col = return_col
        self.price_col = price_col
        self.exposure_lag = int(exposure_lag)
        self.regression_weights = regression_weights
        self.standardize = bool(standardize)
        self.exposure_clip = None if exposure_clip is None else float(exposure_clip)
        self.return_clip = None if return_clip is None else float(return_clip)
        self.vol_half_life = float(vol_half_life)
        self.corr_half_life = float(corr_half_life)
        self.nw_lags = int(nw_lags)
        self.corr_nw_lags = self.nw_lags if corr_nw_lags is None else int(corr_nw_lags)
        self.bias_correction = bool(bias_correction)
        self.shrinkage = float(shrinkage)
        self.specific_half_life = float(specific_half_life)
        self.specific_nw_lags = self.nw_lags if specific_nw_lags is None else int(specific_nw_lags)
        self.specific_nw_half_life = None if specific_nw_half_life is None else float(specific_nw_half_life)
        self.specific_min_obs = int(specific_min_obs)
        self.specific_shrinkage = float(specific_shrinkage)
        self.dof_adjust = bool(dof_adjust)
        self.regime_half_life = None if regime_half_life is None else float(regime_half_life)
        self.regime_persistence = None if regime_persistence is None else float(regime_persistence)
        self.regime_gain = float(regime_gain)
        self.eigen_adjust = bool(eigen_adjust)
        self.eigen_scale = float(eigen_scale)
        self.eigen_simulations = int(eigen_simulations)
        self.eigen_refresh = int(eigen_refresh)
        self.random_state = int(random_state)
        self.min_assets = None if min_assets is None else int(min_assets)
        self.min_history = None if min_history is None else int(min_history)
        self.ann_factor = int(ann_factor)
        self.max_stale_bars = int(max_stale_bars)
        self.market_vol = market_vol
        self.horizon = int(horizon)
        self.missing_exposures = missing_exposures
        self.specific_structural = bool(specific_structural)
        self.event_col = event_col
        self.event_window = window
        self.event_half_life = float(event_half_life)
        self.event_shrinkage = None if event_shrinkage is None else float(event_shrinkage)
        self.event_weights = bool(event_weights)
        self._fitted = False

    # ------------------------------------------------------------------------------------------ data
    def _prepare(self, panel: pd.DataFrame) -> _Data:
        if not isinstance(panel, pd.DataFrame) or not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise TypeError("panel must be a DataFrame indexed by (date, asset).")
        needed = list(self.style_factors)
        needed += [c for c in (self.industry_col, self.country_col, self.weight_col, self.universe_col, self.event_col)
                   if c is not None]
        has_ret = self.return_col in panel.columns
        if not has_ret and self.price_col not in panel.columns:
            raise ValueError(f"panel needs a '{self.return_col}' column of returns or a '{self.price_col}' column of prices.")
        missing = [c for c in needed if c not in panel.columns]
        if missing:
            raise ValueError(f"panel is missing column(s): {missing}")
        if panel.index.has_duplicates:
            raise ValueError("panel has duplicate (date, asset) rows.")

        d = _Data()
        lvl_dates, lvl_assets = panel.index.get_level_values(0), panel.index.get_level_values(1)
        d.dates = pd.Index(lvl_dates.unique()).sort_values()
        d.assets = pd.Index(lvl_assets.unique()).sort_values()
        di, ai = d.dates.get_indexer(lvl_dates), d.assets.get_indexer(lvl_assets)
        T, N = len(d.dates), len(d.assets)
        if T < 3 or N < 3:
            raise ValueError(f"panel is too small for a factor model ({T} dates, {N} assets).")

        def wide(values: Any, fill: Any = np.nan, dtype: Any = float) -> np.ndarray:
            out = np.full((T, N), fill, dtype=dtype)
            out[di, ai] = values
            return out

        def carry_stale(arr: np.ndarray, present_mask: np.ndarray, limit: int) -> np.ndarray:
            if limit <= 0:
                return arr
            out = arr.copy()
            age = np.full(N, limit + 1, dtype=np.int32)
            for t in range(T):
                here = present_mask[t]
                age = np.where(here, 0, age + 1)
                fill_mask = (~here) & (age <= limit)
                if t > 0 and fill_mask.any():
                    out[t, fill_mask] = out[t - 1, fill_mask]
            return out

        raw_present = wide(True, fill=False, dtype=bool)
        stale_limit = self.max_stale_bars
        d.present = carry_stale(raw_present, raw_present, stale_limit) if stale_limit > 0 else raw_present
        if has_ret:
            ret = wide(pd.to_numeric(panel[self.return_col], errors="coerce").to_numpy(dtype=float))
        else:
            px = wide(pd.to_numeric(panel[self.price_col], errors="coerce").to_numpy(dtype=float))
            px = np.where(px > 0.0, px, np.nan)
            px_prev = carry_stale(px, np.isfinite(px), stale_limit) if stale_limit > 0 else px
            ret = np.full((T, N), np.nan)
            ret[1:] = np.where(np.isfinite(px[1:]), px[1:] / px_prev[:-1] - 1.0, np.nan)
        d.ret = np.where(np.isfinite(ret), ret, np.nan)

        if self.universe_col is not None:
            flag = panel[self.universe_col]
            flag = flag.where(flag.notna(), False).astype(bool).to_numpy()
            d.univ = wide(flag, fill=False, dtype=bool)
            if stale_limit > 0:
                d.univ = carry_stale(d.univ, raw_present, stale_limit)
        else:
            d.univ = d.present.copy()

        if self.weight_col is not None:
            cap = wide(pd.to_numeric(panel[self.weight_col], errors="coerce").to_numpy(dtype=float))
            d.cap = np.where(np.isfinite(cap) & (cap > 0.0), cap, np.nan)
            if stale_limit > 0:
                d.cap = carry_stale(d.cap, raw_present, stale_limit)

        for kind, column in (("industry", self.industry_col), ("country", self.country_col)):
            if column is None:
                continue
            cat = pd.Categorical(panel[column])
            labels = [str(c) for c in cat.categories]
            if len(set(labels)) != len(labels):
                raise ValueError(f"{kind.capitalize()} labels are not unique once converted to text.")
            codes = wide(np.asarray(cat.codes, dtype=np.int32), fill=-1, dtype=np.int32)
            if stale_limit > 0:
                codes = carry_stale(codes, raw_present, stale_limit)
            d.groups.append(_Group(kind, column, labels, codes))

        Ks = len(self.style_factors)
        if Ks:
            d.Z = np.zeros((T, N, Ks), dtype=np.float32)
            d.style_active = np.zeros((T, Ks), dtype=bool)
            d.style_coverage = np.zeros((T, Ks), dtype=np.float32)
            members = np.maximum(d.univ.sum(axis=1), 1)
            for k, col in enumerate(self.style_factors):
                raw = wide(pd.to_numeric(panel[col], errors="coerce").to_numpy(dtype=float))
                if stale_limit > 0:
                    raw = carry_stale(raw, raw_present, stale_limit)
                if self.standardize:
                    z, active = _standardize(raw, d.univ, d.cap, self.exposure_clip)
                else:
                    z = np.where(np.isfinite(raw), raw, np.nan)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        active = np.nanstd(np.where(d.univ, z, np.nan), axis=1) > 1e-12
                d.style_active[:, k] = active & np.isfinite(z).any(axis=1)
                d.style_coverage[:, k] = (np.isfinite(z) & d.univ).sum(axis=1) / members
                d.Z[:, :, k] = np.where(np.isfinite(z), z, np.nan)
            if self.specific_structural:
                d.missing = d.present[:, :, None] & ~np.isfinite(d.Z)
            if self.specific_structural or self.missing_exposures == "fit":
                d.exposure_error = _fill_exposures(d.Z, d.present, d.univ, d.cap, d.groups[0].codes if d.groups else None,
                                                   self.exposure_clip if self.standardize else None,
                                                   self.missing_exposures == "fit", self.specific_structural)
            np.nan_to_num(d.Z, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        d.avail = d.present.copy()
        for group in d.groups:
            d.avail &= group.codes >= 0
        if self.event_col is not None:
            self._prepare_events(d, wide(pd.to_numeric(panel[self.event_col], errors="coerce").to_numpy(dtype=float)), raw_present)
        return d

    def _event_place(self, bar: int, scheduled: np.ndarray, latest: np.ndarray) -> np.ndarray:
        """
        Place of bar number ``bar`` in each asset's event window (0: the event bar, 1: the bar after, -1: the bar
        before, ``_NO_EVENT``: outside), from the number of the event bar that is scheduled (``scheduled``, -1:
        none) and of the asset's latest event bar (``latest``, -1: none). The event bar itself comes first, then
        the bars after an event, then the bars before one.
        """
        before, after = self.event_window
        place = np.full(len(scheduled), _NO_EVENT, dtype=np.int8)
        known = scheduled >= 0
        if before:
            to_go = scheduled - bar
            hit = known & (to_go >= 1) & (to_go <= before)
            place[hit] = -to_go[hit]
        if after:
            # after an event that has taken place, or after one scheduled between now and the bar
            for start, valid in ((latest, latest >= 0), (scheduled, known)):
                since = bar - start
                hit = valid & (since >= 1) & (since <= after)
                place[hit] = since[hit]
        place[known & (scheduled == bar)] = 0
        return place

    def _prepare_events(self, d: _Data, to_go: np.ndarray, in_panel: np.ndarray) -> None:
        """
        Read the event calendar: ``to_go`` (dates x assets) is the number of bars from each date to the asset's
        next scheduled event, as known at its close. An asset without a row on a date keeps the bar it had
        scheduled; a row without a number says that no event is scheduled.

        With ``max_stale_bars`` the return after a gap is the return over the whole gap. An event on a bar on which
        the asset has no return is therefore carried to its next one, for as long as the model accepts such a return:
        that is the return with the reaction in it.
        """
        T, N = to_go.shape
        traded, carry = np.isfinite(d.ret), self.max_stale_bars
        told = np.isfinite(to_go) & (to_go >= 1.0)
        if told.any() and not np.all(to_go[told] == np.round(to_go[told])):
            raise ValueError(f"'{self.event_col}' must hold whole numbers of bars to the asset's next event (1: the next bar).")
        steps = np.where(told, np.minimum(to_go, 1e9), 0.0).astype(np.int64)
        d.event_offset = np.full((T, N), _NO_EVENT, dtype=np.int8)
        d.event_next = np.full((T, N), -1, dtype=np.int64)
        d.event_last = np.full((T, N), -1, dtype=np.int64)
        scheduled = np.full(N, -1, dtype=np.int64)
        latest = np.full(N, -1, dtype=np.int64)
        late = np.zeros(N, dtype=np.int64)                          # bars the event that is due has been carried
        for t in range(T):
            # what the close of t - 1 knew about bar t
            d.event_offset[t] = self._event_place(t, scheduled, latest)
            due = scheduled == t
            waits = due & ~traded[t] & (late < carry)
            late = np.where(waits, late + 1, 0)
            latest = np.where(due & ~waits, t, latest)
            scheduled = np.where(in_panel[t], np.where(told[t], t + steps[t], -1), np.where(scheduled > t, scheduled, -1))
            scheduled = np.where(waits, t + 1, scheduled)
            d.event_next[t] = scheduled
            d.event_last[t] = latest
        with_return = np.isfinite(d.ret)
        if with_return.any() and (d.event_offset != _NO_EVENT)[with_return].mean() > 0.5:
            raise ValueError(
                f"'{self.event_col}' puts more than half of the returns inside an event window: it must hold the number of "
                "bars to each asset's next scheduled event (1 on the bar before it), and the window should be a few bars."
            )
        if self.horizon > 1:
            asset, bar = np.nonzero((d.event_offset == 0).T)
            gaps = np.diff(bar)[np.diff(asset) == 0]
            if len(gaps) and self.horizon > float(np.median(gaps)):
                warnings.warn(
                    f"FactorRiskModel: horizon is {self.horizon} bars and the events of an asset are {float(np.median(gaps)):.0f} bars "
                    f"apart. '{self.event_col}' holds the next event only, so the later ones inside the horizon count as ordinary "
                    "bars and the specific variances are too low. Use a horizon up to the gap between two events.",
                    UserWarning, stacklevel=4,
                )

    # ------------------------------------------------------------------------------------- regressions
    def _weights(self, d: _Data, s: int, mode: str, spec_var: Optional[np.ndarray]) -> np.ndarray:
        """
        Regression weights of the assets at date index ``s``, for the bar ``s + exposure_lag``.

        With ``event_weights`` and a calendar they are divided by the multiple of an ordinary bar's variance
        that the bar holds for each asset (``_Data.event_scale``): a weight is the inverse of a variance, and
        on the bar an asset reports its variance is that many times the one its weight was set for. The
        quantiles that bound the weights of ``"inv_specific_var"`` are those of ordinary bars.
        """
        w = self._ordinary_weights(d, s, mode, spec_var)
        if d.event_scale is not None:
            w = w / d.event_scale[s]
        return w

    @staticmethod
    def _ordinary_weights(d: _Data, s: int, mode: str, spec_var: Optional[np.ndarray]) -> np.ndarray:
        N = len(d.assets)
        if mode == "sqrt_cap":
            return np.sqrt(d.cap[s])
        if mode == "inv_specific_var" and spec_var is not None:
            v = spec_var[s]
            ok = np.isfinite(v) & (v > 0.0)
            if ok.sum() >= 5:
                lo, hi = np.quantile(v[ok], [0.05, 0.95])
                filled = np.where(ok, v, np.median(v[ok]))
                return 1.0 / np.clip(filled, max(lo, 1e-300), max(hi, 1e-300))
            return np.sqrt(d.cap[s]) if d.cap is not None else np.ones(N)
        return np.ones(N)

    def _regression_scale(self, ahead: np.ndarray) -> np.ndarray:
        """
        ``_Data.event_scale`` from the multiples of ``_event_multipliers`` (its third value: at each date, the
        multiple of the bar ``max(exposure_lag, 1)`` bars on). Without a lag the weights of a date are for its own
        bar, and the multiple is what the close before knew about it.
        """
        if self.exposure_lag == 0:
            return np.vstack([np.ones((1, ahead.shape[1])), ahead[:-1]])
        return ahead

    def _scale_of_bar(self, d: _Data) -> Optional[np.ndarray]:
        """
        With ``event_weights``: the multiple that the regression of each bar took for each asset (dates x assets),
        which is ``_Data.event_scale`` of the date its weights are from. ``None`` when the weights know no calendar.
        """
        if d.event_scale is None or self.exposure_lag == 0:
            return d.event_scale
        out = np.ones_like(d.event_scale)
        out[self.exposure_lag:] = d.event_scale[:-self.exposure_lag]
        return out

    def _cross_section(self, d: _Data, s: int, idx: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Design matrix of the assets ``idx`` at date index ``s`` and the pure factor portfolios.

        Returns ``X`` (n x k), ``cols`` (global indices of the k factors used) and ``P`` (k x n), the
        matrix with ``f = P r``: row ``j`` is the portfolio with unit exposure to factor ``j`` and zero
        exposure to the others, in the metric of the regression weights.
        """
        n = len(idx)
        blocks: List[np.ndarray] = []
        cols: List[int] = []
        constrained: List[Tuple[List[int], np.ndarray]] = []   # design columns and cap shares of each constrained group
        if self.market_factor:
            blocks.append(np.ones((n, 1)))
            cols.append(0)
        for number, group in enumerate(d.groups):
            codes = group.codes[s, idx]
            present = np.unique(codes)
            dummies = (codes[:, None] == present[None, :]).astype(float)
            pos = list(range(len(cols), len(cols) + len(present)))
            blocks.append(dummies)
            cols.extend((group.offset + present).tolist())
            if self.market_factor or number > 0:
                # the dummies of a group add up to the intercept (the market factor, or the first group)
                capw = d.cap[s, idx] if d.cap is not None else np.ones(n)
                capw = np.where(np.isfinite(capw) & (capw > 0.0), capw, 0.0)
                share = dummies.T @ (capw if capw.sum() > 0.0 else np.ones(n))
                constrained.append((pos, share / share.sum()))
        if d.Z is not None:
            act = np.flatnonzero(d.style_active[s])
            if len(act):
                blocks.append(d.Z[s][idx][:, act].astype(float))
                cols.extend((self._style_offset + act).tolist())
        X = np.hstack(blocks)
        k = X.shape[1]

        Q: Optional[np.ndarray] = None
        if constrained:
            # sum_j share_j f_j = 0 within each group: express its largest member through the others,
            # then QR-orthonormalize the nullspace basis so minimum-norm collinear fallbacks are reference-invariant.
            drops = [pos[int(np.argmax(share))] for pos, share in constrained]
            keep = [i for i in range(k) if i not in drops]
            C = np.zeros((k, len(keep)))
            C[keep, np.arange(len(keep))] = 1.0
            for (pos, share), drop in zip(constrained, drops):
                last = pos.index(drop)
                for j, member in enumerate(pos):
                    if j != last:
                        C[drop, keep.index(member)] = -share[j] / share[last]
            Q, _ = np.linalg.qr(C, mode="reduced") if C.shape[1] > 0 else (C, None)

        sw = np.sqrt(w / w.mean())
        A = (X @ Q if Q is not None else X) * sw[:, None]
        if A.shape[1] == 0:
            return X, np.asarray(cols, dtype=int), np.zeros((k, n))
        gram = A.T @ A
        scale = np.sqrt(np.maximum(np.diag(gram), 1e-300))
        eig = np.linalg.eigvalsh(gram / np.outer(scale, scale))
        if eig[0] > 1e-10 * eig[-1]:
            Pg = np.linalg.solve(gram, A.T)
        else:  # collinear exposures: minimum-norm solution in ||f||_2 via orthonormal nullspace basis Q
            Pg = np.linalg.pinv(A)
        Pg = Pg * sw[None, :]
        P = Q @ Pg if Q is not None else Pg
        return X, np.asarray(cols, dtype=int), P

    def _regress(self, d: _Data, mode: str, spec_var: Optional[np.ndarray], want_err: bool) -> Dict[str, Any]:
        T, N, K, lag = len(d.dates), len(d.assets), self._K, self.exposure_lag
        F = np.full((T, K), np.nan)
        E = np.full((T, N), np.nan)
        H = np.zeros((T, N), dtype=np.float32)
        TS = np.full((T, K), np.nan, dtype=np.float32)
        R2 = np.full(T, np.nan)
        NOBS = np.zeros(T, dtype=int)
        ERR = np.zeros((T, K, K), dtype=np.float32) if (want_err and spec_var is not None) else None

        for t in range(lag, T):
            s = t - lag
            r = d.ret[t]
            usable = d.avail[s] & np.isfinite(r)
            w_all = self._weights(d, s, mode, spec_var)
            est = usable & d.univ[s] & np.isfinite(w_all) & (w_all > 0.0)
            n = int(est.sum())
            if n < self._min_assets:
                continue
            idx = np.flatnonzero(est)
            w = w_all[idx]
            X, cols, P = self._cross_section(d, s, idx, w)
            n_free = max(1, X.shape[1] - self._n_constraints)
            if n <= n_free:
                continue
            y_raw = r[idx]
            y = y_raw
            if self.return_clip is not None:
                med = np.median(y_raw)
                mad = 1.4826 * np.median(np.abs(y_raw - med))
                if mad > 0.0:
                    y = np.clip(y_raw, med - self.return_clip * mad, med + self.return_clip * mad)
            f = P @ y
            F[t, cols] = f
            E[t, idx] = y_raw - X @ f
            H[t, idx] = np.clip(np.einsum("ik,ki->i", X, P), 0.0, 1.0)
            NOBS[t] = n

            wn = w / w.mean()
            fit_res = y - X @ f
            ybar = float(np.sum(wn * y) / n)
            tss = float(np.sum(wn * (y - ybar) ** 2))
            rss = float(np.sum(wn * fit_res ** 2))
            R2[t] = 1.0 - rss / tss if tss > 0.0 else np.nan
            eff_rank = int(round(float(H[t, idx].sum())))
            dof = n - max(eff_rank, 1)
            if dof > 0:
                var_f = (rss / dof) * np.einsum("ki,ki->k", P / wn[None, :], P)
                with np.errstate(divide="ignore", invalid="ignore"):
                    TS[t, cols] = f / np.sqrt(var_f)

            if ERR is not None:
                dv = spec_var[s, idx]
                good = np.isfinite(dv) & (dv > 0.0)
                if good.any():
                    dv = np.where(good, dv, np.median(dv[good]))
                    if d.event_scale is not None:
                        # the variances are those of an ordinary bar: an asset in its event window has a multiple
                        dv = dv * d.event_scale[s, idx]
                    ERR[t][np.ix_(cols, cols)] = (P * dv[None, :]) @ P.T

            # assets outside the estimation universe still get a specific return
            rest = np.flatnonzero(usable & ~est)
            if len(rest):
                B_rest = self._exposure_matrix(d, s, rest)
                known = np.zeros(K, dtype=bool)
                known[cols] = True
                covered = ~np.any((B_rest != 0.0) & ~known[None, :], axis=1)
                if covered.any():
                    fr = np.where(np.isfinite(F[t]), F[t], 0.0)
                    E[t, rest[covered]] = r[rest[covered]] - B_rest[covered] @ fr
        return {"F": F, "E": E, "H": H, "TS": TS, "R2": R2, "NOBS": NOBS, "ERR": ERR}

    def _exposure_matrix(self, d: _Data, t: int, pos: np.ndarray) -> np.ndarray:
        B = np.zeros((len(pos), self._K))
        if self.market_factor:
            B[:, 0] = 1.0
        for group in d.groups:
            codes = group.codes[t, pos]
            ok = codes >= 0
            B[np.flatnonzero(ok), group.offset + codes[ok]] = 1.0
        if d.Z is not None:
            B[:, self._style_offset:] = d.Z[t, pos, :].astype(float) * d.style_active[t][None, :]
        return B

    # ----------------------------------------------------------------------------------- specific risk
    def _history_weight(self, count: np.ndarray, full: Optional[float] = None) -> np.ndarray:
        """
        Weight of an asset's own specific variance against the stand-in, from the number of its specific returns.

        Against the typical variance of the size group the weight rises in a straight line to 1 at
        ``specific_min_obs`` returns. Against the structural variance (``full`` given) it is that of ``h``
        observations against a prior worth ``_OWN_HALF`` of them, ``h / (h + _OWN_HALF)``, scaled to reach 1
        at ``full`` returns: the first returns count for more than under a straight line, and the stand-in
        keeps a say for longer.
        """
        h = np.asarray(count, dtype=float)
        if full is not None:
            # exactly 1 from ``full`` returns on: rounding must not leave a trace of the stand-in
            return np.where(h >= full, 1.0, np.minimum(1.0, h / (h + _OWN_HALF) * ((full + _OWN_HALF) / full)))
        return np.clip(h / float(self.specific_min_obs), 0.0, 1.0)

    def _structural_variance(self, d: _Data, t: int, sel: np.ndarray, variance: np.ndarray, base: np.ndarray,
                             need: np.ndarray) -> np.ndarray:
        """
        Structural specific variances of the assets ``need`` among ``sel`` at date index ``t`` (USE4
        methodology notes, equations 5.3 and 5.4).

        The logarithm of the specific volatility of the assets ``base``, those with a full history of their
        own, is regressed on their factor exposures and on the logarithm of their capitalization, and an
        asset gets the value fitted to its own: assets with similar characteristics have similar specific
        volatilities. The weights are those of the factor regressions. An asset that lacks style
        exposures gets the fit of a regression on the exposures it has, so that what the missing ones would
        have said is averaged over the assets that have them instead of being read at a value put in their
        place. The fitted variances are scaled so that those of the assets in the regression add up to their
        own (the constant ``E0`` of the notes, which takes out the bias of exponentiating a fitted
        logarithm). NaN where no value can be fitted: too few assets with a full history, or an asset in a
        group none of them is in.
        """
        out = np.full(len(sel), np.nan)
        rows = np.flatnonzero(base)
        todo = np.flatnonzero(need)
        if len(rows) < _STRUCTURAL_MIN_ASSETS or len(todo) == 0:
            return out
        K0 = self._style_offset
        if d.missing is not None:
            miss = d.missing[t, sel, :] & d.style_active[t][None, :]
        else:
            miss = np.zeros((len(sel), self._K - K0), dtype=bool)
        # the factor exposures and, last, the logarithm of capitalization: size says much about specific risk
        # whether or not the model has a size factor
        B = np.zeros((len(sel), self._K + 1))
        B[:, :self._K] = self._exposure_matrix(d, t, sel)
        w = np.ones(len(rows))
        if d.cap is not None:
            size = d.cap[t, sel]
            known = np.isfinite(size) & (size > 0.0)
            if known[rows].any():
                logsize = np.log(np.where(known, size, 1.0))
                B[:, self._K] = np.where(known, logsize - float(logsize[rows][known[rows]].mean()), 0.0)
                w = np.sqrt(np.where(known[rows], size[rows], 0.0))
                if not known[rows].all():
                    w[~known[rows]] = float(w[known[rows]].mean())
        y = 0.5 * np.log(variance[rows])
        low, high = float(y.min()), float(y.max())
        groups: Dict[bytes, List[int]] = {}
        for i in todo:
            groups.setdefault(miss[i].tobytes(), []).append(int(i))
        Bw = B[rows] * w[:, None]
        miss_rows = miss[rows]
        for members in groups.values():
            pattern = miss[members[0]]
            allowed = np.ones(self._K + 1, dtype=bool)
            allowed[K0:self._K] = ~pattern
            # assets with a full history that have every exposure this regression uses
            has = ~np.any(miss_rows[:, ~pattern], axis=1)
            if int(has.sum()) < _STRUCTURAL_MIN_ASSETS:
                continue
            Br = B[rows[has]]
            used = allowed & np.any(Br != 0.0, axis=0)
            if int(has.sum()) < _STRUCTURAL_MIN_PER_FACTOR * int(used.sum()):
                continue
            Bu, Bwu = Br[:, used], Bw[has][:, used]
            # weighted least squares through the normal equations; the dummies add up to the market column,
            # which the minimum-norm solution of the small system takes care of
            coef, *_ = np.linalg.lstsq(Bwu.T @ Bu, Bwu.T @ y[has], rcond=None)
            wr = w[has]
            scale = float(np.sum(wr * variance[rows[has]]) / np.sum(wr * np.exp(2.0 * (Bu @ coef))))
            who = np.asarray(members)
            Bm = B[who]
            # no extrapolation beyond the volatilities the regression has seen
            fit = np.clip(Bm[:, used] @ coef, low, high)
            covered = ~np.any((Bm != 0.0) & (allowed & ~used)[None, :], axis=1)
            out[who[covered]] = scale * np.exp(2.0 * fit[covered])
        return out

    def _exposure_risk(self, d: _Data, fcov: np.ndarray, share: np.ndarray) -> np.ndarray:
        """
        Variance that the exposures an asset lacks add to its specific returns (dates x assets), for the part
        of the forecast that comes from the structural variance and not from the asset's own history
        (``share``).

        The return of an asset whose exposure to a factor is not known is explained with the value put in
        its place, zero or a fitted one, and the rest of what the factor does to it ends up in its specific
        return. The assets whose history sets the stand-in have their exposures, so the stand-in lacks that
        part: the factor covariance of the missing exposures times the cross-sectional second moments of
        what the value put in their place leaves unexplained, measured on the members of the estimation
        universe that have them.
        """
        T, N = d.present.shape
        out = np.zeros((T, N))
        if d.Z is None or d.missing is None or d.exposure_error is None:
            return out
        K0 = self._style_offset
        young = (share > 0.0) & d.avail
        for t in np.flatnonzero(young.any(axis=1)):
            idx = np.flatnonzero(young[t])
            miss = d.missing[t, idx, :] & d.style_active[t][None, :]
            rows = miss.any(axis=1)
            if not rows.any():
                continue
            both = d.exposure_error[t].astype(float) * fcov[t][K0:, K0:]
            m = miss[rows].astype(float)
            add = np.einsum("ik,kl,il->i", m, np.where(np.isfinite(both), both, 0.0), m)
            out[t, idx[rows]] = share[t, idx[rows]] * np.maximum(add, 0.0)
        return out

    def _specific(self, d: _Data, E: np.ndarray, H: np.ndarray, structural: bool = False,
                  fcov: Optional[np.ndarray] = None, events: bool = False, one_bar: bool = False
                  ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray],
                             Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        """
        Specific variances per bar (dates x assets), the variance multiplier of the regime adjustment and,
        with Newey-West lags, what serial correlation adds: the variance per bar of a return over several
        bars as a multiple of the variance of one bar (``None`` without lags). With ``structural``, short
        histories are blended with the structural variance where one can be fitted, and the fourth value is
        what the exposures those assets lack add to their forecasts (``_exposure_risk``, from the factor
        covariance ``fcov``; ``None`` otherwise). It is returned apart, because neither the regime multiplier
        nor the serial correlation of specific returns scales it. The regime multiplier is then read from the
        assets whose forecast has no structural part, when ``_STRUCTURAL_MIN_ASSETS`` of them have a return.

        A multiplier that fades (``regime_persistence``) is averaged over the horizon. With ``one_bar`` it is the
        multiplier of the next bar, for the regression weights and the sampling error of the factor returns of a bar.

        With ``events`` and an event calendar, the variances are those of an ordinary bar, and what the
        calendar puts into each forecast comes last and apart (``_event_multipliers``; ``None`` otherwise).
        The variance of an ordinary bar is estimated twice. First from the bars outside every event window,
        which gives the multiplier of each bar of the window. Then again with the bars of the window other
        than the event bar, each squared return divided by the multiplier its place had the day before: a
        day or a week after an event the return is still a sample of the asset's variance, only a larger one
        by a known factor, and leaving those bars out would cost an asset a tenth of its history when the
        window holds six of the 63 bars between two quarterly events. The event bar itself stays out: its
        size differs too much from one event to the next to say anything about an ordinary bar. The
        multipliers are then measured once more against the final variances.
        """
        place = d.event_offset if events else None
        pre, mult, serial, added, share, next_bar = self._specific_pass(d, E, H, structural, fcov, place, None)
        event = None
        if place is not None:
            event = self._event_multipliers(d, E, H, pre, next_bar, added, share)
            if bool(((place != _NO_EVENT) & (place != 0)).any()):
                pre, mult, serial, added, share, next_bar = self._specific_pass(d, E, H, structural, fcov, place, event[1])
                event = self._event_multipliers(d, E, H, pre, next_bar, added, share)
        if one_bar:
            mult = next_bar
        return pre * mult[:, None], mult, serial, added, event

    def _specific_pass(self, d: _Data, E: np.ndarray, H: np.ndarray, structural: bool, fcov: Optional[np.ndarray],
                       place: Optional[np.ndarray], seasonal: Optional[np.ndarray]
                       ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray],
                                  np.ndarray]:
        """
        One estimate of the specific variances of an ordinary bar, before the regime multiplier (see
        ``_specific``): the variances, the regime multiplier, the serial-correlation multiple, the risk of the
        missing exposures, the share of the structural variance in each forecast and the regime multiplier of the
        next bar alone, which is another one only when the multiplier fades over a horizon.

        ``place`` is the place of every bar in its asset's event window (``None`` without a calendar). Without
        ``seasonal`` the bars of a window are left out of the variances and of the regime adjustment. With it
        (dates x bars of the window: the multiplier of each place as known at the close of each date) only the
        event bar is left out, and the other bars of the window count after division by their multiplier.
        """
        T, N = E.shape
        before = self.event_window[0]
        assumed = self._scale_of_bar(d)     # with event weights: the multiple each regression took for each asset
        lam, L = _decay(self.specific_half_life), self.specific_nw_lags
        # the serial correlation of an asset's specific returns can be measured over a longer history than its variance
        own = self.specific_nw_half_life is None or self.specific_nw_half_life == self.specific_half_life
        lam_n = lam if own else _decay(self.specific_nw_half_life)
        S0, W = np.zeros(N), np.zeros(N)
        Sn = np.zeros(N)
        G, prev = np.zeros((L, N)), np.zeros((L, N))
        serial = np.ones((T, N)) if L else None
        nobs = np.zeros(N, dtype=np.int32)
        raw = np.full((T, N), np.nan)
        count = np.zeros((T, N), dtype=np.int32)
        adj = np.full((T, N), np.nan)   # residuals after the degrees-of-freedom correction
        kern = [1.0 - (l + 1.0) / (L + 1.0) for l in range(L)]
        for t in range(T):
            m = np.isfinite(E[t])
            if m.any():
                ea = E[t, m]
                if self.dof_adjust:
                    ea = ea / np.sqrt(1.0 - np.minimum(H[t, m].astype(float), _MAX_LEVERAGE))
                if self.return_clip is not None and len(ea) >= 5:
                    # one extreme specific return (a takeover, a data error) should not set an asset's
                    # predicted risk for months: cap it at return_clip robust cross-sectional deviations
                    mad = 1.4826 * float(np.median(np.abs(ea - np.median(ea))))
                    if mad > 0.0:
                        ea = np.clip(ea, -self.return_clip * mad, self.return_clip * mad)
                adj[t, m] = ea
                # A bar of an event window is part of the asset's history also where it is left out of the variance: without
                # it an asset that has reported would count as younger than the model, get a structural stand-in, and
                # drop out of the multipliers until it has the full history of a seasoned asset.
                nobs[m] += 1
                if place is not None:
                    where = place[t, m]
                    ordinary = where == _NO_EVENT
                    if not ordinary.all():
                        if seasonal is None or t == 0:
                            # a bar of an event window is no sample of the variance of an ordinary bar
                            keep = ordinary
                        else:
                            # ... but for the event bar it is one once its known multiple is taken out
                            keep = where != 0
                            inside = keep & ~ordinary
                            scale = np.ones(len(ea))
                            scale[inside] = 1.0 / np.sqrt(self._residual_multiple(
                                seasonal[t - 1, where[inside].astype(np.int64) + before], H[t, m][inside],
                                None if assumed is None else assumed[t, m][inside]))
                            ea = ea * scale
                        m = np.flatnonzero(m)[keep]
                        ea = ea[keep]
                S0[m] = lam * S0[m] + ea ** 2
                W[m] = lam * W[m] + 1.0
                if L:
                    if not own:
                        Sn[m] = lam_n * Sn[m] + ea ** 2
                    for l in range(L):
                        G[l, m] = lam_n * G[l, m] + ea * prev[l, m]
                    prev[1:, m] = prev[:-1, m]
                    prev[0, m] = ea
            has = W > 0.0
            raw[t] = np.where(has, S0 / np.where(has, W, 1.0), np.nan)
            if serial is not None:
                lag0 = S0 if own else Sn
                some = has & (lag0 > 0.0)
                nw = lag0 + 2.0 * sum(kern[l] * G[l] for l in range(L))
                serial[t] = np.where(some, np.maximum(nw / np.where(some, lag0, 1.0), 0.25), 1.0)
            count[t] = nobs

        # Blend short histories with the typical variance of assets of the same size, then shrink each
        # volatility towards the mean of its size group (deciles of capitalization inside the estimation universe).
        pre = np.full((T, N), np.nan)
        share = np.zeros((T, N)) if structural else None
        q = self.specific_shrinkage
        for t in range(T):
            v = raw[t]
            fin = np.isfinite(v) & (v > 0.0)
            # only assets with a row on this date: a name that has left the panel neither gets a forecast
            # nor enters the statistics of its size group
            sel = np.flatnonzero(d.avail[t])
            if len(sel) == 0 or not fin[sel].any():
                continue
            in_u = d.univ[t, sel]
            all_in_u = bool(in_u.all())
            grp = np.zeros(len(sel), dtype=int)
            wgt = np.ones(len(sel))
            if d.cap is not None and len(sel) >= 20:
                size = d.cap[t, sel]
                known = np.isfinite(size)
                if all_in_u and known.sum() >= 20:
                    size = np.where(known, size, np.median(size[known]))
                    rank = np.argsort(np.argsort(size, kind="mergesort"), kind="mergesort")
                    grp = np.minimum((10 * rank) // len(sel), 9)
                    wgt = size
                elif (known & in_u).sum() >= 20:
                    ref_sizes = np.sort(size[known & in_u])
                    size = np.where(known, size, np.median(ref_sizes))
                    cuts = np.quantile(ref_sizes, np.linspace(0.1, 0.9, 9))
                    grp = np.searchsorted(cuts, size, side="right")
                    wgt = size
                elif known.sum() >= 20:
                    size = np.where(known, size, np.median(size[known]))
                    rank = np.argsort(np.argsort(size, kind="mergesort"), kind="mergesort")
                    grp = np.minimum((10 * rank) // len(sel), 9)
                    wgt = size
            vs, fs = v[sel], fin[sel]
            full = fs & (count[t, sel] >= self.specific_min_obs)
            if not all_in_u and (full & in_u).sum() >= 5:
                base = full & in_u
            elif not all_in_u and (fs & in_u).sum() >= 5:
                base = fs & in_u
            else:
                base = full if full.sum() >= 5 else fs
            overall = float(np.median(vs[base]))
            struct = np.full(len(sel), overall)
            for g in np.unique(grp):
                in_g = base & (grp == g)
                if in_g.sum() >= 3:
                    struct[grp == g] = float(np.median(vs[in_g]))
            gamma = self._history_weight(count[t, sel])
            if share is not None:
                # The structural variance stands in for the history an asset lacks next to the assets it is fitted
                # on. An asset as old as the model lacks none: in a model's first year it keeps its own variance.
                longest = float(max(int(count[t, sel].max()), self.specific_min_obs))
                slow = self._history_weight(count[t, sel], min(longest, max(_OWN_FULL, float(self.specific_min_obs))))
                fitted = self._structural_variance(d, t, sel, vs, base & (count[t, sel] >= self.specific_min_obs),
                                                   ~fs | (slow < 1.0))
                # an asset the structural model has no value for keeps the typical variance of its size group
                # and the weights that go with it
                got = np.isfinite(fitted)
                struct = np.where(got, fitted, struct)
                gamma = np.where(got, slow, gamma)
                share[t, sel] = np.where(got, np.where(fs, 1.0 - slow, 1.0), 0.0)
            out = np.where(fs, gamma * np.where(fs, vs, 0.0) + (1.0 - gamma) * struct, struct)
            if serial is not None:
                # a short history says as little about serial correlation as about the variance
                typical = float(np.median(serial[t, sel][base]))
                serial[t, sel] = np.where(fs, gamma * serial[t, sel] + (1.0 - gamma) * typical, typical)
            est_mask = np.ones(len(sel), dtype=bool) if (all_in_u or in_u.sum() < 20) else in_u
            if q > 0.0 and est_mask.sum() >= 20:
                sd = np.sqrt(out)
                w_est = np.where(est_mask, wgt, 0.0)
                wsum = np.bincount(grp, weights=w_est, minlength=10)
                mean = np.bincount(grp, weights=w_est * sd, minlength=10) / np.where(wsum > 0.0, wsum, float(np.mean(sd[est_mask])))
                mean = np.where(wsum > 0.0, mean, float(np.mean(sd[est_mask])))
                cnt = np.bincount(grp[est_mask], minlength=10)
                dev = sd - mean[grp]
                delta = np.sqrt(np.bincount(grp[est_mask], weights=(dev[est_mask] ** 2), minlength=10) / np.maximum(cnt, 1))
                shr = q * np.abs(dev) / (delta[grp] + q * np.abs(dev) + 1e-300)
                out = (shr * mean[grp] + (1.0 - shr) * sd) ** 2
            pre[t, sel] = out

        # What the exposures an asset lacks leave in its specific return is part of its forecast.
        added = self._exposure_risk(d, fcov, share) if share is not None and fcov is not None else None

        # Volatility regime adjustment: realised over predicted cross-sectional variance, exponentially weighted.
        # It compares the return of one bar with the variance predicted for one bar, before the serial-correlation
        # multiple: measured against a variance that includes it, the adjustment would take the multiple back out.
        mult, next_bar = np.ones(T), np.ones(T)
        regime = self._new_regime()
        if regime is not None:
            for t in range(1, T):
                b2: Optional[float] = None
                ok = np.isfinite(adj[t]) & np.isfinite(pre[t - 1]) & (pre[t - 1] > 0.0) & (H[t] > 0.0)
                season = None
                if place is not None:
                    # the level of volatility is read off ordinary bars: on the days many companies report it
                    # would otherwise rise for every asset
                    if seasonal is None:
                        ok &= place[t] == _NO_EVENT
                    else:
                        ok &= place[t] != 0
                        where = place[t, ok]
                        if (where != _NO_EVENT).any():
                            season = np.ones(len(where))
                            inside = where != _NO_EVENT
                            season[inside] = self._residual_multiple(
                                seasonal[t - 1, where[inside].astype(np.int64) + before], H[t, ok][inside],
                                None if assumed is None else assumed[t, ok][inside])
                if ok.sum() >= 5:
                    predicted = pre[t - 1, ok]
                    if season is not None:
                        predicted = predicted * season
                    if added is not None:
                        # an asset is scored against all of its forecast: for one without its exposures that
                        # includes the factor risk in its specific return, which the multiplier does not scale
                        predicted = predicted + added[t - 1, ok] / next_bar[t - 1]
                    z2 = np.minimum(adj[t, ok] ** 2 / predicted, _Z_CLIP ** 2)
                    cw = None
                    if d.cap is not None:
                        cw = d.cap[t - 1, ok]
                        cw = np.where(np.isfinite(cw), cw, 0.0)
                    if share is not None:
                        # The adjustment asks how far volatility has moved from what the histories say, and what a
                        # stand-in gets wrong about one asset is no news about that: with capitalization weights
                        # the return of one large young asset would otherwise move the risk of every asset. So it
                        # is measured on the assets whose forecast is all their own history, when there are as
                        # many of them as the structural variance itself needs.
                        seasoned = share[t - 1, ok] <= 0.0
                        if not seasoned.all() and int(seasoned.sum()) >= _STRUCTURAL_MIN_ASSETS:
                            z2 = z2[seasoned]
                            cw = cw[seasoned] if cw is not None else None
                    if cw is not None and cw.sum() > 0.0:
                        b2 = float(np.sum(cw * z2) / cw.sum())
                    else:
                        b2 = float(z2.mean())
                mult[t] = regime.update(b2)
                next_bar[t] = regime.next_bar
        return pre, mult, serial, added, share, next_bar

    def _new_regime(self) -> Optional[_Regime]:
        if self.regime_half_life is None:
            return None
        return _Regime(self.regime_half_life, self.regime_persistence, self.regime_gain, self.horizon)

    def _residual_multiple(self, multiplier: np.ndarray, leverage: np.ndarray,
                           assumed: Optional[np.ndarray] = None) -> np.ndarray:
        """
        What the multiplier of a bar of an event window makes of the variance of the asset's residual, as a
        multiple of the residual of an ordinary bar.

        The regression of the day takes back the share ``h`` (the leverage) of the asset's own return, whose
        variance is ``m`` times an ordinary bar's, and gives the asset the share ``h`` of the other assets'
        returns, whose variances are ordinary: the residual has the variance ``(1 - h)^2 m + h (1 - h)`` of an
        ordinary bar's, against ``1 - h`` on an ordinary bar. The multiple is their ratio, ``(1 - h) m + h``:
        less than ``m``, and the more so the larger the asset's weight in the regression. Without
        ``dof_adjust`` the model reads a residual as the specific return, and the multiple is ``m``.

        With ``event_weights`` the regression has divided the asset's weight by the multiple ``c`` it took for
        the bar (``assumed``). What the others give the asset is ``h (1 - h)`` of the variance its weight stands
        for, which is then ``c`` times an ordinary bar's, and ``h`` is the leverage under those weights: the
        multiple is ``(1 - h) m + h c``, which is ``m`` when the regression took the right one.
        """
        if not self.dof_adjust:
            return multiplier
        lev = np.minimum(leverage.astype(float), _MAX_LEVERAGE)
        return (1.0 - lev) * multiplier + lev * (1.0 if assumed is None else assumed)

    def _event_multipliers(self, d: _Data, E: np.ndarray, H: np.ndarray, pre: np.ndarray, next_bar: np.ndarray,
                           added: Optional[np.ndarray], share: Optional[np.ndarray]
                           ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        What the event calendar puts into the specific variances.

        Returns, all as known at the close of each date: the multiple of an ordinary bar's variance inside each
        asset's forecast (dates x assets; the mean over the bars of the horizon, 1 where none of them is in an
        event window, each bar with its own regime multiplier when that fades: ``next_bar`` is the multiplier of the
        first one), the multiplier of every bar of the window, common to all assets (dates x bars of the
        window), and the multiple of the one bar that the regression weights of the date are for (dates x assets:
        the bar ``exposure_lag`` bars on, the next one when that is 0).

        A multiplier is the mean, exponentially weighted over time, of the squared specific returns of past bars
        in that place of the window over the variance of an ordinary bar predicted for them, with
        ``_EVENT_PRIOR`` pseudo-events at 1. On the event bar an asset's own multiplier is the common one times
        its intensity: the mean of its own past ratios to the common multiplier of their day, with
        ``event_shrinkage`` pseudo-events at 1. A ratio counts up to ``_Z_CLIP`` standard deviations of the
        forecast for its bar, as in the regime adjustment. The returns are the specific returns before the cap of
        ``return_clip``, which is set for ordinary bars: it would cut the event bars of the most volatile assets.
        With ``dof_adjust`` the means are corrected for what the regression of the day takes back of the asset's
        own return (see the comment in the loop). No multiplier is below ``_EVENT_FLOOR``.
        """
        T, N = E.shape
        place = d.event_offset
        before, after = self.event_window
        n_places = before + after + 1
        lam_e, kappa, h = _decay(self.event_half_life), self.event_shrinkage, self.horizon
        assumed = self._scale_of_bar(d)     # with event weights: the multiple each regression took for each asset
        step = max(self.exposure_lag, 1)    # bars from a date to the bar its regression weights are for
        p_num, p_den = np.zeros(n_places), np.zeros(n_places)       # per place of the window, decayed
        own_num, own_den = np.zeros(N), np.zeros(N)                 # per asset, on its event bars
        common = np.ones((T, n_places))
        inside = np.ones((T, N))
        weighted = np.ones((T, N))
        m_now = np.ones(n_places)

        def intensity(assets: np.ndarray) -> np.ndarray:
            # an asset's event bars against the common multiplier of their day, shrunk towards 1
            return np.maximum(kappa + own_num[assets], 0.0) / (kappa + own_den[assets])

        def multiples(t: int, ahead: int) -> Tuple[np.ndarray, np.ndarray]:
            # the assets for which the bar ``ahead`` bars after date t is in an event window, and its multiple
            where = self._event_place(t + ahead, d.event_next[t], d.event_last[t])
            hit = np.flatnonzero(where != _NO_EVENT)
            k = where[hit].astype(np.int64) + before
            m = m_now[k]
            if kappa is not None:
                m = np.where(k == before, np.maximum(m * intensity(hit), _EVENT_FLOOR), m)
            return hit, m

        for t in range(T):
            p_num *= lam_e
            p_den *= lam_e
            if t > 0:
                seen = (place[t] != _NO_EVENT) & np.isfinite(E[t]) & np.isfinite(pre[t - 1]) & (pre[t - 1] > 0.0) & (H[t] > 0.0)
                if share is not None:
                    # as in the regime adjustment: a stand-in for a short history is no yardstick
                    seen &= share[t - 1] <= 0.0
                if seen.any():
                    idx = np.flatnonzero(seen)
                    predicted = pre[t - 1, idx] * next_bar[t - 1]
                    if added is not None:
                        predicted = predicted + added[t - 1, idx]
                    ratio = E[t, idx] ** 2 / predicted
                    k = place[t, idx].astype(np.int64) + before
                    expected = m_now[k]
                    on_event = k == before
                    if kappa is not None:
                        expected = np.where(on_event, expected * intensity(idx), expected)
                    if self.dof_adjust:
                        # The regression of the day takes back the share h (its leverage) of an asset's own return,
                        # so a residual has the variance (1 - h)^2 of the asset's own plus h (1 - h) of an ordinary
                        # bar's from the other assets: the ratio of a bar with the multiplier m has the mean
                        # (1 - h)^2 m + h (1 - h). The multiplier is therefore the sum of the ratios less the others'
                        # part, over the sum of the own shares. Correcting each ratio by itself and averaging would
                        # need a floor at zero for the ratios below the others' part, and that floor reads the
                        # multipliers too high: by a tenth for an ordinary bar at a leverage of 0.3, the mean of a
                        # universe of 20 assets with 6 factors. The sums also give an asset with a large weight in
                        # the regression, whose residual says less about its own return, the smaller say it should have.
                        #
                        # With event weights the regression has divided the asset's weight by the multiple c it took
                        # for the bar. The others' part is h (1 - h) of the variance that the weight stands for, so it
                        # is c times as large, and h is the leverage under those weights, which is small on an event bar.
                        lev = np.minimum(H[t, idx].astype(float), _MAX_LEVERAGE)
                        own_share, others = (1.0 - lev) ** 2, lev * (1.0 - lev)
                        if assumed is not None:
                            others = others * assumed[t, idx]
                    else:
                        own_share, others = np.ones(len(idx)), np.zeros(len(idx))
                    ratio = np.minimum(ratio, _Z_CLIP ** 2 * (own_share * expected + others)) - others
                    p_num += np.bincount(k, weights=ratio, minlength=n_places)
                    p_den += np.bincount(k, weights=own_share, minlength=n_places)
                    if kappa is not None and on_event.any():
                        own_num[idx[on_event]] += ratio[on_event] / m_now[before]
                        own_den[idx[on_event]] += own_share[on_event]
            m_now = np.maximum((_EVENT_PRIOR + p_num) / (_EVENT_PRIOR + p_den), _EVENT_FLOOR)
            common[t] = m_now
            # the forecast of this date: the bars of its horizon that are in an event window
            extra = np.zeros(N)
            fading = self.regime_half_life is not None and self.regime_persistence is not None
            path = 1.0 + (next_bar[t] - 1.0) * self.regime_persistence ** np.arange(h) if fading else np.ones(h)
            path = path / path.mean()                       # a jump in volatility counts most for the first bars
            for j in range(1, h + 1):
                hit, m = multiples(t, j)
                if len(hit):
                    extra[hit] += (m - 1.0) * path[j - 1]
            inside[t] = 1.0 + extra / h
            hit, m = multiples(t, step)
            weighted[t, hit] = m
        return inside, common, weighted

    # --------------------------------------------------------------------------------- factor covariance
    def _eigen_bias(self, population: np.ndarray, n_obs: int, z: np.ndarray) -> np.ndarray:
        """
        Simulated bias of the eigenvalues of a factor correlation matrix, by rank (ascending eigenvalues).
        """
        k = population.shape[0]
        lc, L = _decay(self.corr_half_life), self.corr_nw_lags
        n = min(int(n_obs), z.shape[0])
        pc = lc ** np.arange(n, dtype=float)
        wc = pc / pc.sum()
        kern = [1.0 - (l + 1.0) / (L + 1.0) for l in range(L)]
        evals, evecs = np.linalg.eigh(0.5 * (population + population.T))
        root_t = (evecs * np.sqrt(np.maximum(evals, 0.0))).T
        n_sims = z.shape[1]
        step = max(1, _EIGEN_CHUNK // max(n * k, 1))
        diag = np.arange(k)
        acc = np.zeros(k)
        for m0 in range(0, n_sims, step):
            zc = np.ascontiguousarray(z[:n, m0:m0 + step, :], dtype=float)
            m = zc.shape[1]
            f = (zc.reshape(n * m, k) @ root_t).reshape(n, m, k)
            g = np.ascontiguousarray((f * np.sqrt(wc)[:, None, None]).transpose(1, 2, 0))
            cov = g @ g.transpose(0, 2, 1)                             # (m, k, k)
            for l in range(min(L, n - 1)):
                n_l = n - l - 1
                ga = np.ascontiguousarray((f[:n_l] * (pc[:n_l] / pc[:n_l].sum())[:, None, None]).transpose(1, 2, 0))
                lagged = ga @ np.ascontiguousarray(f[l + 1:].transpose(1, 0, 2))
                cov = cov + kern[l] * (lagged + lagged.transpose(0, 2, 1))
            d = cov[:, diag, diag]
            scale = 1.0 / np.sqrt(np.where(d > 0.0, d, 1.0))
            est = cov * (scale[:, :, None] * scale[:, None, :])        # simulated correlation estimates
            est_vals, est_vecs = np.linalg.eigh(0.5 * (est + est.transpose(0, 2, 1)))
            true_vals = ((population @ est_vecs) * est_vecs).sum(axis=1)
            null_dir = true_vals <= 1e-10 * np.maximum(true_vals.max(axis=1, keepdims=True), 1e-300)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(
                    null_dir,
                    1.0,
                    np.where(est_vals > 0.0, true_vals / np.where(est_vals > 0.0, est_vals, 1.0), _EIGEN_CLIP ** 2),
                )
            acc += np.clip(ratio, _EIGEN_CLIP ** -2, _EIGEN_CLIP ** 2).sum(axis=0)
        return np.clip(np.sqrt(acc / n_sims), 1.0 / _EIGEN_CLIP, _EIGEN_CLIP)

    def _exposed(self, d: _Data, mode: str, spec_var: Optional[np.ndarray]) -> np.ndarray:
        """Factors the estimation universe is exposed to at the close of each date (dates x factors)."""
        out = np.zeros((len(d.dates), self._K), dtype=bool)
        for t in range(len(d.dates)):
            w = self._weights(d, t, mode, spec_var)
            est = d.avail[t] & d.univ[t] & np.isfinite(w) & (w > 0.0)
            if int(est.sum()) < self._min_assets:
                continue
            if self.market_factor:
                out[t, 0] = True
            for group in d.groups:
                out[t, group.offset + np.unique(group.codes[t, est])] = True
            if d.Z is not None:
                out[t, self._style_offset + np.flatnonzero(d.style_active[t])] = True
        return out

    def _factor_cov(
        self, F: np.ndarray, ERR: Optional[np.ndarray], names: Sequence[str], exposed: Optional[np.ndarray] = None,
        market_var: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        T, K = F.shape
        lv, lc = _decay(self.vol_half_life), _decay(self.corr_half_life)
        Lv, Lc = self.nw_lags, self.corr_nw_lags
        L = max(Lv, Lc)
        kern_v = [1.0 - (l + 1.0) / (Lv + 1.0) for l in range(Lv)]
        kern_c = [1.0 - (l + 1.0) / (Lc + 1.0) for l in range(Lc)]
        Sv, Wv = np.zeros(K), np.zeros(K)
        Sc, Wc = np.zeros((K, K)), np.zeros((K, K))
        Gv, WGv = np.zeros((Lv, K)), np.zeros((Lv, K))
        Gc, WGc = np.zeros((Lc, K, K)), np.zeros((Lc, K, K))
        Qv, Qc = np.zeros(K), np.zeros((K, K))
        hist: List[Tuple[np.ndarray, np.ndarray]] = []
        out = np.full((T, K, K), np.nan)
        mult = np.ones(T)
        regime = self._new_regime()
        level = 1.0
        var_prev: Optional[np.ndarray] = None
        n_valid = 0
        last: Optional[np.ndarray] = None
        cnt = np.zeros(K)
        idle = np.zeros(K)                                      # regressions in a row without a return of the factor
        group = np.asarray(self._peer_group, dtype=int)        # 0 market, then one number per group of 0/1 factors, styles last
        eig = np.full((T, K), np.nan) if self.eigen_adjust else None
        draws = _EigenDraws(names, self.eigen_simulations, self.random_state) if self.eigen_adjust else None
        n_tail = int(np.ceil(np.log(_EIGEN_TAIL) / np.log(lc))) + 1
        bias: Optional[np.ndarray] = None    # simulated volatility bias by eigen-rank
        gamma: Optional[np.ndarray] = None   # multiplier applied: the bias scaled by eigen_scale
        refresh_at = 0
        diag_idx = np.arange(K)
        market_mult = np.ones(T) if market_var is not None else None
        market_serial, market_noise = 1.0, 0.0                  # the model's corrections of the market factor's variance

        def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.where(b > 0.0, a / np.where(b > 0.0, b, 1.0), 0.0)

        for t in range(T):
            m = np.isfinite(F[t])
            b2_f: Optional[float] = None
            if m.any():
                f0, mf = np.where(m, F[t], 0.0), m.astype(float)
                idle = np.where(m, 0.0, idle + 1.0)
                gone = np.flatnonzero((idle > self._min_history) & (cnt > 0.0))
                if len(gone):
                    cnt[gone] = 0.0
                    Sv[gone], Wv[gone], Qv[gone] = 0.0, 0.0, 0.0
                    Gv[:, gone], WGv[:, gone] = 0.0, 0.0
                    for mat in (Sc, Wc, Qc):
                        mat[gone, :], mat[:, gone] = 0.0, 0.0
                    for mat in (Gc, WGc):
                        mat[:, gone, :], mat[:, :, gone] = 0.0, 0.0
                    if var_prev is not None:
                        var_prev[gone] = 0.0
                if regime is not None and var_prev is not None:
                    ok = m & (var_prev > 0.0)
                    if ok.any():
                        b2_f = float(np.mean(np.minimum(f0[ok] ** 2 / var_prev[ok], _Z_CLIP ** 2)))
                Sv, Wv = lv * Sv + f0 ** 2, lv * Wv + mf
                Sc, Wc = lc * Sc + np.outer(f0, f0), lc * Wc + np.outer(mf, mf)
                cnt += mf
                for l, (g0, mg) in enumerate(hist):
                    if l < Lv:
                        Gv[l], WGv[l] = lv * Gv[l] + f0 * g0, lv * WGv[l] + mf * mg
                    if l < Lc:
                        Gc[l], WGc[l] = lc * Gc[l] + np.outer(f0, g0), lc * WGc[l] + np.outer(mf, mg)
                if ERR is not None:
                    err = ERR[t].astype(float)
                    Qv, Qc = lv * Qv + np.diag(err), lc * Qc + err
                if L:
                    hist = [(f0, mf)] + hist[: L - 1]
                n_valid += 1

                if n_valid >= self._min_history:
                    lag0_var = ratio(Sv, Wv)
                    lag0_cov = ratio(Sc, Wc)
                    var_u, cov_u = lag0_var, lag0_cov.copy()
                    for l in range(Lv):
                        var_u = var_u + 2.0 * kern_v[l] * ratio(Gv[l], WGv[l])
                    for l in range(Lc):
                        lagged = ratio(Gc[l], WGc[l])
                        cov_u = cov_u + kern_c[l] * (lagged + lagged.T)
                    var_u = np.maximum(var_u, 0.25 * lag0_var)
                    cov_u[diag_idx, diag_idx] = np.maximum(np.diag(cov_u), 0.25 * np.maximum(np.diag(lag0_cov), 0.0))
                    age = np.minimum(cnt / self._min_history, 1.0)
                    full = age >= 1.0                           # factors with a full history of their own
                    base = cov_u
                    if draws is not None:
                        # Eigenfactor adjustment of the correlations of the estimated factor returns: their
                        # sampling error is what an optimizer exploits. Factor volatilities are not touched.
                        idx = np.flatnonzero(full & (Wv > 0.0) & (np.diag(cov_u) > 0.0) & (var_u > 0.0))
                        if len(idx) >= 2:
                            block = np.ix_(idx, idx)
                            sd_u = np.sqrt(np.diag(cov_u)[idx])
                            c_vals, c_vecs = np.linalg.eigh(_unit_diagonal(cov_u[block] / np.outer(sd_u, sd_u)))
                            c_vals = np.maximum(c_vals, 0.0)
                            if bias is None or len(bias) != len(idx):
                                bias, refresh_at = np.ones(len(idx)), n_valid
                            if n_valid >= refresh_at:
                                # The simulation starts from the correlations as corrected so far (uncorrected
                                # the first time): the raw estimate is itself too dispersed to stand for the truth.
                                truth = _unit_diagonal((c_vecs * (bias ** 2 * c_vals)) @ c_vecs.T)
                                n_sim = min(n_valid, n_tail)
                                bias = self._eigen_bias(truth, n_sim, draws.rows(n_sim, idx))
                                # a short history changes quickly, so the bias is simulated more often early on
                                refresh_at = n_valid + max(1, min(self.eigen_refresh, n_valid // 8))
                            # eigen_scale above 1 amplifies only the corrections that add risk
                            share = np.where(bias > 1.0, self.eigen_scale, min(self.eigen_scale, 1.0))
                            gamma = np.clip(1.0 + share * (bias - 1.0), 1.0 / _EIGEN_CLIP, _EIGEN_CLIP)
                            base = cov_u.copy()
                            base[block] = _unit_diagonal((c_vecs * (gamma ** 2 * c_vals)) @ c_vecs.T) * np.outer(sd_u, sd_u)
                    var = var_u
                    cov = base
                    if ERR is not None:
                        var = np.maximum(var_u - ratio(Qv, Wv), _MIN_VAR_RATIO * var_u)
                        noise = ratio(Qc, Wc)
                        if full.all():
                            cov = base - _bounded_noise(base, noise)
                        else:
                            # the few returns of a young factor must not decide the bound of the others
                            cov = base - noise
                            old = np.ix_(np.flatnonzero(full), np.flatnonzero(full))
                            cov[old] = base[old] - _bounded_noise(base[old], noise[old])
                    dc = np.diag(cov).copy()
                    dc = np.maximum(dc, _MIN_VAR_RATIO * np.maximum(np.diag(cov_u), 0.0))
                    seen = (Wv > 0.0) & (dc > 0.0) & (var > 0.0)
                    sd_c = np.sqrt(np.where(seen, dc, 1.0))
                    corr = cov / np.outer(sd_c, sd_c)
                    corr[~seen, :] = 0.0
                    corr[:, ~seen] = 0.0
                    young = np.flatnonzero(seen & ~full)
                    fresh = np.flatnonzero(exposed[t] & (cnt == 0.0)) if exposed is not None else young[:0]
                    if len(young) or len(fresh):
                        # One return says nothing about a variance or a correlation. A young factor's
                        # correlations are shrunk towards zero and its variance towards the median of the
                        # established factors of its group, in proportion to the history it still lacks.
                        # A factor that assets already load on gets that median before its first return.
                        a = np.where(seen & ~full, age, 1.0)
                        shrunk = np.clip(corr, -1.0, 1.0) * np.outer(a, a)
                        corr[young, :] = shrunk[young, :]
                        corr[:, young] = shrunk[:, young]
                        var = var.copy()
                        ready = seen & full
                        for j in np.concatenate([young, fresh]):
                            peers = ready & (group == group[j])
                            if not peers.any():
                                peers = ready & (group != 0)
                            if peers.any():
                                var[j] = age[j] * var[j] + (1.0 - age[j]) * float(np.median(var[peers]))
                                seen[j] = True
                    np.fill_diagonal(corr, 1.0)
                    corr = 0.5 * (corr + corr.T)
                    if self.shrinkage > 0.0:
                        corr = (1.0 - self.shrinkage) * corr + self.shrinkage * np.eye(K)
                    evals, evecs = np.linalg.eigh(corr)
                    if evals[0] < _CORR_FLOOR:
                        corr = (evecs * np.maximum(evals, _CORR_FLOOR)) @ evecs.T
                        dd = np.sqrt(np.diag(corr))
                        corr = corr / np.outer(dd, dd)
                    sd = np.sqrt(np.where(seen, var, 0.0))
                    last = np.outer(sd, sd) * corr
                    # The regime statistic compares estimated factor returns with the variance of estimated
                    # factor returns, so it uses the forecast before the sampling-error correction. It is the
                    # return of one bar, so the variance is the one of one bar too, before the Newey-West
                    # terms: against a variance that includes them the adjustment would take the average
                    # serial correlation of the factors back out. Young factors stay out of it: a return
                    # divided by a variance from a handful of bars has no finite mean, and one such ratio
                    # would rescale every factor for months.
                    var_prev = np.where(seen & full, lag0_var, 0.0)
                    if market_var is not None:
                        # serial correlation scales with the variance; the sampling error of the estimated return
                        # comes from specific risk and does not
                        market_serial = float(var_u[0] / lag0_var[0]) if lag0_var[0] > 0.0 else 1.0
                        market_noise = float(var_u[0] - var[0])
            if regime is not None:
                level = regime.update(b2_f)
            if last is not None:
                mult[t] = level
                out[t] = last * mult[t]
                if market_mult is not None:
                    market_mult[t] = mult[t]
                    target = market_var[t] * market_serial
                    target = max(target - market_noise, _MIN_VAR_RATIO * target)
                    if last[0, 0] > 0.0 and np.isfinite(target) and target > 0.0:
                        # Covariance scaling of the Barra handbook, with the market factor in the place of the
                        # market portfolio: the market factor's variance becomes the forecast, every factor keeps
                        # its sensitivity to the market factor and what that does not explain keeps its covariance.
                        sens = out[t][:, 0] / out[t][0, 0]
                        out[t] = out[t] + (target - out[t][0, 0]) * np.outer(sens, sens)
                        market_mult[t] = target / last[0, 0]
                if eig is not None and gamma is not None:
                    eig[t, : len(gamma)] = gamma
        return out, mult, eig, market_mult

    # --------------------------------------------------------------------------------------------- fit
    def fit(self, panel: pd.DataFrame) -> "FactorRiskModel":
        """
        Estimate the model on a ``(date, asset)`` panel.

        The panel needs the return (or price) column, the style columns and,
        when configured, the industry, capitalization and universe columns.
        A row at date ``t`` holds the return over the bar ending at ``t`` and
        the characteristics known at the close of ``t``.
        """
        d = self._prepare(panel)
        names: List[str] = ["market"] if self.market_factor else []
        peer_group: List[int] = [0] * len(names)
        self._ind_offset = len(names)
        for number, group in enumerate(d.groups):
            group.offset = len(names)
            names += group.labels
            peer_group += [1 + number] * len(group.labels)
        self._style_offset = len(names)
        names += list(self.style_factors)
        peer_group += [1 + len(d.groups)] * len(self.style_factors)
        if len(set(names)) != len(names):
            repeated = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(
                f"Factor names collide: {repeated[:5]}. An industry label, a country label, a style column and "
                "'market' must all be different."
            )
        self._peer_group = peer_group
        self._n_constraints = sum(1 for number in range(len(d.groups)) if self.market_factor or number > 0)
        self._K = len(names)
        self._min_assets = self.min_assets if self.min_assets is not None else max(20, 3 * self._K)
        self._min_history = self.min_history if self.min_history is not None else max(60, 2 * self._K)

        mode = self.regression_weights
        if mode == "auto":
            mode = "sqrt_cap" if d.cap is not None else "equal"
        first_mode = mode if mode != "inv_specific_var" else ("sqrt_cap" if d.cap is not None else "equal")

        res = self._regress(d, first_mode, None, want_err=False)
        if not np.isfinite(res["F"]).any():
            raise ValueError(
                "No cross-sectional regression could be estimated: every date has fewer than "
                f"{self._min_assets} assets with a return, exposures and a weight in the estimation universe."
            )
        n_dates = len(d.dates) - self.exposure_lag
        n_missing = int(n_dates - np.isfinite(res["F"]).any(axis=1).sum())
        if n_missing > 0.05 * n_dates:
            warnings.warn(
                f"FactorRiskModel: {n_missing} of {n_dates} dates have no cross-sectional regression (fewer than "
                f"{self._min_assets} assets with a return, exposures and a regression weight in the estimation universe).",
                RuntimeWarning,
                stacklevel=2,
            )
        # The weights of the regressions and the sampling error of the factor returns of one bar come from the
        # specific variances of one bar of a first pass. That pass does without the structural variance of
        # short histories, so the factor returns and their covariance do not depend on ``specific_structural``.
        # The variances that are published come last, and serial correlation is put on them at the end.
        #
        # With a calendar and ``event_weights`` the first pass also measures the multipliers of the bars of an event
        # window, and the regressions that follow divide the weight of an asset in its window by the multiple of the
        # bar, as known at the close the weights are from: the variance of its return on that bar is that many times
        # the one its weight was set for, and so is what it adds to the sampling error of the factor returns. The
        # variances of an ordinary bar are then measured once more, on the residuals of regressions that know the
        # calendar. Those of the first pass are too high: a regression with ordinary weights spreads part of a
        # reporting asset's return over the residuals of the others (a twentieth of their variance in a universe of
        # 40 assets), and the sampling error of the factor returns would be overstated by as much.
        weight_var = None                                       # the variances the published regressions were weighted by
        needs_var = mode == "inv_specific_var" or self.bias_correction
        if self.event_weights and d.event_offset is not None:
            first = self._specific(d, res["E"], res["H"], events=True, one_bar=True)
            if bool((first[4][2] != 1.0).any()):
                d.event_scale = self._regression_scale(first[4][2])
                if needs_var:
                    res = self._regress(d, first_mode, None, want_err=False)
                    first = self._specific(d, res["E"], res["H"], events=True, one_bar=True)
                    d.event_scale = self._regression_scale(first[4][2])
            if needs_var:
                weight_var = first[0]
        elif needs_var:
            weight_var = self._specific(d, res["E"], res["H"], one_bar=True)[0]
        if weight_var is not None or d.event_scale is not None:
            res = self._regress(d, mode, weight_var, want_err=self.bias_correction)
        forecaster, market_var = None, None
        if self.market_vol is not None:
            # a copy, so that the caller's object is not fitted and the model can be fitted again
            if isinstance(self.market_vol, str):
                if self.market_vol in {"har", "log_har"}:
                    forecaster = HarVolatility(log_space=(self.market_vol == "log_har"))
                else:
                    forecaster = GarchVolatility(asymmetric=self.market_vol == "gjr")
            else:
                forecaster = copy.deepcopy(self.market_vol)
            forecaster.fit(pd.Series(res["F"][:, 0], index=d.dates, name="market"))
            forecast = forecaster.forecast(self.horizon)
            if isinstance(forecast, pd.Series):
                market_var = forecast.reindex(d.dates).to_numpy(dtype=float)
            else:
                market_var = np.asarray(forecast, dtype=float).ravel()
                if len(market_var) != len(d.dates):
                    raise ValueError("market_vol: forecast() must return one variance per date of the returns it was fitted on.")
        fcov, f_mult, eig, m_mult = self._factor_cov(res["F"], res["ERR"], names, self._exposed(d, mode, weight_var), market_var)
        # after the factor covariance: an asset that lacks exposures takes the risk of those factors from it
        spec, spec_mult, spec_serial, added, event = self._specific(d, res["E"], res["H"], self.specific_structural, fcov,
                                                                    events=True)

        self._d = d
        self._weight_var = weight_var
        self._spec = spec if spec_serial is None else spec * spec_serial
        if event is not None:
            # the bars of an event window carry a multiple of an ordinary bar's variance
            self._spec = self._spec * event[0]
        if added is not None:
            self._spec = self._spec + added
        self._fcov = fcov
        self._leverage = res["H"]
        self._mode = mode
        self.dates_ = d.dates
        self.assets_ = d.assets
        self.factors_ = names
        by_kind = {group.kind: list(group.labels) for group in d.groups}
        self.factor_groups_ = {"market": ["market"] if self.market_factor else [], "industry": by_kind.get("industry", [])}
        if "country" in by_kind:
            self.factor_groups_["country"] = by_kind["country"]
        self.factor_groups_["style"] = list(self.style_factors)
        self.factor_returns_ = pd.DataFrame(res["F"], index=d.dates, columns=names)
        self.specific_returns_ = pd.DataFrame(res["E"], index=d.dates, columns=d.assets)
        self.t_stats_ = pd.DataFrame(res["TS"].astype(float), index=d.dates, columns=names)
        self.r2_ = pd.Series(res["R2"], index=d.dates, name="r2")
        self.n_obs_ = pd.Series(res["NOBS"], index=d.dates, name="n_obs")
        self.regime_multiplier_ = pd.DataFrame({"factor": f_mult, "specific": spec_mult}, index=d.dates)
        if m_mult is not None:
            self.regime_multiplier_["market"] = m_mult
        self.market_vol_ = forecaster
        self._event_inside = None if event is None else event[0]
        self.event_multiplier_ = None if event is None else pd.DataFrame(
            event[1], index=d.dates, columns=pd.Index(range(-self.event_window[0], self.event_window[1] + 1), name="bar"))
        self.eigen_bias_ = None if eig is None else pd.DataFrame(eig, index=d.dates, columns=pd.RangeIndex(self._K, name="rank"))
        self._fitted = True
        return self

    # ----------------------------------------------------------------------------------------- queries
    def _check(self) -> None:
        if not self._fitted:
            raise RuntimeError("FactorRiskModel must be fitted first.")

    def _locate(self, date: Any) -> int:
        self._check()
        when = pd.Timestamp(date)
        if pd.isna(when):                       # a missing date sorts last: it would return the newest forecast
            raise ValueError(f"The date is missing ({date!r}); pass a date of the model or a later one.")
        t = int(self.dates_.searchsorted(when, side="right")) - 1
        if t < 0:
            raise ValueError(f"{when.date()} is before the first date of the model ({self.dates_[0].date()}).")
        return t

    def _select(self, t: int, assets: Optional[Sequence[Any]], on_missing: str) -> Tuple[pd.Index, np.ndarray]:
        if on_missing not in {"raise", "drop"}:
            raise ValueError("on_missing must be 'raise' or 'drop'.")
        d = self._d
        if assets is None:
            pos = np.flatnonzero(d.avail[t] & np.isfinite(self._spec[t]))
            return d.assets[pos], pos
        names = pd.Index(assets)
        pos = d.assets.get_indexer(names)
        ok = pos >= 0
        ok[ok] = d.avail[t, pos[ok]] & np.isfinite(self._spec[t, pos[ok]])
        if not ok.all():
            if on_missing == "raise":
                bad = [str(a) for a in names[~ok][:8]]
                raise KeyError(
                    f"{int((~ok).sum())} asset(s) have no exposures or specific risk on {self.dates_[t].date()}: {bad}. "
                    "Pass on_missing='drop' to leave them out."
                )
            names, pos = names[ok], pos[ok]
        return names, pos

    def first_date(self) -> pd.Timestamp:
        """First date with a factor covariance."""
        self._check()
        ok = np.flatnonzero(np.isfinite(self._fcov[:, 0, 0]))
        if len(ok) == 0:
            raise ValueError(f"The model has fewer than {self._min_history} regressions; no covariance is available.")
        return self.dates_[int(ok[0])]

    def factor_covariance(self, date: Any) -> pd.DataFrame:
        """Factor covariance per bar, as of ``date`` (the latest model date not after it)."""
        t = self._locate(date)
        F = self._fcov[t]
        if not np.isfinite(F[0, 0]):
            raise ValueError(
                f"No factor covariance on {self.dates_[t].date()}: the model needs {self._min_history} regressions "
                "before it reports one (see min_history)."
            )
        return pd.DataFrame(F, index=self.factors_, columns=self.factors_)

    def exposures(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        """Exposures (assets x factors) known at the close of ``date``."""
        t = self._locate(date)
        names, pos = self._select(t, assets, on_missing)
        return pd.DataFrame(self._exposure_matrix(self._d, t, pos), index=names, columns=self.factors_)

    def specific_variance(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.Series:
        """Specific variance per bar, as of ``date``."""
        t = self._locate(date)
        names, pos = self._select(t, assets, on_missing)
        return pd.Series(self._spec[t, pos], index=names, name="specific_variance")

    def specific_variances(self) -> pd.DataFrame:
        """Specific variance per bar predicted at the close of every date (dates x assets), NaN where an asset has no forecast."""
        self._check()
        return pd.DataFrame(np.where(self._d.avail, self._spec, np.nan), index=self.dates_, columns=self.assets_)

    def standardized_specific_returns(self) -> pd.DataFrame:
        """
        Specific return of each bar over the specific volatility predicted for it (dates x assets).

        Row ``t`` holds the specific return of bar ``t`` divided by the specific volatility predicted
        at the close of ``t - 1``, the forecast in hand before the bar. A calibrated model gives
        values of unit variance; :func:`~factorlab.risk.evaluation.evaluate_specific_risk` tests
        that by group of stocks.

        A residual of the day's regression is smaller than the specific return behind it, because
        the regression has fitted part of it: by ``sqrt(1 - h)``, with ``h`` the leverage of the
        asset in that regression. The residual is divided by that factor whatever ``dof_adjust``
        says, so that the test is fair in a small universe and shows the forecasts of a model
        fitted with ``dof_adjust=False`` as too low.

        On a bar inside an event window (``event_col``) the factor is another. The regression
        takes back the share ``h`` of the asset's own return, whose variance is the whole
        forecast, and gives it the share ``h`` of the other assets' returns, whose variances
        are those the regression weights stand for. With ``event_weights=False`` these are
        ordinary: the residual has the variance ``(1 - h) * ((1 - h) * v + h * v / m)`` for a
        forecast ``v`` that holds the multiple ``m`` of an ordinary bar's variance, which is
        ``(1 - h) * v`` again when ``m`` is 1. With ``event_weights`` the regression divided
        the asset's weight by the multiple ``c`` it took for the bar, and the second term is
        ``h * v * c / m``: ``(1 - h) * v`` once more when the regression took the multiple of
        the forecast, with the small ``h`` such a weight leaves the asset.
        """
        self._check()
        resid = self.specific_returns_.to_numpy(dtype=float)
        lev = np.minimum(self._leverage.astype(float), _MAX_LEVERAGE)
        before = np.full(resid.shape, np.nan)
        before[1:] = np.where(self._d.avail[:-1], self._spec[:-1], np.nan)
        own = 1.0 - lev
        if self._event_inside is not None:
            # of the forecast of a bar in an event window only the ordinary part is shared with the other assets,
            # or the part that the regression weights of the bar stand for
            multiple = np.ones(resid.shape)
            multiple[1:] = self._event_inside[:-1]
            assumed = self._scale_of_bar(self._d)
            own = (1.0 - lev) * ((1.0 - lev) + (lev if assumed is None else lev * assumed) / multiple)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = resid / np.sqrt(own * before)
        z[~np.isfinite(z)] = np.nan
        return pd.DataFrame(z, index=self.dates_, columns=self.assets_)

    def event_offsets(self) -> pd.DataFrame:
        """
        With ``event_col``: the place of every bar in its asset's event window (dates x assets).

        0 on an event bar, 1 on the bar after it, -1 on the bar before it, and NaN on an ordinary
        bar, all as the calendar had it at the close of the bar before. The bars with a number are
        the ones the model forecasts with a multiplier, so this is the split to score the specific
        risk forecasts on. The event bars are also the ones it keeps out of an asset's ordinary
        variance.
        """
        self._check()
        if self._d.event_offset is None:
            raise ValueError("The model has no event calendar: fit it with event_col.")
        place = self._d.event_offset
        return pd.DataFrame(np.where(place == _NO_EVENT, np.nan, place.astype(float)), index=self.dates_, columns=self.assets_)

    def event_multipliers(self) -> pd.DataFrame:
        """
        With ``event_col``: what the calendar puts into every specific variance (dates x assets).

        Row ``t`` holds, for each asset, the multiple of an ordinary bar's variance inside the
        forecast made at the close of ``t``: the multiplier of the next bar when it lies in an
        event window (the mean over the bars of the horizon when ``horizon`` is more than 1), and
        1 otherwise. Dividing :meth:`specific_variances` by it gives the variance of an ordinary
        bar, apart from what missing exposures add to a young asset's forecast.
        """
        self._check()
        if self._event_inside is None:
            raise ValueError("The model has no event calendar: fit it with event_col.")
        return pd.DataFrame(np.where(self._d.avail, self._event_inside, np.nan), index=self.dates_, columns=self.assets_)

    def factor_structure(
        self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """``(B, F, d)`` as of ``date``: exposures, factor covariance and specific variances."""
        t = self._locate(date)
        F = self.factor_covariance(date)
        names, pos = self._select(t, assets, on_missing)
        B = pd.DataFrame(self._exposure_matrix(self._d, t, pos), index=names, columns=self.factors_)
        return B, F, pd.Series(self._spec[t, pos], index=names, name="specific_variance")

    def covariance(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        """Asset covariance per bar, ``B F B' + D``, as of ``date``."""
        B, F, dvar = self.factor_structure(date, assets, on_missing)
        b = B.to_numpy()
        cov = b @ F.to_numpy() @ b.T
        cov[np.diag_indices_from(cov)] += dvar.to_numpy()
        return pd.DataFrame(cov, index=B.index, columns=B.index)

    def precision(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        """Inverse of :meth:`covariance`, by the Woodbury identity (cheap for many assets)."""
        B, F, dvar = self.factor_structure(date, assets, on_missing)
        b, f, dv = B.to_numpy(), F.to_numpy(), dvar.to_numpy()
        live = np.diag(f) > 0.0
        b, f = b[:, live], f[np.ix_(live, live)]
        bd = b / dv[:, None]
        core = np.linalg.inv(f) + b.T @ bd
        prec = np.diag(1.0 / dv) - bd @ np.linalg.solve(core, bd.T)
        return pd.DataFrame(0.5 * (prec + prec.T), index=B.index, columns=B.index)

    def pure_factor_portfolios(self, date: Any) -> pd.DataFrame:
        """
        Factor-mimicking portfolios implied by the regression, as of ``date`` (factors x assets).

        The return of row ``j`` over the next bar is the estimate of factor ``j``'s return. A style
        portfolio has unit exposure to its style, zero exposure to the other styles and to every
        industry and country, and zero net weight. With a market factor and industries, the market
        portfolio is fully invested with industries (and countries) in the proportions of the
        constraint and no style exposure, and an industry portfolio is long its industry and short
        the market; with countries it also holds every country in the market's proportions, and a
        country portfolio is the mirror image. Only assets of the estimation universe carry weight.
        With a calendar of events (``event_col``, ``event_weights``) an asset inside an event window
        on the next bar carries less weight, and one that reports on it next to none: the portfolios
        keep their exposures and step around the returns that say least about the factors.
        """
        t = self._locate(date)
        d = self._d
        w_all = self._weights(d, t, self._mode, self._weight_var)
        est = d.avail[t] & d.univ[t] & np.isfinite(w_all) & (w_all > 0.0)
        idx = np.flatnonzero(est)
        if len(idx) < self._min_assets:
            raise ValueError(f"Fewer than {self._min_assets} assets in the estimation universe on {self.dates_[t].date()}.")
        _, cols, P = self._cross_section(d, t, idx, w_all[idx])
        out = pd.DataFrame(0.0, index=self.factors_, columns=d.assets[idx])
        out.iloc[cols, :] = P
        return out

    def predicted_beta(self, date: Any, benchmark: pd.Series, assets: Optional[Sequence[Any]] = None) -> pd.Series:
        """Beta of each asset to the portfolio ``benchmark`` (weights), as of ``date``."""
        B, F, dvar = self.factor_structure(date, assets, "drop")
        wb = benchmark.reindex(B.index).fillna(0.0).to_numpy(dtype=float)
        if not np.any(wb != 0.0):
            raise ValueError("benchmark has no weight on assets the model covers on that date.")
        b, f = B.to_numpy(), F.to_numpy()
        cov_wb = b @ (f @ (b.T @ wb)) + dvar.to_numpy() * wb
        return pd.Series(cov_wb / float(wb @ cov_wb), index=B.index, name="beta")

    def decompose(self, weights: pd.Series, date: Any, benchmark: Optional[pd.Series] = None) -> Dict[str, Any]:
        """
        Split the predicted risk of a portfolio into factor and specific parts.

        Parameters
        ----------
        weights : pd.Series
            Portfolio weights by asset.
        benchmark : pd.Series, optional
            Benchmark weights. When given, the active portfolio
            ``weights - benchmark`` is decomposed (tracking error).

        Returns
        -------
        dict
            ``total_vol``, ``factor_vol``, ``specific_vol`` (annualized),
            ``specific_share`` (of variance), ``exposures`` (portfolio exposure
            to each factor), ``factor_contribution`` and ``asset_contribution``
            (shares of total variance, each summing with the rest to 1),
            ``group_contribution`` (market / industry / country / style /
            specific) and ``uncovered`` (assets with weight the model has no
            forecast for).
        """
        h = weights.astype(float)
        if benchmark is not None:
            h = h.sub(benchmark.astype(float), fill_value=0.0)
        h = h[h != 0.0]
        if h.empty:
            raise ValueError("The portfolio has no non-zero weight.")
        B, F, dvar = self.factor_structure(date, list(h.index), "drop")
        uncovered = [a for a in h.index if a not in B.index]
        hv = h.reindex(B.index).to_numpy()
        b, f, dv = B.to_numpy(), F.to_numpy(), dvar.to_numpy()
        expo = b.T @ hv
        fb = f @ expo
        factor_var = float(expo @ fb)
        spec_var = float(np.sum(hv ** 2 * dv))
        total = factor_var + spec_var
        if total <= 0.0:
            raise ValueError("Predicted variance is zero.")
        factor_contrib = pd.Series(expo * fb / total, index=self.factors_, name="factor_contribution")
        asset_contrib = pd.Series(hv * (b @ fb + dv * hv) / total, index=B.index, name="asset_contribution")
        groups = {g: float(factor_contrib.reindex(names).sum()) for g, names in self.factor_groups_.items() if names}
        groups["specific"] = spec_var / total
        ann = float(self.ann_factor)
        return {
            "date": self.dates_[self._locate(date)],
            "total_vol": float(np.sqrt(total * ann)),
            "factor_vol": float(np.sqrt(max(factor_var, 0.0) * ann)),
            "specific_vol": float(np.sqrt(spec_var * ann)),
            "specific_share": spec_var / total,
            "exposures": pd.Series(expo, index=self.factors_, name="exposure"),
            "factor_contribution": factor_contrib,
            "asset_contribution": asset_contrib,
            "group_contribution": pd.Series(groups, name="group_contribution"),
            "uncovered": uncovered,
        }

    def summary(self) -> pd.DataFrame:
        """One row per factor: annualized mean and volatility of its return, and how often it is significant."""
        self._check()
        fr, ts = self.factor_returns_, self.t_stats_
        ann = float(self.ann_factor)
        group = {name: g for g, names in self.factor_groups_.items() for name in names}
        out = pd.DataFrame(
            {
                "group": pd.Series(group),
                "n_obs": fr.notna().sum(),
                "ann_return": fr.mean() * ann,
                "ann_vol": fr.std() * np.sqrt(ann),
                "mean_abs_t": ts.abs().mean(),
                "share_abs_t_above_2": (ts.abs() > 2.0).sum() / ts.notna().sum().replace(0, np.nan),
            }
        ).reindex(self.factors_)
        out.attrs["mean_r2"] = float(self.r2_.mean())
        out.attrs["mean_n_assets"] = float(self.n_obs_[self.n_obs_ > 0].mean())
        return out

    def exposure_diagnostics(self, step: int = 21, start: Any = None, end: Any = None) -> pd.DataFrame:
        """
        Stability and collinearity of the style exposures.

        Two checks a factor structure should pass (Menchero, Orr & Wang 2011, section 2.1),
        computed on every ``step``-th date between ``start`` and ``end`` (default: the whole
        panel) with the weights of the regression:

        * the stability coefficient of a style is the cross-sectional correlation between its
          exposures on a date and ``step`` bars later. With a month between the two, above 0.90
          is desirable and a style below 0.80 moves too fast to be a risk factor.
        * the variance inflation factor is ``1 / (1 - R2)`` of the regression of a style's
          exposures on all the other factors of the model. A large value (5 is a common limit)
          means the other factors nearly replicate the style, which makes its return noisy.

        Returns
        -------
        pd.DataFrame
            One row per style: ``coverage`` (mean share of the estimation universe that has a
            value; the rest gets the neutral exposure 0), ``stability`` and ``stability_min``
            (mean and lowest over the dates), ``vif`` and ``vif_max``. ``attrs["stability"]`` and
            ``attrs["vif"]`` hold the values by date.
        """
        self._check()
        if not self.style_factors:
            raise ValueError("The model has no style factor.")
        if int(step) < 1:
            raise ValueError("step must be >= 1.")
        d = self._d
        T, Ks = len(d.dates), len(self.style_factors)
        first = 0 if start is None else int(np.searchsorted(d.dates, pd.Timestamp(start), side="left"))
        last = T - 1 if end is None else int(np.searchsorted(d.dates, pd.Timestamp(end), side="right")) - 1
        sample = list(range(first, last + 1, int(step)))
        stability = np.full((len(sample), Ks), np.nan)
        vif = np.full((len(sample), Ks), np.nan)
        centred = self.market_factor or bool(d.groups)   # the other factors then span a constant

        for row, s in enumerate(sample):
            w_all = self._weights(d, s, self._mode, self._weight_var)
            est = d.avail[s] & d.univ[s] & np.isfinite(w_all) & (w_all > 0.0)
            idx = np.flatnonzero(est)
            if len(idx) < self._min_assets:
                continue
            w = w_all[idx] / w_all[idx].mean()
            X, cols, _ = self._cross_section(d, s, idx, w)
            if len(idx) <= X.shape[1]:
                continue
            sw = np.sqrt(w)
            for q in np.flatnonzero(cols >= self._style_offset):
                k = int(cols[q]) - self._style_offset
                y = X[:, q]
                others = np.delete(X, q, axis=1)
                if others.shape[1]:
                    coef = np.linalg.lstsq(others * sw[:, None], y * sw, rcond=None)[0]
                    resid = y - others @ coef
                else:
                    resid = y
                centre = float(np.sum(w * y) / np.sum(w)) if centred else 0.0
                total = float(np.sum(w * (y - centre) ** 2))
                left = float(np.sum(w * resid ** 2))
                if total > 0.0:
                    vif[row, k] = total / left if left > 1e-12 * total else np.inf
            s2 = s + int(step)
            if s2 >= T:
                continue
            both = idx[d.avail[s2, idx]]
            if len(both) < 3:
                continue
            wb = w_all[both]
            for k in np.flatnonzero(d.style_active[s] & d.style_active[s2]):
                a, b = d.Z[s, both, k].astype(float), d.Z[s2, both, k].astype(float)
                a, b = a - np.sum(wb * a) / wb.sum(), b - np.sum(wb * b) / wb.sum()
                scale = np.sqrt(np.sum(wb * a * a) * np.sum(wb * b * b))
                if scale > 0.0:
                    stability[row, k] = float(np.sum(wb * a * b) / scale)

        dates = d.dates[sample]
        by_date = {
            "stability": pd.DataFrame(stability, index=dates, columns=self.style_factors),
            "vif": pd.DataFrame(vif, index=dates, columns=self.style_factors),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # a style with no value on any sampled date
            out = pd.DataFrame(
                {
                    "coverage": d.style_coverage[sample].astype(float).mean(axis=0) if sample else np.nan,
                    "stability": np.nanmean(stability, axis=0) if sample else np.nan,
                    "stability_min": np.nanmin(stability, axis=0) if sample else np.nan,
                    "vif": np.nanmean(vif, axis=0) if sample else np.nan,
                    "vif_max": np.nanmax(vif, axis=0) if sample else np.nan,
                },
                index=pd.Index(self.style_factors, name="style"),
            )
        out.attrs.update(by_date)
        out.attrs["step"] = int(step)
        return out
