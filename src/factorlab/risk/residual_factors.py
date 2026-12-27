"""
Factors that a fundamental risk model has missed, read off its own specific returns.

A factor risk model takes the specific returns of two stocks as independent. In lists of similar companies they are
not, because whatever a narrow industry shares is left in them: the specific part of the variance of ten random
US stocks from one SIC-2 group was 1.7 times the forecast of a model with 12 industries (S&P 500, 2016 to 2026).
:class:`ResidualFactorOverlay` runs a principal component analysis on the correlations of the standardized specific
returns and adds the first components to the model as factors of their own ::

    Cov = B F B' + S (Q Q' + diag(1 - q_i' q_i)) S          S = diag(specific volatilities), Q = V_K L_K^(1/2)

with ``V_K, L_K`` the first ``K`` eigenvectors and eigenvalues. The specific variance of every stock stays what the
model says; only its split into a common and an own part is new. Because the result is again exposures, a factor
covariance and own variances, every optimizer of the library takes it like the model itself.

This is a statistical model behind a fundamental one: Paleologo (2025) discusses statistical factors in chapter 7, new
factors from structured residuals ("push-outs") in section 4.4 and sparse residual correlations in section 6.4.4.
Fan, Liao and Mincheva (2013) threshold the residual correlations instead; that is more accurate for broad lists and
does not fit the ``(exposures, factors, own variances)`` form.

References
----------
- Paleologo, G. A. (2025). The Elements of Quantitative Investing. Wiley. Sections 4.4, 6.4.4 and 7.
- Fan, J., Liao, Y., Mincheva, M. (2013). Large Covariance Estimation by Thresholding Principal Orthogonal
  Complements. Journal of the Royal Statistical Society B 75(4), 603-680.
"""
from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = ["ResidualFactorOverlay"]

_CLIP = 5.0              # standardized specific returns beyond this count as this much
_OWN_FLOOR = 0.05        # share of its specific variance that every asset keeps for itself
_MIN_ASSETS = 30         # assets with enough history needed for a principal component analysis


class ResidualFactorOverlay:
    """
    A fitted factor risk model with principal components of its specific returns as further factors.

    Parameters
    ----------
    model : FactorRiskModel
        Fitted model: anything with ``factor_structure``, ``standardized_specific_returns``, ``dates_`` and ``first_date``.
    n_factors : int
        Components added. 5 and 10 were tested; 10 did better for lists of one narrow industry.
    lookback : int
        Bars of specific returns used, up to and including the date of the forecast.
    half_life : float
        Half-life of their exponential weights, in bars.
    min_obs : int
        Returns within ``lookback`` that an asset needs. One with fewer keeps an independent specific return.

    Notes
    -----
    * Evidence, S&P 500, 118 months from December 2016, 21 days ahead, 12 industries and 8 styles, against the model
      alone. Specific part of the variance, realised over forecast: ten stocks of one SIC-2 group 1.70 without and 1.18
      with ten components, a stock and the nine most correlated with it 2.36 and 1.14; QLIKE lower by 0.23 and 0.56,
      Holm-adjusted p below 0.001, in both halves. Ten stocks of one of the 12 broad industries: lower by 0.008, p below
      0.001. Random lists and lists of momentum winners: no difference. Of the whole variance of the SIC-2 lists against
      the average stock, the ratio fell from 1.7 to 1.5 (60 dates): the rest is factor risk. The minimum variance
      portfolio had a volatility of 12.75% instead of 13.11% with short sales and 13.59% instead of 13.65% without.
    * Finer industries do most of the same work and come first. With 24 of them (French's 49 folded at ten stocks) the
      ratio of the SIC-2 lists was 1.28 without and 1.10 with ten components, that of the most correlated lists 1.91
      and 1.09; lists of momentum winners were then forecast slightly worse (QLIKE +0.011, adjusted p 0.20) and the
      minimum variance portfolio no longer gained significantly.
    * So it is a tool for judging and building concentrated lists, not a better default.
    * A scheduled event (``event_col`` of the model) is the company's own: its variance stays with the stock, and only the
      variance of an ordinary bar is shared with similar stocks.
    * Components are refitted on every date and have no fixed meaning: do not bound or attribute them one by one.
    """

    def __init__(self, model: Any, n_factors: int = 10, lookback: int = 504, half_life: float = 504.0, min_obs: int = 252):
        missing = [a for a in ("factor_structure", "standardized_specific_returns", "dates_", "first_date") if not hasattr(model, a)]
        if missing:
            raise TypeError(f"model must be a fitted factor risk model; it lacks {missing}.")
        if int(n_factors) < 1:
            raise ValueError("n_factors must be at least 1.")
        if not float(half_life) > 0.0:
            raise ValueError("half_life must be > 0.")
        if not 2 <= int(min_obs) <= int(lookback):
            raise ValueError("min_obs must be between 2 and lookback.")
        self.model = model
        self.n_factors = int(n_factors)
        self.lookback = int(lookback)
        self.half_life = float(half_life)
        self.min_obs = int(min_obs)
        z = model.standardized_specific_returns()
        self._z = z.to_numpy(dtype=float)
        self._dates = pd.DatetimeIndex(z.index)
        self._columns = pd.Index(z.columns)
        self._cache: Tuple[Optional[int], Optional[pd.DataFrame]] = (None, None)
        self._events: Optional[pd.DataFrame] = None

    # -------------------------------------------------------------------------- the model's own parts
    @property
    def ann_factor(self) -> Any:
        return self.model.ann_factor

    @property
    def dates_(self) -> pd.DatetimeIndex:
        return self.model.dates_

    @property
    def assets_(self) -> Any:
        return self.model.assets_

    def first_date(self) -> pd.Timestamp:
        """First date with a forecast: the model has one and enough assets have ``min_obs`` specific returns."""
        start = max(0, int(self._dates.searchsorted(pd.Timestamp(self.model.first_date()), side="left")))
        for t in range(start, len(self._dates)):
            if len(self._kept(t)) >= self._needed:
                return self._dates[t]
        raise ValueError(f"Never do {self._needed} assets have {self.min_obs} specific returns within {self.lookback} bars.")

    @property
    def factors_(self) -> List[str]:
        """The model's factors, then ``residual_1`` to ``residual_K``."""
        return [*self.model.factors_, *self._names()]

    def _names(self) -> List[str]:
        return [f"residual_{k + 1}" for k in range(self.n_factors)]

    # -------------------------------------------------------------------------- residual factors
    @property
    def _needed(self) -> int:
        return max(_MIN_ASSETS, 2 * self.n_factors)

    def _kept(self, t: int) -> np.ndarray:
        """Positions of the assets with enough specific returns on bar ``t`` that still trade."""
        seen = np.isfinite(self._z[max(0, t - self.lookback + 1): t + 1])
        # an asset that has left has no recent returns and would only take up a component
        return np.flatnonzero((seen.sum(axis=0) >= self.min_obs) & seen[-min(21, len(seen)):].any(axis=0))

    def residual_loadings(self, date: Any) -> pd.DataFrame:
        """
        Loadings of the standardized specific returns on the components (assets x ``residual_k``), as of ``date``.

        The squares of a row add up to the share of the asset's specific variance that the components hold. Assets
        without enough history are left out.
        """
        if date is None or pd.isna(date):
            raise ValueError("date is missing.")
        t = int(self._dates.searchsorted(pd.Timestamp(date), side="right")) - 1
        if t < 0:
            raise ValueError(f"No specific returns on or before {date}.")
        if self._cache[0] == t:
            return self._cache[1].copy()
        z = self._z[max(0, t - self.lookback + 1): t + 1]
        z = np.where(np.isfinite(z), np.clip(z, -_CLIP, _CLIP), np.nan)
        seen = np.isfinite(z)
        keep = self._kept(t)
        if len(keep) < self._needed:
            raise ValueError(f"Only {len(keep)} assets have {self.min_obs} specific returns before {self._dates[t].date()}.")
        z, seen = z[:, keep], seen[:, keep].astype(float)
        root = np.sqrt(0.5 ** (np.arange(len(z) - 1, -1, -1, dtype=float) / self.half_life))[:, None]
        x, m = np.where(seen > 0.0, z, 0.0) * root, seen * root
        cov = (x.T @ x) / np.maximum(m.T @ m, 1e-12)
        sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        corr = cov / np.outer(sd, sd)
        values, vectors = np.linalg.eigh(0.5 * (corr + corr.T))
        top = slice(-1, -self.n_factors - 1, -1)
        loadings = vectors[:, top] * np.sqrt(np.maximum(values[top], 0.0))
        share = (loadings ** 2).sum(axis=1)
        over = share > 1.0 - _OWN_FLOOR
        loadings[over] *= np.sqrt((1.0 - _OWN_FLOOR) / share[over])[:, None]
        # an eigenvector has no sign of its own: point each component so that its loadings add up to a positive number
        loadings *= np.where(loadings.sum(axis=0) < 0.0, -1.0, 1.0)
        out = pd.DataFrame(loadings, index=self._columns[keep], columns=self._names())
        self._cache = (t, out)
        return out.copy()

    def _event_multiple(self, date: Any, assets: pd.Index) -> pd.Series:
        """How many times an ordinary bar's variance a coming event puts into each forecast; 1 without a calendar."""
        inner = self.model
        while not hasattr(inner, "event_multipliers") and hasattr(inner, "model"):
            inner = inner.model
        if getattr(inner, "event_multiplier_", None) is None:
            return pd.Series(1.0, index=assets)
        if self._events is None:
            self._events = inner.event_multipliers()
        t = int(self._events.index.searchsorted(pd.Timestamp(date), side="right")) - 1
        return self._events.iloc[t].reindex(assets).fillna(1.0).clip(lower=1.0)

    def factor_structure(
        self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """``(B, F, d)`` with the components as further factors of variance one: exposures, factor covariance, own variances."""
        exposures, factor_cov, own = self.model.factor_structure(date, assets, on_missing)
        loadings = self.residual_loadings(date).reindex(exposures.index).fillna(0.0)
        ordinary = own / self._event_multiple(date, exposures.index)
        extra = loadings.mul(np.sqrt(ordinary), axis=0)
        names = self._names()
        clash = [n for n in names if n in factor_cov.columns]
        if clash:
            raise ValueError(f"The model already has factors called {clash}.")
        joint = pd.DataFrame(0.0, index=[*factor_cov.index, *names], columns=[*factor_cov.columns, *names])
        joint.loc[factor_cov.index, factor_cov.columns] = factor_cov.to_numpy()
        joint.loc[names, names] = np.eye(len(names))
        left = own - ordinary * (loadings ** 2).sum(axis=1)
        return pd.concat([exposures, extra], axis=1), joint, left.rename("specific_variance")

    def score_volatility(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        """
        Volatility per bar (``"total"``, ``"specific"``) by which an optimizer multiplies a score: the model's own.

        The components only split the specific variance of a stock in two. What a stock does apart from the model's
        factors is still all of it, so expected returns of ``ic * specific volatility * score`` keep their size.
        """
        if hasattr(self.model, "score_volatility"):
            return self.model.score_volatility(date, assets, on_missing)
        exposures, factor_cov, own = self.model.factor_structure(date, assets, on_missing)
        b, d = exposures.to_numpy(dtype=float), own.to_numpy(dtype=float)
        common = np.einsum("ij,jk,ik->i", b, factor_cov.to_numpy(dtype=float), b)
        return pd.DataFrame({"total": np.sqrt(common + d), "specific": np.sqrt(d)}, index=exposures.index)

    def factor_covariance(self, date: Any) -> pd.DataFrame:
        """The model's factor covariance per bar, with the components as uncorrelated factors of variance one."""
        own = self.model.factor_covariance(date)
        names = self._names()
        out = pd.DataFrame(0.0, index=[*own.index, *names], columns=[*own.columns, *names])
        out.loc[own.index, own.columns] = own.to_numpy()
        out.loc[names, names] = np.eye(len(names))
        return out

    def covariance(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        """Asset covariance per bar as of ``date``."""
        exposures, factor_cov, own = self.factor_structure(date, assets, on_missing)
        b = exposures.to_numpy()
        cov = b @ factor_cov.to_numpy() @ b.T
        cov[np.diag_indices_from(cov)] += own.to_numpy()
        return pd.DataFrame(cov, index=exposures.index, columns=exposures.index)

    def pairs(self, date: Any, assets: Optional[Sequence[Any]] = None, top: int = 20) -> pd.DataFrame:
        """
        The pairs of assets whose specific returns move together most, by the components' correlation.

        For a list of stocks: which two of them are in truth one bet. Columns ``asset_1``, ``asset_2``, ``correlation``.
        """
        loadings = self.residual_loadings(date)
        if assets is not None:
            loadings = loadings.reindex([a for a in assets if a in loadings.index])
        if len(loadings) < 2:
            return pd.DataFrame(columns=["asset_1", "asset_2", "correlation"])
        q = loadings.to_numpy()
        i, j = np.triu_indices(len(q), 1)
        value = (q @ q.T)[i, j]
        order = np.argsort(-value)[: int(top)]
        return pd.DataFrame({"asset_1": loadings.index[i[order]], "asset_2": loadings.index[j[order]], "correlation": value[order]})
