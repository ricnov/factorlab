"""
A risk model made from returns alone, and the average of several risk models.

:class:`StatisticalRiskModel` finds its factors by principal components, so it needs no industries, styles or market
values. It is a second opinion on the risk of a universe that has a fundamental model, and a first one for a universe
that has no characteristics (funds, foreign shares). :class:`AveragedRiskModel` puts two or more models into one. Their
errors have different sources: a fundamental model misses what its list of factors leaves out, a statistical one mistakes
noise for structure. Both classes have the methods of :class:`~factorlab.risk.FactorRiskModel` that the optimizers and
the scorecards read (``factor_structure``, ``covariance``, ``factor_covariance``, ``dates_``, ``first_date``).

References
----------
Paleologo (2025), The Elements of Quantitative Investing, Wiley, sections 7.2 and 7.5 (two-stage weighted PCA; the use of
    a statistical model beside a fundamental one). The procedure here differs from the printed one in four points, see
    :class:`StatisticalRiskModel`.
Donoho, Gavish, Johnstone (2018), "Optimal shrinkage of eigenvalues in the spiked covariance model", Annals of Statistics
    46(4), 1742-1778.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

__all__ = ["AveragedRiskModel", "StatisticalRiskModel", "spiked_eigenvalues"]

_MIN_ASSETS = 20
_RECENT = 21


def spiked_eigenvalues(
    sample: Union[Sequence[float], np.ndarray], ratio: float, noise: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    True variance of factors from the largest eigenvalues of a sample covariance.

    With ``n`` assets, ``T`` observations and noise of variance ``noise`` in every asset, the sample eigenvalue of a
    factor is too high (the noise adds up along it) and its eigenvector is tilted away from the true one. For large
    ``n`` and ``T`` both effects have a closed form, and this function inverts it.

    Parameters
    ----------
    sample : the largest eigenvalues of the sample covariance.
    ratio : ``n / T``; with weighted observations the effective number ``(sum w)^2 / sum w^2`` stands for ``T``.
    noise : variance of the noise, the level of the other eigenvalues.

    Returns
    -------
    (variance, alignment) : ``variance`` is that of the factor alone, without the noise, and is zero for an eigenvalue
    below ``noise * (1 + sqrt(ratio))^2``, which noise alone produces. ``alignment`` is the squared cosine between the
    sample eigenvector and the true one: 0.7 means that a portfolio neutral to the estimated factor still has 30% of the
    exposure's square to something else.
    """
    if not float(ratio) > 0.0 or not float(noise) > 0.0:
        raise ValueError("ratio and noise must be > 0.")
    g = float(ratio)
    y = np.asarray(sample, dtype=float) / float(noise)
    above = y > (1.0 + np.sqrt(g)) ** 2
    b = np.where(above, y + 1.0 - g, 2.0 + 2.0 * np.sqrt(g))
    spike = 0.5 * (b + np.sqrt(np.maximum(b * b - 4.0 * np.where(above, y, 1.0), 0.0))) - 1.0  # l - 1
    spike = np.maximum(spike, 1e-12)
    alignment = np.where(above, (1.0 - g / spike ** 2) / (1.0 + g / spike), 0.0)
    return np.where(above, float(noise) * spike, 0.0), np.clip(alignment, 0.0, 1.0)


class _Fit(NamedTuple):
    position: np.ndarray      # columns of the returns that have a forecast
    loadings: np.ndarray      # assets x factors, in return units
    variances: np.ndarray     # variance of each factor
    specific: np.ndarray      # specific variance of each asset
    alignment: np.ndarray     # squared cosine of each factor
    core: np.ndarray          # was the asset in the PCA?
    axes: np.ndarray          # eigenvectors over the assets of the PCA, in the order of ``columns``
    sigma: np.ndarray         # volatility each of them was divided by
    columns: np.ndarray       # their columns of the returns


def _components(x: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """The ``k`` largest eigenvalues of ``x'x``, their eigenvectors (columns), and the trace."""
    t, n = x.shape
    if n <= t:
        values, vectors = np.linalg.eigh(x.T @ x)
        return np.maximum(values[::-1][:k], 0.0), vectors[:, ::-1][:, :k], float(values.sum())
    values, left = np.linalg.eigh(x @ x.T)
    values, left = np.maximum(values[::-1], 0.0), left[:, ::-1]
    top = np.maximum(values[:k], 1e-300)
    return values[:k], (x.T @ left[:, :k]) / np.sqrt(top), float(values.sum())


class StatisticalRiskModel:
    """
    Factor risk model from returns alone: principal components in two stages.

    On every date the last ``lookback`` returns are used. Stage 1 takes ``n_first`` components out of the returns and
    measures what is left of each asset: its specific volatility, with a short memory. Stage 2 divides the returns by it,
    so that no wild stock takes a component for itself, and finds ``n_factors`` components with a long memory. The
    eigenvalues are corrected for the noise in them (:func:`spiked_eigenvalues`).

    An asset with gaps or a short history does not take part in the components. It gets loadings from a regression of its
    returns on the factors, pulled towards the loadings of the other assets, the more the shorter its history. So a fund,
    a foreign share or a new listing can be put on the model of a broad market: leave it out of ``universe``.

    Parameters
    ----------
    n_factors : factors of the model. Too few cost more than too many; below ten a broad universe is badly described.
    n_first : components taken out in stage 1.
    lookback : returns used on each date.
    fast_half_life, slow_half_life : half-lives, in bars, of the weights on squared returns in stage 1 and 2.
    min_obs : returns an asset needs within the window to get a forecast.
    clip : limit for standardized returns in stage 2, so that one day does not make a factor.
    ann_factor : bars per year, passed on to the optimizers.

    Attributes
    ----------
    dates_, assets_ : of the returns.
    factors_ : ``pc_1`` to ``pc_K``.

    Notes
    -----
    Differences from Procedure 7.1 of Paleologo (2025): the half-lives are those of the weights on SQUARED returns; the
    exact inverse of the eigenvalues' bias is used, not its limit for large values; the noise is taken out of the factor
    variances, where the printed version counts it twice; and assets with gaps get loadings.

    The short memory of stage 1 changes only how the specific risk is spread over the assets. The LEVEL of all variances
    follows ``slow_half_life``, because stage 2 divides the whole window by one number per asset and multiplies it back
    at the end. After a jump of the market's volatility this model is slow; :class:`~factorlab.risk.FactorRiskModel` is not.
    The same holds for a single stock: one that has become calm, such as the target of a takeover, keeps a forecast of
    about its old volatility for many months and can take a component for itself.

    The components are refitted on every date and have no fixed meaning: do not bound or attribute them one by one.

    Use it in an average (:class:`AveragedRiskModel`) rather than alone. It makes good minimum variance portfolios, but
    for lists of 20 stocks its forecast was worse than the fundamental model's, most of all for lists of last year's
    winners against the average stock (QLIKE +0.16 in the US, t 2.8, and +0.14 in the euro area, t 2.5).
    """

    def __init__(
        self,
        n_factors: int = 15,
        n_first: int = 5,
        lookback: int = 504,
        fast_half_life: float = 42.0,
        slow_half_life: float = 252.0,
        min_obs: int = 126,
        clip: Optional[float] = 10.0,
        ann_factor: float = 252,
    ):
        if int(n_factors) < 1 or int(n_first) < 0:
            raise ValueError("n_factors must be at least 1 and n_first at least 0.")
        if not (float(fast_half_life) > 0.0 and float(slow_half_life) > 0.0):
            raise ValueError("The half-lives must be > 0.")
        if not 20 <= int(min_obs) <= int(lookback):
            raise ValueError("min_obs must be between 20 and lookback.")
        if int(lookback) < 2 * max(int(n_factors), int(n_first)):
            raise ValueError("lookback must be at least twice the number of factors.")
        if clip is not None and not float(clip) > 0.0:
            raise ValueError("clip must be > 0 or None.")
        self.n_factors = int(n_factors)
        self.n_first = int(n_first)
        self.lookback = int(lookback)
        self.fast_half_life = float(fast_half_life)
        self.slow_half_life = float(slow_half_life)
        self.min_obs = int(min_obs)
        self.clip = None if clip is None else float(clip)
        self.ann_factor = ann_factor

    # -------------------------------------------------------------------------- data
    def fit(self, returns: pd.DataFrame, universe: Optional[pd.DataFrame] = None) -> "StatisticalRiskModel":
        """
        Store the data; the factors of a date are found when they are asked for.

        Parameters
        ----------
        returns : simple returns, dates x assets, with missing values where an asset did not trade.
        universe : optional table of booleans, dates x assets: the assets whose returns make the factors on each date
            (default: all). The others get loadings by regression.
        """
        if not isinstance(returns, pd.DataFrame):
            raise TypeError("returns must be a DataFrame of dates x assets.")
        if not returns.index.is_unique or not returns.columns.is_unique:
            raise ValueError("The dates and the assets of returns must be unique.")
        ordered = returns.sort_index()
        values = ordered.to_numpy(dtype=float)
        self._returns = np.where(np.isfinite(values), values, np.nan)
        self.dates_ = ordered.index
        self.assets_ = ordered.columns
        self.factors_ = [f"pc_{k + 1}" for k in range(self.n_factors)]
        if universe is None:
            self._universe = None
        else:
            aligned = universe.reindex(index=self.dates_, columns=self.assets_)
            if not aligned.notna().to_numpy().any():
                raise ValueError("universe has no date and asset in common with returns (time zones?).")
            self._universe = aligned.where(aligned.notna(), False).astype(bool).to_numpy()
        self._first: Optional[int] = None
        self._cache: Dict[int, _Fit] = {}
        return self

    def _check(self) -> None:
        if not hasattr(self, "_returns"):
            raise ValueError("Call fit(returns) first.")

    def _locate(self, date: Any) -> int:
        self._check()
        if date is None or pd.isna(date):  # a missing date sorts last: it would return the newest forecast
            raise ValueError("The date is missing (None or NaT).")
        key = pd.Timestamp(date) if isinstance(self.dates_, pd.DatetimeIndex) else date
        t = int(self.dates_.searchsorted(key, side="right")) - 1
        if t < 0:
            raise ValueError(f"{date} is before the first row of the returns.")
        return t

    def _core(self, t: int) -> np.ndarray:
        """Columns that make the factors on row ``t``: nearly complete in the window, seen lately, moving, in the universe."""
        window = self._returns[max(0, t - self.lookback + 1): t + 1]
        seen = np.isfinite(window)
        ok = (seen.mean(axis=0) >= 0.97) & seen[-_RECENT:].any(axis=0) & (np.abs(np.where(seen, window, 0.0)) > 0.0).any(axis=0)
        if self._universe is not None:
            ok &= self._universe[t]
        return np.flatnonzero(ok)

    @property
    def _needed(self) -> int:
        return max(_MIN_ASSETS, 2 * self.n_factors)

    def _enough(self, t: int) -> bool:
        return t + 1 >= max(self.lookback // 2, 2 * self.n_factors) and len(self._core(t)) >= self._needed

    def first_date(self) -> Any:
        """First date with a forecast."""
        self._check()
        if self._first is None:
            start = max(self.lookback // 2, 2 * self.n_factors) - 1
            self._first = next((t for t in range(start, len(self.dates_)) if self._enough(t)), -1)
        if self._first < 0:
            raise ValueError(
                f"No date has {self._needed} assets with a complete window of {self.lookback} returns."
            )
        return self.dates_[self._first]

    # -------------------------------------------------------------------------- estimation
    def _fit_at(self, t: int) -> _Fit:
        if t in self._cache:
            return self._cache[t]
        if not self._enough(t):
            raise ValueError(f"No forecast on {self.dates_[t]}: too few returns or too few assets with a complete window.")
        window = self._returns[max(0, t - self.lookback + 1): t + 1]
        seen = np.isfinite(window)
        x = np.where(seen, window, 0.0)
        age = np.arange(len(x) - 1, -1, -1, dtype=float)
        fast, slow = 0.5 ** (age / self.fast_half_life), 0.5 ** (age / self.slow_half_life)
        core = self._core(t)
        r, m = x[:, core], seen[:, core]

        # stage 1: specific volatility with a short memory
        rest = r * np.sqrt(fast)[:, None]
        if self.n_first:
            _, axes, _ = _components(rest, self.n_first)
            rest = rest - (rest @ axes) @ axes.T
        sigma = np.sqrt((rest ** 2).sum(axis=0) / np.maximum(fast @ m, 1e-12))
        moves = sigma > 1e-8  # a suspended share has no volatility and no place in the model
        core, r, m, sigma = core[moves], r[:, moves], m[:, moves], sigma[moves]
        if len(core) < self._needed:
            raise ValueError(f"No forecast on {self.dates_[t]}: only {len(core)} assets have returns that move, {self._needed} are needed.")
        sigma = np.maximum(sigma, 0.1 * np.median(sigma))

        # stage 2: factors of the standardized returns with a long memory
        z = r / sigma
        if self.clip is not None:
            z = np.clip(z, -self.clip, self.clip)
        total = float(slow.sum())
        n, n_eff = len(core), total ** 2 / float((slow ** 2).sum())
        k = self.n_factors
        values, axes, trace = _components(z * np.sqrt(slow / total)[:, None], k)
        noise = max(trace - float(values.sum()), 1e-12) / ((n - k) * (1.0 - k / n_eff))
        variances, alignment = spiked_eigenvalues(values, n / n_eff, noise)
        axes = axes * np.where(axes.sum(axis=0) < 0.0, -1.0, 1.0)  # an eigenvector has no sign of its own
        position, coefficients, scale, inside = core, axes, sigma, np.ones(n, dtype=bool)
        specific = noise * sigma ** 2

        # the other assets: regression on the factors, with the loadings of the core as prior
        others = np.setdiff1d(
            np.flatnonzero((seen.sum(axis=0) >= self.min_obs) & seen[-_RECENT:].any(axis=0)), core, assume_unique=True
        )
        if len(others):
            factors = z @ axes
            # what the residual of a regression on the factors is worth, read from the core
            left = (fast @ ((z - factors @ axes.T) * sigma) ** 2) / np.maximum(fast @ m, 1e-12)
            worth = float(np.median(specific / np.maximum(left, 1e-24)))
            mean, spread = axes.mean(axis=0), np.maximum(axes.var(axis=0), 1e-12)
            level = float(np.median(sigma / np.sqrt(np.maximum((fast @ r ** 2) / np.maximum(fast @ m, 1e-12), 1e-24))))
            rows, sizes, keep = [], [], []
            for j in others:
                on = seen[:, j]
                f, y, ws, wf = factors[on], x[on, j], slow[on], fast[on]
                own = level * float(np.sqrt(wf @ y ** 2 / wf.sum()))
                if own <= 1e-8:
                    continue
                gram = (f * ws[:, None]).T @ f / noise + np.diag(1.0 / spread)
                common = np.zeros(len(y))          # the part of its returns that the factors explain
                for _ in range(4):
                    unit, rest = own, (y - common) / own
                    # only what the factors do not explain is cut: the returns of a fund are large against its own part
                    u = common / unit + (rest if self.clip is None else np.clip(rest, -self.clip, self.clip))
                    c = np.linalg.solve(gram, (f * ws[:, None]).T @ u / noise + mean / spread)
                    common = unit * (f @ c)
                    own = max(float(np.sqrt(wf @ (y - common) ** 2 / wf.sum())), 0.1 * unit)
                rows.append(c * unit / own)        # the loadings are multiplied by ``own`` below
                sizes.append(own)
                keep.append(j)
            if keep:
                position = np.concatenate([core, np.asarray(keep, dtype=int)])
                coefficients = np.vstack([axes, np.asarray(rows)])
                scale = np.concatenate([sigma, np.asarray(sizes)])
                specific = np.concatenate([specific, worth * np.asarray(sizes) ** 2])
                inside = np.concatenate([inside, np.zeros(len(keep), dtype=bool)])
        order = np.argsort(position)
        root = np.sqrt(n)  # loadings of the size of a volatility instead of 1 / sqrt(n) of it
        out = _Fit(
            position=position[order],
            loadings=(coefficients * scale[:, None] * root)[order],
            variances=variances / n,
            specific=specific[order],
            alignment=alignment,
            core=inside[order],
            axes=axes,
            sigma=sigma,
            columns=core,
        )
        if len(self._cache) >= 4:
            self._cache.pop(next(iter(self._cache)))
        self._cache[t] = out
        return out

    # -------------------------------------------------------------------------- forecasts
    def _select(self, fit: _Fit, t: int, assets: Optional[Sequence[Any]], on_missing: str) -> np.ndarray:
        if on_missing not in {"raise", "drop"}:
            raise ValueError("on_missing must be 'raise' or 'drop'.")
        if assets is None:
            return np.arange(len(fit.position))
        place = pd.Series(np.arange(len(fit.position)), index=self.assets_[fit.position])
        rows = place.reindex(pd.Index(assets))
        if rows.isna().any() and on_missing == "raise":
            missing = list(rows.index[rows.isna()][:5])
            raise ValueError(f"{int(rows.isna().sum())} asset(s) have no forecast on {self.dates_[t]}, for example {missing}.")
        return rows.dropna().to_numpy(dtype=int)

    def factor_structure(
        self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """``(B, F, d)`` as of ``date``: loadings, factor covariance (diagonal) and specific variances, per bar."""
        t = self._locate(date)
        fit = self._fit_at(t)
        rows = self._select(fit, t, assets, on_missing)
        names = self.assets_[fit.position[rows]]
        return (
            pd.DataFrame(fit.loadings[rows], index=names, columns=self.factors_),
            pd.DataFrame(np.diag(fit.variances), index=self.factors_, columns=self.factors_),
            pd.Series(fit.specific[rows], index=names, name="specific_variance"),
        )

    def exposures(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        """Loadings on the components as of ``date``."""
        return self.factor_structure(date, assets, on_missing)[0]

    def factor_covariance(self, date: Any) -> pd.DataFrame:
        """Covariance of the components per bar as of ``date`` (diagonal)."""
        return self.factor_structure(date)[1]

    def specific_variance(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.Series:
        """Specific variances per bar as of ``date``."""
        return self.factor_structure(date, assets, on_missing)[2]

    def covariance(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        """Asset covariance per bar as of ``date``."""
        return _assemble(*self.factor_structure(date, assets, on_missing))

    def factor_returns(self, date: Any, lookback: int = 756) -> pd.DataFrame:
        """
        Past returns of the components of ``date``, dates x ``pc_k``: what they would have earned with today's loadings.

        One regression per bar of the standardized returns on today's eigenvectors, over the assets with a return on it.
        The components are found again on every date, so there is no history of factor returns that fits all dates; this
        one is made for ``date``, for example to link the model with that of another market
        (:func:`~factorlab.risk.link_factor_covariances`).
        """
        t = self._locate(date)
        fit = self._fit_at(t)
        first = max(0, t - int(lookback) + 1)
        z = self._returns[first: t + 1][:, fit.columns] / fit.sigma
        if self.clip is not None:
            z = np.clip(z, -self.clip, self.clip)
        seen = np.isfinite(z)
        k = fit.axes.shape[1]
        out = np.full((len(z), k), np.nan)
        for row in np.flatnonzero(seen.sum(axis=1) >= 2 * k):
            a = fit.axes[seen[row]]
            out[row] = np.linalg.solve(a.T @ a + 1e-9 * np.eye(k), a.T @ z[row, seen[row]])
        return pd.DataFrame(out / np.sqrt(len(fit.columns)), index=self.dates_[first: t + 1], columns=self.factors_)

    def factor_table(self, date: Any) -> pd.DataFrame:
        """
        One row per component: ``volatility`` it gives the average asset (per year), its ``share`` of the average asset's
        variance, and ``alignment``, the expected squared cosine with the true factor (see :func:`spiked_eigenvalues`).
        """
        fit = self._fit_at(self._locate(date))
        part = (fit.loadings[fit.core] ** 2).mean(axis=0) * fit.variances
        whole = part.sum() + float(fit.specific[fit.core].mean())
        return pd.DataFrame(
            {"volatility": np.sqrt(part * float(self.ann_factor)), "share": part / whole, "alignment": fit.alignment},
            index=self.factors_,
        )


def _assemble(exposures: pd.DataFrame, factor_cov: pd.DataFrame, own: pd.Series) -> pd.DataFrame:
    b = exposures.to_numpy()
    cov = b @ factor_cov.to_numpy() @ b.T
    cov[np.diag_indices_from(cov)] += own.to_numpy()
    return pd.DataFrame(0.5 * (cov + cov.T), index=exposures.index, columns=exposures.index)


def _filled(
    structure: Tuple[pd.DataFrame, pd.DataFrame, pd.Series], variance: pd.Series
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """A model's structure over ``variance.index``; what it lacks gets its mean loadings and the given total variance."""
    exposures, factor_cov, own = structure
    b, d = exposures.reindex(variance.index), own.reindex(variance.index)
    gap = d.isna().to_numpy()
    if gap.any():
        mean = exposures.mean().to_numpy()
        common = float(mean @ factor_cov.to_numpy() @ mean)
        total = variance.to_numpy(dtype=float)[gap]
        scale = np.minimum(1.0, np.sqrt(0.9 * total / common)) if common > 0.0 else np.ones(len(total))
        values, rest = b.to_numpy(dtype=float).copy(), d.to_numpy(dtype=float).copy()
        values[gap] = scale[:, None] * mean
        rest[gap] = total - scale ** 2 * common
        b, d = pd.DataFrame(values, b.index, b.columns), pd.Series(rest, d.index, name=d.name)
    return b, factor_cov, d


class AveragedRiskModel:
    """
    Average of the covariances of several risk models, in factor form.

    The factors of all models stand side by side. Each model keeps its exposures, so limits on a fundamental model's
    exposures still work in an optimizer, and its factor covariance and specific variances are multiplied by its weight.
    The covariance is then the weighted average.

    Parameters
    ----------
    models : fitted models with ``factor_structure``, ``dates_`` and ``first_date``: a list, or a dict of names.
    weights : one positive number per model; they are scaled to add up to one. Default: equal.
    fill : what happens to an asset that the first model knows and another one does not, such as a new listing in a model
        from returns. ``False``: the average has no forecast for it. ``True``: in the other model it gets the mean
        loadings of all assets there and the variance that the first model gives it.

    Notes
    -----
    * The factor covariance is WEIGHTED. In an average of a fundamental and a statistical model with equal weights, half
      of the market's variance stands under ``market`` and half under the components. Attribute risk to factors with the
      fundamental model alone.
    * Factors that have the same name in two models are called ``name (model)``.
    * Evidence, fundamental and statistical model with equal weights against the fundamental one, June 2016 (US: January)
      to December 2026, every 21 days; rule written down before the euro area and the 24 US industries were looked at.
      Realised variance of the minimum variance portfolio with short sales, without, and without and with a cap: euro area
      -21%, -14%, -10% (p 0.003, 0.021, 0.003), S&P 500 -20%, -11%, -6% (p 0.022, 0.009, 0.005), lower in both halves
      each time. Portfolios of up to 40 stocks with high momentum, weighted for the least active risk: active variance
      -10% (t -8.6) and -9% (t -4.0).
    * Most of that comes from any second model made from returns. The average with nonlinear shrinkage of the sample
      covariance is behind by 1% to 4% (US without short sales p 0.002, euro area p 0.06).
    * For a list that is already chosen the forecast is no better than the fundamental model's (nine kinds of lists,
      largest t 1.6 against, 1.8 for): the gain is in choosing weights, not in measuring them.
    """

    def __init__(
        self, models: Union[Mapping[str, Any], Sequence[Any]], weights: Optional[Sequence[float]] = None, fill: bool = False
    ):
        named = dict(models) if isinstance(models, Mapping) else {f"model_{i + 1}": m for i, m in enumerate(models)}
        if len(named) < 2:
            raise ValueError("Give at least two models.")
        for name, model in named.items():
            missing = [a for a in ("factor_structure", "dates_", "first_date") if not hasattr(model, a)]
            if missing:
                raise TypeError(f"{name} must be a fitted factor risk model; it lacks {missing}.")
        if isinstance(weights, Mapping):
            weights = [weights[name] for name in named]
        w = np.ones(len(named)) if weights is None else np.asarray(list(weights), dtype=float)
        if w.shape != (len(named),) or not np.all(np.isfinite(w)) or np.any(w <= 0.0):
            raise ValueError("weights must be one positive number per model.")
        self.models = named
        self.fill = bool(fill)
        self.weights = pd.Series(w / w.sum(), index=list(named), name="weight")

    @property
    def ann_factor(self) -> Any:
        """Bars per year of the first model."""
        return getattr(next(iter(self.models.values())), "ann_factor", 252)

    @property
    def dates_(self) -> pd.Index:
        """Dates that all models have."""
        out = None
        for model in self.models.values():
            out = model.dates_ if out is None else out.intersection(model.dates_)
        return out

    @property
    def factors_(self) -> List[str]:
        """Factors of all models, side by side."""
        return [name for names in self._names({k: list(m.factors_) for k, m in self.models.items()}).values() for name in names]

    def first_date(self) -> Any:
        """First of ``dates_`` with a forecast from every model."""
        first = max(model.first_date() for model in self.models.values())
        later = self.dates_[self.dates_ >= first]
        if len(later) == 0:
            raise ValueError("The models have no date in common on which all of them have a forecast.")
        return later[0]

    @staticmethod
    def _names(factors: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
        count: Dict[Any, int] = {}
        for names in factors.values():
            for name in names:
                count[name] = count.get(name, 0) + 1
        return {k: [f"{n} ({k})" if count[n] > 1 else n for n in names] for k, names in factors.items()}

    def parts(
        self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise"
    ) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame, pd.Series]]:
        """What each model says, not weighted: name -> ``(B, F, d)``, all over the same assets."""
        found: Dict[str, Tuple[pd.DataFrame, pd.DataFrame, pd.Series]] = {}
        for name, model in self.models.items():
            if not (self.fill and found):
                found[name] = model.factor_structure(date, assets, on_missing)
                continue
            exposures, factor_cov, own = next(iter(found.values()))
            whole = pd.Series(np.einsum("ij,jk,ik->i", exposures, factor_cov, exposures), exposures.index) + own
            found[name] = _filled(model.factor_structure(date, None, "drop"), whole)
        common = next(iter(found.values()))[0].index
        for exposures, _, _ in found.values():
            common = common[common.isin(exposures.index)]
        return {name: (b.loc[common], f, d.loc[common]) for name, (b, f, d) in found.items()}

    def factor_structure(
        self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """``(B, F, d)`` with ``B F B' + diag(d)`` the average covariance per bar."""
        parts = self.parts(date, assets, on_missing)
        common = next(iter(parts.values()))[0].index
        names = self._names({k: list(p[1].columns) for k, p in parts.items()})
        every = [n for v in names.values() for n in v]
        joint = pd.DataFrame(0.0, index=every, columns=every)
        tables, own = [], pd.Series(0.0, index=common, name="specific_variance")
        for name, (exposures, factor_cov, specific) in parts.items():
            w = float(self.weights[name])
            table = exposures[list(factor_cov.columns)].copy()
            table.columns = names[name]
            tables.append(table)
            joint.loc[names[name], names[name]] = w * factor_cov.to_numpy()
            own = own + w * specific
        return pd.concat(tables, axis=1), joint, own.rename("specific_variance")

    def factor_covariance(self, date: Any) -> pd.DataFrame:
        """Weighted factor covariances of the models, uncorrelated between models."""
        return self.factor_structure(date, None, "drop")[1]

    def covariance(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        """Average asset covariance per bar as of ``date``."""
        return _assemble(*self.factor_structure(date, assets, on_missing))
