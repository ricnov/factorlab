"""
Alpha alignment: the risk of the part of a forecast that the risk factors do not explain.

A risk model splits the variance of a portfolio into common factors and specific risk. An optimizer that
maximizes a forecast against that model looks for the cheapest way to hold the forecast, and the cheapest
is the part of it that has no exposure to any factor: the model charges it for specific risk only, which
diversifies away. If the stocks in that part share a risk the model does not know (the forecast is itself a
characteristic, and characteristics often carry common risk), the optimizer loads on it and the realised
risk comes out above the forecast. The effect is known as the misalignment of alpha and risk factors (Lee
and Stefek 2008; Saxena and Stubbs 2010, 2013).

With ``Cov = B F B' + D`` and a forecast ``a``, the unspanned part is what is left of ``a`` after a
regression on the exposures with weights ``1 / D``::

    a_perp = a - B (B' D^-1 B)^-1 B' D^-1 a

The portfolio ``x = D^-1 a_perp / sqrt(a_perp' D^-1 a_perp)`` has no exposure to any factor (``B' x = 0``)
and, if the model is complete, a variance of exactly one per bar. Its realised returns therefore measure
what the model misses *in the direction the optimizer will take*:

* :func:`alignment_test` reports the realised over the predicted volatility of that portfolio, with a
  bootstrap interval, next to the same number for signals of the same shape handed to random stocks.
* :class:`AlphaAlignedRiskModel` wraps a fitted model and adds the missing variance ``kappa``, forecast
  from the past returns of that portfolio, to the covariance. It has ``factor_structure`` and
  ``covariance`` and takes the place of the model in
  :class:`~factorlab.portfolio.optimization.ConstrainedMeanVarianceOptimizer`.

Differences from the literature. Saxena and Stubbs scale the unspanned alpha to unit length and estimate the
variance of its return; when specific variances differ, that portfolio still has factor exposure and its
return mixes in factor risk the model already counts. Here the portfolio is neutral to every factor and the
estimate is the variance *in excess of* the specific risk the model already charges. The second form of the
correction (``mode="orthogonal"``) charges the same excess in every direction outside the factors, which is
the shape of skfolio's ``OrthogonalCovarianceUncertaintySet`` with a radius estimated from the forecast's own
returns instead of set by the user.

References
----------
* Lee, J.-H. and Stefek, D. (2008). Do Risk Factors Eat Alphas? Journal of Portfolio Management 34(4).
* Saxena, A., Martin, C. and Stubbs, R. (2010). Finance, Statistics, Accounting, Optimization and some
  Alignment Problems. Axioma Research Paper 28.
* Saxena, A. and Stubbs, R. (2013). The Alpha Alignment Factor: A Solution to the Underestimation of Risk
  for Optimized Active Portfolios. Journal of Risk 15(3).
"""
from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence, Tuple, Union
from warnings import warn

import numpy as np
import pandas as pd

__all__ = ["unspanned_signal", "alignment_test", "AlphaAlignedRiskModel", "ALIGNMENT_FACTOR"]

ALIGNMENT_FACTOR = "alpha_alignment"   # name of the extra column of exposures with mode="alpha"
_CLIP = 6.0                            # standardized returns are clipped here before they are squared


# ---------------------------------------------------------------------------------------------------
# Projections
# ---------------------------------------------------------------------------------------------------
def _factor_basis(b: np.ndarray, root_weight: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the span of ``D^-1/2 B`` (columns that repeat others, such as dummies, drop out)."""
    if b.shape[1] == 0:
        return np.zeros((b.shape[0], 0))
    q, s, _ = np.linalg.svd(b * root_weight[:, None], full_matrices=False)
    return q[:, s > 1e-9 * max(float(s[0]), 1e-300)]


def _unspanned(signals: np.ndarray, b: np.ndarray, dvar: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    ``(P, size, share)`` for a matrix of signals (assets x signals): ``P = D^-1/2 a_perp`` scaled to unit length,
    its length before scaling and the share of ``a' D^-1 a`` outside the factors. A signal without an unspanned
    part has a column of zeros.
    """
    root_w = 1.0 / np.sqrt(dvar)
    g = signals * root_w[:, None]
    q = _factor_basis(b, root_w)
    p = g - q @ (q.T @ g)
    p = p - q @ (q.T @ p)                                    # once more: removes the rounding of the first pass
    total = np.sqrt((g ** 2).sum(axis=0))
    size = np.sqrt((p ** 2).sum(axis=0))
    live = size > 1e-8 * np.maximum(total, 1e-300)
    share = np.where(total > 0.0, (size / np.where(total > 0.0, total, 1.0)) ** 2, np.nan)
    return np.where(live, p / np.where(live, size, 1.0), 0.0), np.where(live, size, 0.0), share


def unspanned_signal(signal: pd.Series, exposures: pd.DataFrame, specific_variance: pd.Series) -> Tuple[pd.Series, float]:
    """
    Part of a cross-sectional signal that the factor exposures do not explain, and its share.

    Parameters
    ----------
    signal : pd.Series
        Signal or expected return by asset. Missing values count as zero, as in the optimizers.
    exposures : pd.DataFrame
        Factor exposures, assets x factors.
    specific_variance : pd.Series
        Specific variances by asset; the regression weights are their inverses.

    Returns
    -------
    (unspanned, share)
        ``a_perp`` in the units of the signal, by asset, and ``a_perp' D^-1 a_perp / a' D^-1 a`` between 0 (the
        factors explain the signal completely) and 1.
    """
    if not isinstance(exposures, pd.DataFrame):
        raise TypeError("exposures must be a DataFrame, assets x factors.")
    names = exposures.index
    d = pd.Series(specific_variance).reindex(names).to_numpy(dtype=float)
    if not (np.isfinite(d).all() and (d > 0.0).all()):
        raise ValueError("specific_variance must be positive and finite for every asset of exposures.")
    a = _clean(pd.Series(signal).reindex(names).to_numpy(dtype=float))
    b = exposures.to_numpy(dtype=float)
    if not np.isfinite(b).all():
        raise ValueError("exposures has missing values.")
    p, size, share = _unspanned(a[:, None], b, d)
    return pd.Series(p[:, 0] * size[0] * np.sqrt(d), index=names, name="unspanned"), float(share[0])


def _clean(values: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(values), values, 0.0)


# ---------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------
def _check_model(model: Any) -> None:
    for name in ("factor_structure", "dates_", "first_date"):
        if not hasattr(model, name):
            raise TypeError(f"model must be a fitted FactorRiskModel or a wrapper of one (it has no '{name}').")


def _check_signals(signals: Any, what: str = "signals") -> pd.DataFrame:
    if isinstance(signals, pd.Series) and isinstance(signals.index, pd.MultiIndex):
        signals = signals.unstack()
    if not isinstance(signals, pd.DataFrame) or isinstance(signals.index, pd.MultiIndex):
        raise TypeError(f"{what} must be a wide DataFrame (dates x assets) or a Series indexed by (date, asset).")
    if signals.index.has_duplicates or signals.columns.has_duplicates:
        raise ValueError(f"{what} has duplicated dates or assets.")
    return signals.sort_index()


def _returns_of(model: Any, returns: Optional[pd.DataFrame]) -> pd.DataFrame:
    if returns is None:
        inner = model
        while not hasattr(inner, "specific_returns_") and hasattr(inner, "model"):
            inner = inner.model
        returns = getattr(inner, "specific_returns_", None)
        if returns is None:
            raise ValueError("The model has no specific_returns_; give returns (dates x assets).")
    if not isinstance(returns, pd.DataFrame) or isinstance(returns.index, pd.MultiIndex):
        raise TypeError("returns must be a wide DataFrame (dates x assets).")
    return returns.sort_index()


def _score_scale(model: Any, date: Any, B: pd.DataFrame, F: pd.DataFrame, dvar: pd.Series) -> np.ndarray:
    """Total and specific volatility per bar that turn a score into an expected return, assets x 2."""
    if hasattr(model, "score_volatility"):                   # a corrected model: the volatilities of the model it wraps
        return model.score_volatility(date, list(B.index), on_missing="drop").to_numpy(dtype=float)
    b, d = B.to_numpy(dtype=float), dvar.to_numpy(dtype=float)
    return np.sqrt(np.column_stack([np.einsum("ij,jk,ik->i", b, F.to_numpy(dtype=float), b) + d, d]))


def _standardized_returns(
    model: Any,
    signals: Sequence[pd.DataFrame],
    returns: pd.DataFrame,
    scores: bool,
    start: Any = None,
    end: Any = None,
    placebo: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns of the unspanned-signal portfolios with a predicted variance of one, by bar, and the unspanned shares.

    The portfolio of a bar uses the exposures, the specific variances and the latest signal known at the close of
    the bar before. ``placebo`` (assets x draws, uniform numbers) adds, for every signal, copies in which each
    asset gets the value found at its own fixed random rank in the signal's cross-section of the date.
    """
    dates = pd.Index(model.dates_)
    first = dates.get_loc(model.first_date())
    lo = first if start is None else max(first, int(dates.searchsorted(pd.Timestamp(start), side="left")))
    hi = len(dates) - 1 if end is None else min(len(dates) - 1, int(dates.searchsorted(pd.Timestamp(end), side="right")))
    where = [s.index.searchsorted(dates, side="right") - 1 for s in signals]
    tables = [s.to_numpy(dtype=float) for s in signals]
    next_ret = returns.reindex(dates).to_numpy(dtype=float)
    n_draws = 0 if placebo is None else placebo.shape[1]
    n_out = len(signals) * (1 + n_draws)
    values = np.full((len(dates), n_out), np.nan)
    shares = np.full((len(dates), len(signals)), np.nan)
    names: Optional[pd.Index] = None
    sig_cols: List[np.ndarray] = []
    ret_cols, ranks = np.empty(0, dtype=int), np.empty((0, 0))
    for t in range(lo, hi):
        if all(w[t] < 0 for w in where):
            continue
        try:
            B, F, dvar = model.factor_structure(dates[t], None, on_missing="drop")
        except ValueError:                                   # no forecast on this date
            continue
        if names is None or not B.index.equals(names):
            names = B.index
            sig_cols = [s.columns.get_indexer(names) for s in signals]
            ret_cols = returns.columns.get_indexer(names)
            if placebo is not None:
                ranks = placebo.reindex(names).to_numpy(dtype=float)
        b, d = B.to_numpy(dtype=float), dvar.to_numpy(dtype=float)
        scale = _score_scale(model, dates[t], B, F, dvar)[:, 0] if scores else 1.0
        block = np.zeros((len(names), n_out))
        for j, (table, w, cols) in enumerate(zip(tables, where, sig_cols)):
            if w[t] < 0:
                continue
            row = np.where(cols >= 0, table[w[t]][np.maximum(cols, 0)], np.nan)
            block[:, j] = _clean(row) * scale
            if n_draws:
                known = np.sort(row[np.isfinite(row)])
                if len(known) > 1:
                    pick = np.minimum((ranks * len(known)).astype(int), len(known) - 1)
                    at = len(signals) + j * n_draws
                    block[:, at:at + n_draws] = known[pick] * (scale[:, None] if scores else 1.0)
        p, size, share = _unspanned(block, b, d)
        r = np.where(ret_cols >= 0, next_ret[t + 1][np.maximum(ret_cols, 0)], np.nan)
        if not np.isfinite(r).any():
            continue
        out = (_clean(r) / np.sqrt(d)) @ p
        values[t + 1] = np.where(size > 0.0, out, np.nan)
        shares[t + 1] = np.where(np.asarray([w[t] >= 0 for w in where]), share[: len(signals)], np.nan)
    return pd.DataFrame(values, index=dates), pd.DataFrame(shares, index=dates)


# ---------------------------------------------------------------------------------------------------
# Diagnostic
# ---------------------------------------------------------------------------------------------------
def _ratio_interval(z: np.ndarray, n_boot: int, level: float, rng: np.random.Generator) -> Tuple[float, float]:
    """Circular block bootstrap interval of the root mean square of ``z``, blocks of ``3 sqrt(T)`` bars."""
    t = len(z)
    block = min(int(np.ceil(3.0 * np.sqrt(t))), max(1, t // 8))
    q = z ** 2
    cum = np.concatenate([[0.0], np.cumsum(np.concatenate([q, q[:block]]))])
    starts = rng.integers(0, t, size=(n_boot, int(np.ceil(t / block))))
    draws = np.sqrt((cum[starts + block] - cum[starts]).sum(axis=1) / (starts.shape[1] * block))
    lo, hi = np.quantile(draws, [(1.0 - level) / 2.0, (1.0 + level) / 2.0])
    return float(lo), float(hi)


def alignment_test(
    model: Any,
    signals: Union[pd.DataFrame, pd.Series, Mapping[str, Any]],
    returns: Optional[pd.DataFrame] = None,
    scores: bool = True,
    start: Any = None,
    end: Any = None,
    n_placebo: int = 19,
    n_boot: int = 999,
    level: float = 0.95,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Does the part of a signal outside the risk factors carry risk the model does not see?

    On every bar the unspanned part of the signal is held as a portfolio with no factor exposure and a predicted
    variance of one (module docstring), and its return over the next bar is recorded. Under a complete model the
    root mean square of those returns, ``ratio``, is 1. Above 1 the stocks the signal favours move together for a
    reason that is not in the model, and a portfolio optimized on the signal will be riskier than forecast.

    A model's specific variances have errors of their own, so ``ratio`` is not exactly 1 for a signal without
    any common risk either. The placebo columns give the level to compare with: the same cross-section of
    values handed to random stocks, each stock keeping its rank over time.

    Parameters
    ----------
    model : FactorRiskModel
        Fitted model, or a wrapper with ``factor_structure``, ``dates_`` and ``first_date``.
    signals : pd.DataFrame, pd.Series or mapping of them
        One signal (dates x assets, or a Series by (date, asset)) or ``{name: signal}``. Rows may be sparser than
        the bars (monthly); the last row at or before a date is used.
    returns : pd.DataFrame, optional
        Asset returns, dates x assets. Default: the specific returns of the model, which give the same result
        because the portfolios have no factor exposure.
    scores : bool
        ``True`` (default): the signals are scores, and the forecast is the score times the predicted volatility
        of the asset, as with ``ic`` in the mean-variance optimizers. ``False``: they are expected returns.
    start, end : date-like, optional
        First and last date on which portfolios are formed.
    n_placebo : int
        Placebo copies of each signal. 0 switches them off.
    n_boot, level, seed
        Draws, coverage and seed of the block bootstrap interval of ``ratio``.

    Returns
    -------
    pd.DataFrame
        One row per signal: ``ratio``, ``low`` and ``high`` (interval), ``placebo`` (mean ratio of the copies),
        ``placebo_max``, ``p_value`` (share of the signal and its copies with a ratio at least as high, at least
        ``1 / (n_placebo + 1)``), ``extra_variance`` (``ratio ** 2 - 1``), ``unspanned_share`` (average share of the
        signal outside the factors) and ``n_obs``. ``.attrs["returns"]`` holds the standardized returns.

    Notes
    -----
    Returns beyond 6 predicted standard deviations are clipped before squaring, so that one takeover does not
    decide the result.
    """
    _check_model(model)
    if not isinstance(signals, Mapping):
        signals = {"signal": signals}
    if not signals:
        raise ValueError("signals is empty.")
    if int(n_placebo) < 0 or int(n_boot) < 99 or not 0.5 <= float(level) < 1.0:
        raise ValueError("n_placebo must be >= 0, n_boot >= 99 and level in [0.5, 1).")
    names = [str(k) for k in signals]
    tables = [_check_signals(v, f"signals[{k!r}]") for k, v in signals.items()]
    rets = _returns_of(model, returns)
    rng = np.random.default_rng(seed)
    placebo = None
    if int(n_placebo) > 0:
        universe = pd.Index(getattr(model, "assets_", rets.columns))
        placebo = pd.DataFrame(rng.random((len(universe), int(n_placebo))), index=universe)
    z, shares = _standardized_returns(model, tables, rets, bool(scores), start, end, placebo)
    rows = {}
    for j, name in enumerate(names):
        own = z.iloc[:, j].dropna()
        if len(own) < 60:
            raise ValueError(f"signal {name!r}: only {len(own)} bars with a forecast and a return; at least 60 are needed.")
        clipped = np.clip(own.to_numpy(), -_CLIP, _CLIP)
        ratio = float(np.sqrt(np.mean(clipped ** 2)))
        low, high = _ratio_interval(clipped, int(n_boot), float(level), rng)
        row = {"ratio": ratio, "low": low, "high": high}
        if placebo is not None:
            at = len(names) + j * int(n_placebo)
            other = z.iloc[:, at:at + int(n_placebo)].reindex(own.index).to_numpy()
            copies = np.sqrt(np.nanmean(np.clip(other, -_CLIP, _CLIP) ** 2, axis=0))
            row.update(
                placebo=float(np.mean(copies)), placebo_max=float(np.max(copies)),
                p_value=float((1 + int((copies >= ratio).sum())) / (1 + len(copies))),
            )
        row.update(extra_variance=ratio ** 2 - 1.0, unspanned_share=float(shares.iloc[:, j].mean()), n_obs=len(own))
        rows[name] = row
    out = pd.DataFrame(rows).T
    out["n_obs"] = out["n_obs"].astype(int)
    kept = z.iloc[:, : len(names)].dropna(how="all")
    kept.columns = names
    out.attrs["returns"] = kept
    return out


# ---------------------------------------------------------------------------------------------------
# Risk model wrapper
# ---------------------------------------------------------------------------------------------------
class AlphaAlignedRiskModel:
    """
    A fitted factor risk model that also charges the common risk hidden in the unspanned part of a forecast.

    On every bar the unspanned part of the forecast is a factor-neutral portfolio with a predicted variance of
    one (module docstring). The excess of its realised variance over one,

        kappa_t = max(0, EWMA_t(clip(f, -6, 6)^2) - 1),

    known at the close of ``t``, is added to the covariance for the next bar:

    * ``mode="orthogonal"`` (default): in every direction outside the factors,
      ``Cov + kappa (D - B (B' D^-1 B)^-1 B')``. The structure keeps the model's factors, with a larger specific
      risk and a factor covariance reduced by what that adds in the directions of the factors.
    * ``mode="alpha"``: in the direction of the unspanned forecast alone,
      ``Cov + kappa a_perp a_perp' / (a_perp' D^-1 a_perp)``, the alpha alignment factor of Saxena and Stubbs. The
      structure has one more factor, ``"alpha_alignment"``, with variance ``kappa``, so its exposure can also be
      bounded with ``factor_bounds``.

    The expected returns that ``ConstrainedMeanVarianceOptimizer`` makes of scores (``ic * volatility * score``) keep
    using the volatilities of the wrapped model (:meth:`score_volatility`).

    The covariance is never below the model's. Which form fits better depends on the constraints. Without them
    the optimal portfolio is unspanned exactly along the forecast and the two agree; a long-only limit or a cap on
    names bends the unspanned part away from the forecast, where ``"alpha"`` no longer charges it (Saxena and
    Stubbs discuss the case). Evidence on the S&P 500 is in ``docs/portfolio_alignment_few_names.md``.

    Parameters
    ----------
    model : FactorRiskModel
        Fitted model, or a wrapper with ``factor_structure``, ``dates_`` and ``first_date``.
    signals : pd.DataFrame or pd.Series
        History of the forecast the portfolio will be optimized on: dates x assets, or by (date, asset). The last
        row at or before a date is used, so monthly rows are fine. Missing values count as zero.
    scores : bool
        ``True`` (default): scores that the optimizer multiplies by the volatility of the asset (its ``ic``
        argument). ``False``: expected returns.
    mode : {"orthogonal", "alpha"}
        Where the extra variance is charged.
    half_life : float
        Half-life of the EWMA of squared returns, in bars.
    min_periods : int
        Bars of the unspanned portfolio needed before ``kappa`` is used; before that the covariance is the
        model's.
    returns : pd.DataFrame, optional
        Asset returns, dates x assets. Default: the model's specific returns.

    Attributes
    ----------
    standardized_returns_ : pd.Series
        Return of the unspanned portfolio per predicted standard deviation, by date.
    extra_variance_ : pd.Series
        ``kappa`` as of each date.
    unspanned_share_ : pd.Series
        Share of the forecast outside the factors, for the portfolio held into each date.

    Notes
    -----
    * Nothing looks ahead: the portfolio whose return is realised on ``t`` was formed from the signal, the
      exposures and the specific variances of the bar before.
    * If the forecast is a known characteristic, adding it to the risk model as a style is the alternative. The
      wrapper needs no new fit, works for a forecast that changes its recipe over time, and does not put two
      nearly equal columns in the regression.
    * ``factor_structure`` with ``mode="orthogonal"`` changes the factor covariance. Only the asset covariance it
      implies has a meaning; read factor volatilities from the model itself.
    """

    def __init__(
        self,
        model: Any,
        signals: Union[pd.DataFrame, pd.Series],
        scores: bool = True,
        mode: str = "orthogonal",
        half_life: float = 252.0,
        min_periods: int = 126,
        returns: Optional[pd.DataFrame] = None,
    ):
        _check_model(model)
        if mode not in {"orthogonal", "alpha"}:
            raise ValueError("mode must be 'orthogonal' or 'alpha'.")
        if not np.isfinite(float(half_life)) or float(half_life) <= 0.0:
            raise ValueError("half_life must be a positive number of bars.")
        if int(min_periods) < 2:
            raise ValueError("min_periods must be at least 2.")
        self.model = model
        self.scores = bool(scores)
        self.mode = mode
        self.half_life = float(half_life)
        self.min_periods = int(min_periods)
        self._signals = _check_signals(signals)
        own = _returns_of(model, returns)
        if not self._signals.columns.isin(pd.Index(getattr(model, "assets_", own.columns))).any():
            raise ValueError("No asset of signals is in the risk model: use the model's asset labels as columns.")
        z, share = _standardized_returns(model, [self._signals], own, self.scores)
        self.standardized_returns_ = z.iloc[:, 0].rename("standardized_return")
        self.unspanned_share_ = share.iloc[:, 0].rename("unspanned_share")
        self.extra_variance_ = self._forecast(self.standardized_returns_)
        n_obs = int(self.standardized_returns_.notna().sum())
        if n_obs < self.min_periods:
            warn(
                f"AlphaAlignedRiskModel changes nothing: the signals and the model share {n_obs} bars and min_periods is {self.min_periods}.",
                RuntimeWarning,
                stacklevel=2,
            )

    def _forecast(self, z: pd.Series) -> pd.Series:
        decay = 0.5 ** (1.0 / self.half_life)
        total = weight = 0.0
        count = 0
        out = np.zeros(len(z))
        for i, value in enumerate(z.to_numpy()):
            if np.isfinite(value):
                total = decay * total + min(max(value, -_CLIP), _CLIP) ** 2
                weight = decay * weight + 1.0
                count += 1
            if count >= self.min_periods:
                out[i] = max(0.0, total / weight - 1.0)
        return pd.Series(out, index=z.index, name="extra_variance")

    # -------------------------------------------------------------------------- the model's own parts
    @property
    def ann_factor(self) -> Any:
        return self.model.ann_factor

    @property
    def dates_(self) -> pd.Index:
        return self.model.dates_

    @property
    def assets_(self) -> pd.Index:
        return self.model.assets_

    def first_date(self) -> Any:
        """First date with a forecast: the model's."""
        return self.model.first_date()

    def exposures(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        """Exposures as of ``date``, with the column ``"alpha_alignment"`` when ``mode="alpha"``."""
        return self.factor_structure(date, assets, on_missing)[0]

    def score_volatility(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        """
        Volatility per bar (``"total"``, ``"specific"``) by which an optimizer multiplies a score: the wrapped model's.

        The extra variance is a statement about a combination of many stocks. It says nothing about how volatile a single
        stock is, so it must not make the expected returns of ``ic * volatility * score`` larger.
        """
        B, F, dvar = self.model.factor_structure(date, assets, on_missing)
        return pd.DataFrame(_score_scale(self.model, date, B, F, dvar), index=B.index, columns=["total", "specific"])

    # ------------------------------------------------------------------------------- the forecasts
    def _signal_row(self, date: Any, assets: pd.Index) -> Optional[np.ndarray]:
        index = self._signals.index
        key = pd.Timestamp(date) if isinstance(index, pd.DatetimeIndex) else date
        pos = int(index.searchsorted(key, side="right")) - 1
        if pos < 0:
            return None
        return _clean(self._signals.iloc[pos].reindex(assets).to_numpy(dtype=float))

    def factor_structure(
        self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """
        ``(B, F, d)`` as of ``date`` with ``B F B' + diag(d)`` the covariance that includes the extra variance.

        The unspanned part is measured among ``assets``, the ones the optimizer can hold.
        """
        B, F, dvar = self.model.factor_structure(date, assets, on_missing)
        dates = self.extra_variance_.index
        key = pd.Timestamp(date) if isinstance(dates, pd.DatetimeIndex) else date
        kappa = float(self.extra_variance_.iloc[int(dates.searchsorted(key, side="right")) - 1])
        b, f, d = B.to_numpy(dtype=float), F.to_numpy(dtype=float), dvar.to_numpy(dtype=float)
        if self.mode == "alpha":
            y = np.zeros(len(B))
            row = self._signal_row(date, B.index)
            if row is not None and len(B):
                scale = _score_scale(self.model, date, B, F, dvar)[:, 0] if self.scores else 1.0
                y = _unspanned((row * scale)[:, None], b, d)[0][:, 0] * np.sqrt(d)
            name, k = ALIGNMENT_FACTOR, 2
            while name in B.columns:                             # a wrapper around a wrapper
                name, k = f"{ALIGNMENT_FACTOR}_{k}", k + 1
            B = B.assign(**{name: y})
            wide = np.zeros((f.shape[0] + 1, f.shape[0] + 1))
            wide[:-1, :-1] = f
            wide[-1, -1] = kappa
            return B, pd.DataFrame(wide, index=B.columns, columns=B.columns), dvar
        if kappa <= 0.0 or len(B) == 0:
            return B, F, dvar
        # Cov + kappa (D - B M^+ B') with M = B' D^-1 B. In the coordinates of M^1/2 the factor covariance loses
        # kappa in every direction; where the model gives a direction less than that, it stops at zero.
        evals, evecs = np.linalg.eigh((b / d[:, None]).T @ b)
        live = evals > 1e-10 * max(float(evals[-1]), 1e-300)
        root = evecs[:, live] * np.sqrt(evals[live])          # M^1/2 on its range, as K x r
        inv = evecs[:, live] / np.sqrt(evals[live])           # M^+1/2
        inner = root.T @ f @ root
        w, v = np.linalg.eigh(0.5 * (inner + inner.T))
        left = inv @ (v * np.maximum(w - kappa, 0.0)) @ v.T @ inv.T
        return B, pd.DataFrame(0.5 * (left + left.T), index=F.index, columns=F.columns), dvar * (1.0 + kappa)

    def covariance(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        """Asset covariance per bar, with the extra variance, as of ``date``."""
        B, F, dvar = self.factor_structure(date, assets, on_missing)
        b = B.to_numpy(dtype=float)
        cov = b @ F.to_numpy(dtype=float) @ b.T
        cov[np.diag_indices_from(cov)] += dvar.to_numpy(dtype=float)
        return pd.DataFrame(cov, index=B.index, columns=B.index)
