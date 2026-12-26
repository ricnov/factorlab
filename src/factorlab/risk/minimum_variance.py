"""
Minimum-variance test portfolios for covariance estimators in FactorLab:
    src/factorlab/risk/minimum_variance.py

The usual horse race between covariance estimators is the unconstrained global minimum-variance
portfolio. It rewards an estimator for the long-short leverage it makes possible, which most
portfolios never use: once the portfolio is long-only, weight-capped and penalised for trading costs,
much of the difference between static estimators disappears, while estimators that follow changes in
volatility and correlation still help (Dom, Howard, Jansen & Lohre 2025). This module runs that test:

  - `minimum_variance_weights`: the three test portfolios for one covariance matrix,
        "unc"  unconstrained:  min w'Sw                      s.t. sum(w) = 1
        "lo"   long-only:      min w'Sw                      s.t. sum(w) = 1, w >= 0
        "con"  constrained:    min w'Sw + k * c'|w - w_prev|  s.t. sum(w) = 1, 0 <= w <= cap
  - `minimum_variance_test`: walks any number of risk models forward on the same dates and assets,
    holds each portfolio between rebalances with drifting weights, charges trading costs, and reports
    realised volatility, turnover, costs and concentration per model and portfolio.
  - `variance_difference_test`: is the realised variance of one portfolio really lower than another's?
    The studentized block bootstrap of Ledoit & Wolf (2011), which holds its size with fat tails and
    volatility clustering, with a Holm correction across models (`holm_adjust`).

A risk model is any object with `covariance(date, assets, on_missing="drop")` (`FactorRiskModel`,
`RollingCovariance`, the estimators of `factorlab.risk.dynamic`) or a callable `(date, assets)`.

References
----------
- Dom, M. S., Howard, C., Jansen, M., & Lohre, H. (2025). Beyond GMV: The Relevance of Covariance
  Matrix Estimation for Risk-Based Portfolio Construction. Quantitative Finance 25(3), 403-419.
- Ledoit, O., & Wolf, M. (2011). Robust Performance Hypothesis Testing with the Variance. Wilmott
  Magazine 55, 86-89.
- Politis, D. N., & White, H. (2004). Automatic Block-Length Selection for the Dependent Bootstrap.
  Econometric Reviews 23(1), 53-70. (Tried for the block length and not used; see
  `variance_difference_test`.)
- Jagannathan, R., & Ma, T. (2003). Risk Reduction in Large Portfolios: Why Imposing the Wrong
  Constraints Helps. Journal of Finance 58(4).
- Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of
  Statistics 6(2).
"""

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import norm

try:
    import cvxpy as cp
except ImportError:  # pragma: no cover - cvxpy is a core dependency
    cp = None

__all__ = [
    "minimum_variance_weights",
    "minimum_variance_test",
    "variance_difference_test",
    "holm_adjust",
]

_KINDS = ("unc", "lo", "con")


# ---------------------------------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------------------------------
def _clean_covariance(cov: pd.DataFrame) -> Tuple[np.ndarray, pd.Index]:
    if not isinstance(cov, pd.DataFrame) or cov.shape[0] != cov.shape[1] or cov.shape[0] < 2:
        raise ValueError("cov must be a square DataFrame with at least two assets.")
    s = cov.to_numpy(dtype=float)
    if not np.isfinite(s).all():
        raise ValueError("cov contains missing or infinite values.")
    s = 0.5 * (s + s.T)
    if np.any(np.diag(s) <= 0.0):
        raise ValueError("cov needs positive variances.")
    return s, cov.index


def _psd_root(s: np.ndarray) -> np.ndarray:
    """Matrix R with R'R = S after flooring eigenvalues at a small positive number (rows = directions)."""
    vals, vecs = np.linalg.eigh(s)
    floor = max(float(vals.max()), 0.0) * 1e-10
    vals = np.maximum(vals, floor)
    return (vecs * np.sqrt(vals)).T


def minimum_variance_weights(
    cov: pd.DataFrame,
    kind: str = "con",
    max_weight: Optional[float] = None,
    prev_weights: Optional[pd.Series] = None,
    costs: Union[float, pd.Series, None] = None,
    cost_aversion: float = 0.0,
    solver: Optional[str] = None,
) -> pd.Series:
    """
    Minimum-variance weights for one covariance matrix.

    Parameters
    ----------
    cov : covariance matrix (assets x assets).
    kind : {"unc", "lo", "con"}; see the module docstring.
    max_weight : weight cap of the "con" portfolio. Default max(1%, 5 / N): the 1% of Dom et al. for
        500 names or more (at least 100 positions), and the same one-fifth of the universe for smaller
        ones (10% for 50 names).
    prev_weights : weights held before the trade (missing assets count as zero). Only "con" uses them.
    costs : one-way trading cost per unit of weight traded (0.001 = 10 basis points), a number or a
        Series by asset. Only "con" uses them.
    cost_aversion : k in the objective, in units of `cov` per unit of cost. With k = 0, or without
        costs or previous weights, "con" is the capped long-only minimum-variance portfolio.

    Returns
    -------
    pd.Series of weights summing to one, indexed like `cov`.
    """
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS}.")
    s, assets = _clean_covariance(cov)
    n = len(assets)

    if kind == "unc":
        ones = np.ones(n)
        try:
            x = np.linalg.solve(s, ones)
        except np.linalg.LinAlgError:
            x = np.linalg.pinv(s) @ ones
        total = float(x.sum())
        if not np.isfinite(total) or abs(total) < 1e-300:
            raise ValueError("The covariance matrix is singular: the unconstrained minimum-variance portfolio is undefined.")
        return pd.Series(x / total, index=assets, name="unc")

    if cp is None:  # pragma: no cover
        raise ImportError("cvxpy is required for the long-only and constrained portfolios.")
    scale = float(np.mean(np.diag(s)))
    root = _psd_root(s / scale)
    w = cp.Variable(n)
    objective = cp.sum_squares(root @ w)
    constraints = [cp.sum(w) == 1.0, w >= 0.0]
    if kind == "con":
        cap = max(0.01, 5.0 / n) if max_weight is None else float(max_weight)
        if not cap > 0.0:
            raise ValueError("max_weight must be positive.")
        if cap * n < 1.0:
            raise ValueError(f"max_weight={cap} cannot be fully invested in {n} assets.")
        cap = min(cap, 1.0)
        constraints.append(w <= cap)
        if cost_aversion > 0.0 and costs is not None and prev_weights is not None:
            c = costs.reindex(assets).to_numpy(dtype=float) if isinstance(costs, pd.Series) else np.full(n, float(costs))
            c = np.where(np.isfinite(c), c, np.nanmax(c) if np.isfinite(c).any() else 0.0)
            if np.any(c < 0.0):
                raise ValueError("costs must be non-negative.")
            w0 = prev_weights.reindex(assets).fillna(0.0).to_numpy(dtype=float)
            objective = objective + (float(cost_aversion) / scale) * cp.sum(cp.multiply(c, cp.abs(w - w0)))
    problem = cp.Problem(cp.Minimize(objective), constraints)
    value = None
    for name in dict.fromkeys([solver, "CLARABEL", "OSQP", "SCS"]):
        if name is None:
            continue
        try:
            problem.solve(solver=name)
        except Exception:  # solver missing or numerical failure: try the next one
            continue
        if w.value is not None and problem.status in ("optimal", "optimal_inaccurate"):
            value = np.asarray(w.value, dtype=float)
            break
    if value is None:
        raise RuntimeError(f"No solver found the '{kind}' minimum-variance portfolio (status {problem.status}).")
    value = np.where(np.abs(value) < 1e-7, 0.0, np.maximum(value, 0.0))
    return pd.Series(value / value.sum(), index=assets, name=kind)


# ---------------------------------------------------------------------------------------------------
# Variance difference test
# ---------------------------------------------------------------------------------------------------
def _bartlett_long_run(y: np.ndarray, n_lags: int) -> np.ndarray:
    """Bartlett-kernel long-run covariance of the columns of a centred array."""
    t_obs = y.shape[0]
    psi = (y.T @ y) / t_obs
    for j in range(1, n_lags + 1):
        gamma_j = (y[j:].T @ y[:-j]) / t_obs
        psi += (1.0 - j / (n_lags + 1.0)) * (gamma_j + gamma_j.T)
    return psi


def variance_difference_test(
    returns_a: Union[pd.Series, np.ndarray],
    returns_b: Union[pd.Series, np.ndarray],
    lags: Optional[int] = None,
    method: str = "bootstrap",
    block_length: Optional[int] = None,
    n_boot: int = 999,
    random_state: int = 0,
) -> Dict[str, Any]:
    """
    Tests H0: the two return series have the same variance (Ledoit & Wolf 2011), allowing for fat
    tails, serial correlation, volatility clustering and correlation between the two series.

    The statistic is the difference of log variances, with a standard error from the delta method on
    the long-run covariance of the first and second moments. What matters is how its p-value is found,
    because squared returns stay correlated for months when volatility clusters:

    - ``method="bootstrap"`` (default): the studentized circular block bootstrap of the paper. Blocks of
      `block_length` bars are drawn with replacement, the statistic is recomputed and studentized with
      the block standard error, and the p-value is the share of draws at least as extreme. The default
      block is long, ``ceil(3 * sqrt(T))`` bars (117 for 1,500, 158 for 2,750) with at least 8 blocks,
      because the choice was made by measured size: a block chosen from the correlogram (Politis &
      White 2004) picked a length of 1 for the portfolio pairs below and rejected as often as the
      plain test.
    - ``method="hac"``: normal p-value with a Bartlett kernel of `lags` lags (default
      ``floor(4 * (T / 100) ** (2 / 9))``, 7 for 1,500). Fast, and right when the two series share their
      volatility dynamics, but it rejects a true null too often when they do not.

    Measured share of rejections at the 5% level under the null (T = 1,500, 500 simulated pairs each;
    GARCH(1,1) market factor with persistence 0.98, the two series being portfolios with different
    market betas and equal total variance): independent fat-tailed returns 4% (bootstrap) against 7%
    (hac); betas 0.60 and 0.65: 3% against 6%; betas 0.60 and 0.80: 6% against 17%; two independent
    GARCH series: 8% against 49%. The price is power: against a variance 10% higher the bootstrap
    rejects in 40% of the cases where the plain test rejects in 51% (equal betas).

    Parameters
    ----------
    returns_a, returns_b : the two return series; aligned on their index when both are Series.
    lags : Bartlett lags, for ``method="hac"`` only.
    method : {"bootstrap", "hac"}.
    block_length : bars per block, for ``method="bootstrap"``.
    n_boot : bootstrap draws. The smallest p-value is ``1 / (n_boot + 1)``.
    random_state : seed of the draws.

    Returns
    -------
    dict with `vol_a`, `vol_b` (per period), `log_variance_ratio` (log var_a - log var_b, negative when
    a is less volatile), `std_error`, `z_stat`, `p_value` (two-sided), `n_obs`, `method` and
    `block_length` (bootstrap) or `lags` (hac). With the bootstrap, `std_error` and `z_stat` use a
    Bartlett kernel of ``block_length - 1`` lags, and the p-value comes from the draws, not from the
    normal distribution.
    """
    if method not in {"bootstrap", "hac"}:
        raise ValueError("method must be 'bootstrap' or 'hac'.")
    if method == "bootstrap" and lags is not None:
        raise ValueError("lags belongs to method='hac'; the bootstrap takes block_length.")
    if method == "hac" and block_length is not None:
        raise ValueError("block_length belongs to method='bootstrap'; method='hac' takes lags.")
    pair = pd.concat([pd.Series(returns_a).rename("a"), pd.Series(returns_b).rename("b")], axis=1)
    pair = pair.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    t_obs = len(pair)
    if t_obs < 20:
        raise ValueError(f"Need at least 20 aligned observations, got {t_obs}.")
    a, b = pair["a"].to_numpy(), pair["b"].to_numpy()
    mu_a, mu_b = float(a.mean()), float(b.mean())
    g_a, g_b = float(np.mean(a * a)), float(np.mean(b * b))
    var_a, var_b = g_a - mu_a ** 2, g_b - mu_b ** 2
    if var_a <= 1e-24 or var_b <= 1e-24:
        raise ValueError("Both return series need a positive variance.")
    diff = float(np.log(var_a) - np.log(var_b))
    grad = np.array([-2.0 * mu_a / var_a, 2.0 * mu_b / var_b, 1.0 / var_a, -1.0 / var_b])
    y = np.column_stack([a - mu_a, b - mu_b, a * a - g_a, b * b - g_b])

    if method == "hac":
        n_lags = int(lags) if lags is not None else int(np.floor(4.0 * (t_obs / 100.0) ** (2.0 / 9.0)))
        if n_lags < 0:
            raise ValueError("lags must be non-negative.")
        block = 0
    else:
        if int(n_boot) < 99:
            raise ValueError("n_boot must be at least 99.")
        block = int(block_length) if block_length is not None else min(int(np.ceil(3.0 * np.sqrt(t_obs))), max(1, t_obs // 8))
        if block < 1 or block > t_obs // 2:
            raise ValueError(f"block_length must be between 1 and {t_obs // 2} (half the sample), got {block}.")
        n_lags = block - 1
    n_lags = max(0, min(n_lags, t_obs - 2))
    psi = _bartlett_long_run(y, n_lags) * t_obs / (t_obs - 4.0)
    se = float(np.sqrt(max(float(grad @ psi @ grad), 0.0) / t_obs))
    out: Dict[str, Any] = {
        "vol_a": float(np.sqrt(var_a * t_obs / (t_obs - 1.0))),
        "vol_b": float(np.sqrt(var_b * t_obs / (t_obs - 1.0))),
        "log_variance_ratio": diff,
        "std_error": se,
        "n_obs": int(t_obs),
        "method": method,
    }
    out["lags" if method == "hac" else "block_length"] = int(n_lags if method == "hac" else block)
    if se <= 1e-12 * (1.0 + abs(diff)):
        z, p_val = 0.0, 1.0  # identical or proportional series
        if abs(diff) > 1e-10:
            z, p_val = float(np.sign(diff) * np.inf), 0.0
        out.update(z_stat=float(z), p_value=p_val)
        return out
    z = diff / se
    if method == "hac":
        out.update(z_stat=float(z), p_value=float(2.0 * norm.sf(abs(z))))
        return out

    # Studentized circular block bootstrap: block sums of (a, b, a^2, b^2) from one cumulative sum
    raw = np.column_stack([a, b, a * a, b * b])
    cum = np.vstack([np.zeros(4), np.cumsum(np.vstack([raw, raw[:block]]), axis=0)])
    n_blocks = int(np.ceil(t_obs / block))
    n_used = n_blocks * block
    rng = np.random.default_rng(random_state)
    starts = rng.integers(0, t_obs, size=(int(n_boot), n_blocks))
    sums = cum[starts + block] - cum[starts]                        # draws x blocks x 4
    mean = sums.sum(axis=1) / n_used
    m_a, m_b, s_a, s_b = mean.T
    v_a, v_b = s_a - m_a ** 2, s_b - m_b ** 2
    ok = (v_a > 0.0) & (v_b > 0.0)
    v_a, v_b = np.where(ok, v_a, 1.0), np.where(ok, v_b, 1.0)
    d_star = np.log(v_a) - np.log(v_b)
    g_star = np.column_stack([-2.0 * m_a / v_a, 2.0 * m_b / v_b, 1.0 / v_a, -1.0 / v_b])
    zeta = (sums - block * mean[:, None, :]) / np.sqrt(block)       # centred block sums
    proj = np.einsum("dbk,dk->db", zeta, g_star)
    se_star = np.sqrt((proj ** 2).mean(axis=1) / n_used)
    ok &= se_star > 0.0
    if not ok.any():
        out.update(z_stat=float(z), p_value=np.nan)
        return out
    extreme = np.abs(d_star[ok] - diff) / se_star[ok] >= abs(z)
    out.update(z_stat=float(z), p_value=float((extreme.sum() + 1.0) / (ok.sum() + 1.0)))
    return out


def holm_adjust(p_values: Union[pd.Series, Sequence[float]]) -> pd.Series:
    """Holm (1979) step-down adjusted p-values (family-wise error control under any dependence). NaN stays NaN."""
    series = pd.Series(p_values, dtype=float)
    valid = series.dropna()
    m = len(valid)
    out = pd.Series(np.nan, index=series.index, name="p_holm")
    if m == 0:
        return out
    order = np.argsort(valid.to_numpy(), kind="mergesort")
    adj = np.minimum(np.maximum.accumulate((m - np.arange(m)) * valid.to_numpy()[order]), 1.0)
    res = np.empty(m)
    res[order] = adj
    out.loc[valid.index] = res
    return out


# ---------------------------------------------------------------------------------------------------
# Walk-forward test
# ---------------------------------------------------------------------------------------------------
def _covariance_of(model: Any, date: Any, assets: Sequence[Any]) -> Optional[pd.DataFrame]:
    try:
        if hasattr(model, "covariance"):
            cov = model.covariance(date, assets, on_missing="drop")
        else:
            cov = model(date, assets)
    except (ValueError, KeyError):
        return None
    if cov is None or cov.shape[0] == 0:
        return None
    return cov


def _costs_on(costs: Union[float, pd.Series, pd.DataFrame], date: Any, assets: pd.Index) -> pd.Series:
    if isinstance(costs, pd.DataFrame):
        pos = int(costs.index.searchsorted(pd.Timestamp(date), side="right")) - 1
        row = costs.iloc[pos] if pos >= 0 else pd.Series(np.nan, index=costs.columns)
        c = row.reindex(assets).astype(float)
    elif isinstance(costs, pd.Series):
        c = costs.reindex(assets).astype(float)
    else:
        return pd.Series(float(costs), index=assets)
    fill = float(c.max()) if c.notna().any() else 0.0
    return c.fillna(fill)  # an asset without a cost estimate is charged the highest one


def minimum_variance_test(
    models: Mapping[str, Any],
    returns: pd.DataFrame,
    start: Any = None,
    end: Any = None,
    step: int = 21,
    portfolios: Sequence[str] = _KINDS,
    max_weight: Optional[float] = None,
    costs: Union[float, pd.Series, pd.DataFrame] = 0.0005,
    cost_aversion: float = 1e-3,
    universe: Optional[pd.DataFrame] = None,
    min_assets: int = 20,
    ann_factor: float = 252,
    benchmark: Optional[str] = None,
    comparisons: Optional[Sequence[Tuple[str, str]]] = None,
    lags: Optional[int] = None,
    solver: Optional[str] = None,
    test_method: str = "bootstrap",
    block_length: Optional[int] = None,
    n_boot: int = 999,
    random_state: int = 0,
) -> Dict[str, Any]:
    """
    Walk-forward minimum-variance test of several covariance estimators.

    On every rebalance date (every `step` bars from `start`) each model forecasts the covariance of the
    assets that all models cover, the test portfolios are built from it with information up to and
    including that date, and they are held from the next bar until the next rebalance with drifting
    weights. An asset needs a return on the rebalance date to be bought. A missing return during a
    holding period counts as zero (the position sits in cash until the next rebalance).

    Parameters
    ----------
    models : name -> risk model (see the module docstring). All models are scored on the same assets.
    returns : wide simple returns (dates x assets).
    start, end : first and last rebalance date considered. Default: the whole index.
    step : bars between rebalances (21 = monthly on daily data).
    portfolios : which of "unc", "lo", "con" to build.
    max_weight : cap of the "con" portfolio; see `minimum_variance_weights`.
    costs : one-way cost per unit of weight traded: a number, a Series by asset, or a DataFrame
        (dates x assets, the last row at or before the rebalance date is used). Charged to every
        portfolio's net return on the first bar after the trade; only "con" sees it when optimising.
        The first purchase of each portfolio is free and is not counted as turnover.
    cost_aversion : k of the "con" objective, in units of the models' covariances (per bar) per unit of
        cost. Dom et al. pick 1e-3 from the grid 1e-2 ... 1e-6 on daily data (their paper does not
        state the units of the covariance); 0 switches the penalty off. Worth a grid of your own.
    universe : optional boolean DataFrame (dates x assets); an asset is eligible on a rebalance date if
        the last row at or before it is True.
    min_assets : rebalance dates with fewer common assets are skipped.
    benchmark : model the others are tested against. Default: the first one.
    comparisons : optional list of (model, reference) pairs to test instead of "every model against
        the benchmark", for example [("lw", "sample"), ("ewma", "sample"), ("dcc", "ewma")] as in the
        paper, where each estimator is tested against the simpler one it extends.
    lags : Bartlett lags of the variance test, with ``test_method="hac"`` only.
    test_method, block_length, n_boot, random_state : how the p-values are found; see
        `variance_difference_test`. The default is the studentized block bootstrap, which keeps its
        size when volatility clusters. Every comparison uses the same seed.

    Returns
    -------
    dict with
      `summary`: DataFrame indexed by (portfolio, model): `volatility` and `volatility_net`
          (annualized, of gross and net returns), `turnover` (average one-way per rebalance: half the sum of absolute weight changes), `cost`
          (annualized drag), `n_positions` (weights above 0.01%), `effective_n` (1 / sum of squared
          weights), `gross_exposure`, `max_weight`, `mean_return_net` (annualized).
      `tests`: DataFrame indexed by (portfolio, model, reference), one row per comparison:
          `log_variance_ratio` against the reference (negative = less volatile), `z_stat`, `p_value`,
          `p_holm` (Holm-adjusted across the comparisons of the portfolio).
      `spread`: Series by portfolio, highest minus lowest annualized volatility across models.
      `returns`, `gross_returns`: DataFrames of per-bar returns, columns (portfolio, model).
      `weights`: {(portfolio, model): DataFrame of target weights by rebalance date}.
      `n_rebalances`, `benchmark`.
    """
    if not isinstance(models, Mapping) or len(models) < 1:
        raise ValueError("models must be a non-empty mapping of name -> risk model.")
    if not isinstance(returns, pd.DataFrame) or isinstance(returns.index, pd.MultiIndex):
        raise TypeError("returns must be a wide DataFrame (dates x assets).")
    kinds = list(dict.fromkeys(portfolios))
    if not kinds or any(k not in _KINDS for k in kinds):
        raise ValueError(f"portfolios must be chosen from {_KINDS}.")
    if int(step) < 1:
        raise ValueError("step must be >= 1.")
    names = list(models)
    bench = names[0] if benchmark is None else benchmark
    if bench not in models:
        raise ValueError(f"benchmark '{bench}' is not one of the models.")
    pairs = [(m, bench) for m in names if m != bench] if comparisons is None else [tuple(c) for c in comparisons]
    for pair in pairs:
        if len(pair) != 2 or pair[0] not in models or pair[1] not in models or pair[0] == pair[1]:
            raise ValueError(f"comparisons must be pairs of two different model names, got {pair}.")

    rets = returns.sort_index().astype(float).replace([np.inf, -np.inf], np.nan)
    dates = rets.index
    lo = 0 if start is None else int(dates.searchsorted(pd.Timestamp(start), side="left"))
    hi = len(dates) - 1 if end is None else int(dates.searchsorted(pd.Timestamp(end), side="right")) - 1
    rebalance_pos = list(range(lo, min(hi, len(dates) - 2) + 1, int(step)))
    if not rebalance_pos:
        raise ValueError("No rebalance date between start and end leaves a bar to hold the portfolio.")
    uni = None if universe is None else universe.sort_index()
    if isinstance(costs, pd.DataFrame):
        costs = costs.sort_index()

    keys = [(k, m) for k in kinds for m in names]
    held: Dict[Tuple[str, str], pd.Series] = {key: pd.Series(dtype=float) for key in keys}
    gross: Dict[Tuple[str, str], List[pd.Series]] = {key: [] for key in keys}
    net: Dict[Tuple[str, str], List[pd.Series]] = {key: [] for key in keys}
    targets: Dict[Tuple[str, str], Dict[Any, pd.Series]] = {key: {} for key in keys}
    stats: Dict[Tuple[str, str], List[Dict[str, float]]] = {key: [] for key in keys}
    n_done = 0

    for i, pos in enumerate(rebalance_pos):
        date = dates[pos]
        nxt = rebalance_pos[i + 1] if i + 1 < len(rebalance_pos) else min(pos + int(step), len(dates) - 1)
        window = rets.iloc[pos + 1: nxt + 1]
        if window.empty:
            continue
        eligible = rets.columns[rets.iloc[pos].notna().to_numpy()]  # no return on the date: not tradable
        if uni is not None:
            u_pos = int(uni.index.searchsorted(date, side="right")) - 1
            if u_pos < 0:
                continue
            row = uni.iloc[u_pos]
            eligible = eligible.intersection(row.index[row.fillna(False).astype(bool).to_numpy()])
        covs: Dict[str, pd.DataFrame] = {}
        common = pd.Index(eligible)
        for m in names:
            cov = _covariance_of(models[m], date, list(common)) if len(common) else None
            if cov is None:
                common = common[:0]
                break
            covs[m] = cov
            common = common.intersection(cov.index)
        if len(common) < max(int(min_assets), 2):
            continue
        common = pd.Index([a for a in rets.columns if a in set(common)])
        cost_row = _costs_on(costs, date, rets.columns)
        hold = window.reindex(columns=common).fillna(0.0)
        growth = (1.0 + hold).cumprod()

        for m in names:
            cov = covs[m].reindex(index=common, columns=common)
            for k in kinds:
                key = (k, m)
                prev = held[key]
                target = minimum_variance_weights(
                    cov, kind=k, max_weight=max_weight, prev_weights=prev if len(prev) else None,
                    costs=cost_row.reindex(common), cost_aversion=cost_aversion, solver=solver,
                )
                union = target.index.union(prev.index)
                trade = (target.reindex(union).fillna(0.0) - prev.reindex(union).fillna(0.0)).abs()
                # the first purchase of the portfolio is not counted as turnover
                first = len(prev) == 0
                turnover = 0.0 if first else 0.5 * float(trade.sum())      # one-way: buys equal sells when fully invested
                cost_paid = 0.0 if first else float((trade * cost_row.reindex(union).fillna(float(cost_row.max()))).sum())
                # buy and hold between rebalances: position values drift with the assets' growth
                values = growth.mul(target, axis=1)
                total = values.sum(axis=1)
                prev_total = total.shift(1).fillna(1.0)
                port = total / prev_total - 1.0
                port_net = port.copy()
                port_net.iloc[0] -= cost_paid
                gross[key].append(port)
                net[key].append(port_net)
                held[key] = values.iloc[-1] / float(total.iloc[-1])
                targets[key][date] = target
                stats[key].append(
                    {
                        "turnover": turnover,
                        "cost": cost_paid,
                        "n_positions": float((target.abs() > 1e-4).sum()),
                        "effective_n": float(1.0 / np.sum(target.to_numpy() ** 2)),
                        "gross_exposure": float(target.abs().sum()),
                        "max_weight": float(target.max()),
                        "first": float(first),
                    }
                )
        n_done += 1

    if n_done == 0:
        raise ValueError("No rebalance date had enough assets covered by every model.")

    columns = pd.MultiIndex.from_tuples(keys, names=["portfolio", "model"])
    gross_df = pd.concat([pd.concat(gross[key]) for key in keys], axis=1, keys=columns)
    net_df = pd.concat([pd.concat(net[key]) for key in keys], axis=1, keys=columns)
    gross_df.columns, net_df.columns = columns, columns
    ann = float(ann_factor)
    years = len(net_df) / ann
    rows = {}
    for key in keys:
        st = pd.DataFrame(stats[key])
        traded = st[st["first"] == 0.0]
        rows[key] = {
            "volatility": float(gross_df[key].std(ddof=1) * np.sqrt(ann)),
            "volatility_net": float(net_df[key].std(ddof=1) * np.sqrt(ann)),
            "turnover": float(traded["turnover"].mean()) if len(traded) else 0.0,
            "cost": float(st["cost"].sum() / years) if years > 0 else np.nan,
            "n_positions": float(st["n_positions"].mean()),
            "effective_n": float(st["effective_n"].mean()),
            "gross_exposure": float(st["gross_exposure"].mean()),
            "max_weight": float(st["max_weight"].mean()),
            "mean_return_net": float(net_df[key].mean() * ann),
        }
    summary = pd.DataFrame.from_dict(rows, orient="index")
    summary.index = pd.MultiIndex.from_tuples(summary.index, names=["portfolio", "model"])

    test_rows: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    for k in kinds:
        p_raw = {}
        for m, ref in pairs:
            res = variance_difference_test(
                gross_df[(k, m)], gross_df[(k, ref)], lags=lags, method=test_method,
                block_length=block_length, n_boot=n_boot, random_state=random_state,
            )
            test_rows[(k, m, ref)] = {"log_variance_ratio": res["log_variance_ratio"], "z_stat": res["z_stat"], "p_value": res["p_value"]}
            p_raw[(m, ref)] = res["p_value"]
        if p_raw:
            adj = holm_adjust(pd.Series(list(p_raw.values()), index=range(len(p_raw))))
            for (m, ref), p in zip(p_raw, adj.to_numpy()):
                test_rows[(k, m, ref)]["p_holm"] = float(p)
    tests = pd.DataFrame.from_dict(test_rows, orient="index") if test_rows else pd.DataFrame(
        columns=["log_variance_ratio", "z_stat", "p_value", "p_holm"]
    )
    if len(tests):
        tests.index = pd.MultiIndex.from_tuples(tests.index, names=["portfolio", "model", "reference"])
    vol = summary["volatility"].unstack("model")
    spread = (vol.max(axis=1) - vol.min(axis=1)).reindex(kinds).rename("volatility_spread")

    return {
        "summary": summary,
        "tests": tests,
        "spread": spread,
        "returns": net_df,
        "gross_returns": gross_df,
        "weights": {key: pd.DataFrame(targets[key]).T.fillna(0.0) for key in keys},
        "n_rebalances": int(n_done),
        "benchmark": bench,
    }
