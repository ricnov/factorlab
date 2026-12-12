"""
A simulated equity market with a known factor structure.

Real returns never reveal the true covariance matrix, so a risk model cannot be
checked against it. :func:`simulate_factor_panel` builds a ``(date, ticker)``
panel whose returns follow

    r_t = B_{t-1} f_t + e_t

with exposures, factor covariance and specific volatilities that are returned
next to the panel. It is used by the tests and examples of
:class:`~factorlab.risk.factor_model.FactorRiskModel` and is useful for trying
any covariance estimator or optimizer where the right answer is known.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

__all__ = ["simulate_factor_panel"]


def simulate_factor_panel(
    n_dates: int = 750,
    n_assets: int = 200,
    n_industries: int = 6,
    n_styles: int = 3,
    seed: int = 0,
    market_vol: float = 0.010,
    industry_vol: float = 0.005,
    style_vol: float = 0.003,
    specific_vol: float = 0.020,
    style_persistence: float = 0.995,
    regime: Optional[Tuple[int, int, float]] = None,
    t_dof: Optional[float] = None,
    ic: float = 0.0,
    late_assets: int = 0,
    delisted_assets: int = 0,
    start: str = "2015-01-02",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Simulate daily returns of ``n_assets`` stocks driven by a market factor, industries and styles.

    Parameters
    ----------
    n_dates, n_assets, n_industries, n_styles : int
        Size of the panel and of the factor structure.
    seed : int
        Seed of the random generator.
    market_vol, industry_vol, style_vol : float
        Daily volatility of the market factor, of every industry factor and of
        every style factor. The market is correlated 0.3 with the first style;
        the second and third styles are correlated -0.4.
    specific_vol : float
        Typical daily specific volatility. Each stock gets its own level,
        higher for small capitalizations.
    style_persistence : float
        Daily autocorrelation of the style characteristics.
    regime : (start, length, multiple), optional
        Multiply all volatilities by ``multiple`` for ``length`` bars from bar
        ``start`` (a crisis).
    t_dof : float, optional
        Draw specific returns from a Student t with this many degrees of
        freedom (rescaled to unit variance) instead of a normal.
    ic : float
        Information coefficient of the ``signal`` column: its correlation with
        the next bar's standardized specific return. The expected specific
        return of the next bar is ``ic * specific_vol_i * signal``.
    late_assets, delisted_assets : int
        Number of stocks whose rows start late (listings) or stop early
        (delistings), to exercise short and ended histories.
    start : str
        First date; dates are business days.

    Returns
    -------
    panel : pd.DataFrame
        Indexed by ``(date, ticker)`` with ``ret``, ``close``, ``mkt_cap``,
        ``industry``, the raw characteristics ``style0``, ``style1``, ... and
        ``signal``.
    truth : dict
        ``factors`` (names: ``"market"``, the industries, the styles),
        ``factor_cov`` (covariance the factor returns are drawn from, before
        the industry constraint and the regime multiple), ``factor_returns``,
        ``specific_vol`` (per asset, calm regime), ``specific_returns``,
        ``vol_scale`` (per date), ``exposures`` (array dates x assets x
        factors; row ``t`` drives the returns of ``t + 1``), ``industry`` and
        ``ic``.

    Notes
    -----
    Style exposures are the characteristics standardized in each cross-section
    with a capitalization-weighted mean of zero and unit standard deviation,
    and the capitalization-weighted industry factor returns sum to zero each
    day, the conventions of ``FactorRiskModel``. Capitalizations compound with
    the returns.
    """
    T, N, J, Ks = int(n_dates), int(n_assets), int(n_industries), int(n_styles)
    if T < 3 or N < 3:
        raise ValueError("n_dates and n_assets must be >= 3.")
    if J < 0 or Ks < 0 or (J and N < 2 * J):
        raise ValueError("n_industries must be >= 0 with at least two assets per industry; n_styles must be >= 0.")
    if not 0.0 <= float(ic) < 1.0:
        raise ValueError("ic must be in [0, 1).")
    if int(late_assets) + int(delisted_assets) > N // 2:
        raise ValueError("late_assets + delisted_assets must not exceed half of the assets.")
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=T, name="date")
    assets = [f"A{i:04d}" for i in range(N)]
    ind_names = [f"IND{j:02d}" for j in range(J)]
    style_names = [f"style{k}" for k in range(Ks)]
    names = ["market"] + ind_names + style_names
    K = len(names)

    ind = rng.permutation(np.arange(N) % J) if J else np.zeros(N, dtype=int)
    dummies = np.eye(J)[ind] if J else np.zeros((N, 0))
    cap0 = np.exp(rng.normal(9.0, 1.2, size=N))
    spec = float(specific_vol) * (cap0 / cap0.mean()) ** -0.15 * np.exp(rng.normal(0.0, 0.25, size=N))
    spec = np.clip(spec, 0.3 * float(specific_vol), 3.0 * float(specific_vol))

    vols = np.r_[float(market_vol), np.full(J, float(industry_vol)), np.full(Ks, float(style_vol))]
    corr = np.eye(K)
    if Ks >= 1:
        corr[0, 1 + J] = corr[1 + J, 0] = 0.3
    if Ks >= 3:
        corr[1 + J + 1, 1 + J + 2] = corr[1 + J + 2, 1 + J + 1] = -0.4
    factor_cov = np.outer(vols, vols) * corr
    scale = np.ones(T)
    if regime is not None:
        r_start, r_len, r_mult = int(regime[0]), int(regime[1]), float(regime[2])
        scale[max(r_start, 0): max(r_start, 0) + max(r_len, 0)] = r_mult
    f = (rng.normal(size=(T, K)) @ np.linalg.cholesky(factor_cov).T) * scale[:, None]

    if t_dof is not None:
        if not float(t_dof) > 2.0:
            raise ValueError("t_dof must be > 2.")
        z = rng.standard_t(float(t_dof), size=(T, N)) * np.sqrt((float(t_dof) - 2.0) / float(t_dof))
    else:
        z = rng.normal(size=(T, N))
    eps = z * spec[None, :] * scale[:, None]

    phi = float(style_persistence)
    raw = np.zeros((T, N, Ks))
    x = rng.normal(size=(N, Ks))
    for t in range(T):
        x = phi * x + np.sqrt(max(1.0 - phi ** 2, 0.0)) * rng.normal(size=(N, Ks))
        raw[t] = x

    ret = np.full((T, N), np.nan)
    cap = np.zeros((T, N))
    cap[0] = cap0
    B = np.zeros((T, N, K))
    for t in range(T):
        if t > 0:
            if J:
                share = dummies.T @ cap[t - 1]
                f[t, 1:1 + J] -= float(f[t, 1:1 + J] @ share) / float(share.sum())
            ret[t] = B[t - 1] @ f[t] + eps[t]
            cap[t] = cap[t - 1] * (1.0 + ret[t])
        B[t, :, 0] = 1.0
        B[t, :, 1:1 + J] = dummies
        if Ks:
            xs = raw[t]
            mean = (cap[t][:, None] * xs).sum(axis=0) / cap[t].sum()
            B[t, :, 1 + J:] = (xs - mean) / xs.std(axis=0)

    f[0], eps[0] = np.nan, np.nan   # the first bar has no return

    noise = rng.normal(size=(T, N))
    signal = noise.copy()
    signal[:-1] = float(ic) * z[1:] + np.sqrt(1.0 - float(ic) ** 2) * noise[:-1]
    close = 50.0 * np.cumprod(1.0 + np.where(np.isfinite(ret), ret, 0.0), axis=0)

    index = pd.MultiIndex.from_product([dates, assets], names=["date", "ticker"])
    columns: Dict[str, Any] = {
        "ret": ret.ravel(),
        "close": close.ravel(),
        "mkt_cap": cap.ravel(),
        "industry": np.tile(np.asarray(ind_names, dtype=object)[ind], T) if J else None,
    }
    for k, name in enumerate(style_names):
        # raw characteristics on an arbitrary scale: the model has to standardize them
        columns[name] = (5.0 + 2.0 * (k + 1) * raw[:, :, k]).ravel()
    columns["signal"] = signal.ravel()
    panel = pd.DataFrame({k: v for k, v in columns.items() if v is not None}, index=index)

    alive = np.ones((T, N), dtype=bool)
    n_late, n_gone = int(late_assets), int(delisted_assets)
    if n_late:
        first = rng.integers(T // 4, max(T // 4 + 1, 3 * T // 4), size=n_late)
        for a, t0 in zip(range(N - n_late, N), first):
            alive[:t0, a] = False
    if n_gone:
        last = rng.integers(T // 4, max(T // 4 + 1, 3 * T // 4), size=n_gone)
        for a, t1 in zip(range(N - n_late - n_gone, N - n_late), last):
            alive[t1:, a] = False
    if n_late or n_gone:
        panel = panel[alive.ravel()]

    truth = {
        "factors": names,
        "factor_cov": pd.DataFrame(factor_cov, index=names, columns=names),
        "factor_returns": pd.DataFrame(f, index=dates, columns=names),
        "specific_vol": pd.Series(spec, index=assets, name="specific_vol"),
        "specific_returns": pd.DataFrame(eps, index=dates, columns=assets),
        "vol_scale": pd.Series(scale, index=dates, name="vol_scale"),
        "exposures": B,
        "industry": pd.Series(np.asarray(ind_names, dtype=object)[ind], index=assets, name="industry") if J else None,
        "ic": float(ic),
    }
    return panel, truth
